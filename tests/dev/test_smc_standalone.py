"""Standalone waste-free SMC with adaptive HMC (spased.dev.smc_mutation; design todo/smc_standalone_design.md).

CPU checks on toy targets with known answers:
- estimators: M-chain Geyer / Tukey-Hanning tau of AR(1) chains (Dau & Chopin's convention tau = v / (2 Var));
  median regression without intercept; the PR update (scores from proposals, L_max rule, failure on zero scores);
- the HMC kernel: masked leapfrog steps beyond a chain's L change nothing; the reported jump and dH are those of
  the proposal (also when it is rejected);
- settings: switch validation and refusals; baseline flag;
- the whole sampler: Gaussian path with analytic log Z and posterior moments; a two-mode posterior's weights;
  fixed P and fixed (eps, L); the structured-metric switch runs;
- resume: interrupted at every kind of work unit and continued with a newly built target equals the
  uninterrupted run exactly; changed settings are refused.

Test tolerances are test parameters (several Monte Carlo standard errors), not method settings.
"""
import numpy as np
import pytest
import jax
import jax.numpy as jnp
from scipy.stats import norm

from spased.dev.jax_smc2 import SMCStop
from spased.dev.smc_mutation import (SMCSettings, make_target, run_smc, final_population, tau_geyer_ims,
                                     tau_tukey_hanning, median_regression_slope, pretune_update, _compiled,
                                     _hmc_call)


# ---------------------------------------------------------------------------
# toy targets
# ---------------------------------------------------------------------------

def gaussian_target(d=4, s0=3.0, mu=1.5, sig=0.5, tag="gauss"):
    """q = N(0, s0^2 I) (exact draws), V = normalized Gaussian log likelihood of mu with sd sig per coordinate:
    log Z = sum_i log N(mu; 0, s0^2 + sig^2); posterior N(mu s0^2 / (s0^2 + sig^2), s0^2 sig^2 / (s0^2 + sig^2))."""
    def V(th):
        return jnp.sum(-0.5 * ((th - mu) / sig) ** 2) - d * np.log(sig * np.sqrt(2 * np.pi))

    band = {"to_u": lambda th: th, "to_theta": lambda u: u,
            "parts": lambda u: (-0.5 * jnp.sum((u / s0) ** 2), V(u))}
    t = make_target([band], V, lambda rng, n: rng.normal(scale=s0, size=(n, d)), d, fingerprint=tag)
    t["truth"] = {"log_Z": d * norm.logpdf(mu, scale=np.sqrt(s0 ** 2 + sig ** 2)),
                  "mean": mu * s0 ** 2 / (s0 ** 2 + sig ** 2),
                  "var": s0 ** 2 * sig ** 2 / (s0 ** 2 + sig ** 2)}
    return t


def two_mode_target(s0=3.0, m=3.0, sig=0.4, w=0.3):
    """2-D: q = N(0, s0^2 I); likelihood w N(theta; (m, 0), sig^2 I) + (1 - w) N(theta; (-m, 0), sig^2 I).
    The modes are symmetric under q, so the posterior mass of theta_0 > 0 is w."""
    a = jnp.array([m, 0.0])

    def V(th):
        l1 = jnp.sum(norm_logpdf(th - a, sig))
        l2 = jnp.sum(norm_logpdf(th + a, sig))
        return jnp.logaddexp(jnp.log(w) + l1, jnp.log(1 - w) + l2)

    band = {"to_u": lambda th: th, "to_theta": lambda u: u,
            "parts": lambda u: (-0.5 * jnp.sum((u / s0) ** 2), V(u))}
    t = make_target([band], V, lambda rng, n: rng.normal(scale=s0, size=(n, 2)), 2, fingerprint="two-mode")
    t["truth"] = {"mass_plus": w}
    return t


def norm_logpdf(x, sd):
    return -0.5 * (x / sd) ** 2 - jnp.log(sd * jnp.sqrt(2 * jnp.pi))


# ---------------------------------------------------------------------------
# estimators and the PR update
# ---------------------------------------------------------------------------

def ar1(M, P, rho, seed=0):
    rng = np.random.default_rng(seed)
    X = np.empty((M, P))
    X[:, 0] = rng.normal(size=M)
    e = rng.normal(size=(M, P)) * np.sqrt(1 - rho ** 2)
    for t in range(1, P):
        X[:, t] = rho * X[:, t - 1] + e[:, t]
    return X


@pytest.mark.parametrize("rho", [0.0, 0.5, 0.8])
def test_geyer_tau_of_ar1(rho):
    tau_true = (1 + rho) / (2 * (1 - rho))                  # v / (2 Var); 1/2 for uncorrelated states
    tau = tau_geyer_ims(ar1(200, 500, rho))
    assert abs(tau / tau_true - 1) < 0.15, (tau, tau_true)


def test_tukey_hanning_tau_of_ar1():
    tau_true = 1.5 / 0.5 / 2
    tau = tau_tukey_hanning(ar1(200, 400, 0.5, seed=1))
    assert abs(tau / tau_true - 1) < 0.2, (tau, tau_true)


def test_tau_undefined_for_constant_chains():
    assert np.isnan(tau_geyer_ims(np.ones((10, 20))))
    assert np.isnan(tau_tukey_hanning(np.ones((10, 20))))


def test_median_regression_slope_without_intercept():
    rng = np.random.default_rng(0)
    x = rng.uniform(0.01, 1.0, 500)
    y = 3.0 * x
    y[:100] *= 50.0                                          # gross outliers: the median fit ignores them
    assert abs(median_regression_slope(x, y) - 3.0) < 1e-9
    assert np.isnan(median_regression_slope(np.zeros(5), np.ones(5)))


def test_pretune_update_scores_and_L_max_rule():
    s = SMCSettings()
    eps = np.array([0.1, 0.2, 0.3, 0.4])
    L = np.array([1, 100, 100, 50])
    dH = np.array([0.01, 0.02, 5.0, np.inf])
    acc = np.exp(np.minimum(0, -dH))
    j2 = np.array([1.0, 4.0, 9.0, 16.0])
    dist, info = pretune_update(eps, L, dH, acc, j2, 100, s)
    score = j2 * acc / L
    np.testing.assert_allclose(dist["p"], score / score.sum())
    assert dist["p"][3] == 0.0                               # non-finite dH: zero score
    at_max = dist["p"][L == 100].sum()
    assert info["L_max_next"] == (105 if at_max > 0.1 else 95 if at_max < 0.05 else 100)
    # eps*: the larger of the regression value and the largest pilot eps with |dE| below |log 0.9|
    target = abs(np.log(0.9))
    assert info["eps_empirical"] == 0.2
    assert info["eps_next"] == pytest.approx(max(info["eps_regression"], 0.2))
    assert np.isfinite(info["eps_regression"]) and info["eps_regression"] == pytest.approx(
        np.sqrt(target / median_regression_slope(eps ** 2, np.clip(np.where(np.isfinite(dH), np.abs(dH), 1e6),
                                                                    0, 1e6))))
    with pytest.raises(SMCStop):
        pretune_update(eps, L, dH, np.zeros(4), j2, 100, s)


# ---------------------------------------------------------------------------
# the HMC kernel
# ---------------------------------------------------------------------------

def _metric(d):
    return (np.ones(d, np.float32), np.zeros((d, 0), np.float32), np.zeros(0, np.float32))


def test_masked_leapfrog_steps_change_nothing():
    t = gaussian_target(d=3)
    kern = _compiled(t, "hmc", 0)
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(3), i))(jnp.arange(2))
    th = np.array([[0.5, -1.0, 2.0], [1.0, 1.0, 1.0]], np.float32)
    eps = jnp.array([0.2, 0.2], jnp.float32)
    L = jnp.array([3, 3], jnp.int32)
    m = [jnp.asarray(a) for a in _metric(3)]
    a = kern(keys, jnp.asarray(th), eps, L, jnp.int32(3), jnp.float32(0.5), *m)
    b = kern(keys, jnp.asarray(th), eps, L, jnp.int32(9), jnp.float32(0.5), *m)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_kernel_reports_the_proposal_when_rejected():
    t = gaussian_target(d=3)
    kern = _compiled(t, "hmc", 0)
    n = 32
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(0), i))(jnp.arange(n))
    th = np.random.default_rng(0).normal(size=(n, 3)).astype(np.float32)
    out = _hmc_call(kern, keys, th, np.full(n, 1.5), np.full(n, 10), 1.0, _metric(3), 8)   # unstable steps
    theta_new, V, dH, acc, j2, take, dv = out
    rej = ~take
    assert rej.any()
    np.testing.assert_array_equal(theta_new[rej], th[rej])  # rejected: the state is unchanged
    assert np.all(np.isfinite(j2[rej]) & (j2[rej] > 0))     # but the proposal's jump is reported
    np.testing.assert_allclose(acc, np.exp(np.minimum(0, -dH)), rtol=1e-6)


def test_batch_grouping_does_not_change_results():
    t = gaussian_target(d=2)
    kern = _compiled(t, "hmc", 0)
    n = 12
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(5), i))(jnp.arange(n))
    rng = np.random.default_rng(1)
    th = rng.normal(size=(n, 2)).astype(np.float32)
    eps, L = rng.uniform(0.05, 0.3, n), rng.integers(1, 15, n)
    a = _hmc_call(kern, keys, th, eps, L, 0.7, _metric(2), 4)
    b = _hmc_call(kern, keys, th, eps, L, 0.7, _metric(2), 12)
    for x, y in zip(a, b):
        np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------

def test_settings_validation_and_baseline_flag():
    assert SMCSettings().is_baseline
    with pytest.raises(ValueError):
        SMCSettings(slices=True)                             # nonreversible: needs the spectral estimator
    with pytest.raises(ValueError):
        SMCSettings(metric="lowrank")
    with pytest.raises(ValueError):
        SMCSettings(pretuning="fixed")                       # no fixed eps / L
    with pytest.raises(ValueError):
        SMCSettings(chain_length=1)
    assert not SMCSettings(slices=True, variance="tukey_hanning").is_baseline
    assert not SMCSettings(chain_length=8).is_baseline
    with pytest.raises(ValueError):
        run_smc(gaussian_target(), SMCSettings(n_seeds=8, slices=True, variance="tukey_hanning",
                                               batch_size=8), progress=False, verbose=0)


# ---------------------------------------------------------------------------
# the whole sampler
# ---------------------------------------------------------------------------

def test_gaussian_log_z_and_moments():
    t = gaussian_target(d=4)
    s = SMCSettings(n_seeds=128, batch_size=128, seed=1)
    st = run_smc(t, s, progress=False, verbose=0)
    assert st["status"] == "done"
    pop = final_population(st)
    tr = t["truth"]
    assert abs(st["log_Z"] - tr["log_Z"]) < 0.5, (st["log_Z"], tr["log_Z"])
    m, v = pop["theta"].mean(0), pop["theta"].var(0)
    assert np.all(np.abs(m - tr["mean"]) < 0.15), m
    assert np.all((v / tr["var"] > 0.7) & (v / tr["var"] < 1.4)), v
    for r in st["records"]:                                  # D&C rule met at every stage
        P, tau = r["taus"][-1]
        assert P == r["P"] and P > s.kappa * tau
        assert r["metric"]["kind"] == "diagonal" and r["metric"]["fallback"] is None


def test_two_mode_weights():
    # once the modes separate, each stage's M-seed selection adds variance ~ w (1 - w) / M to the split
    # (design §5): M = 1024 keeps the sd over a few stages near 0.03, so 0.1 is ~3 sd
    t = two_mode_target()
    st = run_smc(t, SMCSettings(n_seeds=1024, batch_size=1024, seed=2), progress=False, verbose=0)
    assert st["status"] == "done"
    pop = final_population(st)
    mass = np.mean(pop["theta"][:, 0] > 0)
    assert abs(mass - t["truth"]["mass_plus"]) < 0.1, mass


def test_fixed_chain_length_and_fixed_step():
    t = gaussian_target(d=2)
    s = SMCSettings(n_seeds=32, batch_size=32, chain_length=6, pretuning="fixed", fixed_epsilon=0.2, fixed_L=10)
    st = run_smc(t, s, progress=False, verbose=0)
    assert st["status"] == "done" and not st["baseline"]
    assert all(r["P"] == 6 for r in st["records"])
    assert len(st["V"]) == 32 * 6


def _toy_slice_cfg(d, s0, n_per=2):
    """Slice configuration for a toy target: single-coordinate and all-coordinates directions, physical density
    log q, a wide box (the toy has no bounds)."""
    pats = np.concatenate([np.eye(d), np.ones((1, d)) / np.sqrt(d)]).astype(np.float32)
    return {"patterns": jnp.asarray(pats), "n_per": int(n_per), "width": jnp.asarray(0.5, jnp.float32),
            "max_steps": 8, "lo": jnp.full(d, -1e3, jnp.float32), "hi": jnp.full(d, 1e3, jnp.float32),
            "phys_log_ref": lambda th: -0.5 * jnp.sum((th / s0) ** 2)}


def test_slices_extension_keeps_the_target():
    # HMC followed by a slice sweep: invariant (pi H = pi, pi S = pi) but nonreversible, so the run needs the
    # spectral estimator; known log Z and moments as for the baseline
    t = gaussian_target(d=4, tag="slices")
    t["slice"] = _toy_slice_cfg(4, 3.0)
    s = SMCSettings(n_seeds=128, batch_size=128, slices=True, variance="tukey_hanning", seed=4)
    st = run_smc(t, s, progress=False, verbose=0)
    assert st["status"] == "done" and not st["baseline"]
    pop = final_population(st)
    tr = t["truth"]
    assert abs(st["log_Z"] - tr["log_Z"]) < 0.5, (st["log_Z"], tr["log_Z"])
    m, v = pop["theta"].mean(0), pop["theta"].var(0)
    assert np.all(np.abs(m - tr["mean"]) < 0.15), m
    assert np.all((v / tr["var"] > 0.7) & (v / tr["var"] < 1.4)), v


def test_slice_sweep_moves_the_state():
    t = gaussian_target(d=3, tag="slices-kernel")
    t["slice"] = _toy_slice_cfg(3, 3.0)
    kern = _compiled(t, "hmc", 0, True)
    n = 64
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(2), i))(jnp.arange(n))
    th = np.random.default_rng(3).normal(1.4, 0.5, size=(n, 3)).astype(np.float32)
    # an HMC step that is always rejected (huge eps) isolates the slice sweep: the states still move
    out = _hmc_call(kern, keys, th, np.full(n, 50.0), np.full(n, 3), 1.0, _metric(3), 16)
    theta_new, V = out[0], out[1]
    assert np.mean(np.any(theta_new != th, axis=1)) > 0.9
    np.testing.assert_allclose(V, np.asarray(jax.vmap(t["V_theta"])(jnp.asarray(theta_new))), rtol=1e-5,
                               atol=1e-4)


def ridge_target(s_long=10.0, s_short=1.0, sig=0.1, tag="ridge"):
    """2-D ridge V cannot see: q = N(0, R diag(s_long^2, s_short^2) R^T) with R a 45 degree rotation (exact
    draws); V depends only on the short direction (theta_0 - theta_1) / sqrt(2), with sd sig. The posterior keeps
    the prior's variance s_long^2 along (1, 1) / sqrt(2) and has variance s_short^2 sig^2 / (s_short^2 + sig^2)
    across it. A diagonal metric cannot align with the ridge; V decorrelates long before the position along it.
    Collective directions: (1, 0), (0, 1) and the "uniform shift" (1, 1)."""
    R = np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2.0)
    Sig = R @ np.diag([s_long ** 2, s_short ** 2]) @ R.T
    P_ = np.linalg.inv(Sig)
    Lc = np.linalg.cholesky(Sig)
    Pj = jnp.asarray(P_, jnp.float32)

    def V(th):
        return -0.5 * (((th[0] - th[1]) / np.sqrt(2.0)) / sig) ** 2

    band = {"to_u": lambda th: th, "to_theta": lambda u: u, "parts": lambda u: (-0.5 * u @ Pj @ u, V(u))}
    coll = {"names": ["x0", "x1", "level"], "directions": np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])}
    slice_cfg = {"patterns": jnp.eye(2, dtype=jnp.float32), "n_per": 2, "width": jnp.asarray(0.5, jnp.float32),
                 "max_steps": 8, "lo": jnp.full(2, -1e3, jnp.float32), "hi": jnp.full(2, 1e3, jnp.float32),
                 "phys_log_ref": lambda th: -0.5 * th @ Pj @ th}
    t = make_target([band], V, lambda rng, n: rng.normal(size=(n, 2)) @ Lc.T, 2, fingerprint=tag,
                    collective=coll, summary_matrix=np.eye(2), summary_names=["x0", "x1"], slice_cfg=slice_cfg)
    t["truth"] = {"var_long": s_long ** 2, "var_short": s_short ** 2 * sig ** 2 / (s_short ** 2 + sig ** 2)}
    return t


def _ridge_vars(pop):
    th = np.asarray(pop["theta"], float)
    return np.var((th[:, 0] + th[:, 1]) / np.sqrt(2)), np.var((th[:, 0] - th[:, 1]) / np.sqrt(2))


def test_extended_monitors_bound_every_monitored_function():
    t = ridge_target()
    for monitor in ("V+collective", "V+collective+regions"):
        s = SMCSettings(n_seeds=128, batch_size=128, chain_length_monitor=monitor, seed=5)
        assert not s.is_baseline
        st = run_smc(t, s, progress=False, verbose=0)
        assert st["status"] == "done"
        for r in st["records"]:
            d = r["taus_detail"][-1]
            assert d["P"] == r["P"]
            assert "mean level" in d and (monitor.endswith("regions") == ("x0" in d))
            for name, tau in d.items():
                if name in ("P", "limit") or tau is None or not np.isfinite(tau):
                    continue
                assert r["P"] > s.kappa * tau, (name, tau, r["P"])
        v_long, v_short = _ridge_vars(final_population(st))
        tr = t["truth"]
        assert 0.6 < v_long / tr["var_long"] < 1.6, v_long
        assert 0.6 < v_short / tr["var_short"] < 1.6, v_short


def test_collective_metric_aligns_with_the_ridge():
    t = ridge_target(tag="ridge-metric")
    s = SMCSettings(n_seeds=128, batch_size=128, metric="collective", chain_length_monitor="V+collective", seed=6)
    st = run_smc(t, s, progress=False, verbose=0)
    assert st["status"] == "done"
    last = st["records"][-1]["metric"]
    assert last["kind"] == "collective" and last["fallback"] is None
    # in the diagonally scaled coordinates both axes have unit variance; the ridge makes them almost perfectly
    # correlated, so the subspace covariance has one tiny eigenvalue (across the ridge): a strong squeeze
    ev = np.asarray(last["eigenvalues"])
    assert last["rank"] == 2 and ev.max() / ev.min() > 100.0, ev
    v_long, v_short = _ridge_vars(final_population(st))
    tr = t["truth"]
    assert 0.6 < v_long / tr["var_long"] < 1.6, v_long
    assert 0.6 < v_short / tr["var_short"] < 1.6, v_short


def test_monitors_and_collective_metric_need_collective_directions():
    s = SMCSettings(n_seeds=8, batch_size=8, initial_chain_length=4, metric="collective")
    with pytest.raises(ValueError):
        run_smc(gaussian_target(d=2, tag="nocoll"), s, progress=False, verbose=0)
    with pytest.raises(ValueError):
        SMCSettings(chain_length_monitor="everything")


def test_independence_proposals_keep_the_target():
    # independence MH from the exact reference q, before or after HMC at random: log Z and moments unchanged
    t = gaussian_target(d=4, tag="indep")
    s = SMCSettings(n_seeds=128, batch_size=128, independence="always", seed=8)
    assert not s.is_baseline
    st = run_smc(t, s, progress=False, verbose=0)
    assert st["status"] == "done"
    tr = t["truth"]
    pop = final_population(st)
    assert abs(st["log_Z"] - tr["log_Z"]) < 0.5, (st["log_Z"], tr["log_Z"])
    m, v = pop["theta"].mean(0), pop["theta"].var(0)
    assert np.all(np.abs(m - tr["mean"]) < 0.15), m
    assert np.all((v / tr["var"] > 0.7) & (v / tr["var"] < 1.4)), v
    acc = [r["independence_acceptance"] for r in st["records"]]
    assert acc[0] > 0.3                                   # near the prior, most proposals are accepted
    assert all(a is not None for a in acc)                 # "always": every stage


def test_independence_until_zero_switches_off_for_good():
    t = gaussian_target(d=6, s0=5.0, sig=0.05, tag="indep-off")   # a posterior far narrower than the prior
    s = SMCSettings(n_seeds=64, batch_size=64, independence="until_zero", seed=9)
    st = run_smc(t, s, progress=False, verbose=0)
    acc = [r["independence_acceptance"] for r in st["records"]]
    assert acc[0] is not None and acc[0] > 0.3
    off = [i for i, a in enumerate(acc) if a == 0.0]
    assert off, acc                                         # some stage accepted nothing
    assert all(a is None for a in acc[off[0] + 1:])         # and it stayed off afterwards
    assert all(a is not None for a in acc[:off[0] + 1])


def test_resume_with_independence_equals_uninterrupted(tmp_path):
    s = SMCSettings(n_seeds=16, batch_size=16, initial_chain_length=4, independence="always", seed=11)
    full = run_smc(gaussian_target(d=2, tag="ri"), s, progress=False, verbose=0)
    for k in (3, 6, 9, 14):
        path = str(tmp_path / f"ri_{k}.pkl")
        run_smc(gaussian_target(d=2, tag="ri"), s, checkpoint_path=path, stop_after=k, progress=False, verbose=0)
        st = run_smc(gaussian_target(d=2, tag="ri"), s, checkpoint_path=path, progress=False, verbose=0)
        assert st["status"] == "done"
        _same_run(st, full)


def test_settings_from_older_checkpoints_match_at_defaults():
    s = SMCSettings()
    stored = s.to_dict()
    del stored["independence"]                              # written before the setting existed
    assert s.matches(stored)
    assert not SMCSettings(independence="always").matches(stored)
    stored["unknown"] = 1
    assert not s.matches(stored)


def test_collective_slices_keep_the_target():
    # slices along the population's principal axes of the collective coordinates (physical coordinates), with HMC
    # in a random order per sweep: Gaussian log Z and moments unchanged
    t = gaussian_target(d=4, tag="cslice")
    t["slice"] = _toy_slice_cfg(4, 3.0)
    t["collective"] = {"names": ["level", "x0"], "directions": np.array([[1.0] * 4, [1.0, 0, 0, 0]])}
    s = SMCSettings(n_seeds=128, batch_size=128, collective_slices=True, seed=12)
    assert not s.is_baseline
    st = run_smc(t, s, progress=False, verbose=0)
    assert st["status"] == "done"
    tr = t["truth"]
    pop = final_population(st)
    assert abs(st["log_Z"] - tr["log_Z"]) < 0.5, (st["log_Z"], tr["log_Z"])
    m, v = pop["theta"].mean(0), pop["theta"].var(0)
    assert np.all(np.abs(m - tr["mean"]) < 0.15), m
    assert np.all((v / tr["var"] > 0.7) & (v / tr["var"] < 1.4)), v
    cs = st["records"][-1]["collective_slices"]
    assert cs["n_axes"] == 2 and cs["mean_evaluations"] >= 3 * 2


def test_collective_slices_move_the_ridge():
    # the ridge V cannot see: slices along the population's principal axes of (x0, x1, level) move along it in
    # physical coordinates; with the extended monitor, both variances come out right
    t = ridge_target(tag="ridge-cslice")
    s = SMCSettings(n_seeds=128, batch_size=128, collective_slices=True, chain_length_monitor="V+collective",
                    seed=13)
    st = run_smc(t, s, progress=False, verbose=0)
    assert st["status"] == "done"
    v_long, v_short = _ridge_vars(final_population(st))
    tr = t["truth"]
    assert 0.6 < v_long / tr["var_long"] < 1.6, v_long
    assert 0.6 < v_short / tr["var_short"] < 1.6, v_short


def test_resume_with_all_blocks_equals_uninterrupted(tmp_path):
    s = SMCSettings(n_seeds=16, batch_size=16, initial_chain_length=4, independence="always",
                    collective_slices=True, chain_length_monitor="V+collective", seed=14)
    full = run_smc(ridge_target(tag="rall"), s, progress=False, verbose=0)
    for k in (4, 7, 11, 16):
        path = str(tmp_path / f"rall_{k}.pkl")
        run_smc(ridge_target(tag="rall"), s, checkpoint_path=path, stop_after=k, progress=False, verbose=0)
        st = run_smc(ridge_target(tag="rall"), s, checkpoint_path=path, progress=False, verbose=0)
        assert st["status"] == "done"
        _same_run(st, full)


def test_reflect_drift_folds_and_is_reversible():
    from spased.dev.smc_mutation import reflect_drift
    a, b = jnp.zeros(1), jnp.ones(1)
    z, p = reflect_drift(jnp.array([0.9]), jnp.array([1.0]), 0.3, a, b)        # one bounce at 1
    np.testing.assert_allclose([float(z[0]), float(p[0])], [0.8, -1.0], atol=1e-6)
    z, p = reflect_drift(jnp.array([0.5]), jnp.array([1.0]), 2.3, a, b)        # bounces at 1 (t 0.5) and 0 (t 1.5)
    np.testing.assert_allclose([float(z[0]), float(p[0])], [0.8, 1.0], atol=1e-6)   # then up to 0.8, moving up
    inf = jnp.array([jnp.inf])
    z, p = reflect_drift(jnp.array([0.1]), jnp.array([-1.0]), 0.3, a, inf)     # lower wall only
    np.testing.assert_allclose([float(z[0]), float(p[0])], [0.2, 1.0], atol=1e-6)
    z, p = reflect_drift(jnp.array([3.0]), jnp.array([-1.0]), 0.3, -inf, inf)  # no walls
    np.testing.assert_allclose([float(z[0]), float(p[0])], [2.7, -1.0], atol=1e-6)
    rng = np.random.default_rng(0)                                              # reversibility, many bounces
    lo, hi = jnp.asarray(rng.uniform(-2, 0, 50)), jnp.asarray(rng.uniform(0.5, 2, 50))
    z0 = jnp.asarray(rng.uniform(np.asarray(lo), np.asarray(hi)))
    p0 = jnp.asarray(rng.normal(size=50) * 3)
    z1, p1 = reflect_drift(z0, p0, 1.7, lo, hi)
    assert np.all((np.asarray(z1) >= np.asarray(lo)) & (np.asarray(z1) <= np.asarray(hi)))
    np.testing.assert_allclose(np.abs(np.asarray(p1)), np.abs(np.asarray(p0)))   # speed preserved
    z2, p2 = reflect_drift(z1, -p1, 1.7, lo, hi)
    np.testing.assert_allclose(np.asarray(z2), np.asarray(z0), atol=1e-5)
    np.testing.assert_allclose(np.asarray(-p2), np.asarray(p0), atol=1e-5)


def truncated_gaussian_target(d=4, mu=0.1, sd=0.15, tag="trunc"):
    """Uniform prior on [0, 1]^d (exact draws), V = normalized Gaussian log likelihood (mean mu, sd sd): the
    posterior is a truncated normal per coordinate, piled against the lower wall; log Z = d log(Phi((1 - mu) / sd)
    - Phi(-mu / sd)). The move box is the prior box pulled in by 1e-6 (as for scenes)."""
    from scipy.stats import truncnorm

    def V(th):
        return jnp.sum(-0.5 * ((th - mu) / sd) ** 2) - d * np.log(sd * np.sqrt(2 * np.pi))

    lo, hi = 1e-6, 1.0 - 1e-6
    band = {"to_u": lambda th: th, "to_theta": lambda u: u, "parts": lambda u: (jnp.zeros((), u.dtype), V(u))}
    cfg = {"patterns": jnp.eye(d, dtype=jnp.float32), "n_per": 1, "width": jnp.asarray(0.5, jnp.float32),
           "max_steps": 8, "lo": jnp.full(d, lo, jnp.float32), "hi": jnp.full(d, hi, jnp.float32),
           "phys_log_ref": lambda th: jnp.zeros((), th.dtype)}
    t = make_target([band], V, lambda rng, n: rng.uniform(lo, hi, size=(n, d)), d, fingerprint=tag, slice_cfg=cfg,
                    collective={"names": ["level"], "directions": np.ones((1, d))})
    tn = truncnorm((0 - mu) / sd, (1 - mu) / sd, loc=mu, scale=sd)
    t["truth"] = {"log_Z": d * np.log(norm.cdf((1 - mu) / sd) - norm.cdf(-mu / sd)), "mean": tn.mean(),
                  "var": tn.var()}
    return t


def test_reflective_hmc_conserves_energy_at_the_walls():
    t = truncated_gaussian_target(d=3, tag="trunc-energy")
    kern = _compiled(t, "rhmc", None, False, 1000.0)
    n = 32
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(4), i))(jnp.arange(n))
    th = np.random.default_rng(1).uniform(0.01, 0.2, size=(n, 3)).astype(np.float32)
    metric = (np.full(3, 0.1, np.float32), np.full(3, 0.1, np.float32), np.zeros(1, np.float32))
    out = _hmc_call(kern, keys, th, np.full(n, 0.01), np.full(n, 200), 1.0, metric, 32)   # long, small steps
    theta_new, V, dH, acc = out[0], out[1], out[2], out[3]
    assert np.all((theta_new >= 0) & (theta_new <= 1))
    assert np.median(np.abs(dH)) < 0.01 and np.mean(acc) > 0.95       # reflections keep the energy


def test_reflective_physical_hmc_truncated_gaussian():
    t = truncated_gaussian_target(d=4)
    s = SMCSettings(n_seeds=128, batch_size=128, coordinates="physical_reflective", seed=15)
    assert not s.is_baseline
    st = run_smc(t, s, progress=False, verbose=0)
    assert st["status"] == "done"
    assert all(r["metric"]["kind"] == "physical diagonal" for r in st["records"])
    tr = t["truth"]
    pop = final_population(st)
    assert np.all((pop["theta"] > 0) & (pop["theta"] < 1))
    assert abs(st["log_Z"] - tr["log_Z"]) < 0.3, (st["log_Z"], tr["log_Z"])
    m, v = pop["theta"].mean(0), pop["theta"].var(0)
    assert np.all(np.abs(m - tr["mean"]) < 0.02), (m, tr["mean"])
    assert np.all((v / tr["var"] > 0.75) & (v / tr["var"] < 1.33)), (v, tr["var"])


def test_physical_coordinates_with_slices_and_resume(tmp_path):
    s = SMCSettings(n_seeds=16, batch_size=16, initial_chain_length=4, coordinates="physical_reflective",
                    collective_slices=True, chain_length_monitor="V+collective", seed=16)
    full = run_smc(truncated_gaussian_target(d=2, tag="tp"), s, progress=False, verbose=0)
    assert full["status"] == "done"
    for k in (4, 9, 15):
        path = str(tmp_path / f"tp_{k}.pkl")
        run_smc(truncated_gaussian_target(d=2, tag="tp"), s, checkpoint_path=path, stop_after=k, progress=False,
                verbose=0)
        st = run_smc(truncated_gaussian_target(d=2, tag="tp"), s, checkpoint_path=path, progress=False, verbose=0)
        _same_run(st, full)


def test_physical_coordinates_refuse_unsupported_metrics():
    with pytest.raises(ValueError):
        SMCSettings(coordinates="physical_reflective", metric="collective")
    with pytest.raises(ValueError):
        SMCSettings(coordinates="physical_reflective", slices=True, variance="tukey_hanning")


def test_structured_metric_switch_runs():
    t = gaussian_target(d=4)
    s = SMCSettings(n_seeds=64, batch_size=64, metric="structured", metric_rank=2, seed=3)
    st = run_smc(t, s, progress=False, verbose=0)
    assert st["status"] == "done" and not st["baseline"]
    assert abs(st["log_Z"] - t["truth"]["log_Z"]) < 0.8
    assert all(r["metric"]["kind"] in ("structured", "diagonal") for r in st["records"])


# ---------------------------------------------------------------------------
# resume
# ---------------------------------------------------------------------------

def _same_run(a, b):
    np.testing.assert_array_equal(a["theta"], b["theta"])
    np.testing.assert_array_equal(a["V"], b["V"])
    assert a["log_Z"] == b["log_Z"]
    assert [r["P"] for r in a["records"]] == [r["P"] for r in b["records"]]


def test_resume_in_fresh_target_equals_uninterrupted(tmp_path):
    # work units with initial_chain_length 4: 1 initialization, then per stage selection, metric, calibration,
    # 3 sweeps, a P decision (+ further sweeps and decisions when P doubles), commit
    s = SMCSettings(n_seeds=16, batch_size=16, initial_chain_length=4, seed=7)
    full = run_smc(gaussian_target(d=2, tag="r"), s, progress=False, verbose=0)
    assert full["status"] == "done"
    for k in (1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 15, 20):         # interrupt after k units, then continue
        path = str(tmp_path / f"run_{k}.pkl")
        st = run_smc(gaussian_target(d=2, tag="r"), s, checkpoint_path=path, stop_after=k,
                     progress=False, verbose=0)
        assert st["status"] in ("stopped", "done")
        st = run_smc(gaussian_target(d=2, tag="r"), s, checkpoint_path=path,   # a newly built target
                     progress=False, verbose=0)
        assert st["status"] == "done"
        _same_run(st, full)
    path = str(tmp_path / "repeated.pkl")                        # many interruptions, one target
    t = gaussian_target(d=2, tag="r")
    st, calls = {"status": "stopped"}, 0
    while st["status"] != "done":
        st = run_smc(t, s, checkpoint_path=path, stop_after=7, progress=False, verbose=0)
        calls += 1
        assert calls < 5000
    _same_run(st, full)


def test_resume_refuses_changed_settings_or_target(tmp_path):
    path = str(tmp_path / "run.pkl")
    s = SMCSettings(n_seeds=8, batch_size=8, initial_chain_length=4)
    run_smc(gaussian_target(d=2, tag="a"), s, checkpoint_path=path, stop_after=2, progress=False, verbose=0)
    with pytest.raises(SMCStop):
        run_smc(gaussian_target(d=2, tag="a"), SMCSettings(n_seeds=8, batch_size=8, initial_chain_length=4,
                                                           ess_target=0.6),
                checkpoint_path=path, progress=False, verbose=0)
    with pytest.raises(SMCStop):
        run_smc(gaussian_target(d=2, tag="b"), s, checkpoint_path=path, progress=False, verbose=0)
