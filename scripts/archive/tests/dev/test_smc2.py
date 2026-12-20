"""Tempered SMC on the production kernel (spased.dev.jax_smc2; design todo/smc_screen_design.md).

Known answers for the host bookkeeping (weighted CESS and evidence with unequal incoming weights, several steps without
resampling, float32-representable temperatures with steps below 1e-6, systematic resampling), the loop on a Gaussian
path with analytic ln Z (exact independent mutation), mode weights of 1-D bimodal posteriors with a local mutation
(including a mode that is rare on the path but dominant at beta = 1), exact interrupted-versus-uninterrupted replay,
and the lane mutator on the driver: lanes at a temperature between two ladder slots sample that temperature, not the
borrowed slot's; slot 0 is excluded; the source slot is in the target's band; seeds own the randomness.

Waste-free SMC (todo/waste_free_smc_design.md): multinomial M-of-N seeds, the Gaussian path with a correlated invariant
move (positive-V convention; adaptive log Z and moments; fixed-schedule Z-hat unbiasedness), bimodal mode weights,
bookkeeping (seed at position 0, constant V, P = 1, terminal indexing and weights), exact interrupted replay in the
tempering and terminal phases, and the chain mutator on the driver (every sweep's state, V and summaries aligned, at
the requested temperature).
"""
import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import norm

from spased.dev.jax_smc2 import (SMCStop, normalize_log_weights, ess, cess_fraction, next_beta, reweight,
                                 systematic_resample, smc_run)


# ---------------------------------------------------------------------------
# host primitives
# ---------------------------------------------------------------------------

def test_weighted_cess_reweight_and_evidence_without_resampling():
    rng = np.random.default_rng(0)
    N = 50
    logW = normalize_log_weights(rng.normal(size=N))                    # unequal incoming weights
    V = rng.normal(scale=3.0, size=N)
    d = 0.2
    W = np.exp(logW)
    a = d * V
    np.testing.assert_allclose(cess_fraction(logW, V, d), (W @ np.exp(a)) ** 2 / (W @ np.exp(2 * a)), rtol=1e-12)
    l1, r1 = reweight(logW, V, d)
    np.testing.assert_allclose(r1, np.log(W @ np.exp(a)), rtol=1e-12)
    np.testing.assert_allclose(logsumexp(l1), 0.0, atol=1e-12)
    # two steps, static particles, no resampling: the increments telescope to the full step from the start
    l2, r2 = reweight(l1, V, 0.3)
    np.testing.assert_allclose(r1 + r2, logsumexp(logW + 0.5 * V), rtol=1e-12)
    np.testing.assert_allclose(l2, normalize_log_weights(logW + 0.5 * V), atol=1e-12)
    # constant V: weights unchanged, increment = delta * V
    lc, rc = reweight(logW, np.full(N, 7.0), 0.1)
    np.testing.assert_allclose(lc, logW, atol=1e-12)
    np.testing.assert_allclose(rc, 0.7, rtol=1e-12)
    np.testing.assert_allclose(ess(np.full(N, -np.log(N))), N, rtol=1e-12)


def test_next_beta_targets_cess_and_allows_tiny_float32_steps():
    rng = np.random.default_rng(1)
    N = 200
    logW = np.full(N, -np.log(N))
    V = rng.normal(scale=1e7, size=N)                                    # huge spread: tiny admissible steps
    b, c = next_beta(logW, V, 0.0, 0.8)
    assert 0.0 < b < 1e-6 and c >= 0.8
    assert float(np.float32(b)) == b                                     # float32-representable, as the target sees
    # the endpoint when it qualifies
    b2, c2 = next_beta(logW, np.zeros(N), 0.3, 0.8)
    assert b2 == 1.0 and c2 == pytest.approx(1.0)
    with pytest.raises(SMCStop):
        next_beta(logW, np.r_[V[:-1], np.inf], 0.0, 0.8)


def test_systematic_resampling_counts():
    rng = np.random.default_rng(2)
    N = 1000
    logW = normalize_log_weights(rng.normal(size=N))
    idx = systematic_resample(logW, rng)
    counts = np.bincount(idx, minlength=N)
    expect = N * np.exp(logW)
    assert np.all(counts >= np.floor(expect) - 1e-9) and np.all(counts <= np.ceil(expect) + 1e-9)


# ---------------------------------------------------------------------------
# the loop on targets with known answers
# ---------------------------------------------------------------------------

def _gauss_path(d=3, tau=3.0, sig=0.4, m=1.0):
    """q = N(0, tau^2 I), V = -|x - m|^2 / (2 sig^2): pi_beta Gaussian, ln Z(1) analytic."""
    def init(n, rng):
        th = tau * rng.standard_normal((n, d))
        return {"theta": th, "V": -0.5 * np.sum((th - m) ** 2, 1) / sig ** 2, "S": th}

    def mutate(theta, beta, k, seed, deadline):                        # exact draws of pi_beta (perfect mixing)
        r = np.random.default_rng(seed)
        prec = 1 / tau ** 2 + beta / sig ** 2
        mu = (beta / sig ** 2) * m / prec
        th = mu + r.standard_normal(theta.shape) / np.sqrt(prec)
        return {"theta": th, "V": -0.5 * np.sum((th - m) ** 2, 1) / sig ** 2, "S": th}

    s2 = sig ** 2
    lnZ = d * (0.5 * np.log(s2 / (s2 + tau ** 2)) - 0.5 * m ** 2 / (s2 + tau ** 2))
    return init, mutate, lnZ


def test_gaussian_path_evidence():
    init, mutate, lnZ = _gauss_path()
    est = [smc_run(init, mutate, 400, k_sweeps=1, seed=s, verbose=0)["log_Z"] for s in range(8)]
    est = np.array(est)
    assert abs(est.mean() - lnZ) < 4 * est.std(ddof=1) / np.sqrt(len(est)) + 0.05, (est, lnZ)


def _mh_mutator(logpost_1d, step):
    """Random-walk Metropolis on pi_beta (exact, local): k sweeps."""
    def mutate(theta, beta, k, seed, deadline):
        r = np.random.default_rng(seed)
        x = theta[:, 0].astype(float).copy()
        lp = logpost_1d(x, beta)
        for _ in range(int(k)):
            y = x + step * r.standard_normal(len(x))
            ly = logpost_1d(y, beta)
            acc = np.log(r.random(len(x))) < ly - lp
            x[acc], lp[acc] = y[acc], ly[acc]
        return {"theta": x[:, None], "V": _V1(x), "S": x[:, None]}
    return mutate


_MODES = None


def _V1(x):
    (wa, ma, sa), (wb, mb, sb) = _MODES
    return np.logaddexp(np.log(wa) + norm.logpdf(x, ma, sa), np.log(wb) + norm.logpdf(x, mb, sb))


def _mode_mass_exact(tau, beta=1.0):
    x = np.linspace(-15, 15, 300001)
    lp = norm.logpdf(x, 0, tau) + beta * _V1(x)
    p = np.exp(lp - lp.max())
    return p[x > 0].sum() / p.sum()


@pytest.mark.parametrize("modes", [((0.5, -2.0, 0.3), (0.5, 2.0, 0.3)),          # comparable modes
                                   ((0.03, -2.0, 1.2), (0.97, 2.0, 0.02))])      # the narrow mode is rare on the
def test_bimodal_mode_weights(modes):                                            # path but large at beta = 1
    global _MODES
    _MODES = modes
    tau = 3.0
    exact = _mode_mass_exact(tau)
    lp = lambda x, b: norm.logpdf(x, 0, tau) + b * _V1(x)

    def init(n, rng):
        x = tau * rng.standard_normal(n)
        return {"theta": x[:, None], "V": _V1(x), "S": x[:, None]}

    fr = []
    for s in range(4):
        st = smc_run(init, _mh_mutator(lp, 0.05), 2000, k_sweeps=20, seed=10 + s, verbose=0)
        W = np.exp(st["logW"])
        fr.append(W[st["theta"][:, 0] > 0].sum())
    assert abs(np.mean(fr) - exact) < 0.06, (fr, exact)


def test_interrupted_run_replays_exactly(tmp_path):
    init, mutate, _ = _gauss_path()
    full = smc_run(init, mutate, 100, k_sweeps=1, seed=3, checkpoint_path=str(tmp_path / "a.pkl"), verbose=0)
    calls = {"n": 0}

    def flaky(theta, beta, k, seed, deadline):                           # a budget stop inside the 3rd mutation
        calls["n"] += 1
        return None if calls["n"] == 3 else mutate(theta, beta, k, seed, deadline)

    path = str(tmp_path / "b.pkl")
    part = smc_run(init, flaky, 100, k_sweeps=1, seed=3, checkpoint_path=path, verbose=0)
    assert part["status"] == "stopped" and part["pending"] is not None
    res = smc_run(init, flaky, 100, k_sweeps=1, seed=3, checkpoint_path=path, verbose=0)
    assert res["status"] == "done"
    np.testing.assert_array_equal(res["theta"], full["theta"])
    assert res["log_Z"] == full["log_Z"]
    assert [r["beta_new"] for r in res["records"]] == [r["beta_new"] for r in full["records"]]
    with pytest.raises(SMCStop):                                         # changed settings refuse the checkpoint
        smc_run(init, mutate, 100, k_sweeps=2, seed=3, checkpoint_path=path, verbose=0)


# ---------------------------------------------------------------------------
# lanes on the driver at a temperature between ladder slots
# ---------------------------------------------------------------------------

def test_lane_mutator_samples_the_requested_temperature():
    pytest.importorskip("jax")
    pytest.importorskip("blackjax")
    import jax.numpy as jnp
    from spased.dev.regional.jax_pt import replica_exchange, _assign_bands
    from spased.dev.jax_smc2 import lane_mutator
    from test_replica_exchange import _linear_band, _gaussian_reference, SMALL
    d, tau, sig = 2, 3.0, 0.3
    log_q, sample = _gaussian_reference(tau, d)
    V = lambda th: -0.5 * jnp.sum(th ** 2) / sig ** 2
    target = {"ndim": d, "V_theta": V, "sample_reference": sample,
              "bands": [_linear_band(1.0, np.zeros(d), np.full(d, sig), log_q, V),
                        _linear_band(0.01, np.zeros(d), np.full(d, tau), log_q, V)]}
    kw = dict(SMALL, local_kernel="hmc", metric="lowrank")
    pilot = replica_exchange(target, num_sweeps=200, rng_seed=4, **kw)
    betas = np.asarray(pilot["betas"])
    bands = _assign_bands(betas, np.asarray(pilot["band_betas"]))
    var = lambda b: 1.0 / (1 / tau ** 2 + b / sig ** 2)
    # a temperature between two slots of one band, where the variance differs from both slots' by > 25%
    pick = None
    for k in range(1, len(betas) - 1):
        bt = float(np.float32(np.sqrt(betas[k] * betas[k + 1])))
        if bands[k] == bands[k + 1] == _assign_bands([bt], pilot["band_betas"])[0] and \
                min(abs(var(bt) - var(betas[k])), abs(var(bt) - var(betas[k + 1]))) > 0.25 * var(bt):
            pick = bt
            break
    if pick is None:
        pytest.skip("pilot ladder too dense for a distinguishing non-slot temperature")

    def run_lanes(start, n, deadline):
        return replica_exchange(target, num_sweeps=n, continue_from=start, exchange=False, trace_every=1,
                                **dict(kw, batch_size=8))

    mut = lane_mutator(pilot, run_lanes, record_sweeps=tuple(range(50, 301, 10)))
    n = 16
    th0 = np.sqrt(var(pick)) * np.random.default_rng(5).standard_normal((n, d))
    out = mut(th0, pick, 300, seed=11, deadline=None)
    assert out["theta"].shape == (n, d) and out["V"].shape == (n,)                 # slot 0 excluded
    assert _assign_bands([pick], pilot["band_betas"])[0] == out["diag"]["band"]
    assert out["diag"]["independence"] == (0.0 < pick <= mut.beta_independence)
    again = mut(th0, pick, 300, seed=11, deadline=None)
    np.testing.assert_array_equal(again["theta"], out["theta"])                    # the seed owns the randomness
    other = mut(th0, pick, 300, seed=12, deadline=None)
    assert not np.array_equal(other["theta"], out["theta"])
    # recorded lane states from sweep 50 on (summaries are theta for this target): the requested temperature's
    # variance, not the borrowed slot's
    x = np.concatenate([out["S_trace"][j] for j in out["S_trace"]] + [other["S_trace"][j] for j in other["S_trace"]])
    v_hat = np.var(x, axis=0).mean()
    v_src = var(out["diag"]["source_beta"])
    assert abs(v_hat - var(pick)) < 0.2 * var(pick), (v_hat, var(pick), v_src)
    assert abs(v_hat - var(pick)) < abs(v_hat - v_src), (v_hat, var(pick), v_src)


# ---------------------------------------------------------------------------
# waste-free SMC (design todo/waste_free_smc_design.md)
# ---------------------------------------------------------------------------

from spased.dev.jax_smc2 import (multinomial_resample, smc_run_wastefree, wastefree_terminal_samples)  # noqa: E402


def test_multinomial_resample_frequencies():
    rng = np.random.default_rng(20)
    logW = normalize_log_weights(np.log([0.5, 0.3, 0.15, 0.05, 1e-12]))
    idx = multinomial_resample(logW, 200000, rng)
    freq = np.bincount(idx, minlength=5) / len(idx)
    np.testing.assert_allclose(freq, np.exp(logW), atol=0.005)
    assert multinomial_resample(logW, 7, rng).shape == (7,)                    # explicit M, not N


def test_systematic_m_of_n_counts_within_one_of_expected():
    logW = normalize_log_weights(np.log(np.random.default_rng(21).random(300)))
    for m in (7, 128, 1000):
        for s in range(20):
            cnt = np.bincount(systematic_resample(logW, np.random.default_rng(s), m), minlength=300)
            assert cnt.sum() == m and np.all(np.abs(cnt - m * np.exp(logW)) < 1 + 1e-9)
    a = systematic_resample(logW, np.random.default_rng(3))                       # default m = N: S1's stream
    np.testing.assert_array_equal(a, systematic_resample(logW, np.random.default_rng(3), 300))


def test_wastefree_seed_and_crossing_diagnostics_and_stage_files(tmp_path):
    from spased.dev.jax_smc2 import wastefree_stage_log
    init, move, _, _ = _gauss_chain_path()
    lab = lambda S, V: (S[:, 0] > 0).astype(int)
    path = str(tmp_path / "wf.pkl")
    M, P = 16, 5
    st = smc_run_wastefree(init, move, M, P, seed=8, labeler=lab, seed_scheme="systematic", log_stages=True,
                           checkpoint_path=path, terminal={"n_seeds": 4, "n_sweeps": 3, "burn": 1}, verbose=0,
                           progress=False)
    assert st["status"] == "done" and st["settings"]["seed_scheme"] == "systematic"
    log = wastefree_stage_log(path)
    assert len(log) == len(st["records"]) + 1 and bool(log[-1]["terminal"])
    for k, (r, z) in enumerate(zip(st["records"], log)):
        np.testing.assert_array_equal(z["seeds"], st["seeds"][k])
        assert sum(r["seed_labels"].values()) == M
        assert r["seed_labels"] == {int(l): int(n) for l, n in zip(*np.unique(lab(z["S"], z["V"])[z["seeds"]],
                                                                               return_counts=True))}
        assert r["crossings"]["changes"] >= r["crossings"]["chains"] >= 0
        assert (r["seeds_post_crossing"] is None) == (k == 0)
    np.testing.assert_array_equal(log[-1]["seeds"], st["terminal"]["seeds"])
    with pytest.raises(SMCStop):                                                  # the scheme is a frozen setting
        smc_run_wastefree(init, move, M, P, seed=8, checkpoint_path=path, labeler=lab,
                          terminal={"n_seeds": 4, "n_sweeps": 3, "burn": 1}, verbose=0, progress=False)


def _gauss_chain_path(d=3, tau=3.0, sig=0.4, m=1.0, rho=0.7):
    """The Gaussian path of _gauss_path with a correlated pi_beta-invariant AR(1) move returning every step."""
    init, _, lnZ = _gauss_path(d, tau, sig, m)

    def move(theta, beta, k, seed, deadline):
        r = np.random.default_rng(seed)
        prec = 1 / tau ** 2 + beta / sig ** 2
        mu, sd = (beta / sig ** 2) * m / prec, 1 / np.sqrt(prec)
        x = np.asarray(theta, float)
        out = []
        for _ in range(int(k)):
            x = mu + rho * (x - mu) + np.sqrt(1 - rho ** 2) * sd * r.standard_normal(x.shape)
            out.append(x)
        th = np.stack(out, 1)
        return {"theta": th, "V": -0.5 * np.sum((th - m) ** 2, -1) / sig ** 2, "S": th}

    post_mean = (1 / sig ** 2) * m / (1 / tau ** 2 + 1 / sig ** 2)
    return init, move, lnZ, post_mean


def test_wastefree_gaussian_path_adaptive_evidence_and_moments():
    """Positive-V convention, adaptive schedule, correlated invariant moves: log Z and the beta = 1 mean."""
    init, move, lnZ, mu1 = _gauss_chain_path()
    runs = [smc_run_wastefree(init, move, 50, 8, seed=s, verbose=0, progress=False) for s in range(10)]
    est = np.array([r["log_Z"] for r in runs])
    assert abs(est.mean() - lnZ) < 4 * est.std(ddof=1) / np.sqrt(len(est)) + 0.05, (est, lnZ)
    means = np.array([r["theta"].mean(0) for r in runs])                          # equal weights after the move
    assert np.all(np.abs(means.mean(0) - mu1) < 0.05), (means.mean(0), mu1)
    assert all(r["theta"].shape == (400, 3) and r["beta"] == 1.0 for r in runs)


def test_wastefree_fixed_schedule_zhat_unbiased():
    """Fixed schedule: Z-hat (not log Z-hat) averages to Z over replicates (Dau & Chopin, Proposition 2)."""
    init, move, lnZ, _ = _gauss_chain_path()
    sched = list(np.r_[np.geomspace(1e-3, 0.5, 12), 1.0])
    est = np.array([smc_run_wastefree(init, move, 40, 5, seed=100 + s, betas=sched, verbose=0,
                                      progress=False)["log_Z"] for s in range(60)])
    ratio = np.exp(est - lnZ)
    assert abs(ratio.mean() - 1) < 4 * ratio.std(ddof=1) / np.sqrt(len(ratio)) + 0.02, (ratio.mean(), ratio.std())


def _mh_chain(logpost_1d, step):
    """Random-walk Metropolis on pi_beta returning every step (rejections repeat states)."""
    def move(theta, beta, k, seed, deadline):
        r = np.random.default_rng(seed)
        x = theta[:, 0].astype(float).copy()
        lp = logpost_1d(x, beta)
        out = []
        for _ in range(int(k)):
            y = x + step * r.standard_normal(len(x))
            ly = logpost_1d(y, beta)
            acc = np.log(r.random(len(x))) < ly - lp
            x[acc], lp[acc] = y[acc], ly[acc]
            out.append(x.copy())
        xs = np.stack(out, 1)
        return {"theta": xs[..., None], "V": _V1(xs), "S": xs[..., None]}
    return move


@pytest.mark.parametrize("modes", [((0.5, -2.0, 0.3), (0.5, 2.0, 0.3)),
                                   ((0.03, -2.0, 1.2), (0.97, 2.0, 0.02))])     # rare on the path, large at beta = 1
def test_wastefree_bimodal_mode_weights(modes):
    global _MODES
    _MODES = modes
    tau = 3.0
    exact = _mode_mass_exact(tau)
    lp = lambda x, b: norm.logpdf(x, 0, tau) + b * _V1(x)

    def init(n, rng):
        x = tau * rng.standard_normal(n)
        return {"theta": x[:, None], "V": _V1(x), "S": x[:, None]}

    # many seeds: a known-answer check of the weighting; seed loss at small M is a screen diagnostic, not tested here
    fr = [float(np.mean(smc_run_wastefree(init, _mh_chain(lp, 0.05), 1000, 4, seed=30 + s, verbose=0,
                                          progress=False)["theta"][:, 0] > 0)) for s in range(4)]
    assert abs(np.mean(fr) - exact) < 0.06, (fr, exact)


def test_wastefree_bookkeeping_and_terminal_phase():
    M, P, d = 6, 4, 2

    def init(n, rng):
        th = rng.standard_normal((n, d))
        return {"theta": th, "V": np.full(n, 7.0), "S": th}

    def frozen(theta, beta, k, seed, deadline):                                  # identity move: repeats its start
        th = np.repeat(np.asarray(theta, float)[:, None], k, 1)
        return {"theta": th, "V": np.full(th.shape[:2], 7.0), "S": th}

    st = smc_run_wastefree(init, frozen, M, P, seed=1, terminal={"n_seeds": 5, "n_sweeps": 12, "burn": 4},
                           terminal_chunk=5, verbose=0, progress=False)
    assert st["status"] == "done" and st["phase"] == "done"
    assert len(st["records"]) == 1 and st["beta"] == 1.0                         # constant V: CESS 1, one step
    assert st["log_Z"] == pytest.approx(7.0)                                     # no terminal increment
    chains = st["theta"].reshape(M, P, d)
    np.testing.assert_array_equal(chains[:, 0], chains[:, -1])                   # seed at position 0, P states
    np.testing.assert_array_equal(st["roots"].reshape(M, P)[:, 0], st["roots"].reshape(M, P)[:, -1])
    assert np.allclose(np.exp(st["logW"]), 1 / (M * P))
    ts = wastefree_terminal_samples(st)
    assert ts["theta"].shape == (5 * 8, d) and ts["complete"]                    # sweeps 5..12 kept per chain
    assert ts["weights"].sum() == pytest.approx(1.0)
    np.testing.assert_array_equal(np.unique(ts["sweep"]), np.arange(5, 13))
    # P = 1: resampling only
    one = smc_run_wastefree(init, frozen, 10, 1, seed=2, verbose=0, progress=False)
    assert one["status"] == "done" and one["theta"].shape == (10, d)


def test_wastefree_interrupted_run_replays_exactly(tmp_path):
    init, move, _, _ = _gauss_chain_path()
    kw = dict(seed=5, terminal={"n_seeds": 10, "n_sweeps": 25, "burn": 10}, terminal_chunk=10, verbose=0,
              progress=False)
    full_path = str(tmp_path / "full.pkl")
    full = smc_run_wastefree(init, move, 20, 4, checkpoint_path=full_path, **kw)
    n_steps = len(full["records"])
    calls = {"n": 0}
    fail_at = {3, n_steps + 3}                     # inside the 3rd tempering move and the 2nd terminal chunk

    def flaky(theta, beta, k, seed, deadline):
        calls["n"] += 1
        return None if calls["n"] in fail_at else move(theta, beta, k, seed, deadline)

    path = str(tmp_path / "part.pkl")
    statuses = []
    for _ in range(5):
        res = smc_run_wastefree(init, flaky, 20, 4, checkpoint_path=path, **kw)
        statuses.append(res["status"])
        if res["status"] == "done":
            break
    assert statuses == ["stopped", "stopped", "done"], statuses
    np.testing.assert_array_equal(res["theta"], full["theta"])
    assert res["log_Z"] == full["log_Z"]
    assert [r["beta_new"] for r in res["records"]] == [r["beta_new"] for r in full["records"]]
    a, b = wastefree_terminal_samples(res, path), wastefree_terminal_samples(full, full_path)
    np.testing.assert_array_equal(a["theta"], b["theta"])
    with pytest.raises(SMCStop):                                                  # changed settings refuse it
        smc_run_wastefree(init, move, 20, 5, checkpoint_path=path, **kw)


def test_lane_chain_mutator_returns_every_sweep_at_the_requested_temperature():
    pytest.importorskip("jax")
    pytest.importorskip("blackjax")
    import jax.numpy as jnp
    from spased.dev.regional.jax_pt import replica_exchange, _assign_bands
    from spased.dev.jax_smc2 import lane_chain_mutator
    from test_replica_exchange import _linear_band, _gaussian_reference, SMALL
    d, tau, sig = 2, 3.0, 0.3
    log_q, sample = _gaussian_reference(tau, d)
    Vf = lambda th: -0.5 * jnp.sum(th ** 2) / sig ** 2
    target = {"ndim": d, "V_theta": Vf, "sample_reference": sample,
              "bands": [_linear_band(1.0, np.zeros(d), np.full(d, sig), log_q, Vf),
                        _linear_band(0.01, np.zeros(d), np.full(d, tau), log_q, Vf)]}
    kw = dict(SMALL, local_kernel="hmc", metric="lowrank")
    pilot = replica_exchange(target, num_sweeps=200, rng_seed=4, **kw)
    betas = np.asarray(pilot["betas"])
    bands = _assign_bands(betas, np.asarray(pilot["band_betas"]))
    var = lambda b: 1.0 / (1 / tau ** 2 + b / sig ** 2)
    pick = None
    for k in range(1, len(betas) - 1):
        bt = float(np.float32(np.sqrt(betas[k] * betas[k + 1])))
        if bands[k] == bands[k + 1] == _assign_bands([bt], pilot["band_betas"])[0] and \
                min(abs(var(bt) - var(betas[k])), abs(var(bt) - var(betas[k + 1]))) > 0.25 * var(bt):
            pick = bt
            break
    if pick is None:
        pytest.skip("pilot ladder too dense for a distinguishing non-slot temperature")

    def run_lanes(start, n, deadline):
        return replica_exchange(target, num_sweeps=n, continue_from=start, exchange=False, trace_every=1,
                                keep_ladder_every=1, **dict(kw, batch_size=8))

    mv = lane_chain_mutator(pilot, run_lanes)
    n, k = 16, 300
    th0 = np.sqrt(var(pick)) * np.random.default_rng(5).standard_normal((n, d))
    out = mv(th0, pick, k, seed=11, deadline=None)
    assert out["theta"].shape == (n, k, d) and out["V"].shape == (n, k) and out["S"].shape == (n, k, d)
    # V and summaries belong to the stored states (summaries are theta for this target)
    np.testing.assert_allclose(out["V"], -0.5 * np.sum(out["theta"].astype(float) ** 2, -1) / sig ** 2, rtol=1e-4)
    np.testing.assert_allclose(out["S"], out["theta"], rtol=1e-5, atol=1e-6)
    again = mv(th0, pick, k, seed=11, deadline=None)
    np.testing.assert_array_equal(again["theta"], out["theta"])                    # the seed owns the randomness
    x = out["theta"][:, 50:].reshape(-1, d).astype(float)
    v_hat = np.var(x, axis=0).mean()
    v_src = var(out["diag"]["source_beta"])
    assert abs(v_hat - var(pick)) < 0.2 * var(pick), (v_hat, var(pick), v_src)
    assert abs(v_hat - var(pick)) < abs(v_hat - v_src), (v_hat, var(pick), v_src)


import os  # noqa: E402

from spased.dev.jax_smc2 import (branch_wastefree, load_smc_checkpoint, wastefree_branch_path,  # noqa: E402
                                 wastefree_stage_log)


def test_wastefree_chain_length_schedule_population_and_evidence(tmp_path):
    """A predetermined schedule: each step's P follows its beta_new, N = M P_k, stage logs carry P; log Z unbiased."""
    init, move, lnZ, mu1 = _gauss_chain_path()
    sched = ((0.0, 3), (0.1, 7))
    path = str(tmp_path / "s.pkl")
    st = smc_run_wastefree(init, move, 20, sched, seed=3, checkpoint_path=path, log_stages=True, verbose=0,
                           progress=False)
    assert st["status"] == "done"
    for r in st["records"]:
        assert r["chain_length"] == (7 if r["beta_new"] >= 0.1 else 3)
    assert any(r["chain_length"] == 3 for r in st["records"]) and st["theta"].shape == (20 * 7, 3)
    assert np.allclose(np.exp(st["logW"]), 1 / (20 * 7)) and len(st["roots"]) == 20 * 7
    logs = wastefree_stage_log(path)
    assert int(logs[0]["P_pop"]) == 3
    for lg, r in zip(logs, st["records"]):
        assert int(lg["P_next"]) == r["chain_length"] and len(lg["V"]) == 20 * int(lg["P_pop"])
    est = np.array([smc_run_wastefree(init, move, 40, sched, seed=50 + s, verbose=0, progress=False)["log_Z"]
                    for s in range(10)])
    assert abs(est.mean() - lnZ) < 4 * est.std(ddof=1) / np.sqrt(len(est)) + 0.05, (est, lnZ)
    with pytest.raises(ValueError):
        smc_run_wastefree(init, move, 20, ((0.1, 3), (0.2, 7)), verbose=0, progress=False)


def test_wastefree_branch_continues_exactly_with_an_interruption(tmp_path):
    """Base run to a branch point, branch with a longer P, interrupted after the switch and resumed == one run with
    that schedule; the base run continued == the fixed-P run (branches share the stream: paired)."""
    init, move, _, _ = _gauss_chain_path()
    B, sched = 0.1, ((0.0, 4), (0.1, 8))
    kw = dict(seed=11, verbose=0, progress=False)
    full = smc_run_wastefree(init, move, 20, sched, checkpoint_path=str(tmp_path / "full.pkl"), **kw)
    fixed = smc_run_wastefree(init, move, 20, 4, checkpoint_path=str(tmp_path / "fixed.pkl"), **kw)
    base_path = str(tmp_path / "base.pkl")
    base = smc_run_wastefree(init, move, 20, 4, checkpoint_path=base_path, branch_at=(B,), stop_at_branch=True, **kw)
    assert base["status"].startswith("stopped: branch") and os.path.exists(wastefree_branch_path(base_path, B))
    assert all(r["beta_new"] < B for r in base["records"])
    br_path = str(tmp_path / "branch.pkl")
    branch_wastefree(wastefree_branch_path(base_path, B), br_path, chain_length=sched)
    calls = {"n": 0}

    def flaky(theta, beta, k, seed, deadline):
        calls["n"] += 1
        return None if calls["n"] == 2 else move(theta, beta, k, seed, deadline)   # inside the 2nd branch move

    res = smc_run_wastefree(init, flaky, 20, sched, checkpoint_path=br_path, **kw)
    assert res["status"] == "stopped"
    res = smc_run_wastefree(init, flaky, 20, sched, checkpoint_path=br_path, **kw)
    assert res["status"] == "done"
    np.testing.assert_array_equal(res["theta"], full["theta"])
    assert res["log_Z"] == full["log_Z"]
    assert [r["chain_length"] for r in res["records"]] == [r["chain_length"] for r in full["records"]]
    cont = smc_run_wastefree(init, move, 20, 4, checkpoint_path=base_path, branch_at=(B,), stop_at_branch=True, **kw)
    assert cont["status"] == "done" and cont["log_Z"] == fixed["log_Z"]
    np.testing.assert_array_equal(cont["theta"], fixed["theta"])


def test_branch_refuses_inconsistent_changes(tmp_path):
    init, move, _, _ = _gauss_chain_path()
    base_path = str(tmp_path / "base.pkl")
    smc_run_wastefree(init, move, 20, 4, seed=2, checkpoint_path=base_path, branch_at=(0.1,), stop_at_branch=True,
                      verbose=0, progress=False)
    bp = wastefree_branch_path(base_path, 0.1)
    with pytest.raises(SMCStop):                                                   # initial P differs
        branch_wastefree(bp, str(tmp_path / "a.pkl"), chain_length=((0.0, 5), (0.1, 8)))
    st = load_smc_checkpoint(bp)
    b_mid = st["records"][-1]["beta_new"]                                          # a completed step's beta
    with pytest.raises(SMCStop):                                                   # changes a completed step's P
        branch_wastefree(bp, str(tmp_path / "b.pkl"), chain_length=((0.0, 4), (b_mid, 8)))
    with pytest.raises(SMCStop):                                                   # beta_end below the branch
        branch_wastefree(bp, str(tmp_path / "c.pkl"), beta_end=st["beta"] / 2)
    branch_wastefree(bp, str(tmp_path / "d.pkl"), chain_length=((0.0, 4), (0.1, 8)))
    with pytest.raises(SMCStop):                                                   # never overwrites
        branch_wastefree(bp, str(tmp_path / "d.pkl"))
