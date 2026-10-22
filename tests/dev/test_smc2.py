"""Tempered SMC on the production kernel (spased.dev.jax_smc2; design todo/smc_screen_design.md).

Known answers for the host bookkeeping (weighted CESS and evidence with unequal incoming weights, several steps without
resampling, float32-representable temperatures with steps below 1e-6, systematic resampling), the loop on a Gaussian
path with analytic ln Z (exact independent mutation), mode weights of 1-D bimodal posteriors with a local mutation
(including a mode that is rare on the path but dominant at beta = 1), exact interrupted-versus-uninterrupted replay,
and the lane mutator on the driver: lanes at a temperature between two ladder slots sample that temperature, not the
borrowed slot's; slot 0 is excluded; the source slot is in the target's band; seeds own the randomness.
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
    from spased.fitting.jax_pt import replica_exchange, _assign_bands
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
