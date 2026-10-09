"""Non-reversible simulated tempering (spased.fitting.jax_st).

Targets with known answers: a Gaussian path with analytic ln Z(beta) (exact
and wrong frozen weights, online weights), a flat path (deterministic lifted
walk: regeneration, tours, cycles), an unequal-weight bimodal posterior
converted from a replica-exchange run, exact stop/resume, the per-chain
leapfrog kernel, the ratio ESS estimator, and a run whose occupancy is flat
while its region fraction is wrong (flagged by its tour count, not by the
occupancy check).
"""
import pickle

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("blackjax")
import jax.numpy as jnp
from jax.scipy.special import logsumexp

from spased.fitting.jax_pt import replica_exchange, _make_hmc_kernel
from spased.fitting.jax_st import (simulated_tempering, st_start_from_pt, bar_log_ratio,
                                   ratio_ess, _cluster_ess)
from test_replica_exchange import (_linear_band, _gaussian_reference,
                                   _bimodal_parametric_target, SMALL)


def _gauss_target(d=3, tau=2.0, sig=0.25, flat=False):
    """q = N(0, tau^2), V = -|x|^2 / (2 sig^2) (or 0): pi_beta = N(0,
    tau2(beta)), ln Z(beta) = d/2 ln(tau2(beta) / tau^2). One band in the
    coordinates u = x / sig."""
    log_q, sample = _gaussian_reference(tau, d)
    V = (lambda th: 0.0 * jnp.sum(th)) if flat else (lambda th: -0.5 * jnp.sum(th ** 2) / sig ** 2)
    band = _linear_band(1.0, np.zeros(d), np.full(d, sig), log_q, V)
    target = {"ndim": d, "V_theta": V, "sample_reference": sample, "bands": [band]}
    if flat:
        tau2 = lambda b: tau ** 2 + 0.0 * np.asarray(b)
    else:
        tau2 = lambda b: 1.0 / (1.0 / tau ** 2 + np.asarray(b) / sig ** 2)
    logz = lambda b: 0.5 * d * np.log(tau2(b) / tau ** 2)
    return target, tau2, logz, sig


def _manual_start(betas, c, M, tau2, sig, d, seed=0, theta=None):
    """A start with exact draws at each chain's level, step size and
    integration time scaled to the level's width in the band coordinates."""
    K = len(betas)
    sd_u = np.sqrt(tau2(betas)) / sig
    lev = np.round(np.arange(M) * (K - 1) / max(M - 1, 1)).astype(int)
    rng = np.random.default_rng(seed)
    if theta is None:
        theta = rng.standard_normal((M, d)) * np.sqrt(tau2(betas[lev]))[:, None]
    return {"betas": np.asarray(betas, float), "c": np.asarray(c, float),
            "step_size": 0.4 * sd_u, "T_hmc": 1.5 * sd_u,
            "band_of_level": np.where(np.asarray(betas) > 0, 0, -1),
            "independence": np.zeros(K, bool),
            "metric": {"sig": np.ones((K, d), np.float32), "U": np.zeros((K, d, 1), np.float32),
                       "s": np.zeros((K, 1), np.float32)},
            "sd_ref": np.ones(d), "band_betas": np.array([1.0]), "ndim": d,
            "settings": {"local_kernel": "hmc", "hmc_length": "nuts", "hmc_length_scale": 1.0,
                         "hmc_jitter": 0.5, "n_local": 1, "max_tree_depth": 6},
            "theta": np.asarray(theta, np.float32), "level": lev,
            "direction": np.where(np.arange(M) % 2 == 0, 1, -1), "start_info": {}}


BETAS = np.concatenate([[0.0], np.geomspace(0.002, 1.0, 11)])
RUN = dict(batch_size=8, keep_every=1, verbose=0)


def _top_moments(res):
    n = np.sum(res["top_count"])
    mu = np.sum(res["top_sum"], axis=0) / n
    return mu, np.sum(res["top_sumsq"], axis=0) / n - mu ** 2


def test_exact_weights_uniform_occupancy_and_moments():
    target, tau2, logz, sig = _gauss_target()
    start = _manual_start(BETAS, logz(BETAS) - logz(0.0), 8, tau2, sig, 3)
    res = simulated_tempering(target, start, weight_rounds=(), validate_sweeps=128,
                              num_sweeps=1500, rng_seed=1, **RUN)
    assert res["validation"]["passed"], res["validation"]["reasons"]
    K = len(BETAS)
    occ = np.bincount(res["level"].ravel(), minlength=K) / res["level"].size * K
    assert occ.min() > 0.5 and occ.max() < 1.6, occ
    mu, var = _top_moments(res)
    np.testing.assert_allclose(var, tau2(1.0), rtol=0.2)
    assert np.all(np.abs(mu) < 0.1)
    assert res["tours"] >= 10 and not res["exploration_unresolved"], res["unresolved_reasons"]


def test_wrong_weights_skew_occupancy_but_keep_the_target():
    """+3 nats at a middle level: that level is visited ~e^-3 as often, the
    frozen validation fails (no extension allowed: weights_unsettled), and
    the beta = 1 draws are still exact."""
    target, tau2, logz, sig = _gauss_target()
    K = len(BETAS)
    c = logz(BETAS) - logz(0.0)
    c[K // 2] += 3.0
    res = simulated_tempering(target, _manual_start(BETAS, c, 8, tau2, sig, 3),
                              weight_rounds=(), validate_sweeps=256, max_extensions=0,
                              num_sweeps=1500, rng_seed=2, **RUN)
    occ = np.bincount(res["level"].ravel(), minlength=K) / res["level"].size * K
    assert occ[K // 2] < 0.3, occ
    v = res["validation"]
    assert not v["passed"] and res["weights_unsettled"]
    assert v["log_occupancy_implied"][K // 2] < np.log(0.3)
    assert any("weights_unsettled" in r for r in res["unresolved_reasons"])
    _, var = _top_moments(res)
    np.testing.assert_allclose(var, tau2(1.0), rtol=0.2)


@pytest.mark.parametrize("method", ["bar", "sa"])
def test_online_weights_reach_the_analytic_normalizers(method):
    """From weights 1 nat off per level: BAR rounds (pooled visits per level)
    and occupancy SA both reach the analytic ln Z; the weights freeze at the
    last round's BAR estimate / Polyak mean."""
    target, tau2, logz, sig = _gauss_target()
    truth = logz(BETAS) - logz(0.0)
    rng = np.random.default_rng(3)
    c0 = truth + rng.normal(0.0, 1.0, len(BETAS))
    c0[0] = 0.0
    rounds = (64, 128, 256) if method == "bar" else (256, 512, 1024)
    res = simulated_tempering(target, _manual_start(BETAS, c0, 8, tau2, sig, 3),
                              weight_rounds=rounds, weight_method=method, validate_sweeps=256,
                              num_sweeps=10, rng_seed=3, **RUN)
    err = np.abs(res["c"] - truth)
    assert err.max() < 0.5, err
    adapt = [r for r in res["rounds"] if r["kind"] == "adapt"]
    assert adapt[-1]["frozen"]
    if method == "sa":
        assert np.allclose(res["c"], adapt[-1]["c_polyak"] - adapt[-1]["c_polyak"][0])
    else:
        np.testing.assert_allclose(res["c"], adapt[-1]["c_bar"])
        assert adapt[-1]["bar_samples"].min() > 0
    assert res["validation"]["passed"], res["validation"]["reasons"]


def test_bar_weights_survive_chains_slower_than_the_ladder():
    """Chains that cannot cross the ladder during adaptation (tiny step
    sizes): BAR rounds keep good starting weights good, since every visited
    state is a draw from its level, provided the strongly correlated visits
    are weighted by their effective sample size (unweighted, they swamp the
    conversion samples: 0.75 nat here, and above 0.5 nat in about a third
    of seeds in a numpy replica); occupancy SA moves the weights by
    following where the chains happen to be (N3a on the TNG galaxy)."""
    target, tau2, logz, sig = _gauss_target()
    truth = logz(BETAS) - logz(0.0)
    errs = {}
    rng = np.random.default_rng(9)
    # conversion samples, as st_start_from_pt stores them: 40 exact draws per level
    pt_V = np.stack([-0.5 * np.sum((rng.standard_normal((40, 3)) * np.sqrt(tau2(b))) ** 2, 1)
                     / sig ** 2 for b in BETAS], 1)
    for method in ("bar", "sa"):
        start = _manual_start(BETAS, truth, 8, tau2, sig, 3)
        start["step_size"] = start["step_size"] * 0.05          # very slow local moves,
        start["T_hmc"] = start["T_hmc"] * 0.05                  # same leapfrog count
        start["pt_V"] = pt_V
        res = simulated_tempering(target, start, weight_rounds=(32, 64), weight_method=method,
                                  validate_sweeps=0, num_sweeps=1, rng_seed=8, **RUN)
        errs[method] = np.max(np.abs(res["c"] - truth))
    assert errs["bar"] < 0.5, errs
    assert errs["sa"] > errs["bar"], errs


def test_flat_path_lifted_walk_regenerations_and_tours():
    """V = 0 with exact (zero) weights: every level move is accepted, so each
    chain runs a deterministic lifted walk with period 2K; every completed
    regeneration cycle lasts 2K sweeps and reaches beta = 1, tours are 2K
    apart, and regenerations happen exactly at sweeps that start at (0, -1)."""
    target, tau2, logz, sig = _gauss_target(flat=True)
    K = len(BETAS)
    res = simulated_tempering(target, _manual_start(BETAS, np.zeros(K), 6, tau2, sig, 3),
                              weight_rounds=(), validate_sweeps=0, num_sweeps=10 * K,
                              rng_seed=4, min_tours=1, **RUN)
    lp, prop, lev = res["level_p"], res["proposed"], res["level"]
    start_lev = np.vstack([lev[:1] * 0 - 1, lev[:-1]])     # level at each sweep's start (row 0 unknown)
    valid = (start_lev[1:] + prop[1:] >= 0) & (start_lev[1:] + prop[1:] < K)
    assert np.all(lp[1:][valid] == 1.0)
    cyc = res["cycles"]
    assert len(cyc) > 0 and np.all(cyc[:, 2] - cyc[:, 1] == 2 * K) and np.all(cyc[:, 3] == 1)
    assert res["round_trips"] == len(cyc)
    tr = res["tour_records"]
    for ch in np.unique(tr[:, 0]):
        assert np.all(np.diff(tr[tr[:, 0] == ch, 1]) == 2 * K)
    # regenerations at sweeps whose start state is (0, -1)
    d = res["direction"]
    for ch in range(res["n_chains"]):
        atom = np.flatnonzero((lev[:-1, ch] == 0) & (d[:-1, ch] == -1)) + 1
        starts = set(cyc[cyc[:, 0] == ch, 1]) | set(cyc[cyc[:, 0] == ch, 2])
        assert starts <= set(atom.tolist())
        assert len(atom) - len(cyc[cyc[:, 0] == ch]) in (0, 1)   # the open last cycle


def test_bimodal_from_replica_exchange():
    """Unequal-weight bimodal posterior: replica-exchange warmup (fixed-length
    HMC), conversion (BAR weights, level subset, warmup-end states), weight
    adaptation, validation, production; beta = 1 recovers the mode weights.
    Two bands mixed in one batch (shared parametric kernel)."""
    target, p1, means = _bimodal_parametric_target()
    pt = replica_exchange(target, num_sweeps=5, rng_seed=1, local_kernel="hmc", **SMALL)
    we = pt["warmup_end"]
    assert we is not None and np.allclose(we["betas"], pt["betas"])
    assert np.all(np.isfinite(we["V"][1:]))
    start = st_start_from_pt(pt, n_chains=8, verbose=False)
    assert start["start_info"]["state_source"] == "warmup_end"
    assert start["betas"][0] == 0.0 and start["betas"][-1] == 1.0
    assert set(start["start_info"]["pt_slots"]) <= set(range(len(pt["betas"])))
    res = simulated_tempering(target, start, weight_rounds=(64, 128, 256), validate_sweeps=128,
                              num_sweeps=3000, rng_seed=5, **RUN)
    assert res["validation"]["passed"], res["validation"]["reasons"]
    x = res["samples"]
    in1 = x.mean(axis=1) > 0
    assert abs(in1.mean() - p1) < 0.08, (in1.mean(), p1)
    np.testing.assert_allclose(x[in1].mean(axis=0), means[0], atol=0.08)
    np.testing.assert_allclose(x[~in1].mean(axis=0), means[1], atol=0.08)
    assert res["tours"] >= 20


def test_conversion_weights_and_edges():
    """BAR weights from a replica-exchange warmup match the analytic ln Z;
    kept edges respect the rejection target; an unreachable target flags
    the edges."""
    target, tau2, logz, sig = _gauss_target()
    # a longer last warmup phase: the weights come from its V records (SMALL's
    # 32 sweeps leave 24 correlated draws per slot, ~0.5-1 nat at the endpoint)
    pt = replica_exchange(target, num_sweeps=5, rng_seed=2, local_kernel="hmc",
                          **{**SMALL, "step_adapt_sweeps": 256})
    start = st_start_from_pt(pt, n_chains=8, verbose=False)
    assert start["start_info"]["n_weight_sweeps"] == 192
    truth = logz(start["betas"]) - logz(0.0)
    assert abs(start["c"][-1] - truth[-1]) < 1.0, (start["c"][-1], truth[-1])
    e = start["start_info"]["edges"]
    ok = np.setdiff1d(np.arange(len(e["rejection"])), e["over_threshold"])
    assert np.all(e["rejection"][ok] <= 0.5 + 1e-9)
    tight = st_start_from_pt(pt, n_chains=8, edge_rejection=1e-3, verbose=False)
    assert len(tight["start_info"]["edges"]["over_threshold"]) > 0
    assert len(tight["betas"]) == len(pt["betas"])          # every slot kept


def test_stop_and_resume_is_exact(tmp_path):
    target, tau2, logz, sig = _gauss_target()
    kw = dict(weight_rounds=(16, 32), validate_sweeps=16, max_extensions=0, **RUN)
    start = _manual_start(BETAS, logz(BETAS) - logz(0.0) + 0.5, 8, tau2, sig, 3)
    full = simulated_tempering(target, start, num_sweeps=40, rng_seed=6, **kw)
    path = str(tmp_path / "st.pkl")
    r1 = simulated_tempering(target, start, num_sweeps=40, rng_seed=6, stop_after_sweeps=20,
                             checkpoint_path=path, **kw)
    assert r1["stopped_early"] and r1["state"]["phase"] == "warmup"
    with open(path, "rb") as f:
        ck = pickle.load(f)
    r2 = simulated_tempering(target, continue_from=ck, num_sweeps=40, stop_after_sweeps=60, **kw)
    assert r2["state"]["phase"] == "production" and len(r2["V"]) == 16
    r3 = simulated_tempering(target, continue_from=r2, num_sweeps=24, **kw)
    for k in ("V", "level", "direction", "level_p", "top_sum"):
        np.testing.assert_array_equal(r3[k], full[k])
    np.testing.assert_array_equal(r3["c"], full["c"])
    assert r3["tours"] == full["tours"]
    # continuing twice from one in-memory result gives the same run
    r3b = simulated_tempering(target, continue_from=r2, num_sweeps=24, **kw)
    np.testing.assert_array_equal(r3b["V"], r3["V"])


def test_per_chain_leapfrog_kernel_matches_the_batch_kernel():
    target, tau2, logz, sig = _gauss_target()
    band, V = target["bands"][0], target["V_theta"]
    k_b = _make_hmc_kernel(band, None, V, 1, jnp.float32)
    k_l = _make_hmc_kernel(band, None, V, 1, jnp.float32, per_lane=True)
    n, d = 4, 3
    keys = jax.random.split(jax.random.PRNGKey(0), n)
    th = jnp.asarray(np.random.default_rng(0).standard_normal((n, d)) * 0.2, jnp.float32)
    eps = jnp.full(n, 0.3, jnp.float32)
    b = jnp.ones(n, jnp.float32)
    met = (jnp.ones((n, d)), jnp.zeros((n, d, 1)), jnp.zeros((n, 1)))
    out_b = k_b(keys, th, eps, b, jnp.asarray(5, jnp.int32), *met)
    out_l = k_l(keys, th, eps, b, jnp.full(n, 5, jnp.int32), *met)
    for x, y in zip(out_b, out_l):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=1e-5, atol=1e-6)
    out = k_l(keys, th, eps, b, jnp.asarray([1, 2, 7, 3], jnp.int32), *met)
    np.testing.assert_array_equal(np.asarray(out[2]), [1, 2, 7, 3])


def test_bar_and_ratio_estimator():
    rng = np.random.default_rng(0)
    # BAR between N(0, 1) and N(0, s^2) unnormalized as exp(-x^2 / 2s^2): ln Z1/Z0 = ln s
    s = 0.5
    x0, x1 = rng.standard_normal(4000), s * rng.standard_normal(4000)
    w = lambda x: -0.5 * x ** 2 / s ** 2 + 0.5 * x ** 2
    assert abs(bar_log_ratio(w(x0), w(x1)) - np.log(s)) < 0.03
    # equal weights change nothing; cluster ESS: independent draws ~ n, draws
    # frozen within clusters ~ the number of clusters, one cluster counts once
    assert abs(bar_log_ratio(w(x0), w(x1), a0=np.full(4000, 0.1), a1=np.full(4000, 0.1))
               - bar_log_ratio(w(x0), w(x1))) < 1e-9
    cl = np.repeat(np.arange(8), 500)
    assert 2000 < _cluster_ess(x0, cl) <= 4000
    assert 4 < _cluster_ess(np.repeat(rng.standard_normal(8), 500), cl) < 20
    assert _cluster_ess(x0, np.zeros(4000)) == 1.0
    # ratio estimator: variable and empty blocks, AR(1) signal; its variance
    # estimate against the replicate variance of the mean
    est, means = [], []
    for _ in range(150):
        T = 1500
        cnt = rng.poisson(0.3, size=T)
        cnt[300:420] = 0                                  # an empty stretch
        e, sums, sq = 0.0, np.zeros(T), np.zeros(T)
        for t in range(T):
            e = 0.8 * e + 0.6 * rng.standard_normal()
            xs = e + 0.5 * rng.standard_normal(cnt[t])
            sums[t], sq[t] = xs.sum(), (xs ** 2).sum()
        o = ratio_ess(np.arange(1, T + 1), cnt, sums[:, None], sq[:, None], 25)
        est.append(o["var_mu"][0])
        means.append(o["mu"][0])
    assert o["empty_blocks"] >= 1
    ratio = np.mean(est) / np.var(means)
    assert 0.6 < ratio < 1.4, ratio


def test_flat_occupancy_does_not_validate_region_occupancy():
    """Two symmetric, well-separated modes; every chain starts in the + mode
    and the run is too short for any chain to go from the reference to the
    cold levels. By symmetry the full path's normalizers are the restricted
    (one-mode) path's up to a constant, so exact weights, and the uniform
    occupancy they give, are the same whether or not the chains ever reach
    the other mode; yet every cold-level draw is in the + mode (truth: half).
    The run is flagged by its tour count, not by its weights or occupancy."""
    d, tau, sig, a = 2, 2.0, 0.1, 2.5
    log_q, sample = _gaussian_reference(tau, d)
    mu = jnp.asarray([[a, a], [-a, -a]], jnp.float32)
    V = lambda th: logsumexp(-0.5 * jnp.sum((th - mu) ** 2, axis=1) / sig ** 2) - jnp.log(2.0)
    band = _linear_band(1.0, np.zeros(d), np.full(d, sig), log_q, V)
    target = {"ndim": d, "V_theta": V, "sample_reference": sample, "bands": [band]}
    betas = np.concatenate([[0.0], np.geomspace(0.01, 1.0, 39)])
    K = len(betas)
    tau2 = lambda b: 1.0 / (1.0 / tau ** 2 + np.asarray(b) / sig ** 2)
    # ln Z of one mode (with V's -ln 2): the same for both modes; above beta ~ 0.01 the
    # modes are separate, so the full path's ln Z is this + ln 2 (and 0 at beta = 0)
    m2 = 2 * a ** 2
    lz = lambda b: (0.5 * d * np.log(tau2(b) / tau ** 2) - np.asarray(b) * np.log(2.0)
                    - 0.5 * m2 * np.asarray(b) / sig ** 2 * (1 - np.asarray(b) * tau2(b) / sig ** 2))
    M = 16
    lev = np.round(np.arange(M) * (K - 1) / (M - 1)).astype(int)
    th = np.zeros((M, d)) + (a * (betas[lev] / sig ** 2) * tau2(betas[lev]))[:, None]
    c = lz(betas) - lz(0.0) + np.log(2.0) * (betas > 0)
    start = _manual_start(betas, c, M, tau2, sig, d, theta=th)
    # cold levels: beta >= 0.6 (index >= 34), where the modes cannot exchange states.
    # 30 sweeps in all: a chain needs >= 34 to climb there from the reference (and
    # 39 to reach beta = 1), while the chain starting at beta = 1 is still at a
    # level >= 37 when production starts (2 validation sweeps)
    cold = int(np.argmax(betas >= 0.6))
    res = simulated_tempering(target, start, weight_rounds=(), validate_sweeps=2,
                              num_sweeps=28, keep_ladder_every=1, rng_seed=7, **RUN)
    # given weights are never adapted (the 2-sweep validation fails: no extension)
    np.testing.assert_allclose(res["c"], c)
    assert len(res["level"]) == 28 and [r["kind"] for r in res["rounds"]] == ["validate"]
    L, X = res["ladder_levels"], res["ladder_samples"]      # (sweeps, M), (sweeps, M, d)
    x = X[L >= cold]
    assert len(x) > 0 and np.all(x.mean(axis=1) > 0)
    assert res["tours"] == 0 and res["exploration_unresolved"]
    assert any("tours" in r for r in res["unresolved_reasons"])
