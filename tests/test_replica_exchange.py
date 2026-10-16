"""Adaptive non-reversible replica exchange (spased.fitting.jax_pt).

Correctness on targets with known answers: region probabilities of an
unequal-weight bimodal posterior and of a spatially coupled field (separated
far beyond what NUTS crosses), moments of a correlated Gaussian, exchanges
between replicas in different preconditioner coordinates, ladder
respacing, checkpoint continuation; then scene-model smoke tests. Only the
production configuration (fixed-length HMC, low-rank metric, slice moves)
is covered; NUTS-only, MAMS, hmc_length="adapt", tempered transitions,
photometric shared coupling and re-estimation lost their tests on
2026-10-09 (see git history).
"""
import pickle

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("blackjax")
import jax.numpy as jnp
from jax.scipy.special import logsumexp
from scipy.stats import norm

from spased.fitting.jax_pt import replica_exchange, _respace_ladder


def _linear_band(beta, shift, scale, log_q, V):
    """A preconditioner band theta = shift + scale * u (constant Jacobian)."""
    shift = jnp.asarray(shift, dtype=jnp.float32)
    scale = jnp.asarray(scale, dtype=jnp.float32)
    to_theta = lambda u: shift + scale @ u if scale.ndim == 2 else shift + scale * u
    if scale.ndim == 2:
        inv = jnp.asarray(np.linalg.inv(np.asarray(scale)), dtype=jnp.float32)
        to_u = lambda th: inv @ (th - shift)
    else:
        to_u = lambda th: (th - shift) / scale
    return {"beta": beta, "to_u": to_u, "to_theta": to_theta,
            "log_ref": lambda u: log_q(to_theta(u)), "V": lambda u: V(to_theta(u))}


def _gaussian_reference(tau, d):
    log_q = lambda th: -0.5 * jnp.sum(th**2) / tau**2
    sample = lambda rng, n: tau * rng.standard_normal((n, d))
    return log_q, sample


SMALL = dict(warmup_rounds=(16, 32, 64), step_adapt_sweeps=32, batch_size=16,
             max_tree_depth=5, keep_every=1, verbose=0)


def test_respace_ladder_equalizes_rejection():
    betas = np.array([0.0, 0.01, 0.1, 1.0])
    new = _respace_ladder(betas, np.array([0.6, 0.2, 0.1]), 4)
    np.testing.assert_allclose(new, [0.0, 0.005, 0.01, 1.0], rtol=1e-12)
    # interpolation in ln beta above the first interval
    new = _respace_ladder(betas, np.array([0.1, 0.4, 0.1]), 3)
    np.testing.assert_allclose(new, [0.0, np.sqrt(0.01 * 0.1), 1.0], rtol=1e-12)


def _parametric(band, shift, scale, log_q, V):
    """Attach the parametric form of a diagonal linear band (its arrays as an
    argument), as scene targets provide it."""
    P = {"shift": jnp.asarray(shift, jnp.float32), "scale": jnp.asarray(scale, jnp.float32)}
    th = lambda u, P: P["shift"] + P["scale"] * u
    band["parametric"] = {"P": P, "signature": ("diag-linear", len(shift)),
                          "to_theta": th, "to_u": lambda x, P: (x - P["shift"]) / P["scale"],
                          "log_ref": lambda u, P: log_q(th(u, P)),
                          "V": lambda u, P: V(th(u, P)),
                          "tempered": lambda u, b, P: log_q(th(u, P)) + b * V(th(u, P))}
    return band


def _bimodal_parametric_target():
    d, tau, sig = 3, 2.0, 0.25
    mu = np.array([[1.5, 1.5, 1.5], [-1.2, -1.2, -1.2]])
    w = np.array([0.4, 0.6])
    log_q, sample = _gaussian_reference(tau, d)
    mu_j = jnp.asarray(mu, dtype=jnp.float32)
    lw_j = jnp.asarray(np.log(w), dtype=jnp.float32)
    V = lambda th: logsumexp(lw_j - 0.5 * jnp.sum((th - mu_j)**2, axis=1) / sig**2)
    z = np.zeros(d)
    bands = [_parametric(_linear_band(1.0, z, np.full(d, sig), log_q, V), z,
                         np.full(d, sig), log_q, V),
             _parametric(_linear_band(0.01, z, np.full(d, tau), log_q, V), z,
                         np.full(d, tau), log_q, V)]
    target = {"ndim": d, "V_theta": V, "sample_reference": sample, "bands": bands}
    # exact posterior region weights: w_k N(mu_k; 0, tau^2 + sig^2) per dimension
    mass = w * np.prod(norm.pdf(mu, scale=np.sqrt(tau**2 + sig**2)), axis=1)
    shrink = (1 / sig**2) / (1 / sig**2 + 1 / tau**2)
    return target, mass[0] / mass.sum(), shrink * mu


def _all_groups(res):
    return ([g for rd in res["rounds"] for sw in rd["trace"]["groups"] for g in sw]
            + [g for sw in res["groups"] for g in sw])


def test_one_compiled_kernel_for_all_bands():
    """Two well-separated modes with weights ~1/3 / 2/3; the hot and cold
    bands use different coordinates that differ only in their arrays, so one
    kernel per kernel kind and batch size serves both, and batches of
    consecutive temperatures mix the bands (each replica selects its band's
    arrays). The beta = 1 stream recovers the weights and the within-mode
    means; without sharing, every band compiles its own kernel."""
    target, p1, means = _bimodal_parametric_target()
    res = replica_exchange(target, num_sweeps=3000, rng_seed=1, **SMALL)
    assert res["settings"]["shared_kernel"]
    x = res["samples"]
    in1 = x.mean(axis=1) > 0
    assert res["round_trips"] >= 30, res["round_trips"]
    assert abs(in1.mean() - p1) < 0.07, (in1.mean(), p1)
    np.testing.assert_allclose(x[in1].mean(axis=0), means[0], atol=0.05)
    np.testing.assert_allclose(x[~in1].mean(axis=0), means[1], atol=0.05)
    # the replica count follows the rule from the last ladder round
    last = [r for r in res["rounds"] if r["respaced"]][-1]
    assert res["n_replicas"] == last["n_replicas_next"]
    assert res["n_replicas"] == int(np.clip(np.ceil(last["Lambda"] / 0.3) + 1, 4, 256))
    assert set(np.unique(res["band_of_slot"][1:])) == {0, 1}
    assert not res["exploration_unresolved"]
    g = _all_groups(res)
    assert sum(t[5] for t in g) <= len({t[1] for t in g})   # one compile per batch size
    # equal batches of consecutive temperatures, across the band boundary
    sizes = [t[1] for t in res["groups"][-1]]
    assert len(sizes) == int(np.ceil((res["n_replicas"] - 1) / SMALL["batch_size"]))
    assert len(set(sizes)) == 1
    # fixed-length HMC (NUTS calibration + HMC): still one kernel per kind and size
    t_h, _, _ = _bimodal_parametric_target()
    res_h = replica_exchange(t_h, num_sweeps=20, rng_seed=1, local_kernel="hmc", **SMALL)
    assert res_h["settings"]["shared_kernel"]
    g = _all_groups(res_h)
    assert sum(t[5] for t in g) <= 2 * len({t[1] for t in g})
    # sharing off: one kernel per band
    t2, _, _ = _bimodal_parametric_target()
    res2 = replica_exchange(t2, num_sweeps=20, rng_seed=1, shared_kernel=False, **SMALL)
    assert not res2["settings"]["shared_kernel"]
    g2 = _all_groups(res2)
    assert sum(t[5] for t in g2) >= len({(t[0], t[1]) for t in g2})


def test_correlated_gaussian_moments():
    """Gaussian posterior with correlation 0.9: mean and covariance at beta = 1
    (fixed-length HMC with the adapted low-rank metric, as in production)."""
    kernel, metric = "hmc", "lowrank"
    d, tau = 4, 3.0
    rng = np.random.default_rng(0)
    C = 0.09 * (0.1 * np.eye(d) + 0.9 * np.ones((d, d)))
    m = rng.normal(size=d)
    P_like = np.linalg.inv(C)
    cov = np.linalg.inv(P_like + np.eye(d) / tau**2)
    mean = cov @ P_like @ m
    log_q, sample = _gaussian_reference(tau, d)
    P_j, m_j = jnp.asarray(P_like, jnp.float32), jnp.asarray(m, jnp.float32)
    V = lambda th: -0.5 * (th - m_j) @ P_j @ (th - m_j)
    L = np.linalg.cholesky(cov)
    target = {"ndim": d, "V_theta": V, "sample_reference": sample,
              "bands": [_linear_band(1.0, mean, L, log_q, V),
                        _linear_band(0.01, np.zeros(d), np.full(d, tau), log_q, V)]}
    res = replica_exchange(target, num_sweeps=2000, rng_seed=2, local_kernel=kernel,
                           metric=metric, **SMALL)
    if kernel != "nuts":
        assert np.all(res["hmc_steps"][:, 1:] > 0)
        assert np.all(res["n_leapfrog"][:, 1:] == res["hmc_steps"][:, 1:])
    if metric != "fixed":
        assert any(r["metric_updated"] for r in res["rounds"])
        assert res["state"]["metric"]["version"] >= 1
        assert not np.allclose(res["state"]["metric"]["sig"][1:], 1.0)
    assert res["local_change"].shape == (2000, res["n_replicas"], 4)
    assert res["kernel_change"].shape == (2000, res["n_replicas"], 4)
    # no slice moves and no independence proposals at beta = 1: the kernel's
    # displacement is the whole local update there
    np.testing.assert_allclose(res["kernel_change"][:, -1], res["local_change"][:, -1],
                               atol=1e-4)   # host float64 vs device float32 summaries
    x = res["samples"]
    sd = np.sqrt(np.diag(cov))
    assert np.all(np.abs(x.mean(axis=0) - mean) < 0.15 * sd)
    np.testing.assert_allclose(np.cov(x.T), cov, atol=0.15 * sd.max()**2)


def _field_target(n=4, lam=4.0, kappa=0.5, a=(0.6, -0.4), s=0.05):
    """n x n field with a proper GMRF prior; bimodal likelihood on its mean."""
    m = n * n
    Lg = np.zeros((m, m))
    for i in range(n):
        for j in range(n):
            k = i * n + j
            for di, dj in ((0, 1), (1, 0)):
                if i + di < n and j + dj < n:
                    k2 = (i + di) * n + j + dj
                    Lg[k, k] += 1
                    Lg[k2, k2] += 1
                    Lg[k, k2] -= 1
                    Lg[k2, k] -= 1
    Q = lam * Lg + kappa * np.eye(m)
    Lc = np.linalg.cholesky(np.linalg.inv(Q))
    Q_j = jnp.asarray(Q, jnp.float32)
    a_j = jnp.asarray(a, jnp.float32)
    log_q = lambda th: -0.5 * th @ Q_j @ th
    V = lambda th: logsumexp(-0.5 * (jnp.mean(th) - a_j)**2 / s**2)
    sample = lambda rng, k: rng.standard_normal((k, m)) @ Lc.T
    v = 1.0 / (m * kappa)                  # prior variance of the mean (Q 1 = kappa 1)
    mass = norm.pdf(np.asarray(a), scale=np.sqrt(v + s**2))
    return log_q, V, sample, m, mass[0] / mass.sum()


def test_spatially_coupled_field_region_probability():
    kernel = "hmc"
    log_q, V, sample, m, p1 = _field_target()
    target = {"ndim": m, "V_theta": V, "sample_reference": sample,
              "bands": [_linear_band(1.0, np.zeros(m), np.full(m, 0.3), log_q, V)],
              "summary_matrix": np.full((m, 1), 1.0 / m), "summary_names": ["mean"]}
    res = replica_exchange(target, num_sweeps=3000, rng_seed=3, local_kernel=kernel, **SMALL)
    in1 = res["samples"].mean(axis=1) > 0.1
    assert res["round_trips"] >= 30, res["round_trips"]
    assert abs(in1.mean() - p1) < 0.07, (in1.mean(), p1)
    assert res["top_summaries"].shape == (3000, 1)
    assert res["summaries"].shape == (600, res["n_replicas"], 1)


def test_slice_moves_with_fused_observation():
    """With slice moves, the local kernels return V and the summaries at the
    end state (V from the slice moves' last accepted evaluation; slot 0 from
    the observer): the stored V matches V_theta at the stored states, and the
    field's region probability is unchanged."""
    log_q, V, sample, m, p1 = _field_target()
    P = np.zeros((3, m), np.float32)
    P[0] = 1.0 / np.sqrt(m)
    P[1, :m // 2] = 1.0
    P[2, m // 2:] = 1.0
    slice_cfg = {"patterns": jnp.asarray(P), "n_per": 2, "width": jnp.float32(0.3),
                 "max_steps": 8, "lo": jnp.full(m, -1e6, jnp.float32),
                 "hi": jnp.full(m, 1e6, jnp.float32), "phys_log_ref": log_q}
    target = {"ndim": m, "V_theta": V, "sample_reference": sample, "slice": slice_cfg,
              "bands": [_linear_band(1.0, np.zeros(m), np.full(m, 0.3), log_q, V)],
              "summary_matrix": np.full((m, 1), 1.0 / m), "summary_names": ["mean"]}
    res = replica_exchange(target, num_sweeps=3000, rng_seed=5, local_kernel="hmc", **SMALL)
    th, Vs = np.asarray(res["state"]["theta"]), np.asarray(res["state"]["V"])
    V_ref = np.array([float(V(jnp.asarray(t))) for t in th])
    np.testing.assert_allclose(Vs, V_ref, rtol=1e-4, atol=1e-3)
    in1 = res["samples"].mean(axis=1) > 0.1
    assert abs(in1.mean() - p1) < 0.07, (in1.mean(), p1)


def test_shared_slice_moves_keep_the_posterior():
    """A3b's +S: a second slice sweep along 'shared' coordinates (full V, after the spatial
    patterns) keeps a correlated Gaussian posterior's moments at beta = 1, and the stored V
    (from the shared sweep's last evaluation) matches V_theta at the stored states."""
    d, tau = 4, 3.0
    rng = np.random.default_rng(0)
    C = 0.09 * (0.1 * np.eye(d) + 0.9 * np.ones((d, d)))
    m = rng.normal(size=d)
    P_like = np.linalg.inv(C)
    cov = np.linalg.inv(P_like + np.eye(d) / tau**2)
    mean = cov @ P_like @ m
    log_q, sample = _gaussian_reference(tau, d)
    P_j, m_j = jnp.asarray(P_like, jnp.float32), jnp.asarray(m, jnp.float32)
    V = lambda th: -0.5 * (th - m_j) @ P_j @ (th - m_j)
    P = np.zeros((2, d), np.float32)
    P[0, 1:] = 1.0                                 # 'spatial' patterns on coordinates 1..3
    P[1, 2] = 1.0
    Ps = np.zeros((1, d), np.float32)
    Ps[0, 0] = 1.0                                 # coordinate 0 plays the shared parameter
    slice_cfg = {"patterns": jnp.asarray(P), "n_per": 2, "width": jnp.float32(0.3),
                 "max_steps": 8, "lo": jnp.full(d, -1e6, jnp.float32),
                 "hi": jnp.full(d, 1e6, jnp.float32), "phys_log_ref": log_q,
                 "shared": {"patterns": jnp.asarray(Ps), "n_per": 1}}
    target = {"ndim": d, "V_theta": V, "sample_reference": sample, "slice": slice_cfg,
              "bands": [_linear_band(1.0, mean, np.linalg.cholesky(cov), log_q, V),
                        _linear_band(0.01, np.zeros(d), np.full(d, tau), log_q, V)]}
    res = replica_exchange(target, num_sweeps=2000, rng_seed=6, local_kernel="hmc",
                           metric="lowrank", **SMALL)
    th, Vs = np.asarray(res["state"]["theta"]), np.asarray(res["state"]["V"])
    V_ref = np.array([float(V(jnp.asarray(t))) for t in th])
    np.testing.assert_allclose(Vs, V_ref, rtol=1e-4, atol=1e-3)
    x = res["samples"]
    sd = np.sqrt(np.diag(cov))
    assert np.all(np.abs(x.mean(axis=0) - mean) < 0.15 * sd)
    np.testing.assert_allclose(np.cov(x.T), cov, atol=0.15 * sd.max()**2)


def test_checkpoint_continuation_is_exact(tmp_path):
    log_q, V, sample, m, _ = _field_target(n=3)
    target = {"ndim": m, "V_theta": V, "sample_reference": sample,
              "bands": [_linear_band(1.0, np.zeros(m), np.full(m, 0.3), log_q, V)]}
    kw = dict(SMALL, warmup_rounds=(8, 8), step_adapt_sweeps=8, keep_ladder_every=4)
    full = replica_exchange(target, num_sweeps=20, rng_seed=4, **kw)
    path = str(tmp_path / "pt.pkl")
    replica_exchange(target, num_sweeps=10, rng_seed=4, checkpoint_path=path, **kw)
    with open(path, "rb") as f:
        half = pickle.load(f)
    rest = replica_exchange(target, num_sweeps=10, continue_from=half, **kw)
    for k in ("V", "identity", "swap_prob", "samples", "top_summaries", "ladder_samples"):
        np.testing.assert_array_equal(rest[k], full[k], err_msg=k)
    assert rest["round_trips"] == full["round_trips"]
    assert rest["tours"] == full["tours"]


def test_warmup_stop_and_resume_is_exact():
    """Stopping anywhere (inside warmup rounds, at round ends) and continuing
    from the result reproduces the uninterrupted run bit for bit (metric
    statistics and kept warmup states included)."""
    kernel, metric, length = "hmc", "lowrank", "nuts"
    log_q, V, sample, m, _ = _field_target(n=3)
    target = {"ndim": m, "V_theta": V, "sample_reference": sample,
              "bands": [_linear_band(1.0, np.zeros(m), np.full(m, 0.3), log_q, V)]}
    kw = dict(SMALL, warmup_rounds=(8, 8), step_adapt_sweeps=8, n_reference_draws=256,
              local_kernel=kernel, metric=metric, keep_warmup_states=2,
              hmc_length=length)
    full = replica_exchange(target, num_sweeps=10, rng_seed=5, **kw)
    part = replica_exchange(target, num_sweeps=10, rng_seed=5, stop_after_sweeps=5, **kw)
    assert part["stopped_early"] and part["state"]["phase"] == "warmup"
    part = replica_exchange(target, num_sweeps=10, continue_from=part, stop_after_sweeps=11,
                            **kw)
    assert part["state"]["phase"] == "warmup" and part["state"]["warm"]["round"] == 2
    rest = replica_exchange(target, num_sweeps=10, continue_from=part, **kw)
    for k in ("V", "identity", "swap_prob", "samples", "top_summaries", "move_local"):
        np.testing.assert_array_equal(rest[k], full[k], err_msg=k)
    for a, b in zip(rest["rounds"], full["rounds"]):
        np.testing.assert_array_equal(a["betas"], b["betas"])
        np.testing.assert_array_equal(a["trace"]["V"], b["trace"]["V"])
        if "slot_states" in b:
            np.testing.assert_array_equal(a["slot_states"], b["slot_states"])
    assert "slot_states" in full["rounds"][0]
    np.testing.assert_array_equal(rest["step_size"], full["step_size"])
    if metric != "fixed":
        for k in ("sig", "U", "s"):
            np.testing.assert_array_equal(rest["state"]["metric"][k],
                                          full["state"]["metric"][k])
    # a zero budget stops before the first sweep, resumably
    zero = replica_exchange(target, num_sweeps=10, rng_seed=5, time_budget=0.0, **kw)
    assert zero["stopped_early"] and zero["state"]["sweep"] == 0
    again = replica_exchange(target, num_sweeps=10, continue_from=zero, **kw)
    np.testing.assert_array_equal(again["V"], full["V"])


def test_dual_averaging_restart_centred_on_adapted_step():
    """Only a first guess starts at mu = ln(10 eps): an acceptance at the
    target then gives a 10x step. Re-adaptation starts at the adapted step
    (the starting one while the average is still noisy)."""
    from spased.fitting.jax_pt import _da_init, _da_restart, _da_update
    eps = np.array([0.1, 0.2])
    on = np.array([True, True])
    for factor in (10.0, 1.0):
        da = _da_init(eps, mu_factor=factor)
        _da_update(da, np.array([0.8, 0.8]), 0.8, on)
        np.testing.assert_allclose(np.exp(da["log_eps"]), factor * eps, rtol=1e-12)
    da = _da_init(eps, mu_factor=1.0)
    _da_update(da, np.array([0.0, 1.0]), 0.8, on)
    r = _da_restart(da)
    np.testing.assert_allclose(np.exp(r["log_eps"]), eps, rtol=1e-12)
    np.testing.assert_allclose(r["mu"], np.log(eps), rtol=1e-12)
    for a in (0.7, 0.9, 0.75, 0.85):
        _da_update(da, np.array([a, a]), 0.8, on)
    r = _da_restart(da)
    np.testing.assert_allclose(r["log_eps"], da["log_eps_bar"], rtol=1e-12)
    np.testing.assert_allclose(r["mu"], da["log_eps_bar"], rtol=1e-12)


def test_settled_hmc_times_skip_the_restart_transient():
    """HMC integration times use the second half of the NUTS sweeps and only
    transitions that accepted without diverging."""
    from spased.fitting.jax_pt import _settled_hmc_times
    nl = np.array([[0, 100, 100], [0, 1, 1], [0, 50, 60], [0, 40, 1023]], float)
    tr = {"n_leapfrog": nl, "step_size": np.full((4, 3), 0.1),
          "acceptance": np.array([[np.nan, .8, .8], [np.nan, 0., 0.],
                                  [np.nan, .8, .8], [np.nan, .9, .9]]),
          "divergent": np.array([[0, 0, 0], [0, 1, 1], [0, 0, 0], [0, 0, 1]], bool),
          "hmc_steps": np.zeros((4, 3), int)}
    T = _settled_hmc_times(tr, 0.1)
    assert np.isnan(T[0])
    np.testing.assert_allclose(T[1:], [0.1 * 45, 0.1 * 60])
    assert _settled_hmc_times(tr, 0.1, min_sweeps=5) is None
    # only the first two sweeps were NUTS: their second half is the spiked
    # sweep, which qualifies nowhere
    tr["hmc_steps"] = np.array([[0, 0, 0], [0, 0, 0], [0, 9, 9], [0, 9, 9]])
    assert np.all(np.isnan(_settled_hmc_times(tr, 0.1)))


def test_fit_metric_whitens_a_correlated_gaussian():
    """Draws and gradients of a Gaussian with very different scales and one
    stretched and one squeezed direction: the diagonal + low-rank correction
    removes almost all of the anisotropy; on an isotropic target it selects
    no low-rank direction."""
    from spased.fitting.jax_pt import _fit_metric
    rng = np.random.default_rng(0)
    d, n = 60, 81
    D = np.exp(rng.uniform(np.log(0.3), np.log(3.0), d))
    Vd, _ = np.linalg.qr(rng.normal(size=(d, 2)))
    C = np.eye(d) + Vd @ np.diag([80.0 - 1.0, 1.0 / 80.0 - 1.0]) @ Vd.T
    Sigma = D[:, None] * C * D[None, :]
    X = rng.multivariate_normal(np.zeros(d), Sigma, size=n)
    G = -X @ np.linalg.inv(Sigma)
    sig, U, s, info = _fit_metric(X, G, rank=4, shrinkage=0.0)
    A = sig[:, None] * (np.eye(d) + U @ np.diag(s) @ U.T)
    Ai = np.linalg.inv(A)
    ev = np.linalg.eigvalsh(Ai @ Sigma @ Ai.T)
    assert np.linalg.cond(Sigma) > 1e3
    assert ev.max() / ev.min() < 30, ev
    lam = info["eigenvalues"]
    assert lam.max() > 20 and lam.min() < 1 / 20, lam
    # isotropic: nothing to correct, rank zero
    Xi = rng.normal(size=(n, d))
    sig, U, s, info = _fit_metric(Xi, -Xi, rank=4)
    assert len(info["eigenvalues"]) == 0 and np.all(s == 0)
    assert np.all(np.abs(np.log(sig)) < 0.5)


def _two_component_chains(rng, Sigma, delta, n_chains, n_per):
    """Chains each held in one of two components N(+-delta/2, Sigma) (components
    alternate in pairs, so both halves of an alternate split see both), with
    the within-component gradients -Sigma^-1 (x - mu)."""
    d = Sigma.shape[0]
    L, P = np.linalg.cholesky(Sigma), np.linalg.inv(Sigma)
    Xs, Gs = [], []
    for c in range(n_chains):
        mu = (0.5 if (c // 2) % 2 == 0 else -0.5) * delta
        x = mu + rng.standard_normal((n_per, d)) @ L.T
        Xs.append(x)
        Gs.append(-(x - mu) @ P)
    return Xs, Gs


def test_pooled_metric_keeps_offsets_between_chains_out():
    """Chains in two components with a common covariance: the chain-centred
    pooled fit recovers the within-component scale along the offset and whitens
    the within-component covariance; an uncentred pooled fit takes the offset
    for width."""
    from spased.fitting.jax_pt import _fit_metric, _fit_metric_pooled
    rng = np.random.default_rng(3)
    d, n_chains, n_per = 40, 8, 60
    D = np.exp(rng.uniform(np.log(0.5), np.log(2.0), d))
    Vd, _ = np.linalg.qr(rng.normal(size=(d, 3)))
    C = np.eye(d) + Vd[:, :2] @ np.diag([30.0 - 1.0, 1.0 / 30.0 - 1.0]) @ Vd[:, :2].T
    Sigma = D[:, None] * C * D[None, :]
    v = Vd[:, 2]
    delta = 12.0 * np.sqrt(v @ Sigma @ v) * v              # 12 within-sd between the components
    Xs, Gs = _two_component_chains(rng, Sigma, delta, n_chains, n_per)
    u = delta / np.linalg.norm(delta)

    def assumed(sig, U, s):
        A = sig[:, None] * (np.eye(d) + U @ np.diag(s) @ U.T)
        return A, (u @ A @ A.T @ u) / (u @ Sigma @ u)

    sig, U, s, info = _fit_metric_pooled(Xs, Gs, rank=6, shrinkage=0.0)
    A, r_c = assumed(sig, U, s)
    _, r_u = assumed(*_fit_metric(np.concatenate(Xs), np.concatenate(Gs), rank=6,
                                  shrinkage=0.0)[:3])
    assert 1 / 2.5 < r_c < 2.5, r_c
    assert r_u > 3.0 and r_u > 2 * r_c, (r_u, r_c)
    Ai = np.linalg.inv(A)
    ev = np.linalg.eigvalsh(Ai @ Sigma @ Ai.T)
    assert ev.max() / ev.min() < 30, ev
    assert info["n_chains"] == n_chains and len(info["holdout_counts"]) == 2
    assert info["rank_used"] >= 2


def test_pooled_metric_rank_chosen_on_held_out_chains():
    """Draws and gradients without common structure (independent noise): the
    leading sample directions look stretched or squeezed in sample, a plain fit
    keeps some, and the held-out rule keeps none."""
    from spased.fitting.jax_pt import _fit_metric, _fit_metric_pooled
    rng = np.random.default_rng(4)
    d, n_chains, n_per = 400, 8, 20
    Xs = [rng.normal(size=(n_per, d)) + 3.0 * rng.normal(size=d) for _ in range(n_chains)]
    Gs = [rng.normal(size=(n_per, d)) for _ in range(n_chains)]
    plain = _fit_metric(np.concatenate([x - x.mean(0) for x in Xs]), np.concatenate(Gs), rank=8)
    assert len(plain[3]["eigenvalues"]) > 0
    sig, U, s, info = _fit_metric_pooled(Xs, Gs, rank=8)
    assert info["rank_used"] == 0 and np.all(s == 0) and U.shape == (d, 8)
    assert max(info["holdout_counts"]) == 0
    assert np.all(np.abs(np.log(sig)) < 0.5)


def test_fixed_temperature_chains_share_a_pooled_metric():
    """metric_pool: fixed-temperature chains at one temperature re-adapt one
    common metric (warmup), then sample the posterior with it; the setting is
    recorded and the per-sweep slice evaluation counts are kept (zero here,
    no slice moves)."""
    from spased.fitting.jax_pt import fixed_temperature_start
    d, tau = 4, 3.0
    rng = np.random.default_rng(0)
    C = 0.09 * (0.1 * np.eye(d) + 0.9 * np.ones((d, d)))
    m = rng.normal(size=d)
    P_like = np.linalg.inv(C)
    cov = np.linalg.inv(P_like + np.eye(d) / tau**2)
    mean = cov @ P_like @ m
    log_q, sample = _gaussian_reference(tau, d)
    P_j, m_j = jnp.asarray(P_like, jnp.float32), jnp.asarray(m, jnp.float32)
    V = lambda th: -0.5 * (th - m_j) @ P_j @ (th - m_j)
    # band coordinates deliberately off (prior scale), so the metric has work to do
    target = {"ndim": d, "V_theta": V, "sample_reference": sample,
              "bands": [_linear_band(1.0, mean, np.full(d, 0.5), log_q, V),
                        _linear_band(0.01, np.zeros(d), np.full(d, tau), log_q, V)]}
    kw = dict(SMALL, local_kernel="hmc", metric="lowrank")
    base = replica_exchange(target, num_sweeps=50, rng_seed=3, **kw)
    top = base["n_replicas"] - 1
    n_ch = 8
    th = np.asarray(base["state"]["theta"])[np.full(n_ch, top)]
    th = th + 0.05 * rng.standard_normal(th.shape)
    start = fixed_temperature_start(base, np.full(n_ch, top), th, phase="warmup")
    kw2 = dict(kw, batch_size=n_ch, warmup_rounds=(48,), step_adapt_sweeps=16,
               metric_pool=True, exchange=False, trace_every=1)
    warm = replica_exchange(target, num_sweeps=0, continue_from=start, **kw2)
    assert warm["settings"]["metric_pool"]
    met = warm["state"]["metric"]
    sig = np.asarray(met["sig"])[1:]
    np.testing.assert_array_equal(sig, np.broadcast_to(sig[0], sig.shape))
    np.testing.assert_array_equal(np.asarray(met["U"])[1:], np.broadcast_to(
        np.asarray(met["U"])[1], np.asarray(met["U"])[1:].shape))
    assert not np.allclose(sig[0], 1.0)
    res = replica_exchange(target, num_sweeps=300, continue_from=warm, **kw2)
    assert res["slice_evals"].shape == res["V"].shape
    assert np.all(res["slice_evals"] == 0)
    x = np.asarray(res["summaries"])[50:, 1:].reshape(-1, d)    # summaries are theta here
    sd = np.sqrt(np.diag(cov))
    assert np.all(np.abs(x.mean(axis=0) - mean) < 0.3 * sd)
    np.testing.assert_allclose(np.cov(x.T), cov, atol=0.3 * sd.max() ** 2)


def test_larger_metric_rank_keeps_the_adapted_metric():
    """Continuing with a larger metric_rank pads the adapted metric with inert
    zero columns instead of starting over from the band coordinates."""
    from spased.fitting.jax_pt import fixed_temperature_start
    d, tau = 4, 3.0
    rng = np.random.default_rng(5)
    C = 0.09 * (0.1 * np.eye(d) + 0.9 * np.ones((d, d)))
    m = rng.normal(size=d)
    P_j, m_j = jnp.asarray(np.linalg.inv(C), jnp.float32), jnp.asarray(m, jnp.float32)
    log_q, sample = _gaussian_reference(tau, d)
    V = lambda th: -0.5 * (th - m_j) @ P_j @ (th - m_j)
    target = {"ndim": d, "V_theta": V, "sample_reference": sample,
              "bands": [_linear_band(1.0, m, np.full(d, 0.5), log_q, V),
                        _linear_band(0.01, np.zeros(d), np.full(d, tau), log_q, V)]}
    kw = dict(SMALL, local_kernel="hmc", metric="lowrank")
    base = replica_exchange(target, num_sweeps=20, rng_seed=6, metric_rank=2, **kw)
    top = base["n_replicas"] - 1
    start = fixed_temperature_start(base, [top, top],
                                    np.asarray(base["state"]["theta"])[[top, top]])
    res = replica_exchange(target, num_sweeps=5, continue_from=start, exchange=False,
                           metric_rank=6, **dict(kw, batch_size=2))
    mb, mr = base["state"]["metric"], res["state"]["metric"]
    np.testing.assert_array_equal(np.asarray(mr["sig"])[1:], np.asarray(mb["sig"])[[top, top]])
    assert np.asarray(mr["U"]).shape[-1] == 6
    np.testing.assert_array_equal(np.asarray(mr["U"])[1:, :, :2], np.asarray(mb["U"])[[top, top]])
    assert np.all(np.asarray(mr["U"])[:, :, 2:] == 0) and np.all(np.asarray(mr["s"])[:, 2:] == 0)


def test_metric_maps_round_trip():
    from spased.fitting.jax_pt import _metric_maps
    rng = np.random.default_rng(1)
    d = 7
    U, _ = np.linalg.qr(rng.normal(size=(d, 3)))
    s = np.array([2.0, -0.5, 0.0])
    sig = rng.uniform(0.5, 2.0, d)
    fwd, inv = _metric_maps(*(jnp.asarray(a, jnp.float32) for a in (sig, U, s)))
    z = jnp.asarray(rng.normal(size=d), jnp.float32)
    np.testing.assert_allclose(inv(fwd(z)), z, atol=1e-5)
    A = sig[:, None] * (np.eye(d) + U @ np.diag(s) @ U.T)
    np.testing.assert_allclose(fwd(z), A @ np.asarray(z), rtol=1e-5, atol=1e-5)
    f0, i0 = _metric_maps(jnp.ones(d), jnp.zeros((d, 0)), jnp.zeros(0))
    np.testing.assert_allclose(f0(z), z)
    np.testing.assert_allclose(i0(z), z)


def test_continuing_twice_from_one_result_is_identical():
    """A run must not modify the result it continues from (two arms from one
    in-memory checkpoint start from the same state)."""
    log_q, V, sample, m, _ = _field_target(n=3)
    target = {"ndim": m, "V_theta": V, "sample_reference": sample,
              "bands": [_linear_band(1.0, np.zeros(m), np.full(m, 0.3), log_q, V)]}
    kw = dict(SMALL, warmup_rounds=(8, 8), step_adapt_sweeps=8, n_reference_draws=256,
              metric="lowrank")
    part = replica_exchange(target, num_sweeps=4, rng_seed=8, stop_after_sweeps=6, **kw)
    a = replica_exchange(target, num_sweeps=4, continue_from=part, **kw)
    b = replica_exchange(target, num_sweeps=4, continue_from=part, **kw)
    np.testing.assert_array_equal(a["V"], b["V"])
    np.testing.assert_array_equal(a["step_size"], b["step_size"])


def test_fixed_temperature_chains_without_exchange():
    """fixed_temperature_start + exchange=False: chains keep their source
    slots' temperatures, step sizes and (matched) leapfrog counts, nothing
    swaps, and the beta = 1 chains sample the posterior; exchange=False
    refuses a run without a fixed-temperature start."""
    from spased.fitting.jax_pt import fixed_temperature_start
    d, tau = 4, 3.0
    rng = np.random.default_rng(0)
    C = 0.09 * (0.1 * np.eye(d) + 0.9 * np.ones((d, d)))
    m = rng.normal(size=d)
    P_like = np.linalg.inv(C)
    cov = np.linalg.inv(P_like + np.eye(d) / tau**2)
    mean = cov @ P_like @ m
    log_q, sample = _gaussian_reference(tau, d)
    P_j, m_j = jnp.asarray(P_like, jnp.float32), jnp.asarray(m, jnp.float32)
    V = lambda th: -0.5 * (th - m_j) @ P_j @ (th - m_j)
    target = {"ndim": d, "V_theta": V, "sample_reference": sample,
              "bands": [_linear_band(1.0, mean, np.linalg.cholesky(cov), log_q, V),
                        _linear_band(0.01, np.zeros(d), np.full(d, tau), log_q, V)]}
    kw = dict(SMALL, local_kernel="hmc", metric="lowrank")
    base = replica_exchange(target, num_sweeps=200, rng_seed=3, **kw)
    N = base["n_replicas"]
    k_mid = N // 2
    slots = np.array([k_mid] * 4 + [N - 1] * 4)
    th = np.asarray(base["state"]["theta"])[np.array([k_mid] * 4 + [k_mid] * 4)]
    start = fixed_temperature_start(base, slots, th)
    with pytest.raises(ValueError):
        replica_exchange(target, num_sweeps=5, exchange=False,
                         **dict(kw, batch_size=4))
    res = replica_exchange(target, num_sweeps=400, continue_from=start, exchange=False,
                           trace_every=1, **dict(kw, batch_size=4))
    assert not res["settings"]["exchange"]
    np.testing.assert_array_equal(res["betas"][1:], base["betas"][slots])
    np.testing.assert_array_equal(res["step_size"][1:], base["step_size"][slots])
    assert np.all(res["identity"] == np.arange(len(slots) + 1))
    assert np.all(np.isnan(res["swap_prob"]))
    # one batch per source slot: each chain runs its slot's median leapfrog count
    L_base = np.median(base["hmc_steps"][:, slots], axis=0)
    L_run = np.median(res["hmc_steps"][:, 1:], axis=0)
    np.testing.assert_allclose(L_run, L_base, rtol=0.25)
    # beta = 1 chains (started at a hotter slot's states) sample the posterior
    S = np.asarray(res["summaries"])[100:, 5:]              # summaries are theta here
    x = S.reshape(-1, d)
    sd = np.sqrt(np.diag(cov))
    assert np.all(np.abs(x.mean(axis=0) - mean) < 0.3 * sd)


def test_region_constraint_reproduces_the_discriminants():
    """region_constraint: the quadratic score keeps exactly the class an LDA /
    QDA (standardized features, as in the FR1b cells) predicts."""
    from spased.fitting.jax_pt import region_constraint, _region_inside_np
    rng = np.random.default_rng(5)
    F = 4
    X = rng.normal(size=(500, F)) * [1.0, 2.0, 0.5, 3.0] + [0.0, 1.0, -1.0, 5.0]
    mu, sd = X.mean(0), X.std(0)
    Z = (X - mu) / sd
    w, thr = rng.normal(size=F), 0.3
    lda = {"mu": mu, "sd": sd, "w": w, "thr": thr}
    cls1 = Z @ w > thr
    for side, want in ((1, cls1), (-1, ~cls1)):
        R = region_constraint(lda, "lda", side)
        stk = {k: np.asarray([R[k]]) for k in R}
        np.testing.assert_array_equal(_region_inside_np(X[:, :-1], X[:, -1], stk), want)
    cl = []
    for k in range(2):
        A = rng.normal(size=(F, F))
        C = A @ A.T + np.eye(F)
        P = np.linalg.inv(C)
        cl.append((rng.normal(size=F), P, np.linalg.slogdet(C)[1], np.log(0.3 + 0.4 * k)))
    s = [lp - 0.5 * ld - 0.5 * np.einsum("ij,jk,ik->i", Z - c, P, Z - c) for c, P, ld, lp in cl]
    R = region_constraint({"mu": mu, "sd": sd, "cl": cl}, "qda", 1)
    stk = {k: np.asarray([R[k]]) for k in R}
    np.testing.assert_array_equal(_region_inside_np(X[:, :-1], X[:, -1], stk), s[1] > s[0])


def test_restricted_ladder_samples_the_region():
    """region=: a restricted ladder (fixed_temperature_start + swaps) keeps
    every slot >= 1 inside a frozen region (the half-space of the weight-0.4
    mode): the beta = 1 slot samples that mode alone, swaps still happen,
    the region is inherited by a continuation, and a start outside is
    refused."""
    from spased.fitting.jax_pt import fixed_temperature_start, region_constraint
    target, _, means = _bimodal_parametric_target()
    d = target["ndim"]
    kw = dict(SMALL, local_kernel="hmc", metric="lowrank")
    base = replica_exchange(target, num_sweeps=100, rng_seed=7, **kw)
    N = base["n_replicas"]
    # features (theta, V); class 1 where sum(theta) > 0 (mode 0 at +1.5 per coordinate)
    lda = {"mu": np.zeros(d + 1), "sd": np.ones(d + 1), "w": np.r_[np.ones(d), 0.0], "thr": 0.0}
    region = {"constraints": [region_constraint(lda, "lda", 1)]}
    slots = np.arange(1, N)
    th = np.tile(means[0], (N - 1, 1))
    start = fixed_temperature_start(base, slots, th)
    res = replica_exchange(target, num_sweeps=400, continue_from=start, region=region,
                           trace_every=1, **dict(kw, batch_size=8))
    assert res["settings"]["region"] and res["region_outside"] == 0
    S = np.asarray(res["summaries"])                          # summaries are theta here
    assert np.all(S[:, 1:].sum(axis=-1) > 0)
    assert np.isfinite(res["swap_prob"][:, 1:]).any() and np.nanmean(res["swap_prob"][:, 1:]) > 0.05
    x = S[100:, -1]
    np.testing.assert_allclose(x.mean(axis=0), means[0], atol=0.1)
    more = replica_exchange(target, num_sweeps=20, continue_from=res, **dict(kw, batch_size=8))
    assert more["settings"]["region"]
    assert np.all(np.asarray(more["summaries"])[:, 1:].sum(axis=-1) > 0)
    bad = fixed_temperature_start(base, slots, np.tile(means[1], (N - 1, 1)))
    with pytest.raises(ValueError):
        replica_exchange(target, num_sweeps=5, continue_from=bad, region=region,
                         **dict(kw, batch_size=8))


def test_restricted_ladder_truncated_gaussian_with_slices():
    """Boundary-sensitive check of region= in the production configuration
    (HMC, low-rank metric, slice moves): a correlated Gaussian posterior
    restricted by two nested constraints with appreciable density at both
    cuts, a half-space 0.3 sd inside the mean along a1 and a likelihood cut
    V > -3 (the V feature); the beta = 1 slot's moments along a1, of V and of
    theta match iid rejection draws from the truncated posterior."""
    from spased.fitting.jax_pt import fixed_temperature_start, region_constraint
    d, tau = 4, 2.0
    rng = np.random.default_rng(11)
    A = rng.normal(size=(d, d))
    C = 0.3 * (A @ A.T / d + 0.5 * np.eye(d))
    P_like = np.linalg.inv(C)
    m = rng.normal(size=d)
    cov = np.linalg.inv(P_like + np.eye(d) / tau**2)
    mean = cov @ P_like @ m
    log_q, sample = _gaussian_reference(tau, d)
    P_j, m_j = jnp.asarray(P_like, jnp.float32), jnp.asarray(m, jnp.float32)
    V = lambda th: -0.5 * (th - m_j) @ P_j @ (th - m_j)
    Pd = np.eye(d, dtype=np.float32)
    slice_cfg = {"patterns": jnp.asarray(np.vstack([Pd, np.ones((1, d), np.float32) / 2])),
                 "n_per": 2, "width": jnp.float32(0.5), "max_steps": 8,
                 "lo": jnp.full(d, -1e6, jnp.float32), "hi": jnp.full(d, 1e6, jnp.float32),
                 "phys_log_ref": log_q}
    target = {"ndim": d, "V_theta": V, "sample_reference": sample, "slice": slice_cfg,
              "bands": [_linear_band(1.0, mean, np.linalg.cholesky(cov), log_q, V),
                        _linear_band(0.01, np.zeros(d), np.full(d, tau), log_q, V)]}
    kw = dict(SMALL, local_kernel="hmc", metric="lowrank")
    base = replica_exchange(target, num_sweeps=100, rng_seed=12, **kw)
    N = base["n_replicas"]
    a1 = np.r_[1.0, -0.5, 0.0, 0.3]
    sd1 = float(np.sqrt(a1 @ cov @ a1))
    b1 = float(a1 @ mean - 0.3 * sd1)
    F = d + 1                                              # features (theta, V)
    half = {"mu": np.zeros(F), "sd": np.ones(F), "w": np.r_[a1, 0.0], "thr": b1}
    vcut = {"mu": np.zeros(F), "sd": np.ones(F), "w": np.r_[np.zeros(d), 1.0], "thr": -3.0}
    region = {"constraints": [region_constraint(half, "lda", 1), region_constraint(vcut, "lda", 1)]}
    start = fixed_temperature_start(base, np.arange(1, N), np.tile(mean, (N - 1, 1)))
    res = replica_exchange(target, num_sweeps=2500, continue_from=start, region=region,
                           trace_every=1, **dict(kw, batch_size=8))
    assert res["region_outside"] == 0
    x = np.asarray(res["summaries"])[300:, -1]             # summaries are theta here
    v = np.asarray(res["V"])[300:, -1]
    assert np.all(x @ a1 > b1) and np.all(v > -3.0)
    # reference: iid rejection from the exact posterior
    Lc = np.linalg.cholesky(cov)
    y = mean + rng.standard_normal((400_000, d)) @ Lc.T
    vy = -0.5 * np.einsum("ij,jk,ik->i", y - m, P_like, y - m)
    keep = (y @ a1 > b1) & (vy > -3.0)
    y, vy = y[keep], vy[keep]
    assert 0.2 < keep.mean() < 0.8                          # both cuts bite
    sd_t = y.std(axis=0)
    np.testing.assert_allclose(x.mean(axis=0), y.mean(axis=0), atol=0.15 * sd_t.max())
    np.testing.assert_allclose(np.mean(x @ a1), np.mean(y @ a1), atol=0.1 * np.std(y @ a1))
    np.testing.assert_allclose(np.std(x @ a1), np.std(y @ a1), rtol=0.15)
    np.testing.assert_allclose(np.mean(v), np.mean(vy), atol=0.1 * np.std(vy))
    assert res["round_trips"] >= 1


def _rwm_extra_move(log_q, V, step=0.2):
    """An exact extra move: one random-walk Metropolis step per replica on its
    tempered target q * exp(beta * V)."""
    def mh(key, th, b):
        k1, k2 = jax.random.split(key)
        prop = th + step * jax.random.normal(k1, th.shape, th.dtype)
        lr = log_q(prop) + b * V(prop) - log_q(th) - b * V(th)
        acc = jnp.log(jax.random.uniform(k2)) < lr
        return jnp.where(acc, prop, th), acc

    mh_all = jax.jit(jax.vmap(mh))

    def move(key, TH, betas, active):
        new, acc = mh_all(jax.random.split(key, TH.shape[0]), TH,
                          jnp.asarray(betas, TH.dtype))
        new = jnp.where(jnp.asarray(active)[:, None], new, TH)
        return new, {"accepted": int(np.sum(np.asarray(acc) & active))}
    return move


def test_extra_move_keeps_the_posterior_and_resumes_exactly(tmp_path):
    """extra_move: an exact per-replica move after the local kernels keeps the
    beta = 1 moments, is recorded per sweep, leaves slot 0 alone, and a run
    continued from a checkpoint (same callable) is identical to an unbroken
    one."""
    d, tau = 4, 3.0
    rng = np.random.default_rng(0)
    C = 0.09 * (0.1 * np.eye(d) + 0.9 * np.ones((d, d)))
    m = rng.normal(size=d)
    P_like = np.linalg.inv(C)
    cov = np.linalg.inv(P_like + np.eye(d) / tau**2)
    mean = cov @ P_like @ m
    log_q, sample = _gaussian_reference(tau, d)
    P_j, m_j = jnp.asarray(P_like, jnp.float32), jnp.asarray(m, jnp.float32)
    V = lambda th: -0.5 * (th - m_j) @ P_j @ (th - m_j)
    target = {"ndim": d, "V_theta": V, "sample_reference": sample,
              "bands": [_linear_band(1.0, mean, np.linalg.cholesky(cov), log_q, V),
                        _linear_band(0.01, np.zeros(d), np.full(d, tau), log_q, V)]}
    move = _rwm_extra_move(log_q, V)
    kw = dict(SMALL, local_kernel="hmc", extra_move=move)
    res = replica_exchange(target, num_sweeps=2000, rng_seed=2, **kw)
    assert len(res["extra_info"]) == 2000 and len(res["extra_seconds"]) == 2000
    assert sum(i["accepted"] for i in res["extra_info"]) > 0
    assert np.all(np.isfinite(res["V"]))
    x = res["samples"]
    sd = np.sqrt(np.diag(cov))
    assert np.all(np.abs(x.mean(axis=0) - mean) < 0.15 * sd)
    np.testing.assert_allclose(np.cov(x.T), cov, atol=0.15 * sd.max()**2)
    # exact continuation with the same callable
    kw = dict(kw, warmup_rounds=(8, 8), step_adapt_sweeps=8)
    full = replica_exchange(target, num_sweeps=20, rng_seed=4, **kw)
    path = str(tmp_path / "ck.pkl")
    replica_exchange(target, num_sweeps=10, rng_seed=4, checkpoint_path=path, **kw)
    with open(path, "rb") as f:
        half = pickle.load(f)
    rest = replica_exchange(target, num_sweeps=10, continue_from=half, **kw)
    np.testing.assert_array_equal(rest["identity"], full["identity"])
    np.testing.assert_allclose(rest["V"], full["V"], rtol=0, atol=0)
    assert [i["accepted"] for i in rest["extra_info"]] == \
        [i["accepted"] for i in full["extra_info"]]


def test_batch_cost_model_separates_fixed_work():
    """Batch time with a fixed part (slice moves, potential) is not charged
    to the leapfrog steps; without a length spread all time is per-step."""
    from spased.fitting.jax_pt import _batch_cost_model
    rng = np.random.default_rng(0)
    L = rng.uniform(20, 60, 40)
    c0, c1 = _batch_cost_model(L, 0.5 + 0.01 * L + rng.normal(0, 1e-3, 40))
    assert c0 == pytest.approx(0.5, rel=0.02) and c1 == pytest.approx(0.01, rel=0.05)
    assert _batch_cost_model(L, np.full(40, 0.7)) == pytest.approx((0.7, 0.0), abs=1e-6)
    c0, c1 = _batch_cost_model(np.full(10, 30.0), np.full(10, 0.6))
    assert c0 == 0.0 and c1 == pytest.approx(0.02)


def test_warmup_records_and_first_ladder():
    """Every warmup sweep is kept (movement split into local and swap), the
    ladder rejection comes from each round's second half, the first ladder's
    hot rungs come from reweighted reference draws, and independence
    proposals run in the hottest replicas."""
    from spased.fitting.jax_pt import _first_ladder, _pair_rejection
    log_q, V, sample, m, _ = _field_target(n=3)
    target = {"ndim": m, "V_theta": V, "sample_reference": sample,
              "bands": [_linear_band(1.0, np.zeros(m), np.full(m, 0.3), log_q, V)]}
    res = replica_exchange(target, num_sweeps=20, rng_seed=6, **SMALL)
    r0 = res["rounds"][0]
    N0 = len(r0["betas"])
    assert r0["trace"]["move_local"].shape == (16, N0)
    assert r0["trace"]["V"].shape == (16, N0)
    assert np.all(r0["attempts"] <= 8) and np.all(r0["attempts"] >= 3)
    assert r0["independence_slots"] == N0 - 1
    assert res["move_local"].shape == (20, res["n_replicas"])
    assert np.all(np.nan_to_num(res["move_local"][:, 1:]) >= 0)
    assert set(res["timing"]) == {"setup", "compile", "warmup", "production", "reestimation"}
    assert res["timing"]["compile"] > 0
    # per group call: band, padded size, replicas, max leapfrog, seconds,
    # compiled, kernel kind, configuration (kernel|metric|slices)
    assert len(res["groups"]) == 20 and all(len(g) == 8 for g in res["groups"][0])
    assert all(g[6] == "nuts" and g[7] == "nuts|fixed|slices off" for g in res["groups"][0])
    assert res["first_ladder"]["method"] == "reweighted reference draws"
    # hot rungs at the target pair rejection
    rng = np.random.default_rng(0)
    Vr = -0.5 * (rng.normal(size=2048) * 30.0) ** 2
    betas, n_hot = _first_ladder(Vr, 16, 0.3, 64)
    assert n_hot >= 2 and betas[0] == 0 and betas[-1] == 1
    assert np.all(np.diff(betas) > 0)
    for a, b in zip(betas[:n_hot], betas[1:n_hot + 1]):
        assert abs(_pair_rejection(Vr, a, b) - 0.3) < 0.02


def test_regularized_blocks():
    from spased.fitting.jax_pt import _regularized_blocks
    rng = np.random.default_rng(2)
    U, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    H = ((U * np.array([-1.0, 1e-6, 4.0])) @ U.T)[None]
    L = _regularized_blocks(H, np.eye(3)[None], max_stretch=30.0)
    np.testing.assert_allclose(np.linalg.eigvalsh(L[0] @ L[0].T),
                               np.sort([1.0, 1 / 900, 4.0]), rtol=1e-6, atol=1e-9)


# ---------------------------------------------------------------------------
# scene model (toy SSP scene)
# ---------------------------------------------------------------------------

WAVE = np.logspace(2.5, 6, 400)
NODES = np.array([-1.0, -0.5, 0.0])
LOGAGE = np.linspace(5.5, 10.1, 40)


def _make_scene(tmp_path, monkeypatch, spatial):
    pytest.importorskip("sedpy")
    from spased.spectral import data, DustAttenuation
    from spased.spectral.base import SpectralModel
    from spased.spectral.ssp import SSPStars
    from spased.spectral.sfh import DelayedTauSFH
    from spased.models import JaxSceneModel, PixelGrid, priors
    from spased.observation.image_observation import ImageObservation
    monkeypatch.setenv("SPASED_DATA", str(tmp_path))
    lw = np.log10(WAVE)[None, None, :]
    age = LOGAGE[None, :, None]
    lnu = ((1 + 0.2 * NODES)[:, None, None]
           * np.exp(-(lw - (3.4 + 0.12 * (age - 8.0)))**2 / 0.6)
           * 10**(-0.4 * (age - 8.0))) * 1e-3
    data.save_table(data.table_path("fsps_ssp", "smooth"),
                    dict(wave=WAVE, logzsol=NODES, logage=LOGAGE, lnu=lnu,
                         mass_surviving=np.full((3, 40), 0.8), lbol=np.ones((3, 40)),
                         log_qh=np.full((3, 40), 45.0)),
                    {"schema": {"name": "fsps_ssp_grid", "version": 1}, "imf_type": 1})
    sm = SpectralModel([SSPStars("smooth", basis="ssp", sfh=DelayedTauSFH()),
                        DustAttenuation("calzetti")])
    shared, spatial = sm.scene_configs(
        spatial=spatial,
        free={"logmass": priors.TopHat(mini=6, maxi=12),
              "tage": priors.TopHat(mini=0.1, maxi=8.0),
              "tau": priors.TopHat(mini=0.1, maxi=10.0),
              "logzsol": priors.TopHat(mini=-1.0, maxi=0.0),
              "dust2": priors.TopHat(mini=0.0, maxi=2.0)},
        init={"logmass": np.linspace(8.5, 9.5, 9), "tage": 3.0, "tau": 1.0,
              "logzsol": -0.5, "dust2": 0.3, "zred": 0.3})
    grid = PixelGrid(3, 3, 0.1)
    psf = np.zeros((3, 3))
    psf[1, 1] = 1.0
    bands = ("sdss_g0", "sdss_r0", "sdss_i0")
    obs = [ImageObservation(np.full((3, 3), 1e-9), np.full((3, 3), 1e-10),
                            np.zeros((3, 3), bool), f, psf, 0.1, 0.1) for f in bands]
    model = JaxSceneModel(shared, spatial, grid, verbose=False)
    pred, _ = model.predict(model.theta, obs, sps=sm)
    obs = [ImageObservation(np.asarray(p, dtype=float), 0.02 * np.asarray(p, dtype=float),
                            np.zeros((3, 3), bool), f, psf, 0.1, 0.1)
           for p, f in zip(pred, bands)]
    return model, obs, sm


@pytest.fixture
def scene(tmp_path, monkeypatch):
    return _make_scene(tmp_path, monkeypatch, ["logmass", "tage", "tau", "logzsol", "dust2"])


@pytest.fixture
def scene_shared(tmp_path, monkeypatch):
    """tage and tau galaxy-wide (free shared parameters)."""
    return _make_scene(tmp_path, monkeypatch, ["logmass", "logzsol", "dust2"])


SCENE = dict(n_replicas=5, warmup_rounds=(4,), step_adapt_sweeps=4, batch_size=4,
             keep_every=2, keep_ladder_every=3, max_tree_depth=3)


def test_scene_replica_exchange_with_tempered_preconditioners(scene):
    from spased.fitting import (run_replica_exchange, build_tempered_preconditioners,
                                pt_report)
    from spased.priors import GMRFPrior
    model, obs, sm = scene
    priors = GMRFPrior({"tage": 10.0, "dust2": 10.0})
    pcs = build_tempered_preconditioners(obs, model, sm, spatial_priors=priors,
                                         betas=(1.0, 0.01), patch=2, verbose=0)
    assert [p["beta"] for p in pcs] == [1.0, 0.01]
    res = run_replica_exchange(obs, model, sm, spatial_priors=priors, preconditioners=pcs,
                               num_sweeps=6, verbose=0, **SCENE)
    lo, hi = model.layout.bounds()
    N = res["n_replicas"]
    assert N == 5 and res["betas"][0] == 0 and res["betas"][-1] == 1
    assert res["settings"]["shared_kernel"]          # one kernel for both bands
    assert res["reference"].startswith("exact joint prior")
    assert res["samples"].shape == (3, model.ndim)
    assert res["ladder_samples"].shape == (2, N, model.ndim)
    assert np.all((res["samples"] >= lo) & (res["samples"] <= hi))
    assert np.all(np.isfinite(res["V"])) and res["V"].shape == (6, N)
    assert res["top_summaries"].shape == (6, len(res["summary_names"]))
    rep = pt_report(res, verbose=False)
    assert np.isfinite(rep["Lambda"])
    pickle.loads(pickle.dumps(res))
    more = run_replica_exchange(obs, model, sm, spatial_priors=priors,
                                continue_from=res, num_sweeps=2, verbose=0, **SCENE)
    assert more["V"].shape == (8, N)
    np.testing.assert_array_equal(more["V"][:6], res["V"])


def test_scene_shared_kernel_reproduces_each_band(scene):
    """With band k's arrays, the parametric form (built with band 0's static
    parts) gives band k's own transforms, gradient and density up to a
    constant (the delta-chi2 reference point)."""
    from spased.fitting import build_tempered_preconditioners
    from spased.fitting.jax_pt import _scene_target
    from spased.fitting.prior_draws import _as_prior_set
    from spased.priors import GMRFPrior
    model, obs, sm = scene
    priors = _as_prior_set(GMRFPrior({"tage": 10.0, "dust2": 10.0}))
    pcs = build_tempered_preconditioners(obs, model, sm, spatial_priors=priors,
                                         betas=(1.0, 0.01), patch=2, verbose=0)
    target, _ = _scene_target(obs, model, sm, priors, pcs, slice_moves=None, verbose=0)
    bands = target["bands"]
    par0 = bands[0]["parametric"]
    assert all(b["parametric"]["signature"] == par0["signature"] for b in bands)
    assert "ln_beta" in par0["P"] and "mass_chol" in par0["P"]
    rng = np.random.default_rng(0)
    u0 = jnp.zeros(model.ndim, jnp.float32)
    u1 = jnp.asarray(0.05 * rng.normal(size=model.ndim), jnp.float32)
    for band in bands:
        P, beta = band["parametric"]["P"], band["beta"]
        own = lambda u: band["tempered"](u, beta)
        shared = lambda u: par0["tempered"](u, beta, P)
        d_own, d_sh = float(own(u1) - own(u0)), float(shared(u1) - shared(u0))
        assert abs(d_sh - d_own) <= 1e-3 * max(1.0, abs(d_own)), (d_sh, d_own)
        g_own, g_sh = np.asarray(jax.grad(own)(u1)), np.asarray(jax.grad(shared)(u1))
        np.testing.assert_allclose(g_sh, g_own, rtol=1e-3, atol=1e-3 * np.abs(g_own).max())
        np.testing.assert_allclose(par0["to_theta"](u1, P), band["to_theta"](u1),
                                   rtol=1e-5, atol=1e-6)
        th = band["to_theta"](u1)
        np.testing.assert_allclose(par0["to_u"](th, P), band["to_u"](th), rtol=1e-4, atol=1e-4)


def test_scene_reference_without_unsampleable_prior(scene):
    """A spatial prior with no exact sampler leaves the reference and is
    tempered with the likelihood instead of being dropped."""
    from spased.fitting import run_replica_exchange
    from spased.priors import GMRFPrior, SpatialPrior

    class Pull(SpatialPrior):
        def log_prior(self, params, layout):
            return -0.5 * jnp.sum((params["dust2"] - 0.3)**2) / 0.5**2

    model, obs, sm = scene
    res = run_replica_exchange(obs, model, sm,
                               spatial_priors=[GMRFPrior({"tage": 10.0}), Pull()],
                               preconditioners="identity", slice_moves=None,
                               num_sweeps=4, verbose=0, **SCENE)
    assert "without Pull" in res["reference"]
    assert np.all(np.isfinite(res["V"]))


def test_scene_kernels_reused_across_calls(scene):
    """A continuation in the same session reuses the target and its compiled
    kernels: no group call of the continued round compiles."""
    from spased.fitting import pt_feasibility, clear_kernel_cache
    model, obs, sm = scene
    clear_kernel_cache()
    kw = dict(rounds=(4, 4), max_replicas=6, batch_size=4, max_tree_depth=3, verbose=0)
    part, _ = pt_feasibility(obs, model, sm, preconditioners="identity", stop_after_sweeps=3,
                             **kw)
    rest, _ = pt_feasibility(obs, model, sm, continue_from=part, stop_after_sweeps=1, **kw)
    groups = rest["rounds"][0]["trace"]["groups"]
    assert len(groups) == 4 and groups[3] and not any(g[5] for g in groups[3])
    clear_kernel_cache()


def test_scene_tempered_preconditioners_with_shared_block(scene_shared):
    """Free shared parameters get a dense shared block in every band."""
    from spased.fitting import run_replica_exchange, build_tempered_preconditioners
    model, obs, sm = scene_shared
    assert "tage" in model.theta_index and "tage" in model.layout.shared_names
    pcs = build_tempered_preconditioners(obs, model, sm, betas=(1.0, 0.01), patch=2,
                                         verbose=0)
    assert all(p["shared_coupling"] is not None for p in pcs)
    assert pcs[1]["shared_coupling"]["beta"] == 0.01
    # bands away from their mode: Gauss-Newton curvature, regularized coarse S
    for p in pcs:
        assert p["shared_coupling"]["curvature"] == "gauss-newton"
        cc = p["coarse_correction"]
        assert cc["curvature"] == "gauss-newton"
        assert cc["eigenvalues"][0] > -1e-6 * abs(cc["eigenvalues"][-1])
        assert np.all(cc["eigenvalues_used"] >= cc["eig_floor"] * (1 - 1e-9))
    res = run_replica_exchange(obs, model, sm, preconditioners=pcs, num_sweeps=4,
                               verbose=0, **SCENE)
    assert np.all(np.isfinite(res["V"]))
    lo, hi = model.layout.bounds()
    assert np.all((res["samples"] >= lo) & (res["samples"] <= hi))



def test_production_ladder_settings_and_manifest(scene_shared):
    """The production entry point applies PRODUCTION_SETTINGS, refuses the
    driver's development options, records overrides and attaches a manifest
    describing the coordinate stack and the frozen kernel."""
    from spased.fitting import (run_production_ladder, sampler_manifest,
                                build_tempered_preconditioners, PRODUCTION_SETTINGS)
    model, obs, sm = scene_shared
    with pytest.raises(TypeError, match="development option"):
        run_production_ladder(obs, model, sm, transport=None)
    with pytest.raises(ValueError, match="production configuration"):
        run_production_ladder(obs, model, sm, local_kernel="nuts")
    pcs = build_tempered_preconditioners(obs, model, sm, betas=(1.0, 0.01), patch=2,
                                         verbose=0)
    res = run_production_ladder(obs, model, sm, preconditioners=pcs, num_sweeps=4,
                                n_replicas=5, warmup_rounds=(16,), step_adapt_sweeps=8,
                                batch_size=4, max_tree_depth=3, keep_every=2, verbose=0)
    s = res["settings"]
    assert s["local_kernel"] == "hmc" and s["metric"] == "lowrank"
    assert s["hmc_length_scale"] == PRODUCTION_SETTINGS["hmc_length_scale"]
    assert s["slices"] and s["slice_patterns_per_sweep"] >= 1
    m = res["manifest"]
    assert m["overrides"] == {"n_replicas": 5, "batch_size": 4}
    assert m["target"]["reference"].startswith("exact joint prior")
    assert set(m["target"]["free_shared"]) == {"tage", "tau"}
    stack = m["coordinates"]["bands"][0]["stack"]
    i = stack.index("bound transforms")
    assert stack[i:i + 4] == ["bound transforms", "reference shift", "per-pixel blocks",
                              "shared block"]
    assert stack[i + 4].startswith("coarse correction")
    assert m["kernel"]["local_kernel"] == "hmc" and m["ladder"]["n_replicas"] == 5
    assert m["partition"] is None and m["weights"] is None
    pickle.loads(pickle.dumps(m))
    assert sampler_manifest(res)["ladder"] == m["ladder"]
