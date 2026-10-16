"""The development driver's hooks (spased.dev.jax_pt_dev): shared-parameter
slice moves, pooled metrics for fixed-temperature chains, extra moves, and
the block regularization of preconditioner re-estimation. Toy targets from
tests/test_replica_exchange.py."""
import pickle

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("blackjax")
import jax.numpy as jnp

from spased.dev.jax_pt_dev import replica_exchange, fixed_temperature_start
from test_replica_exchange import SMALL, _linear_band, _gaussian_reference, _field_target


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


def test_pooled_metric_keeps_offsets_between_chains_out():
    """Chains in two components with a common covariance: the chain-centred
    pooled fit recovers the within-component scale along the offset and whitens
    the within-component covariance; an uncentred pooled fit takes the offset
    for width."""
    from spased.dev.jax_pt_dev import _fit_metric, _fit_metric_pooled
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
    from spased.dev.jax_pt_dev import _fit_metric, _fit_metric_pooled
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
    from spased.dev.jax_pt_dev import fixed_temperature_start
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


def test_regularized_blocks():
    from spased.dev.jax_pt_dev import _regularized_blocks
    rng = np.random.default_rng(2)
    U, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    H = ((U * np.array([-1.0, 1e-6, 4.0])) @ U.T)[None]
    L = _regularized_blocks(H, np.eye(3)[None], max_stretch=30.0)
    np.testing.assert_allclose(np.linalg.eigvalsh(L[0] @ L[0].T),
                               np.sort([1.0, 1 / 900, 4.0]), rtol=1e-6, atol=1e-9)


# ---------------------------------------------------------------------------
# scene model (toy SSP scene)
# ---------------------------------------------------------------------------
