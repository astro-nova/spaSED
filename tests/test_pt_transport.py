"""Transport-assisted swaps (spased.fitting.jax_pt_transport and the driver).

Exactness of the proposal (identity = plain swap, involution with the
Jacobian terms, exact Gaussian transport accepted always), correct target
moments under deliberately wrong maps, the driver's caches after accepted
transport swaps, exact continuation with a frozen family, and the fit on
held-out sweeps.
"""
import pickle

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("blackjax")
import jax.numpy as jnp

from spased.fitting.jax_pt import replica_exchange, _make_transport_pairs
from spased.fitting.jax_pt_transport import (transport_pair_arrays, fit_pt_transport,
                                             evaluate_pt_transport, family_kind,
                                             family_static, curvature_family,
                                             select_transport_strength)

SMALL = dict(warmup_rounds=(16, 32, 64), step_adapt_sweeps=32, batch_size=16,
             max_tree_depth=5, keep_every=1, verbose=0)


def _gauss_target(d=3, tau=3.0, s_lo=0.05, s_hi=0.5, seed=0, nonlinear=False):
    """q = N(0, tau^2 I), V = Gaussian likelihood with per-coordinate widths:
    every pi_beta is Gaussian with known mean and sd per coordinate. One band:
    identity coordinates, or theta = a sinh(u) (nonlinear, Jacobian in
    log_ref)."""
    rng = np.random.default_rng(seed)
    mu = rng.normal(size=d)
    s = np.geomspace(s_lo, s_hi, d)
    mu_j, s_j = jnp.asarray(mu, jnp.float32), jnp.asarray(s, jnp.float32)
    log_q = lambda th: -0.5 * jnp.sum(th ** 2) / tau ** 2
    V = lambda th: -0.5 * jnp.sum(((th - mu_j) / s_j) ** 2)
    sample = lambda r, n: tau * r.standard_normal((n, d))
    if nonlinear:
        a = 0.7
        to_theta = lambda u: a * jnp.sinh(u)
        to_u = lambda th: jnp.arcsinh(th / a)
        log_ref = lambda u: log_q(to_theta(u)) + jnp.sum(jnp.log(a * jnp.cosh(u)))
    else:
        to_theta = to_u = lambda x: x
        log_ref = log_q
    band = {"beta": 1.0, "to_u": to_u, "to_theta": to_theta, "log_ref": log_ref,
            "V": lambda u: V(to_theta(u))}
    target = {"ndim": d, "V_theta": V, "sample_reference": sample, "bands": [band]}

    def moments(beta):
        p = 1.0 / tau ** 2 + beta / s ** 2
        return beta * mu / s ** 2 / p, 1.0 / np.sqrt(p)

    return target, moments


def _family(moments, betas, d, rank=0, rng=None, mean_shift=0.0, log_sig_shift=0.0,
            L_scale=0.0):
    """The exact affine family of a Gaussian ladder in identity coordinates,
    optionally made wrong: shifted means / scales and a low-rank part. With
    ``rng`` the errors differ from slot to slot (errors common to all slots
    cancel in ``T = A_j A_i^-1``); without, they are common (an exact map)."""
    m = np.stack([moments(b)[0] for b in betas])
    sd = np.stack([moments(b)[1] for b in betas])
    N = len(betas)
    wob = (lambda: rng.standard_normal((N, d))) if rng is not None else (lambda: 1.0)
    U = np.zeros((d, rank))
    L = np.zeros((N, rank, rank))
    if rank:
        U, _ = np.linalg.qr(rng.standard_normal((d, rank)))
        A = rng.standard_normal((N, rank, rank))
        L[:] = L_scale * (A + np.swapaxes(A, 1, 2))
    return {"version": 1, "ndim": d, "band": 0, "band_beta": 1.0,
            "betas": np.asarray(betas, float), "s": np.linspace(0.0, 1.0, N),
            "m_base": (m + mean_shift * sd * wob()).astype(np.float32),
            "m_cv": np.zeros_like(m, dtype=np.float32),
            "log_sig": (np.log(sd) + log_sig_shift * wob()).astype(np.float32),
            "U": U.astype(np.float32), "L": L.astype(np.float32),
            "gamma": 0.0, "alpha_mean": 1.0, "alpha_scale": 1.0}


def _pairs(fam, band, x, y, i, j, betas):
    """The driver's pair function on explicit neighbour pairs (slots i ->
    j = i + 1; the maps are indexed by the pair's lower slot)."""
    assert np.all(np.asarray(j) == np.asarray(i) + 1)
    L, R = transport_pair_arrays(fam, betas)
    fn = _make_transport_pairs(band, family_kind(fam))
    b = np.asarray(betas, np.float32)
    return fn(x, y, {k: v[i] for k, v in L.items()}, {k: v[i] for k, v in R.items()},
              b[i], b[j], family_static(fam, jnp.float32))


LADDER = np.concatenate([[0.0], np.geomspace(1e-3, 1.0, 12)])


def test_identity_map_is_the_plain_swap():
    """Zero strength: every map is the identity; in nonlinear band
    coordinates the transport ratio is still the plain swap ratio (the band
    Jacobians cancel) and the states only change slots."""
    d = 3
    target, moments = _gauss_target(d, nonlinear=True)
    fam = dict(_family(moments, LADDER, d, rank=2, rng=np.random.default_rng(1),
                       mean_shift=0.3, log_sig_shift=0.2, L_scale=0.3),
               alpha_mean=0.0, alpha_scale=0.0)
    rng = np.random.default_rng(2)
    n = 8
    i = rng.integers(0, len(LADDER) - 1, n)
    j = i + 1
    x = rng.normal(size=(n, d)).astype(np.float32)
    y = rng.normal(size=(n, d)).astype(np.float32)
    lr, th_i, th_j = _pairs(fam, target["bands"][0], x, y, i, j, LADDER)
    V = jax.vmap(target["V_theta"])
    plain = (LADDER[j] - LADDER[i]) * (np.asarray(V(x)) - np.asarray(V(y)))
    np.testing.assert_allclose(np.asarray(lr), plain, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(np.asarray(th_i), y, atol=1e-5)
    np.testing.assert_allclose(np.asarray(th_j), x, atol=1e-5)


def test_transport_swap_is_an_involution_with_consistent_ratio():
    """Applying the proposal to its own output returns the original pair,
    and the log ratio changes sign (detailed balance of the paired move),
    with a random rank-2 map in nonlinear band coordinates."""
    d = 3
    target, moments = _gauss_target(d, nonlinear=True)
    fam = _family(moments, LADDER, d, rank=2, rng=np.random.default_rng(3),
                  mean_shift=0.4, log_sig_shift=-0.3, L_scale=0.4)
    rng = np.random.default_rng(4)
    n = 8
    i = rng.integers(0, len(LADDER) - 1, n)
    j = i + 1
    x = (0.5 * rng.normal(size=(n, d))).astype(np.float32)
    y = (0.5 * rng.normal(size=(n, d))).astype(np.float32)
    lr, a, b = _pairs(fam, target["bands"][0], x, y, i, j, LADDER)
    lr2, x2, y2 = _pairs(fam, target["bands"][0], np.asarray(a), np.asarray(b), i, j, LADDER)
    np.testing.assert_allclose(np.asarray(x2), x, atol=1e-4)
    np.testing.assert_allclose(np.asarray(y2), y, atol=1e-4)
    ok = np.isfinite(np.asarray(lr))
    assert ok.all()
    np.testing.assert_allclose(np.asarray(lr2), -np.asarray(lr), rtol=1e-4, atol=5e-3)


def test_exact_gaussian_transport_is_always_accepted():
    """With the exact affine maps between Gaussian temperatures, pairs drawn
    from their own temperatures are accepted with probability one, while
    plain swaps across the same gaps mostly fail."""
    d = 6
    target, moments = _gauss_target(d, s_lo=0.02, s_hi=0.2)
    fam = _family(moments, LADDER, d)
    rng = np.random.default_rng(5)
    n = 64
    i = rng.integers(0, len(LADDER) - 1, n)
    j = i + 1
    draw = lambda k: np.stack([moments(LADDER[q])[0] + moments(LADDER[q])[1]
                               * rng.standard_normal(d) for q in k]).astype(np.float32)
    x, y = draw(i), draw(j)
    lr, _, _ = _pairs(fam, target["bands"][0], x, y, i, j, LADDER)
    np.testing.assert_allclose(np.asarray(lr), 0.0, atol=2e-2)
    plain = dict(fam, alpha_mean=0.0, alpha_scale=0.0)
    lp, _, _ = _pairs(plain, target["bands"][0], x, y, i, j, LADDER)
    assert np.mean(np.exp(np.minimum(0.0, np.asarray(lp)))) < 0.6


def test_transport_moments_under_imperfect_maps():
    """Transport swaps with deliberately wrong maps (shifted means, scales, a
    random low-rank part) mixed with plain swaps: beta = 1 moments exact;
    transported states' V and summaries recomputed (caches consistent)."""
    d = 4
    target, moments = _gauss_target(d, s_lo=0.1, s_hi=0.6, seed=6)
    grid = np.concatenate([[0.0], np.geomspace(1e-3, 1.0, 30)])
    fam = _family(moments, grid, d, rank=1, rng=np.random.default_rng(7), mean_shift=0.5,
                  log_sig_shift=0.3, L_scale=0.3)
    res = replica_exchange(target, num_sweeps=3000, rng_seed=8, transport=fam,
                           transport_probability=0.5, **SMALL)
    assert res["settings"]["transport"] and res["transport"] is fam
    used = np.asarray(res["swap_transport"]) == 1
    assert used.sum() > 1000
    p_t = np.asarray(res["swap_prob_transport"])[used]
    assert 0.05 < np.mean(p_t) < 0.95                    # the maps are really wrong
    x = res["samples"]
    m1, sd1 = moments(1.0)
    assert np.all(np.abs(x.mean(axis=0) - m1) < 0.15 * sd1)
    np.testing.assert_allclose(x.std(axis=0), sd1, rtol=0.1)
    # caches: V and summaries of every slot match its state
    th = np.asarray(res["state"]["theta"])
    np.testing.assert_allclose(res["state"]["V"], np.asarray(jax.vmap(target["V_theta"])(th)),
                               rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(res["state"]["S"], th, atol=1e-5)
    rd = [r for r in res["rounds"] if r["respaced"]][-1]
    assert np.all(np.isfinite(rd["rejection_transport"]))
    pickle.loads(pickle.dumps(res))


def test_transport_continuation_is_exact():
    """Stopping and resuming with the family inherited from the checkpoint
    reproduces an uninterrupted run (warmup and production)."""
    d = 3
    target, moments = _gauss_target(d, seed=9)
    fam = _family(moments, LADDER, d, mean_shift=0.2)
    kw = dict(SMALL, warmup_rounds=(8, 8), step_adapt_sweeps=4)
    full = replica_exchange(target, num_sweeps=6, rng_seed=10, transport=fam, **kw)
    part = replica_exchange(target, num_sweeps=6, rng_seed=10, transport=fam,
                            stop_after_sweeps=11, **kw)
    assert part["state"]["phase"] == "warmup"
    part = replica_exchange(target, num_sweeps=6, continue_from=part, stop_after_sweeps=7,
                            **kw)
    rest = replica_exchange(target, num_sweeps=6, continue_from=part, **kw)
    assert rest["settings"]["transport"]
    np.testing.assert_array_equal(rest["V"], full["V"])
    np.testing.assert_array_equal(rest["identity"], full["identity"])
    np.testing.assert_array_equal(rest["swap_prob_transport"], full["swap_prob_transport"])
    # explicitly off: plain swaps only
    off = replica_exchange(target, num_sweeps=2, continue_from=rest, transport=None, **kw)
    assert not off["settings"]["transport"]
    assert np.all(np.isnan(np.asarray(off["swap_prob_transport"])[-2:]))


def test_fit_transport_on_held_out_sweeps():
    """Fit from one warmup round's kept states of a Gaussian ladder: on the
    untouched test block transport swaps cut the summed rejection, the
    selected strength is nonzero, and the frozen family runs in the
    sampler with higher transport than plain acceptance."""
    d = 8
    target, moments = _gauss_target(d, s_lo=0.02, s_hi=0.2, seed=11)
    kw = dict(SMALL, warmup_rounds=(16, 32, 96), step_adapt_sweeps=0)
    res = replica_exchange(target, num_sweeps=0, rng_seed=12, keep_warmup_states=1, **kw)
    assert res["rounds"][-1]["slot_states"].shape[0] == 48
    fam, rep = fit_pt_transport(res, target, rank=2, batch_size=16, verbose=False)
    assert fam["alpha_mean"] > 0 or fam["alpha_scale"] > 0
    assert rep["test_Lambda_transport"] < 0.6 * rep["test_Lambda_plain"], rep
    ev = evaluate_pt_transport(fam, res, target, batch_size=16)
    assert ev["Lambda_transport"] < ev["Lambda_plain"]
    pickle.loads(pickle.dumps(fam))
    more = replica_exchange(target, num_sweeps=200, continue_from=res, transport=fam, **kw)
    used = np.isfinite(np.asarray(more["swap_prob_transport"]))
    assert (np.nanmean(np.asarray(more["swap_prob_transport"])[used])
            > np.nanmean(np.asarray(more["swap_prob_plain"])[used]))


# ---------------------------------------------------------------------------
# per-pixel curvature maps ("blocks")
# ---------------------------------------------------------------------------

def _block_target(n_pix=6, k=2, n_shared=1, seed=20, nonlinear=False):
    """Shared coordinate(s) ~ N(0, 1) (prior only), and per pixel a k-vector
    with Gaussian prior N(0, Q_p^-1) and Gaussian likelihood of precision H_p
    around m_p: every tempered target is Gaussian per pixel, precision
    Q_p + beta H_p, mean (Q_p + beta H_p)^-1 beta H_p m_p. Parameter-major
    layout (as the scene's theta). Local moves in a band whitening the
    beta = 1 posterior; transport in ``coordinate_bands[0]``: the identity
    (or theta = a sinh(y), a nonlinear coordinate with its Jacobian)."""
    rng = np.random.default_rng(seed)
    d = n_shared + n_pix * k
    pb = n_shared + np.arange(k)[None, :] * n_pix + np.arange(n_pix)[:, None]   # (n_pix, k)

    def spd(scale):
        A = rng.normal(size=(n_pix, k, k))
        return scale * (A @ np.swapaxes(A, 1, 2) + 0.5 * np.eye(k))

    Q, H = spd(0.3), spd(30.0)
    m = rng.normal(size=(n_pix, k))
    Qf, Hf = np.zeros((d, d)), np.zeros((d, d))
    Qf[:n_shared, :n_shared] = np.eye(n_shared)
    mf = np.zeros(d)
    for p in range(n_pix):
        Qf[np.ix_(pb[p], pb[p])] = Q[p]
        Hf[np.ix_(pb[p], pb[p])] = H[p]
        mf[pb[p]] = m[p]
    Q_j, H_j, m_j = (jnp.asarray(a, jnp.float32) for a in (Qf, Hf, mf))
    log_q = lambda th: -0.5 * th @ Q_j @ th
    V = lambda th: -0.5 * (th - m_j) @ H_j @ (th - m_j)
    Lq = np.linalg.cholesky(np.linalg.inv(Qf))
    sample = lambda r, n: r.standard_normal((n, d)) @ Lq.T

    def moments(beta):
        P = Qf + beta * Hf
        C = np.linalg.inv(P)
        return C @ (beta * Hf @ mf), C

    m1, C1 = moments(1.0)
    S1 = np.linalg.cholesky(C1)
    Si = jnp.asarray(np.linalg.inv(S1), jnp.float32)
    S1j, m1j = jnp.asarray(S1, jnp.float32), jnp.asarray(m1, jnp.float32)
    cold = {"beta": 1.0, "to_theta": lambda u: m1j + S1j @ u,
            "to_u": lambda th: Si @ (th - m1j),
            "log_ref": lambda u: log_q(m1j + S1j @ u), "V": lambda u: V(m1j + S1j @ u)}
    tau = 3.0
    hot = {"beta": 0.01, "to_theta": lambda u: tau * u, "to_u": lambda th: th / tau,
           "log_ref": lambda u: log_q(tau * u), "V": lambda u: V(tau * u)}
    if nonlinear:
        a = 0.8
        to_theta = lambda y: a * jnp.sinh(y)
        to_u = lambda th: jnp.arcsinh(th / a)
        coord = {"beta": 1.0, "to_theta": to_theta, "to_u": to_u,
                 "log_ref": lambda y: log_q(to_theta(y)) + jnp.sum(jnp.log(a * jnp.cosh(y))),
                 "V": lambda y: V(to_theta(y))}
    else:
        coord = {"beta": 1.0, "to_theta": lambda y: y, "to_u": lambda th: th,
                 "log_ref": log_q, "V": V}
    target = {"ndim": d, "V_theta": V, "sample_reference": sample, "bands": [cold, hot],
              "coordinate_bands": [coord]}
    fam = curvature_family(Q, H, np.zeros((n_pix, k)), np.einsum("pjk,pk->pj", H, m),
                           np.zeros(d), pb, d, ("coordinate_band", 0))
    return target, fam, moments


def test_block_zero_strength_is_the_plain_swap():
    """Curvature family at zero strength: identical maps everywhere, so the
    transport ratio is the plain one and states only change slots (nonlinear
    coordinates)."""
    target, fam, _ = _block_target(nonlinear=True)
    fam = dict(fam, alpha_values=np.zeros(3))
    rng = np.random.default_rng(21)
    n, d = 8, target["ndim"]
    i = rng.integers(0, len(LADDER) - 1, n)
    j = i + 1
    x = (0.5 * rng.normal(size=(n, d))).astype(np.float32)
    y = (0.5 * rng.normal(size=(n, d))).astype(np.float32)
    lr, th_i, th_j = _pairs(fam, target["coordinate_bands"][0], x, y, i, j, LADDER)
    V = jax.vmap(target["V_theta"])
    plain = (LADDER[j] - LADDER[i]) * (np.asarray(V(x)) - np.asarray(V(y)))
    np.testing.assert_allclose(np.asarray(lr), plain, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(np.asarray(th_i), y, atol=1e-5)
    np.testing.assert_allclose(np.asarray(th_j), x, atol=1e-5)


def test_block_transport_is_an_involution():
    """Per-pixel maps at partial strength in nonlinear coordinates: applying
    the proposal twice returns the pair, and ln r changes sign."""
    target, fam, _ = _block_target(nonlinear=True)
    fam = dict(fam, alpha_values=np.array([0.3, 0.7, 1.0]))
    rng = np.random.default_rng(22)
    n, d = 8, target["ndim"]
    i = rng.integers(0, len(LADDER) - 1, n)
    j = i + 1
    x = (0.3 * rng.normal(size=(n, d))).astype(np.float32)
    y = (0.3 * rng.normal(size=(n, d))).astype(np.float32)
    band = target["coordinate_bands"][0]
    lr, a, b = _pairs(fam, band, x, y, i, j, LADDER)
    lr2, x2, y2 = _pairs(fam, band, np.asarray(a), np.asarray(b), i, j, LADDER)
    assert np.all(np.isfinite(np.asarray(lr)))
    np.testing.assert_allclose(np.asarray(x2), x, atol=1e-4)
    np.testing.assert_allclose(np.asarray(y2), y, atol=1e-4)
    np.testing.assert_allclose(np.asarray(lr2), -np.asarray(lr), rtol=1e-4, atol=5e-3)


def test_block_exact_gaussian_transport_is_always_accepted():
    """With the exact per-pixel curvature and gradients, centres and scales
    from the same surrogate are the exact tempered Gaussians: pairs drawn
    from their own temperatures are always accepted (the shared coordinate
    is left as it is, which is exact for it); plain swaps mostly fail."""
    target, fam, moments = _block_target()
    band = target["coordinate_bands"][0]
    rng = np.random.default_rng(23)
    n, d = 64, target["ndim"]
    i = rng.integers(0, len(LADDER) - 1, n)
    j = i + 1

    def draw(k):
        out = []
        for q in k:
            mu, C = moments(LADDER[q])
            out.append(mu + np.linalg.cholesky(C) @ rng.standard_normal(d))
        return np.stack(out).astype(np.float32)

    x, y = draw(i), draw(j)
    lr, _, _ = _pairs(fam, band, x, y, i, j, LADDER)
    np.testing.assert_allclose(np.asarray(lr), 0.0, atol=2e-2)
    lp, _, _ = _pairs(dict(fam, alpha_values=np.zeros(3)), band, x, y, i, j, LADDER)
    assert np.mean(np.exp(np.minimum(0.0, np.asarray(lp)))) < 0.6


def test_block_transport_moments_in_the_sampler():
    """Curvature maps from a wrong surrogate (likelihood curvature 3x with the
    gradient unchanged, so wrong centres and scales) mixed with plain swaps in
    the driver: beta = 1 moments exact, caches consistent, transport swaps
    attempted and partly accepted."""
    target, fam, moments = _block_target(seed=24)
    fam = dict(fam, H=3.0 * fam["H"], g_V=fam["g_V"] + 0.5)
    res = replica_exchange(target, num_sweeps=2500, rng_seed=25, transport=fam,
                           transport_probability=0.5, **SMALL)
    used = np.asarray(res["swap_transport"]) == 1
    assert used.sum() > 1000
    p_t = np.asarray(res["swap_prob_transport"])[used]
    assert 0.05 < np.mean(p_t) < 0.97                    # the maps are really wrong
    x = res["samples"]
    m1, C1 = moments(1.0)
    sd = np.sqrt(np.diag(C1))
    assert np.all(np.abs(x.mean(axis=0) - m1) < 0.15 * sd)
    np.testing.assert_allclose(x.std(axis=0), sd, rtol=0.12)
    th = np.asarray(res["state"]["theta"])
    np.testing.assert_allclose(res["state"]["V"], np.asarray(jax.vmap(target["V_theta"])(th)),
                               rtol=1e-4, atol=1e-3)
    pickle.loads(pickle.dumps(res))


def test_select_curvature_strength_on_held_out_sweeps():
    """Strength selection on a warmup round's kept states: the exact
    curvature family is chosen at nonzero strength and cuts the summed
    rejection on the evaluation sweeps."""
    target, fam, _ = _block_target(seed=26)
    kw = dict(SMALL, warmup_rounds=(16, 32, 64), step_adapt_sweeps=0)
    res = replica_exchange(target, num_sweeps=0, rng_seed=27, keep_warmup_states=1, **kw)
    fam2, rep = select_transport_strength(fam, res, target, batch_size=16, verbose=False)
    assert np.any(rep["alpha_values"] > 0)
    assert rep["eval_Lambda_transport"] < 0.6 * rep["eval_Lambda_plain"], rep
    assert len(np.intersect1d(rep["select_sweeps"], rep["eval_sweeps"])) == 0
