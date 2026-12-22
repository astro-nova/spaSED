"""
physical_kernel.py -- reflective HMC in physical coordinates, shared by the samplers (development).

Design and status: ``todo/physical_kernel.md``. Driver-agnostic building blocks: a sampler (the standalone SMC in
:mod:`spased.dev.smc_mutation`, or a replica-exchange driver) supplies the samples its metric is built from and
does its own tuning (step sizes, trajectory lengths); nothing here is tuned.

- **Space** (:func:`make_space`): the physical parameters theta with their prior box, the reference density
  ``log q(theta)`` and the tempered log ratio ``V(theta)`` (density ``log q + beta V``), and optionally the
  **luminosity shear** of the amplitude parameters: ``w = theta`` except ``w[idx] = theta[idx] + g(phi)`` for each
  declared log10 amplitude, with ``g`` the log10 noise-weighted flux response of its component evaluated with
  **every mapped amplitude at a fixed value x_d** (:func:`shear_offset`), so ``g`` does not depend on the amplitude
  block: the map is unit triangular, its Jacobian determinant is exactly 1, and ``theta = w - g`` is explicit. The
  potential in w equals the physical potential at corresponding states (no Jacobian term). ``g`` only decides how
  well the coordinate preconditions (it compensates one noise-weighted flux normalization, not colours).
  **Strength** (design 2026-11-18, § Stage-adaptive shear strength): optionally ``w[idx] = theta[idx] + s g(phi)``
  with a fixed per-entry strength s (:func:`shear_strength` estimates it from weighted samples, per pixel or pooled
  per amplitude field); any fixed finite s keeps the map unit triangular. s is an explicit argument everywhere
  (never a value inside a compiled closure); s = None means the full shear (s = 1).
- **Walls:** the non-amplitude entries keep their axis-aligned walls in w (exact reflections, Neal 2011 sec. 5.1;
  Pakman & Paninski 2014). The amplitude entries have no walls in w; their prior bounds become curved surfaces
  ``w[idx] - g(phi) in [lo, hi]``. A proposal is rejected when any leapfrog position (after a drift) recovers an
  amplitude outside its box: the set of visited positions is the same for the reversed trajectory, so the rule is
  reversal-invariant and the kernel stays exact.
- **Metric** (:func:`build_affine_metric`): ``w = c + A z`` with ``A A^T = Sigma`` from weighted samples (an SMC
  population, or one rung's warmup history): the curvature ``Q + beta G`` in theta (Q the continuity prior's exact
  curvature, G the Gauss-Newton matrix of the weighted predictions at the samples' weighted mean) carried into w
  through the shear's Jacobian at the mean (``T^T (Q + beta G) T``), and the collective block (shared values,
  uniform shifts of spatial parameters, in w) replaced by the samples' covariance (:func:`affine_dense_covariance`).
  Dense: validation only (refused above ``max_ndim``). The kernel uses only the operations of the metric
  (:func:`dense_ops`: apply A, row A^T e_i, solve), so a scalable form can replace it.
- **Kernel** (:func:`make_affine_kernel`): one HMC transition per chain (fresh momentum, per-chain eps and L,
  Metropolis correction), with the collision cap and the boundary rule above. The metric and beta are either
  shared by all chains (an SMC stage) or one per chain (replica-exchange rungs).

Outputs of the kernel (per chain): 0 theta_new, 1 V(theta_new), 2 dH (inf when capped or out of the box),
3 acceptance probability, 4 squared jump of the proposal in z, 5 accepted, 6 rejected for a numerical reason
(energy error above the threshold, cap, or boundary), 7 collisions, 8 collisions at zero elapsed time, 9 largest
collisions in one drift, 10 cap flag, 11 boundary flag. An energy divergence alone is ``6 & ~10 & ~11``.
"""

import numpy as np
import jax
import jax.numpy as jnp

from ..utils.jax_dtype import float_dtype as _float_dtype
from .jax_smc2 import SMCStop

__all__ = ["make_space", "shear_offset", "to_w", "to_theta", "reflect_drift", "affine_reflect_drift", "dense_ops",
           "continuity_dense", "affine_dense_covariance", "build_affine_metric", "make_affine_kernel",
           "scene_shear", "energy_divergent", "shear_strength", "make_retry_kernel", "make_involution", "log_jacobian", "KERNEL_VERSION"]

KERNEL_VERSION = "2026-11-25a"     # + optional lockstep filling (fill=True); the default kernel unchanged

_RANK_TOL = 1e-12          # numerical criterion: eigenvalue <= _RANK_TOL x the largest counts as rank deficient
_S_FLOOR = 1e-30           # the amplitude map's floor of the summed response (pixels without data)
_BATCH = 1024              # host batch for mapping samples into w (memory only)


# ---------------------------------------------------------------------------
# the space and the luminosity shear
# ---------------------------------------------------------------------------

def make_space(log_q, V, lo, hi, ndim, metric_parts=None, collective=None, shear=None, log_idx=None):
    """The physical space of a target.

    ``log_q(theta)``, ``V(theta)``: JAX functions of one state (density ``log q + beta V``). ``lo``, ``hi``: the
    prior box ``(ndim,)`` (infinite: no wall). ``metric_parts``: ``{"continuity": [{"idx", "prec"}],
    "weighted_predictions": theta -> flat sqrt(w) * prediction or None}``. ``collective``: ``{"names",
    "directions" (k, ndim)}``. ``shear``: None or ``{"idx": theta indices of the amplitude entries, "x_d": their
    fixed values, "g": theta -> offsets (len(idx),), "names": optional}``; ``g`` is always called with every mapped
    amplitude at ``x_d`` (:func:`shear_offset`), whatever it does with them.

    ``log_idx`` (2026-12-22): theta indices sampled in their logarithm, ``w[i] = ln theta[i]`` (declared by the
    components, ``Parameter.coordinate``). The density in w is that of theta times the Jacobian prod theta[i]
    (:func:`log_jacobian`), so the target, its prior included, is unchanged. The walls stay axis-aligned. Not
    together with a shear."""
    dtype = _float_dtype()
    d = int(ndim)
    lo, hi = np.asarray(lo, float).reshape(-1), np.asarray(hi, float).reshape(-1)
    if lo.shape != (d,) or hi.shape != (d,) or np.any(lo >= hi):
        raise ValueError("make_space: lo, hi must be (ndim,) with lo < hi")
    lo_w, hi_w = lo.copy(), hi.copy()
    sh = None
    if shear is not None:
        idx = np.asarray(shear["idx"], int).reshape(-1)
        x_d = np.asarray(shear["x_d"], float).reshape(-1)
        if idx.size == 0 or len(np.unique(idx)) != idx.size or x_d.shape != idx.shape \
                or np.any((idx < 0) | (idx >= d)):
            raise ValueError("make_space: shear idx must be distinct theta indices with one x_d each")
        lo_w[idx], hi_w[idx] = -np.inf, np.inf
        names = list(shear.get("names") or [])
        sizes = shear.get("sizes")
        if sizes is None:                                   # one block per name, equal sizes (scene_shear's layout)
            sizes = [idx.size // len(names)] * len(names) if names and idx.size % len(names) == 0 else [idx.size]
        sizes = [int(n_) for n_ in sizes]
        if sum(sizes) != idx.size:
            raise ValueError("make_space: shear sizes must add up to the number of amplitude entries")
        sh = {"idx": idx, "x_d": x_d, "g": shear["g"], "names": names, "sizes": sizes,
              "idx_j": jnp.asarray(idx, jnp.int32), "x_d_j": jnp.asarray(x_d, dtype),
              "lo_a": jnp.asarray(lo[idx], dtype), "hi_a": jnp.asarray(hi[idx], dtype)}
    lg = None
    if log_idx is not None and len(log_idx):
        idx = np.asarray(log_idx, int).reshape(-1)
        if shear is not None:
            raise ValueError("make_space: log coordinates together with a shear are not supported")
        if len(np.unique(idx)) != idx.size or np.any((idx < 0) | (idx >= d)):
            raise ValueError("make_space: log_idx must be distinct theta indices")
        if np.any(lo[idx] <= 0):
            raise ValueError(f"make_space: log coordinates need a lower bound above zero (entries "
                             f"{idx[lo[idx] <= 0].tolist()})")
        lo_w[idx], hi_w[idx] = np.log(lo[idx]), np.log(hi[idx])
        lg = {"idx": idx}
    if collective is not None:
        D = np.asarray(collective["directions"], np.float64)
        if D.ndim != 2 or D.shape[1] != d:
            raise ValueError("make_space: collective directions must be (k, ndim)")
        collective = {"names": list(collective["names"]), "directions": D}
    return {"log_q": log_q, "V": V, "ndim": d,
            "lo": jnp.asarray(lo, dtype), "hi": jnp.asarray(hi, dtype),
            "lo_w": jnp.asarray(lo_w, dtype), "hi_w": jnp.asarray(hi_w, dtype),
            "metric_parts": metric_parts or {}, "collective": collective, "shear": sh, "log": lg, "_compiled": {}}


def shear_offset(space, x):
    """``g(phi)``: the shear offsets of the amplitude entries at ``x`` (theta or w: they differ only in the
    amplitude entries, which are set to x_d first, so the offset is the same for both)."""
    sh = space["shear"]
    return sh["g"](x.at[sh["idx_j"]].set(sh["x_d_j"].astype(x.dtype))).astype(x.dtype)


def _scaled_offset(space, x, s):
    g = shear_offset(space, x)
    return g if s is None else g * jnp.asarray(s, g.dtype)


def to_w(space, theta, s=None):
    """Physical theta -> the kernel's coordinates w (identity without a shear); ``s``: the per-entry strength
    (None: the full shear)."""
    if space.get("log") is not None:
        i = space["log"]["idx"]
        return theta.at[i].set(jnp.log(theta[i]))
    if space["shear"] is None:
        return theta
    return theta.at[space["shear"]["idx_j"]].add(_scaled_offset(space, theta, s))


def to_theta(space, w, s=None):
    """w -> physical theta (the exact inverse of :func:`to_w` with the same ``s``)."""
    if space.get("log") is not None:
        i = space["log"]["idx"]
        return w.at[i].set(jnp.exp(w[i]))
    if space["shear"] is None:
        return w
    return w.at[space["shear"]["idx_j"]].add(-_scaled_offset(space, w, s))


def log_jacobian(space, w):
    """ln |d theta / d w|: the sum of the log coordinates (0 for the identity and the shear)."""
    return 0.0 if space.get("log") is None else jnp.sum(w[space["log"]["idx"]])


def _cached(space, key, make):
    c = space["_compiled"]
    if key not in c:
        c[key] = make()
    return c[key]


def _map_to_w(space, theta, s=None):
    """``(n, ndim)`` theta -> w on the device in batches (float64 on return); ``s`` the shear strength."""
    TH = np.asarray(theta, np.float64)
    if space.get("log") is not None:
        i = space["log"]["idx"]
        TH = TH.copy()
        TH[:, i] = np.log(TH[:, i])
        return TH
    if space["shear"] is None:
        return TH
    dtype = _float_dtype()
    if s is None:
        fn = _cached(space, "to_w_batch", lambda: jax.jit(jax.vmap(lambda th: to_w(space, th))))
    else:
        fs = _cached(space, "to_w_batch_s", lambda: jax.jit(jax.vmap(lambda th, s_: to_w(space, th, s_),
                                                                     in_axes=(0, None))))
        s_j = jnp.asarray(s, dtype)
        fn = lambda x: fs(x, s_j)
    out = [np.asarray(fn(jnp.asarray(TH[i:i + _BATCH], dtype)), np.float64) for i in range(0, len(TH), _BATCH)]
    return np.concatenate(out) if out else TH


def scene_shear(observations, model, sps):
    """The luminosity shear of a scene: every free single-component spatial parameter that a component declares as
    a log10 amplitude (as :func:`spased.models.amplitude_map.build_amplitude_map` with ``params="auto"``), with
    ``x_d`` the middle of its prior box (the amplitude map's rule) and, per pixel p and amplitude n,
    ``g = log10( sqrt( sum_f w_pf (dF_pf / dx_n)^2 ) / ln 10 )``: the noise-weighted flux response of that
    component (``w`` the spatial response through PSF and resampling, galaxy-wide parameters at their current
    values), i.e. the log10 noise-weighted flux of the component at ``x_d``. Pixels without response get the
    floor (no shear there). Returns None when the model declares no such amplitude."""
    from ..spectral.base import is_model_components
    from ..models import jax_scene_model as jsm
    from ..models.amplitude_map import spatial_response
    if not is_model_components(sps):
        return None
    layout = model.layout
    declared = sps.amplitude_parameters()
    names = [n for n, scale in declared.items()
             if n in layout.theta_index and scale == "log10" and n in layout.spatial_names
             and layout.spec(n).n == 1]
    if not names:
        return None
    dtype = _float_dtype()
    model.prepare_obs(observations, sps)
    proj = model._combined_filter_matrix
    n_pix = layout.n_pix
    sqrt_w = jnp.asarray(np.sqrt(np.maximum(spatial_response(observations, model, sps), 0.0)), dtype)
    lo, hi = layout.bounds()
    all_idx = np.arange(layout.ndim)
    theta_ref = np.asarray(model.theta, float)
    idx, x_d = [], []
    for n in names:
        i_n = all_idx[layout.theta_index[n]]
        l, h = lo[i_n].min(), hi[i_n].max()
        xd = float(0.5 * (l + h)) if np.isfinite(l) and np.isfinite(h) else float(np.median(theta_ref[i_n]))
        idx.append(i_n)
        x_d.append(np.full(len(i_n), xd))
    ln_ln10 = float(np.log10(np.log(10.0)))

    def g(theta):
        params = dict(jsm._unpack_scene_params(theta, layout))
        out = []
        for n in names:
            def f(xn, n=n):
                return jsm._spectral_model_fluxes(dict(params, **{n: xn}), sps, proj, n_pix)
            _, dF = jax.jvp(f, (params[n],), (jnp.ones_like(params[n]),))
            S = jnp.sum((dF * sqrt_w) ** 2, axis=1)
            out.append(0.5 * jnp.log10(jnp.maximum(S, _S_FLOOR)) - ln_ln10)
        return jnp.concatenate(out)
    return {"names": names, "idx": np.concatenate(idx), "x_d": np.concatenate(x_d), "g": g}


# ---------------------------------------------------------------------------
# drifts with reflections
# ---------------------------------------------------------------------------

def reflect_drift(z, p, eps, a, b):
    """Exact drift ``z + eps p`` inside the box [a, b] with elastic reflections at the walls, per coordinate
    (axis-aligned walls separate): the position folds back into the interval and the momentum flips once per
    bounce. Infinite bounds: no wall on that side. Volume-preserving and reversible (Neal 2011, sec. 5.1)."""
    y = z + eps * p
    fin_a, fin_b = jnp.isfinite(a), jnp.isfinite(b)
    both = fin_a & fin_b
    w = jnp.where(both, b - a, 1.0)
    m = jnp.mod(jnp.where(both, y - a, 0.0), 2.0 * w)
    fold = m > w
    z_both = a + jnp.where(fold, 2.0 * w - m, m)
    p_both = jnp.where(fold, -p, p)
    lo_hit = fin_a & ~fin_b & (y < a)                     # one wall below
    hi_hit = fin_b & ~fin_a & (y > b)                     # one wall above
    z_one = jnp.where(lo_hit, 2.0 * a - y, jnp.where(hi_hit, 2.0 * b - y, y))
    p_one = jnp.where(lo_hit | hi_hit, -p, p)
    return jnp.where(both, z_both, z_one), jnp.where(both, p_both, p_one)


def affine_reflect_drift(z, p, theta, eps, apply_A, row_A, lo, hi, max_collisions=None, count_zero_steps=False):
    """Exact drift of ``z`` by ``eps p`` for x = c + A z inside the axis-aligned box [lo, hi] (the walled
    coordinates; infinite bounds: no wall), with elastic reflections in the metric (Neal 2011, sec. 5.1; Pakman &
    Paninski 2014): the earliest wall crossing along the velocity A p, then the momentum reflected about the wall's
    normal in z, n = A^T e_i (``p - 2 (n.p / n.n) n``: flips the normal velocity component, preserves |p|),
    repeated for the remaining time. The metric enters only through ``apply_A(p) -> A p`` and
    ``row_A(i) -> A^T e_i`` (row i of A), so a structured (scalable) metric can replace the dense one without
    changing the collision logic. ``theta`` (x) is tracked alongside z. ``max_collisions`` None: no cap. With a cap
    (the number of collisions allowed per drift, 0 included), ``capped`` marks drifts that would need more (the
    loop stops at the first collision beyond it); the caller rejects the whole proposal (the per-drift collision
    counts are time-reversal symmetric, so the admissible set is reversal-invariant). Returns
    ``(z, p, theta, n_collisions, capped)``, plus the collisions at zero elapsed time with ``count_zero_steps``."""
    big = jnp.asarray(jnp.inf, z.dtype)

    def cond(st):
        _, _, _, trem, n, _ = st
        go = trem > 0
        return go if max_collisions is None else go & (n <= max_collisions)

    def body(st):
        z, p, th, trem, n, n0 = st
        v = apply_A(p)
        t_hi = jnp.where(v > 0, (hi - th) / jnp.where(v > 0, v, 1.0), big)
        t_lo = jnp.where(v < 0, (lo - th) / jnp.where(v < 0, v, 1.0), big)
        t = jnp.maximum(jnp.minimum(t_hi, t_lo), 0.0)
        i = jnp.argmin(t)
        hit = t[i] < trem
        step = jnp.where(hit, t[i], trem)
        z = z + step * p
        th = th + step * v
        row = row_A(i)
        p_ref = p - 2.0 * (row @ p) / (row @ row) * row
        th_wall = th.at[i].set(jnp.where(v[i] > 0, hi[i], lo[i]))
        return (z, jnp.where(hit, p_ref, p), jnp.where(hit, th_wall, th), trem - step,
                n + hit.astype(jnp.int32), n0 + (hit & (step <= 0)).astype(jnp.int32))

    z, p, th, trem, n, n0 = jax.lax.while_loop(cond, body, (z, p, theta, jnp.asarray(eps, z.dtype),
                                                             jnp.zeros((), jnp.int32), jnp.zeros((), jnp.int32)))
    capped = jnp.zeros((), bool) if max_collisions is None else n > max_collisions
    return (z, p, th, n, capped, n0) if count_zero_steps else (z, p, th, n, capped)


def dense_ops(A):
    """The dense metric's operations for :func:`affine_reflect_drift` and the kernel (A lower triangular)."""
    hp = jax.lax.Precision.HIGHEST
    return {"apply": lambda v: jnp.matmul(A, v, precision=hp), "row": lambda i: A[i],
            "solve": lambda r: jax.scipy.linalg.solve_triangular(A, r, lower=True)}


# ---------------------------------------------------------------------------
# the metric
# ---------------------------------------------------------------------------

def continuity_dense(metric_parts, d, beta=None):
    """Dense Q: the continuity prior's curvature, q times the 4-neighbour graph Laplacian per smoothed parameter and
    component (the density is -1/2 sum q (theta_i - theta_j)^2 over vertical and horizontal neighbours). A block
    marked ``"tempered"`` (its term is in V, tempered with the likelihood) counts beta x q; it needs ``beta``."""
    Q = np.zeros((d, d))
    for blk in (metric_parts or {}).get("continuity", []):
        idx = np.asarray(blk["idx"])
        scale = 1.0
        if blk.get("tempered"):
            if beta is None:
                raise ValueError("continuity_dense: a tempered continuity block needs beta")
            scale = float(beta)
        for cc in range(idx.shape[2]):
            q = scale * float(np.asarray(blk["prec"]).reshape(-1)[cc])
            if q == 0:
                continue
            ids = idx[:, :, cc]
            a = np.concatenate([ids[1:, :].ravel(), ids[:, 1:].ravel()])
            b = np.concatenate([ids[:-1, :].ravel(), ids[:, :-1].ravel()])
            np.add.at(Q, (a, a), q)
            np.add.at(Q, (b, b), q)
            np.add.at(Q, (a, b), -q)
            np.add.at(Q, (b, a), -q)
    return Q


def affine_dense_covariance(H0, S, C, Ca):
    """The metric covariance of the block construction (review, 2026-11-17). In the orthonormal basis [S | C]
    (collective coordinates a = S^T dx, contrasts b = C^T dx), with H0 partitioned as [[B, E], [E^T, D]] and Ca the
    samples' covariance of a, the metric precision is [[Ca^{-1} + E D^{-1} E^T, E], [E^T, D]]: the marginal
    covariance of a is exactly Ca, and b | a keeps the curvature-based conditional (precision D, mean
    -D^{-1} E^T a). R = this precision minus H0 is a replacement of the collective block, not a positive
    regularization. Returns Sigma (float64) and a report; raises :class:`SMCStop` (no repair) if Ca or D is not
    numerically positive definite."""
    k, m = S.shape[1], C.shape[1]
    rep = {"rank_collective": k}
    if k:
        ev = np.linalg.eigvalsh(0.5 * (Ca + Ca.T))
        rep.update(collective_eigenvalues=ev.tolist(), collective_condition=float(ev.max() / max(ev.min(), 1e-300)))
        if not (np.all(np.isfinite(ev)) and ev.min() > _RANK_TOL * ev.max()):
            raise SMCStop(f"affine metric: population covariance of the collective coordinates is not numerically "
                          f"positive definite (eigenvalues {ev.tolist()}): investigate (ancestry / duplicates)")
    if m:
        D = C.T @ H0 @ C
        evd = np.linalg.eigvalsh(0.5 * (D + D.T))
        rep.update(contrast_min_eigenvalue=float(evd.min()), contrast_condition=float(evd.max() / max(evd.min(),
                                                                                                       1e-300)))
        if not (np.all(np.isfinite(evd)) and evd.min() > _RANK_TOL * evd.max()):
            raise SMCStop(f"affine metric: Q + beta G is not numerically positive definite on the contrasts "
                          f"(min eigenvalue {evd.min():.3g}): investigate (an unsmoothed spatial parameter?)")
        Dinv = np.linalg.inv(0.5 * (D + D.T))
    if k and m:
        E = S.T @ H0 @ C
        X = Dinv @ E.T                                         # D^{-1} E^T, (m, k)
        rep["coupling_norm"] = float(np.linalg.norm(E))
        Sab = np.block([[Ca, -(X @ Ca).T], [-(X @ Ca), Dinv + X @ Ca @ X.T]])
        U = np.concatenate([S, C], axis=1)
    elif k:
        Sab, U = Ca, S
    else:
        Sab, U = Dinv, C
    return U @ Sab @ U.T, rep


def build_affine_metric(space, theta, weights, beta, max_ndim=None, kind="affine dense (validation)",
                        strength=None):
    """The dense metric in the kernel's coordinates w from weighted samples ``theta`` ``(n, ndim)`` (physical) with
    ``weights`` ``(n,)`` (normalized here) at temperature ``beta``: centre c = the weighted mean of w; curvature
    H0 = T^T (Q + beta J^T J) T with J the Jacobian of the weighted predictions at theta(c) and T = d theta / d w
    at c (identity without a shear); the collective block replaced by the samples' covariance of the collective
    coordinates of w (unbiased weighted estimate). No jitter: a failed factorization raises :class:`SMCStop`.
    ``strength``: the shear strength s (None: the full shear). Returns ``((A, c, zeros(1)) float32, info)``, with s
    (float32) in place of zeros(1) when a strength is given (the kernel's strength argument)."""
    d = int(space["ndim"])
    if max_ndim is not None and d > int(max_ndim):
        raise SMCStop(f"the dense affine metric is a validation tool: ndim {d} > max_ndim {max_ndim}")
    dtype = _float_dtype()
    W = np.asarray(weights, np.float64).reshape(-1)
    W = W / W.sum()
    X = _map_to_w(space, theta, strength)
    c = W @ X
    sh = space["shear"]
    s_j = None if strength is None else jnp.asarray(strength, dtype)
    mapped = sh is not None or space.get("log") is not None
    theta_c = (c if not mapped else
               np.asarray(_cached(space, "to_theta_s", lambda: jax.jit(lambda w, s_: to_theta(space, w, s_)))(
                   jnp.asarray(c, dtype), s_j), np.float64))
    H0 = continuity_dense(space["metric_parts"], d, beta)
    wp = space["metric_parts"].get("weighted_predictions")
    if wp is not None:
        J = np.asarray(_cached(space, "wpjac", lambda: jax.jit(jax.jacfwd(wp)))(jnp.asarray(theta_c, dtype)),
                       np.float64).reshape(-1, d)
        H0 = H0 + float(beta) * (J.T @ J)
    info_shear = None
    if mapped:
        T = np.asarray(_cached(space, "to_theta_jac_s", lambda: jax.jit(jax.jacfwd(
            lambda w, s_: to_theta(space, w, s_))))(jnp.asarray(c, dtype), s_j), np.float64)
        H0 = T.T @ H0 @ T
    if sh is not None:
        off = T[sh["idx"]] - np.eye(d)[sh["idx"]]
        info_shear = {"names": sh["names"], "n_entries": int(len(sh["idx"])),
                      "jacobian_offdiag_norm": float(np.linalg.norm(off))}
    Dc = (space["collective"]["directions"] if space.get("collective") is not None else np.zeros((0, d)))
    if len(Dc):
        U_, sv, _ = np.linalg.svd(Dc.T, full_matrices=True)
        k = int(np.sum(sv > 1e-10 * sv.max()))
    else:
        U_, k = np.eye(d), 0
    S, C = U_[:, :k], U_[:, k:]
    Ca = None
    if k:
        Y = (X - c) @ S
        Ca = (Y * W[:, None]).T @ Y / max(1.0 - np.sum(W ** 2), 1e-300)
    Sigma, rep = affine_dense_covariance(H0, S, C, Ca)
    try:
        A = np.linalg.cholesky(0.5 * (Sigma + Sigma.T))
    except np.linalg.LinAlgError as err:
        raise SMCStop(f"affine metric: Cholesky of Sigma failed ({err}): investigate, no automatic repair")
    sd = np.sqrt(np.diag(Sigma))
    info = {"kind": kind, "fallback": None, "sd_min": float(sd.min()), "sd_max": float(sd.max()),
            "shear": info_shear, **rep}
    third = np.zeros(1, np.float32) if strength is None else np.asarray(strength, np.float32)
    return (A.astype(np.float32), c.astype(np.float32), third), info


# ---------------------------------------------------------------------------
# the shear strength
# ---------------------------------------------------------------------------

def shear_strength(space, theta, weights, kind="per_pixel", groups=None, grid_shape=None, batch=_BATCH):
    """The stage's shear strength s from weighted physical samples ``theta`` ``(n, ndim)`` (design 2026-11-18,
    reviewed): per amplitude entry e (pixel p of an amplitude field), with m_e the amplitude and g_e its offset,

    - ``kind="per_pixel"``: s_e = -Cov_W(m_e, g_e) / Var_W(g_e) (minimises the marginal Var_W(w_e));
    - ``kind="pooled"``: one s per amplitude field, -sum_e Cov_W(m_e, g_e) / sum_e Var_W(g_e) over its resolved
      entries (lower variance, no neighbour differences).

    An entry whose Var_W(g_e) is zero or not resolved in float32 (<= (eps32 max|g_e|)^2, the float32-floor rule)
    gets s_e = 0 (and is left out of the pooled sums). No clipping: any finite s is exact. ``groups`` ``(n,)``
    (0 / 1, e.g. root-family halves) adds the same estimate from each group (stability, reported). ``grid_shape``
    ``(n_y, n_x)``: neighbour differences of s per field (reported; each field's entries in C order). Moments are
    streamed in padded batches of ``batch`` states, shifted by the first state's values (float64 accuracy).
    Returns ``(s (n_entries,) float64, info)``."""
    sh = space["shear"]
    if sh is None:
        raise ValueError("shear_strength: the space has no shear")
    if kind not in ("per_pixel", "pooled"):
        raise ValueError("shear_strength: kind 'per_pixel' or 'pooled'")
    dtype = _float_dtype()
    idx = sh["idx"]
    TH = np.asarray(theta)
    W = np.asarray(weights, np.float64).reshape(-1)
    W = W / W.sum()
    G = None if groups is None else np.asarray(groups, int).reshape(-1)
    n_g = 1 if G is None else 3                              # all, group 0, group 1
    fn = _cached(space, "g_batch", lambda: jax.jit(jax.vmap(lambda th: shear_offset(space, th))))
    batch = int(batch)
    acc, K_m, K_g = None, None, None
    gmax = np.zeros(len(idx))
    for i in range(0, len(TH), batch):
        blk = TH[i:i + batch]
        nb = len(blk)
        if nb < batch:
            blk = np.concatenate([blk, np.repeat(blk[-1:], batch - nb, axis=0)])
        g = np.asarray(fn(jnp.asarray(blk, dtype)), np.float64)[:nb]
        m = np.asarray(blk[:nb][:, idx], np.float64)
        if acc is None:
            K_m, K_g = m[0].copy(), g[0].copy()
            acc = np.zeros((n_g, 5, len(idx)))                # sums of w, w m, w g, w m g, w g g
        gmax = np.maximum(gmax, np.max(np.abs(g), axis=0))
        mc, gc = m - K_m, g - K_g
        for j in range(n_g):
            w = W[i:i + nb] * (1.0 if j == 0 else (G[i:i + nb] == j - 1))
            acc[j, 0] += w.sum()
            acc[j, 1] += w @ mc
            acc[j, 2] += w @ gc
            acc[j, 3] += w @ (mc * gc)
            acc[j, 4] += w @ (gc * gc)
    floor = (np.finfo(np.float32).eps * gmax) ** 2
    sizes = sh.get("sizes")                                  # absent on a space built before 2026-11-18
    if sizes is None:
        nm = sh["names"]
        sizes = [len(idx) // len(nm)] * len(nm) if nm and len(idx) % len(nm) == 0 else [len(idx)]
    bounds = np.cumsum([0] + list(sizes))

    def estimate(a):
        sw = float(a[0, 0])
        if not sw > 0:
            return None
        em, eg = a[1] / sw, a[2] / sw
        cov = a[3] / sw - em * eg
        var = a[4] / sw - eg * eg
        ok = var > floor
        out = np.zeros(len(idx))
        if kind == "per_pixel":
            out[ok] = -cov[ok] / var[ok]
        else:
            for f in range(len(bounds) - 1):
                sl = slice(bounds[f], bounds[f + 1])
                okf = ok[sl]
                if okf.any():
                    out[sl] = np.where(okf, -cov[sl][okf].sum() / var[sl][okf].sum(), 0.0)
        return out, ok

    est = estimate(acc[0])
    if est is None:
        raise SMCStop("shear_strength: zero total weight")
    s, ok = est
    info = {"kind": kind, "n_entries": int(len(idx)), "unresolved": int(np.sum(~ok)), "fields": []}
    for f, name in enumerate(sh["names"] or ["amplitude"] * (len(bounds) - 1)):
        sl = slice(bounds[f], bounds[f + 1])
        sf = s[sl][ok[sl]]
        rec = {"name": name,
               "quantiles_0_5_25_50_75_95_100": (np.percentile(sf, [0, 5, 25, 50, 75, 95, 100]).tolist()
                                                 if sf.size else None),
               "outside_0_1": int(np.sum((sf < 0) | (sf > 1)))}
        if grid_shape is not None and bounds[f + 1] - bounds[f] == int(np.prod(grid_shape)):
            sg = s[sl].reshape(grid_shape)
            nd = np.abs(np.concatenate([(sg[1:, :] - sg[:-1, :]).ravel(), (sg[:, 1:] - sg[:, :-1]).ravel()]))
            rec["neighbour_abs_diff_50_95_max"] = ([float(np.median(nd)), float(np.percentile(nd, 95)),
                                                    float(nd.max())] if nd.size else None)
        info["fields"].append(rec)
    if G is not None:
        halves = [estimate(acc[1]), estimate(acc[2])]
        if all(h is not None for h in halves):
            both = halves[0][1] & halves[1][1]
            d_ = halves[0][0][both] - halves[1][0][both]
            info["split_half"] = {"rms_difference": float(np.sqrt(np.mean(d_ ** 2))) if d_.size else None,
                                  "sd_of_s": float(np.std(s[ok])) if ok.any() else None,
                                  "weight_fractions": [float(acc[1, 0, 0]), float(acc[2, 0, 0])]}
        else:
            info["split_half"] = {"rms_difference": None, "note": "a group carries no weight"}
    return s, info




# ---------------------------------------------------------------------------
# the kernel
# ---------------------------------------------------------------------------

def energy_divergent(out):
    """Energy divergences alone from a kernel's outputs (numerical rejections that are neither cap nor boundary)."""
    rej = np.asarray(out[6], bool)
    if len(out) > 10:
        rej = rej & ~np.asarray(out[10], bool)
    if len(out) > 11:
        rej = rej & ~np.asarray(out[11], bool)
    return rej


def make_affine_kernel(space, div_thr=1000.0, max_collisions=None, per_chain_metric=False, per_chain_beta=False,
                       ops_fn=None, strength_arg=False, fill=False, return_proposal=False):
    """Vmapped, jitted HMC transition in w = c + A z (A lower triangular): per-chain (eps, L) (``L_cap`` the
    batch's largest L), reflections at the walled coordinates by :func:`affine_reflect_drift`, density
    ``log q(theta(w)) + beta V(theta(w))`` with no Jacobian term (A constant, the shear unit triangular), the
    collision cap and the boundary rule (module docstring). Call as ``kern(keys, theta, eps, L, L_cap, beta, A, c,
    unused)``; ``beta``, ``A`` and ``c`` carry a leading chain axis when ``per_chain_beta`` / ``per_chain_metric``.
    Chains past their own L, or whose proposal is already rejected (cap, boundary), drift for zero time.
    ``ops_fn``: ``A -> {"apply", "row", "solve"}`` for a structured metric (``A`` then any pytree, e.g. the
    scalable metric's, :func:`spased.dev.scalable_metric.make_structured_ops`); default :func:`dense_ops`.
    ``strength_arg``: the last argument is the shear strength s ``(n_entries,)`` (shared by all chains), entering
    the forward map, its inverse and the boundary rule; otherwise it is unused and the full shear applies.
    ``fill`` (lockstep filling, user 2026-11-25): each chain makes floor(L_cap / L) consecutive transitions within
    the call's L_cap steps instead of one (a number fixed by the step lengths alone, so the kernel stays exact; the
    gradient of a chain past its own L is computed in lockstep anyway). Outputs 0-11 then summarize the chain's
    transitions: 0 / 1 the final state and V, 2 the first transition's dH, 3 / 4 the mean acceptance probability and
    squared jump, 5 any accepted, 6 any numerical rejection, 7 / 8 summed collisions, 9 the largest, 10 / 11 any cap /
    boundary; added: 12 the number of transitions, 13 the number accepted, 14 any energy divergence (alone), 15 the
    mean over the transitions of acceptance probability x squared jump (paired), 16 / 17 the numbers of transitions
    with an energy divergence / a cap (2026-12-20).
    ``return_proposal`` (2026-12-20, calibration diagnostics; one transition only, not with ``fill``): output 12 is the
    proposal's theta before the Metropolis decision (the last admissible position when capped or out of the box)."""
    if return_proposal and fill:
        raise ValueError("make_affine_kernel: return_proposal applies to single transitions (fill=False)")
    ops_fn = dense_ops if ops_fn is None else ops_fn
    V, log_q = space["V"], space["log_q"]
    lo, hi, lo_w, hi_w = space["lo"], space["hi"], space["lo_w"], space["hi_w"]
    sh, lg = space["shear"], space.get("log")

    def recover(w, s_):
        """theta at w (walled coordinates guard-clipped) and whether an amplitude left its box."""
        th = to_theta(space, jnp.clip(w, lo_w, hi_w), s_)
        if sh is None:
            return th, jnp.zeros((), bool)
        a = th[sh["idx_j"]]
        return th, jnp.any(a < sh["lo_a"]) | jnp.any(a > sh["hi_a"])

    def one(key, theta, eps, L, L_cap, b, A, c, third):
        ops = ops_fn(A)
        s_ = third if (strength_arg and sh is not None) else None

        def f(z):
            w = c + ops["apply"](z)
            th, out = recover(w, s_)
            th = jnp.clip(th, lo, hi)                         # float rounding guard (and rejected states)
            lp = log_q(th) + b * V(th)
            return (lp if lg is None else lp + log_jacobian(space, jnp.clip(w, lo_w, hi_w))), out

        vg = jax.value_and_grad(f, has_aux=True)
        w0 = to_w(space, theta, s_)
        z0 = ops["solve"](w0 - c)
        (lp0, _), g0 = vg(z0)
        k_p, k_u = jax.random.split(key)
        p0 = jax.random.normal(k_p, z0.shape, dtype=z0.dtype)
        H0 = -lp0 + 0.5 * jnp.sum(p0 * p0)
        zero_b = jnp.zeros((), bool)
        zero_i = jnp.zeros((), jnp.int32)

        def leap(i, carry):
            z, p, x, lp, g, err, cap, bnd, nc, nz, nmax = carry
            go = (i < L) & ~cap & ~bnd
            p1 = p + 0.5 * eps * g
            z1, p1, x1, n1, c1, n01 = affine_reflect_drift(z, p1, x, jnp.where(go, eps, 0.0), ops["apply"],
                                                           ops["row"], lo_w, hi_w, max_collisions,
                                                           count_zero_steps=True)
            (lp1, out1), g1 = vg(z1)
            p1 = p1 + 0.5 * eps * g1
            e = (-lp1 + 0.5 * jnp.sum(p1 * p1)) - H0
            e = jnp.where(jnp.isnan(e), jnp.inf, e)
            sel = lambda new, old: jnp.where(go, new, old)
            return (sel(z1, z), sel(p1, p), sel(x1, x), sel(lp1, lp), sel(g1, g),
                    sel(jnp.maximum(err, e), err), cap | (go & c1), bnd | (go & out1),
                    nc + jnp.where(go, n1, 0), nz + jnp.where(go, n01, 0), jnp.maximum(nmax, jnp.where(go, n1, 0)))

        zL, pL, _, lpL, _, err, cap, bnd, ncoll, nzero, nmax = jax.lax.fori_loop(
            0, L_cap, leap, (z0, p0, w0, lp0, g0, jnp.zeros((), z0.dtype), zero_b, zero_b, zero_i, zero_i, zero_i))
        rej = cap | bnd
        dH = (-lpL + 0.5 * jnp.sum(pL * pL)) - H0
        dH = jnp.where(jnp.isnan(dH) | rej, jnp.inf, dH)
        acc_prob = jnp.exp(jnp.minimum(0.0, -dH))
        take = jnp.log(jax.random.uniform(k_u, dtype=z0.dtype)) < -dH
        jump2 = jnp.where(rej, 0.0, jnp.sum((zL - z0) ** 2))
        th_L, _ = recover(c + ops["apply"](zL), s_)
        theta_new = jnp.where(take, jnp.clip(th_L, lo, hi), theta)
        out = (theta_new, V(theta_new), dH, acc_prob, jump2, take, (err > div_thr) | rej, ncoll, nzero, nmax, cap,
               bnd)
        return out + ((jnp.clip(th_L, lo, hi),) if return_proposal else ())

    def one_filled(key, theta, eps, L, L_cap, b, A, c, third):
        """``fill``: floor(L_cap / L) consecutive transitions of L steps each, inside the call's L_cap steps. The
        number depends only on (L, L_cap), never on the state, so the composition of exact transitions is exact.
        Transition 0 uses the single-transition kernel's keys (with L_cap < 2 L the outputs equal it); transition t
        draws its momentum from fold_in(k_p, t) and its uniform from fold_in(k_u, t). A transition rejected early
        (cap, boundary) idles until its L steps have elapsed."""
        ops = ops_fn(A)
        s_ = third if (strength_arg and sh is not None) else None

        def f(z):
            w = c + ops["apply"](z)
            th, out = recover(w, s_)
            th = jnp.clip(th, lo, hi)
            lp = log_q(th) + b * V(th)
            return (lp if lg is None else lp + log_jacobian(space, jnp.clip(w, lo_w, hi_w))), out

        vg = jax.value_and_grad(f, has_aux=True)
        w0 = to_w(space, theta, s_)
        z0 = ops["solve"](w0 - c)
        (lp0, _), g0 = vg(z0)
        k_p, k_u = jax.random.split(key)
        n_tr = jnp.maximum(1, L_cap // L)
        p0 = jax.random.normal(k_p, z0.shape, dtype=z0.dtype)
        H0 = -lp0 + 0.5 * jnp.sum(p0 * p0)
        fz = jnp.zeros((), z0.dtype)
        zero_b = jnp.zeros((), bool)
        zero_i = jnp.zeros((), jnp.int32)

        def leap(i, carry):
            (z, p, x, lp, g, zs, xs, lps, gs, H0_, err, cap, bnd, nc, nz, nmax,
             s_acc, s_j2, n_take, any_ed, any_cap, any_bnd, dH_first, s_esj, n_ed, n_cap) = carry
            t = i // L
            active = t < n_tr
            go = active & ~cap & ~bnd
            p1 = p + 0.5 * eps * g
            z1, p1, x1, n1, c1, n01 = affine_reflect_drift(z, p1, x, jnp.where(go, eps, 0.0), ops["apply"],
                                                           ops["row"], lo_w, hi_w, max_collisions,
                                                           count_zero_steps=True)
            (lp1, out1), g1 = vg(z1)
            p1 = p1 + 0.5 * eps * g1
            e = (-lp1 + 0.5 * jnp.sum(p1 * p1)) - H0_
            e = jnp.where(jnp.isnan(e), jnp.inf, e)
            sel = lambda new, old: jnp.where(go, new, old)
            z, p, x, lp, g = sel(z1, z), sel(p1, p), sel(x1, x), sel(lp1, lp), sel(g1, g)
            err = sel(jnp.maximum(err, e), err)
            cap, bnd = cap | (go & c1), bnd | (go & out1)
            nc, nz = nc + jnp.where(go, n1, 0), nz + jnp.where(go, n01, 0)
            nmax = jnp.maximum(nmax, jnp.where(go, n1, 0))
            # end of a transition: Metropolis correction, then the next transition starts from the chain's state
            end = active & ((i + 1) % L == 0)
            rej = cap | bnd
            dH = (-lp + 0.5 * jnp.sum(p * p)) - H0_
            dH = jnp.where(jnp.isnan(dH) | rej, jnp.inf, dH)
            acc_prob = jnp.exp(jnp.minimum(0.0, -dH))
            ku_t = jnp.where(t == 0, k_u, jax.random.fold_in(k_u, t))
            take = jnp.log(jax.random.uniform(ku_t, dtype=z0.dtype)) < -dH
            jump2 = jnp.where(rej, 0.0, jnp.sum((z - zs) ** 2))
            zn, xn = jnp.where(take, z, zs), jnp.where(take, x, xs)
            lpn, gn = jnp.where(take, lp, lps), jnp.where(take, g, gs)
            pn = jax.random.normal(jax.random.fold_in(k_p, t + 1), z0.shape, dtype=z0.dtype)
            se = lambda new, old: jnp.where(end, new, old)
            s_acc, s_j2 = s_acc + jnp.where(end, acc_prob, 0.0), s_j2 + jnp.where(end, jump2, 0.0)
            n_take = n_take + jnp.where(end & take, 1, 0)
            any_ed = any_ed | (end & (err > div_thr) & ~rej)
            s_esj = s_esj + jnp.where(end, acc_prob * jump2, 0.0)   # paired per transition (2026-12-20)
            n_ed = n_ed + jnp.where(end & (err > div_thr) & ~rej, 1, 0)
            n_cap = n_cap + jnp.where(end & cap, 1, 0)
            any_cap, any_bnd = any_cap | (end & cap), any_bnd | (end & bnd)
            dH_first = jnp.where(end & (t == 0), dH, dH_first)
            return (se(zn, z), se(pn, p), se(xn, x), se(lpn, lp), se(gn, g), se(zn, zs), se(xn, xs), se(lpn, lps),
                    se(gn, gs), se(-lpn + 0.5 * jnp.sum(pn * pn), H0_), se(fz, err), cap & ~end, bnd & ~end,
                    nc, nz, nmax, s_acc, s_j2, n_take, any_ed, any_cap, any_bnd, dH_first, s_esj, n_ed, n_cap)

        init = (z0, p0, w0, lp0, g0, z0, w0, lp0, g0, H0, fz, zero_b, zero_b, zero_i, zero_i, zero_i,
                fz, fz, zero_i, zero_b, zero_b, zero_b, fz, fz, zero_i, zero_i)
        (_, _, _, _, _, zs, _, _, _, _, _, _, _, ncoll, nzero, nmax, s_acc, s_j2, n_take, any_ed, any_cap,
         any_bnd, dH_first, s_esj, n_ed, n_cap) = jax.lax.fori_loop(0, L_cap, leap, init)
        th_s, _ = recover(c + ops["apply"](zs), s_)
        theta_new = jnp.where(n_take > 0, jnp.clip(th_s, lo, hi), theta)   # never accepted: exactly the input
        nf = n_tr.astype(z0.dtype)
        return (theta_new, V(theta_new), dH_first, s_acc / nf, s_j2 / nf, n_take > 0, any_ed | any_cap | any_bnd,
                ncoll, nzero, nmax, any_cap, any_bnd, n_tr, n_take, any_ed, s_esj / nf, n_ed, n_cap)

    ax_b = 0 if per_chain_beta else None
    ax_m = 0 if per_chain_metric else None
    return jax.jit(jax.vmap(one_filled if fill else one, in_axes=(0, 0, 0, 0, None, ax_b, ax_m, ax_m, None)))


def _trajectory_fns(space, ops, c, b, max_collisions):
    """The log density in z (theta = c + A z, no shear) with its gradient, and ``traj(z0, p0, lp0, g0, eps, L, L_cap)``:
    L reflective leapfrog steps (the production kernel's arithmetic: half kick, :func:`affine_reflect_drift`, half
    kick; a capped drift ends the trajectory) followed by the momentum flip, i.e. the involution Phi. Returns
    ``(z_L, -p_L, lp_L, g_L, H_L, max energy error, capped, admissible, collisions, largest per drift)``."""
    V, log_q = space["V"], space["log_q"]
    lo, hi, lo_w, hi_w = space["lo"], space["hi"], space["lo_w"], space["hi_w"]

    def f(z):
        th = to_theta(space, jnp.clip(c + ops["apply"](z), lo_w, hi_w))
        th = jnp.clip(th, lo, hi)
        return log_q(th) + b * V(th)

    vg = jax.value_and_grad(f)
    zero_b = jnp.zeros((), bool)
    zero_i = jnp.zeros((), jnp.int32)

    def traj(z0, p0, lp0, g0, eps, L, L_cap):
        H0 = -lp0 + 0.5 * jnp.sum(p0 * p0)
        w0 = c + ops["apply"](z0)

        def leap(i, carry):
            z, p, x, lp, g, err, cap, nc, nmax = carry
            go = (i < L) & ~cap
            p1 = p + 0.5 * eps * g
            z1, p1, x1, n1, c1 = affine_reflect_drift(z, p1, x, jnp.where(go, eps, 0.0), ops["apply"], ops["row"],
                                                      lo_w, hi_w, max_collisions)
            lp1, g1 = vg(z1)
            p1 = p1 + 0.5 * eps * g1
            e = (-lp1 + 0.5 * jnp.sum(p1 * p1)) - H0
            e = jnp.where(jnp.isnan(e), jnp.inf, e)
            sel = lambda new, old: jnp.where(go, new, old)
            return (sel(z1, z), sel(p1, p), sel(x1, x), sel(lp1, lp), sel(g1, g), sel(jnp.maximum(err, e), err),
                    cap | (go & c1), nc + jnp.where(go, n1, 0), jnp.maximum(nmax, jnp.where(go, n1, 0)))

        zL, pL, _, lpL, gL, err, cap, nc, nmax = jax.lax.fori_loop(
            0, L_cap, leap, (z0, p0, w0, lp0, g0, jnp.zeros((), z0.dtype), zero_b, zero_i, zero_i))
        HL = -lpL + 0.5 * jnp.sum(pL * pL)
        adm = ~cap & jnp.isfinite(HL)
        return zL, -pL, lpL, gL, HL, err, cap, adm, nc, nmax

    return f, vg, traj


def make_involution(space, max_collisions=None, ops_fn=None):
    """The map Phi used by the retry kernel, exposed for tests: vmapped ``(z0, p0, eps, L, L_cap, beta, A, c)`` ->
    ``(z_L, -p_L, H_0, H_L, admissible, capped, collisions)``. Phi(Phi(z)) = z on admissible paths (exact arithmetic)."""
    if space.get("shear") is not None or space.get("log") is not None:
        raise ValueError("make_involution: a space with a shear or log coordinates is not supported")
    ops_fn = dense_ops if ops_fn is None else ops_fn

    def one(z0, p0, eps, L, L_cap, b, A, c):
        ops = ops_fn(A)
        _, vg, traj = _trajectory_fns(space, ops, c, b, max_collisions)
        lp0, g0 = vg(z0)
        zL, pf, _, _, HL, _, cap, adm, nc, _ = traj(z0, p0, lp0, g0, eps, L, L_cap)
        return zL, pf, -lp0 + 0.5 * jnp.sum(p0 * p0), HL, adm, cap, nc

    return jax.jit(jax.vmap(one, in_axes=(0, 0, 0, 0, None, 0, 0, 0)))


def make_retry_kernel(space, div_thr=1000.0, max_collisions=None, ops_fn=None):
    """Second stage of single-retry delayed-rejection HMC (Modi, Barnett & Carpenter 2024; Green & Mira 2001;
    todo/stiffness_remedy_design.md § 4), for chains whose first stage (:func:`make_affine_kernel` with ``fill=False``
    and the same key) was rejected. Per chain metric and beta (the NRPT form); no shear (the NRPT targets have none).

    From the same phase point z = (z0, p0) as the first stage (z0 from theta, p0 regenerated from the key exactly as
    the first stage draws it), the retry runs L2 reflective leapfrog steps of size eps2 to y (momentum flipped at the
    end: Phi_2 z), then the ghost: the first stage's map Phi_1 (eps1, L1) from Phi_2 z. With alpha_1(z) the first
    stage's acceptance probability (passed as ``log_a1``, from the first stage's energy error) and alpha_1(y) =
    min(1, exp(H(y) - H(ghost end))) (0 when the ghost is capped or not finite), the retry accepts with
        alpha_2 = min(1, exp(H(z) - H(y)) (1 - alpha_1(y)) / (1 - alpha_1(z)))
    (0 when the retry is capped or not finite), with an independent uniform. Exact in exact arithmetic for any retry
    rule that depends only on the first stage's outcome and state-independent draws.

    Call as ``kern(keys, theta, eps1, L1, eps2, L2, L_cap, beta, A, c, log_a1)`` (``L_cap`` >= every L1, L2 of the
    batch). Outputs per chain: 0 theta_new, 1 V(theta_new), 2 accepted (bool), 3 log alpha_2, 4 log of the ordinary
    retry acceptance min(0, H(z) - H(y)), 5 retry admissible, 6 retry energy flag (energy error above ``div_thr``),
    7 ghost admissible, 8 ghost energy flag, 9 log alpha_1(y), 10 collisions (retry + ghost), 11 largest collisions in
    one drift, 12 retry capped, 13 ghost capped, 14 / 15 retry / ghost collisions, 16 squared jump of the retry proposal
    in z (0 when inadmissible)."""
    if space.get("shear") is not None or space.get("log") is not None:
        raise ValueError("make_retry_kernel: a space with a shear or log coordinates is not supported")
    ops_fn = dense_ops if ops_fn is None else ops_fn
    V = space["V"]
    lo, hi, lo_w, hi_w = space["lo"], space["hi"], space["lo_w"], space["hi_w"]

    def one(key, theta, eps1, L1, eps2, L2, L_cap, b, A, c, log_a1):
        ops = ops_fn(A)
        _, vg, traj = _trajectory_fns(space, ops, c, b, max_collisions)
        w0 = to_w(space, theta)
        z0 = ops["solve"](w0 - c)
        lp0, g0 = vg(z0)
        k_p, _ = jax.random.split(key)
        p0 = jax.random.normal(k_p, z0.shape, dtype=z0.dtype)         # the first stage's momentum
        H0 = -lp0 + 0.5 * jnp.sum(p0 * p0)
        y, py, lpy, gy, Hy, err2, cap2, adm2, nc2, nm2 = traj(z0, p0, lp0, g0, eps2, L2, L_cap)
        _, _, _, _, Hg, errg, capg, admg, ncg, nmg = traj(y, py, lpy, gy, eps1, L1, L_cap)
        log_a1y = jnp.where(admg, jnp.minimum(0.0, Hy - Hg), -jnp.inf)

        def log1m_exp(la):                                             # log(1 - e^la) for la <= 0, stable
            la = jnp.minimum(la, 0.0)
            return jnp.where(la > -0.6931, jnp.log(-jnp.expm1(la)), jnp.log1p(-jnp.exp(la)))

        log_ord = jnp.where(adm2, jnp.minimum(0.0, H0 - Hy), -jnp.inf)
        log_a2 = jnp.where(adm2, jnp.minimum(0.0, (H0 - Hy) + log1m_exp(log_a1y) - log1m_exp(log_a1)), -jnp.inf)
        log_a2 = jnp.where(jnp.isnan(log_a2), -jnp.inf, log_a2)
        u = jax.random.uniform(jax.random.fold_in(key, 7), dtype=z0.dtype)
        take = jnp.log(u) < log_a2
        th_y = jnp.clip(to_theta(space, jnp.clip(c + ops["apply"](y), lo_w, hi_w)), lo, hi)
        theta_new = jnp.where(take, th_y, theta)
        jump2 = jnp.where(adm2, jnp.sum((y - z0) ** 2), 0.0)
        return (theta_new, V(theta_new), take, log_a2, log_ord, adm2, err2 > div_thr, admg, errg > div_thr, log_a1y,
                nc2 + ncg, jnp.maximum(nm2, nmg), cap2, capg, nc2, ncg, jump2)

    return jax.jit(jax.vmap(one, in_axes=(0, 0, 0, 0, 0, 0, None, 0, 0, 0, 0)))
