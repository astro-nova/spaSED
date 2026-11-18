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
           "scene_shear", "energy_divergent", "KERNEL_VERSION"]

KERNEL_VERSION = "2026-11-17a"

_RANK_TOL = 1e-12          # numerical criterion: eigenvalue <= _RANK_TOL x the largest counts as rank deficient
_S_FLOOR = 1e-30           # the amplitude map's floor of the summed response (pixels without data)
_BATCH = 1024              # host batch for mapping samples into w (memory only)


# ---------------------------------------------------------------------------
# the space and the luminosity shear
# ---------------------------------------------------------------------------

def make_space(log_q, V, lo, hi, ndim, metric_parts=None, collective=None, shear=None):
    """The physical space of a target.

    ``log_q(theta)``, ``V(theta)``: JAX functions of one state (density ``log q + beta V``). ``lo``, ``hi``: the
    prior box ``(ndim,)`` (infinite: no wall). ``metric_parts``: ``{"continuity": [{"idx", "prec"}],
    "weighted_predictions": theta -> flat sqrt(w) * prediction or None}``. ``collective``: ``{"names",
    "directions" (k, ndim)}``. ``shear``: None or ``{"idx": theta indices of the amplitude entries, "x_d": their
    fixed values, "g": theta -> offsets (len(idx),), "names": optional}``; ``g`` is always called with every mapped
    amplitude at ``x_d`` (:func:`shear_offset`), whatever it does with them."""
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
        sh = {"idx": idx, "x_d": x_d, "g": shear["g"], "names": list(shear.get("names") or []),
              "idx_j": jnp.asarray(idx, jnp.int32), "x_d_j": jnp.asarray(x_d, dtype),
              "lo_a": jnp.asarray(lo[idx], dtype), "hi_a": jnp.asarray(hi[idx], dtype)}
    if collective is not None:
        D = np.asarray(collective["directions"], np.float64)
        if D.ndim != 2 or D.shape[1] != d:
            raise ValueError("make_space: collective directions must be (k, ndim)")
        collective = {"names": list(collective["names"]), "directions": D}
    return {"log_q": log_q, "V": V, "ndim": d,
            "lo": jnp.asarray(lo, dtype), "hi": jnp.asarray(hi, dtype),
            "lo_w": jnp.asarray(lo_w, dtype), "hi_w": jnp.asarray(hi_w, dtype),
            "metric_parts": metric_parts or {}, "collective": collective, "shear": sh, "_compiled": {}}


def shear_offset(space, x):
    """``g(phi)``: the shear offsets of the amplitude entries at ``x`` (theta or w: they differ only in the
    amplitude entries, which are set to x_d first, so the offset is the same for both)."""
    sh = space["shear"]
    return sh["g"](x.at[sh["idx_j"]].set(sh["x_d_j"].astype(x.dtype))).astype(x.dtype)


def to_w(space, theta):
    """Physical theta -> the kernel's coordinates w (identity without a shear)."""
    if space["shear"] is None:
        return theta
    return theta.at[space["shear"]["idx_j"]].add(shear_offset(space, theta))


def to_theta(space, w):
    """w -> physical theta (the exact inverse of :func:`to_w`)."""
    if space["shear"] is None:
        return w
    return w.at[space["shear"]["idx_j"]].add(-shear_offset(space, w))


def _cached(space, key, make):
    c = space["_compiled"]
    if key not in c:
        c[key] = make()
    return c[key]


def _map_to_w(space, theta):
    """``(n, ndim)`` theta -> w on the device in batches (float64 on return)."""
    TH = np.asarray(theta, np.float64)
    if space["shear"] is None:
        return TH
    fn = _cached(space, "to_w_batch", lambda: jax.jit(jax.vmap(lambda th: to_w(space, th))))
    dtype = _float_dtype()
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
        params = dict(jsm._unpack_scene_params(theta, layout)[0])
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

def continuity_dense(metric_parts, d):
    """Dense Q: the continuity prior's curvature, q times the 4-neighbour graph Laplacian per smoothed parameter and
    component (the density is -1/2 sum q (theta_i - theta_j)^2 over vertical and horizontal neighbours)."""
    Q = np.zeros((d, d))
    for blk in (metric_parts or {}).get("continuity", []):
        idx = np.asarray(blk["idx"])
        for cc in range(idx.shape[2]):
            q = float(np.asarray(blk["prec"]).reshape(-1)[cc])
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


def build_affine_metric(space, theta, weights, beta, max_ndim=None, kind="affine dense (validation)"):
    """The dense metric in the kernel's coordinates w from weighted samples ``theta`` ``(n, ndim)`` (physical) with
    ``weights`` ``(n,)`` (normalized here) at temperature ``beta``: centre c = the weighted mean of w; curvature
    H0 = T^T (Q + beta J^T J) T with J the Jacobian of the weighted predictions at theta(c) and T = d theta / d w
    at c (identity without a shear); the collective block replaced by the samples' covariance of the collective
    coordinates of w (unbiased weighted estimate). No jitter: a failed factorization raises :class:`SMCStop`.
    Returns ``((A, c, zeros(1)) float32, info)``."""
    d = int(space["ndim"])
    if max_ndim is not None and d > int(max_ndim):
        raise SMCStop(f"the dense affine metric is a validation tool: ndim {d} > max_ndim {max_ndim}")
    dtype = _float_dtype()
    W = np.asarray(weights, np.float64).reshape(-1)
    W = W / W.sum()
    X = _map_to_w(space, theta)
    c = W @ X
    sh = space["shear"]
    theta_c = (c if sh is None else
               np.asarray(_cached(space, "to_theta", lambda: jax.jit(lambda w: to_theta(space, w)))(
                   jnp.asarray(c, dtype)), np.float64))
    H0 = continuity_dense(space["metric_parts"], d)
    wp = space["metric_parts"].get("weighted_predictions")
    if wp is not None:
        J = np.asarray(_cached(space, "wpjac", lambda: jax.jit(jax.jacfwd(wp)))(jnp.asarray(theta_c, dtype)),
                       np.float64).reshape(-1, d)
        H0 = H0 + float(beta) * (J.T @ J)
    info_shear = None
    if sh is not None:
        T = np.asarray(_cached(space, "to_theta_jac", lambda: jax.jit(jax.jacfwd(lambda w: to_theta(space, w))))(
            jnp.asarray(c, dtype)), np.float64)
        H0 = T.T @ H0 @ T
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
    return (A.astype(np.float32), c.astype(np.float32), np.zeros(1, np.float32)), info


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
                       ops_fn=None):
    """Vmapped, jitted HMC transition in w = c + A z (A lower triangular): per-chain (eps, L) (``L_cap`` the
    batch's largest L), reflections at the walled coordinates by :func:`affine_reflect_drift`, density
    ``log q(theta(w)) + beta V(theta(w))`` with no Jacobian term (A constant, the shear unit triangular), the
    collision cap and the boundary rule (module docstring). Call as ``kern(keys, theta, eps, L, L_cap, beta, A, c,
    unused)``; ``beta``, ``A`` and ``c`` carry a leading chain axis when ``per_chain_beta`` / ``per_chain_metric``.
    Chains past their own L, or whose proposal is already rejected (cap, boundary), drift for zero time.
    ``ops_fn``: ``A -> {"apply", "row", "solve"}`` for a structured metric (``A`` then any pytree, e.g. the
    scalable metric's, :func:`spased.dev.scalable_metric.make_structured_ops`); default :func:`dense_ops`."""
    ops_fn = dense_ops if ops_fn is None else ops_fn
    V, log_q = space["V"], space["log_q"]
    lo, hi, lo_w, hi_w = space["lo"], space["hi"], space["lo_w"], space["hi_w"]
    sh = space["shear"]

    def recover(w):
        """theta at w (walled coordinates guard-clipped) and whether an amplitude left its box."""
        th = to_theta(space, jnp.clip(w, lo_w, hi_w))
        if sh is None:
            return th, jnp.zeros((), bool)
        a = th[sh["idx_j"]]
        return th, jnp.any(a < sh["lo_a"]) | jnp.any(a > sh["hi_a"])

    def one(key, theta, eps, L, L_cap, b, A, c, _unused):
        ops = ops_fn(A)

        def f(z):
            th, out = recover(c + ops["apply"](z))
            th = jnp.clip(th, lo, hi)                         # float rounding guard (and rejected states)
            return log_q(th) + b * V(th), out

        vg = jax.value_and_grad(f, has_aux=True)
        w0 = to_w(space, theta)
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
        th_L, _ = recover(c + ops["apply"](zL))
        theta_new = jnp.where(take, jnp.clip(th_L, lo, hi), theta)
        return (theta_new, V(theta_new), dH, acc_prob, jump2, take, (err > div_thr) | rej, ncoll, nzero, nmax, cap,
                bnd)

    ax_b = 0 if per_chain_beta else None
    ax_m = 0 if per_chain_metric else None
    return jax.jit(jax.vmap(one, in_axes=(0, 0, 0, 0, None, ax_b, ax_m, ax_m, None)))
