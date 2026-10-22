"""
jax_transport.py -- ridge-transport moves along per-pixel degeneracies (experimental).

Collective Metropolis moves that slide a whole spatial pattern of pixels along
their photometric degeneracy ridges (young-dusty <-> old-clear, the delayed-tau
tage-tau ridge, ...) in one step. Written for the region-crossing test in
todo/mcmc_investigation_full.md (step 3); production defaults do not use it.

Retired 2026-10-16: ``run_jax_nuts(transport_moves=...)``, the hook that ran
these moves, was removed from :mod:`spased.fitting.jax_sampling` (git history
up to driver revision 2026-10-16a has it). The builders below still work; a
sampler applying the moves would have to be restored from there.

Pipeline:

1. :func:`find_degeneracies` -- detect degeneracy directions automatically,
   from the model, for whatever free per-pixel parameters it has:
   soft directions of each pixel's photometric Fisher matrix (local), and
   per-pixel multistart fits of the reference photometry (separate branches).
   Directions are in prior-scale units of the per-pixel parameter block.
2. :func:`build_ridges` -- per pixel and direction ``d``, the curve through the
   reference that keeps the pixel's pre-PSF photometry as close as possible
   to the reference while the drive ``d . (xi - xi_ref)`` runs over
   ``[-h_max, h_max]`` (predictor-corrector continuation; Fisher weights from
   the data noise through the PSF and resampling).
3. :func:`make_transport_moves` -- ridge x smooth spatial pattern ``phi``
   (whole map, radial rings).
4. ``run_jax_nuts(..., transport_moves=moves)`` interleaves them with NUTS.

The move. With ``s(x) = sum_i phi_i d . (xi_i - xi_ref_i) / sum_i phi_i^2``
(linear in the physical parameters ``x``) and ``g(s)`` the map with pixel
``i`` at its ridge point for drive ``phi_i s``,

    T_delta(x) = x + g(s(x) + delta) - g(s(x)).

Because ``d . (g_i(t) - xi_ref_i) = t`` exactly (ridge tables are snapped to
it, interpolation and extrapolation are linear in t), ``s(T_delta x) =
s(x) + delta``, ``T_{-delta} T_delta = id``, ``T_a T_b = T_{a+b}``, and
``det DT_delta = 1`` (matrix determinant lemma). Moves are made in physical
coordinates with the physical density (prior + likelihood, no bijection
Jacobian); proposals outside the prior box have zero density (rejected, never
clipped). The ridge tables are fixed after they are built; a poor ridge
lowers acceptance but cannot bias the chain.

Along the orbit ``{T_delta x}`` the update is a Gibbs step on a random
lattice (:func:`transport_lattice_update`): a lattice spacing ``a`` drawn
independently of the state (log-uniform), a window of ``2 n + 1`` lattice
points with the current point at a uniformly random position, and a draw
from the window proportional to the density. This is reversible (the window,
as a set, is the same from every point in it and is chosen with the same
probability), and unlike slice sampling with stepping-out it can jump across
a barrier along the ridge to another branch.
"""

import numpy as np
import jax
import jax.numpy as jnp

from ..utils.jax_dtype import float_dtype as _float_dtype
from ..utils.verbosity import verbosity

__all__ = ["pixel_information", "find_degeneracies", "build_ridges",
           "make_transport_moves", "transport_map", "transport_lattice_update",
           "region_occupancy", "heat_capacity", "transport_move_costs"]

# arrays of a transport-move set that live on the device
TRANSPORT_ARRAYS = ("index", "scale", "xi_ref", "d", "z", "h0", "dh", "phi",
                    "phi_norm", "ridge_of_move", "pattern_of_move")


# ---------------------------------------------------------------------------
# per-pixel blocks, photometry and data information
# ---------------------------------------------------------------------------

def _pixel_blocks(model):
    """Free per-pixel parameter block: indices, labels, scales and bounds."""
    layout = model.layout
    index, slots = layout.pixel_blocks()
    if index.shape[1] == 0:
        raise ValueError("transport moves need free spatial parameters")
    labels = [name if int(layout.n_per_pixel[name]) == 1 else f"{name}_{c}"
              for name, c in slots]
    scales = np.asarray(layout.prior_scales(), dtype=float)
    lo, hi = layout.bounds()
    s = scales[index]
    return {"index": np.asarray(index, dtype=np.int32), "labels": labels,
            "scale": s, "lo": np.asarray(lo, float)[index] / s,
            "hi": np.asarray(hi, float)[index] / s}


def pixel_information(model, observations, sps):
    """Diagonal data information per model pixel and band, ``(n_pix, n_band)``.

    ``diag(R^T Sigma^-1 R)`` with ``R`` = PSF convolution then resampling to
    the observation's pixels (good pixels only): the inverse variance with
    which the data see a change of one model pixel's pre-PSF flux in that
    band [1/maggies^2]. Off-diagonal terms (blending) are ignored; this sets
    the weights of the per-pixel photometric fits, not any likelihood.
    """
    from scipy.signal import fftconvolve
    model.prepare_obs(observations, sps)
    n_y, n_x = model.layout.grid_shape
    out = []
    for obs, od in zip(observations, model._obs_data_cache):
        good = np.asarray(obs.mask, dtype=bool)
        sig = np.asarray(obs.uncertainty, dtype=float)
        ok = good & np.isfinite(sig) & (sig > 0)
        ivar = np.where(ok, 1.0 / np.where(ok, sig, 1.0)**2, 0.0)
        wy = (np.eye(n_y) if od["rebin_wy"] is None
              else np.asarray(od["rebin_wy"], dtype=float))
        wx = (np.eye(n_x) if od["rebin_wx"] is None
              else np.asarray(od["rebin_wx"], dtype=float))
        D = (wy**2).T @ ivar @ (wx**2)
        psf2 = np.asarray(od["psf"], dtype=float)**2
        D = fftconvolve(D, psf2[::-1, ::-1], mode="same")
        out.append(np.clip(D, 0.0, None).reshape(-1))
    return np.stack(out, axis=1)


def _block_functions(model, sps, theta, blocks):
    """Jitted pre-PSF photometry of the block coordinates ``xi (n_pix, p)``
    (prior-scale units) and its per-pixel Jacobian ``(n_pix, n_band, p)``."""
    from ..models.jax_scene_model import _compute_filter_fluxes
    dtype = _float_dtype()
    layout = model.layout
    projection = model._combined_filter_matrix
    idx = jnp.asarray(blocks["index"])
    scale = jnp.asarray(blocks["scale"], dtype=dtype)
    base = jnp.asarray(theta, dtype=dtype)
    p = int(blocks["index"].shape[1])

    def phot(xi):
        th = base.at[idx].set(xi.astype(dtype) * scale)
        return _compute_filter_fluxes(th, sps, layout, projection)

    def phot_jac(xi):
        xi = xi.astype(dtype)
        f, lin = jax.linearize(phot, xi)
        eye = jnp.eye(p, dtype=dtype)
        J = jax.vmap(lambda e: lin(jnp.broadcast_to(e, xi.shape)))(eye)
        return f, jnp.moveaxis(J, 0, -1)

    return jax.jit(phot), jax.jit(phot_jac)


def _host(*arrays):
    return tuple(np.asarray(a, dtype=np.float64) for a in arrays)


def _fisher(J, info):
    return np.einsum("nbk,nb,nbl->nkl", J, info, J)


def _direction_label(d, labels, thr=0.15):
    d = np.asarray(d, float)
    d = d * np.sign(d[np.argmax(np.abs(d))])
    order = np.argsort(-np.abs(d))
    return " ".join(f"{d[k]:+.2f} {labels[k]}" for k in order if abs(d[k]) >= thr)


# ---------------------------------------------------------------------------
# degeneracy detection
# ---------------------------------------------------------------------------

def _top_directions(M, min_fraction, max_n):
    ev, V = np.linalg.eigh(M)
    ev, V = ev[::-1], V[:, ::-1]
    frac = ev / max(ev.sum(), 1e-300)
    out = []
    for k in range(min(max_n, len(ev))):
        if k > 0 and frac[k] < min_fraction:
            break
        out.append((V[:, k], float(frac[k])))
    return out


def _lm_fit(phot, phot_jac, x0, f_ref, info, lo, hi, n_iter, eps):
    """Per-pixel Levenberg-Marquardt fit of the reference photometry, in the box."""
    x = np.clip(x0, lo, hi)
    n, p = x.shape
    f, J = _host(*phot_jac(x))
    cost = np.sum(info * (f - f_ref)**2, axis=1)
    lam = np.full(n, 1e-2)
    eye = np.eye(p)
    for _ in range(int(n_iter)):
        G = _fisher(J, info)
        g = np.einsum("nbk,nb,nb->nk", J, info, f - f_ref)
        diag = np.einsum("nkk->nk", G)
        A = G + lam[:, None, None] * diag[:, :, None] * eye + eps * eye
        step = -np.linalg.solve(A, g[..., None])[..., 0]
        x_new = np.clip(x + step, lo, hi)
        f_new, J_new = _host(*phot_jac(x_new))
        cost_new = np.sum(info * (f_new - f_ref)**2, axis=1)
        better = np.isfinite(cost_new) & (cost_new < cost)
        x = np.where(better[:, None], x_new, x)
        f = np.where(better[:, None], f_new, f)
        J = np.where(better[:, None, None], J_new, J)
        cost = np.where(better, cost_new, cost)
        lam = np.where(better, lam / 3.0, lam * 5.0)
    return x, cost


def find_degeneracies(observations, model, sps, theta=None, regions=None,
                      eps=1e-2, min_fraction=None, n_starts=16, n_iter=30,
                      branch_tol=None, min_separation=0.5, min_support=0.05,
                      max_directions=6, merge_cos=0.9, seed=0, verbose=None):
    """Degeneracy directions of the per-pixel parameter block, found from the model.

    Two complementary detectors, both on the pre-PSF photometry of each model
    pixel with the data's information weights (:func:`pixel_information`), in
    prior-scale units of the free per-pixel parameters (all of them: stellar,
    dust, AGN, ...):

    - **soft**: at ``theta``, each pixel's compliance ``(F_i + eps I)^-1``
      (``F_i`` its photometric Fisher matrix), normalized to unit trace and
      averaged over a region with weight ``tr F / (tr F + p)`` (pixels the
      data constrain). Leading eigenvectors carrying at least
      ``min_fraction`` of the trace (default ``1.5 / p``) are degeneracy
      directions connected to the current solution.
    - **branch**: ``n_starts`` per-pixel multistart fits (uniform in the prior
      box, Levenberg-Marquardt) of the photometry at ``theta``. A solution
      that fits within ``branch_tol`` (default: n_band, ~1 sigma per band)
      and lies at least ``min_separation`` prior scales from ``theta`` is an
      alternative branch; leading eigenvectors of the averaged outer
      products of the unit offsets give directions, kept if at least
      ``min_support`` of the region's constrained pixels have a branch.

    Regions: the annuli of :func:`compare_chains` plus the whole map.
    Directions closer than ``merge_cos`` (|cosine|) are merged; at most
    ``max_directions`` are returned, soft ones first.

    Returns
    -------
    dict
        ``directions`` (n, p) unit vectors, ``info`` (per direction: source,
        region, fraction, support, label), ``labels`` (block parameters),
        ``theta``, ``blocks``, ``information``, and the per-pixel branch
        catalog (``branch_solutions`` list per pixel of block points,
        ``branch_cost``).
    """
    from ..fitting.diagnostics import _default_regions
    lvl = verbosity(verbose, model)
    theta = np.asarray(model.theta if theta is None else theta, dtype=float)
    blocks = _pixel_blocks(model)
    info = pixel_information(model, observations, sps)
    phot, phot_jac = _block_functions(model, sps, theta, blocks)
    xi0 = theta[blocks["index"]] / blocks["scale"]
    n_pix, p = xi0.shape
    n_band = info.shape[1]
    labels = blocks["labels"]
    lo, hi = blocks["lo"], blocks["hi"]
    if min_fraction is None:
        min_fraction = 1.5 / p
    if branch_tol is None:
        branch_tol = float(n_band)
    if regions is None:
        regions = _default_regions(model)
    regions = {k: np.asarray(v, bool).reshape(-1) for k, v in regions.items()}
    regions["all"] = np.ones(n_pix, bool)

    f0, J0 = _host(*phot_jac(xi0))
    F = _fisher(J0, info)
    trF = np.einsum("nkk->n", F)
    w = trF / (trF + p)
    C = np.linalg.inv(F + eps * np.eye(p))
    C = C / np.einsum("nkk->n", C)[:, None, None]

    candidates = []
    for rname, mask in regions.items():
        if w[mask].sum() <= 0:
            continue
        M = np.einsum("n,nkl->kl", w[mask], C[mask]) / w[mask].sum()
        for d, frac in _top_directions(M, min_fraction, 2):
            candidates.append({"d": d, "source": "soft", "region": rname,
                               "fraction": frac, "support": float("nan")})

    # per-pixel branch catalog
    rng = np.random.default_rng(seed)
    lo_f = np.where(np.isfinite(lo), lo, xi0 - 3.0)
    hi_f = np.where(np.isfinite(hi), hi, xi0 + 3.0)
    sols, costs = [], []
    it = range(int(n_starts))
    if lvl >= 1:
        try:
            from tqdm.auto import tqdm
            it = tqdm(it, desc="[degeneracies] per-pixel multistart")
        except ImportError:
            pass
    for _ in it:
        x0 = rng.uniform(lo_f, hi_f)
        x, c = _lm_fit(phot, phot_jac, x0, f0, info, lo_f, hi_f, n_iter, eps)
        sols.append(x)
        costs.append(c)
    sols = np.stack(sols, axis=1)                 # (n_pix, n_starts, p)
    costs = np.stack(costs, axis=1)
    off = sols - xi0[:, None, :]
    dist = np.linalg.norm(off, axis=2)
    alt = (costs <= branch_tol) & (dist >= min_separation)
    has_alt = alt.any(axis=1)
    constrained = w > 0.5
    for rname, mask in regions.items():
        sel = mask & constrained
        if not sel.any():
            continue
        support = float(has_alt[sel].mean())
        if support < min_support:
            continue
        u = np.where(alt[..., None], off / np.maximum(dist, 1e-12)[..., None], 0.0)
        cnt = np.maximum(alt.sum(axis=1), 1)
        M = np.einsum("nsk,nsl->kl", u[sel] / cnt[sel, None, None], u[sel])
        for d, frac in _top_directions(M, 0.3, 2):
            candidates.append({"d": d, "source": "branch", "region": rname,
                               "fraction": frac, "support": support})

    kept = []
    order = sorted(range(len(candidates)),
                   key=lambda k: (candidates[k]["source"] != "soft",
                                  -candidates[k]["fraction"]))
    for k in order:
        c = candidates[k]
        if any(abs(float(c["d"] @ q["d"])) >= merge_cos for q in kept):
            continue
        kept.append(c)
        if len(kept) >= int(max_directions):
            break
    for c in kept:
        c["d"] = c["d"] * np.sign(c["d"][np.argmax(np.abs(c["d"]))])
        c["label"] = _direction_label(c["d"], labels)

    if lvl >= 1:
        print(f"[degeneracies] {len(kept)} directions in the per-pixel block "
              f"({', '.join(labels)}; prior-scale units); "
              f"{100 * has_alt[constrained].mean() if constrained.any() else 0:.0f}% "
              "of constrained pixels have a separate photometric branch:")
        for k, c in enumerate(kept):
            extra = (f"fraction {c['fraction']:.2f}" if c["source"] == "soft"
                     else f"fraction {c['fraction']:.2f}, support {c['support']:.2f}")
            print(f"   {k}: {c['source']:>6s} [{c['region']}]  {c['label']}  ({extra})")
    return {"directions": np.stack([c["d"] for c in kept]) if kept else np.zeros((0, p)),
            "info": [{k: v for k, v in c.items() if k != "d"} for c in kept],
            "labels": labels, "theta": theta, "blocks": blocks,
            "information": info,
            "branch_solutions": sols, "branch_cost": costs}


# ---------------------------------------------------------------------------
# ridges
# ---------------------------------------------------------------------------

def _kkt(A, b, d, c, frozen):
    """Batched ``min 1/2 x^T A x + b^T x  s.t.  d.x = c, x[frozen] = 0``.

    Returns ``(x, stalled)``; stalled pixels (``d`` vanishes on the free
    coordinates) get garbage and must be overridden by the caller."""
    n, p = b.shape
    keep = ~frozen
    A2 = np.where(keep[:, :, None] & keep[:, None, :], A, 0.0)
    A2 = A2 + np.where(keep, 0.0, 1.0)[:, :, None] * np.eye(p)
    b2 = np.where(keep, b, 0.0)
    d2 = np.where(keep, d[None, :], 0.0)
    stalled = np.sum(d2**2, axis=1) < 1e-6
    d2 = np.where(stalled[:, None], d[None, :], d2)
    M = np.zeros((n, p + 1, p + 1))
    M[:, :p, :p] = A2
    M[:, :p, p] = d2
    M[:, p, :p] = d2
    rhs = np.concatenate([-b2, np.broadcast_to(np.asarray(c, float), (n,))[:, None]],
                         axis=1)
    x = np.linalg.solve(M, rhs[..., None])[..., 0][:, :p]
    return x, stalled


def _predict(F, d, c, x, lo, hi, eps, margin, comp_cap):
    n, p = x.shape
    A = F + eps * np.eye(p)
    frozen = np.zeros((n, p), bool)
    for _ in range(p):
        delta, stalled = _kkt(A, np.zeros((n, p)), d, c, frozen)
        delta[stalled] = c * d
        # A near-null direction almost orthogonal to d would satisfy the
        # constraint with a huge step; cap the compensation (the part
        # orthogonal to d), which keeps d . delta = c.
        perp = delta - (delta @ d)[:, None] * d[None, :]
        pn = np.linalg.norm(perp, axis=1)
        scale = np.minimum(1.0, comp_cap * abs(c) / np.maximum(pn, 1e-300))
        delta = delta - (1.0 - scale)[:, None] * perp
        xn = x + delta
        out = (((xn < lo + margin) | (xn > hi - margin)) & ~frozen
               & ~stalled[:, None])
        if not out.any():
            break
        frozen |= out
    return delta, stalled


def _correct(G, g, d, x, lo, hi, eps, mu, max_step, margin):
    n, p = x.shape
    diag = np.einsum("nkk->nk", G)
    A = G + mu * diag[:, :, None] * np.eye(p) + eps * np.eye(p)
    frozen = (x <= lo + margin) | (x >= hi - margin)
    delta, stalled = _kkt(A, g, d, 0.0, frozen)
    delta[stalled] = 0.0
    nrm = np.linalg.norm(delta, axis=1)
    alpha = np.minimum(1.0, max_step / np.maximum(nrm, 1e-300))
    with np.errstate(divide="ignore", invalid="ignore"):
        up = np.where(delta > 0, (hi - margin - x) / delta, np.inf)
        dn = np.where(delta < 0, (lo + margin - x) / delta, np.inf)
    a_box = np.clip(np.min(np.minimum(up, dn), axis=1), 0.0, None)
    alpha = np.minimum(alpha, np.nan_to_num(a_box, nan=0.0, posinf=1.0))
    return alpha[:, None] * delta


def build_ridges(observations, model, sps, directions, theta=None, h_max=3.0,
                 dh=0.05, n_correct=2, eps=1e-2, mu=0.1, max_step=0.25,
                 comp_cap=3.0, margin=1e-4, verbose=None):
    """Per-pixel degeneracy ridges through ``theta`` along each direction.

    For direction ``d`` (unit, prior-scale units of the per-pixel block) and
    drive ``h`` on a uniform grid over ``[-h_max, h_max]`` (step ``dh``),
    each pixel's ridge point minimizes the change of its pre-PSF photometry
    (information-weighted, :func:`pixel_information`) subject to
    ``d . (xi - xi_ref) = h``: a predictor step along the constrained
    compliance direction ``(F + eps I)^-1 d``, then ``n_correct``
    Levenberg-Marquardt corrector steps back toward the reference photometry
    with ``d . step = 0``. Coordinates at a prior bound are frozen; a pixel
    whose free coordinates cannot move along ``d`` continues straight along
    ``d`` (its moves then leave the box and are rejected there). The
    compensation per predictor step is capped at ``comp_cap`` times the drive
    step. Points are snapped to ``d . (z - xi_ref) = h`` exactly, which the
    move needs.

    Parameters
    ----------
    directions : dict or ndarray
        :func:`find_degeneracies` output, or ``(n, p)`` directions in
        prior-scale units of the block (your own, e.g. appended to it).

    Returns
    -------
    dict
        ``z`` ``(n_dir, K, n_pix, p)`` ridge points (block coordinates in
        prior-scale units), ``h`` ``(K,)``, ``d``, ``xi_ref``, ``index``,
        ``scale``, ``labels``, ``direction_labels``, ``cost`` ``(n_dir, K,
        n_pix)`` (pre-PSF chi^2 to the reference photometry along the ridge),
        ``straight_cost`` (the same on the straight line, at ``h_report``),
        ``inside`` ``(n_dir, K, n_pix)`` (ridge point inside the prior box).
    """
    import time
    lvl = verbosity(verbose, model)
    if isinstance(directions, dict):
        D = np.asarray(directions["directions"], dtype=float)
        if theta is None:
            theta = directions.get("theta")
    else:
        D = np.atleast_2d(np.asarray(directions, dtype=float))
    theta = np.asarray(model.theta if theta is None else theta, dtype=float)
    blocks = _pixel_blocks(model)
    if D.shape[1] != blocks["index"].shape[1]:
        raise ValueError(f"directions must have {blocks['index'].shape[1]} "
                         f"components ({', '.join(blocks['labels'])})")
    D = D / np.linalg.norm(D, axis=1, keepdims=True)
    info = pixel_information(model, observations, sps)
    phot, phot_jac = _block_functions(model, sps, theta, blocks)
    xi0 = theta[blocks["index"]] / blocks["scale"]
    lo, hi = blocks["lo"], blocks["hi"]
    n_pix, p = xi0.shape
    k_side = int(round(h_max / dh))
    h = dh * np.arange(-k_side, k_side + 1)
    K = len(h)
    f0 = np.asarray(phot(xi0), dtype=np.float64)
    trF0 = None
    Z = np.zeros((len(D), K, n_pix, p), dtype=np.float32)
    cost = np.zeros((len(D), K, n_pix), dtype=np.float32)
    h_report = np.array([-2.0, -1.0, -0.5, 0.5, 1.0, 2.0])
    h_report = h_report[np.abs(h_report) <= h_max]
    straight = np.zeros((len(D), len(h_report), n_pix), dtype=np.float32)
    inside = np.zeros((len(D), K, n_pix), dtype=bool)
    t0 = time.time()
    for r, d in enumerate(D):
        Z[r, k_side] = xi0
        def evaluate(x):
            # The model is only evaluated inside the prior box (outside it, e.g.
            # a negative tau, it can return NaN); points beyond the box carry no
            # photometric information and just continue along the drive.
            f, J = _host(*phot_jac(np.clip(x, lo, hi)))
            ok = (np.all((x >= lo) & (x <= hi), axis=1)
                  & np.all(np.isfinite(f), axis=1)
                  & np.all(np.isfinite(J), axis=(1, 2)))
            f = np.where(ok[:, None], f, f0)
            J = np.where(ok[:, None, None], J, 0.0)
            return f, J, ok

        for sign in (1.0, -1.0):
            x = xi0.copy()
            f, J, ok = evaluate(x)
            for k in range(1, k_side + 1):
                x_prev = x
                F = _fisher(J, info)
                delta, _ = _predict(F, d, sign * dh, x, lo, hi, eps, margin,
                                    comp_cap)
                delta = np.where(ok[:, None], delta, sign * dh * d[None, :])
                x = x + delta
                for _ in range(int(n_correct)):
                    f, J, ok = evaluate(x)
                    G = _fisher(J, info)
                    g = np.einsum("nbk,nb,nb->nk", J, info, f - f0)
                    x = x + np.where(ok[:, None], _correct(G, g, d, x, lo, hi, eps, mu,
                                                           max_step, margin), 0.0)
                x = x + (sign * k * dh - (x - xi0) @ d)[:, None] * d[None, :]
                bad = ~np.all(np.isfinite(x), axis=1)
                x[bad] = x_prev[bad] + sign * dh * d[None, :]
                f, J, ok = evaluate(x)
                Z[r, k_side + int(sign) * k] = x
                cost[r, k_side + int(sign) * k] = np.where(
                    ok, np.sum(info * (f - f0)**2, axis=1), np.nan)
        if not np.all(np.isfinite(Z[r])):
            raise FloatingPointError(f"build_ridges: non-finite ridge points in direction {r}")
        for j, hr in enumerate(h_report):
            xs = np.clip(xi0 + hr * d[None, :], lo, hi)
            fs = np.asarray(phot(xs), dtype=np.float64)
            straight[r, j] = np.where(np.all(np.isfinite(fs), axis=1),
                                      np.sum(info * (fs - f0)**2, axis=1), np.nan)
        inside[r] = np.all((Z[r] >= lo[None]) & (Z[r] <= hi[None]), axis=2)
        if trF0 is None:
            _, J0 = _host(*phot_jac(xi0))
            trF0 = np.einsum("nkk->n", _fisher(J0, info))
        if lvl >= 1:
            cons = trF0 / (trF0 + p) > 0.5
            if not cons.any():
                cons = np.ones(n_pix, bool)
            ks = [int(np.argmin(np.abs(h - hr))) for hr in h_report]

            def med(v, sel):
                sel = sel & np.isfinite(v)
                return f"{np.median(v[sel]):.2g}" if sel.any() else "-"

            rid = " / ".join(med(cost[r, kk], cons & inside[r, kk]) for kk in ks)
            stra = " / ".join(med(straight[r, j], cons)
                              for j in range(len(h_report)))
            ins = " / ".join(f"{100 * inside[r, kk][cons].mean():.0f}%" for kk in ks)
            print(f"[ridges] {r}: {_direction_label(d, blocks['labels'])}  "
                  f"({time.time() - t0:.0f} s)\n"
                  f"     at h = {' / '.join(f'{v:+g}' for v in h_report)} "
                  f"(prior scales), constrained pixels:\n"
                  f"     ridge inside the prior box  {ins}\n"
                  f"     median pre-PSF chi2 change, ridge (inside box) {rid}\n"
                  f"     median pre-PSF chi2 change, straight line      {stra}")
    return {"z": Z, "h": h, "d": D, "xi_ref": xi0, "index": blocks["index"],
            "scale": blocks["scale"], "labels": blocks["labels"],
            "direction_labels": [_direction_label(d, blocks["labels"]) for d in D],
            "cost": cost, "straight_cost": straight, "h_report": h_report,
            "inside": inside, "theta": theta}


# ---------------------------------------------------------------------------
# moves
# ---------------------------------------------------------------------------

def make_transport_moves(model, ridges, patterns=None, n_rings=3,
                         include_constant=True, center=None):
    """Transport moves: every ridge direction x every spatial pattern.

    ``patterns``: dict tag -> ``(n_y, n_x)`` field, or the default
    :func:`~spased.fitting.jax_sampling.radial_pattern_fields` (whole map
    and ``n_rings + 1`` radial hats). Returns a dict of NumPy arrays (and
    ``labels``), picklable, accepted by ``run_jax_nuts(transport_moves=...)``.
    """
    from ..fitting.jax_sampling import radial_pattern_fields
    if patterns is None:
        fields = radial_pattern_fields(model, n_rings=n_rings,
                                       include_constant=include_constant,
                                       center=center)
    else:
        fields = list(dict(patterns).items())
    n_pix = ridges["z"].shape[2]
    phi = np.stack([np.asarray(f, dtype=float).reshape(-1) for _, f in fields])
    if phi.shape[1] != n_pix:
        raise ValueError("pattern fields must cover the model grid")
    n_dir = ridges["z"].shape[0]
    rid, pat, labels = [], [], []
    for r in range(n_dir):
        for q, (tag, _) in enumerate(fields):
            rid.append(r)
            pat.append(q)
            labels.append(f"[{ridges['direction_labels'][r]}]:{tag}")
    h = np.asarray(ridges["h"], dtype=float)
    return {"index": np.asarray(ridges["index"], dtype=np.int32),
            "scale": np.asarray(ridges["scale"], dtype=np.float32),
            "xi_ref": np.asarray(ridges["xi_ref"], dtype=np.float32),
            "d": np.asarray(ridges["d"], dtype=np.float32),
            "z": np.asarray(ridges["z"], dtype=np.float32),
            "h0": np.float32(h[0]), "dh": np.float32(h[1] - h[0]),
            "phi": phi.astype(np.float32),
            "phi_norm": np.sum(phi**2, axis=1).astype(np.float32),
            "ridge_of_move": np.asarray(rid, dtype=np.int32),
            "pattern_of_move": np.asarray(pat, dtype=np.int32),
            "labels": labels}


def _ridge_at(T, r, t):
    """Ridge ``r`` at per-pixel drive ``t (n_pix,)``: ``(n_pix, p)``;
    linear interpolation, linear extrapolation beyond the table."""
    Zr = T["z"][r]                                       # (K, n_pix, p)
    K = Zr.shape[0]
    u = (t - T["h0"]) / T["dh"]
    k = jnp.clip(jnp.floor(u).astype(jnp.int32), 0, K - 2)
    w = (u - k.astype(u.dtype))[:, None]
    pix = jnp.arange(Zr.shape[1])
    z0 = Zr[k, pix]
    z1 = Zr[k + 1, pix]
    return z0 + w * (z1 - z0)


def transport_map(theta, T, j, delta):
    """``T_delta(theta)`` for move ``j`` (physical coordinates, pure JAX)."""
    r = T["ridge_of_move"][j]
    q = T["pattern_of_move"][j]
    phi = T["phi"][q]
    d = T["d"][r]
    idx, scale = T["index"], T["scale"]
    xi = theta[idx] / scale
    s = jnp.sum(phi * ((xi - T["xi_ref"]) @ d)) / T["phi_norm"][q]
    g0 = _ridge_at(T, r, phi * s)
    g1 = _ridge_at(T, r, phi * (s + delta))
    return theta.at[idx].add(((g1 - g0) * scale).astype(theta.dtype))


def transport_lattice_update(key, theta, T, j, log_density, lo, hi, n_side=8,
                             step_range=(0.02, 0.5)):
    """One Gibbs step along the orbit of move ``j`` on a random lattice.

    Spacing ``a`` log-uniform in ``step_range`` (independent of the state),
    window ``{T_{k a} theta : k = -m .. 2 n_side - m}`` with ``m`` uniform,
    new point drawn proportionally to ``exp(log_density)`` restricted to the
    box ``[lo, hi]``. Reversible with respect to that density. Returns
    ``(theta_new, displacement)`` (displacement in drive units, 0 = stayed).
    """
    dtype = theta.dtype
    k1, k2, k3 = jax.random.split(key, 3)
    a = jnp.exp(jax.random.uniform(k1, (), dtype=dtype,
                                   minval=np.log(step_range[0]),
                                   maxval=np.log(step_range[1])))
    n = 2 * int(n_side) + 1
    m = jax.random.randint(k2, (), 0, n)
    ks = (jnp.arange(n) - m).astype(dtype)

    def evaluate(k):
        th = transport_map(theta, T, j, k * a)
        inside = jnp.all((th >= lo) & (th <= hi))
        lp = log_density(th)
        return jnp.where(inside & jnp.isfinite(lp), lp, -jnp.inf)

    lps = jax.lax.map(evaluate, ks)
    any_ok = jnp.any(jnp.isfinite(lps))
    pick = jax.random.categorical(k3, jnp.where(any_ok, lps, 0.0))
    disp = jnp.where(any_ok, ks[pick] * a, jnp.zeros((), dtype))
    return transport_map(theta, T, j, disp), disp


# ---------------------------------------------------------------------------
# crossing diagnostics
# ---------------------------------------------------------------------------

def region_occupancy(chains, model, optima, regions=None, other_threshold=None,
                     names=None, verbose=None):
    """Which known optimum each draw is closest to, per chain.

    Summaries are the regional means of :func:`~spased.fitting.diagnostics.summary_matrix`
    in prior-scale units; a draw gets the label of the nearest optimum by RMS
    standardized distance, or -1 ("other") if that distance exceeds
    ``other_threshold`` (default: half the smallest distance between two
    optima, at least 0.05). Nearest-optimum labels are a coarse proxy for
    posterior regions (two optima can belong to one region).

    Parameters
    ----------
    chains : list
        ``run_jax_nuts`` results (``samples``), warmup results (``trace``)
        or ``(n, ndim)`` arrays.
    optima : list of theta
        e.g. ``[e["theta_map"] for e in map_result["distinct"]]``.

    Returns
    -------
    dict with ``labels`` (per chain), ``distance``, ``occupancy`` (chains x
    optima+other), ``switches`` per chain, ``summary_names``.
    """
    from ..fitting.diagnostics import summary_matrix
    lvl = verbosity(verbose, model)
    A, snames = summary_matrix(model, regions=regions)
    s_summ = np.asarray(model.layout.prior_scales(), float) @ np.abs(A)
    O = np.stack([np.asarray(o, float) for o in optima]) @ A / s_summ
    K = len(O)
    if other_threshold is None:
        dd = np.sqrt(np.mean((O[:, None] - O[None]) ** 2, axis=2))
        dd[np.arange(K), np.arange(K)] = np.inf
        other_threshold = max(0.5 * float(dd.min()) if K > 1 else 0.5, 0.05)
    names = list(names) if names is not None else [str(k) for k in range(K)]
    out = {"labels": [], "distance": [], "switches": [], "occupancy": [],
           "summary_names": snames, "threshold": other_threshold}
    for c in chains:
        if isinstance(c, dict):
            c = c["samples"] if "samples" in c else c["trace"]
        S = np.asarray(c, float) @ A / s_summ
        dist = np.sqrt(np.mean((S[:, None] - O[None]) ** 2, axis=2))
        lab = np.argmin(dist, axis=1)
        dmin = dist[np.arange(len(lab)), lab]
        lab = np.where(dmin <= other_threshold, lab, -1)
        occ = np.array([np.mean(lab == k) for k in range(K)] + [np.mean(lab == -1)])
        out["labels"].append(lab)
        out["distance"].append(dmin)
        out["switches"].append(int(np.sum(lab[1:] != lab[:-1])))
        out["occupancy"].append(occ)
    out["occupancy"] = np.stack(out["occupancy"]) if out["occupancy"] else None
    if lvl >= 1:
        print(f"[occupancy] nearest optimum per draw (RMS distance in prior "
              f"scales; 'other' beyond {other_threshold:.3f}):")
        head = "  chain  start  switches  " + " ".join(f"{n:>6s}" for n in names) + "  other"
        print(head)
        for i, lab in enumerate(out["labels"]):
            occ = out["occupancy"][i]
            st = names[lab[0]] if lab[0] >= 0 else "other"
            print(f"  {i:5d}  {st:>5s}  {out['switches'][i]:8d}  "
                  + " ".join(f"{v:6.2f}" for v in occ[:-1]) + f"  {occ[-1]:5.2f}")
    return out


def heat_capacity(result, beta=None, burn=0):
    """``C = beta^2 Var(log L)`` from a run with ``record_log_likelihood=True``.

    The temperature-ladder density: neighbouring temperatures overlap for
    ``Delta ln beta ~ 1 / sqrt(C)``.
    """
    ll = np.asarray(result["log_likelihood"], dtype=float)[int(burn):]
    b = float(result.get("beta", 1.0) if beta is None else beta)
    return b * b * float(np.var(ll, ddof=1))


def transport_move_costs(observations, model, sps, moves, thetas, spatial_priors=None,
                         deltas=(-0.2, -0.05, -0.01, 0.01, 0.05, 0.2), move_index=None,
                         verbose=None):
    """Why transport moves are rejected: the change of each posterior term.

    For every draw in ``thetas``, move in ``move_index`` (default: each
    ridge's first pattern) and displacement in ``deltas``: the change of the
    log-likelihood, of the parameter priors, of each GMRF map (per parameter)
    and of the other spatial priors, and the number of coordinates pushed
    outside the prior box. Averages over the draws are printed per move.

    Returns
    -------
    dict
        ``terms`` (names), ``costs`` ``(n_moves, n_draws, n_deltas, n_terms)``,
        ``outside`` ``(n_moves, n_draws, n_deltas)``, ``moves``, ``deltas``.
    """
    from ..priors import SpatialPriorSet, ContinuityPrior
    lvl = verbosity(verbose, model)
    layout = model.layout
    dtype = _float_dtype()
    lp, _, _ = model.build_log_posterior_fn(observations, sps,
                                            spatial_priors=spatial_priors, u_ref="init")
    loglike = jax.jit(lp.physical.log_likelihood)
    param_prior = layout.build_log_prior()
    terms = [("likelihood", loglike),
             ("parameter priors", jax.jit(lambda th: param_prior(th)))]
    sp = (SpatialPriorSet(spatial_priors) if spatial_priors is not None
          and not isinstance(spatial_priors, SpatialPriorSet) else spatial_priors)
    for prior in ([] if sp is None else sp.priors):
        if any(c.__name__ == "ContinuityPrior" for c in type(prior).__mro__):
            for name, sig in prior.pixel_sigma.items():
                single = ContinuityPrior({name: sig})
                terms.append((f"continuity {name}", jax.jit(
                    lambda th, s=single: s.log_prior(layout.unpack(th, xp=jnp), layout))))
        else:
            terms.append((type(prior).__name__, jax.jit(
                lambda th, s=prior: s.log_prior(layout.unpack(th, xp=jnp), layout))))
    T = {k: jnp.asarray(moves[k]) for k in TRANSPORT_ARRAYS}
    T["scale"] = T["scale"].astype(dtype)
    lo, hi = layout.bounds()
    if move_index is None:
        n_pat = int(np.asarray(moves["phi"]).shape[0])
        move_index = list(range(0, len(moves["labels"]), n_pat))
    tmap = jax.jit(lambda th, j, d: transport_map(th, T, j, d))
    thetas = np.atleast_2d(np.asarray(thetas, dtype=float))
    costs = np.zeros((len(move_index), len(thetas), len(deltas), len(terms)))
    outside = np.zeros((len(move_index), len(thetas), len(deltas)), dtype=int)
    for a, j in enumerate(move_index):
        for b, th in enumerate(thetas):
            th0 = jnp.asarray(th, dtype=dtype)
            v0 = [float(f(th0)) for _, f in terms]
            for c, dl in enumerate(deltas):
                th1 = tmap(th0, jnp.int32(j), jnp.asarray(dl, dtype=dtype))
                t1 = np.asarray(th1)
                outside[a, b, c] = int(np.sum((t1 < lo) | (t1 > hi)))
                for k, (_, f) in enumerate(terms):
                    costs[a, b, c, k] = float(f(th1)) - v0[k]
    if lvl >= 1:
        names = [t for t, _ in terms]
        w = max(10, max(len(n) for n in names))
        for a, j in enumerate(move_index):
            print(f"[move costs] {moves['labels'][j]}  (mean over {len(thetas)} draws; "
                  "change of each log term, nats)")
            print("   " + f"{'delta':>7s} " + " ".join(f"{n:>{w}s}" for n in names)
                  + f" {'outside':>8s}")
            for c, dl in enumerate(deltas):
                vals = np.mean(costs[a, :, c], axis=0)
                print("   " + f"{dl:+7.2f} " + " ".join(
                    f"{v:>{w}.1f}" if np.isfinite(v) else f"{'-inf':>{w}s}" for v in vals)
                    + f" {np.mean(outside[a, :, c]):8.1f}")
    return {"terms": [t for t, _ in terms], "costs": costs, "outside": outside,
            "moves": move_index, "deltas": list(deltas)}
