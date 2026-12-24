"""
scalable_metric.py -- a structured, exactly invertible affine metric for the shared physical kernel (development).

Design and status: ``todo/physical_kernel.md`` § Scalable metric (two reviews and the user's decisions D1-D3,
2026-11-18). The dense metric of :mod:`spased.dev.physical_kernel` (``build_affine_metric``) is the reference;
this module builds a metric of the same form for large grids (d ~ 32k at 80 x 80), from operations with explicit
inverses only, so the kernel stays exact (any invertible A is exact; how well A A^T approximates the dense metric
decides only the efficiency).

Coordinates: x = w - c = A z, with w the kernel's coordinates (physical theta, luminosity shear applied), c the
weighted population mean. The free parameters split into **spatial slots** (every free spatial parameter and
component, ``(n_pix, n_b)`` in C order) and **shared** entries ``(n_s,)``; ``D_c`` extracts the k = n_s + n_b
collective coordinates (shared values, then each slot's grid mean) and ``C_a`` is their population covariance.

The factor chain (z -> x), A = Lambda A_f U_c, A_f = [[A_pix, M_s], [0, I]]:

0. **Collective completion** H_bar = H0 + D_c^T C_a^{-1} D_c, used only to build the factors (the target density is
   unchanged): at beta -> 0, H0 = T^T Q T has exact null modes (the constant modes), and every block containing one
   would be singular. With an exact base factor the result does not depend on it (it lies in span D_c^T, which U_c
   overwrites).
1. **A_pix**, the spatial factor, one of ``KINDS``:
   - ``"m2"`` (primary): per-pixel blocks, x_p = B_p^{-T} y_p (B_p B_p^T the exact per-pixel diagonal block of
     H_bar, shear included), then a CDF 5/3 lifting synthesis W per slot field with block-diagonal scaling,
     y = W C^{-T} s, K = C C^T the n_b x n_b Galerkin diagonal blocks of W^T B^{-1} H_bar B^{-T} W (the local part
     by coloured probing, the completion analytically);
   - ``"m1"`` (comparison on manageable grids): per-pixel blocks, then a two-level correction
     y = T_c y~, T_c = I + V (L_S^{-T} - I) V^T, V the orthonormal piecewise-constant ``patch x patch`` cell basis
     per slot and S_c = V^T B^{-1} H_bar B^{-T} V = L_S L_S^T the exact Galerkin coarse matrix (dense; its two
     factors cost 2 n_c^2 floats);
   - ``"b0"`` (benchmark): the shear's local Jacobian inverse after an orthonormal 2-D DCT with one n_b x n_b block
     per mode, diag(q) mu_j + beta G_bar (+ the completion in the constant mode): exact for the continuity prior,
     spatially homogeneous otherwise.
2. **Shared coupling** M_s = -A_pix A_pix^T E^T (E^T: H_bar's pixel-shared block).
3. **Collective correction** U_c = I + V_c (G_c - I) V_c^T from the QR decomposition A_f^T D_c^T = V_c R_k^T and
   G_c = R_k^{-1} chol(C_a): the collective coordinates get exactly the population covariance.
4. **Collective decoupling** Lambda = I + dU S^T (outermost; :func:`collective_decoupling`): the contrasts'
   regression on the collective coordinates replaced by the dense metric's, from k build-time CG solves (on the
   toy this regression was every candidate's dominant error, review 2026-11-18). A = Lambda A_f U_c.

H0 = T^T (Q + beta G) T is applied without forming it, from the stage's local Jacobians: per-pixel photometry
derivatives ``g`` (n_pix, n_f, n_b) and ``h`` (shared), the shear Jacobian ``T`` (n_pix, n_b, n_b) and ``Tps``
(shared columns), the continuity stencil, and the linear, parameter-independent image response ``apply_L`` (PSF +
resampling + noise weights) with its transpose. That relies on two structural facts of a scene, checked at build
and reported (not repaired): the per-pixel photometry depends only on the pixel's own parameters and the shared
ones, and so does the shear offset.

The kernel (:func:`spased.dev.physical_kernel.make_affine_kernel`) uses the metric through
``ops = make_structured_ops(structure, kind)``: ``ops(M)`` gives ``apply``, ``apply_T``, ``solve`` and ``row``
(the wall normal A^T e_i; n.n is taken from it, no covariance diagonal is needed).

Not implemented yet: the SMC wiring, Lanczos drivers for the geometry pre-checks (the operators are here: :func:`contrast_operator`, :func:`collective_check`).
"""

import hashlib
import time

import numpy as np
import jax
import jax.numpy as jnp

from ..utils.jax_dtype import float_dtype as _float_dtype
from ..priors.continuity_prior import gmrf_dct_eigenvalues, _dct2_spatial, _idct2_spatial
from .jax_smc2 import SMCStop
from . import physical_kernel as pk

__all__ = ["KINDS", "make_structure", "scene_structure", "lifting_strides", "lift_analysis", "lift_synthesis",
           "coefficient_boxes", "greedy_colouring", "lattice_colouring", "build_structured_metric",
           "make_structured_ops", "collective_correction", "collective_check", "contrast_operator",
           "contrast_spectrum_dense", "materialize", "SCALABLE_VERSION"]

SCALABLE_VERSION = "2026-11-18a"
KINDS = ("m2", "m1", "b0")

_RANK_TOL = pk._RANK_TOL       # the existing numerical criterion (eigenvalue <= tol x largest: not positive)
_HP = jax.lax.Precision.HIGHEST
_PROBE_BATCH = 32              # probes per vmapped call (memory only)
_MAP_BATCH = 16                # default states per call when mapping the population into w (memory only: with
                               # the shear each state needs the full photometry; the SMC passes its batch_size)


# ---------------------------------------------------------------------------
# structure of a target
# ---------------------------------------------------------------------------

def make_structure(grid_shape, pix_idx, shared_idx, cont_prec, ndim, pixel_phot=None, apply_L=None, n_f=0,
                   reach=(0, 0), slot_names=None, diag_prec=None, cont_prec_tempered=None):
    """The grid structure the scalable metric needs.

    ``pix_idx`` ``(n_pix, n_b)``: theta index of every spatial slot per pixel (pixels in C order); ``shared_idx``
    ``(n_s,)``; together every free parameter exactly once. ``cont_prec`` ``(n_b,)``: the continuity precision
    1 / pixel_sigma^2 per slot (0: no continuity prior). ``pixel_phot(theta) -> (n_pix, n_f)``: per-pixel
    photometry (a pixel's own parameters and the shared ones only); ``apply_L(img (n_y, n_x, n_f)) -> flat``: the
    linear image response in noise units (PSF, resampling, sqrt of the noise weights), so that the target's weighted
    predictions are ``apply_L(pixel_phot(theta).reshape(n_y, n_x, n_f))``. Both None: no likelihood term.
    ``reach`` ``(r_y, r_x)``: the half-width of the support of ``L^T L`` in model pixels (the composed forward and
    adjoint support: kernel size - 1 plus resampling span - 1 per axis), which the probe colouring uses.
    ``diag_prec`` ``(n_pix, n_b)`` (default 0): a per-pixel diagonal prior precision added to the continuity part,
    e.g. a RadialDecayPrior with a fixed centre, r_i^2 / r_scale^2 on the slots it acts on (2026-11-23: without it a
    slot with no continuity prior and no data curvature, the AGN map away from the nucleus, makes the metric
    singular). ``cont_prec_tempered`` ``(n_b,)`` (default 0; 2026-11-26): a continuity precision the target
    tempers with the likelihood (in V, not in the reference q), entering the metric as beta times it: the
    continuity curvature of a slot at temperature beta is ``q + beta qt``."""
    n_y, n_x = int(grid_shape[0]), int(grid_shape[1])
    n_pix = n_y * n_x
    pix_idx = np.asarray(pix_idx, int)
    if pix_idx.ndim != 2 or pix_idx.shape[0] != n_pix or pix_idx.shape[1] < 1:
        raise ValueError("make_structure: pix_idx must be (n_y * n_x, n_b)")
    shared_idx = np.asarray(shared_idx, int).reshape(-1)
    every = np.sort(np.concatenate([pix_idx.ravel(), shared_idx]))
    if not np.array_equal(every, np.arange(int(ndim))):
        raise ValueError("make_structure: pix_idx and shared_idx must cover every free parameter exactly once")
    n_b = pix_idx.shape[1]
    q = np.broadcast_to(np.asarray(cont_prec, float).reshape(-1), (n_b,)).copy()
    qt = (np.zeros(n_b) if cont_prec_tempered is None
          else np.broadcast_to(np.asarray(cont_prec_tempered, float).reshape(-1), (n_b,)).copy())
    if np.any(q < 0) or np.any(qt < 0):
        raise ValueError("make_structure: continuity precisions must be >= 0")
    if (pixel_phot is None) != (apply_L is None):
        raise ValueError("make_structure: pixel_phot and apply_L go together")
    qd = (np.zeros((n_pix, n_b)) if diag_prec is None
          else np.broadcast_to(np.asarray(diag_prec, float).reshape(n_pix, -1), (n_pix, n_b)).copy())
    if np.any(qd < 0) or not np.all(np.isfinite(qd)):
        raise ValueError("make_structure: diagonal prior precisions must be finite and >= 0")
    deg = np.zeros((n_y, n_x))
    deg[1:] += 1
    deg[:-1] += 1
    deg[:, 1:] += 1
    deg[:, :-1] += 1
    st = {"n_y": n_y, "n_x": n_x, "n_pix": n_pix, "n_b": n_b, "n_s": int(shared_idx.size), "ndim": int(ndim),
          "pix_idx": pix_idx, "shared_idx": shared_idx, "q": q, "qt": qt, "qd": qd, "degree": deg.reshape(-1),
          "pixel_phot": pixel_phot, "apply_L": apply_L, "n_f": int(n_f) if pixel_phot is not None else 0,
          "reach": (int(reach[0]), int(reach[1])),
          "slot_names": list(slot_names) if slot_names is not None else [f"slot{b}" for b in range(n_b)],
          "_cache": {}}
    # the exact transposes, built here (outside any trace) so that no cached value can hold a tracer
    dtype = _float_dtype()
    strides = lifting_strides(n_y, n_x)
    wt = jax.linear_transpose(lambda C: lift_synthesis(C, strides), jax.ShapeDtypeStruct((n_y, n_x, n_b), dtype))
    st["_WT"] = lambda Y: wt(Y)[0]
    if apply_L is not None:
        lt = jax.linear_transpose(apply_L, jax.ShapeDtypeStruct((n_y, n_x, int(n_f)), dtype))
        st["_LT"] = lambda y: lt(y)[0]
    return st


def _st_cached(st, key, make):
    c = st["_cache"]
    if key not in c:
        c[key] = make()
    return c[key]


def _split(st, x):
    """(d,) -> ((n_pix, n_b), (n_s,)); the indices are NumPy (static), never cached JAX values."""
    return x[st["pix_idx"]], x[st["shared_idx"]]


def _merge(st, X, xs):
    return jnp.zeros(st["ndim"], X.dtype).at[st["pix_idx"]].set(X).at[st["shared_idx"]].set(xs.astype(X.dtype))


def _grid(st, X):
    return X.reshape(st["n_y"], st["n_x"], -1)


def _flat(st, F):
    return F.reshape(st["n_pix"], -1)


def _q_at(st, beta, xp=np, dtype=None):
    """The slots' continuity precision at temperature ``beta``: ``q + beta qt`` (qt: the tempered part)."""
    q = xp.asarray(st["q"], dtype) if dtype is not None else xp.asarray(st["q"])
    qt = st.get("qt")
    if qt is None:
        return q
    return q + beta * (xp.asarray(qt, dtype) if dtype is not None else xp.asarray(qt))


def _collective_rows(st):
    """D_c as a dense ``(k, d)`` matrix (float64): shared values, then each slot's grid mean."""
    d, n_s, n_b, n_pix = st["ndim"], st["n_s"], st["n_b"], st["n_pix"]
    D = np.zeros((n_s + n_b, d))
    D[np.arange(n_s), st["shared_idx"]] = 1.0
    for b in range(n_b):
        D[n_s + b, st["pix_idx"][:, b]] = 1.0 / n_pix
    return D


def scene_structure(observations, model, sps, metric_parts=None):
    """The structure of a scene (:func:`make_structure`): every free spatial parameter and component a slot (its
    continuity precision from ``metric_parts["continuity"]``, as built by the standalone SMC's scene target), the
    free shared parameters, the per-pixel photometry of the model's prepared projection (with the model's emulator
    when it has one), and the image response of the prepared observations (PSF, resampling, ``mask / sigma^2``).
    The reach is derived from the prepared PSF arrays and resampling operators."""
    from ..models import jax_scene_model as jsm
    from ..likelihood.image_noise import image_noise
    dtype = _float_dtype()
    lay = model.layout
    n_y, n_x = lay.grid_shape
    n_pix = n_y * n_x
    all_idx = np.arange(model.ndim)
    blocks = [blk for blk in (metric_parts or {}).get("continuity", []) if "name" in blk]
    cont = {blk["name"]: np.asarray(blk["prec"], float).reshape(-1) for blk in blocks if not blk.get("tempered")}
    cont_t = {blk["name"]: np.asarray(blk["prec"], float).reshape(-1) for blk in blocks if blk.get("tempered")}
    diag = {}
    for blk in (metric_parts or {}).get("diag_prior", []):
        diag[blk["name"]] = diag.get(blk["name"], 0.0) + np.asarray(blk["prec"], float).reshape(n_pix, -1)
    cols, q, qt, names, qd = [], [], [], [], []
    for name in lay.spatial_names:
        if name not in model.theta_index:
            continue
        idx = all_idx[model.theta_index[name]].reshape(n_pix, -1)
        nc = idx.shape[1]
        cols.append(idx)
        qd.append(np.broadcast_to(diag.get(name, 0.0), (n_pix, nc)))
        for store, src in ((q, cont), (qt, cont_t)):
            pr = src.get(name)
            store += list(np.broadcast_to(pr, (nc,))) if pr is not None else [0.0] * nc
        names += [name] if nc == 1 else [f"{name}[{c}]" for c in range(nc)]
    if not cols:
        raise ValueError("scene_structure: the model has no free spatial parameters")
    shared = [all_idx[model.theta_index[n]].reshape(-1) for n in lay.shared_names if n in model.theta_index]
    shared_idx = np.concatenate(shared) if shared else np.zeros(0, int)
    model.prepare_obs(observations, sps)
    proj = model._combined_filter_matrix
    obs_data = list(model._obs_data_cache)
    n_f = len(obs_data)
    sqrt_w = [jnp.sqrt(jnp.asarray(image_noise(o, lay).weight_image(o), dtype)) for o in observations]

    def pixel_phot(theta):
        return jsm._compute_filter_fluxes(theta, sps, lay, proj)

    def apply_L(img):
        return jnp.concatenate([jnp.ravel(sw * jsm._project_image(img[..., f], od))
                                for f, (sw, od) in enumerate(zip(sqrt_w, obs_data))])

    ry = rx = 0
    for od in obs_data:
        ky, kx = np.asarray(od["psf"]).shape
        sy = sx = 1
        if od.get("block_shape") is not None:
            sy, sx = int(od["block_shape"][1]), int(od["block_shape"][3])
        elif od.get("rebin_wy") is not None:
            sy, sx = _row_span(od["rebin_wy"]), _row_span(od["rebin_wx"])
        ry, rx = max(ry, (ky - 1) + (sy - 1)), max(rx, (kx - 1) + (sx - 1))
    return make_structure((n_y, n_x), np.concatenate(cols, axis=1), shared_idx, q, model.ndim,
                          pixel_phot=pixel_phot, apply_L=apply_L, n_f=n_f, reach=(ry, rx), slot_names=names,
                          diag_prec=np.concatenate(qd, axis=1), cont_prec_tempered=qt)


def _row_span(Wm):
    """The largest number of consecutive input pixels one output pixel of a resampling matrix integrates."""
    Wm = np.asarray(Wm) != 0
    if not Wm.any():
        return 1
    first = Wm.argmax(axis=1)
    last = Wm.shape[1] - 1 - Wm[:, ::-1].argmax(axis=1)
    return int(np.max(np.where(Wm.any(axis=1), last - first + 1, 1)))


# ---------------------------------------------------------------------------
# CDF 5/3 lifting (in place, interleaved; whole-sample symmetric boundaries)
# ---------------------------------------------------------------------------

def _sl(a, start, stop, axis):
    return jax.lax.slice_in_dim(a, start, stop, axis=axis)


def _eo(Y, axis):
    ie = [slice(None)] * Y.ndim
    io = [slice(None)] * Y.ndim
    ie[axis], io[axis] = slice(0, None, 2), slice(1, None, 2)
    return Y[tuple(ie)], Y[tuple(io)], tuple(ie), tuple(io)


def _even_neighbours(e, ne, no, axis):
    """e_i + e_{i+1} for each odd sample i (a missing e_{i+1} is its mirror, e_i)."""
    left = _sl(e, 0, no, axis)
    right = (_sl(e, 1, no + 1, axis) if ne > no else
             jnp.concatenate([_sl(e, 1, no, axis), _sl(e, no - 1, no, axis)], axis=axis))
    return left + right


def _odd_neighbours(o, ne, no, axis):
    """o_{i-1} + o_i for each even sample i (o_{-1} is its mirror o_0; a missing o_i is o_{i-1})."""
    prev = jnp.concatenate([_sl(o, 0, 1, axis), _sl(o, 0, ne - 1, axis)], axis=axis)
    cur = o if no == ne else jnp.concatenate([o, _sl(o, no - 1, no, axis)], axis=axis)
    return prev + cur


def _lift_fwd(Y, axis):
    if Y.shape[axis] < 2:
        return Y
    e, o, ie, io = _eo(Y, axis)
    ne, no = e.shape[axis], o.shape[axis]
    o = o - 0.5 * _even_neighbours(e, ne, no, axis)
    e = e + 0.25 * _odd_neighbours(o, ne, no, axis)
    return jnp.zeros_like(Y).at[ie].set(e).at[io].set(o)


def _lift_inv(Y, axis, support=False):
    if Y.shape[axis] < 2:
        return Y
    e, o, ie, io = _eo(Y, axis)
    ne, no = e.shape[axis], o.shape[axis]
    e = e + 0.25 * _odd_neighbours(o, ne, no, axis) if support else e - 0.25 * _odd_neighbours(o, ne, no, axis)
    o = o + 0.5 * _even_neighbours(e, ne, no, axis)
    return jnp.zeros_like(Y).at[ie].set(e).at[io].set(o)


def lifting_strides(n_y, n_x):
    """The strides of the levels: 1, 2, 4, ... while the active subgrid has more than one sample on an axis (the
    recursion runs to a 1 x 1 low band, so the number of levels is set by the grid)."""
    s, out = 1, []
    while -(-int(n_y) // s) > 1 or -(-int(n_x) // s) > 1:
        out.append(s)
        s *= 2
    return out


def lift_analysis(F, strides):
    """Field ``(n_y, n_x, ...)`` -> CDF 5/3 coefficients in place (rows, then columns, per level; the next level
    on the even-even subgrid). Predict o_i -= (e_i + e_{i+1}) / 2, update e_i += (o_{i-1} + o_i) / 4."""
    for s in strides:
        A = F[::s, ::s]
        A = _lift_fwd(_lift_fwd(A, 1), 0)
        F = F.at[::s, ::s].set(A)
    return F


def lift_synthesis(C, strides, support=False):
    """Coefficients -> field: the steps of :func:`lift_analysis` undone in reverse order with the same computed
    terms (exact inverse to rounding). ``support=True``: every term added (for non-negative inputs the result's
    non-zeros contain the true synthesis support; used for the probe colouring)."""
    for s in reversed(strides):
        A = C[::s, ::s]
        A = _lift_inv(_lift_inv(A, 0, support), 1, support)
        C = C.at[::s, ::s].set(A)
    return C


def coefficient_boxes(n_y, n_x, strides, batch=512):
    """Bounding box ``(y0, y1, x0, x1)`` (inclusive) of the synthesis basis function of every coefficient
    position (pixels in C order), from the support-propagating synthesis of unit coefficients."""
    dtype = _float_dtype()
    n_pix = n_y * n_x

    def one(p):
        C = jnp.zeros((n_y, n_x, 1), dtype).at[p // n_x, p % n_x, 0].set(1.0)
        return lift_synthesis(C, strides, support=True)[..., 0] > 0

    f = jax.jit(jax.vmap(one))
    boxes = np.empty((n_pix, 4), int)
    for i in range(0, n_pix, batch):
        m = np.asarray(f(jnp.arange(i, min(n_pix, i + batch))))
        rows, cols = m.any(axis=2), m.any(axis=1)
        j = slice(i, i + len(m))
        boxes[j, 0] = rows.argmax(axis=1)
        boxes[j, 1] = n_y - 1 - rows[:, ::-1].argmax(axis=1)
        boxes[j, 2] = cols.argmax(axis=1)
        boxes[j, 3] = n_x - 1 - cols[:, ::-1].argmax(axis=1)
    return boxes


def greedy_colouring(boxes, reach, shape):
    """Colours such that, within a colour, no box dilated by ``reach`` meets another box (so a local operator of
    that reach couples no two members). Greedy, largest boxes first. Returns ``(colour (n,), n_colours)``."""
    ry, rx = int(reach[0]), int(reach[1])
    n_y, n_x = shape
    boxes = np.asarray(boxes, int)
    area = (boxes[:, 1] - boxes[:, 0] + 1) * (boxes[:, 3] - boxes[:, 2] + 1)
    occ, colour = [], np.empty(len(boxes), int)
    for p in np.argsort(-area, kind="stable"):
        y0, y1, x0, x1 = boxes[p]
        a0, a1, b0, b1 = max(0, y0 - ry), min(n_y - 1, y1 + ry), max(0, x0 - rx), min(n_x - 1, x1 + rx)
        for c, g in enumerate(occ):
            if not g[a0:a1 + 1, b0:b1 + 1].any():
                break
        else:
            c = len(occ)
            occ.append(np.zeros(shape, bool))
        occ[c][y0:y1 + 1, x0:x1 + 1] = True
        colour[p] = c
    return colour, len(occ)


def lattice_colouring(n_y, n_x, reach):
    """Colours of single pixels for a local operator of ``reach``: equal colour only at separations beyond the
    reach on some axis (period reach + 1)."""
    ry, rx = int(reach[0]), int(reach[1])
    iy, ix = np.divmod(np.arange(n_y * n_x), n_x)
    return (iy % (ry + 1)) * (rx + 1) + ix % (rx + 1), (ry + 1) * (rx + 1)


# ---------------------------------------------------------------------------
# the operators of H0 at a stage centre
# ---------------------------------------------------------------------------

def _laplacian(F):
    """The 4-neighbour graph Laplacian (Neumann) on ``(n_y, n_x, n_b)``: the curvature of
    1/2 sum over neighbours of (x_i - x_j)^2 per slot."""
    out = jnp.zeros_like(F)
    if F.shape[0] > 1:
        dy = F[1:] - F[:-1]
        out = out.at[1:].add(dy).at[:-1].add(-dy)
    if F.shape[1] > 1:
        dx = F[:, 1:] - F[:, :-1]
        out = out.at[:, 1:].add(dx).at[:, :-1].add(-dx)
    return out


def _LT(st):
    """The transpose of the image response (exact, by linear transposition; built in :func:`make_structure`)."""
    return st["_LT"]


def _gn_local(st, t, g):
    """G applied to a theta-tangent of the spatial slots (no shared part): g^T L^T L g t."""
    ph = jnp.einsum("pfb,pb->pf", g, t, precision=_HP)
    back = _flat(st, _LT(st)(st["apply_L"](_grid(st, ph))))
    return jnp.einsum("pfb,pf->pb", g, back, precision=_HP)


def _h_local(st, V, P):
    """The local spatial part of H0 in w: T^T (Q + beta G) T on ``(n_pix, n_b)`` (no shared entries, no
    completion), for the probes."""
    q = _q_at(st, P["beta"], jnp, V.dtype)
    t = jnp.einsum("pij,pj->pi", P["T"], V, precision=_HP)
    out = q * _flat(st, _laplacian(_grid(st, t))) + jnp.asarray(st["qd"], V.dtype) * t
    if st["pixel_phot"] is not None:
        out = out + P["beta"] * _gn_local(st, t, P["g"])
    return jnp.einsum("pji,pj->pi", P["T"], out, precision=_HP)


_PER_STATE = ("T", "Tps", "g", "h")                    # what _local_jacobians returns, one set per state


def _h_full(st, x, P, completion=True):
    """H0 (or H_bar with ``completion``) applied to a full d-vector in w. Derivatives at several states (a leading axis in ``P``'s arrays): the
    average of their curvatures."""
    V, vs = _split(st, x)
    if P["T"].ndim == 4:
        each = {k: P[k] for k in _PER_STATE if k in P}
        out = jnp.mean(jax.vmap(lambda one: _h_full(st, x, dict(P, **one), completion=False))(each), axis=0)
        if completion:
            y = P["Cinv"] @ jnp.concatenate([vs, jnp.mean(V, axis=0)])
            out = out + _merge(st, jnp.broadcast_to(y[st["n_s"]:] / st["n_pix"], V.shape), y[:st["n_s"]])
        return out
    q = _q_at(st, P["beta"], jnp, x.dtype)
    t = jnp.einsum("pij,pj->pi", P["T"], V, precision=_HP) + jnp.einsum("pis,s->pi", P["Tps"], vs, precision=_HP)
    c_pix = q * _flat(st, _laplacian(_grid(st, t))) + jnp.asarray(st["qd"], x.dtype) * t
    c_s = jnp.zeros_like(vs)
    if st["pixel_phot"] is not None:
        ph = (jnp.einsum("pfb,pb->pf", P["g"], t, precision=_HP)
              + jnp.einsum("pfs,s->pf", P["h"], vs, precision=_HP))
        back = _flat(st, _LT(st)(st["apply_L"](_grid(st, ph))))
        c_pix = c_pix + P["beta"] * jnp.einsum("pfb,pf->pb", P["g"], back, precision=_HP)
        c_s = c_s + P["beta"] * jnp.einsum("pfs,pf->s", P["h"], back, precision=_HP)
    out_pix = jnp.einsum("pji,pj->pi", P["T"], c_pix, precision=_HP)
    out_s = c_s + jnp.einsum("pjs,pj->s", P["Tps"], c_pix, precision=_HP)
    if completion:
        n_s = st["n_s"]
        a = jnp.concatenate([vs, jnp.mean(V, axis=0)])
        y = P["Cinv"] @ a
        out_s = out_s + y[:n_s]
        out_pix = out_pix + y[n_s:][None, :] / st["n_pix"]
    return _merge(st, out_pix, out_s)


def _response_diag(st):
    """w[p, f] = (L_f^T L_f)_pp, the noise-weighted squared response of a unit flux in pixel p (lattice-coloured
    probing; parameter-independent, once per structure)."""
    def make():
        dtype = _float_dtype()
        col, nc = lattice_colouring(st["n_y"], st["n_x"], st["reach"])
        col_j = jnp.asarray(col)
        LT = _LT(st)

        def one(c):
            img = jnp.broadcast_to((col_j == c).astype(dtype)[:, None], (st["n_pix"], st["n_f"]))
            return _flat(st, LT(st["apply_L"](_grid(st, img))))

        f = jax.jit(jax.vmap(one))
        w = np.zeros((st["n_pix"], st["n_f"]))
        for i in range(0, nc, _PROBE_BATCH):
            cs = np.arange(i, min(nc, i + _PROBE_BATCH))
            out = np.asarray(f(jnp.asarray(cs)), np.float64)
            for j, c in enumerate(cs):
                m = col == c
                w[m] = out[j][m]
        return w
    return _st_cached(st, "response_diag", make)


# ---------------------------------------------------------------------------
# the population, the stage's Jacobians
# ---------------------------------------------------------------------------

def _population_moments(space, st, theta, W, batch=_MAP_BATCH, strength=None):
    """Weighted mean c of w and the unbiased weighted covariance C_a of the collective coordinates, streamed in
    padded batches of ``batch`` states (one compiled shape; the population is never held in w at once).
    ``strength``: the shear strength s (None: the full shear)."""
    dtype = _float_dtype()
    if strength is None:
        fn = pk._cached(space, "to_w_batch", lambda: jax.jit(jax.vmap(lambda th: pk.to_w(space, th))))
    else:
        fs = pk._cached(space, "to_w_batch_s", lambda: jax.jit(jax.vmap(lambda th, s_: pk.to_w(space, th, s_),
                                                                        in_axes=(0, None))))
        s_j = jnp.asarray(strength, dtype)
        fn = lambda x: fs(x, s_j)
    TH = np.asarray(theta)
    d, n_s = st["ndim"], st["n_s"]
    k = n_s + st["n_b"]
    c, s1, s2 = np.zeros(d), np.zeros(k), np.zeros((k, k))
    batch = int(batch)
    for i in range(0, len(TH), batch):
        blk = TH[i:i + batch]
        n_b_ = len(blk)
        if n_b_ < batch:
            blk = np.concatenate([blk, np.repeat(blk[-1:], batch - n_b_, axis=0)])
        X = np.asarray(fn(jnp.asarray(blk, dtype)), np.float64)[:n_b_]
        Wb = W[i:i + batch]
        a = np.concatenate([X[:, st["shared_idx"]], X[:, st["pix_idx"]].mean(axis=1)], axis=1)
        c += Wb @ X
        s1 += Wb @ a
        s2 += (a * Wb[:, None]).T @ a
    sw2 = float(np.sum(W ** 2))
    if not 1.0 - sw2 > np.finfo(np.float64).eps:
        raise SMCStop(f"scalable metric: degenerate weights (effective sample size {1.0 / sw2:.3g} of {len(W)} "
                      f"states): the population covariance is undefined; investigate the stage's reweighting")
    Ca = (s2 - np.outer(s1, s1)) / (1.0 - sw2)
    return c, 0.5 * (Ca + Ca.T)


def _local_jacobians(space, st, theta_c, w_c, rng, strength=None):
    """The per-pixel photometry derivatives g (n_pix, n_f, n_b) and h (n_pix, n_f, n_s) at theta_c, the shear's
    Jacobian d theta / d w at w_c as T (n_pix, n_b, n_b) and Tps (n_pix, n_b, n_s), and the locality residuals
    (relative difference between a random full jvp and its reconstruction from these blocks; reported).
    ``strength``: the shear strength s (None: the full shear)."""
    dtype = _float_dtype()
    d, n_pix, n_b, n_s = st["ndim"], st["n_pix"], st["n_b"], st["n_s"]
    pix, sh = st["pix_idx"], st["shared_idx"]
    tangents = [np.zeros(d) for _ in range(n_b + n_s)]
    for b in range(n_b):
        tangents[b][pix[:, b]] = 1.0
    for s in range(n_s):
        tangents[n_b + s][sh[s]] = 1.0
    v = rng.standard_normal(d)
    rep = {}
    out = {}
    if st["pixel_phot"] is not None:
        f = st["pixel_phot"]
        jvp_p = _st_cached(st, "phot_jvp", lambda: jax.jit(lambda th, t: jax.jvp(f, (th,), (t,))[1]))
        cols = [np.asarray(jvp_p(theta_c, jnp.asarray(t, dtype)), np.float64) for t in tangents]
        g = np.stack(cols[:n_b], axis=2)
        h = np.stack(cols[n_b:], axis=2) if n_s else np.zeros((n_pix, st["n_f"], 0))
        full = np.asarray(jvp_p(theta_c, jnp.asarray(v, dtype)), np.float64)
        rec = np.einsum("pfb,pb->pf", g, v[pix]) + np.einsum("pfs,s->pf", h, v[sh])
        rep["photometry_locality_residual"] = float(np.linalg.norm(full - rec) / max(np.linalg.norm(full), 1e-300))
        out.update(g=g, h=h)
    if space["shear"] is not None:
        jvp_s = pk._cached(space, "to_theta_jvp_s", lambda: jax.jit(
            lambda w, t, s_: jax.jvp(lambda x: pk.to_theta(space, x, s_), (w,), (t,))[1]))
        s_j = None if strength is None else jnp.asarray(strength, dtype)
        cols = [np.asarray(jvp_s(w_c, jnp.asarray(t, dtype), s_j), np.float64) for t in tangents]
        T = np.stack([c_[pix] for c_ in cols[:n_b]], axis=2)
        Tps = np.stack([c_[pix] for c_ in cols[n_b:]], axis=2) if n_s else np.zeros((n_pix, n_b, 0))
        full = np.asarray(jvp_s(w_c, jnp.asarray(v, dtype), s_j), np.float64)[pix]
        rec = np.einsum("pij,pj->pi", T, v[pix]) + np.einsum("pis,s->pi", Tps, v[sh])
        rep["shear_locality_residual"] = float(np.linalg.norm(full - rec) / max(np.linalg.norm(full), 1e-300))
    else:
        T = np.broadcast_to(np.eye(n_b), (n_pix, n_b, n_b)).copy()
        Tps = np.zeros((n_pix, n_b, n_s))
        if space.get("log") is not None:
            # w = ln theta: d theta / d w = theta at the centre, per entry. A shared entry has no prior curvature in
            # H0, so its factor goes into the photometry derivative h (then with respect to w)
            dw = np.ones(d)
            i = space["log"]["idx"]
            dw[i] = np.asarray(theta_c, np.float64)[i]
            T = T * dw[pix][:, None, :]
            if "h" in out:
                out["h"] = out["h"] * dw[sh][None, None, :]
    out.update(T=T, Tps=Tps)
    return out, rep


def _check_pd_blocks(K, what):
    """Each ``(n_b, n_b)`` block numerically positive definite (the module's rule: no jitter, stop)."""
    ev = np.linalg.eigvalsh(K)
    bad = ~(np.all(np.isfinite(ev), axis=1) & (ev[:, 0] > _RANK_TOL * np.maximum(ev[:, -1], 0.0))
            & (ev[:, -1] > 0))
    if np.any(bad):
        i = int(np.argmax(bad))
        raise SMCStop(f"scalable metric: {what} block {i} (of {len(K)}) is not numerically positive definite "
                      f"(eigenvalues {ev[i].tolist()}; {int(bad.sum())} such blocks): investigate, no repair")
    return float(np.max(ev[:, -1] / ev[:, 0]))


def _factor_blocks(K, what):
    """K = C C^T per block: returns (C^T, C^{-T}) float64 and the largest block condition number."""
    K = 0.5 * (K + np.swapaxes(K, 1, 2))
    cond = _check_pd_blocks(K, what)
    Cl = np.linalg.cholesky(K)
    Ct = np.swapaxes(Cl, 1, 2)
    return Ct, np.linalg.inv(Ct), cond


# ---------------------------------------------------------------------------
# the spatial factors
# ---------------------------------------------------------------------------

def _bmul(A, X):
    return jnp.einsum("pij,pj->pi", A, X, precision=_HP)


def _bmulT(A, X):
    return jnp.einsum("pji,pj->pi", A, X, precision=_HP)


def _pix_ops(st, kind, patch=2):
    """``(apply, apply_T, solve)`` of A_pix on ``(n_pix, n_b)`` arrays, given the metric pytree M."""
    if kind == "m1" and isinstance(patch, CellMap):
        def Tc(y, Lm, transpose=False):
            u = patch.restrict(y)
            return y + patch.prolong(jnp.matmul(Lm.T if transpose else Lm, u, precision=_HP) - u)
        return (lambda M, S: _bmul(M["Binv_T"], Tc(S, M["LSinv_T"])), lambda M, Y: Tc(_bmulT(M["Binv_T"], Y), M["LSinv_T"], transpose=True),
                lambda M, X: Tc(_bmul(M["Bt"], X), M["LS_T"]))
    if kind == "m1":
        cells = _m1_cells(st, patch, reach=(1, 1))                    # cells only (the reach does not matter here)
        cell, sqrtc, n_cells = cells["cell"], cells["sqrt_count"], cells["n_cells"]

        def Vt(y):
            return (jax.ops.segment_sum(y, cell, num_segments=n_cells) / sqrtc[:, None]).reshape(-1)

        def V(u):
            return (u.reshape(n_cells, -1) / sqrtc[:, None])[cell]

        def Tc(y, Lm, transpose=False):
            u = Vt(y)
            Lu = jnp.matmul(Lm.T if transpose else Lm, u, precision=_HP)
            return y + V(Lu - u)

        def apply(M, S):
            return _bmul(M["Binv_T"], Tc(S, M["LSinv_T"]))

        def apply_T(M, Y):
            return Tc(_bmulT(M["Binv_T"], Y), M["LSinv_T"], transpose=True)

        def solve(M, X):
            return Tc(_bmul(M["Bt"], X), M["LS_T"])
        return apply, apply_T, solve
    if kind == "m2":
        strides = lifting_strides(st["n_y"], st["n_x"])
        WT = _wt(st)

        def apply(M, S):
            return _bmul(M["Binv_T"], _flat(st, lift_synthesis(_grid(st, _bmul(M["Kinv_T"], S)), strides)))

        def apply_T(M, Y):
            return _bmulT(M["Kinv_T"], _flat(st, WT(_grid(st, _bmulT(M["Binv_T"], Y)))))

        def solve(M, X):
            return _bmul(M["Kt"], _flat(st, lift_analysis(_grid(st, _bmul(M["Bt"], X)), strides)))
        return apply, apply_T, solve
    if kind == "b0":
        def apply(M, S):
            return _bmul(M["Tinv"], _flat(st, _idct2_spatial(_grid(st, _bmul(M["Kinv_T"], S)))))

        def apply_T(M, Y):
            return _bmulT(M["Kinv_T"], _flat(st, _dct2_spatial(_grid(st, _bmulT(M["Tinv"], Y)))))

        def solve(M, X):
            return _bmul(M["Kt"], _flat(st, _dct2_spatial(_grid(st, _bmul(M["Tw"], X)))))
        return apply, apply_T, solve
    raise ValueError(f"scalable metric: kind must be one of {KINDS}")


def _wt(st):
    """W^T, the transpose of the lifting synthesis (exact, by linear transposition; built in
    :func:`make_structure`)."""
    return st["_WT"]


def _m2_colouring(st):
    """The probe colouring of the lifting coefficients for R's local reach (Q's stencil, at least 1, and L^T L's;
    T is per-pixel block-diagonal on the slots, so it adds none). Once per structure."""
    def make():
        strides = lifting_strides(st["n_y"], st["n_x"])
        boxes = coefficient_boxes(st["n_y"], st["n_x"], strides)
        r = (max(1, st["reach"][0]), max(1, st["reach"][1]))
        colour, nc = greedy_colouring(boxes, r, (st["n_y"], st["n_x"]))
        return {"colour": colour, "n_colours": nc, "reach": r}
    return _st_cached(st, "m2_colouring", make)


def _m2_blocks(st, P, Binv_T, comp_Cinv_ss):
    """K: the n_b x n_b Galerkin diagonal blocks of W^T B^{-1} H_bar_ss B^{-T} W per coefficient position, the
    local part by coloured probing and the completion's rank-n_b spatial part analytically."""
    dtype = _float_dtype()
    n_pix, n_b = st["n_pix"], st["n_b"]
    strides = lifting_strides(st["n_y"], st["n_x"])
    WT = _wt(st)
    col = _m2_colouring(st)
    colour, nc = col["colour"], col["n_colours"]
    Bj = jnp.asarray(Binv_T, dtype)

    def make_probe():
        colour_j = jnp.asarray(colour)

        def probe(cb, Bj, Pj):
            c, b = cb // n_b, cb % n_b
            S = jnp.where((colour_j == c)[:, None] & (jnp.arange(n_b) == b)[None, :], 1.0, 0.0).astype(dtype)
            X = _bmul(Bj, _flat(st, lift_synthesis(_grid(st, S), strides)))
            return _flat(st, WT(_grid(st, _bmulT(Bj, _h_local(st, X, Pj)))))
        return jax.jit(jax.vmap(probe, in_axes=(0, None, None)))

    f = _st_cached(st, "m2_probe", make_probe)
    K = np.zeros((n_pix, n_b, n_b))
    n_probes = nc * n_b
    for i in range(0, n_probes, _PROBE_BATCH):
        cbs = np.arange(i, min(n_probes, i + _PROBE_BATCH))
        cbs_pad = np.concatenate([cbs, np.full(_PROBE_BATCH - len(cbs), cbs[-1])])    # one compiled shape
        out = np.asarray(f(jnp.asarray(cbs_pad), Bj, P), np.float64)
        for j, cb in enumerate(cbs):
            m = colour == cb // n_b
            K[m, :, cb % n_b] = out[j][m]
    # the completion: m[p, b', b] = mean over pixels of slot b' of the basis function (p, b)
    ones = [jnp.zeros((n_pix, n_b), dtype).at[:, bp].set(1.0) for bp in range(n_b)]
    Mm = np.stack([np.asarray(_flat(st, WT(_grid(st, _bmulT(Bj, o)))), np.float64) for o in ones], axis=1) / n_pix
    K = K + np.einsum("pai,ab,pbj->pij", Mm, np.asarray(comp_Cinv_ss, np.float64), Mm)
    Kt, Kinv_T, cond = _factor_blocks(K, "lifting-coefficient (M2 K)")
    return {"Kt": Kt, "Kinv_T": Kinv_T}, {"n_probes": int(n_probes), "n_colours": int(nc),
                                          "probe_reach": list(col["reach"]), "levels": len(strides),
                                          "K_max_block_condition": cond}


def _b0_blocks(st, P, Gpp, Cinv_ss):
    """The DCT benchmark's per-mode blocks diag(q) mu_j + beta G_bar (+ the completion in the constant mode), and
    the shear's local Jacobian with its inverse."""
    n_pix, n_b = st["n_pix"], st["n_b"]
    mu = np.asarray(gmrf_dct_eigenvalues(st["n_y"], st["n_x"]), np.float64).reshape(-1)
    Gbar = float(P["beta"]) * Gpp.mean(axis=0) if Gpp is not None else np.zeros((n_b, n_b))
    K = mu[:, None, None] * np.diag(_q_at(st, float(P["beta"])))[None] + Gbar[None]
    K = K + np.diag(np.asarray(st.get("qd", np.zeros((1, n_b))), np.float64).mean(axis=0))[None]   # approx.
    K[0] = K[0] + np.asarray(Cinv_ss) / n_pix                           # mode 0: sqrt(n_pix) x the grid mean
    Kt, Kinv_T, cond = _factor_blocks(K, "DCT-mode (B0)")
    T = np.asarray(P["T"], np.float64)
    return {"Kt": Kt, "Kinv_T": Kinv_T, "Tw": T, "Tinv": np.linalg.inv(T)}, {"K_max_block_condition": cond}


def _m1_cells(st, patch, reach=None):
    """M1's coarse cells (``patch x patch``, edge cells smaller): cell of every pixel, sqrt of the cell counts,
    which cells couple through a local operator of ``reach`` (default the structure's, at least 1), and a colouring
    of the cells such that no cell couples to two cells of one colour (one probe per colour and slot then recovers
    whole Galerkin columns). Once per structure, patch and reach."""
    r = (max(1, st["reach"][0]), max(1, st["reach"][1])) if reach is None else (int(reach[0]), int(reach[1]))

    def make():
        p = int(patch)
        if p < 1:
            raise ValueError("M1: patch must be a positive integer")
        n_y, n_x = st["n_y"], st["n_x"]
        iy, ix = np.divmod(np.arange(st["n_pix"]), n_x)
        n_cy, n_cx = -(-n_y // p), -(-n_x // p)
        n_cells = n_cy * n_cx
        cell = (iy // p) * n_cx + ix // p
        count = np.bincount(cell, minlength=n_cells).astype(float)
        cy, cx = np.divmod(np.arange(n_cells), n_cx)
        y0, y1 = cy * p, np.minimum(cy * p + p - 1, n_y - 1)
        x0, x1 = cx * p, np.minimum(cx * p + p - 1, n_x - 1)
        ry, rx = r
        # couple[i, j]: cell j's box dilated by the reach meets cell i's box
        couple = (((y0[:, None] <= y1[None, :] + ry) & (y1[:, None] >= y0[None, :] - ry))
                  & ((x0[:, None] <= x1[None, :] + rx) & (x1[:, None] >= x0[None, :] - rx)))
        cf = couple.astype(np.float32)
        conflict = (cf.T @ cf) > 0                                  # j, j' both coupled to some cell
        colour = np.full(n_cells, -1)
        for j in range(n_cells):
            used = set(colour[conflict[j] & (colour >= 0)].tolist())
            c = 0
            while c in used:
                c += 1
            colour[j] = c
        I, J = np.nonzero(couple)
        return {"cell": cell, "sqrt_count": np.sqrt(count), "n_cells": int(n_cells), "colour": colour,
                "n_colours": int(colour.max() + 1), "pairs": (I, J), "patch": p, "reach": r}
    return _st_cached(st, ("m1_cells", int(patch), r), make)


def _patch_key(patch):
    """What identifies the cells in caches and reports: the size of uniform cells, or the map."""
    return patch.key if isinstance(patch, CellMap) else int(patch)


def uniform_cells(st, patch):
    """The :class:`CellMap` of ``patch x patch`` cells, the same for every map: M1's ordinary cells."""
    iy, ix = np.divmod(np.arange(st["n_pix"]), st["n_x"])
    cell = (iy // int(patch)) * -(-st["n_x"] // int(patch)) + ix // int(patch)
    return CellMap(cell[:, None] * st["n_b"] + np.arange(st["n_b"])[None])


class CellMap:
    """M1's coarse cells when they differ between maps or in size (2026-12-24): give it as ``patch``. ``unknown`` ``(n_pix, n_b)``: the coarse unknown that
    each pixel's slot (map) belongs to, numbered from 0; the slots of one unknown share one value of the coarse correction. A pixel that is alone in its
    unknown is resolved exactly. Uniform ``p x p`` cells are the special case ``unknown = cell * n_b + slot``."""

    def __init__(self, unknown):
        self.unknown = np.asarray(unknown, np.int64)
        self.n = int(self.unknown.max()) + 1
        self.count = np.bincount(self.unknown.ravel(), minlength=self.n).astype(float)
        if self.unknown.ndim != 2 or self.unknown.min() < 0 or np.any(self.count == 0):
            raise ValueError("CellMap: unknown (n_pix, n_b) must number the coarse unknowns 0 .. n - 1 without gaps")
        self.key = hashlib.sha256(self.unknown.tobytes()).hexdigest()[:16]

    def __hash__(self):
        return hash(self.key)

    def __eq__(self, other):
        return isinstance(other, CellMap) and other.key == self.key

    def restrict(self, y):
        """V^T y: ``(n_pix, n_b)`` to ``(n,)``, with V's columns orthonormal."""
        return jax.ops.segment_sum(y.reshape(-1), jnp.asarray(self.unknown.ravel()), num_segments=self.n) / jnp.asarray(np.sqrt(self.count), y.dtype)

    def prolong(self, u):
        return (u / jnp.asarray(np.sqrt(self.count), u.dtype))[jnp.asarray(self.unknown)]


def _cell_map_blocks(st, P, Binv_T, comp_Cinv_ss, cells):
    """:func:`_m1_blocks` for a :class:`CellMap`: the same coarse matrix S_c = V^T R V, for any V. The data part is the Gram matrix of the stored pixel response;
    the continuity part is a product of sparse matrices in float64; the completion has rank n_b."""
    import scipy.sparse as sp
    from scipy.linalg import lapack
    dtype, t0 = _float_dtype(), time.perf_counter()
    n_pix, n_b, n_f, n_c = st["n_pix"], st["n_b"], st["n_f"], cells.n
    Bt, T = np.asarray(Binv_T, np.float64), np.asarray(P["T"], np.float64)
    T = T if T.ndim == 4 else T[None]                                  # one or several states: S_c is the average over them
    flat = np.arange(n_pix * n_b).reshape(n_pix, n_b)
    blocks = lambda K: sp.csr_matrix((K.ravel(), (np.repeat(flat, n_b, 1).ravel(), np.tile(flat, (1, n_b)).ravel())), shape=(n_pix * n_b,) * 2)
    V = sp.csr_matrix((1.0 / np.sqrt(cells.count[cells.unknown.ravel()]), (flat.ravel(), cells.unknown.ravel())), shape=(n_pix * n_b, n_c))
    # the continuity prior's precision: a grid Laplacian per slot, and the slots' own curvature
    n_y, n_x = st["n_y"], st["n_x"]
    difference = lambda n: sp.csr_matrix(np.eye(n - 1, n, 1) - np.eye(n - 1, n)) if n > 1 else sp.csr_matrix((1, 1))
    line = lambda n: difference(n).T @ difference(n)
    lap = sp.kron(line(n_y), sp.eye(n_x)) + sp.kron(sp.eye(n_y), line(n_x))
    q = np.asarray(_q_at(st, float(P["beta"])), np.float64) * np.ones(n_b)
    Q = sp.kron(lap, np.diag(q)) + sp.csr_matrix((np.broadcast_to(np.asarray(st["qd"], np.float64), (n_pix, n_b)).ravel(), (flat.ravel(), flat.ravel())))
    S = np.zeros((n_c, n_c))
    for Tk in T:
        C = blocks(np.einsum("pij,pjk->pik", Tk, Bt)) @ V
        S += np.asarray((C.T @ Q @ C).todense()) / len(T)
    if st["pixel_phot"] is not None:
        resp = _pixel_response(st)
        g = np.asarray(P["g"], np.float64)
        phi = [jnp.asarray(np.einsum("pfi,pib->pfb", gk, np.einsum("pij,pjk->pik", Tk, Bt)), dtype) for gk, Tk in zip(g if g.ndim == 4 else g[None], T)]
        unknown, root = jnp.asarray(cells.unknown), jnp.asarray(np.sqrt(cells.count), dtype)

        def make():
            def gram(Rf, phi_f):
                Y = sum(jax.ops.segment_sum(Rf.T * phi_f[:, b][:, None], unknown[:, b], num_segments=n_c) for b in range(n_b)) / root[:, None]
                return jnp.matmul(Y, Y.T, precision=_HP)
            return jax.jit(gram)
        gram = _st_cached(st, ("cell_map_gram", cells.key), make)
        SG = np.zeros((n_c, n_c))
        for fb in range(n_f):
            rows = resp["rows"][fb]
            if rows.size:
                for phi_k in phi:
                    SG += np.asarray(gram(resp["R"][rows], phi_k[:, fb, :]), np.float64) / len(phi)
        S = S + float(P["beta"]) * SG
    # the completion acts on every slot's mean over pixels
    mean = sp.csr_matrix((np.full(n_pix * n_b, 1.0 / n_pix), (np.tile(np.arange(n_b), n_pix), flat.ravel())), shape=(n_b, n_pix * n_b))
    Mm = np.asarray((mean @ blocks(Bt) @ V).todense())
    S = S + Mm.T @ np.asarray(comp_Cinv_ss, np.float64) @ Mm
    S = 0.5 * (S + S.T)
    Lc, info = lapack.dpotrf(S, lower=1, clean=1)
    if info != 0:
        raise SMCStop(f"scalable metric: the coarse matrix of the cell map is not positive definite (Cholesky failed at column {info}): investigate, no repair")
    rcond, info2 = lapack.dpocon(np.tril(Lc), float(np.abs(S).sum(axis=0).max()), uplo="L")
    if info2 != 0 or not (np.isfinite(rcond) and rcond > _RANK_TOL):
        raise SMCStop(f"scalable metric: the coarse matrix of the cell map is not numerically positive definite (reciprocal condition estimate {rcond:.3g}): "
                      "investigate, no repair")
    LS_T = np.ascontiguousarray(np.tril(Lc).T)
    LSinv_T, info3 = lapack.dtrtri(LS_T, lower=0)
    if info3 != 0:
        raise SMCStop("scalable metric: the coarse factor of the cell map is singular: investigate, no repair")
    return ({"LS_T": LS_T, "LSinv_T": np.triu(LSinv_T)},
            {"patch": "cell map", "n_coarse": int(n_c), "single_pixels": int(np.sum(cells.count == 1)), "coarse_condition": float(1.0 / rcond),
             "coarse_MB_float32": float(2 * n_c * n_c * 4 / 2 ** 20), "coarse_seconds": {"total": time.perf_counter() - t0}})


def _pixel_response(st):
    """The image response of every model pixel, once per structure (parameter-independent): ``R`` ``(n_data,
    n_pix)`` (on the device) with R[:, p] = apply_L of a unit flux in pixel p in every band, and the data rows of each
    band (band f's outputs depend only on input channel f, so a unit image in all bands gives every band's column;
    a band's rows are where a unit image in that band alone responds). n_pix applications of L."""
    def make():
        dtype = _float_dtype()
        n_pix, n_f = st["n_pix"], st["n_f"]

        def one(p):
            return st["apply_L"](_grid(st, jnp.zeros((n_pix, n_f), dtype).at[p].set(1.0)))

        f = jax.jit(jax.vmap(one))
        cols = []
        for i in range(0, n_pix, _PROBE_BATCH):
            idx = np.arange(i, min(n_pix, i + _PROBE_BATCH))
            idx_pad = np.concatenate([idx, np.full(_PROBE_BATCH - len(idx), idx[-1])])
            cols.append(f(jnp.asarray(idx_pad))[:len(idx)])
        R = jnp.concatenate(cols, axis=0).T
        rows = []
        for fb in range(n_f):
            ones = jnp.zeros((n_pix, n_f), dtype).at[:, fb].set(1.0)
            rows.append(np.flatnonzero(np.asarray(st["apply_L"](_grid(st, ones))) != 0))
        return {"R": R, "rows": rows}
    return _st_cached(st, "pixel_response", make)


def _h_q(st, V, P):
    """The prior part of H0 in w on the slots: T^T (Q + diag qd) T (reach 1 pixel); Q at the temperature
    ``P["beta"]`` (its tempered part)."""
    q = _q_at(st, P["beta"], jnp, V.dtype)
    t = jnp.einsum("pij,pj->pi", P["T"], V, precision=_HP)
    return jnp.einsum("pji,pj->pi", P["T"], q * _flat(st, _laplacian(_grid(st, t)))
                      + jnp.asarray(st["qd"], V.dtype) * t, precision=_HP)


def _m1_blocks(st, P, Binv_T, comp_Cinv_ss, patch):
    """M1's coarse matrix S_c = V^T R V (R = B^{-1} H_bar_ss B^{-T}), assembled exactly in three parts:
    - the data part beta V^T B^{-1} T^T g^T L^T L g T B^{-T} V as a Gram matrix, sum_f Y_f^T Y_f, with
      Y_f = R_f Phi_f from the stored pixel response (:func:`_pixel_response`): Phi_f's column (cell, slot) is the
      photometry tangent of that coarse basis vector, nonzero on the cell's pixels only (a segment sum);
    - the continuity part by coloured probes of T^T Q T (reach 1 pixel: few colours);
    - the completion's rank-n_b part analytically.
    Then its Cholesky factor (dense, float64, no jitter): positive definiteness from the factorization and LAPACK's
    condition estimate (dpocon; the module's rule: reciprocal condition > _RANK_TOL), no eigendecomposition."""
    from scipy.linalg import lapack
    if isinstance(patch, CellMap):
        return _cell_map_blocks(st, P, Binv_T, comp_Cinv_ss, patch)
    dtype = _float_dtype()
    n_pix, n_b, n_f = st["n_pix"], st["n_b"], st["n_f"]
    t_ = {}
    cells = _m1_cells(st, patch, reach=(1, 1))
    cell, sqrtc, n_cells, colour = cells["cell"], cells["sqrt_count"], cells["n_cells"], cells["colour"]
    nc = cells["n_colours"]
    n_c = n_cells * n_b
    Bj = jnp.asarray(Binv_T, dtype)

    def Vt(y):
        return jax.ops.segment_sum(y, cell, num_segments=n_cells) / sqrtc[:, None]

    # the continuity part: coloured probes (reach 1)
    t0 = time.perf_counter()

    def make_probe():
        colour_j = jnp.asarray(colour)

        def probe(cb, Bj, Pj):
            c, b = cb // n_b, cb % n_b
            u = jnp.where((colour_j == c)[:, None] & (jnp.arange(n_b) == b)[None, :], 1.0, 0.0).astype(dtype)
            y = (u / sqrtc[:, None])[cell]
            return Vt(_bmulT(Bj, _h_q(st, _bmul(Bj, y), Pj)))
        return jax.jit(jax.vmap(probe, in_axes=(0, None, None)))

    f = _st_cached(st, ("m1_probe_q", int(patch)), make_probe)
    S4 = np.zeros((n_cells, n_b, n_cells, n_b))
    I, J = cells["pairs"]
    n_probes = nc * n_b
    PT = {"T": P["T"], "beta": P["beta"]}          # beta: a tempered continuity part (_q_at)
    for i in range(0, n_probes, _PROBE_BATCH):
        cbs = np.arange(i, min(n_probes, i + _PROBE_BATCH))
        cbs_pad = np.concatenate([cbs, np.full(_PROBE_BATCH - len(cbs), cbs[-1])])
        out = np.asarray(f(jnp.asarray(cbs_pad), Bj, PT), np.float64)
        for j, cb in enumerate(cbs):
            sel = colour[J] == cb // n_b
            S4[I[sel], :, J[sel], cb % n_b] = out[j][I[sel]]
    S = S4.reshape(n_c, n_c)
    t_["continuity_probes"] = time.perf_counter() - t0
    # the data part: Gram matrices from the stored pixel response
    if st["pixel_phot"] is not None:
        t0 = time.perf_counter()
        t_["pixel_response_built_now"] = "pixel_response" not in st["_cache"]
        resp = _pixel_response(st)
        Psi = jnp.einsum("pij,pjk->pik", P["T"], Bj, precision=_HP)             # T_p B_p^{-T}
        phi = jnp.einsum("pfi,pib->pfb", P["g"], Psi, precision=_HP)            # (n_pix, n_f, n_b)
        sq = jnp.asarray(sqrtc, dtype)

        def gram_fn():
            def g(Rf, phi_f):
                Y = jax.ops.segment_sum(Rf.T[:, :, None] * phi_f[:, None, :], cell, num_segments=n_cells)
                Y = (Y / sq[:, None, None]).transpose(1, 0, 2).reshape(Rf.shape[0], -1)   # (n_df, n_c)
                return jnp.matmul(Y.T, Y, precision=_HP)
            return jax.jit(g)

        gram = _st_cached(st, ("m1_gram", int(patch)), gram_fn)   # the closure holds this patch's cells
        SG = jnp.zeros((n_c, n_c), dtype)
        for fb in range(n_f):
            rows = resp["rows"][fb]
            if rows.size:
                SG = SG + gram(resp["R"][rows], phi[:, fb, :])
        S = S + float(P["beta"]) * np.asarray(SG, np.float64)
        t_["data_gram"] = time.perf_counter() - t0
    # the completion: mean over pixels of slot a of B^{-T} V e_(cell, b)
    Mm = np.stack([np.asarray(Vt(_bmulT(Bj, jnp.zeros((n_pix, n_b), dtype).at[:, a].set(1.0))), np.float64)
                   for a in range(n_b)]) / n_pix                     # (n_b, n_cells, n_b)
    S = S + np.einsum("aib,ac,cjd->ibjd", Mm, np.asarray(comp_Cinv_ss, np.float64), Mm).reshape(n_c, n_c)
    S = 0.5 * (S + S.T)
    t0 = time.perf_counter()
    Lc, info = lapack.dpotrf(S, lower=1, clean=1)
    if info != 0:
        raise SMCStop(f"scalable metric: M1 coarse matrix is not positive definite (Cholesky failed at column "
                      f"{info}): investigate, no repair")
    Lc = np.tril(Lc)
    anorm = float(np.abs(S).sum(axis=0).max())
    try:                                                    # scipy's f2py wrapper: rcond, info = dpocon(a, anorm, uplo)
        rcond, info2 = lapack.dpocon(Lc, anorm, uplo="L")
    except TypeError:
        rcond, info2 = lapack.dpocon(Lc, anorm, lower=1)
    if info2 != 0 or not (np.isfinite(rcond) and rcond > _RANK_TOL):
        raise SMCStop(f"scalable metric: M1 coarse matrix is not numerically positive definite (reciprocal "
                      f"condition estimate {rcond:.3g}): investigate, no repair")
    LS_T = np.ascontiguousarray(Lc.T)
    LSinv_T, info3 = lapack.dtrtri(LS_T, lower=0)
    if info3 != 0:
        raise SMCStop("scalable metric: M1 coarse factor is singular: investigate, no repair")
    LSinv_T = np.triu(LSinv_T)
    t_["factor"] = time.perf_counter() - t0
    return ({"LS_T": LS_T, "LSinv_T": LSinv_T},
            {"n_probes": int(n_probes), "n_colours": int(nc), "probe_reach": [1, 1],
             "data_part": "gram (stored pixel response)" if st["pixel_phot"] is not None else None,
             "patch": cells["patch"], "n_cells": n_cells, "n_coarse": int(n_c),
             "coarse_condition": float(1.0 / rcond), "coarse_condition_kind": "1-norm estimate (LAPACK dpocon)",
             "coarse_MB_float32": float(2 * n_c * n_c * 4 / 2 ** 20), "coarse_seconds": t_})


# ---------------------------------------------------------------------------
# the collective correction and the full operator
# ---------------------------------------------------------------------------

def collective_correction(apply_fT, Dc, Ca):
    """U_c from the base factor's transpose ``apply_fT(y) -> A_f^T y`` (d-vectors), the collective rows ``Dc``
    ``(k, d)`` and their target covariance ``Ca`` ``(k, k)``: ``(V_c (d, k), G_c, G_c^{-1})`` (float64) with
    A_f^T D_c^T = V_c R_k^T (reduced QR) and G_c = R_k^{-1} chol(C_a), so that D_c A_f U_c (A_f U_c)^T D_c^T = C_a
    exactly."""
    Y = np.stack([np.asarray(apply_fT(Dc[j]), np.float64) for j in range(len(Dc))], axis=1)
    Vc, Rr = np.linalg.qr(Y)
    Rk = Rr.T
    La = np.linalg.cholesky(0.5 * (Ca + Ca.T))
    G = np.linalg.solve(Rk, La)
    return Vc, G, np.linalg.inv(G)


def _orth_collective(Dc):
    """S: an orthonormal basis of span D_c^T (d, k), float64."""
    S, _ = np.linalg.qr(np.asarray(Dc, np.float64).T)
    return S


def collective_decoupling(st, kind, patch, Mj, Pj, Dc, max_error=None):
    """The decoupling Lambda = I + dU S^T after the factor A = A_f U_c (design § Toy geometry results and proposed
    collective decoupling; second review of the toy results, 2026-11-18): it replaces the candidate's regression of
    the contrasts on the collective coordinates, U_c = P_C A Y (Y^T Y)^{-1} with Y = A^T S, by the dense metric's,
    U_d = -C D^{-1} E^T (D = C^T H0 C, E = S^T H0 C), and keeps the collective marginal and the conditional contrast
    covariance. U_d's k columns come from preconditioned conjugate gradients on span C, in lockstep, started at U_c,
    preconditioned by the candidate's conditional contrast covariance F F^T, F = P_C A (I - Pi) (Pi the projector
    onto span Y), with H0 applied matrix-free. Inexact solves change only the metric's quality, never its exactness
    (Lambda has an explicit inverse for any dU in span C).

    Accuracy is measured in the review's units: the regression error in conditional standard deviations weighted by
    the collective covariance, mu = ||D^{1/2} (U - U_d) C_aS^{1/2}||_F, estimated from the residuals R as
    sqrt(tr(C_aS R^T M R)) with the preconditioner M ~ D^{-1} (``mu_estimate``; the candidate's own regression error
    is the estimate at the start). Stopping: ``max_error`` (mu) when given; otherwise the float32 floor: the estimate
    at float32 round-off relative to its start, or no new minimum for ceil(sqrt(kappa_ritz)) iterations (CG's error
    falls ~e^-2 per sqrt(kappa) iterations, so no progress over that span is stagnation; kappa_ritz: the
    preconditioned operator's condition from the CG coefficients, run-derived), or the dimension of span C. The best
    iterate is kept. The float32 floor is the default rule (user, 2026-11-18).
    Returns ``(S, dU, report)`` (float64)."""
    dtype = _float_dtype()
    d = st["ndim"]
    S = _orth_collective(Dc)
    k = S.shape[1]
    Sj = jnp.asarray(S, dtype)
    ops_fn = make_structured_ops(st, kind, patch)
    vm = _st_cached(st, ("decouple_ops", kind, _patch_key(patch)), lambda: {
        "A": jax.jit(lambda X, M_: jax.vmap(ops_fn(M_)["apply"], in_axes=1, out_axes=1)(X)),
        "AT": jax.jit(lambda X, M_: jax.vmap(ops_fn(M_)["apply_T"], in_axes=1, out_axes=1)(X)),
        "H0": jax.jit(lambda X, P_: jax.vmap(lambda x: _h_full(st, x, P_, completion=False),
                                             in_axes=1, out_axes=1)(X))})

    def PC(X):
        return X - Sj @ (Sj.T @ X)

    Y = vm["AT"](Sj, Mj)                                               # A^T S (d, k)
    Qp, _ = jnp.linalg.qr(Y)
    CaS = np.asarray(Y.T @ Y, np.float64)                              # the collective covariance in the basis S
    U_c = PC(vm["A"](jnp.asarray(np.asarray(Y, np.float64) @ np.linalg.inv(CaS), dtype), Mj))

    def Dop(X):
        return PC(vm["H0"](PC(X), Pj))

    def Mop(X):
        Z = vm["AT"](PC(X), Mj)
        Z = Z - Qp @ (Qp.T @ Z)
        return PC(vm["A"](Z, Mj))

    def mu_est(R, Z):
        G = np.asarray(R.T @ Z, np.float64)
        return float(np.sqrt(max(np.trace(CaS @ (0.5 * (G + G.T))), 0.0)))

    B = -PC(vm["H0"](Sj, Pj))                                          # right-hand sides -P_C H0 s_j (s_j itself unprojected)
    best_U, rep = _block_pcg(Dop, Mop, B, U_c, lambda R, Z: mu_est(R, Z), d - k, max_error)
    dU = np.asarray(PC(best_U - U_c), np.float64)
    dU = dU - S @ (S.T @ dU)                                          # exactly in span C (float64)
    return S, dU, rep


def _block_pcg(Dop, Mop, B, U0, mu_est, m, max_error=None):
    """Preconditioned conjugate gradients for the k columns of Dop(U) = B in lockstep, started at ``U0`` (d, k),
    preconditioner ``Mop``, accuracy indicator ``mu_est(R, Z)`` (the review's mu, from the residuals R and the
    preconditioned residuals Z), at most ``m`` iterations. The stopping rule of :func:`collective_decoupling`.

    Guarded per column (design todo/nrpt_m3.md § 5, review 2026-12-17; before: a column with an exactly zero
    residual gave 0/0 = NaN, which made mu NaN, so no later iterate counted as an improvement and the solve
    silently returned U0 for every column): a column whose residual is exactly zero (r^T z = 0) is converged and
    takes no further updates, with no division evaluated for it; the Ritz condition uses each column's coefficients
    while it was active. A non-positive or non-finite search curvature p^T Dop(p) on an active column restarts once
    from the residual recomputed at the current iterate; if it persists, the solve stops (``breakdown_columns``).
    The best iterate's residual is recomputed exactly before acceptance; a non-finite indicator or one above the
    start rejects the solve and returns ``U0`` (``accepted`` False).
    Returns ``(U, report)``."""
    U = U0
    R = B - Dop(U)
    Z = Mop(R)
    P = Z
    rz = jnp.sum(R * Z, axis=0)
    k = int(B.shape[1])
    active = np.asarray(jnp.any(R != 0, axis=0) & (rz != 0))
    initially_converged = np.flatnonzero(~active).tolist()
    mu0 = mu_est(R, Z)
    best, best_U, since, it = mu0, U, 0, 0
    alphas, betas = [], []
    n_act = np.zeros(k, int)                                          # iterations each column was active
    kappa_ritz = 1.0
    hist = [mu0]
    restarted, breakdown = False, []
    while it < m:
        if max_error is not None and best <= max_error:
            break
        if not active.any():
            break
        act = jnp.asarray(active)
        Q = Dop(P)
        pq = jnp.sum(P * Q, axis=0)
        pq_h = np.asarray(pq, np.float64)
        bad = active & ~(np.isfinite(pq_h) & (pq_h > 0))
        if bad.any():
            if not restarted:                                         # once: the projected residual, recomputed
                restarted = True
                R = B - Dop(U)
                Z = Mop(R)
                P = Z
                rz = jnp.sum(R * Z, axis=0)
                active = active & np.asarray(jnp.any(R != 0, axis=0) & (rz != 0))
                continue
            breakdown = np.flatnonzero(bad).tolist()
            break
        a = jnp.where(act, rz / jnp.where(act, pq, 1.0), 0.0)
        U = U + a[None, :] * P
        R = R - a[None, :] * Q
        Z = Mop(R)
        rz_new = jnp.sum(R * Z, axis=0)
        live = act & (rz != 0)
        bta = jnp.where(live, rz_new / jnp.where(live, rz, 1.0), 0.0)
        P = Z + bta[None, :] * P
        rz = rz_new
        it += 1
        alphas.append(np.where(active, np.asarray(a, np.float64), np.nan))
        betas.append(np.where(active, np.asarray(bta, np.float64), np.nan))
        n_act[active] += 1
        active = active & np.asarray(rz_new != 0)                     # exactly converged columns stop here
        mu = mu_est(R, Z)
        hist.append(mu)
        if mu < best:
            best, best_U, since = mu, U, 0
        else:
            since += 1
        # the preconditioned operator's condition from the CG coefficients (Lanczos tridiagonal, per column,
        # over the iterations the column was active)
        A_ = np.stack(alphas)
        B_ = np.stack(betas)
        ks = []
        for j in range(k):
            n_ = int(n_act[j])
            if n_ == 0:
                continue
            aj, bj = A_[:n_, j], B_[:n_, j]
            diag = 1.0 / aj + np.concatenate([[0.0], bj[:-1] / aj[:-1]])
            off = np.sqrt(np.maximum(bj[:-1], 0.0)) / aj[:-1]
            Tm = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1) if n_ > 1 else np.diag(diag)
            if not np.all(np.isfinite(Tm)):
                continue
            ev = np.linalg.eigvalsh(Tm)
            if ev[0] > 0:
                ks.append(ev[-1] / ev[0])
        kappa_ritz = max(ks) if ks else kappa_ritz
        if max_error is None and (since >= int(np.ceil(np.sqrt(kappa_ritz)))
                                  or best <= float(np.finfo(np.float32).eps) * mu0):
            break
    # acceptance: the chosen iterate's residual, recomputed (not the recursively updated one)
    R_b = B - Dop(best_U)
    mu_final = mu_est(R_b, Mop(R_b))
    accepted = bool(np.isfinite(mu_final) and mu_final <= mu0)
    if not accepted:
        best_U = U0
    rep = {"iterations": int(it), "mu_candidate_estimate": mu0, "mu_estimate": float(best),
           "mu_final": float(mu_final), "accepted": accepted, "kappa_ritz": float(kappa_ritz),
           "rule": "max_error" if max_error is not None else "float32 floor", "max_error": max_error,
           "mu_history": [float(x) for x in hist], "initially_converged_columns": initially_converged,
           "restarted": restarted, "breakdown_columns": breakdown}
    return best_U, rep


def make_structured_ops(st, kind, patch=2):
    """``ops(M)`` -> ``{"apply", "apply_T", "solve", "row"}`` on d-vectors for the metric pytree ``M`` of
    :func:`build_structured_metric` (pass as ``ops_fn`` to :func:`spased.dev.physical_kernel.make_affine_kernel`;
    ``patch``: M1's cell size, as at the build)."""
    pix_apply, pix_T, pix_solve = _pix_ops(st, kind, patch)
    d = st["ndim"]

    def ops(M):
        Ms, Vc, G, Gi = M["Ms"], M["Vc"], M["Gc"], M["Gc_inv"]
        Sb, dU = M["Sb"], M["dU"]

        def Lam(x, sign=1.0):
            """The collective decoupling Lambda = I + dU Sb^T (inverse: the minus sign; Sb^T dU = 0)."""
            return x + sign * jnp.matmul(dU, jnp.matmul(Sb.T, x, precision=_HP), precision=_HP)

        def LamT(y):
            return y + jnp.matmul(Sb, jnp.matmul(dU.T, y, precision=_HP), precision=_HP)

        def U(z, Gm):
            y = jnp.matmul(Vc.T, z, precision=_HP)
            return z + jnp.matmul(Vc, jnp.matmul(Gm, y, precision=_HP) - y, precision=_HP)

        def Af(z):
            Z, zs = _split(st, z)
            return _merge(st, pix_apply(M, Z) + jnp.einsum("pbs,s->pb", Ms, zs, precision=_HP), zs)

        def AfT(y):
            Y, ys = _split(st, y)
            return _merge(st, pix_T(M, Y), ys + jnp.einsum("pbs,pb->s", Ms, Y, precision=_HP))

        def Afinv(x):
            X, xs = _split(st, x)
            return _merge(st, pix_solve(M, X - jnp.einsum("pbs,s->pb", Ms, xs, precision=_HP)), xs)

        def apply_T(y):
            return U(AfT(LamT(y)), G.T)

        return {"apply": lambda z: Lam(Af(U(z, G))), "apply_T": apply_T,
                "solve": lambda x: U(Afinv(Lam(x, -1.0)), Gi),
                "row": lambda i: apply_T(jnp.zeros(d, Vc.dtype).at[i].set(1.0))}
    return ops


def _base_ops(st, kind, M, patch=2):
    """A_f's three operations (U_c not applied) on d-vectors, for the build."""
    full = make_structured_ops(st, kind, patch)
    k = len(st["shared_idx"]) + st["n_b"]
    z = jnp.zeros((st["ndim"], k), M["Ms"].dtype)
    Mb = dict(M, Vc=z, Gc=jnp.eye(k, dtype=M["Ms"].dtype), Gc_inv=jnp.eye(k, dtype=M["Ms"].dtype), Sb=z, dU=z)
    return full(Mb)


def build_structured_metric(space, theta, weights, beta, kind="m1", return_parts=False, seed=0, patch=2,
                            decouple=True, decouple_max_error=None, moments=None, map_batch=_MAP_BATCH,
                            strength=None, states=None):
    """The scalable metric of a stage from weighted samples ``theta`` ``(n, ndim)`` (physical) with ``weights``
    ``(n,)`` at temperature ``beta``, for a space whose ``metric_parts["structure"]`` is a :func:`make_structure`.
    Returns ``((M, c, zeros(1)), info)`` like :func:`spased.dev.physical_kernel.build_affine_metric` (M a pytree of
    float32 arrays for :func:`make_structured_ops`), plus the stage's operator parts with ``return_parts`` (for the
    diagnostics: H0 / H_bar applies at this stage). ``patch`` (M1 only): the cell size, 2 = the finest
    aggregation; larger only when the dense coarse factor (2 n_c^2 floats) does not fit (a cost setting).
    ``decouple``: the collective decoupling (:func:`collective_decoupling`; ``decouple_max_error`` its stopping rule,
    None = the float32 floor, the default confirmed by the user 2026-11-18). ``moments``: ``(c, C_a)`` in place of the population
    (``theta`` and ``weights`` are then ignored): everything else depends only on them, so a stage's metric can be
    rebuilt from its replay record. ``map_batch``: states per call when mapping the population into w (memory
    only). ``strength``: the shear strength s (None: the full shear; with ``moments`` the stage's stored s): the
    third element of the returned tuple is then s (float32), the kernel's strength argument. No jitter: a block that
    is not numerically positive definite raises :class:`SMCStop`.
    ``states`` ``(K, ndim)``, sampled variables w (M1 only, 2026-12-24): the curvature is averaged over these states instead of taken at the centre c.
    The best fixed metric is the inverse of the expected curvature (Titsias 2023), and the curvature at the mean can be far below it: a pixel's mean log
    mass is fainter than its typical state."""
    if states is not None and kind != "m1":
        raise ValueError("build_structured_metric: states= needs kind 'm1'")
    if states is not None and not isinstance(patch, CellMap):
        patch = uniform_cells((space.get("metric_parts") or {}).get("structure"), patch)
    if kind not in KINDS:
        raise ValueError(f"scalable metric: kind must be one of {KINDS}")
    st = (space.get("metric_parts") or {}).get("structure")
    if st is None:
        raise ValueError("scalable metric: the space has no metric_parts['structure'] (make_structure)")
    dtype = _float_dtype()
    t_all = time.perf_counter()
    times = {}
    t0 = time.perf_counter()
    if moments is None:
        W = np.asarray(weights, np.float64).reshape(-1)
        W = W / W.sum()
        c, Ca = _population_moments(space, st, theta, W, map_batch, strength)
    else:
        c, Ca = np.asarray(moments[0], np.float64).reshape(-1), np.asarray(moments[1], np.float64)
    ev = np.linalg.eigvalsh(Ca)
    if not (np.all(np.isfinite(ev)) and ev.min() > _RANK_TOL * ev.max()):
        raise SMCStop(f"scalable metric: population covariance of the collective coordinates is not numerically "
                      f"positive definite (eigenvalues {ev.tolist()}; weights' effective sample size "
                      f"{'n/a' if moments is not None else f'{1.0 / float(np.sum(W ** 2)):.3g} of {len(W)}'}): "
                      f"investigate (ancestry / duplicates)")
    Cinv = np.linalg.inv(Ca)
    n_s = st["n_s"]
    Cinv_ss = Cinv[n_s:, n_s:]
    times["population"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    c_j = jnp.asarray(c, dtype)
    s_j = None if strength is None else jnp.asarray(strength, dtype)
    theta_c = (c_j if space["shear"] is None and space.get("log") is None else
               pk._cached(space, "to_theta_s", lambda: jax.jit(lambda w, s_: pk.to_theta(space, w, s_)))(c_j, s_j))
    if states is None:
        jac, loc = _local_jacobians(space, st, theta_c, c_j, np.random.default_rng(seed), strength)
    else:
        at = [jnp.asarray(w, dtype) for w in np.atleast_2d(states)]
        sets = [_local_jacobians(space, st, pk.to_theta(space, w) if s_j is None else pk.to_theta(space, w, s_j), w, np.random.default_rng(seed), strength) for w in at]
        jac, loc = {k: np.stack([j[k] for j, _ in sets]) for k in sets[0][0]}, dict(sets[0][1], curvature_states=len(at))
    times["jacobians"] = time.perf_counter() - t0
    P = dict(jac, beta=float(beta), Cinv=Cinv)
    # per-pixel blocks of H_bar in w
    t0 = time.perf_counter()
    prior = np.zeros((st["n_pix"], st["n_b"], st["n_b"]))
    prior[:, np.arange(st["n_b"]), np.arange(st["n_b"])] = (st["degree"][:, None] * _q_at(st, float(beta))[None, :]
                                                            + np.asarray(st["qd"], np.float64))
    Gpp, Hpp = None, Cinv_ss[None] / st["n_pix"] ** 2
    several = P["T"] if P["T"].ndim == 4 else P["T"][None]
    for k, T in enumerate(several):                                    # one state, or the average over several
        Ht = prior
        if st["pixel_phot"] is not None:
            g = P["g"][k] if P["T"].ndim == 4 else P["g"]
            Gpp = np.einsum("pf,pfi,pfj->pij", _response_diag(st), g, g)
            Ht = Ht + float(beta) * Gpp
        Hpp = Hpp + np.einsum("pki,pkl,plj->pij", T, Ht, T) / len(several)
    times["pixel_blocks"] = time.perf_counter() - t0
    Pj = {k: jnp.asarray(v, dtype) for k, v in P.items()}          # one pytree layout per structure (cached jits)
    M = {}
    rep_k = {}
    t0 = time.perf_counter()
    if kind in ("m1", "m2"):
        Bt, Binv_T, cond_b = _factor_blocks(Hpp, "per-pixel")
        M.update(Bt=Bt, Binv_T=Binv_T)
        Mk, rep_k = (_m2_blocks(st, Pj, Binv_T, Cinv_ss) if kind == "m2" else
                     _m1_blocks(st, Pj, Binv_T, Cinv_ss, patch))
        rep_k["B_max_block_condition"] = cond_b
    else:
        Mk, rep_k = _b0_blocks(st, P, None if Gpp is None else Gpp, Cinv_ss)
    M.update(Mk)
    times["spatial_factor"] = time.perf_counter() - t0
    # the shared coupling M_s = -A_pix A_pix^T E^T
    t0 = time.perf_counter()
    Mj = {k: jnp.asarray(v, dtype) for k, v in M.items()}
    pix_apply, pix_T, _ = _pix_ops(st, kind, patch)
    hfull = _st_cached(st, ("h_full", True), lambda: jax.jit(lambda x, P_: _h_full(st, x, P_, completion=True)))
    Ms = np.zeros((st["n_pix"], st["n_b"], n_s))
    for s in range(n_s):
        e = jnp.zeros(st["ndim"], dtype).at[int(st["shared_idx"][s])].set(1.0)
        Et = _split(st, hfull(e, Pj))[0]
        Ms[:, :, s] = -np.asarray(pix_apply(Mj, pix_T(Mj, Et)), np.float64)
    M["Ms"] = Ms
    Mj["Ms"] = jnp.asarray(Ms, dtype)
    times["shared_coupling"] = time.perf_counter() - t0
    # the collective correction
    t0 = time.perf_counter()
    AfT = _st_cached(st, ("base_T", kind, _patch_key(patch)),
                     lambda: jax.jit(lambda y, M_: _base_ops(st, kind, M_, patch)["apply_T"](y)))
    Dc = _collective_rows(st)
    Vc, G, Gi = collective_correction(lambda y: AfT(jnp.asarray(y, dtype), Mj), Dc, Ca)
    M.update(Vc=Vc, Gc=G, Gc_inv=Gi)
    times["collective"] = time.perf_counter() - t0
    # the collective decoupling (the contrasts' regression on the collective coordinates)
    t0 = time.perf_counter()
    rep_dec = None
    S_ = _orth_collective(Dc)
    if decouple:
        Mfull = dict(Mj, Vc=jnp.asarray(Vc, dtype), Gc=jnp.asarray(G, dtype), Gc_inv=jnp.asarray(Gi, dtype),
                     Sb=jnp.zeros(S_.shape, dtype), dU=jnp.zeros(S_.shape, dtype))
        S_, dU, rep_dec = collective_decoupling(st, kind, patch, Mfull, Pj, Dc, max_error=decouple_max_error)
    else:
        dU = np.zeros_like(S_)
    M.update(Sb=S_, dU=dU)
    times["decoupling"] = time.perf_counter() - t0
    Mout = {k: jnp.asarray(np.asarray(v, np.float64), jnp.float32) for k, v in M.items()}
    times["total"] = time.perf_counter() - t_all
    info = {"kind": f"structured {kind}", "fallback": None, "version": SCALABLE_VERSION, "beta": float(beta),
            "collective_eigenvalues": ev.tolist(), "collective_condition": float(ev.max() / ev.min()),
            "build_seconds": times, "decoupling": rep_dec, "Ca": Ca.tolist(), "patch": _patch_key(patch), **loc, **rep_k}
    if st["pixel_phot"] is not None:
        wp = (space.get("metric_parts") or {}).get("weighted_predictions")
        if wp is not None:
            a = np.asarray(wp(theta_c), np.float64)
            b = np.asarray(st["apply_L"](_grid(st, st["pixel_phot"](theta_c))), np.float64)
            info["response_mismatch_noise_units"] = float(np.max(np.abs(a - b))) if a.shape == b.shape else None
    third = jnp.zeros(1, jnp.float32) if strength is None else jnp.asarray(strength, jnp.float32)
    out = ((Mout, jnp.asarray(c, jnp.float32), third), info)
    if return_parts:
        h0 = _st_cached(st, ("h_full", False), lambda: jax.jit(lambda x, P_: _h_full(st, x, P_, completion=False)))
        return out + ({"P": Pj, "Ca": Ca, "Dc": Dc, "theta_c": theta_c, "Hpp": Hpp,
                       "h0": lambda x: h0(x, Pj), "hbar": lambda x: hfull(x, Pj)},)
    return out


# ---------------------------------------------------------------------------
# diagnostics (geometry pre-checks; design validation 2-3)
# ---------------------------------------------------------------------------

def materialize(op, d, dtype=None):
    """The dense matrix of a linear d-vector operation (small tests and the toy only)."""
    dtype = dtype or _float_dtype()
    return np.asarray(jax.vmap(op)(jnp.eye(d, dtype=dtype)), np.float64).T


def collective_check(ops_M, Dc):
    """D_c A A^T D_c^T from k applications of A^T (compare with C_a)."""
    Y = np.stack([np.asarray(ops_M["apply_T"](jnp.asarray(r, _float_dtype())), np.float64) for r in Dc], axis=1)
    return Y.T @ Y


def contrast_operator(st, ops_M, h0, Dc):
    """The contrast-geometry operator F^T D F (design, validation 3b) with F = P_C A (I - Pi): Pi the projector
    onto span(A^T S), P_C = I - S S^T, D = C^T H0 C (``h0``: H0 without the completion). Its non-zero eigenvalues
    are 1 for a metric whose conditional contrast covariance equals the dense metric's (D^{-1}); the k zero modes
    are range(Pi). Returns ``(apply(z), Qp (d, k))`` for a Lanczos driver (start in the complement of Qp)."""
    dtype = _float_dtype()
    S, _ = np.linalg.qr(Dc.T)
    Y = np.stack([np.asarray(ops_M["apply_T"](jnp.asarray(S[:, j], dtype)), np.float64)
                  for j in range(S.shape[1])], axis=1)
    Qp, _ = np.linalg.qr(Y)
    Sj, Qj = jnp.asarray(S, dtype), jnp.asarray(Qp, dtype)

    def PC(x):
        return x - Sj @ (Sj.T @ x)

    def op(z):
        z = z - Qj @ (Qj.T @ z)
        y = ops_M["apply_T"](PC(h0(PC(ops_M["apply"](z)))))
        return y - Qj @ (Qj.T @ y)
    return op, Qp


def contrast_spectrum_dense(A, H0, Dc):
    """Dense version of :func:`contrast_operator` (float64): the d - k eigenvalues of F^T D F on the complement of
    span(A^T S)."""
    S, _ = np.linalg.qr(Dc.T)
    d, k = A.shape[0], S.shape[1]
    PC = np.eye(d) - S @ S.T
    Qp, _ = np.linalg.qr(A.T @ S)
    Qfull, _ = np.linalg.qr(np.concatenate([Qp, np.eye(d)], axis=1))
    Qc = Qfull[:, k:d]
    Op = Qc.T @ A.T @ PC @ H0 @ PC @ A @ Qc
    return np.linalg.eigvalsh(0.5 * (Op + Op.T))
