"""
light_metric.py -- a fixed metric for HMC in summed light, from the curvature averaged over the posterior (development, 2026-12-24).

Two things limit the step in log mass with the curvature taken at the mean state (:mod:`spased.dev.scalable_metric`):

- **The curvature changes from state to state.** The data fix sums of light, a curved surface in log mass. In the coordinates of
  :mod:`spased.dev.patch_light` (the log of each small patch's summed light in place of its mean log mass) they act almost linearly.
- **The mean state is not typical.** The curvature there can be hundreds of times below the average one. The best fixed metric is the inverse of the
  average curvature (Titsias 2023), estimated here from one state per chain.

Neither helps much alone; together they allow steps several times larger (18 x 18 mocks, 2026-12-24).

``coordinate="flux"`` (2026-12-25): every pixel's own flux instead of summed light (:mod:`spased.dev.flux_coordinate`). As good or better at 18 x 18, and the only one that
helps at TNG's size, where contrasts between bright pixels limit the step. J then has a diagonal part too.

**Structure.** H = the average over the states of J^-T H_w J^-1, with H_w the Gauss-Newton curvature of the likelihood plus the priors' in the sampled
variables and J = dy / dw (unit determinant, nonzero only inside a patch). The metric is A = B^-T (1 + V (L^-T - 1) V^T): B the Cholesky factor of every
pixel's own block of H, V the coarse unknowns, L L^T = V^T B^-1 H B^-T V. Coarse unknowns: every shared parameter; a (pixel, map) of its own wherever the
data's curvature exceeds the smoothness prior's; and the mean over cells of ``cell`` pixels, per map, for the rest. A dense factor of that size is all a step
reads. There is no separate treatment of galaxy-wide levels: :mod:`spased.dev.slides` moves them.

Any fixed metric leaves the posterior exact; approximations here cost efficiency only.
"""
import numpy as np
import scipy.sparse as sp
import scipy.linalg as sl
import jax
import jax.numpy as jnp

from . import physical_kernel as pk
from . import scalable_metric as sc
from .flux_coordinate import pixel_flux
from .patch_light import patch_light

__all__ = ["build_light_metric", "light_ops"]

_HP = jax.lax.Precision.HIGHEST


def _grid_laplacian(n_y, n_x):
    step = lambda n: sp.csr_matrix(np.eye(n - 1, n, 1) - np.eye(n - 1, n)) if n > 1 else sp.csr_matrix((1, 1))
    line = lambda n: step(n).T @ step(n)
    return (sp.kron(line(n_y), sp.eye(n_x)) + sp.kron(sp.eye(n_y), line(n_x))).tocsr()


def build_light_metric(space, model, observations, theta, patch=3, cell=6, beta=1.0, max_single=None, coordinate="light", draws=None):
    """``(M, shift, report)`` from physical states ``theta`` ``(K, ndim)``, one per chain or more. ``shift``: for ``make_lean_kernel(shift=...)``; ``M``: one metric, for
    :func:`light_ops` (add a leading axis for the kernel). ``patch``: the patches of summed light, ``cell``: the coarse cells, in model pixels.
    ``coordinate`` "flux": :mod:`spased.dev.flux_coordinate` instead of summed light (``patch`` is then unused). ``draws``: many more states at this temperature,
    used only to keep in log mass every pixel that any of them brings within one standard deviation of a bound (a faint pixel's long tail towards no light). ``max_single``: at most this many (pixel, map) pairs of their own, those the data hold most tightly relative to the prior (memory: the dense factor)"""
    st = space["metric_parts"]["structure"]
    n_pix, n_b, n_s, n_f = st["n_pix"], st["n_b"], st["n_s"], st["n_f"]
    pix, shared, d = np.asarray(st["pix_idx"]), np.asarray(st["shared_idx"], int), st["ndim"]
    W = pk._map_to_w(space, np.asarray(theta, np.float64))
    K, lo, hi = len(W), np.asarray(space["lo_w"], np.float64), np.asarray(space["hi_w"], np.float64)
    if coordinate not in ("light", "flux"):
        raise ValueError("build_light_metric: coordinate 'light' (summed light of patches) or 'flux' (every pixel's flux in noise units)")
    shift = pixel_flux(space, observations, model, model.components) if coordinate == "flux" else patch_light(space, observations, model, model.components, patch)
    if shift is None:
        raise ValueError("build_light_metric: the model declares no log10 amplitude map")
    idx, group = np.asarray(shift["idx"]), np.asarray(shift["cell"])
    # a patch whose pixels come near their bounds stays in log mass (the rule of patch_light.with_shift, with the states' own spread)
    room = np.minimum(W.mean(0) - lo, hi - W.mean(0))[idx]
    near = room < np.sqrt(2 * np.log(n_pix)) * W.std(0)[idx]
    if draws is not None:
        D = pk._map_to_w(space, np.asarray(draws, np.float64))
        near |= np.minimum(D.min(0) - lo, hi - D.max(0))[idx] < D.std(0)[idx]
    on = (np.bincount(group, weights=near) == 0)[group]
    on_j, n_g = jnp.asarray(on, jnp.float32), int(group.max()) + 1
    flat = np.arange(n_pix * n_b).reshape(n_pix, n_b)                                 # (pixel, map) unknowns, then the shared ones
    N = n_pix * n_b + n_s
    where = np.full(d, -1)
    where[pix.ravel()], where[shared] = flat.ravel(), n_pix * n_b + np.arange(n_s)
    E = sp.csr_matrix((on.astype(float), (where[idx], group)), shape=(N, n_g))         # the entries that carry a patch's G
    slope_of_flux = jax.jit(shift["slope"]) if coordinate == "flux" else None
    noise = on_j * np.sqrt(beta) if coordinate == "flux" else on_j                      # the kernel's ``on``: flux in units of this temperature's noise
    slope_of_light = _light_slopes(shift, on_j, group, pix, shared, where, n_g, N)
    lap = _grid_laplacian(st["n_y"], st["n_x"])
    q = np.asarray(sc._q_at(st, float(beta)), np.float64) * np.ones(n_b)
    prior = (sp.kron(lap, np.diag(q)) + sp.diags(np.broadcast_to(np.asarray(st["qd"], np.float64), (n_pix, n_b)).ravel())).tocsr()
    width = (hi - lo)[shared]
    response = sc._pixel_response(st)
    R_T = [np.array(np.asarray(response["R"][rows], np.float64).T, order="C") if rows.size else np.zeros((n_pix, 0)) for rows in response["rows"]]      # scipy copies any other layout at every product
    per_state, data, held = [], np.zeros((n_pix, n_b)), np.zeros((n_pix, n_b))
    weight = sc._response_diag(st)
    for w in W:
        w_j = jnp.asarray(w, jnp.float32)
        jac, _ = sc._local_jacobians(space, st, pk.to_theta(space, w_j), w_j, np.random.default_rng(0))
        T = np.einsum("pjj->pj", jac["T"])                                            # d theta / d w is diagonal without a shear
        g = jac["g"] * T[:, None, :]
        data += np.einsum("pf,pfj->pj", weight, g ** 2) * beta / K
        held += (st["degree"][:, None] * q[None] + np.asarray(st["qd"], np.float64)) * T ** 2 / K
        G = slope_of_light(w_j)                                                        # dG / dw, one row per patch
        Tw = sp.diags(np.r_[T.ravel(), np.ones(n_s)])
        phot = [sp.hstack([sp.csr_matrix((g[:, f].ravel(), (np.repeat(np.arange(n_pix), n_b), flat.ravel())), shape=(n_pix, n_pix * n_b)), sp.csr_matrix(jac["h"][:, f])]).tocsr() for f in range(n_f)]
        inverse = (sp.eye(N) - E @ G).tocsr()                                          # dw / dy
        if coordinate == "flux":
            along = np.ones(N)
            along[where[idx]] = np.asarray(slope_of_flux(w_j, noise), np.float64)
            inverse = (inverse @ sp.diags(along)).tocsr()
        prior_w = Tw @ sp.block_diag([prior, sp.diags(12.0 / width ** 2) if n_s else sp.csr_matrix((0, 0))]) @ Tw          # a shared value: at least its box
        per_state.append((inverse, prior_w.tocsr(), phot))
    # every pixel's own block of the average curvature
    H = np.zeros((n_pix, n_b, n_b))
    H_s = np.zeros((n_s, n_s))
    for inverse, prior_w, phot in per_state:
        P = (inverse.T @ prior_w @ inverse).tocsr()
        for a in range(n_b):
            for b in range(n_b):
                H[:, a, b] += np.asarray(P[flat[:, a], flat[:, b]]).ravel() / K
        H_s += np.asarray(P[n_pix * n_b:, n_pix * n_b:].todense()) / K
        for f in range(n_f):
            if R_T[f].size:
                D = (phot[f] @ inverse).tocsc()                                        # (n_pix, N): the flux of every model pixel, sparse
                images = [D[:, flat[:, b]].T @ R_T[f] for b in range(n_b)]               # (n_pix, n_data) per map
                for a in range(n_b):
                    for b in range(a, n_b):
                        v = beta * np.einsum("ij,ij->i", images[a], images[b]) / K
                        H[:, a, b] += v
                        if b > a:
                            H[:, b, a] += v
                if n_s:
                    s_img = D[:, n_pix * n_b:].T @ R_T[f]
                    H_s += beta * s_img @ s_img.T / K
    Bt, Binv_T, _ = sc._factor_blocks(H, "per-pixel (light metric)")
    # coarse unknowns
    single = data > held
    if max_single is not None and single.sum() > max_single:
        ratio = np.where(single, data / held, 0.0)
        single = ratio >= np.sort(ratio.ravel())[-int(max_single)] if max_single > 0 else np.zeros_like(single)
    iy, ix = np.divmod(np.arange(n_pix), st["n_x"])
    u = ((iy // cell) * -(-st["n_x"] // cell) + ix // cell)[:, None] * n_b + np.arange(n_b)[None]
    u = np.where(single, u.max() + 1 + np.arange(single.size).reshape(single.shape), u)
    cells = sc.CellMap(np.unique(u, return_inverse=True)[1].reshape(single.shape))
    n_c = cells.n + n_s
    scale_s = 1.0 / np.sqrt(np.diag(H_s)) if n_s else np.zeros(0)
    V = sp.lil_matrix((N, n_c))
    V[flat.ravel(), cells.unknown.ravel()] = 1.0 / np.sqrt(cells.count[cells.unknown.ravel()])
    for s in range(n_s):
        V[n_pix * n_b + s, cells.n + s] = 1.0
    blocks = sp.csr_matrix((Binv_T.ravel(), (np.repeat(flat, n_b, 1).ravel(), np.tile(flat, (1, n_b)).ravel())), shape=(n_pix * n_b,) * 2)
    BV = sp.block_diag([blocks, sp.diags(scale_s) if n_s else sp.csr_matrix((0, 0))]).tocsr() @ V.tocsr()
    S = np.zeros((n_c, n_c))
    gram = jax.jit(lambda Y: jnp.matmul(Y, Y.T, precision=_HP))
    for inverse, prior_w, phot in per_state:
        C = (inverse @ BV).tocsr()
        S += np.asarray((C.T @ prior_w @ C).todense()) / K
        for f in range(n_f):
            if R_T[f].size:
                S += beta * np.asarray(gram(jnp.asarray((phot[f] @ C).T @ R_T[f], jnp.float32)), np.float64) / K
    S = 0.5 * (S + S.T)
    L = np.linalg.cholesky(S)
    Li = sl.solve_triangular(L, np.eye(n_c), lower=True).T
    f32 = lambda v: jnp.asarray(v, jnp.float32)
    M = {"Binv_T": f32(Binv_T), "Li": f32(np.triu(Li)), "scale_s": f32(scale_s), "shift_on": f32(noise)}
    report = {"coarse": n_c, "single": single.sum(0).tolist(), "shifted": float(on.mean()), "MB": n_c ** 2 * 4 / 1e6, "states": K, "cells": cells, "pix": pix, "shared": shared}
    return M, shift, report


def _light_slopes(shift, on, group, pix, shared, where, n_g, N):
    """``w -> dG / dw`` as a sparse ``(n_patch, N)`` matrix. A pixel's entries act on its own patch only: one backward pass per amplitude map gives them all.
    A shared parameter acts on every patch: one forward pass each."""
    n_pix, n_b = pix.shape
    first = np.unique(group, return_index=True)[1]                                    # one entry per patch: G is the same for all its pixels
    g = lambda w: shift["g"](w, on)
    back = jax.jit(lambda w, c: jax.vjp(g, w)[1](c)[0])
    ahead = jax.jit(lambda w, t: jax.jvp(g, (w,), (t,))[1])
    n_maps = len(group) // n_pix

    def slopes(w):
        rows, cols, vals = [], [], []
        for k in range(n_maps):
            mine = group[k * n_pix:(k + 1) * n_pix]
            c = np.zeros(len(group))
            c[first[np.unique(mine)]] = 1.0
            full = np.asarray(back(w, jnp.asarray(c, w.dtype)), np.float64)
            rows.append(np.repeat(mine, n_b)), cols.append(where[pix.ravel()]), vals.append(full[pix].ravel())
        for s in shared:
            t = np.asarray(ahead(w, jnp.zeros_like(w).at[int(s)].set(1.0)), np.float64)
            rows.append(np.arange(n_g)), cols.append(np.full(n_g, where[s])), vals.append(t[first])
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_g, N))
    return slopes


def light_ops(report):
    """``ops_fn`` of the metrics that share this report's cells, for ``make_lean_kernel``."""
    cells, pix, shared = report["cells"], jnp.asarray(report["pix"]), jnp.asarray(report["shared"])
    n, d = cells.n, report["pix"].size + len(report["shared"])

    def ops(M):
        def correct(Z, zs, transpose):
            u = jnp.concatenate([cells.restrict(Z), zs])
            new = jnp.matmul(M["Li"].T if transpose else M["Li"], u, precision=_HP)
            return Z + cells.prolong(new[:n] - u[:n]), new[n:]

        def apply(z):
            Z, zs = correct(z[pix], z[shared], False)
            return jnp.zeros(d, z.dtype).at[pix].set(jnp.einsum("pij,pj->pi", M["Binv_T"], Z, precision=_HP)).at[shared].set(M["scale_s"] * zs)

        def apply_T(y):
            Z, zs = correct(jnp.einsum("pji,pj->pi", M["Binv_T"], y[pix], precision=_HP), M["scale_s"] * y[shared], True)
            return jnp.zeros(d, y.dtype).at[pix].set(Z).at[shared].set(zs)
        return {"apply": apply, "apply_T": apply_T, "row": lambda i: apply_T(jnp.zeros(d, M["Li"].dtype).at[i].set(1.0))}
    return ops
