"""
patch_light.py -- sample the summed light of small patches instead of their mean log mass (development, 2026-12-23).

The data fix sums of light: over the galaxy and over every PSF-sized patch. In log mass a constant sum is a curved surface, so the step of a
fixed metric is limited by its curvature at every state, on the 18 x 18 mock by a factor of five. Here the log10 mass map m becomes

    y_p = m_p + G(patch of p),    G = log10 < 10^(m_p - m_patch + c_p) >_patch,

with m_patch the patch's mean log mass and c_p the log10 noise-weighted flux of pixel p per unit mass, from its other parameters (the colours of
the luminosity shear, ``physical_kernel.scene_shear``). The patch mean of y is then the log of the patch's mean light, on which the data act
linearly. G does not change when a constant is added to the patch's m: hence m = y - G(y), and the Jacobian determinant is exactly 1. Priors
and posterior are unchanged.
"""
import contextlib

import numpy as np
import jax
import jax.numpy as jnp

from . import fast_emulator as fe
from . import physical_kernel as pk
from ..models import photometry_emulator as pe

__all__ = ["patch_light", "with_shift", "shifted_ops", "one_lookup", "in_driver"]


@contextlib.contextmanager
def one_lookup():
    """The colours and the likelihood need the emulator at the same ages, metallicities and dust, with other amplitudes. Inside this context (one
    evaluation of the density, while it is traced) each table is looked up once and its elements' fluxes scaled by the amplitudes."""
    seen, table_flux, scene_flux = {}, pe._term_flux, fe._flux

    def once(flux, x_first):
        def f(dev, axes, *a):
            x, A = a[x_first], a[x_first + 1]
            if not len(axes):
                return flux(dev, axes, *a)
            if id(dev["scale"]) not in seen:
                if A.shape[1] == 1:
                    seen[id(dev["scale"])] = flux(dev, axes, x, jnp.ones_like(A), *a[x_first + 2:])
                else:                                                                        # e.g. one amplitude per age bin
                    columns = [x[:, k] for k in range(len(axes))] if hasattr(x, "ndim") else list(x)
                    seen[id(dev["scale"])] = fe.element_flux(dev, axes, columns, A.shape[0])
            got = seen[id(dev["scale"])]
            return A * got if got.ndim == 2 else jnp.einsum("cj,cjb->cb", A, got, precision=jax.lax.Precision.HIGHEST)
        return f
    pe._term_flux, fe._flux = once(table_flux, 0), once(scene_flux, 0)
    try:
        yield
    finally:
        pe._term_flux, fe._flux = table_flux, scene_flux


def patch_light(space, observations, model, sps, patch):
    """``{"idx", "g", "cell", "scope"}`` for ``make_lean_kernel(shift=...)``: square patches of ``patch`` model pixels; None for a model without
    a log10 amplitude map. Every amplitude map gets its own sums. ``g(w, on)``: 0 for the entries with ``on`` = 0."""
    shear = pk.scene_shear(observations, model, sps)
    if shear is None:
        return None
    n_y, n_x = model.layout.grid_shape
    n_pix, n_maps = n_y * n_x, len(shear["names"])
    y, x = np.divmod(np.arange(n_pix), n_x)
    one = (y // patch) * (-(-n_x // patch)) + x // patch
    n_cells = int(one.max()) + 1
    cells = np.concatenate([one + k * n_cells for k in range(n_maps)])
    cell, idx, x_d, count = jnp.asarray(cells, jnp.int32), jnp.asarray(shear["idx"], jnp.int32), np.asarray(shear["x_d"]), np.bincount(cells)
    mean = lambda v: jax.ops.segment_sum(v, cell, len(count)) / jnp.asarray(count, v.dtype)

    def g(w, on):
        colour = shear["g"](pk.to_theta(space, w).at[idx].set(jnp.asarray(x_d, w.dtype))) - jnp.asarray(x_d, w.dtype)
        l = w[idx] - mean(w[idx])[cell] + colour
        top = jax.ops.segment_max(jax.lax.stop_gradient(l), cell, len(count))                 # keeps the powers of ten in range
        return on * (top + jnp.log10(mean(10.0 ** (l - top[cell]))))[cell]
    return {"idx": np.asarray(shear["idx"]), "g": g, "cell": cells, "scope": one_lookup}


def with_shift(space, shift, ops_fn, M, centre):
    """The metric ``M`` of w (one metric, ``ops_fn``'s pytree) with what :func:`shifted_ops` needs to make it one of y: which patches are shifted,
    and dG / dw at the centre (per patch a weighted sum over its own pixels, plus the shared values).

    A patch is shifted when every one of its pixels has its mean more than sqrt(2 ln N) of the metric's own sd from both bounds, N the number of
    pixels: about the largest excursion among N Gaussian values. Near the prior no patch passes, and the coordinate is log mass again."""
    st = space["metric_parts"]["structure"]
    c, idx, cell = jnp.asarray(centre), jnp.asarray(shift["idx"], jnp.int32), shift["cell"]
    entries, shared = jnp.asarray(st["pix_idx"], jnp.int32), np.asarray(st["shared_idx"], int)
    n_pix, count = entries.shape[0], np.bincount(cell)
    rows = jax.jit(jax.vmap(ops_fn(M)["row"]))
    sd = np.concatenate([np.asarray(jnp.sqrt(jnp.sum(rows(idx[i:i + 256]) ** 2, axis=1))) for i in range(0, len(idx), 256)])
    room = np.minimum(np.asarray(c - space["lo_w"])[shift["idx"]], np.asarray(space["hi_w"] - c)[shift["idx"]])
    on = (np.bincount(cell, weights=room < np.sqrt(2.0 * np.log(n_pix)) * sd) == 0)[cell]
    on = jnp.asarray(on, c.dtype)
    f = lambda w: shift["g"](w, on)
    vjp = jax.vjp(f, c)[1]
    h = jnp.stack([vjp(jnp.asarray(np.where(np.arange(len(cell)) // n_pix == k, 1.0 / count[cell], 0.0), c.dtype))[0][entries]
                   for k in range(len(cell) // n_pix)])
    by_shared = [jax.jvp(f, (c,), (jnp.zeros_like(c).at[int(s)].set(1.0),))[1] for s in shared]
    return dict(M, shift_on=on, shift_h=h, shift_shared=jnp.stack(by_shared, 1) if by_shared else jnp.zeros((len(cell), 0), c.dtype))


def shifted_ops(space, shift, ops_fn):
    """The operations of a metric from :func:`with_shift`: ``A_y = (dy / dw at the centre) A_w``."""
    st = space["metric_parts"]["structure"]
    idx, entries, shared = jnp.asarray(shift["idx"], jnp.int32), jnp.asarray(st["pix_idx"], jnp.int32), np.asarray(st["shared_idx"], int)
    n_pix, n_cells = entries.shape[0], int(shift["cell"].max()) + 1
    n_maps, cells = len(shift["cell"]) // n_pix, jnp.asarray(shift["cell"].reshape(-1, n_pix), jnp.int32)
    sums = lambda v: sum(jax.ops.segment_sum(v[k], cells[k], n_cells) for k in range(n_maps))

    def ops(M):
        o, h, on = ops_fn(M), M["shift_h"], M["shift_on"]

        def fwd(v):
            dG = sums(jnp.sum(h * v[entries][None], axis=2))
            return v.at[idx].add(on * dG[cells].reshape(-1) + M["shift_shared"] @ v[shared])

        def back(u):
            per_cell = sums((on * u[idx]).reshape(n_maps, n_pix))
            return u.at[entries].add(jnp.sum(h * per_cell[cells][:, :, None], axis=0)).at[shared].add(M["shift_shared"].T @ u[idx])
        return {"apply": lambda z: fwd(o["apply"](z)), "apply_T": lambda u: o["apply_T"](back(u)),
                "row": lambda i: o["apply_T"](back(jnp.zeros(space["ndim"], h.dtype).at[i].set(1.0)))}
    return ops


@contextlib.contextmanager
def in_driver(observations, model, patch=3, shifted=True):
    """Run ``spased.dev.nrpt_physical`` with the lean kernel and, with ``shifted``, the patch-light coordinates. Swaps are in theta, so every
    temperature can have its own coordinates; which patches are shifted is decided when a temperature's metric is built.

        with patch_light.in_driver(observations, model):
            st = nrpt_physical.run_nrpt(target, settings, ...)
    """
    from . import nrpt_physical as nr
    from .lean_kernel import make_lean_kernel
    from .scalable_metric import make_structured_ops
    build, compiled = nr._Metrics._build, nr._compiled

    def shift_of(space):
        if not shifted:
            return None
        return pk._cached(space, ("patch_light", int(patch)), lambda: patch_light(space, observations, model, model.components, int(patch)))

    def _build(self, fn, beta, src):
        (M, c, third), info, moments = build(self, fn, beta, src)
        shift = shift_of(self.space)
        if shift is not None:
            M = with_shift(self.space, shift, make_structured_ops(self.space["metric_parts"]["structure"], self.s.kind, int(self.s.patch)), M, c)
        return (M, c, third), info, moments

    def _compiled(target, s, space):
        def make():
            shift, ops_fn = shift_of(space), make_structured_ops(space["metric_parts"]["structure"], s.kind, int(s.patch))
            kern = make_lean_kernel(space, ops_fn if shift is None else shifted_ops(space, shift, ops_fn), s.divergence_threshold,
                                    None if s.max_collisions is None else int(s.max_collisions), shift)
            return (lambda keys, th, eps, L, L_cap, beta, M, c, unused: kern(keys, th, eps, L, L_cap, beta, M)), jax.jit(jax.vmap(target["V_theta"]))
        if not s.fill:
            raise ValueError("patch_light.in_driver: the lean kernel fills lanes; use NRPTSettings(fill=True)")
        return pk._cached(space, ("lean", int(patch), bool(shifted), s.kind, int(s.patch), s.max_collisions, s.divergence_threshold), make)
    nr._Metrics._build, nr._compiled = _build, _compiled
    try:
        yield
    finally:
        nr._Metrics._build, nr._compiled = build, compiled
