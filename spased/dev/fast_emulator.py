"""
fast_emulator.py -- the photometry emulator with a cheaper gradient (development; 2026-12-22).

Same function as :func:`spased.models.photometry_emulator._term_flux`; only the derivative is computed differently. An
interpolation in d parameters reads 4^d table values per pixel and band and returns one. Reverse mode keeps every
intermediate of that contraction and walks back through it. Here the d slopes are carried forward with the value: the
slope along axis k appears only at step k, when the stencil has already shrunk to 4^(d-k-1) values, so value and slopes
together cost little more than the value, and only (d, n_band) numbers per pixel are kept for the backward pass.

It is a ``jax.custom_jvp``, so forward mode, reverse mode and second derivatives all work. Terms whose table depends on
the current shared parameters (conditional terms) keep the original path: their table must be differentiated too.

    from spased.dev import fast_emulator
    with fast_emulator.enabled():     # compile the target inside; a function compiled before keeps its old gradient
        ...

``enabled(shared=True)`` (2026-12-23): shared parameters are looked up once per scene, maps once per pixel. One function for
every image, whichever parameters are shared (read from their sizes, nothing is declared); with maps only, or with
``shared=False``, every axis is looked up per pixel. The interpolation, and so the function, stays the emulator's: the shared
cubic axes that come first are contracted once, a shared linear axis (metallicity) is cut to its two nodes and still combined
last, in flux. A shared cubic axis behind a map stays with the pixels: the limited cubic is not linear, so its order matters.
"""
import contextlib

import numpy as np
import jax
import jax.numpy as jnp

from ..models import photometry_emulator as pe
from ..utils.jax_dtype import float_dtype as _float_dtype

__all__ = ["enabled", "standard", "term_flux"]

_HP = jax.lax.Precision.HIGHEST
_original = pe._term_flux
_original_photometry = pe.PhotometryEmulator.photometry
_LOOP = True        # build the scene's table in a loop; False only to measure what that is worth (scripts/bench_fast_emulator.py)


def _locate(nodes, axis, xv):
    """Stencil start, stencil width, the position in the cell and its slope in ``xv`` (as ``pe._gather`` places them)."""
    m = nodes.shape[0]

    def coordinate(v):
        if axis["transform"] == "log":
            return jnp.log(jnp.maximum(v, 1e-30))
        if axis["transform"] == "logoff":
            return jnp.log(jnp.maximum(v + axis["offset"], 1e-30))
        return v

    if axis["kind"] == "cubic":
        pos = lambda v: jnp.clip((coordinate(v) - nodes[0]) / (nodes[1] - nodes[0]), 0.0, m - 1.0)
        i = jnp.clip(jnp.floor(pos(xv)).astype(jnp.int32), 0, m - 2)
        frac, width = (lambda v: pos(v) - i), 4
    else:
        i = jnp.clip(jnp.searchsorted(nodes, coordinate(xv), side="right") - 1, 0, m - 2)
        clip = (lambda t: t) if axis.get("extrapolate", False) else (lambda t: jnp.clip(t, 0.0, 1.0))
        frac, width = (lambda v: clip((coordinate(v) - nodes[i]) / (nodes[i + 1] - nodes[i]))), 2
    t, dt = jax.jvp(frac, (xv,), (jnp.ones_like(xv),))
    return i, width, t, dt


def _slope_and_weights(a, b):
    """``pe._limited_slope`` and its derivatives in the two secants."""
    c, aa, ab = 0.5 * (a + b), jnp.abs(a), jnp.abs(b)
    cap = 3.0 * jnp.minimum(aa, ab)
    same, free = a * b > 0, jnp.abs(c) < cap
    m = jnp.where(same, jnp.where(free, c, jnp.sign(c) * cap), 0.0)
    wa = jnp.where(same, jnp.where(free, 0.5, jnp.where(aa <= ab, 3.0, 0.0)), 0.0)
    wb = jnp.where(same, jnp.where(free, 0.5, jnp.where(aa <= ab, 0.0, 3.0)), 0.0)
    return m, wa, wb


def _cubic_step(vals, slopes, t, dt):
    """One cubic axis (axis 1 of ``vals (n, 4, rest, m)``): the value, the slopes so far and this axis' own slope."""
    y0, y1, y2, y3 = (vals[:, q] for q in range(4))
    m1, w1a, w1b = _slope_and_weights(y1 - y0, y2 - y1)
    m2, w2a, w2b = _slope_and_weights(y2 - y1, y3 - y2)
    t2, t3 = t * t, t * t * t
    h1, k1, h2, k2 = 2 * t3 - 3 * t2 + 1, t3 - 2 * t2 + t, 3 * t2 - 2 * t3, t3 - t2
    new = h1 * y1 + k1 * m1 + h2 * y2 + k2 * m2
    own = dt * (6 * (t2 - t) * (y1 - y2) + (3 * t2 - 4 * t + 1) * m1 + (3 * t2 - 2 * t) * m2)
    if not slopes:
        return new, [own]
    g = (-k1 * w1a, h1 + k1 * (w1a - w1b) - k2 * w2a, h2 + k1 * w1b + k2 * (w2a - w2b), k2 * w2b)
    return new, [g[0] * s[:, 0] + g[1] * s[:, 1] + g[2] * s[:, 2] + g[3] * s[:, 3] for s in slopes] + [own]


def _size(dev, axes, k):
    return int(dev["nodes"][k].shape[0]) + (2 if axes[k]["kind"] == "cubic" else 0)          # with the ghost nodes


def _stencil(dev, axes, ks, loc, strides, n):
    """Table rows ``(n, stencil)`` around the positions ``loc`` of the axes ``ks``, the first varying slowest."""
    flat = jnp.zeros((n, 1), jnp.int32)
    for k in ks:
        i, width, _, _ = loc[k]
        flat = (flat[:, :, None] + ((i[:, None] + jnp.arange(width)) * strides[k])[:, None, :]).reshape(n, -1)
    return flat


def _scene_table(dev, axes, lead, lin, rest, loc):
    """The table at the shared values, on the grid of the axes left to the pixels: ``(n_grid, 1 + len(lead), n_lin n_j n_band)``,
    the value (asinh) and its slopes along ``lead``."""
    n_values = int(np.prod(dev["table"].shape[-2:]))
    if not lead + lin:
        return dev["table"].reshape(-1, 1, n_values)
    flat = _stencil(dev, axes, lead + lin, loc, dev["strides"], 1)[0]
    grid = np.zeros((1,), np.int32)
    for k in rest:
        grid = (grid[:, None] + (np.arange(_size(dev, axes, k)) * dev["strides"][k])[None, :]).reshape(-1).astype(np.int32)

    def rows(g):
        vals = dev["table"][flat[:, None] + g[None, :]].reshape(1, -1, 1, n_values)          # (1, shared stencil x rows, 1, .)
        slopes, cut = [], lambda v: v.reshape(1, 4, -1, n_values)
        for k in lead:
            _, _, t, dt = loc[k]
            vals, slopes = _cubic_step(cut(vals), [cut(s) for s in slopes], t.reshape(1, 1, 1), dt.reshape(1, 1, 1))
        parts = [v.reshape(-1, g.shape[0], n_values) for v in [vals] + slopes]               # (n_lin, rows, .)
        return jnp.stack([jnp.moveaxis(v, 0, 1).reshape(g.shape[0], -1) for v in parts], axis=1)

    if not _LOOP or len(grid) < 2:
        return rows(jnp.asarray(grid))
    # In two halves, in a loop: XLA does not fuse across a loop. Without it the CPU compiler may merge this table into the
    # pixels' read and compute it again for every pixel (2026-12-23).
    half = -(-len(grid) // 2)
    a, b = jax.lax.map(rows, jnp.asarray(np.stack([grid[:half], grid[-half:]])))             # overlap by one row if odd
    return jnp.concatenate([a, b[2 * half - len(grid):]])


def _value_and_slopes(dev, axes, x, n):
    """Flux per element ``(n, n_j, n_band)`` and its slopes ``(n, d, n_j, n_band)`` in the axis values ``x``: one array per axis,
    ``(n,)`` for a map and ``(1,)`` for a shared parameter."""
    dtype = _float_dtype()
    loc = [_locate(dev["nodes"][k], a, x[k].astype(dtype)) for k, a in enumerate(axes)]
    cubic = [k for k, a in enumerate(axes) if a["kind"] == "cubic"]          # contracted first, in y = asinh(F / scale)
    linear = [k for k, a in enumerate(axes) if a["kind"] != "cubic"]         # then these, in flux
    first_map = next((q for q, k in enumerate(cubic) if x[k].shape[0] > 1), len(cubic))
    lead, lin = cubic[:first_map], [k for k in linear if x[k].shape[0] == 1]
    rest = [k for k in range(len(axes)) if k not in lead + lin]
    order, maps = cubic[first_map:], [k for k in linear if k in rest]
    table = _scene_table(dev, axes, lead, lin, rest, loc)
    (n_j, n_band), n_lin = dev["table"].shape[-2:], 2 ** len(lin)
    m = n_lin * n_j * n_band
    strides = {k: int(np.prod([_size(dev, axes, r) for r in rest[q + 1:]], dtype=int)) for q, k in enumerate(rest)}
    rows = max([x[k].shape[0] for k in rest], default=1)                     # 1: every axis shared, one lookup for the scene
    both = table[_stencil(dev, axes, order + maps, loc, strides, rows)]      # (rows, stencil, 1 + n_lead, m)
    vals, *slopes = (both[:, :, None, q] for q in range(1 + len(lead)))
    split = lambda v, width: v.reshape(rows, width, -1, m)
    column = lambda v: v.reshape(-1, 1, 1)
    for k in order:
        _, width, t, dt = loc[k]
        vals, slopes = _cubic_step(split(vals, width), [split(s, width) for s in slopes], column(t), column(dt))
    scale = jnp.broadcast_to(dev["scale"], (n_lin, n_j, n_band)).reshape(m)
    slopes = [scale * jnp.cosh(vals) * s for s in slopes]
    vals = scale * jnp.sinh(vals)
    for k in maps:
        _, width, t, dt = loc[k]
        t, v = column(t), split(vals, width)
        slopes = [s[:, 0] * (1 - t) + s[:, 1] * t for s in (split(s, width) for s in slopes)] + [column(dt) * (v[:, 1] - v[:, 0])]
        vals = v[:, 0] * (1 - t) + v[:, 1] * t
    left = n_lin
    for k in lin:
        _, _, t, dt = loc[k]
        left //= 2
        cut = lambda v: v.reshape(rows, 2, left, n_j, n_band)
        v = cut(vals)
        slopes = [s[:, 0] * (1 - t[0]) + s[:, 1] * t[0] for s in map(cut, slopes)] + [dt[0] * (v[:, 1] - v[:, 0])]
        vals = v[:, 0] * (1 - t[0]) + v[:, 1] * t[0]
    out = lambda v: jnp.broadcast_to(v.reshape(rows, n_j, n_band), (n, n_j, n_band))
    by_axis = dict(zip(lead + order + maps + lin, slopes))
    return out(vals), jnp.stack([out(by_axis[k]) for k in range(len(axes))], axis=1)


def _flux(dev, axes, x, A):
    """``sum_j A_j F_j(x)`` ``(n, n_band)`` with the slopes carried forward; ``x`` as in :func:`_value_and_slopes`."""
    combine = lambda f, A: jnp.einsum("cj,cjb->cb", A, f, precision=_HP)

    @jax.custom_jvp
    def flux(x, A):
        return combine(_value_and_slopes(dev, axes, x, A.shape[0])[0], A)

    @flux.defjvp
    def flux_jvp(primals, tangents):
        (x, A), (dx, dA) = primals, tangents
        f, J = _value_and_slopes(dev, axes, x, A.shape[0])
        Jx = jnp.einsum("cj,ckjb->ckb", A, J, precision=_HP)
        dx = jnp.stack([jnp.broadcast_to(d, A.shape[:1]) for d in dx], axis=1)
        return combine(f, A), combine(f, dA) + jnp.einsum("ck,ckb->cb", dx, Jx, precision=_HP)

    return flux(tuple(x), A)


def element_flux(dev, axes, x, n):
    """``F_j(x)`` ``(n, n_j, n_band)``, the flux of every amplitude element at amplitude 1, with the slopes carried forward: for callers that need the same
    look-up with different amplitudes (:func:`spased.dev.patch_light.one_lookup`)."""
    @jax.custom_jvp
    def values(x):
        return _value_and_slopes(dev, axes, x, n)[0]

    @values.defjvp
    def values_jvp(primals, tangents):
        f, J = _value_and_slopes(dev, axes, primals[0], n)
        dx = jnp.stack([jnp.broadcast_to(d, (n,)) for d in tangents[0]], axis=1)
        return f, jnp.einsum("ck,ckjb->cjb", dx, J, precision=_HP)
    return values(tuple(x))


def term_flux(dev, axes, x, A, chunk_elements):
    """``pe._term_flux`` with the slopes carried forward, every axis per pixel."""
    if len(axes) == 0 or isinstance(dev["table"], jax.core.Tracer):
        return _original(dev, axes, x, A, chunk_elements)
    return _flux(dev, axes, [x[:, k] for k in range(len(axes))], A)


def _photometry(self, params, n_pix, sm=None, projection=None, chunk_elements=1 << 24, tables=None):
    """``PhotometryEmulator.photometry`` that hands shared parameters on as one value instead of one per pixel."""
    if any(t.get("conditional") for t in self.terms):           # tables recomputed from the shared parameters at every call
        return _original_photometry(self, params, n_pix, sm, projection, chunk_elements, tables)
    cache, total = {}, 0.0
    for t, dev in zip(self.terms, self._device()):
        x = [jnp.asarray(params[a["name"]]).reshape(-1, a["n_per_pixel"])[:, a["component"]] for a in t["axes"]]
        A = self._amplitudes(t, params, n_pix, cache)
        total = total + (_flux(dev, t["axes"], x, A) if x else _original(dev, [], jnp.zeros((n_pix, 0)), A, chunk_elements))
    return total


@contextlib.contextmanager
def standard():
    """The emulator with every axis looked up per pixel, as before the pipeline's shared look-up (:mod:`spased.models.shared_lookup`)."""
    before, pe.PhotometryEmulator.shared_lookup = pe.PhotometryEmulator.shared_lookup, False
    try:
        yield
    finally:
        pe.PhotometryEmulator.shared_lookup = before


@contextlib.contextmanager
def enabled(shared=False):
    """Use :func:`term_flux` for every emulator evaluated (traced) inside; ``shared``: and look shared parameters up once."""
    pe._term_flux = term_flux
    if shared:
        pe.PhotometryEmulator.photometry = _photometry
    try:
        with standard():
            yield
    finally:
        pe._term_flux = _original
        pe.PhotometryEmulator.photometry = _original_photometry
