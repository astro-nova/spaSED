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
"""
import contextlib

import numpy as np
import jax
import jax.numpy as jnp

from ..models import photometry_emulator as pe
from ..utils.jax_dtype import float_dtype as _float_dtype

__all__ = ["enabled", "term_flux"]

_HP = jax.lax.Precision.HIGHEST
_original = pe._term_flux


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


def _value_and_slopes(dev, axes, x):
    """Flux per element ``(n, n_j, n_band)`` and its slopes ``(n, d, n_j, n_band)`` in the axis values ``x (n, d)``."""
    n, d = x.shape
    x = x.astype(_float_dtype())
    loc = [_locate(dev["nodes"][k], a, x[:, k]) for k, a in enumerate(axes)]
    order = [k for k, a in enumerate(axes) if a["kind"] == "cubic"]          # contracted first, in y = asinh(F / scale)
    linear = [k for k, a in enumerate(axes) if a["kind"] != "cubic"]         # then these, in flux
    flat = jnp.zeros((n, 1), jnp.int32)
    for k in order + linear:                                   # the axis contracted first varies slowest
        i, width, _, _ = loc[k]
        ii = (i[:, None] + jnp.arange(width)[None, :]) * dev["strides"][k]
        flat = (flat[:, :, None] + ii[:, None, :]).reshape(n, -1)
    n_j, n_band = dev["table"].shape[-2:]
    vals = dev["table"][flat]                                  # (n, stencil, n_j, n_band)
    slopes = []
    split = lambda v, width: v.reshape(n, width, -1, n_j, n_band)
    column = lambda v: v.reshape(n, 1, 1, 1)
    for k in order:
        _, width, t, dt = loc[k]
        vals, slopes = _cubic_step(split(vals, width), [split(s, width) for s in slopes], column(t), column(dt))
    slopes = [dev["scale"] * jnp.cosh(vals) * s for s in slopes]
    vals = dev["scale"] * jnp.sinh(vals)
    for k in linear:
        _, width, t, dt = loc[k]
        t, v = column(t), split(vals, width)
        slopes = [s[:, 0] * (1 - t) + s[:, 1] * t for s in (split(s, width) for s in slopes)]
        slopes.append(column(dt) * (v[:, 1] - v[:, 0]))
        vals = v[:, 0] * (1 - t) + v[:, 1] * t
    by_axis = dict(zip(order + linear, slopes))
    return vals.reshape(n, n_j, n_band), jnp.stack([by_axis[k].reshape(n, n_j, n_band) for k in range(d)], axis=1)


def term_flux(dev, axes, x, A, chunk_elements):
    """``pe._term_flux`` with the slopes carried forward."""
    if len(axes) == 0 or isinstance(dev["table"], jax.core.Tracer):
        return _original(dev, axes, x, A, chunk_elements)

    @jax.custom_jvp
    def flux(x, A):
        return _original(dev, axes, x, A, chunk_elements)

    @flux.defjvp
    def flux_jvp(primals, tangents):
        (x, A), (dx, dA) = primals, tangents
        f, J = _value_and_slopes(dev, axes, x)
        out = jnp.einsum("cj,cjb->cb", A, f, precision=_HP)
        Jx = jnp.einsum("cj,ckjb->ckb", A, J, precision=_HP)
        return out, jnp.einsum("cj,cjb->cb", dA, f, precision=_HP) + jnp.einsum("ck,ckb->cb", dx, Jx, precision=_HP)

    return flux(x, A)


@contextlib.contextmanager
def enabled():
    """Use :func:`term_flux` for every emulator evaluated (traced) inside."""
    pe._term_flux = term_flux
    try:
        yield
    finally:
        pe._term_flux = _original
