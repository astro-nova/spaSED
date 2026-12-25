"""
flux_coordinate.py -- sample every pixel's log mass as its flux in units of the noise (development, 2026-12-25).

With a = the noise-weighted flux of a pixel's amplitude (``patch_light`` with single pixels gives log10 a at the pixel's current colours) the coordinate is

    y = v + a,   v = ln a:

the log of the pixel's light, for pixels below the noise, and linear in flux above it, where the data act linearly. It is the
amplitude map of October (:mod:`spased.models.amplitude_map`) for the reflective kernel. Two bright neighbours trade light along a straight line in y; in log
mass the same trade is curved, and its curvature changes with the square of each pixel's flux. Changing variables from a pixel's log mass to y uses only that
pixel's other parameters and the shared ones, so the Jacobian is triangular:  dy / dm = ln(10) (1 + a).

At a temperature beta the noise is 1 / sqrt(beta) times larger, so a is sqrt(beta) times smaller: ``on`` carries this factor, one value per temperature.
A pixel whose log mass comes near its bounds stays in log mass, with reflecting walls (:func:`spased.dev.light_metric.build_light_metric` decides). Faint pixels need
the coordinate too: at fixed light their mass, age and dust trade along a curve (18 x 18, pixels above the noise only: 1.5 times more gradients per draw).
"""
import jax
import jax.numpy as jnp
import numpy as np

from .patch_light import patch_light

__all__ = ["pixel_flux"]

_LN10 = float(np.log(10.0))
_TOP = 30.0            # exp is capped there: a = 1e13 noise units is beyond any data
_NEWTON = 14           # v + exp(v) = y is convex: Newton converges from either side, to float32 rounding in under ten steps for |y| < 1e6


def _exp(v):
    return jnp.exp(jnp.minimum(v, _TOP))


@jax.custom_jvp
def _solve(y):
    """v with v + exp(v) = y."""
    v = jnp.where(y > 1.5, jnp.log(jnp.maximum(y, 1.5)), y - 0.5)
    for _ in range(_NEWTON):
        v = v - (v + _exp(v) - y) / (1.0 + _exp(v))
    return v


@_solve.defjvp
def _solve_jvp(primals, tangents):
    v = _solve(primals[0])
    return v, tangents[0] / (1.0 + _exp(v))


def pixel_flux(space, observations, model, sps):
    """What ``make_lean_kernel(shift=...)`` needs for these coordinates: ``{"idx", "g", "cell", "scope", "forward", "back", "log_det", "slope"}``; None for a model
    without a log10 amplitude map. ``on``: sqrt(beta) for the entries in flux, 0 for those left in log mass."""
    light = patch_light(space, observations, model, sps, 1)
    if light is None:
        return None
    at, g = jnp.asarray(light["idx"], jnp.int32), light["g"]

    def ln_a(w, on):
        return _LN10 * (w[at] + g(w, jnp.where(on > 0, 1.0, 0.0))) + jnp.log(jnp.where(on > 0, on, 1.0))

    def forward(w, on):
        v = ln_a(w, on)
        return w.at[at].set(jnp.where(on > 0, v + _exp(v), w[at]))

    def _v(y, on):
        return _solve(jnp.where(on > 0, y[at], 0.0))

    def back(y, on):
        return y.at[at].set(jnp.where(on > 0, (_v(y, on) - jnp.log(jnp.where(on > 0, on, 1.0))) / _LN10 - g(y, jnp.where(on > 0, 1.0, 0.0)), y[at]))

    def log_det(y, on):
        """ln |dw / dy|"""
        return -jnp.sum(jnp.where(on > 0, jnp.log(_LN10 * (1.0 + _exp(_v(y, on)))), 0.0))

    def slope(w, on):
        """dw / dy of the mass entries at fixed other parameters"""
        return jnp.where(on > 0, 1.0 / (_LN10 * (1.0 + _exp(ln_a(w, on)))), 1.0)
    return dict(light, forward=forward, back=back, log_det=log_det, slope=slope)
