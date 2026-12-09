"""The cosmology of spaSED: astropy's WMAP9.

``COSMOLOGY`` is the one definition. Code that works at a fixed, known
redshift (initial values, plots, scripts) calls its astropy methods directly.

The forward model needs the luminosity distance and the age of the universe
at a redshift that can be a traced JAX value (a free ``zred``), which astropy
cannot evaluate. :func:`luminosity_distance_mpc` and
:func:`age_of_universe_yr` compute the same quantities for numpy or
jax.numpy, from ``COSMOLOGY``'s parameters: flat, matter + radiation (photons
and massless neutrinos) + Lambda, the model astropy evaluates for WMAP9. With
the default 201 Simpson points they agree with astropy to < 3e-7 at
0 < z <= 20.
"""

import numpy as np
from astropy.cosmology import FlatLambdaCDM, WMAP9 as COSMOLOGY

__all__ = ["COSMOLOGY", "luminosity_distance_mpc", "age_of_universe_yr"]

if not isinstance(COSMOLOGY, FlatLambdaCDM) or COSMOLOGY.has_massive_nu:
    raise ValueError("luminosity_distance_mpc / age_of_universe_yr implement flat LambdaCDM "
                     "with massless neutrinos only")

# Python floats, so that they stay weakly typed in JAX arithmetic.
_OM0 = float(COSMOLOGY.Om0)
_OR0 = float(COSMOLOGY.Ogamma0 + COSMOLOGY.Onu0)      # massless neutrinos scale as radiation
_ODE0 = float(COSMOLOGY.Ode0)                         # = 1 - Om0 - Or0 (flat)
_HUBBLE_DISTANCE_MPC = float(COSMOLOGY.hubble_distance.to("Mpc").value)
_HUBBLE_TIME_YR = float(COSMOLOGY.hubble_time.to("yr").value)


def _redshift(z, xp):
    """``z`` as an array: concrete numbers at the working float (numpy:
    float64; JAX: ``float_dtype()``), JAX arrays and tracers unchanged."""
    if xp is np:
        return np.asarray(z, dtype=float)
    import jax
    if isinstance(z, jax.Array):
        return z
    from .jax_dtype import float_dtype
    return xp.asarray(z, dtype=float_dtype())


def _simpson(y, h, xp):
    """Simpson's rule on equally spaced samples ``y`` (odd count), spacing ``h``."""
    return h / 3.0 * (y[0] + y[-1] + 4 * xp.sum(y[1:-1:2]) + 2 * xp.sum(y[2:-1:2]))


def luminosity_distance_mpc(z, xp=np, n_steps=201):
    """Luminosity distance [Mpc] at redshift ``z`` (scalar), Simpson's rule
    over ``n_steps`` points (odd)."""
    z = _redshift(z, xp)
    zg = z * xp.linspace(0.0, 1.0, n_steps, dtype=z.dtype)
    y = 1.0 / xp.sqrt(_OM0 * (1 + zg)**3 + _OR0 * (1 + zg)**4 + _ODE0)
    return (1 + z) * _HUBBLE_DISTANCE_MPC * _simpson(y, z / (n_steps - 1), xp)


def age_of_universe_yr(z, xp=np, n_steps=201):
    """Age of the universe [yr] at redshift ``z`` (scalar or array).

    ``t = t_H int_0^a da' / (a' E(a'))`` with ``a = 1/(1+z)``, integrated in
    ``s = sqrt(a')``, where the integrand ``2 s^3 / sqrt(Om s^2 + Or + Ode s^8)``
    is smooth down to the Big Bang.
    """
    z = _redshift(z, xp)
    s_max = (1.0 + z)**-0.5
    s = s_max[..., None] * xp.linspace(0.0, 1.0, n_steps, dtype=z.dtype)
    y = 2.0 * s**3 / xp.sqrt(_OM0 * s**2 + _OR0 + _ODE0 * s**8)
    integral = s_max / (n_steps - 1) / 3.0 * (
        y[..., 0] + y[..., -1] + 4 * xp.sum(y[..., 1:-1:2], axis=-1)
        + 2 * xp.sum(y[..., 2:-1:2], axis=-1))
    return _HUBBLE_TIME_YR * integral
