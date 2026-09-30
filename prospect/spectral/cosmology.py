"""Backend-agnostic (numpy / jax.numpy) flat-LCDM helpers, WMAP9 parameters.

Radiation is neglected; relative to ``astropy.cosmology.WMAP9`` the
luminosity distance and age agree to ~1e-3 at z < 10, far below the
emulator's accuracy.  Kept xp-generic so ``zred`` can be a traced JAX value.
"""

import numpy as np

__all__ = ["H0", "OM0", "luminosity_distance_mpc", "age_of_universe_yr"]

H0 = 69.32            # km/s/Mpc  (WMAP9, as astropy)
OM0 = 0.2865
C_KMS = 299792.458
_HUBBLE_TIME_YR = 977.792221 / H0 * 1e9   # 1/H0 in yr


def luminosity_distance_mpc(z, xp=np, n_steps=101):
    """Luminosity distance in Mpc (Simpson's rule, ``n_steps`` odd)."""
    z = xp.asarray(z)
    x = xp.linspace(0.0, 1.0, n_steps)
    zg = z * x
    y = 1.0 / xp.sqrt(OM0 * (1 + zg)**3 + (1 - OM0))
    w = np.ones(n_steps)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    integral = z / (n_steps - 1) / 3.0 * xp.sum(xp.asarray(w) * y)
    return (1 + z) * (C_KMS / H0) * integral


def age_of_universe_yr(z, xp=np):
    """Age of a flat matter + Lambda universe at redshift ``z``, in years."""
    ol = 1.0 - OM0
    a = xp.sqrt(ol / OM0) * (1.0 + xp.asarray(z))**(-1.5)
    return 2.0 / (3.0 * np.sqrt(ol)) * _HUBBLE_TIME_YR * xp.arcsinh(a)
