import numpy as np

__all__ = ['lsun', 'pc', 'lightspeed', 'ckms',
           'jansky_mks', 'jansky_cgs',
           'to_cgs_at_10pc', 'loge',
           'kboltz', 'hplanck', 'LN_MAGGIES_10PC_OFFSET']

# Useful constants
# FSPS's solar luminosity (sps_vars.f90): the unit L_sun of every FSPS-built table
# (stars, nebular emission), so L_sun -> erg/s must use it. Prospector uses 3.846e33.
lsun = 3.839e33  # erg/s
pc = 3.085677581467192e18  # in cm
lightspeed = 2.99792458e18  # AA/s (exact; Prospector rounds to 2.998e18)
ckms = 2.99792458e5  # km/s
jansky_mks = 1e-26
jansky_cgs = 1e-23
# value to go from L_sun/AA to erg/s/cm^2/AA at 10pc
to_cgs_at_10pc = lsun / (4.0 * np.pi * (pc*10)**2)
# ln(maggies of 1 Lsun/Hz at 10 pc): ln F_nu[maggies] = ln L_nu[Lsun/Hz] + this
LN_MAGGIES_10PC_OFFSET = float(np.log(to_cgs_at_10pc / (3631 * jansky_cgs)))

# cgs physical constants
kboltz = 1.3806488e-16
hplanck = 6.62606957e-27

# change base
loge = np.log10(np.e)
