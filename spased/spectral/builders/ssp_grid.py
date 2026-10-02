"""SSP grid tables from any population-synthesis library (BC03, ...).

:class:`~spased.spectral.ssp.SSPStars` with ``basis="ssp"`` reads one
spectrum per (metallicity, age) node from an ``fsps_ssp_grid`` table.
FSPS writes it with :func:`spased.spectral.builders.fsps.build_fsps_ssp_grid`;
:func:`save_ssp_grid` writes the same table from arrays read from another
library, e.g. Bruzual & Charlot (2003) with a Chabrier IMF::

    from spased.spectral.builders.ssp_grid import save_ssp_grid
    path = save_ssp_grid("bc03_chab_hr", wave, Z, ages_yr, llam, m_liv + m_rem,
                         zsol=0.02, imf_type=1,
                         libraries={"ssp": "BC03", "isochrones": "Padova1994",
                                    "spectra": "STELIB/BaSeL"})
    stars = SSPStars(table="bc03_chab_hr", basis="ssp", sfh=BinnedSFH())

No library is imported here: reading the source files is left to the caller.
"""

import os
import warnings

import numpy as np
try:
    from numpy import trapezoid
except ImportError:                               # numpy < 2.0
    from numpy import trapz as trapezoid

from .. import data
from ..build_tables import _LSUN_FSPS, _HPLANCK_FSPS

__all__ = ["save_ssp_grid"]

C_AA_S = 2.99792458e18                            # speed of light, AA/s


def save_ssp_grid(name, wave, Z, ages_yr, spec, mass_surviving, *, zsol, imf_type,
                  libraries, spec_units="llam", overwrite=False, meta=None):
    """Write an ``fsps_ssp_grid`` table to ``$SPASED_DATA/fsps_ssp/<name>.npz``.

    Parameters
    ----------
    name : str
        Table name; load it with ``SSPStars(table=name, basis="ssp", ...)``.
    wave : (n_wave,)
        Rest-frame wavelength [AA], increasing.  It becomes the model's
        wavelength grid, so it must cover every filter at the fitted redshift
        (and the far-IR bands, if dust emission is fitted).
    Z : (n_Z,)
        Absolute metallicity of each SSP set (e.g. 0.02); stored as
        ``logzsol = log10(Z / zsol)``.
    ages_yr : (n_age,)
        SSP ages [yr].  Ages <= 0 (BC03 starts at age 0) are dropped, since
        the age grid is in log age.
    spec : (n_Z, n_age, n_wave)
        Spectra of 1 Msun formed: L_lambda [Lsun/AA] (``spec_units="llam"``,
        BC03's unit) or L_nu [Lsun/Hz] (``"lnu"``).
    mass_surviving : (n_Z, n_age)
        Mass in living stars plus remnants per Msun formed (FSPS's
        ``stellar_mass`` convention, and what ``SSPStars`` reports as
        ``mass_surviving``).  For BC03: ``M*_liv + M_remnants`` from the
        ``.4color`` files.
    zsol : float
        Solar metallicity of the library (BC03: 0.02).
    imf_type : int
        FSPS's IMF code, so that ``expect={"imf_type": ...}`` works across
        libraries: 0 Salpeter, 1 Chabrier, 2 Kroupa.
    libraries : dict
        Provenance, e.g. ``{"ssp": "BC03", "isochrones": "Padova1994",
        "spectra": "STELIB/BaSeL"}``; ``isochrones``/``spectra`` are shown by
        ``SSPStars.describe()``.
    meta : dict, optional
        Extra meta fields (e.g. the source file names).

    Returns
    -------
    path : str
    """
    wave = np.asarray(wave, dtype=float)
    Z = np.asarray(Z, dtype=float)
    ages = np.asarray(ages_yr, dtype=float)
    spec = np.asarray(spec, dtype=float)
    mass = np.asarray(mass_surviving, dtype=float)
    if spec_units not in ("llam", "lnu"):
        raise ValueError("spec_units must be 'llam' (Lsun/AA) or 'lnu' (Lsun/Hz)")
    if spec.shape != (len(Z), len(ages), len(wave)):
        raise ValueError(f"spec has shape {spec.shape}, expected (n_Z, n_age, n_wave) = "
                         f"{(len(Z), len(ages), len(wave))}")
    if mass.shape != (len(Z), len(ages)):
        raise ValueError(f"mass_surviving has shape {mass.shape}, expected (n_Z, n_age) = "
                         f"{(len(Z), len(ages))}")
    if np.any(np.diff(wave) <= 0):
        raise ValueError("wave must be strictly increasing")

    keep = ages > 0
    iz, ia = np.argsort(Z), np.flatnonzero(keep)[np.argsort(ages[keep])]
    Z, ages = Z[iz], ages[ia]
    spec, mass = spec[iz][:, ia], mass[iz][:, ia]
    if np.any(np.diff(Z) <= 0) or np.any(np.diff(ages) <= 0):
        raise ValueError("metallicities and positive ages must be distinct")
    if np.any(mass <= 0) or np.any(mass > 1 + 1e-6):
        raise ValueError("mass_surviving must be in (0, 1] Msun per Msun formed")

    if spec_units == "llam":
        lnu = spec * wave**2 / C_AA_S
        llam = spec
    else:
        lnu = spec
        llam = spec * C_AA_S / wave**2
    lbol = trapezoid(llam, wave, axis=-1)
    sel = wave <= 912.0
    if sel.sum() < 2:
        warnings.warn("wave does not extend below 912 AA: Q_H is set to zero")
        qh = np.zeros(lnu.shape[:-1])
    else:
        qh = (trapezoid(lnu[..., sel] / wave[sel], wave[sel], axis=-1)
              * _LSUN_FSPS / _HPLANCK_FSPS)

    arrays = dict(wave=wave, logzsol=np.log10(Z / zsol), logage=np.log10(ages),
                  lnu=lnu, mass_surviving=mass, lbol=lbol, log_qh=np.log10(qh + 1e-300))
    data.validate("fsps_ssp_grid", arrays)
    path = data.table_path("fsps_ssp", name)
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(f"{path} exists; pass overwrite=True to replace it")
    # no meta["build"]: data.resolve() finds FSPS tables by their build
    # parameters, and must never pick this one for an FSPS request
    full_meta = {"schema": {"name": "fsps_ssp_grid", "version": 1},
                 "source": {"code": "spased.spectral.builders.ssp_grid.save_ssp_grid"},
                 "libraries": dict(libraries), "imf_type": int(imf_type),
                 "zsol": float(zsol), "spec_units_in": spec_units,
                 "log_qh": "integral of L_nu/(h nu) blueward of 912 AA"}
    full_meta.update(meta or {})
    data.save_table(path, arrays, full_meta)
    return path
