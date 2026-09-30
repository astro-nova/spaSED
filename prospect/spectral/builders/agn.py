"""AGN template tables (Fe II, SKIRTOR torus) from user-downloaded files.

Neither template set is redistributed with the package; point the builders at
local copies.

Fe II
    Any two-column ASCII template (rest wavelength [AA], F_lambda), e.g. the
    UV template of Vestergaard & Wilkes (2001) or the optical I Zw 1 template
    of Boroson & Green (1992) / Veron-Cetty et al. (2004).  Obtain them from
    the authors or their public releases and check the terms of use.
SKIRTOR
    The public SED library of Stalevski et al. (2012, 2016)
    (https://sites.google.com/site/skirtorus/sed-library).  Files are named
    ``t{tau}_p{p}_q{q}_oa{oa}_R{R}_Mcl{Mcl}_i{incl}_sed.dat``; the first column
    is lambda [um], the others lambda F_lambda of different components.
    **Check the header of your files** and pass ``column`` for the torus dust
    emission (we model the disk separately, so the direct and scattered disk
    light must be excluded).
"""

import os

import numpy as np

from .. import data
from ..dust_emission import _nu_weights

__all__ = ["build_feii_template", "build_skirtor_table", "broaden_loglam"]

_C_KMS = 2.99792458e5


def broaden_loglam(wave, lnu, fwhm_kms, dv_kms=20.0):
    """Gaussian velocity broadening of ``lnu(wave)``; returns it on the same ``wave``."""
    if fwhm_kms <= 0:
        return lnu.copy()
    lw = np.arange(np.log(wave[0]), np.log(wave[-1]), dv_kms / _C_KMS)
    f = np.interp(lw, np.log(wave), lnu)
    sig = fwhm_kms / 2.3548 / dv_kms
    half = int(np.ceil(5 * sig))
    k = np.exp(-0.5 * (np.arange(-half, half + 1) / sig)**2)
    g = np.convolve(f, k / k.sum(), mode="same")
    return np.interp(np.log(wave), lw, g)


def build_feii_template(path, name, fwhm_nodes=(1000, 1500, 2000, 3000, 4000, 6000,
                                                 8000, 12000),
                        intrinsic_fwhm=900.0, reference="", overwrite=False):
    """Fe II template broadened to ``fwhm_nodes`` -> ``$SPASED_DATA/agn/<name>.npz``.

    ``intrinsic_fwhm`` [km/s] is the width already in the template (I Zw 1:
    ~900 km/s); each node is broadened by sqrt(FWHM^2 - intrinsic^2).  Rows
    are L_nu shapes normalised to unit integral over nu.
    """
    out = data.table_path("agn", name)
    if os.path.exists(out) and not overwrite:
        raise FileExistsError(out)
    wave, flam = np.loadtxt(path, usecols=(0, 1), unpack=True)
    order = np.argsort(wave)
    wave, flam = wave[order], np.clip(flam[order], 0.0, None)
    lnu = flam * wave**2                                    # L_nu ~ F_lambda lambda^2
    w_nu = _nu_weights(wave)
    rows = []
    for fw in fwhm_nodes:
        extra = np.sqrt(max(fw**2 - intrinsic_fwhm**2, 0.0))
        r = broaden_loglam(wave, lnu, extra)
        rows.append(r / np.sum(r * w_nu))
    arrays = dict(axis_names=np.array(["fwhm"]), fwhm=np.asarray(fwhm_nodes, float),
                  wave=wave, values=np.array(rows))
    data.save_table(out, arrays, {"schema": {"name": "nd_template", "version": 1},
                                  "source": {"code": "builders.agn.build_feii_template",
                                             "file": os.path.basename(path)},
                                  "reference": reference, "intrinsic_fwhm": intrinsic_fwhm,
                                  "units": "L_nu shape, unit integral over nu"})
    return out


def build_skirtor_table(src_dir, name="skirtor", tau=(3, 5, 7, 9, 11),
                        incl=(0, 10, 20, 30, 40, 50, 60, 70, 80, 90), p=1, q=1, oa=40,
                        R=20, Mcl=0.97, column=4, overwrite=False):
    """SKIRTOR torus SEDs on (tau_9.7, inclination) -> ``$SPASED_DATA/agn/<name>.npz``.

    The other geometry parameters are fixed (defaults: p = q = 1, opening
    angle 40 deg, R_out/R_in = 20, M_cl = 0.97, the defaults CIGALE's
    ``skirtor2016`` module uses).  ``column`` selects the dust-emission
    column (0-based, after lambda at column 0); verify it against the file
    header.  Rows are L_nu shapes with unit integral over nu.  Axes: ``tau97``
    and ``incl`` (parameters ``agn_tau97``, ``agn_incl`` in ``AGNTorusTable``).
    """
    out = data.table_path("agn", name)
    if os.path.exists(out) and not overwrite:
        raise FileExistsError(out)
    rows, wave = [], None
    for t in tau:
        for i in incl:
            fn = os.path.join(src_dir, f"t{t}_p{p}_q{q}_oa{oa}_R{R}_Mcl{Mcl}_i{i}_sed.dat")
            d = np.loadtxt(fn, comments="#")
            w = d[:, 0] * 1e4                                   # um -> AA
            order = np.argsort(w)
            w, lfl = w[order], np.clip(d[order, column], 0.0, None)
            lnu = lfl * w                                       # L_nu ~ lambda F_lambda * lambda
            if wave is None:
                wave = w
            elif not np.allclose(w, wave):
                lnu = np.interp(wave, w, lnu)
            rows.append(lnu / np.sum(lnu * _nu_weights(wave)))
    values = np.array(rows).reshape(len(tau), len(incl), -1)
    arrays = dict(axis_names=np.array(["tau97", "incl"]), tau97=np.asarray(tau, float),
                  incl=np.asarray(incl, float), wave=wave, values=values)
    data.save_table(out, arrays, {"schema": {"name": "nd_template", "version": 1},
                                  "source": {"code": "builders.agn.build_skirtor_table",
                                             "dir": os.path.abspath(src_dir)},
                                  "reference": "Stalevski et al. 2012, 2016 (SKIRTOR)",
                                  "fixed": {"p": p, "q": q, "oa": oa, "R": R, "Mcl": Mcl},
                                  "column": column,
                                  "units": "L_nu shape, unit integral over nu"})
    return out
