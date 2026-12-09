"""AGN template tables (Fe II, SKIRTOR torus, QSOGen) from user-downloaded files.

Fe II and SKIRTOR are not redistributed with the package; point the builders at
local copies. The QSOGen table (MIT licence) is small and shipped as
``spased/sources/agn_data/agn_qsogen_t21.npz``; :func:`build_qsogen_table` makes it
from a QSOGen checkout.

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
QSOGen
    Temple, Hewett & Banerji (2021, MNRAS 508, 737),
    https://github.com/MJTemple/qsogen (MIT). The builder reads the emission-line
    templates, the quasar extinction curve and ``config.py``'s parameters, and
    pins the constants that live in ``qsosed.py`` (checked against its source).
"""

import hashlib
import importlib.util
import inspect
import os
import runpy
import subprocess

import numpy as np

from .. import data
from ..dust_emission import _nu_weights

__all__ = ["build_feii_template", "build_skirtor_table", "broaden_loglam",
           "build_qsogen_table"]

from ...sources.constants import ckms as _C_KMS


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


# ---------------------------------------------------------------------------
# QSOGen (Temple, Hewett & Banerji 2021)
# ---------------------------------------------------------------------------

_QSOGEN_FILES = {"emission_lines": "qsosed_emlines_20210625.dat",
                 "extinction": "pl_ext_comp_03.sph",
                 "config": "config.py", "code": "qsosed.py", "licence": "LICENSE.md"}

# config.py parameters pinned in the table (all of its scalars, the unported ones
# included, so the parity test can call the unmodified Quasar_sed with them)
_QSOGEN_PARAMS = ("plslp1", "plslp2", "plstep", "plbrk1", "tbb", "plbrk3", "bbnorm",
                  "scal_emline", "scal_halpha", "scal_lya", "scal_nlr", "beslope", "benorm",
                  "lylim", "fragal", "gplind")

# Literal constants inside qsosed.py's method bodies: (value, source text that must
# appear there). The build refuses if the source no longer contains them.
_QSOGEN_LITERALS = {
    "hc_over_k": (1.43877735e8, ["np.exp(1.43877735e8 / (tbb*wav))"]),
    "z_min": (0.005, ["max(float(z), 0.005)"]),
    "dip_windows": ([[4930.0, 5030.0], [1150.0, 1200.0]],
                    ["(linwav > 4930) & (linwav < 5030) & (linval < 0.)",
                     "(linwav > 1150) & (linwav < 1200) & (linval < 0.)"]),
    "lya_edge": (1350.0, ["_scatmp[:self.wav2num(1350)]"]),
    "type_caps": ([3.0, 2.0], ["min(varlin, 3.)", "min(abs(varlin), 2.)"]),
}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def _git_state(path):
    def run(*args):
        try:
            r = subprocess.run(["git", "-C", path, *args], capture_output=True, text=True,
                               timeout=30)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout.strip() if r.returncode == 0 else None
    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return {"commit": commit, "dirty": None if status is None else bool(status)}


def build_qsogen_table(qsogen_dir, out=None, overwrite=False):
    """QSOGen templates and parameters -> ``agn_qsogen_t21.npz`` (shipped by default).

    Reads, from an unmodified QSOGen checkout: the emission-line templates
    (wavelength, median lines, reference continuum, peaky, windy, narrow), the
    quasar extinction curve ``E(lambda-V)/E(B-V)``, the ``config.py`` parameters
    (run with the checkout as working directory, as upstream expects) including the
    ``M_i(z)`` table, and the default arguments of ``Quasar_sed``'s methods
    (``inspect``). Constants written inside method bodies are pinned from
    ``_QSOGEN_LITERALS`` after checking that ``qsosed.py`` still contains them.
    Meta: commit, dirty flag, sha256 of every source file, citation and the MIT
    licence text. Needs numpy, scipy and astropy (``qsosed.py`` imports them).

    Parameters
    ----------
    qsogen_dir : str
        The QSOGen checkout.
    out : str, optional
        Output path; default ``spased/sources/agn_data/agn_qsogen_t21.npz``.

    Returns
    -------
    out : str
    """
    from ..agn import DEFAULT_QSOGEN_TABLE
    qsogen_dir = os.path.abspath(qsogen_dir)
    out = out or DEFAULT_QSOGEN_TABLE
    if not out.endswith(".npz"):
        out = out + ".npz"
    if os.path.exists(out) and not overwrite:
        raise FileExistsError(out)
    paths = {k: os.path.join(qsogen_dir, f) for k, f in _QSOGEN_FILES.items()}
    missing = [p for p in paths.values() if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"not a QSOGen checkout, missing {missing}")

    # templates and extinction curve, read as config.py reads them
    wave, median, continuum, peaky, windy, narrow = np.genfromtxt(
        paths["emission_lines"], unpack=True)
    ext_wave, ext_e = np.genfromtxt(paths["extinction"], unpack=True)
    for name, w in (("emission-line", wave), ("extinction", ext_wave)):
        if not (np.all(np.isfinite(w)) and np.all(np.diff(w) > 0)):
            raise ValueError(f"QSOGen {name} wavelengths are not finite and increasing")
    for name, a in (("median", median), ("continuum", continuum), ("peaky", peaky),
                    ("windy", windy), ("narrow", narrow), ("extinction", ext_e)):
        if not np.all(np.isfinite(a)):
            raise ValueError(f"QSOGen {name} column has non-finite values")
    if not np.all(continuum > 0):      # the EW scaling divides by it; a corrupted file check
        raise ValueError("QSOGen reference continuum is not positive everywhere")

    # config.py parameters (it loads its files relative to the working directory)
    cwd = os.getcwd()
    try:
        os.chdir(qsogen_dir)
        cfg = runpy.run_path(paths["config"])["params"]
    finally:
        os.chdir(cwd)
    params = {k: float(cfg[k]) for k in _QSOGEN_PARAMS}
    for k in ("emline_type", "M_i"):
        if cfg[k] is not None:
            raise ValueError(f"config.py sets {k} = {cfg[k]!r}; the port expects None")
    zlum, lumval = (np.asarray(a, dtype=float) for a in cfg["zlum_lumval"])
    flags = {k: cfg[k] for k in ("bcnorm", "lyForest", "gflag")}

    # method defaults and literal constants of qsosed.py
    spec = importlib.util.spec_from_file_location("_qsogen_qsosed", paths["code"])
    qsosed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qsosed)
    Q = qsosed.Quasar_sed

    def defaults(fn):
        return {k: float(v.default) for k, v in inspect.signature(fn).parameters.items()
                if v.default is not inspect.Parameter.empty}
    method_defaults = {"set_continuum": defaults(Q.set_continuum),
                       "add_blackbody": defaults(Q.add_blackbody),
                       "add_emission_lines": defaults(Q.add_emission_lines),
                       "redden_spectrum": defaults(Q.redden_spectrum)}
    with open(paths["code"]) as f:
        source = f.read()
    constants = {}
    for k, (value, texts) in _QSOGEN_LITERALS.items():
        absent = [t for t in texts if t not in source]
        if absent:
            raise ValueError(f"qsosed.py no longer contains {absent}; update "
                             f"_QSOGEN_LITERALS[{k!r}] from the new source")
        constants[k] = value
    constants.update(
        wavnrm_continuum=method_defaults["set_continuum"]["wavnrm"],
        bb_wnorm=method_defaults["add_blackbody"]["wnorm"],
        wavnrm_lines=method_defaults["add_emission_lines"]["wavnrm"],
        halpha_window=[method_defaults["add_emission_lines"]["wmin"],
                       method_defaults["add_emission_lines"]["wmax"]],
        R_V=method_defaults["redden_spectrum"]["R"])

    with open(paths["licence"]) as f:
        licence = f.read()
    arrays = dict(wave=wave, median=median, continuum=continuum, peaky=peaky, windy=windy,
                  narrow=narrow, ext_wave=ext_wave, ext_e=ext_e, zlum=zlum, lumval=lumval)
    meta = {"schema": {"name": "qsogen_t21", "version": 1},
            "source": {"code": "builders.agn.build_qsogen_table",
                       "repository": "https://github.com/MJTemple/qsogen",
                       **_git_state(qsogen_dir),
                       "sha256": {f: _sha256(p) for f, p in
                                  zip(_QSOGEN_FILES.values(), paths.values())}},
            "params": params, "upstream_flags": flags, "constants": constants,
            "method_defaults": method_defaults,
            "citation": "Temple, Hewett & Banerji 2021, MNRAS 508, 737 "
                        "(2021MNRAS.508..737T)",
            "licence": licence,
            "units": {"wave": "AA, rest frame",
                      "median, continuum, peaky, windy, narrow":
                          "F_lambda, arbitrary common normalisation (QSOGen templates)",
                      "ext_e": "E(lambda - V) / E(B - V)",
                      "lumval": "M_i (SDSS absolute i, z = 2 convention) at zlum"}}
    data.save_table(out, arrays, meta)
    return out
