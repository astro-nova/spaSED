"""Stellar continuum as a weighted sum of precomputed FSPS spectra (no emulator).

``SSPStars`` reads the tables built by :mod:`spased.spectral.builders.fsps`
and computes, per pixel, ``L_nu = sum_{Z, a} W[pix, Z, a] S[Z, a, lambda]``:

``basis="bins"`` (``fsps_bin_basis``)
    ``S`` is FSPS's own ``sfh=3`` spectrum of unit mass formed in each fixed
    age bin, split at ``t_esc``; ``W`` = metallicity weights x bin masses from
    a :class:`~spased.spectral.sfh.BinSFH` (continuity, Dirichlet).  With
    FSPS's metallicity rule (``zinterp="reference"``) this reproduces
    Prospector's ``FastStepBasis`` up to float32 rounding (see
    ``builders.fsps.verify_bin_basis``).  Needs a fixed ``zred`` equal to the
    table's.
``basis="ssp"`` (``fsps_ssp_grid``)
    ``S`` is every FSPS SSP; ``W`` comes from a
    :class:`~spased.spectral.sfh.ParametricSFH` integrated on a fine time
    grid.  Works with a free ``zred`` (the SFH is cut at the age of the
    universe); young/old split by SSP age < ``t_esc``.

The contraction is one dense ``(n_pix, n_cols) @ (n_cols, n_wave)`` matmul
per channel: no per-pixel x per-age x wavelength array is ever formed.
"""

import functools
import os

import numpy as np

from . import data
from .base import Emitter, Parameter, ChannelInfo, Output, OPTIONAL, LN10, matmul, pixel_param, safe_log
from ..utils.cosmology import age_of_universe_yr
from .sfh import (BinnedSFH, BinSFH, ContinuityBins, ParametricSFH, _bins_ln_window_sfr, _bins_mean_age,
                  age_grid_weights, window_sfrs_linear, zred_to_agebins)

__all__ = ["SSPStars", "zinterp_weights", "mdf_weights"]


def zinterp_weights(logzsol, nodes, xp):
    """FSPS ``zcontinuous=1`` metallicity weights ``(n_pix, n_Z)``.

    Linear in flux between the two bracketing nodes in log Z; as in FSPS's
    ``ztinterp.f90`` the node index is clamped but the weight is not, so
    values outside the grid are linearly extrapolated.
    """
    g = xp.asarray(np.asarray(nodes, dtype=float))
    n = len(nodes)
    i = xp.clip(xp.searchsorted(g, logzsol, side="right") - 1, 0, n - 2)
    dz = (logzsol - g[i]) / (g[i + 1] - g[i])
    cols = xp.arange(n)
    return (xp.where(cols[None, :] == i[:, None], 1 - dz[:, None], 0.0)
            + xp.where(cols[None, :] == (i + 1)[:, None], dz[:, None], 0.0))


def mdf_weights(logzsol, sigma, nodes, xp):
    """Gaussian metallicity distribution (mean ``logzsol``, width ``sigma`` dex) on the nodes.

    A different physical model from :func:`zinterp_weights` (a spread of
    metallicities in the population), not a smoothed version of it.
    """
    g = xp.asarray(np.asarray(nodes, dtype=float))
    d = (g[None, :] - logzsol[:, None]) / sigma[:, None]
    w = xp.exp(-0.5 * d**2)
    return w / xp.maximum(xp.sum(w, axis=1, keepdims=True), 1e-30)


def _bin_average_matrix(w, R):
    """dlambda-weighted averaging matrix (n_fine, n_coarse), bins >= lambda/R (linear L_nu)."""
    w = np.asarray(w, dtype=float)
    n = len(w)
    dl = np.gradient(w) if n > 1 else np.ones(1)
    starts, i = [], 0
    while i < n:
        starts.append(i)
        j = i + 1
        while j < n and (w[j] - w[i]) < w[i] / R:
            j += 1
        i = j
    seg = np.repeat(np.arange(len(starts)), np.diff(np.append(starts, n)))
    B = np.zeros((n, len(starts)))
    B[np.arange(n), seg] = dl
    B /= B.sum(axis=0, keepdims=True)
    return B


@functools.lru_cache(maxsize=2)
def _ssp_grid(path):
    """The SSP spectra of a table, untrimmed: ``wave``, ``logzsol``, ``logage``, ``lnu`` (n_Z, n_age, n_wave)."""
    arrays, _ = data.load_table(path, schema="fsps_ssp_grid")
    return {k: np.asarray(arrays[k], float) for k in ("wave", "logzsol", "logage", "lnu")}


def _as_light(light):
    """``light`` as a sedpy ``Filter`` or a wavelength in Angstrom."""
    if isinstance(light, str):
        from sedpy.observate import FilterSet
        return FilterSet([light]).filters[0]
    if hasattr(light, "transmission"):
        return light
    if hasattr(light, "unit"):
        import astropy.units as u
        light = light.to_value(u.AA)
    if np.ndim(light) or isinstance(light, bool) or not float(light) > 0:
        raise ValueError(f"light: one wavelength (Angstrom, or an astropy length) or a filter, not {light!r}")
    return float(light)


def light_name(light):
    """A short name of a filter or wavelength, e.g. ``sdss_r0`` or ``5500A``."""
    light = _as_light(light)
    return f"{light:g}A" if isinstance(light, float) else str(light.name)


def _band_light(grid, light, stretch):
    """``(n_Z, n_age)``: L_nu of every SSP at a wavelength or averaged over a filter (photon counting, as the model's
    photometry), with the rest-frame spectra stretched by ``stretch`` (1 + z for observed-frame light)."""
    light, wave = _as_light(light), grid["wave"] * stretch
    if isinstance(light, float):
        lo = hi = light
    else:
        seen = np.asarray(light.wavelength)[np.asarray(light.transmission) > 1e-3 * np.max(light.transmission)]
        lo, hi = seen.min(), seen.max()
    if lo < wave[0] or hi > wave[-1]:
        raise ValueError(f"light {light_name(light)} lies outside the stellar spectra ({wave[0]:.4g}-{wave[-1]:.4g} A)")
    if isinstance(light, float):
        i = int(np.clip(np.searchsorted(wave, light), 1, len(wave) - 1))
        f = (light - wave[i - 1]) / (wave[i] - wave[i - 1])
        return (1 - f) * grid["lnu"][..., i - 1] + f * grid["lnu"][..., i]
    T = np.interp(wave, light.wavelength, light.transmission, left=0.0, right=0.0)
    w = T * np.gradient(wave) / wave
    if not w.sum() > 0:
        raise ValueError(f"light {light_name(light)}: the filter is narrower than the spacing of the stellar spectra")
    return grid["lnu"] @ (w / w.sum())


class SSPStars(Emitter):
    """Stellar continuum from FSPS tables, with a user-selected SFH.

    Parameters
    ----------
    table : str, optional
        Registry name (``$SPASED_DATA/fsps_bins/<table>.npz`` or
        ``fsps_ssp/<table>.npz``) or a path to a ``.npz``.  If omitted, the
        table built with ``sps_kwargs`` (and, for ``bins``, ``agebins`` /
        ``zred``) is looked up in ``$SPASED_DATA/index.json`` and, if missing
        and ``auto_build``, built with python-fsps and registered.
    sps_kwargs : dict, optional
        FSPS parameters of the table (default: Prospector-alpha, Chabrier
        ``imf_type=1``; the FSPS build fixes isochrones and spectra).
    agebins, zred : optional
        ``bins`` without ``table``: the bin edges (default
        ``zred_to_agebins(zred, sfh.nbins)``) and the redshift of the basis.
    auto_build : bool
        Build a missing table (needs python-fsps and ``$SPS_HOME``).
    basis : {"bins", "ssp"}
    sfh : BinSFH or ParametricSFH
        ``bins``: :class:`~spased.spectral.sfh.ContinuityBins` (default,
        sized to the table) or :class:`~spased.spectral.sfh.DirichletBins`.
        ``ssp``: required, e.g. ``DelayedTauSFH()``, ``ExponentialSFH()``,
        ``ConstantSFH()``, ``BurstSFH()``, ``DoublePowerLawSFH()``,
        ``LogNormalSFH()``, or ``BinnedSFH(agebins)`` for any age bins
        (fixed, from ``zred``, or a function of the parameters) without a
        per-bin table.
    zinterp : {"reference", "mdf"}
        ``reference``: FSPS's single-metallicity interpolation.  ``mdf``: a
        Gaussian metallicity distribution of width ``logzsol_sigma`` (a
        different physical model; opt-in).
    max_resolution : float, optional
        Average L_nu into bins no narrower than lambda/R (photometry only).
    wave_range : (float, float), optional
        Keep only this rest-frame range [Angstrom] of the table (applied
        before ``max_resolution``); it must contain 5500 AA. The cost of the
        dominant basis product scales with the number of wavelengths, so
        cutting what no filter sees saves time. The upper end must lie
        beyond the reddest filter's red edge divided by (1 + z) for every
        redshift considered, and the blue end should keep the Lyman limit
        and the UV. Components whose results integrate over the model grid
        (analytic energy-balance dust; ``AGNTorusTable`` / ``AGNFeII`` when
        the cut falls inside their template; ``AGNDisk`` when
        ``agn_lbol_disk`` is used) refuse a trimmed grid; the absorbed
        luminosity of ``DustAttenuation`` misses what is absorbed outside the
        range. Usually unnecessary: the scene model already fits on the
        range its filters can see (``Model(trim_wavelengths=True)``).
    t_esc_yr : float
        Birth-cloud escape time.  ``bins``: must equal the table's split.
    mass_param : {"auto", "logmass", "mass"}
        The mass parameter: ``logmass`` (log10 Msun formed), ``mass`` (Msun
        formed), or ``auto`` (whichever the configuration provides).
    expect : dict, optional
        Meta fields the table must have (e.g. ``{"imf_type": 1}``); see
        :func:`spased.spectral.data.load_table`.
    n_t : int
        Fine time-grid size for parametric SFHs.

    Channels ``stellar_young`` / ``stellar_old`` (intrinsic, linear L_nu).
    Provides ``mass_formed``, ``logzsol``, ``sfr_young``, ``L_bol_star``
    (FSPS's stellar L_bol), ``ln_L5500``, ``ln_L5500_intrinsic``,
    ``mass_surviving`` and, for ``basis="ssp"``, ``Q_H`` (log10 photons/s).
    Nebular emission: add ``NebularLines`` / ``NebularContinuum`` with the
    tables from ``builders.fsps.build_fsps_nebular_tables`` (same FSPS setup);
    they follow ``sfr_young``.
    """

    def __init__(self, table=None, basis="bins", sfh=None, zinterp="reference",
                 max_resolution=None, t_esc_yr=1e7, mass_param="auto", expect=None,
                 n_t=3000, sps_kwargs=None, agebins=None, zred=None, auto_build=True,
                 wave_range=None, name="stellar"):
        super().__init__(name=name)
        if basis not in ("bins", "ssp"):
            raise ValueError("basis must be 'bins' or 'ssp'")
        if zinterp not in ("reference", "mdf"):
            raise ValueError("zinterp must be 'reference' or 'mdf'")
        self.basis, self.zinterp, self.max_resolution = basis, zinterp, max_resolution
        kind, schema = (("fsps_bins", "fsps_bin_basis") if basis == "bins"
                        else ("fsps_ssp", "fsps_ssp_grid"))
        if table is None:
            path = self._resolve(basis, sfh, sps_kwargs, agebins, zred, t_esc_yr, auto_build)
        elif table.endswith(".npz") or os.sep in table:
            path = table
        else:
            path = data.table_path(kind, table)
        arrays, self.meta = data.load_table(path, schema=schema, expect=expect)
        self.table_path = path
        wave = np.asarray(arrays["wave"], dtype=float)
        self._nodes = np.asarray(arrays["logzsol"], dtype=float)
        n_z = len(self._nodes)

        if basis == "bins":
            self.agebins = np.asarray(arrays["agebins"], dtype=float)
            self.table_zred = float(arrays["zred"])
            t_tab = float(arrays["t_esc_yr"])
            if not np.isclose(t_tab, t_esc_yr, rtol=1e-6):
                raise ValueError(f"t_esc_yr={t_esc_yr:g} differs from the table's split "
                                 f"({t_tab:g})")
            n_b = len(self.agebins)
            self.sfh = sfh if sfh is not None else ContinuityBins(n_b)
            if not isinstance(self.sfh, BinSFH):
                raise ValueError("basis='bins' needs a BinSFH (ContinuityBins, DirichletBins); "
                                 "parametric SFHs need basis='ssp'")
            if getattr(self.sfh, "nbins", n_b) != n_b:
                raise ValueError(f"sfh has {self.sfh.nbins} bins, the table {n_b}")
            young = np.asarray(arrays["lnu_young"], dtype=float).reshape(n_z * n_b, -1)
            old = np.asarray(arrays["lnu_old"], dtype=float).reshape(n_z * n_b, -1)
            self._agebins = self.agebins
            self._dt = 10**self.agebins[:, 1] - 10**self.agebins[:, 0]
        else:
            self.table_zred = None
            self.logage = np.asarray(arrays["logage"], dtype=float)
            if not isinstance(sfh, ParametricSFH):
                raise ValueError("basis='ssp' needs a ParametricSFH (DelayedTauSFH(), "
                                 "ExponentialSFH(), ConstantSFH(), BurstSFH(), ...)")
            self.sfh = sfh
            sfh.bind(self.logage)
            self._t, _, self._H, self._W = age_grid_weights(self.logage, n_t=n_t)
            self._young_mask = (10**self.logage < t_esc_yr).astype(float)
            young = np.asarray(arrays["lnu"], dtype=float).reshape(n_z * len(self.logage), -1)
            old = None
            lq = np.asarray(arrays["log_qh"], dtype=float).reshape(-1)
            self._lq_max = float(lq.max())
            self._qh_rel = 10**(lq - self._lq_max)
        self.t_esc_yr = float(t_esc_yr)

        self.wave_range = None if wave_range is None else tuple(float(v) for v in wave_range)
        self.wave_trimmed = self.wave_range is not None
        if self.wave_range is not None:
            lo, hi = self.wave_range
            if not lo < 5500.0 < hi:
                raise ValueError("wave_range must contain 5500 AA (L5500 normalisations)")
            keep = (wave >= lo) & (wave <= hi)
            wave = wave[keep]
            young = young[:, keep]
            old = None if old is None else old[:, keep]

        if max_resolution is not None:
            B = _bin_average_matrix(wave, max_resolution)
            wave = wave @ B
            young = young @ B
            old = None if old is None else old @ B
        self._wave = wave
        self._basis_a = young.astype(np.float32)
        self._basis_b = None if old is None else old.astype(np.float32)
        if basis == "ssp":
            # The young (< t_esc) and old spectra each use only their own SSP
            # ages, so split the basis rows by age: the two products then cost
            # one full (n_pix, n_Z * n_age) @ (n_Z * n_age, n_wave) product
            # instead of two (identical result; rows are (Z, age) in C order).
            young_ages = self._young_mask > 0
            rows = self._basis_a.reshape(n_z, len(self.logage), -1)
            self._i_young = np.flatnonzero(young_ages)
            self._i_old = np.flatnonzero(~young_ages)
            self._basis_young = np.ascontiguousarray(
                rows[:, self._i_young].reshape(-1, rows.shape[-1]))
            self._basis_old = np.ascontiguousarray(
                rows[:, self._i_old].reshape(-1, rows.shape[-1]))
        self._mass_tab = np.asarray(arrays["mass_surviving"], dtype=float).reshape(-1)
        self._lbol_tab = np.asarray(arrays["lbol"], dtype=float).reshape(-1)

        self.channels = {"stellar_young": ChannelInfo("continuum", False),
                         "stellar_old": ChannelInfo("continuum", False)}
        params = {"logzsol": Parameter("logzsol", None, "log10 Z/Zsun", "stellar metallicity"),
                  "zred": Parameter("zred", self.table_zred or 0.0, "", "redshift", shared=True)}
        if zinterp == "mdf":
            params["logzsol_sigma"] = Parameter("logzsol_sigma", 0.2, "dex",
                                                "width of the metallicity distribution")
        if mass_param in ("auto", "logmass"):
            params["logmass"] = Parameter("logmass", OPTIONAL if mass_param == "auto" else None,
                                          "log10 Msun", "total stellar mass formed",
                                          amplitude="log10")
        if mass_param in ("auto", "mass"):
            params["mass"] = Parameter("mass", OPTIONAL if mass_param == "auto" else None,
                                       "Msun", "total stellar mass formed",
                                       amplitude="linear")
        for spec in self.sfh.parameters:
            params.setdefault(spec.name, spec)
        self.parameters = list(params.values())
        self.provides = ["mass_formed", "logzsol", "sfr_young", "L_bol_star", "ln_L5500",
                         "ln_L5500_intrinsic", "mass_surviving"]
        if basis == "ssp":
            self.provides.append("Q_H")

    @staticmethod
    def _resolve(basis, sfh, sps_kwargs, agebins, zred, t_esc_yr, auto_build):
        from .builders import fsps as bf
        if basis == "ssp":
            return bf.resolve_ssp_grid(sps_kwargs, auto_build)
        if zred is None:
            raise ValueError("basis='bins' needs table=, or zred= (and optionally agebins=) "
                             "to find or build the basis")
        if agebins is None:
            agebins = np.asarray(zred_to_agebins(zred, getattr(sfh, "nbins", 7)))
        return bf.resolve_bin_basis(agebins, zred, t_esc_yr, sps_kwargs, auto_build)

    def wavelength_grid(self):
        return self._wave

    def restrict_wave(self, lo, hi):
        """A copy restricted to the rest-frame range ``[lo, hi]`` [AA].

        The range is widened to contain 5000-6000 AA (the L5500
        normalisations need a contiguous grid around 5500 AA). This object is
        not changed.
        """
        import copy
        lo, hi = min(float(lo), 5000.0), max(float(hi), 6000.0)
        keep = (self._wave >= lo) & (self._wave <= hi)
        new = copy.copy(self)
        new._consts = {}
        new._wave = self._wave[keep]
        new._basis_a = self._basis_a[:, keep]
        new._basis_b = None if self._basis_b is None else self._basis_b[:, keep]
        if hasattr(self, "_basis_young"):
            new._basis_young = np.ascontiguousarray(self._basis_young[:, keep])
            new._basis_old = np.ascontiguousarray(self._basis_old[:, keep])
        new.wave_range = (lo, hi)
        new.wave_trimmed = True
        return new

    def setup(self, model):
        wave = model.wave
        if len(wave) != len(self._wave) or not np.allclose(wave, self._wave):
            raise ValueError("SSPStars must define the model grid (put it first or do not "
                             "pass wave=)")
        i = int(np.clip(np.searchsorted(self._wave, 5500.0), 1, len(self._wave) - 1))
        self._i5500 = i
        self._f5500 = float((5500.0 - self._wave[i - 1]) / (self._wave[i] - self._wave[i - 1]))

    def _mass(self, p, xp):
        if "logmass" in p:
            return xp.exp(p["logmass"] * LN10)
        if "mass" in p:
            return p["mass"]
        raise KeyError(f"{self.name}: needs 'logmass' or 'mass'")

    def _check_zred(self, p):
        z = float(np.atleast_1d(np.asarray(p["zred"]))[0])
        if abs(z - self.table_zred) > 1e-6:
            raise ValueError(f"{self.name}: zred={z:.4f} but the bin basis was built for "
                             f"zred={self.table_zred:.4f}; fix zred to the table's value or "
                             f"use basis='ssp'")

    # Set only by the photometry emulator while it builds its tables:
    # ``(m, sfr_young)`` replacing :meth:`basis_amplitudes`.
    _emulator_override = None

    def basis_amplitudes(self, p, xp):
        """Mass per basis element and young-window SFRs, from the SFH.

        Returns ``m`` ``(n_pix, n_x)`` [Msun formed in each age bin
        (``bins``) or SSP age (``ssp``)] and ``sfr_young`` ``(n_pix, n_win)``
        [Msun/yr]. The stellar spectrum is linear in ``m`` at fixed
        metallicity, and everything driven by ``sfr_young`` (nebular
        emission, young stars) is linear in it.
        """
        mass = self._mass(p, xp)
        if self.basis == "bins":
            agebins = self.const("_agebins", xp)
            m = self.sfh.fractions(p, agebins, xp) * mass[:, None]          # (n_pix, n_b)
            sfr_bins = m / self.const("_dt", xp)[None, :]
            sfr_young = window_sfrs_linear(sfr_bins, agebins, xp=xp)
        else:
            t_univ = age_of_universe_yr(p["zred"], xp=xp)
            frac, sfr_y = self.sfh.weights(p, self.const("_t", xp), self.const("_H", xp),
                                           self.const("_W", xp), t_univ, xp)
            m = frac * mass[:, None]
            sfr_young = sfr_y * mass[:, None]
        return m, sfr_young

    def __call__(self, p, q, ctx, xp):
        n_pix = ctx.n_pix
        if self.zinterp == "reference":
            zw = zinterp_weights(p["logzsol"], self._nodes, xp)
        else:
            zw = mdf_weights(p["logzsol"], p["logzsol_sigma"], self._nodes, xp)
        out = Output()
        qo = out.quantities
        if self.basis == "bins" and xp is np:
            self._check_zred(p)
        if self._emulator_override is None:
            mass = self._mass(p, xp)
            m, sfr_young = self.basis_amplitudes(p, xp)
        else:
            m, sfr_young = self._emulator_override
            mass = xp.sum(m, axis=1)

        if self.basis == "bins":
            w = (zw[:, :, None] * m[:, None, :]).reshape(n_pix, -1)
            young = matmul(w, self.const("_basis_a", xp), xp)
            old = matmul(w, self.const("_basis_b", xp), xp)
        else:
            zm = zw[:, :, None] * m[:, None, :]                             # (n_pix, n_Z, n_age)
            wy = zm[:, :, self._i_young].reshape(n_pix, -1)
            wo = zm[:, :, self._i_old].reshape(n_pix, -1)
            young = matmul(wy, self.const("_basis_young", xp), xp)
            old = matmul(wo, self.const("_basis_old", xp), xp)
            w = zm.reshape(n_pix, -1)
            qh = xp.sum(w * self.const("_qh_rel", xp)[None, :], axis=1)
            qo["Q_H"] = safe_log(qh, xp=xp) / LN10 + self._lq_max
        qo["sfr_young"] = sfr_young

        qo["mass_formed"] = mass
        qo["logzsol"] = p["logzsol"]
        qo["mass_surviving"] = xp.sum(w * self.const("_mass_tab", xp)[None, :], axis=1)
        qo["L_bol_star"] = xp.sum(w * self.const("_lbol_tab", xp)[None, :], axis=1)
        total = young + old
        i, f = self._i5500, self._f5500
        # absolute L_nu [Lsun/Hz], ~1e-16 per Msun: the floor is ~10 Msun of stars
        ln5500 = safe_log(total[:, i - 1] * (1 - f) + total[:, i] * f, xp=xp)
        qo["ln_L5500"] = ln5500
        qo["ln_L5500_intrinsic"] = ln5500
        out.continuum_lin["stellar_young"] = young
        out.continuum_lin["stellar_old"] = old
        return out

    # ---- analysis of finished fits (numpy; the forward model and the emulator use none of this) ----
    def star_formation_history(self, params, windows, n_pix=None):
        """Mean SFR [Msun/yr] in lookback-time windows, for any SFH.

        ``params``: parameter values as for :meth:`~spased.spectral.base.ModelComponents.evaluate` (shared values or
        one per pixel). ``windows``: ``(n_windows, 2)`` lookback times [Gyr], e.g. ``[(0, 0.1), (0.1, 1)]``. Returns
        ``(n_pix, n_windows)``."""
        win = np.asarray(windows, float).reshape(-1, 2)
        if np.any(win[:, 0] < 0) or np.any(win[:, 1] <= win[:, 0]):
            raise ValueError("star_formation_history: windows are (start, end) lookback times [Gyr], 0 <= start < end")
        return np.exp(self._per_pixel(params, n_pix, lambda p: self._ln_window_sfr(p, win * 1e9)))

    def mass_weighted_age(self, params, n_pix=None):
        """Mean age [Gyr] of the stars weighted by the mass formed (not the surviving mass), for any SFH: ``(n_pix,)``."""
        return self._per_pixel(params, n_pix, self._mean_age) / 1e9

    def light_weighted_age(self, params, light, rest_frame=True, n_pix=None):
        """Mean age [Gyr] of the stars weighted by their light, for any SFH: ``(n_pix,)``.

        ``light``: the light that weights, a wavelength (a number in Angstrom, or an astropy length) or a filter (a
        sedpy name or ``Filter``). It is in the rest frame of the galaxy; ``rest_frame=False``: as observed, i.e. at
        ``wavelength / (1 + zred)``. The light is the stars' own, before dust and without nebular emission, from the SSP
        spectra this model is made of (for ``basis="bins"`` the SSP grid of the same FSPS setup is found or built)."""
        return self._per_pixel(params, n_pix, lambda p: self._light_age(p, light, rest_frame)[0]) / 1e9

    def _per_pixel(self, params, n_pix, f, rows=2048):
        """``f`` on ``rows`` pixels at a time (the histories are integrated on a fine time grid)."""
        if n_pix is None:
            n_pix = max([1] + [int(np.size(params[s.name])) // s.n for s in self.parameters
                               if not s.shared and params.get(s.name) is not None])
        names = {cur: orig for orig, cur in self._param_rename.items()}
        p = {names.get(s.name, s.name): (s.shared, pixel_param(params, s, n_pix, np)) for s in self.parameters}
        p = {k: v for k, v in p.items() if v[1] is not None}
        parts = [f({k: v if shared else v[i:i + rows] for k, (shared, v) in p.items()}) for i in range(0, n_pix, rows)]
        return parts[0] if len(parts) == 1 else tuple(map(np.concatenate, zip(*parts))) \
            if isinstance(parts[0], tuple) else np.concatenate(parts)

    def _mean_age(self, p):
        if self.basis == "bins":
            return _bins_mean_age(self.sfh.fractions(p, self.agebins, np), self.agebins)
        return self.sfh.mean_age(p, age_of_universe_yr(p["zred"], xp=np))

    def _ln_window_sfr(self, p, windows):
        """ln of the mean SFR [Msun/yr] in ``windows`` [yr]."""
        if self.basis == "bins":
            ln = _bins_ln_window_sfr(self.sfh.fractions(p, self.agebins, np), self.agebins, windows)
        else:
            ln = self.sfh.ln_window_sfr(p, windows, age_of_universe_yr(p["zred"], xp=np))
        return ln + np.log(self._mass(p, np))[:, None]

    def _light_age(self, p, light, rest_frame):
        """Light-weighted age [yr] and the light itself (relative)."""
        grid = _ssp_grid(self._ssp_grid_path())
        lum = _band_light(grid, light, 1.0 if rest_frame else 1.0 + float(p["zred"]))            # (n_Z, n_age) per Msun
        m, _ = self.basis_amplitudes(p, np)
        if self.basis == "bins":                                  # each bin's mass over the SSPs, at constant SFR
            spread = BinnedSFH(self.agebins, bins=self.sfh)
            spread.bind(grid["logage"])
            m = m @ spread._D
        if self.zinterp == "reference":
            zw = zinterp_weights(p["logzsol"], grid["logzsol"], np)
        else:
            zw = mdf_weights(p["logzsol"], p["logzsol_sigma"], grid["logzsol"], np)
        w = m * (zw @ lum)
        total = w.sum(axis=1)
        return w @ 10**grid["logage"] / total, total

    def _ssp_grid_path(self):
        if self.basis == "ssp":
            return self.table_path
        from .builders import fsps as bf
        path = bf.resolve_ssp_grid((self.meta.get("build") or {}).get("sps_kwargs") or self.meta.get("fsps_params"))
        _, meta = data.load_table(path)
        ours, its = (m.get("libraries") or {} for m in (self.meta, meta))
        if any(ours.get(k) != its.get(k) for k in ("isochrones", "spectra")):
            raise ValueError(f"light_weighted_age: the age-bin table was built with {ours}, the SSP grid {path} with {its}")
        return path

    def interpolation_nodes(self):
        """Parameter -> nodes at which this component interpolates linearly in flux."""
        return {"logzsol": self._nodes} if self.zinterp == "reference" else {}

    def describe(self):
        src = self.meta.get("libraries", {})
        txt = (f"FSPS {self.basis} basis {os.path.basename(self.table_path)} "
               f"({src.get('isochrones', '?')}/{src.get('spectra', '?')}, "
               f"imf_type={self.meta.get('imf_type', '?')}), {len(self._wave)} wavelengths, "
               f"zinterp={self.zinterp}, sfh={type(self.sfh).__name__}")
        if self.basis == "bins":
            txt += f"\n{len(self.agebins)} bins at zred={self.table_zred:g}"
        if self.max_resolution is not None:
            txt += f", binned to R <= {self.max_resolution:g}"
        return txt
