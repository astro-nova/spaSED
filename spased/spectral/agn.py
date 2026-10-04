"""AGN accretion disk and narrow-line emission as separable emitters.

``AGNDisk``
    Temple et al. (2021) 3-piece power law, as used for the Prospector AGN
    continuum of Wang et al. (2024) (``spased.sources.agnssp_basis``), or a
    single power law.  Two normalisations:

    * ``"absolute"`` (default, fully separable): ``log_lagn_5500`` =
      log10(lambda L_lambda at 5500 AA / Lsun).
    * ``"galaxy_5500"`` (Wang+24): ``fagn_bbb`` = L_nu,AGN / L_nu,galaxy at
      5500 AA, with the galaxy de-reddened by ``dust2`` only (quantity
      ``ln_L5500_intrinsic`` from the stellar emitter).

    Channel ``agn`` is intrinsic; ``DustAttenuation`` applies ``dust2`` (+
    ``dust4``) as Prospector's ``dust4_type=1``.

``AGNLines``
    Narrow-line ratios of Richardson et al. (2014, 'a42', relative to Hbeta),
    as in ``spased.models.sedmodel.AGNSpecModel``.  Normalisations:

    * ``"absolute"`` (default): ``log_lhbeta_agn`` = log10(L_Hbeta / Lsun).
    * ``"mass"`` (Prospector): ``agn_elum`` in Lsun(Hbeta) per Msun formed.
    * ``"disk"``: ``log_hbeta_to_l5500`` = log10(L_Hbeta / lambda L_lambda(5500)),
      tied to ``AGNDisk`` through the ``agn_log_l5500`` quantity.

    Channel ``agn_lines`` is left unattenuated by default, like Prospector.
"""

import os

import numpy as np

from .base import (Emitter, Parameter, ChannelInfo, Output, Derived, LN10, LN_FLOOR, matmul,
                   safe_log)
from ..sources.constants import lightspeed

__all__ = ["AGNDisk", "AGNLines", "AGNTorus", "RICHARDSON14_LINES",
           "temple21_template", "DEFAULT_TORUS_TABLE", "VANDENBERK01_BROAD_LINES",
           "AGNBroadLines", "bl_nl_param", "AGNBalmerContinuum", "AGNFeII",
           "AGNTorusTable"]

DEFAULT_TORUS_TABLE = os.path.join(os.path.dirname(__file__), "data",
                                   "agn_torus_nenkova08.npz")

_AGN_DATA = os.path.join(os.path.dirname(__file__), "..", "sources", "agn_data")
_LN_5500_OVER_C = float(np.log(5500.0 / lightspeed))   # ln(lambda/c) in s

# (FSPS line name, vacuum wavelength AA, flux relative to Hbeta)
RICHARDSON14_LINES = [
    ("[O II] 3726", 3727.1180, 2.96),
    ("Ba-8 3798", 3799.0280, 0.06),
    ("Ba-7 3835", 3836.5280, 0.1),
    ("[Ne III] 3869", 3869.9170, 1.0),
    ("Ba-6 3889", 3890.2130, 0.2),
    ("Ba-delta 4101.76A", 4102.9510, 0.25),
    ("Ba-gamma 4341", 4341.7480, 0.48),
    ("[O III] 4363", 4364.2940, 0.13),
    ("Ba-beta 4861", 4862.7630, 1.0),
    ("[O III] 4959", 4960.3700, 2.87),
    ("[O III] 5007", 5008.3140, 8.53),
    ("[N I] 5200", 5201.7880, 0.07),
    ("[N II] 5755", 5756.2940, 0.02),
    ("He I 5875.64A", 5877.3580, 0.1),
    ("[O I] 6300", 6302.1380, 0.33),
    ("[O I] 6363", 6365.6360, 0.09),
    ("[N II] 6548", 6549.9590, 0.79),
    ("Ba-alpha 6563", 6564.7230, 2.86),
    ("[N II] 6584", 6585.3690, 2.13),
    ("He I 6678.15A", 6680.0960, 0.03),
    ("[S II] 6716", 6718.3960, 0.77),
    ("[S II] 6731", 6732.7810, 0.65),
    ("[Ar III] 7135", 7137.8660, 0.19),
]


def temple21_template():
    """(wave [AA], F_nu shape) of the Temple+21 based template used by Prospector."""
    w, f = np.loadtxt(os.path.join(_AGN_DATA, "temple.txt"), unpack=True)
    return w, f


class AGNDisk(Emitter):
    """AGN accretion-disk continuum.

    Parameters
    ----------
    normalization : {"absolute", "galaxy_5500"}
    template : {"temple21", "powerlaw", "broken_powerlaw"}
        ``powerlaw``: L_nu ~ nu^agn_alpha_nu (parameter, default -0.44).
        ``broken_powerlaw``: L_lambda ~ lambda^agn_alpha_lam_blue below
        ``break_wave`` and ~ lambda^agn_alpha_lam_red above it (continuous).
    amplitude : {"linear", "log"}
        For ``galaxy_5500``: fit ``fagn_bbb`` or ``log_fagn_bbb``.
    channel : str

    Provides ``agn_log_l5500`` and, when consumed, ``agn_lbol_disk`` (L_sun,
    the template integrated over the model grid).
    """

    @property
    def needs_full_ir(self):
        # agn_lbol_disk integrates the template over the model grid
        return "agn_lbol_disk" in getattr(self, "consumed", set())

    def __init__(self, normalization="absolute", template="temple21",
                 amplitude="linear", break_wave=5000.0, channel="agn", name="agn_disk"):
        super().__init__(name=name)
        if normalization not in ("absolute", "galaxy_5500"):
            raise ValueError("normalization must be 'absolute' or 'galaxy_5500'")
        if template not in ("temple21", "powerlaw", "broken_powerlaw"):
            raise ValueError("template must be 'temple21', 'powerlaw' or 'broken_powerlaw'")
        self.break_wave = float(break_wave)
        self.normalization, self.template, self.amplitude = normalization, template, amplitude
        self.channel = channel
        self.channels = {channel: ChannelInfo("continuum", False)}
        if normalization == "absolute":
            self.parameters = [Parameter("log_lagn_5500", -10.0, "log10 Lsun",
                                         "AGN lambda L_lambda at 5500 AA",
                                         amplitude="log10")]
        else:
            self.requires = ["ln_L5500_intrinsic"]
            if amplitude == "log":
                self.parameters = [Parameter("log_fagn_bbb", -5.0, "log10",
                                             "log10 L_AGN / L_gal at 5500 AA")]
            else:
                self.parameters = [Parameter("fagn_bbb", 0.0, "",
                                             "L_AGN / L_gal (dust-free) at 5500 AA")]
        if template == "powerlaw":
            self.parameters.append(Parameter("agn_alpha_nu", -0.44, "",
                                             "L_nu ~ nu^alpha"))
        elif template == "broken_powerlaw":
            self.parameters += [
                Parameter("agn_alpha_lam_blue", -1.5, "", "L_lambda slope blueward of the break"),
                Parameter("agn_alpha_lam_red", -1.5, "", "L_lambda slope redward of the break")]
        self.provides = ["agn_log_l5500", "agn_lbol_disk"]

    def setup(self, model):
        wave = model.wave
        if self.template == "temple21":
            tw, tf = temple21_template()
            # same window Prospector (agnssp_basis) uses for the 5500 AA ratio
            norm = np.mean(np.interp(np.linspace(5480, 5520, 41), tw, tf))
            shape = np.interp(wave, tw, tf, left=0.0, right=0.0) / norm
            self._ln_shape = np.log(np.maximum(shape, np.exp(LN_FLOOR)))
        self._ln_x = np.log(wave / 5500.0)
        lb = np.log(wave / self.break_wave)
        self._ln_blue, self._ln_red = np.minimum(lb, 0.0), np.maximum(lb, 0.0)
        self._ln_b5500 = float(np.log(5500.0 / self.break_wave))
        from .dust_emission import _nu_weights
        self._w_nu = _nu_weights(wave)

    def __call__(self, p, q, ctx, xp):
        if self.normalization == "absolute":
            log_l = p["log_lagn_5500"]
            ln_l5500 = log_l * LN10 + _LN_5500_OVER_C          # ln L_nu(5500) [Lsun/Hz]
        else:
            if self.amplitude == "log":
                ln_f = p["log_fagn_bbb"] * LN10
            else:
                ln_f = safe_log(p["fagn_bbb"], xp=xp)
            ln_l5500 = ln_f + q["ln_L5500_intrinsic"]
            log_l = (ln_l5500 - _LN_5500_OVER_C) / LN10
        if self.template == "temple21":
            shape = self.const("_ln_shape", xp)[None, :]
        elif self.template == "powerlaw":
            shape = -p["agn_alpha_nu"][:, None] * self.const("_ln_x", xp)[None, :]
        else:
            # L_nu = L_lambda lambda^2 / c: slope alpha + 2 in ln(lambda)
            ab = p["agn_alpha_lam_blue"][:, None] + 2.0
            ar = p["agn_alpha_lam_red"][:, None] + 2.0
            x5 = self._ln_b5500
            at5500 = ab * min(x5, 0.0) + ar * max(x5, 0.0)
            shape = (ab * self.const("_ln_blue", xp)[None, :]
                     + ar * self.const("_ln_red", xp)[None, :] - at5500)
        ln = xp.maximum(ln_l5500[:, None] + shape, LN_FLOOR)
        quantities = {"agn_log_l5500": log_l}
        if "agn_lbol_disk" in getattr(self, "consumed", ()):
            quantities["agn_lbol_disk"] = matmul(xp.exp(ln), self.const("_w_nu", xp), xp)
        return Output(continuum={self.channel: ln}, quantities=quantities)


class AGNLines(Emitter):
    """AGN narrow emission lines with fixed ratios.

    Parameters
    ----------
    normalization : {"absolute", "mass", "disk"}
    lines : list of (name, wave, ratio_to_Hbeta), optional
        Default ``RICHARDSON14_LINES``.
    channel : str
    """

    def __init__(self, normalization="absolute", lines=None, channel="agn_lines",
                 name="agn_lines"):
        super().__init__(name=name)
        lines = RICHARDSON14_LINES if lines is None else lines
        self.line_names = [l[0] for l in lines]
        self._wave = np.array([l[1] for l in lines], dtype=float)
        self._ratio = np.array([l[2] for l in lines], dtype=float)
        self.normalization = normalization
        self.channel = channel
        self.channels = {channel: ChannelInfo("lines", False)}
        if normalization == "absolute":
            self.parameters = [Parameter("log_lhbeta_agn", 0.0, "log10 Lsun",
                                         "AGN narrow-line Hbeta luminosity",
                                         amplitude="log10")]
        elif normalization == "mass":
            self.parameters = [Parameter("agn_elum", 0.0, "Lsun/Msun",
                                         "AGN Hbeta luminosity per Msun formed")]
            self.requires = ["mass_formed"]
        elif normalization == "disk":
            self.parameters = [Parameter("log_hbeta_to_l5500", -2.5, "log10",
                                         "log10 L_Hbeta / lambda L_lambda(5500)")]
            self.requires = ["agn_log_l5500"]
        else:
            raise ValueError("normalization must be 'absolute', 'mass' or 'disk'")

    def line_wavelengths(self, channel):
        return self._wave

    def __call__(self, p, q, ctx, xp):
        if self.normalization == "absolute":
            lhb = 10**p["log_lhbeta_agn"]
        elif self.normalization == "mass":
            lhb = p["agn_elum"] * q["mass_formed"]
        else:
            lhb = 10**(p["log_hbeta_to_l5500"] + q["agn_log_l5500"])
        ratio = self.const("_ratio", xp)
        return Output(lines={self.channel: lhb[:, None] * ratio[None, :]})


class AGNTorus(Emitter):
    """AGN dusty torus, Nenkova et al. (2008) clumpy models as in FSPS.

    ``L_nu = L_torus * f_nu(lambda; agn_tau)`` with ``int f_nu dnu = 1``;
    templates are log-interpolated onto the grid and linearly in ``agn_tau``
    (clamped to 5-150), exactly as FSPS ``agn_dust``.  Channel ``agn_torus``
    is intrinsic; ``DustAttenuation`` applies the diffuse screen (FSPS).

    Parameters
    ----------
    normalization : {"absolute", "fagn"}
        ``absolute``: ``log_ltorus`` = log10(L_torus / Lsun).
        ``fagn`` (FSPS/Prospector): ``L_torus = fagn * L_bol_star``; requires
        the ``L_bol_star`` quantity (an intrinsic stellar emitter provides it).
        ``disk``: ``L_torus = agn_cf * agn_lbol_disk`` (covering factor times the
        disk luminosity from :class:`AGNDisk`).

    Do not combine with a stellar emitter that already contains the torus
    (the stock speculator networks in their default, non-intrinsic mode).
    """

    def __init__(self, normalization="absolute", table=None, channel="agn_torus",
                 name="agn_torus"):
        super().__init__(name=name)
        with np.load(table or DEFAULT_TORUS_TABLE) as d:
            self._twave = np.asarray(d["wave"], dtype=float)
            self._tau = np.asarray(d["tau"], dtype=float)
            self._fnu = np.asarray(d["fnu"], dtype=float)          # (n_tau, n_w)
        self.normalization = normalization
        self.channel = channel
        self.channels = {channel: ChannelInfo("continuum", False)}
        if normalization == "absolute":
            self.parameters = [Parameter("log_ltorus", 0.0, "log10 Lsun",
                                         "torus bolometric luminosity",
                                         amplitude="log10")]
        elif normalization == "fagn":
            self.parameters = [Parameter("fagn", 1e-5, "",
                                         "L_torus / L_bol of the stars (FSPS)")]
            self.requires = ["L_bol_star"]
        elif normalization == "disk":
            self.parameters = [Parameter("agn_cf", 0.5, "", "torus covering factor")]
            self.requires = ["agn_lbol_disk"]
        else:
            raise ValueError("normalization must be 'absolute', 'fagn' or 'disk'")
        self.parameters.append(Parameter("agn_tau", 20.0, "",
                                         "torus optical depth (5-150)"))

    def interpolation_nodes(self):
        """Parameter -> nodes at which this component interpolates between table rows."""
        return {"agn_tau": self._tau}

    def setup(self, model):
        wave = model.wave
        tw = self._twave
        inside = (wave >= tw.min()) & (wave <= tw.max())
        tab = np.zeros((len(self._tau), len(wave)))
        for i, f in enumerate(self._fnu):
            tab[i, inside] = 10**np.interp(np.log10(wave[inside]), np.log10(tw),
                                           np.log10(f + 1e-30)) - 1e-30
        self._tab = np.clip(tab, 0.0, None)

    def __call__(self, p, q, ctx, xp):
        tau = p["agn_tau"]
        g = xp.asarray(self._tau)
        i = xp.clip(xp.searchsorted(g, tau, side="right") - 1, 0, len(self._tau) - 2)
        f = xp.clip((tau - g[i]) / (g[i + 1] - g[i]), 0.0, 1.0)
        tab = self.const("_tab", xp)
        shape = (1 - f)[:, None] * tab[i] + f[:, None] * tab[i + 1]
        return Output(continuum_lin={self.channel: shape * _torus_lbol(self, p, q)[:, None]})


def _torus_lbol(comp, p, q):
    if comp.normalization == "absolute":
        return 10**p["log_ltorus"]
    if comp.normalization == "fagn":
        return p["fagn"] * q["L_bol_star"]
    return p["agn_cf"] * q["agn_lbol_disk"]


# ---------------------------------------------------------------------------
# Broad lines, pseudo-continuum, table tori
# ---------------------------------------------------------------------------

# Vanden Berk et al. (2001) SDSS composite, Table 2: (name, lab vacuum AA,
# flux relative to Ly-alpha = 100).  Composite line fluxes include the (small)
# narrow components of the permitted lines; blends are placed at the mean
# lab wavelength.
_VDB01 = [
    ("Ly-alpha broad", 1215.67, 100.000),
    ("N V 1240 broad", 1240.14, 2.461),
    ("O I/Si II 1305 broad", 1305.59, 1.992),
    ("C II 1335 broad", 1335.30, 0.688),
    ("Si IV/O IV] 1400 broad", 1399.41, 8.916),
    ("C IV 1549 broad", 1549.06, 25.291),
    ("He II 1640 broad", 1640.42, 0.521),
    ("Al III 1857 broad", 1857.40, 0.333),
    ("C III] 1909 broad", 1908.73, 15.943),
    ("Mg II 2800 broad", 2798.75, 14.725),
    ("H-delta broad", 4102.89, 1.066),
    ("H-gamma broad", 4341.68, 2.616),
    ("H-beta broad", 4862.68, 8.649),
    ("He I 5876 broad", 5877.29, 0.798),
    ("H-alpha broad", 6564.61, 30.832),
    ("He I 7065 broad", 7067.20, 0.451),
]

#: (name, vacuum AA, flux relative to broad H-beta), from Vanden Berk et al. (2001)
VANDENBERK01_BROAD_LINES = [(n, w, f / 8.649) for n, w, f in _VDB01]


class AGNBroadLines(Emitter):
    """AGN broad emission lines with fixed ratios and a common Gaussian width.

    Parameters
    ----------
    normalization : {"disk", "absolute"}
        ``disk`` (default): ``log_lhbeta_broad_to_l5500`` = log10 L(H-beta) /
        lambda L_lambda(5500) of the disk (a broad-line equivalent width; the
        composite's EW(H-beta) ~ 46 AA gives ~ -2.0); requires
        ``agn_log_l5500`` from :class:`AGNDisk`.  ``absolute``:
        ``log_lhbeta_broad`` = log10 L(H-beta)/Lsun.
    lines : list of (name, wave, ratio_to_Hbeta), optional
        Default :data:`VANDENBERK01_BROAD_LINES`.
    baldwin : bool
        ``disk`` only: EW scales as (L5500 / 10^baldwin_pivot)^-agn_baldwin_beta.
    width : str or float
        Gaussian FWHM [km/s]: a shared parameter name (default
        ``agn_blr_fwhm``, 4000) or a fixed value.  Matters for photometry only
        near filter edges and in medium bands.

    Channel ``agn_broad`` (intrinsic): give it the disk's screens (``diffuse``
    and ``agn``) so obscuration of the nucleus removes broad lines together
    with the disk.  Narrow lines (:class:`AGNLines`) keep their own
    normalisation, so the broad-to-narrow ratio is free; see
    :func:`bl_nl_param` to fit that ratio directly.
    """

    def __init__(self, normalization="disk", lines=None, baldwin=False, baldwin_pivot=10.0,
                 width="agn_blr_fwhm", channel="agn_broad", name="agn_broad"):
        super().__init__(name=name)
        lines = VANDENBERK01_BROAD_LINES if lines is None else lines
        self.line_names = [l[0] for l in lines]
        self._wave = np.array([l[1] for l in lines], dtype=float)
        self._ratio = np.array([l[2] for l in lines], dtype=float)
        self.normalization, self.baldwin, self.baldwin_pivot = normalization, baldwin, baldwin_pivot
        self.channel = channel
        self.channels = {channel: ChannelInfo("lines", False, width=width)}
        if normalization == "disk":
            self.parameters = [Parameter("log_lhbeta_broad_to_l5500", -2.0, "log10",
                                         "log10 L(H-beta, broad) / lambda L_lambda(5500)")]
            self.requires = ["agn_log_l5500"]
            if baldwin:
                self.parameters.append(Parameter("agn_baldwin_beta", 0.2, "",
                                                 "Baldwin-effect slope of the broad EW"))
        elif normalization == "absolute":
            if baldwin:
                raise ValueError("baldwin=True needs normalization='disk'")
            self.parameters = [Parameter("log_lhbeta_broad", 0.0, "log10 Lsun",
                                         "broad H-beta luminosity",
                                         amplitude="log10")]
        else:
            raise ValueError("normalization must be 'disk' or 'absolute'")
        if isinstance(width, str):
            self.parameters.append(Parameter(width, 4000.0, "km/s", "broad-line FWHM",
                                             shared=True))

    def line_wavelengths(self, channel):
        return self._wave

    def __call__(self, p, q, ctx, xp):
        if self.normalization == "disk":
            log_l = q["agn_log_l5500"]
            log_hb = p["log_lhbeta_broad_to_l5500"] + log_l
            if self.baldwin:
                log_hb = log_hb - p["agn_baldwin_beta"] * (log_l - self.baldwin_pivot)
        else:
            log_hb = p["log_lhbeta_broad"]
        lhb = xp.exp(log_hb * LN10)
        return Output(lines={self.channel: lhb[:, None] * self.const("_ratio", xp)[None, :]})


def bl_nl_param(normalization="disk", ratio="log_bl_nl", name="bl_nl"):
    """Fit the broad-to-narrow H-beta ratio instead of the broad normalisation.

    ``disk``: ``log_lhbeta_broad_to_l5500 = log_bl_nl + log_hbeta_to_l5500``
    (with ``AGNLines(normalization="disk")``); ``absolute``:
    ``log_lhbeta_broad = log_bl_nl + log_lhbeta_agn``.
    """
    if normalization == "disk":
        out, narrow = "log_lhbeta_broad_to_l5500", "log_hbeta_to_l5500"
    elif normalization == "absolute":
        out, narrow = "log_lhbeta_broad", "log_lhbeta_agn"
    else:
        raise ValueError("normalization must be 'disk' or 'absolute'")

    def f(p, q, xp):
        return {out: p[ratio] + p[narrow]}

    return Derived(f, parameters=[Parameter(ratio, 1.5, "log10", "log10 L(Hb broad)/L(Hb narrow)")],
                   outputs_params=[out], name=name)


class AGNBalmerContinuum(Emitter):
    """Balmer continuum of the broad-line region (Grandi 1982; Dietrich et al. 2002).

    ``L_nu ~ B_nu(T_e) (1 - exp(-tau_BE (lambda/3646)^3))`` for lambda <= 3646 AA,
    zero redward.  ``log_balmer_to_l5500`` = log10 of its L_nu just blueward of
    the edge over the disk's L_nu(5500) (~0.3 typical).  Channel
    ``agn_balmer``: give it the disk's screens.
    """

    def __init__(self, T_e=15000.0, tau_be=1.0, channel="agn_balmer", name="agn_balmer"):
        super().__init__(name=name)
        self.T_e, self.tau_be = T_e, tau_be
        self.channel = channel
        self.channels = {channel: ChannelInfo("continuum", False)}
        self.parameters = [Parameter("log_balmer_to_l5500", -0.5, "log10",
                                     "L_nu(Balmer edge) / L_nu,disk(5500)")]
        self.requires = ["agn_log_l5500"]

    def setup(self, model):
        from .dust_emission import ln_planck_nu
        w = model.wave
        ln_b = ln_planck_nu(w, np.array([self.T_e]), np)[0]
        ln_edge = ln_planck_nu(np.array([3646.0]), np.array([self.T_e]), np)[0, 0]
        opt = 1.0 - np.exp(-self.tau_be * (w / 3646.0)**3)
        shape = np.exp(ln_b - ln_edge) * opt / (1.0 - np.exp(-self.tau_be))
        self._shape = np.where(w <= 3646.0, shape, 0.0)

    def __call__(self, p, q, ctx, xp):
        ln_l5500 = q["agn_log_l5500"] * LN10 + _LN_5500_OVER_C
        amp = xp.exp(ln_l5500 + p["log_balmer_to_l5500"] * LN10)
        return Output(continuum_lin={self.channel: amp[:, None] * self.const("_shape", xp)[None, :]})


class AGNFeII(Emitter):
    """Fe II pseudo-continuum from an empirical template, broadened like the broad lines.

    Reads an ``nd_template`` table with one axis ``fwhm`` [km/s] (built by
    :func:`spased.spectral.builders.agn.build_feii_template`, each row
    normalised to unit integral over nu) and interpolates it linearly in
    ``agn_blr_fwhm`` (shared with :class:`AGNBroadLines`, so both widths are
    tied by default).  ``log_lfeii_to_l5500`` = log10 L(FeII, whole template) /
    lambda L_lambda(5500) of the disk.  Use one instance per template (UV,
    optical) and ``rename_params`` to give them separate amplitudes.
    """

    @property
    def needs_full_ir(self):
        # normalised over the model grid: exact only if it covers the template
        return not getattr(self, "_grid_covers_template", True)

    def __init__(self, table, width="agn_blr_fwhm", channel="agn_feii", name="agn_feii"):
        from . import data
        super().__init__(name=name)
        path = table if (table.endswith(".npz") or os.sep in table) else data.table_path("agn", table)
        arrays, self.meta = data.load_table(path, schema="nd_template")
        self._fwhm = np.asarray(arrays["fwhm"], dtype=float)
        self._twave = np.asarray(arrays["wave"], dtype=float)
        self._rows = np.asarray(arrays["values"], dtype=float)          # (n_fwhm, n_tw)
        self.width = width
        self.channel = channel
        self.channels = {channel: ChannelInfo("continuum", False)}
        self.parameters = [Parameter("log_lfeii_to_l5500", -1.0, "log10",
                                     "L(FeII) / lambda L_lambda(5500)"),
                           Parameter(width, 4000.0, "km/s", "broad-line FWHM", shared=True)]
        self.requires = ["agn_log_l5500"]

    def setup(self, model):
        from .dust_emission import _nu_weights
        w = model.wave
        self._grid_covers_template = bool(w.min() <= self._twave.min()
                                          and w.max() >= self._twave.max())
        rows = np.array([np.interp(w, self._twave, r, left=0.0, right=0.0) for r in self._rows])
        norm = rows @ _nu_weights(w)
        self._tab = rows / np.where(norm > 0, norm, 1.0)[:, None]

    def __call__(self, p, q, ctx, xp):
        g = xp.asarray(self._fwhm)
        x = xp.reshape(p[self.width], ())
        i = xp.clip(xp.searchsorted(g, x, side="right") - 1, 0, len(self._fwhm) - 2)
        f = xp.clip((x - g[i]) / (g[i + 1] - g[i]), 0.0, 1.0)
        tab = self.const("_tab", xp)
        shape = (1 - f) * tab[i] + f * tab[i + 1]
        lfe = xp.exp((p["log_lfeii_to_l5500"] + q["agn_log_l5500"]) * LN10)
        return Output(continuum_lin={self.channel: lfe[:, None] * shape[None, :]})


class AGNTorusTable(Emitter):
    """Torus emission from an ``nd_template`` table (e.g. SKIRTOR, Stalevski+12/16).

    Multilinear, clamped interpolation over the table axes (parameter
    ``axis_params.get(axis, "agn_" + axis)``), each row renormalised to unit
    integral over nu on the model grid.  Normalisations as :class:`AGNTorus`
    (``absolute``, ``fagn``, ``disk``).  Channel ``agn_torus`` (diffuse screen).
    """

    @property
    def needs_full_ir(self):
        # normalised over the model grid: exact only if it covers the template
        return not getattr(self, "_grid_covers_template", True)

    def __init__(self, table, normalization="disk", axis_params=None, channel="agn_torus",
                 name="agn_torus"):
        from . import data
        super().__init__(name=name)
        path = table if (table.endswith(".npz") or os.sep in table) else data.table_path("agn", table)
        arrays, self.meta = data.load_table(path, schema="nd_template")
        names = [str(a) for a in arrays["axis_names"]]
        self._axes = [np.asarray(arrays[a], dtype=float) for a in names]
        self._twave = np.asarray(arrays["wave"], dtype=float)
        self._values = np.asarray(arrays["values"], dtype=float)
        axis_params = dict(axis_params or {})
        self._pnames = [axis_params.get(a, "agn_" + a) for a in names]
        self.normalization = normalization
        self.channel = channel
        self.channels = {channel: ChannelInfo("continuum", False)}
        norm_params = {"absolute": [Parameter("log_ltorus", 0.0, "log10 Lsun", "torus luminosity",
                                               amplitude="log10")],
                       "fagn": [Parameter("fagn", 1e-5, "", "L_torus / L_bol of the stars")],
                       "disk": [Parameter("agn_cf", 0.5, "", "torus covering factor")]}
        if normalization not in norm_params:
            raise ValueError("normalization must be 'absolute', 'fagn' or 'disk'")
        self.parameters = norm_params[normalization] + [
            Parameter(pn, float(ax[len(ax) // 2]), "", f"torus table axis {a}")
            for pn, a, ax in zip(self._pnames, names, self._axes)]
        self.requires = {"absolute": [], "fagn": ["L_bol_star"],
                         "disk": ["agn_lbol_disk"]}[normalization]

    def interpolation_nodes(self):
        """Parameter -> nodes at which this component interpolates between table rows."""
        return dict(zip(self._pnames, self._axes))

    def setup(self, model):
        from .dust_emission import _nu_weights
        w = model.wave
        tw = self._twave
        self._grid_covers_template = bool(w.min() <= tw.min() and w.max() >= tw.max())
        inside = (w >= tw.min()) & (w <= tw.max())
        flat = self._values.reshape(-1, len(tw))
        rows = np.zeros((len(flat), len(w)))
        for k, r in enumerate(flat):
            rows[k, inside] = 10**np.interp(np.log10(w[inside]), np.log10(tw),
                                            np.log10(r + 1e-300))
        norm = rows @ _nu_weights(w)
        self._flat = rows / np.where(norm > 0, norm, 1.0)[:, None]

    def __call__(self, p, q, ctx, xp):
        from .dust_emission import nd_multilinear
        shape = nd_multilinear(self.const("_flat", xp), self._axes,
                               [p[pn] for pn in self._pnames], xp)
        return Output(continuum_lin={self.channel: shape * _torus_lbol(self, p, q)[:, None]})
