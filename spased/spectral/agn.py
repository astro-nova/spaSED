"""AGN accretion disk and narrow-line emission as separable emitters.

``AGNDisk``
    Temple et al. (2021) 3-piece power law, as used for the Prospector AGN
    continuum of Wang et al. (2024) (``spased.sources.agnssp_basis``), or a
    single power law. ``template="temple21"`` is the continuum only (no
    emission lines, no hot dust); the full QSOGen SED is :class:`QSOGenAGN`.
    Two normalisations:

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

``QSOGenAGN``
    The full empirical quasar SED of QSOGen (Temple, Hewett & Banerji 2021):
    power-law continuum, hot-dust blackbody and the emission-line templates
    (broad + narrow lines, Fe II, Balmer continuum) in one channel ``agn``.
    Replaces ``AGNDisk`` + the modular AGN line components.

``AGNScatteredLight``
    Scattered quasar light (Stepney et al. 2024): ``10**log_agn_f_scat`` times the pixel's
    intrinsic AGN spectrum, in channel ``agn_scattered``, unattenuated by default.
"""

import os

import numpy as np

from .base import (Emitter, Stage, Parameter, ChannelInfo, Output, Derived, LN10, LN_FLOOR,
                   matmul, safe_log)
from ..sources.constants import lightspeed

__all__ = ["AGNDisk", "AGNLines", "AGNTorus", "RICHARDSON14_LINES",
           "temple21_template", "DEFAULT_TORUS_TABLE", "VANDENBERK01_BROAD_LINES",
           "AGNBroadLines", "bl_nl_param", "AGNBalmerContinuum", "AGNFeII",
           "AGNTorusTable", "QSOGenAGN", "qsogen_table", "DEFAULT_QSOGEN_TABLE",
           "AGNScatteredLight"]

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
        ``temple21``: the continuum adapted from Temple+21 (a 3-piece power
        law, 91 AA - 1e8 AA, no line features); for the full QSOGen SED with
        lines and hot dust use :class:`QSOGenAGN`.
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


# ---------------------------------------------------------------------------
# QSOGen (Temple, Hewett & Banerji 2021): the full empirical quasar SED
# ---------------------------------------------------------------------------

DEFAULT_QSOGEN_TABLE = os.path.join(_AGN_DATA, "agn_qsogen_t21.npz")   # spased/sources/agn_data
_QSOGEN_TABLES = {}


def qsogen_table(path=None):
    """``(arrays, meta)`` of a QSOGen table (default: the shipped one), cached.

    Built from a QSOGen checkout by
    :func:`spased.spectral.builders.agn.build_qsogen_table`.
    """
    path = os.path.abspath(path or DEFAULT_QSOGEN_TABLE)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found; build it from a QSOGen checkout: "
            "python scripts/build_spased_data.py qsogen --dir /path/to/qsogen")
    key = (path, os.path.getmtime(path))
    if key not in _QSOGEN_TABLES:
        from . import data
        _QSOGEN_TABLES[key] = data.load_table(path, schema="qsogen_t21")
    return _QSOGEN_TABLES[key]


def _ln_expm1(x, xp):
    """``ln(e^x - 1)`` for ``x > 0`` without overflow: ``x + ln(1 - e^-x)``."""
    return x + xp.log(-xp.expm1(-x))


def _add_columns(x, idx, v, xp):
    """``x[:, idx] + v`` (``idx`` unique), numpy or JAX."""
    if xp is np:
        x = np.array(x, dtype=float)
        x[:, idx] += v
        return x
    return x.at[:, idx].add(v)


# components that duplicate what QSOGenAGN contains: (class name, needs lines=True)
_QSOGEN_DUPLICATES = {
    "AGNDisk": (False, "a second accretion-disk continuum"),
    "AGNBroadLines": (True, "the broad lines are in the QSOGen line templates"),
    "AGNFeII": (True, "the Fe II emission is in the QSOGen line templates"),
    "AGNBalmerContinuum": (True, "the Balmer continuum is in the QSOGen line templates"),
}


class QSOGenAGN(Emitter):
    """The QSOGen quasar SED (Temple, Hewett & Banerji 2021), ported as an emitter.

    Per pixel, in the rest frame, before dust (one channel, ``agn``, which gets
    the diffuse and AGN screens like :class:`AGNDisk`)::

        C(lambda)  = PL(lambda; agn_alpha_nu_blue, agn_alpha_nu_red)
                     + max(agn_bbnorm, 0) * BB(lambda; agn_tbb) / BB(2 um; agn_tbb)
        L_nu       = A * C(lambda) * max(1 + s(lambda) * lines(lambda) / ref(lambda), 0)
                     inside the template range 979.3-30000 AA, 0 outside

    with QSOGen's three-piece F_nu power law (breaks ``plbrk3`` = 1200 AA and
    ``plbrk1`` = 3880 AA, extra slope ``plstep`` below ``plbrk3``, unit at 5500 AA),
    its hot-dust blackbody (``bbnorm`` in units of the power law's F_nu(5500), at
    2 um), and ``A`` set so that the pre-line continuum has
    ``lambda L_lambda(5500 AA) = 10**log_lagn_5500`` Lsun (the meaning of
    :class:`AGNDisk`'s amplitude). ``lines`` is QSOGen's mixture of its line
    templates (median, peaky, windy, narrow; negative dips at [O III] and
    Ly-alpha clipped on the template grid before interpolation, exactly as
    upstream), ``ref`` the templates' reference continuum, both interpolated
    linearly onto the model grid once in ``setup``, and ``s`` =
    ``agn_line_scale`` times the H-alpha (6000-7000 AA) and Ly-alpha (< 1350 AA)
    window scalings, whose edges are the model-grid points nearest those
    wavelengths, as upstream.

    Line type: ``t = beslope (M_i - benorm)`` (QSOGen's Baldwin-effect rule), with
    ``M_i`` from QSOGen's ``M_i(z)`` table at the shared ``zred`` (default) or a
    fixed ``M_i`` given here; one ``t`` for the whole scene, independent of the
    fitted AGN amplitude and of the host. ``t > 0`` mixes towards the peaky
    template (capped at 3), ``t < 0`` towards the windy one (capped at 2).

    Differences from upstream ``Quasar_sed`` (todo/qsogen_integration.md, Q1-Q14):
    no host galaxy (the scene's stars are the host), no IGM (``IGMAbsorption``
    applies to all channels), no ``bcnorm`` Balmer continuum (it is in the
    templates), L_nu in Lsun/Hz instead of normalised F_lambda, reddening by
    :class:`DustAttenuation` (QSOGen's own curve is ``"temple21_qso"``:
    ``Screen("dust4", "temple21_qso")`` with ``dust4 = 0.4 ln(10) 3.1 E(B-V)``
    reproduces ``redden_spectrum``), zero outside the template range (a warning
    names the affected bands), and the line-scaling mode is the constructor's
    ``line_scaling`` instead of the sign of ``scal_emline``.

    Parameters
    ----------
    lines : bool
        Add the emission-line templates (default). ``False``: continuum (+ hot
        dust) only, then the modular line components may be combined with it.
    hot_dust : bool
        Add the hot-dust blackbody (``agn_tbb``, ``agn_bbnorm``).
    narrow_lines : bool
        Keep the narrow-line template (``agn_scal_nlr``). ``False`` removes it
        (QSOGen ``scal_nlr = 0``) so :class:`AGNLines` can model the narrow lines.
    line_scaling : {"ew", "intensity"}
        ``"ew"`` (QSOGen's default, ``scal_emline < 0``): lines scale with the
        local continuum. ``"intensity"`` (``scal_emline >= 0``): with the
        continuum at the grid point nearest 5500 AA.
    M_i : float, optional
        Fixed SDSS absolute i magnitude (QSOGen's z = 2 convention) for the line
        type instead of the ``M_i(z)`` table; then ``zred`` is not read.
    emline_type : float, optional
        Fixed line type ``t`` (low-level comparisons with upstream only).
    table : str, optional
        QSOGen table; default the shipped ``spased/sources/agn_data/agn_qsogen_t21.npz``.

    Provides ``agn_log_l5500`` and, when consumed, ``agn_lbol_disk`` [Lsun]: the
    power law alone integrated over the template range (analytic, so the same
    on any grid), without blackbody and lines.
    """

    def __init__(self, lines=True, hot_dust=True, narrow_lines=True, line_scaling="ew",
                 M_i=None, emline_type=None, table=None, channel="agn", name="qsogen"):
        super().__init__(name=name)
        if line_scaling not in ("ew", "intensity"):
            raise ValueError("line_scaling must be 'ew' or 'intensity'")
        if M_i is not None and emline_type is not None:
            raise ValueError("give M_i or emline_type, not both")
        arrays, meta = qsogen_table(table)
        self.table = os.path.abspath(table or DEFAULT_QSOGEN_TABLE)
        self.table_hash = meta.get("content_hash")
        self.lines, self.hot_dust = bool(lines), bool(hot_dust)
        self.narrow_lines = bool(narrow_lines)
        self.line_scaling = line_scaling
        self.M_i = None if M_i is None else float(M_i)
        self.emline_type = None if emline_type is None else float(emline_type)
        par, con = meta["params"], meta["constants"]
        self.plbrk1, self.plbrk3 = float(par["plbrk1"]), float(par["plbrk3"])
        self.plstep = float(par["plstep"])
        if not self.plbrk3 < self.plbrk1:
            raise ValueError("QSOGen table: plbrk3 must be below plbrk1")
        self.beslope, self.benorm = float(par["beslope"]), float(par["benorm"])
        self.hc_over_k, self.z_min = float(con["hc_over_k"]), float(con["z_min"])
        self.bb_wnorm = float(con["bb_wnorm"])
        self.wavnrm = float(con["wavnrm_continuum"])
        self.wavnrm_lines = float(con["wavnrm_lines"])
        self.halpha_window = tuple(float(w) for w in con["halpha_window"])
        self.lya_edge = float(con["lya_edge"])
        self.dip_windows = [tuple(float(w) for w in win) for win in con["dip_windows"]]
        self.type_caps = tuple(float(c) for c in con["type_caps"])
        f = lambda k: np.asarray(arrays[k], dtype=float)
        self._tw = f("wave")
        self._t_med, self._t_con, self._t_nlr = f("median"), f("continuum"), f("narrow")
        self._t_dp, self._t_dw = f("peaky") - self._t_med, f("windy") - self._t_med
        self._zlum, self._lumval = f("zlum"), f("lumval")
        #: rest-frame range [AA] outside which this component emits nothing
        self.valid_wave = (float(self._tw[0]), float(self._tw[-1]))

        lo, hi = self.valid_wave
        b1, b3 = self.plbrk1, self.plbrk3
        self._pl_pieces = [(a, b, k) for a, b, k in ((lo, min(b3, hi), 3),
                                                      (max(b3, lo), min(b1, hi), 1),
                                                      (max(b1, lo), hi, 2)) if b > a]
        self._pt_5500 = self._point(5500.0)

        self.channel = channel
        self.channels = {channel: ChannelInfo("continuum", False)}
        self.parameters = [
            Parameter("log_lagn_5500", -10.0, "log10 Lsun",
                      "lambda L_lambda(5500 AA) of the pre-line continuum (power law + "
                      "hot dust)", amplitude="log10"),
            Parameter("agn_alpha_nu_blue", float(par["plslp1"]), "",
                      "F_nu ~ nu^alpha blueward of plbrk1 (QSOGen plslp1)"),
            Parameter("agn_alpha_nu_red", float(par["plslp2"]), "",
                      "F_nu ~ nu^alpha redward of plbrk1 (QSOGen plslp2)")]
        if self.hot_dust:
            self.parameters += [
                Parameter("agn_tbb", float(par["tbb"]), "K", "hot-dust temperature"),
                Parameter("agn_bbnorm", float(par["bbnorm"]), "",
                          "hot-dust F_nu(2 um) / power-law F_nu(5500 AA)")]
        if self.lines:
            self.parameters += [
                Parameter("agn_line_scale", abs(float(par["scal_emline"])), "",
                          "line-template scaling (QSOGen |scal_emline|)"),
                Parameter("agn_scal_halpha", float(par["scal_halpha"]), "",
                          "extra line scaling over 6000-7000 AA"),
                Parameter("agn_scal_lya", float(par["scal_lya"]), "",
                          "extra line scaling below 1350 AA")]
            if self.narrow_lines:
                self.parameters.append(Parameter("agn_scal_nlr", float(par["scal_nlr"]), "",
                                                 "narrow-line template scaling"))
            if self.M_i is None and self.emline_type is None:
                self.parameters.append(Parameter(
                    "zred", 0.0, "", "redshift (selects M_i from QSOGen's M_i(z) table)",
                    shared=True))
        self.provides = ["agn_log_l5500", "agn_lbol_disk"]

    # --- helpers -------------------------------------------------------------
    def _ruv(self, w):
        """Log-wavelength pieces of the power law: ln P = s2 r + s1 u + s3 v."""
        w = np.asarray(w, dtype=float)
        b1, b3 = self.plbrk1, self.plbrk3
        return (np.log(np.maximum(w, b1) / self.wavnrm), np.log(np.clip(w, b3, b1) / b1),
                np.log(np.minimum(w, b3) / b3))

    def _point(self, w):
        """Static terms of the continuum at one wavelength."""
        r, u, v = (float(x) for x in self._ruv(w))
        return (r, u, v, self.hc_over_k / w, -3.0 * np.log(w / self.bb_wnorm))

    @staticmethod
    def _continuum_at(pt, s1, s2, s3, bb, xp):
        r, u, v, hck, m3 = pt
        out = xp.exp(s2 * r + s1 * u + s3 * v)
        if bb is not None:
            T, bbn, ln_bb0 = bb
            out = out + bbn * xp.exp(m3 - _ln_expm1(hck / T, xp) + ln_bb0)
        return out

    def _grid_anchors(self, wave):
        """Grid points nearest QSOGen's window edges and 5500 AA, on the full grid.

        A trimmed copy of the model (``ModelComponents.restrict_wave``, a subset of
        the full grid) keeps the full grid's anchors, so window membership and the
        intensity-mode anchor do not change on trimming.
        """
        prev = getattr(self, "_anchors", None)
        if (prev is not None and len(wave) <= len(prev["grid"])
                and np.all(np.isin(wave, prev["grid"]))):
            return prev
        near = lambda x: float(wave[int(np.argmin(np.abs(wave - x)))])
        self._anchors = {"grid": wave.copy(), "ha_lo": near(self.halpha_window[0]),
                         "ha_hi": near(self.halpha_window[1]), "lya": near(self.lya_edge),
                         "w5500": near(self.wavnrm_lines)}
        return self._anchors

    def _check_companions(self, model):
        present = {}
        for c in model.components:
            if c is not self:
                present.setdefault(type(c).__name__, []).append(c.name)
        for cls, (needs_lines, why) in _QSOGEN_DUPLICATES.items():
            if cls in present and (self.lines or not needs_lines):
                raise ValueError(f"{self.name}: {present[cls]} ({cls}) duplicates part of "
                                 f"the QSOGen SED ({why}); remove it")
        if "AGNLines" in present and self.lines and self.narrow_lines:
            raise ValueError(
                f"{self.name}: the QSOGen templates contain the narrow lines; use "
                f"QSOGenAGN(narrow_lines=False) (QSOGen scal_nlr = 0) to model them with "
                f"{present['AGNLines']} (AGNLines) instead")
        torus = present.get("AGNTorus", []) + present.get("AGNTorusTable", [])
        if torus and self.hot_dust:
            import warnings
            warnings.warn(f"{self.name}: the QSOGen hot-dust blackbody models the inner "
                          f"torus; {torus} add torus emission too (hot_dust=False avoids "
                          f"counting the hot dust twice)")

    def line_type(self, zred=None):
        """QSOGen's line type ``t`` (before the caps) at ``zred`` (numpy)."""
        if self.emline_type is not None:
            return self.emline_type
        if self.M_i is not None:
            m_i = self.M_i
        else:
            if zred is None:
                raise ValueError("zred is needed for the M_i(z) rule")
            m_i = float(np.interp(max(float(zred), self.z_min), self._zlum, self._lumval))
        return (m_i - self.benorm) * self.beslope

    def describe(self):
        mode = (f"t = {self.emline_type:g}" if self.emline_type is not None else
                f"M_i = {self.M_i:g}" if self.M_i is not None else "M_i(z) table")
        return (f"QSOGen quasar SED (lines={self.lines}, hot_dust={self.hot_dust}, "
                f"narrow_lines={self.narrow_lines}, {self.line_scaling} scaling, {mode}); "
                f"zero outside {self.valid_wave[0]:.1f}-{self.valid_wave[1]:.0f} AA; "
                f"table {str(self.table_hash)[:12]}")

    # --- lifecycle -----------------------------------------------------------
    def setup(self, model):
        wave = np.asarray(model.wave, dtype=float)
        self._check_companions(model)
        anchors = self._grid_anchors(wave)
        lo, hi = self.valid_wave
        self._support = ((wave >= lo) & (wave <= hi)).astype(float)
        self._r, self._u, self._v = self._ruv(wave)
        self._hck_wave = self.hc_over_k / wave
        self._m3_ln_wave = -3.0 * np.log(wave / self.bb_wnorm)
        if not self.lines:
            return
        tw = self._tw
        interp = lambda fp: np.interp(wave, tw, fp)          # QSOGen's convention
        self._i_med, self._i_dp, self._i_dw = (interp(self._t_med), interp(self._t_dp),
                                               interp(self._t_dw))
        self._i_nlr, self._i_con = interp(self._t_nlr), interp(self._t_con)

        # negative-dip clipping on the template grid, then the same linear map:
        # I(clip_W(B)) = I(B) + I(c), c = max(-B, 0) on the window samples W
        in_w = np.zeros(len(tw), dtype=bool)
        for a, b in self.dip_windows:
            in_w |= (tw > a) & (tw < b)
        idx = np.flatnonzero(in_w)
        n_w = len(idx)
        self._w_med, self._w_dp, self._w_dw, self._w_nlr = (
            self._t_med[idx], self._t_dp[idx], self._t_dw[idx], self._t_nlr[idx])
        k = np.clip(np.searchsorted(tw, wave, side="right") - 1, 0, len(tw) - 2)
        frac = np.clip((wave - tw[k]) / (tw[k + 1] - tw[k]), 0.0, 1.0)
        pos = np.full(len(tw), n_w)
        pos[idx] = np.arange(n_w)
        aff = (pos[k] < n_w) | (pos[k + 1] < n_w)
        self._dip_j = np.flatnonzero(aff)
        self._dip_left, self._dip_right = pos[k][aff], pos[k + 1][aff]
        self._dip_frac = frac[aff]

        # window scalings on the model grid (QSOGen: half-open index slices)
        self._m_ha = ((wave >= anchors["ha_lo"]) & (wave < anchors["ha_hi"])).astype(float)
        self._m_lya = (wave < anchors["lya"]).astype(float)
        if self.line_scaling == "intensity":
            w5 = anchors["w5500"]
            self._pt_anchor = self._point(w5)
            self._con_anchor = float(np.interp(w5, tw, self._t_con))
            self._g = (wave / w5)**2                     # F_lambda anchor -> L_nu

    def _line_type_xp(self, p, xp):
        if self.emline_type is not None:
            return self.emline_type
        if self.M_i is not None:
            m_i = self.M_i
        else:
            z = xp.maximum(p["zred"], self.z_min)
            m_i = xp.interp(z, self.const("_zlum", xp), self.const("_lumval", xp))
        return (m_i - self.benorm) * self.beslope

    def _lines(self, p, xp):
        """QSOGen's line-template mixture on the model grid, (1 or n_pix, n_wave)."""
        c = lambda k: self.const(k, xp)
        t = self._line_type_xp(p, xp)
        a = xp.clip(t, 0.0, self.type_caps[0])
        b = xp.clip(-t, 0.0, self.type_caps[1])
        nl = (p["agn_scal_nlr"] - 1.0)[:, None] if self.narrow_lines else -1.0
        lin = (c("_i_med") + a * c("_i_dp") + b * c("_i_dw"))[None, :] + nl * c("_i_nlr")[None, :]
        if len(self._dip_j):
            bw = (c("_w_med") + a * c("_w_dp") + b * c("_w_dw"))[None, :] + nl * c("_w_nlr")[None, :]
            cw = xp.maximum(-bw, 0.0)
            cpad = xp.concatenate([cw, xp.zeros((cw.shape[0], 1), dtype=cw.dtype)], axis=1)
            f = c("_dip_frac")[None, :]
            corr = (1.0 - f) * cpad[:, self._dip_left] + f * cpad[:, self._dip_right]
            lin = _add_columns(lin, self._dip_j, corr, xp)
        return lin

    def _pl_integral(self, s1, s2, s3, xp):
        """int P(lambda) dnu over the template range [Hz] (analytic, per pixel)."""
        slope = {1: s1, 2: s2, 3: s3}
        total = 0.0
        for a, b, k in self._pl_pieces:
            r, u, v = (float(x) for x in self._ruv(a))
            ln_pa = s2 * r + s1 * u + s3 * v
            ln_ba = float(np.log(b / a))
            x = (slope[k] - 1.0) * ln_ba
            small = xp.abs(x) < 1e-4                 # series of expm1(x)/x, error < x^3/24
            xs = xp.where(small, 1.0, x)
            e = xp.where(small, 1.0 + x / 2.0 + x * x / 6.0, xp.expm1(xs) / xs)
            total = total + xp.exp(ln_pa) / a * ln_ba * e
        return lightspeed * total

    def __call__(self, p, q, ctx, xp):
        c = lambda k: self.const(k, xp)
        log_l = p["log_lagn_5500"]
        s1, s2 = -p["agn_alpha_nu_blue"], -p["agn_alpha_nu_red"]
        s3 = s1 - self.plstep
        cont = xp.exp(s2[:, None] * c("_r")[None, :] + s1[:, None] * c("_u")[None, :]
                      + s3[:, None] * c("_v")[None, :])
        bb = None
        if self.hot_dust:
            T = p["agn_tbb"]
            bbn = xp.maximum(p["agn_bbnorm"], 0.0)          # QSOGen adds it only if > 0
            ln_bb0 = _ln_expm1(self.hc_over_k / self.bb_wnorm / T, xp)
            bb = (T, bbn, ln_bb0)
            x = c("_hck_wave")[None, :] / T[:, None]
            cont = cont + bbn[:, None] * xp.exp(c("_m3_ln_wave")[None, :] - _ln_expm1(x, xp)
                                                + ln_bb0[:, None])
        c5500 = self._continuum_at(self._pt_5500, s1, s2, s3, bb, xp)
        amp = xp.exp(log_l * LN10 + _LN_5500_OVER_C) / c5500    # L_nu per unit shape

        if self.lines:
            lin = self._lines(p, xp)
            scale = (xp.abs(p["agn_line_scale"])[:, None]
                     * (1.0 + (xp.abs(p["agn_scal_halpha"]) - 1.0)[:, None] * c("_m_ha")[None, :])
                     * (1.0 + (xp.abs(p["agn_scal_lya"]) - 1.0)[:, None] * c("_m_lya")[None, :]))
            if self.line_scaling == "ew":
                lnu = cont * xp.maximum(1.0 + scale * lin / c("_i_con")[None, :], 0.0)
            else:
                ca = self._continuum_at(self._pt_anchor, s1, s2, s3, bb, xp)
                lnu = xp.maximum(cont + scale * lin * c("_g")[None, :]
                                 * (ca / self._con_anchor)[:, None], 0.0)
        else:
            lnu = cont
        lnu = amp[:, None] * lnu * c("_support")[None, :]

        quantities = {"agn_log_l5500": log_l}
        if "agn_lbol_disk" in getattr(self, "consumed", ()):
            quantities["agn_lbol_disk"] = amp * self._pl_integral(s1, s2, s3, xp)
        return Output(continuum_lin={self.channel: lnu}, quantities=quantities)


class AGNScatteredLight(Stage):
    """Scattered quasar light: an unattenuated grey copy of the pixel's intrinsic AGN.

    The blue component of Stepney et al. (2024, arXiv:2408.10403, model 3.2.1), which
    fits a reddened quasar as ``F = F_int 10^(-0.4 k(lambda) E(B-V)) + f_UV F_int``.
    Here, per pixel and in the rest frame::

        L_nu,scat(lambda) = f_scat * sum_c L_nu,c(lambda),   c in source_channels

    with ``f_scat = 10**log_agn_f_scat`` (default) or ``agn_f_scat``, ``L_nu,c`` the pixel's AGN channels as their emitters produced them (before
    any dust), in a new channel ``agn_scattered``. Strictly co-spatial: pixel j's
    scattered light is a fraction of pixel j's AGN and lives nowhere else. Grey (the
    same fraction at every wavelength, as in the paper, which keeps the disk shape).

    * No dust screen applies to ``agn_scattered`` by default
      (``DEFAULT_CHANNEL_SCREENS``), as in the paper; it is therefore not part of
      ``L_absorbed`` (scattering is not absorption). Host dust on the scattered
      light is a choice the paper does not make:
      ``DustAttenuation(channel_screens={"agn_scattered": ("diffuse",)})``; it then
      counts in ``L_absorbed`` like every attenuated channel.
    * IGM absorption (a stage after this one) applies to it like to every channel.
    * With :class:`QSOGenAGN` the default source ``agn`` is the whole QSOGen SED
      (power law, hot dust, broad and narrow lines, Fe II, Balmer continuum), i.e.
      the paper's copy of the intrinsic SED. With the modular AGN components, list
      the continuum channels to scatter, e.g. ``("agn", "agn_feii", "agn_balmer")``;
      line channels (:class:`AGNBroadLines`) are not supported.
    * ``Screen.f_unobscured`` gives ``f + (1-f) e^-tau`` per screen. For an AGN
      behind a single screen that is this model up to a renaming (amplitude x
      ``1 + f``, ``f -> f / (1 + f)``); behind the default two screens (``diffuse``
      and ``agn``) the two forms differ. This component is the paper's form.

    Must come before every other stage in the component list: it copies the
    channels before dust and IGM.

    Parameters
    ----------
    source_channels : str or tuple of str
        Continuum channels of the intrinsic AGN (default ``("agn",)``).
    channel : str
        Output channel (default ``"agn_scattered"``). Another name needs its own
        ``DustAttenuation(channel_screens=...)`` entry, else the diffuse screen
        applies (with a warning).
    fraction : {"log", "linear"}
        ``"log"`` (default): parameter ``log_agn_f_scat`` = log10 of the scattered
        fraction (the paper's ``f_UV``; 4.5e-4 for ULASJ2315+0143), default -10
        (negligible). A TopHat prior on it is log-uniform in the fraction, keeps
        exact prior draws available (they need Uniform/TopHat priors), gives the
        sampler a coordinate in decades and a ContinuityPrior a width in dex;
        ``LogUniform`` on the linear fraction would lose all three.
        ``"linear"``: parameter ``agn_f_scat``, the fraction itself, default 0 (no
        scattered light). Either prior is the user's.
    """

    def __init__(self, source_channels=("agn",), channel="agn_scattered",
                 fraction="log", name="agn_scattered"):
        super().__init__(name=name)
        if isinstance(source_channels, str):
            source_channels = (source_channels,)
        self.source_channels = tuple(source_channels)
        if not self.source_channels:
            raise ValueError("source_channels must name at least one channel")
        if channel in self.source_channels:
            raise ValueError(f"output channel '{channel}' is also a source channel")
        if fraction not in ("linear", "log"):
            raise ValueError("fraction must be 'linear' or 'log'")
        self.fraction = fraction
        self.channel = channel
        self.channels = {channel: ChannelInfo("continuum", False)}
        doc = ("scattered fraction of the intrinsic AGN spectrum (grey, unattenuated; "
               "Stepney+24 f_UV)")
        self.parameters = [Parameter("agn_f_scat", 0.0, "", doc) if fraction == "linear"
                           else Parameter("log_agn_f_scat", -10.0, "log10", "log10 " + doc)]

    def setup(self, model):
        names = [c.name for c in model.components]
        for ch in self.source_channels:
            if ch not in model.channels:
                raise ValueError(f"{self.name}: source channel '{ch}' is not produced by any "
                                 f"component; channels: {list(model.channels)}")
            owner, info = model.channels[ch]
            if owner == self.name:
                raise ValueError(f"{self.name}: cannot scatter its own channel '{ch}'")
            if info.kind != "continuum":
                raise NotImplementedError(
                    f"{self.name}: '{ch}' is a line channel; only continuum channels "
                    "can be scattered")
            if info.attenuated:
                raise ValueError(f"{self.name}: '{ch}' is attenuated by its emitter; the "
                                 "scattered copy needs the intrinsic spectrum")
        me = names.index(self.name)
        early = [c.name for c in model.components[:me] if c.kind == "stage"]
        if early:
            raise ValueError(f"{self.name}: stages {early} come before it; put it before "
                             "every other stage (it copies the intrinsic AGN channels)")

    def __call__(self, p, q, ctx, xp):
        missing = [ch for ch in self.source_channels if ch not in ctx.continuum]
        if missing:
            raise RuntimeError(f"{self.name}: channels {missing} not evaluated before it "
                               "(their emitter runs after a stage)")
        total = None
        for ch in self.source_channels:
            v = ctx.lin(ch)
            total = v if total is None else total + v
        f = (p["agn_f_scat"] if self.fraction == "linear"
             else xp.exp(p["log_agn_f_scat"] * LN10))
        return Output(continuum_lin={self.channel: f[:, None] * total})

    def describe(self):
        par = "agn_f_scat" if self.fraction == "linear" else "10**log_agn_f_scat"
        return (f"{par} x intrinsic {' + '.join(self.source_channels)} -> "
                f"'{self.channel}' (grey; Stepney+24)")
