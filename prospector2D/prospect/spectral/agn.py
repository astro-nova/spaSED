"""AGN accretion disk and narrow-line emission as separable emitters.

``AGNDisk``
    Temple et al. (2021) 3-piece power law, as used for the Prospector AGN
    continuum of Wang et al. (2024) (``prospect.sources.agnssp_basis``), or a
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
    as in ``prospect.models.sedmodel.AGNSpecModel``.  Normalisations:

    * ``"absolute"`` (default): ``log_lhbeta_agn`` = log10(L_Hbeta / Lsun).
    * ``"mass"`` (Prospector): ``agn_elum`` in Lsun(Hbeta) per Msun formed.
    * ``"disk"``: ``log_hbeta_to_l5500`` = log10(L_Hbeta / lambda L_lambda(5500)),
      tied to ``AGNDisk`` through the ``agn_log_l5500`` quantity.

    Channel ``agn_lines`` is left unattenuated by default, like Prospector.
"""

import os

import numpy as np

from .base import Emitter, Parameter, ChannelInfo, Output, LN10, LN_FLOOR
from ..sources.constants import lightspeed

__all__ = ["AGNDisk", "AGNLines", "AGNTorus", "RICHARDSON14_LINES",
           "temple21_template", "DEFAULT_TORUS_TABLE"]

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
    template : {"temple21", "powerlaw"}
        ``powerlaw``: L_nu ~ nu^agn_alpha_nu (parameter, default -0.44).
    amplitude : {"linear", "log"}
        For ``galaxy_5500``: fit ``fagn_bbb`` or ``log_fagn_bbb``.
    channel : str
    """

    def __init__(self, normalization="absolute", template="temple21",
                 amplitude="linear", channel="agn", name="agn_disk"):
        super().__init__(name=name)
        if normalization not in ("absolute", "galaxy_5500"):
            raise ValueError("normalization must be 'absolute' or 'galaxy_5500'")
        if template not in ("temple21", "powerlaw"):
            raise ValueError("template must be 'temple21' or 'powerlaw'")
        self.normalization, self.template, self.amplitude = normalization, template, amplitude
        self.channel = channel
        self.channels = {channel: ChannelInfo("continuum", False)}
        if normalization == "absolute":
            self.parameters = [Parameter("log_lagn_5500", -10.0, "log10 Lsun",
                                         "AGN lambda L_lambda at 5500 AA")]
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
        self.provides = ["agn_log_l5500"]

    def setup(self, model):
        wave = model.wave
        if self.template == "temple21":
            tw, tf = temple21_template()
            # same window Prospector (agnssp_basis) uses for the 5500 AA ratio
            norm = np.mean(np.interp(np.linspace(5480, 5520, 41), tw, tf))
            shape = np.interp(wave, tw, tf, left=0.0, right=0.0) / norm
            self._ln_shape = np.log(np.maximum(shape, np.exp(LN_FLOOR)))
        self._ln_x = np.log(wave / 5500.0)

    def __call__(self, p, q, ctx, xp):
        if self.normalization == "absolute":
            log_l = p["log_lagn_5500"]
            ln_l5500 = log_l * LN10 + _LN_5500_OVER_C          # ln L_nu(5500) [Lsun/Hz]
        else:
            if self.amplitude == "log":
                ln_f = p["log_fagn_bbb"] * LN10
            else:
                ln_f = xp.log(xp.maximum(p["fagn_bbb"], 1e-30))
            ln_l5500 = ln_f + q["ln_L5500_intrinsic"]
            log_l = (ln_l5500 - _LN_5500_OVER_C) / LN10
        if self.template == "temple21":
            shape = self.const("_ln_shape", xp)[None, :]
        else:
            shape = -p["agn_alpha_nu"][:, None] * self.const("_ln_x", xp)[None, :]
        ln = xp.maximum(ln_l5500[:, None] + shape, LN_FLOOR)
        return Output(continuum={self.channel: ln},
                      quantities={"agn_log_l5500": log_l})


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
                                         "AGN narrow-line Hbeta luminosity")]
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
                                         "torus bolometric luminosity")]
        elif normalization == "fagn":
            self.parameters = [Parameter("fagn", 1e-5, "",
                                         "L_torus / L_bol of the stars (FSPS)")]
            self.requires = ["L_bol_star"]
        else:
            raise ValueError("normalization must be 'absolute' or 'fagn'")
        self.parameters.append(Parameter("agn_tau", 20.0, "",
                                         "torus optical depth (5-150)"))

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
        if self.normalization == "absolute":
            lbol = 10**p["log_ltorus"]
        else:
            lbol = p["fagn"] * q["L_bol_star"]
        return Output(continuum_lin={self.channel: shape * lbol[:, None]})
