"""Dust attenuation as a separate stage applied to emitter channels.

Curves are xp ports of ``prospect.sources.fake_fsps.attenuate`` (i.e. FSPS
``dust_type`` 0, 2, 4, 6).  An attenuation *screen* is ``tau(lambda) =
tau_V * k(lambda; index)``; a channel's transmission is the product of its
screens.  Default screens mirror FSPS / Prospector:

* ``diffuse`` : ``dust2`` with the chosen curve and ``dust_index``
* ``birth``   : ``dust1 = dust_ratio * dust2`` (or a free ``dust1``), power law
  with ``dust1_index`` (FSPS default -1), young (< 10 Myr) channels only
* ``agn``     : ``dust4`` power law with ``dust4_index`` (Prospector
  ``dust4_type=1``: extra AGN reddening on top of ``dust2``)

Adding a curve is one function ``k(wave, index, xp)`` in ``CURVES``.
"""

import warnings
from dataclasses import dataclass

import numpy as np

from .base import Stage, Parameter, Output, matmul

__all__ = ["CURVES", "Screen", "DustAttenuation", "DEFAULT_CHANNEL_SCREENS",
           "calzetti00_static", "curve_tau"]

_LAMV = 5500.0


def calzetti00_static(wave):
    """Calzetti (2000) k(lambda)/R_V as coded in FSPS, clipped at 0."""
    lam = np.asarray(wave, dtype=float)
    x = 1e4 / lam
    red = 1.17 * (-1.857 + 1.04 * x) + 1.78
    blue = 1.17 * (-2.156 + 1.509 * x - 0.198 * x**2 + 0.011 * x**3) + 1.78
    cal = np.where(lam > 6300.0, red, blue) / 0.44 / 4.05
    return np.clip(cal, 0.0, None)


def _drude_static(wave, lam_uv=2175.0, dlam=350.0):
    lam = np.asarray(wave, dtype=float)
    return (lam * dlam)**2 / ((lam**2 - lam_uv**2)**2 + (lam * dlam)**2)


def _reddy15_static(wave):
    lam = np.asarray(wave, dtype=float)
    out = np.zeros_like(lam)
    w1, w2 = np.abs(lam - 1500).argmin(), np.abs(lam - 6000).argmin()
    x = lam[w1:w2] / 1e4
    out[w1:w2] = -5.726 + 4.004 / x - 0.525 / x**2 + 0.029 / x**3 + 2.505
    out[:w1] = out[w1] if w2 > w1 else 0.0
    w1, w2 = np.abs(lam - 6000).argmin(), np.abs(lam - 28500).argmin()
    x = lam[w1:w2] / 1e4
    out[w1:w2] = (-2.672 - 0.010 / x + 1.532 / x**2 - 0.412 / x**3
                  + 2.505 - 0.036221981)
    return out / 2.505


def _powerlaw(wave, index, xp):
    lnx = xp.asarray(np.log(np.asarray(wave, dtype=float) / _LAMV))
    if index is None:
        return xp.ones_like(lnx)
    return xp.exp(index[..., None] * lnx)


def _kc13(wave, index, xp):
    """Kriek & Conroy (2013): Calzetti x power law + index-dependent 2175 bump."""
    cal = xp.asarray(calzetti00_static(wave))
    drude = xp.asarray(_drude_static(wave))
    eb = 0.85 - 1.9 * index
    return (cal + eb[..., None] * drude / 4.05) * _powerlaw(wave, index, xp)


def _calzetti(wave, index, xp):
    return xp.asarray(calzetti00_static(wave))


def _reddy(wave, index, xp):
    return xp.asarray(_reddy15_static(wave))


#: name -> (k(wave, index, xp), uses_index)
CURVES = {
    "power_law": (_powerlaw, True),     # FSPS dust_type 0
    "calzetti": (_calzetti, False),     # FSPS dust_type 2
    "kc13": (_kc13, True),              # FSPS dust_type 4 (Prospector-alpha)
    "reddy": (_reddy, False),           # FSPS dust_type 6
}


def curve_tau(curve, wave, tau_v, index, xp):
    """tau(lambda) for per-pixel ``tau_v`` (n_pix,) -> (n_pix, n_wave)."""
    func, uses_index = CURVES[curve]
    k = func(wave, index if uses_index else None, xp)
    if k.ndim == 1:
        k = k[None, :]
    return tau_v[:, None] * k


@dataclass
class Screen:
    """One attenuating screen.

    tau : str or callable
        Parameter name for tau_V, or ``f(p, xp) -> (n_pix,)``.
    curve : str
        Key of ``CURVES``.
    index : str, float or None
        Parameter name or constant for the curve's power-law index.
    params : tuple of Parameter
        Parameters to declare (defaults for ``tau``/``index`` names).
    """
    tau: object
    curve: str = "power_law"
    index: object = None
    params: tuple = ()


DEFAULT_CHANNEL_SCREENS = {
    "stellar_young": ("diffuse", "birth"),
    "stellar_old": ("diffuse",),
    "neb_young": ("diffuse", "birth"),
    "neb_old": ("diffuse",),
    "nebc_young": ("diffuse", "birth"),
    "nebc_old": ("diffuse",),
    "stellar_nosplit": ("diffuse",),   # intrinsic emulator without young/old split
    "agn": ("diffuse", "agn"),
    "agn_torus": ("diffuse",),         # FSPS: torus seen through dust2
    "agn_lines": (),          # Prospector adds AGN lines unattenuated
}


class DustAttenuation(Stage):
    """Attenuate intrinsic channels with FSPS-style screens.

    Parameters
    ----------
    curve : str
        Curve for the ``diffuse`` screen (``"kc13"`` = Prospector-alpha).
    birth : {"ratio", "dust1"}
        ``dust1 = dust_ratio * dust2`` (Prospector-alpha / the stock emulator)
        or a free ``dust1`` parameter.
    channel_screens : dict, optional
        Overrides of ``DEFAULT_CHANNEL_SCREENS``, channel -> tuple of screens.
        Channels not listed and not pre-attenuated get ``("diffuse",)``.
    screens : dict, optional
        Extra or replacement ``Screen`` definitions, e.g. a separate AGN
        diffuse screen ``{"diffuse_agn": Screen("dust2_agn", "kc13", "dust_index")}``.
    energy_balance : list of str, optional
        Channels whose absorbed luminosity counts in ``L_absorbed`` (the input
        of ``DustEmission``).  Default: every channel this stage attenuates.

    Provides ``L_absorbed`` (Lsun, per pixel; only computed if some component
    uses it) and ``tau_diffuse`` (callable ``wave -> (n_pix, n_wave)`` optical
    depth of the diffuse screen, used for dust self-absorption).
    """

    def __init__(self, curve="kc13", birth="ratio", channel_screens=None,
                 screens=None, energy_balance=None, name="dust"):
        super().__init__(name=name)
        self.provides = ["L_absorbed", "tau_diffuse"]
        self.energy_balance = energy_balance
        if curve not in CURVES:
            raise ValueError(f"Unknown curve {curve!r}; options: {list(CURVES)}")
        if birth == "ratio":
            birth_screen = Screen(lambda p, xp: p["dust_ratio"] * p["dust2"],
                                  "power_law", "dust1_index",
                                  params=(Parameter("dust_ratio", 1.0, "", "tau_1 / tau_2"),))
        elif birth == "dust1":
            birth_screen = Screen("dust1", "power_law", "dust1_index",
                                  params=(Parameter("dust1", 0.0, "tau_V", "birth-cloud optical depth"),))
        else:
            raise ValueError("birth must be 'ratio' or 'dust1'")
        self.screens = {
            "diffuse": Screen("dust2", curve, "dust_index" if CURVES[curve][1] else None),
            "birth": birth_screen,
            "agn": Screen("dust4", "power_law", "dust4_index"),
        }
        self.screens.update(screens or {})
        self.channel_screens = dict(DEFAULT_CHANNEL_SCREENS)
        self.channel_screens.update(channel_screens or {})
        defaults = {"dust2": 0.0, "dust_index": 0.0, "dust1_index": -1.0,
                    "dust4": 0.0, "dust4_index": -0.8}
        declared = {}
        for s in self.screens.values():
            for spec in s.params:
                declared[spec.name] = spec
            for key in (s.tau, s.index):
                if isinstance(key, str) and key not in declared:
                    declared[key] = Parameter(key, defaults.get(key, 0.0))
        self.parameters = list(declared.values())
        self._apply = {}
        self._static = {}

    def setup(self, model):
        self._apply = {}
        for ch, (cname, info) in model.channels.items():
            if ch in self.channel_screens:
                scr = tuple(self.channel_screens[ch])
            elif info.attenuated:
                continue
            else:
                warnings.warn(f"DustAttenuation: channel '{ch}' has no screen "
                              f"mapping; applying ('diffuse',)")
                scr = ("diffuse",)
            unknown = [s for s in scr if s not in self.screens]
            if unknown:
                raise ValueError(f"Unknown screens {unknown} for channel {ch}")
            if scr:
                self._apply[ch] = scr
        self._model = model
        from .dust_emission import _nu_weights
        self._w_nu = _nu_weights(model.wave)
        eb = self.energy_balance
        self._eb = set(self._apply) if eb is None else set(eb) & set(self._apply)

    def _tau(self, screen_name, wave, p, xp):
        s = self.screens[screen_name]
        tau_v = s.tau(p, xp) if callable(s.tau) else p[s.tau]
        if isinstance(s.index, str):
            index = p[s.index]
        elif s.index is None:
            index = None
        else:
            index = xp.full(tau_v.shape, float(s.index))
        return curve_tau(s.curve, wave, tau_v, index, xp)

    def __call__(self, p, q, ctx, xp):
        out = Output()
        cache = {}
        need_labs = "L_absorbed" in getattr(self, "consumed", ())
        labs = 0.0
        trans_cache = {}

        def transmission(scr, key, wave):
            """Product of per-screen transmissions, each exp(-tau) computed once."""
            t = None
            for s in scr:
                if (s, key) not in trans_cache:
                    if (s, key) not in cache:
                        cache[(s, key)] = self._tau(s, wave, p, xp)
                    trans_cache[(s, key)] = xp.exp(-cache[(s, key)])
                t = trans_cache[(s, key)] if t is None else t * trans_cache[(s, key)]
            return t

        for ch, scr in self._apply.items():
            if ch in ctx.continuum:
                key, wave, is_cont = "__cont__", ctx.wave, True
            elif ch in ctx.lines:
                key, wave, is_cont = ch, ctx.line_wave(ch), False
            else:
                continue
            if is_cont and ctx.is_log[ch]:
                tau = 0.0
                for s in scr:
                    if (s, key) not in cache:
                        cache[(s, key)] = self._tau(s, wave, p, xp)
                    tau = tau + cache[(s, key)]
                out.continuum[ch] = ctx.continuum[ch] - tau
                if need_labs and ch in self._eb:
                    labs = labs + matmul(ctx.lin(ch) * (1 - xp.exp(-tau)),
                                         self.const("_w_nu", xp), xp)
            elif is_cont:
                trans = transmission(scr, key, wave)
                att = ctx.continuum[ch] * trans
                out.continuum_lin[ch] = att
                if need_labs and ch in self._eb:
                    labs = labs + matmul(ctx.continuum[ch] - att,
                                         self.const("_w_nu", xp), xp)
            else:
                trans = transmission(scr, key, wave)
                out.lines[ch] = ctx.lines[ch] * trans
                if need_labs and ch in self._eb:
                    labs = labs + xp.sum(ctx.lines[ch] * (1 - trans), axis=1)
        out.quantities["L_absorbed"] = labs * xp.ones(ctx.n_pix) if need_labs else None
        out.quantities["tau_diffuse"] = lambda wave: self._tau("diffuse", wave, p, xp)
        return out

    def describe(self):
        rows = [f"{ch}: {' + '.join(s)}" for ch, s in self._apply.items()]
        return "attenuates " + ("; ".join(rows) if rows else "nothing")
