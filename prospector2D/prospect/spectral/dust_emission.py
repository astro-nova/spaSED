"""Dust emission by energy balance (Draine & Li 2007 templates, as FSPS).

The luminosity absorbed by the ``DustAttenuation`` stage, ``L_absorbed``, is
re-emitted with a DL07 spectrum ``S(lambda; qpah, Umin, gamma)``::

    S = (1 - gamma) S_delta(Umin) + gamma S_powerlaw(Umin -> 1e6)

bilinearly interpolated in ``duste_qpah`` and ``duste_umin`` (clamped, no
extrapolation).  FSPS lets the dust emission be re-absorbed by the diffuse
screen and iterates until converged; that iteration has the closed form::

    L_dust(lambda) = S(lambda) T(lambda) L_absorbed / int S T dnu,
    T = exp(-tau_diffuse)

which is what is computed here (exact, differentiable).  The templates only
start at 1 micron, as in FSPS.
"""

import os
import json

import numpy as np

from .base import Emitter, Parameter, ChannelInfo, Output, LN_FLOOR, LN10
from ..sources.constants import lightspeed

__all__ = ["DustEmission", "DEFAULT_DUST_EMISSION_TABLE"]

DEFAULT_DUST_EMISSION_TABLE = os.path.join(os.path.dirname(__file__), "data",
                                           "dust_emission_dl07.npz")


def _nu_weights(wave):
    """Trapezoid weights w such that sum(w * L_nu) = int L_nu dnu."""
    nu = lightspeed / np.asarray(wave, dtype=float)
    w = np.zeros_like(nu)
    d = np.abs(np.diff(nu))
    w[:-1] += d / 2
    w[1:] += d / 2
    return w


class DustEmission(Emitter):
    """Re-emit ``L_absorbed`` in the IR with DL07 templates (energy balance).

    Parameters: ``duste_umin`` (1.0), ``duste_qpah`` (4.0, per cent),
    ``duste_gamma`` (1e-3) -- Prospector's ``dust_emission`` defaults.
    Requires ``L_absorbed`` and ``tau_diffuse`` (from ``DustAttenuation``).
    Channel ``dust_emission`` is final (not attenuated again).  Provides
    ``log_dust_mass`` (FSPS convention, M_dust/M_H = 0.01, log10 Msun).
    """

    def __init__(self, table=None, channel="dust_emission", name="dust_emission"):
        super().__init__(name=name)
        path = table or DEFAULT_DUST_EMISSION_TABLE
        with np.load(path, allow_pickle=False) as d:
            self._twave = np.asarray(d["wave"], dtype=float)
            self._qpah = np.asarray(d["qpah"], dtype=float)
            self._umin = np.asarray(d["umin"], dtype=float)
            self._S = np.asarray(d["S"], dtype=float)          # (nq, nu, 2, n_tw)
            self.meta = json.loads(str(d["meta"])) if "meta" in d.files else {}
        self.channel = channel
        self.channels = {channel: ChannelInfo("continuum", True)}
        self.parameters = [
            Parameter("duste_umin", 1.0, "", "minimum radiation field (DL07)"),
            Parameter("duste_qpah", 4.0, "per cent", "PAH mass fraction"),
            Parameter("duste_gamma", 1e-3, "", "fraction in the power-law U component"),
        ]
        self.requires = ["L_absorbed", "tau_diffuse"]
        self.provides = ["log_dust_mass"]

    def setup(self, model):
        wave = model.wave
        if np.any(np.diff(wave) <= 0):
            raise ValueError("DustEmission needs an increasing wavelength grid")
        nq, nu_, _, ntw = self._S.shape
        flat = self._S.reshape(nq * nu_ * 2, ntw)
        # FSPS: linear interpolation onto the grid, zero blueward of 1 micron.
        # Only the IR part of the grid is ever computed.
        self._i_ir = int(np.searchsorted(wave, self._twave.min()))
        self._wave_ir = wave[self._i_ir:]
        on = np.array([np.interp(self._wave_ir, self._twave, row, left=0.0, right=0.0)
                       for row in flat])
        scale = flat.max()                                     # keep float32-friendly
        self._scale = scale
        self._S_model = (on / scale).reshape(nq * nu_, 2, len(self._wave_ir))
        self._S_native = (flat / scale).reshape(nq * nu_, 2, ntw)
        self._w_native = _nu_weights(self._twave)

    def _mix(self, table, p, xp):
        """Bilinear (qpah, Umin) interpolation and gamma mixing -> (n_pix, n)."""
        q, u = p["duste_qpah"], p["duste_umin"]
        gq, gu = xp.asarray(self._qpah), xp.asarray(self._umin)
        iq = xp.clip(xp.searchsorted(gq, q, side="right") - 1, 0, len(self._qpah) - 2)
        iu = xp.clip(xp.searchsorted(gu, u, side="right") - 1, 0, len(self._umin) - 2)
        fq = xp.clip((q - gq[iq]) / (gq[iq + 1] - gq[iq]), 0.0, 1.0)
        fu = xp.clip((u - gu[iu]) / (gu[iu + 1] - gu[iu]), 0.0, 1.0)
        g = xp.clip(p["duste_gamma"], 0.0, 1.0)
        nu_ = len(self._umin)
        out = 0.0
        for dq, wq in ((0, 1 - fq), (1, fq)):
            for du, wu in ((0, 1 - fu), (1, fu)):
                rows = table[(iq + dq) * nu_ + (iu + du)]          # (n_pix, 2, n)
                mix = (1 - g)[:, None] * rows[:, 0] + g[:, None] * rows[:, 1]
                out = out + (wq * wu)[:, None] * mix
        return out

    def __call__(self, p, q, ctx, xp):
        S_model = self._mix(self.const("_S_model", xp, lambda: self._S_model), p, xp)
        S_nat = self._mix(self.const("_S_native", xp, lambda: self._S_native), p, xp)
        w_nat = self.const("_w_native", xp)
        tau_fn = q["tau_diffuse"]
        T_nat = xp.exp(-tau_fn(self._twave))      # (n_pix, n_template_wave)
        T_ir = xp.exp(-tau_fn(self._wave_ir))
        norm_st = xp.sum(S_nat * T_nat * w_nat[None, :], axis=1)
        norm_s = xp.sum(S_nat * w_nat[None, :], axis=1)
        labs = xp.maximum(q["L_absorbed"], 0.0)
        lnu_ir = S_model * T_ir * (labs / xp.maximum(norm_st, 1e-300))[:, None]
        lnu = xp.concatenate([xp.zeros((ctx.n_pix, self._i_ir)), lnu_ir], axis=1)
        # FSPS: mdust = 3.21e-3 / (4 pi) * L_abs / int S dnu  (S in file units)
        mdust = 3.21e-3 / (4 * np.pi) * labs / (norm_s * self._scale)
        return Output(continuum_lin={self.channel: lnu},
                      quantities={"log_dust_mass": xp.log(xp.maximum(mdust, 1e-30)) / LN10})
