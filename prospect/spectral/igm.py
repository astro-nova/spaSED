"""Madau (1995) IGM absorption as a stage (xp port of ``fake_fsps.add_igm``)."""

import numpy as np

from .base import Stage, Parameter, Output

__all__ = ["madau95_tau", "IGMAbsorption"]

_LYLIM = 911.75
_LYW = np.array([1215.67, 1025.72, 972.537, 949.743, 937.803, 930.748,
                 926.226, 923.150, 920.963, 919.352, 918.129, 917.181,
                 916.429, 915.824, 915.329, 914.919, 914.576])
_LYC = np.array([0.0036, 0.0017, 0.0011846, 0.0009410, 0.0007960, 0.0006967,
                 0.0006236, 0.0005665, 0.0005200, 0.0004817, 0.0004487,
                 0.0004200, 0.0003947, 0.000372, 0.000352, 0.0003334,
                 0.00031644])


def madau95_tau(wave_rest, zred, xp=np):
    """IGM optical depth at rest wavelengths ``wave_rest`` for a source at ``zred``."""
    lam = xp.asarray(np.asarray(wave_rest, dtype=float)) * (1 + zred)
    tau = xp.zeros_like(lam)
    for lw, c in zip(_LYW, _LYC):
        inside = (lam >= lw) & (lam <= lw * (1 + zred))
        tau = tau + xp.where(inside, c * (lam / lw)**3.46, 0.0)
    xem = 1.0 + zred
    xc = xp.clip(lam / _LYLIM, 1.0, None)
    xc = xp.minimum(xc, xem)
    tc = 0.25 * xc**3 * (xem**0.46 - xc**0.46)
    tc = tc + 9.4 * xc**1.5 * (xem**0.18 - xc**0.18)
    tc = tc - 0.7 * xc**3 * (xc**-1.32 - xem**-1.32)
    tc = tc - 0.023 * (xem**1.68 - xc**1.68)
    return tau + tc


class IGMAbsorption(Stage):
    """Apply Madau95 IGM absorption to selected channels.

    Parameters
    ----------
    channels : list of str or None
        Channels to absorb.  ``None`` = every channel that is not flagged as
        pre-attenuated by its emitter (an emulator trained with IGM should be
        flagged, or excluded here).
    """

    def __init__(self, channels=None, name="igm"):
        super().__init__(name=name)
        self.channels_to_absorb = channels
        self.parameters = [Parameter("zred", 0.0, shared=True),
                           Parameter("igm_factor", 1.0, "", "scales tau_IGM")]

    def setup(self, model):
        if self.channels_to_absorb is None:
            self._chans = [ch for ch, (_, info) in model.channels.items()
                           if not info.attenuated]
        else:
            self._chans = list(self.channels_to_absorb)

    def __call__(self, p, q, ctx, xp):
        out = Output()
        zred, fac = p["zred"], p["igm_factor"][:, None]
        for ch in self._chans:
            if ch in ctx.continuum:
                tau = madau95_tau(ctx.wave, zred, xp)[None, :]
                if ctx.is_log[ch]:
                    out.continuum[ch] = ctx.continuum[ch] - fac * tau
                else:
                    out.continuum_lin[ch] = ctx.continuum[ch] * xp.exp(-fac * tau)
            elif ch in ctx.lines:
                tau = madau95_tau(ctx.line_wave(ch), zred, xp)[None, :]
                out.lines[ch] = ctx.lines[ch] * xp.exp(-fac * tau)
        return out
