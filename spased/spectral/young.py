"""Young (< 10 Myr) stellar population from FSPS SSPs, per unit SFR.

The youngest stars are the hardest part of a stellar population to emulate
(fast evolution, WR phases) and the only part that sees birth-cloud dust, yet
per unit SFR their spectrum depends only on metallicity.  So it is tabulated
exactly from FSPS (``build_tables.build_young_star_table``)::

    L_young(lambda) = SFR_[0,10 Myr) * Y(lambda; logzsol)

This is used (a) by ``SpeculatorContinuum(intrinsic=True, young_split=True)``
to split an emulated total into young and old parts, and (b) as a stand-alone
emitter next to an emulator trained on the old (> 10 Myr) population only.
"""

import os
import json

import numpy as np

try:
    # NumPy 2.0+
    from numpy import trapezoid
except ImportError:
    # NumPy < 2.0
    from numpy import trapz as trapezoid

from .base import Emitter, ChannelInfo, Output, LN_FLOOR
from ..sources.constants import lightspeed

__all__ = ["YoungStarTable", "YoungStars", "DEFAULT_YOUNG_TABLE"]

DEFAULT_YOUNG_TABLE = os.path.join(os.path.dirname(__file__), "data",
                                   "young_stars_fsps_mist.npz")


class YoungStarTable:
    """``wave`` (AA), ``logzsol`` axis, ``window_yr``, ``ln_lnu`` (nZ, n_wave)
    in ln(Lsun/Hz per Msun/yr)."""

    def __init__(self, path=None):
        path = path or DEFAULT_YOUNG_TABLE
        with np.load(path, allow_pickle=False) as d:
            self.wave = np.asarray(d["wave"], dtype=float)
            self.logzsol = np.asarray(d["logzsol"], dtype=float)
            self.window_yr = np.asarray(d["window_yr"], dtype=float)
            self.ln_lnu = np.asarray(d["ln_lnu"], dtype=float)
            self.meta = json.loads(str(d["meta"])) if "meta" in d.files else {}
        self.path = path


def _z_interp(tab, grid, z, xp):
    """Linear interpolation of table rows in metallicity, clamped -> (n_pix, n_col)."""
    g = xp.asarray(grid)
    i = xp.clip(xp.searchsorted(g, z, side="right") - 1, 0, len(grid) - 2)
    f = xp.clip((z - g[i]) / (g[i + 1] - g[i]), 0.0, 1.0)
    return (1 - f)[:, None] * tab[i] + f[:, None] * tab[i + 1]


class YoungStars(Emitter):
    """Stars younger than 10 Myr, ``SFR_young[:, 0] x Y(lambda; logzsol)``.

    Requires ``sfr_young`` and ``logzsol``; channel ``stellar_young`` is
    intrinsic (dust applied by ``DustAttenuation``: birth cloud + diffuse).
    Provides ``L_bol_young`` (Lsun, all wavelengths, including the ionising
    part blueward of the model grid).
    """

    def __init__(self, table=None, channel="stellar_young", name="young_stars"):
        super().__init__(name=name)
        self.table = table if isinstance(table, YoungStarTable) else YoungStarTable(table)
        if not np.allclose(self.table.window_yr, [0.0, 1e7]):
            raise ValueError("young-star table must cover the [0, 10 Myr) window")
        self.channel = channel
        self.channels = {channel: ChannelInfo("continuum", False)}
        self.requires = ["sfr_young", "logzsol"]
        self.provides = ["L_bol_young"]

    def interpolation_nodes(self):
        """Parameter -> nodes at which this component interpolates between table rows."""
        return {"logzsol": self.table.logzsol}

    def setup(self, model):
        self.setup_wave(model.wave)

    def setup_wave(self, wave):
        tw, tab = self.table.wave, self.table.ln_lnu
        lnw = np.log(wave)
        on = np.array([np.interp(lnw, np.log(tw), row) for row in tab])
        on[:, (wave < tw.min()) | (wave > tw.max())] = LN_FLOOR
        self._tab = np.maximum(on, LN_FLOOR)
        self._tab_lin = np.exp(self._tab)
        # bolometric per unit SFR: full range, and the part blueward of the grid
        nu = lightspeed / tw
        lin = np.exp(tab)
        self._lbol_all = -trapezoid(lin, nu, axis=1)
        blue = tw < wave.min()
        self._lbol_below = (-trapezoid(lin[:, blue], nu[blue], axis=1)
                            if blue.sum() > 1 else np.zeros(len(tab)))

    def ln_per_sfr(self, logzsol, xp):
        """ln L_nu per unit SFR on the model grid -> (n_pix, n_wave)."""
        return xp.log(self.lin_per_sfr(logzsol, xp))

    def lin_per_sfr(self, logzsol, xp):
        """L_nu per unit SFR on the model grid, linear in L between metallicity
        nodes (like FSPS' zcontinuous interpolation) -> (n_pix, n_wave)."""
        return _z_interp(self.const("_tab_lin", xp), self.table.logzsol, logzsol, xp)

    def lbol_below_per_sfr(self, logzsol, xp):
        """Luminosity blueward of the model grid per unit SFR -> (n_pix,)."""
        return _z_interp(self.const("_lbol_below", xp)[:, None],
                         self.table.logzsol, logzsol, xp)[:, 0]

    def __call__(self, p, q, ctx, xp):
        s = q["sfr_young"]
        sfr0 = s[:, 0] if s.ndim == 2 else s
        lnu = self.lin_per_sfr(q["logzsol"], xp) * sfr0[:, None]
        lbol = sfr0 * _z_interp(self.const("_lbol_all", xp)[:, None],
                                self.table.logzsol, q["logzsol"], xp)[:, 0]
        return Output(continuum_lin={self.channel: lnu},
                      quantities={"L_bol_young": lbol})
