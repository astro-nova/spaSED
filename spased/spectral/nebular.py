"""Nebular emission lines and continuum tied to the young SFH.

Both components read a table (see :mod:`spased.spectral.build_tables`)
of ``Lambda_w(logzsol, gas_logz, gas_logu)`` = luminosity per unit SFR for
the young-age windows ``w`` ([0,10) and [10,20) Myr).  At runtime::

    L_w = sfr_young[:, w] * exp(trilinear interp of ln Lambda_w)

``sfr_young`` and ``logzsol`` are *quantities*: by default they come from the
stellar emitter (e.g. the speculator SFH), so the nebular emission follows the
star formation that the stellar templates imply.  Tie them elsewhere with
``SpectralModel(ties=...)`` (e.g. a free ``log_sfr_young`` parameter).

Interpolation is linear in ln(L) within the grid and clamped at its edges
(no extrapolation, like FSPS); gradients are piecewise constant.
"""

import os
import json

import numpy as np

from .base import Emitter, Parameter, ChannelInfo, Output, LN_FLOOR, matmul

__all__ = ["NebularTable", "NebularLines", "NebularContinuum",
           "DEFAULT_NEBULAR_TABLE", "DEFAULT_NEBULAR_CONT_TABLE", "trilinear"]

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DEFAULT_NEBULAR_TABLE = os.path.join(DATA_DIR, "nebular_lines_fsps_mist.npz")
DEFAULT_NEBULAR_CONT_TABLE = os.path.join(DATA_DIR, "nebular_cont_fsps_mist_svd.npz")
# Young-window SFR [Msun/yr] below which the nebular continuum is held constant
# (~1e-10 x the emission of 1 Msun/yr; far below any measurable flux)
SFR_FLOOR = 1e-10


class NebularTable:
    """Container for a nebular table ``.npz``.

    Keys: ``logzsol, gas_logz, gas_logu`` (axes), ``windows_yr`` (n_w, 2),
    ``line_wave, line_names, ln_line`` (n_w, nZ*, nZg, nU, n_lines) and
    optionally ``cont_wave, ln_cont`` (n_w, nZ*, nZg, nU, n_cont).
    """

    def __init__(self, path=None):
        path = path or DEFAULT_NEBULAR_TABLE
        with np.load(path, allow_pickle=False) as d:
            self.data = {k: d[k] for k in d.files}
        self.path = path
        self.axes = [np.asarray(self.data[k], dtype=float)
                     for k in ("logzsol", "gas_logz", "gas_logu")]
        self.windows_yr = np.asarray(self.data["windows_yr"])
        self.meta = json.loads(str(self.data.get("meta", "{}")))

    @property
    def has_continuum(self):
        return "ln_cont" in self.data or "cont_coeff" in self.data


def _axis_weights(x, grid, xp):
    """Lower index and fractional weight on a 1D grid, clamped to the grid."""
    g = xp.asarray(grid)
    n = len(grid)
    i = xp.clip(xp.searchsorted(g, x, side="right") - 1, 0, n - 2)
    f = xp.clip((x - g[i]) / (g[i + 1] - g[i]), 0.0, 1.0)
    return i, f


def trilinear(table, axes, x, xp):
    """Interpolate ``table`` (n0*n1*n2, F) at per-pixel coords ``x`` (3 arrays).

    Returns (n_pix, F).
    """
    n0, n1, n2 = (len(a) for a in axes)
    (i0, f0), (i1, f1), (i2, f2) = (_axis_weights(xi, a, xp) for xi, a in zip(x, axes))
    out = 0.0
    for d0 in (0, 1):
        w0 = f0 if d0 else 1 - f0
        for d1 in (0, 1):
            w1 = f1 if d1 else 1 - f1
            for d2 in (0, 1):
                w2 = f2 if d2 else 1 - f2
                idx = ((i0 + d0) * n1 + (i1 + d1)) * n2 + (i2 + d2)
                out = out + (w0 * w1 * w2)[:, None] * table[idx]
    return out


class _NebularBase(Emitter):

    def __init__(self, table, gas_logz, gas_logu, gas_logu_default, name):
        super().__init__(name=name)
        self.table = table if isinstance(table, NebularTable) else NebularTable(table)
        self.gas_logz_name, self.gas_logu_name = gas_logz, gas_logu
        self.parameters = [
            Parameter(gas_logz, 0.0, "log10 Z/Zsun", "gas-phase metallicity"),
            Parameter(gas_logu, gas_logu_default, "log10 U", "ionisation parameter"),
        ]
        self.requires = ["sfr_young", "logzsol"]
        if len(self.table.windows_yr) != 2:
            raise ValueError("nebular tables must have the two canonical windows")

    def _coords(self, p, q):
        return (q["logzsol"], p[self.gas_logz_name], p[self.gas_logu_name])

    @staticmethod
    def _sfr(q, xp):
        s = q["sfr_young"]
        if s.ndim == 1:
            s = xp.stack([s, s], axis=1)
        return s

    def interpolation_nodes(self):
        """Parameter -> nodes at which this component interpolates between table rows."""
        ax = self.table.axes
        return {"logzsol": ax[0], self.gas_logz_name: ax[1], self.gas_logu_name: ax[2]}

    def describe(self):
        ax = self.table.axes
        return (f"table {os.path.basename(self.table.path)}: "
                f"logzsol [{ax[0][0]:.2f},{ax[0][-1]:.2f}], "
                f"gas_logz [{ax[1][0]:.2f},{ax[1][-1]:.2f}], "
                f"gas_logu [{ax[2][0]:.1f},{ax[2][-1]:.1f}] (clamped)")


class NebularLines(_NebularBase):
    """Nebular emission lines, L = SFR_young x Lambda(logzsol, gas_logz, gas_logu).

    Parameters
    ----------
    table : str or NebularTable, optional
        Default: FSPS/Cloudy (MIST, Chabrier) table shipped with the package.
    lines : list of str, optional
        Keep only these lines (FSPS names, e.g. ``"Ba-alpha 6563"``).
    exclude : list of str, optional
        Drop these lines, e.g. ``["Ly-alpha 1215"]`` if Ly-alpha escape
        should not be assumed (FSPS/Prospector include it).
    gas_logz, gas_logu : str
        Parameter names (rename to decouple from the emulator's ``gas_logz``).
    channels : (str, str)
        Names of the young (<10 Myr, birth-cloud dust) and old channels.
    """

    def __init__(self, table=None, lines=None, exclude=None,
                 gas_logz="gas_logz", gas_logu="gas_logu", gas_logu_default=-2.0,
                 channels=("neb_young", "neb_old"), name="nebular_lines"):
        super().__init__(table, gas_logz, gas_logu, gas_logu_default, name)
        d = self.table.data
        names = [str(n) for n in d["line_names"]]
        keep = np.ones(len(names), dtype=bool)
        if lines is not None:
            keep &= np.isin(names, list(lines))
            missing = set(lines) - set(names)
            if missing:
                raise ValueError(f"Unknown lines {missing}")
        if exclude is not None:
            keep &= ~np.isin(names, list(exclude))
        self.line_names = [n for n, k in zip(names, keep) if k]
        self._line_wave = np.asarray(d["line_wave"], dtype=float)[keep]
        ln = np.maximum(d["ln_line"][..., keep].astype(np.float64), LN_FLOOR)
        nw = ln.shape[0]
        self._tables = [ln[w].reshape(-1, keep.sum()) for w in range(nw)]
        self.channel_names = tuple(channels)
        self.channels = {ch: ChannelInfo("lines", False) for ch in channels}

    def line_wavelengths(self, channel):
        return self._line_wave

    def __call__(self, p, q, ctx, xp):
        x = self._coords(p, q)
        sfr = self._sfr(q, xp)
        out = Output()
        for w, ch in enumerate(self.channel_names):
            tab = self.const(f"_tab{w}", xp, lambda w=w: self._tables[w])
            ln_lam = trilinear(tab, self.table.axes, x, xp)
            out.lines[ch] = sfr[:, w:w + 1] * xp.exp(ln_lam)
        return out


class NebularContinuum(_NebularBase):
    """Nebular continuum (free-free, free-bound, 2-photon) tied to SFR_young.

    Only for emitters that do *not* already include it (the stock speculator
    Prospector-alpha networks do).  The default table (shipped) is the FSPS
    Cloudy continuum stored as an SVD (16 components, max |d ln L| = 0.005);
    a raw table from ``build_tables.build_nebular_table(continuum=True)`` is
    compressed at setup with ``n_components``.  Per-pixel cost is
    ``O(n_pix x n_components x n_wave)``.
    """

    def __init__(self, table=None, gas_logz="gas_logz", gas_logu="gas_logu",
                 gas_logu_default=-2.0, n_components=12,
                 channels=("nebc_young", "nebc_old"), name="nebular_continuum"):
        super().__init__(table or DEFAULT_NEBULAR_CONT_TABLE, gas_logz, gas_logu,
                         gas_logu_default, name)
        if not self.table.has_continuum:
            raise ValueError("table has no continuum; build one with "
                             "scripts/build_spectral_tables.py")
        self.n_components = n_components
        self.channel_names = tuple(channels)
        self.channels = {ch: ChannelInfo("continuum", False) for ch in channels}

    def setup(self, model):
        self.setup_wave(model.wave)

    def setup_wave(self, wave):
        """Put the (compressed) continuum table on the rest-frame grid ``wave``."""
        d = self.table.data
        cw = np.asarray(d["cont_wave"], dtype=float)
        lo, hi = cw.min(), cw.max()
        out = (wave < lo) | (wave > hi)
        self._pca = []
        self.max_svd_error = 0.0
        if "cont_coeff" in d:
            # pre-compressed table: interpolate mean and basis (linear in ln L)
            for w in range(d["cont_mean"].shape[0]):
                mean = np.interp(wave, cw, d["cont_mean"][w].astype(float))
                basis = np.array([np.interp(wave, cw, b.astype(float))
                                  for b in d["cont_basis"][w]])
                mean[out] = LN_FLOOR
                basis[:, out] = 0.0
                coeff = d["cont_coeff"][w].astype(float)
                self._pca.append((coeff.reshape(-1, coeff.shape[-1]), basis, mean))
            return
        lnc = d["ln_cont"].astype(np.float64)
        nw = lnc.shape[0]
        for w in range(nw):
            rows = lnc[w].reshape(-1, lnc.shape[-1])
            on = np.array([np.interp(wave, cw, r) for r in rows])
            on[:, (wave < lo) | (wave > hi)] = LN_FLOOR
            on = np.maximum(on, LN_FLOOR)
            mean = on.mean(axis=0)
            u, s, vt = np.linalg.svd(on - mean, full_matrices=False)
            k = min(self.n_components, len(s))
            coeff = u[:, :k] * s[:k]
            basis = vt[:k]
            err = np.abs(coeff @ basis + mean - on)
            self.max_svd_error = max(self.max_svd_error, float(err.max()))
            self._pca.append((coeff, basis, mean))

    def ln_per_sfr(self, w, x, xp):
        """ln L_nu per unit SFR of window ``w`` at coords ``x`` -> (n_pix, n_wave)."""
        coeff = self.const(f"_c{w}", xp, lambda w=w: self._pca[w][0])
        basis = self.const(f"_b{w}", xp, lambda w=w: self._pca[w][1])
        mean = self.const(f"_m{w}", xp, lambda w=w: self._pca[w][2])
        c = trilinear(coeff, self.table.axes, x, xp)
        return mean[None, :] + matmul(c, basis, xp)

    def __call__(self, p, q, ctx, xp):
        x = self._coords(p, q)
        sfr = self._sfr(q, xp)
        # ln SFR, held at SFR_FLOOR below it (no measurable nebular emission):
        # log(0) for an SFH whose recent SFR underflows gave 0 * inf = NaN
        # gradients, and 1/sfr^2 overflowed float32 in second derivatives
        ok = sfr > SFR_FLOOR
        ln_sfr = xp.where(ok, xp.log(xp.where(ok, sfr, 1.0)), float(np.log(SFR_FLOOR)))
        out = Output()
        for w, ch in enumerate(self.channel_names):
            ln = self.ln_per_sfr(w, x, xp) + ln_sfr[:, w:w + 1]
            out.continuum[ch] = xp.maximum(ln, LN_FLOOR)
        return out

    def describe(self):
        return (super().describe()
                + f"\nSVD: {self.n_components} components, max |d ln L| = "
                  f"{getattr(self, 'max_svd_error', float('nan')):.3f}")
