"""Star-formation-history helpers (xp-generic) and the ``sfr_young`` contract.

``sfr_young`` is the quantity nebular components consume: the mean SFR
(Msun/yr) in the two canonical young-age windows ``YOUNG_WINDOWS_YR`` =
[0, 10) Myr and [10, 20) Myr, shape ``(n_pix, 2)``.  The windows match how
FSPS attaches nebular emission (SSPs younger than 20 Myr) and splits birth-cloud
dust (``dust_tesc`` = 10 Myr).  Any SFH parameterisation - continuity bins,
parametric Bagpipes-style SFHs, a free parameter - just has to deliver this.
"""

import numpy as np

from .base import LN10, Derived, Parameter, matmul
from .cosmology import age_of_universe_yr

__all__ = ["YOUNG_WINDOWS_YR", "PROSPECTOR_ALPHA_AGEBINS",
           "zred_to_agebins", "continuity_ln_sfrs", "window_sfrs",
           "continuity_sfr_young", "ContinuitySFH"]

YOUNG_WINDOWS_YR = np.array([[0.0, 1e7], [1e7, 2e7]])

# log10(yr) edges of the first two Prospector-alpha bins (0-30 Myr, 30-100 Myr)
PROSPECTOR_ALPHA_AGEBINS = np.array([[0.0, 7.4772], [7.4772, 8.0]])


def zred_to_agebins(zred, nbins, xp=np, first_bins=PROSPECTOR_ALPHA_AGEBINS,
                    tbinmax_frac=0.85):
    """xp port of :func:`prospect.models.transforms.zred_to_agebins`.

    The first bin is kept, the upper edge of the second bin anchors a set of
    ``nbins - 2`` log-spaced edges up to ``0.85 t_univ(z)``, and the last bin
    ends at ``t_univ(z)``.

    Returns
    -------
    agebins : array (nbins, 2), log10(yr)
    """
    tuniv = age_of_universe_yr(zred, xp=xp)
    lo = float(first_bins[1][1])
    frac = np.linspace(0.0, 1.0, nbins - 2)
    mid = lo + (xp.log10(tbinmax_frac * tuniv) - lo) * xp.asarray(frac)
    edges = xp.concatenate([xp.asarray(np.asarray(first_bins[0], dtype=float)),
                            mid, xp.reshape(xp.log10(tuniv), (1,))])
    return xp.stack([edges[:-1], edges[1:]], axis=1)


def continuity_ln_sfrs(logmass, logsfr_ratios, agebins, xp=np, clip=10.0):
    """ln SFR (Msun/yr) in every bin of a continuity ("logsfr_ratios") SFH.

    Equivalent to ``logsfr_ratios_to_masses(...) / dt`` in
    :mod:`prospect.models.transforms` but vectorised over pixels and
    evaluated in log space.  With ``r_j = log10(SFR_j / SFR_{j+1})`` and
    ``c_i = sum_{j<i} r_j``: ``SFR_i = M 10^{-c_i} / sum_k dt_k 10^{-c_k}``.

    Parameters
    ----------
    logmass : (n_pix,)  log10 total mass formed
    logsfr_ratios : (n_pix, nbins-1)  log10 ratios, youngest first
    agebins : (nbins, 2) log10(yr)
    """
    r = xp.clip(logsfr_ratios, -clip, clip)
    if r.ndim == 1:                  # a single ratio per pixel (2 bins)
        r = r[:, None]
    zeros = xp.zeros_like(r[:, :1])
    c = xp.concatenate([zeros, xp.cumsum(r, axis=1)], axis=1)       # (n_pix, nbins)
    dt = 10**agebins[:, 1] - 10**agebins[:, 0]
    ln_terms = xp.log(dt)[None, :] - c * LN10
    m = xp.max(ln_terms, axis=1, keepdims=True)
    lse = m[:, 0] + xp.log(xp.sum(xp.exp(ln_terms - m), axis=1))
    return (logmass * LN10 - lse)[:, None] - c * LN10


def window_sfrs(ln_sfr_bins, agebins, xp=np, windows=YOUNG_WINDOWS_YR):
    """Mean SFR in each window from piecewise-constant bin SFRs.

    Returns
    -------
    sfr : (n_pix, n_windows) Msun/yr
    """
    lo, hi = 10**agebins[:, 0], 10**agebins[:, 1]
    lo = xp.where(agebins[:, 0] <= 0.0, 0.0, lo)     # Prospector's 0 edge means t=0
    cols = []
    for w0, w1 in windows:
        overlap = xp.clip(xp.minimum(hi, w1) - xp.maximum(lo, w0), 0.0, None)
        cols.append(matmul(xp.exp(ln_sfr_bins), overlap / (w1 - w0), xp))
    return xp.stack(cols, axis=1)


def continuity_sfr_young(logmass, logsfr_ratios, zred, xp=np, agebins="zred",
                         first_bins=PROSPECTOR_ALPHA_AGEBINS):
    """``sfr_young`` (n_pix, 2) for a continuity SFH.

    ``agebins="zred"`` uses :func:`zred_to_agebins` (Prospector-alpha and
    the stock speculator emulator); otherwise pass a fixed ``(nbins, 2)``
    array of log10(yr) edges.
    """
    nbins = (logsfr_ratios.shape[-1] if logsfr_ratios.ndim == 2 else 1) + 1
    if isinstance(agebins, str) and agebins == "zred":
        ab = zred_to_agebins(zred, nbins, xp=xp, first_bins=first_bins)
    else:
        ab = xp.asarray(np.asarray(agebins, dtype=float))
    ln_sfr = continuity_ln_sfrs(logmass, logsfr_ratios, ab, xp=xp)
    return window_sfrs(ln_sfr, ab, xp=xp)


class ContinuitySFH(Derived):
    """Stand-alone provider of ``sfr_young``/``mass_formed`` from continuity parameters.

    Useful when the stellar emitter does not provide ``sfr_young`` itself, or
    to link a nebular component to a continuity SFH in a hand-built model.
    """

    def __init__(self, nbins=7, agebins="zred", name="continuity_sfh"):
        self.nbins, self.agebins = nbins, agebins

        def _f(p, q, xp):
            return {"sfr_young": continuity_sfr_young(
                        p["logmass"], p["logsfr_ratios"], p["zred"], xp=xp,
                        agebins=self.agebins),
                    "mass_formed": 10**p["logmass"]}

        super().__init__(
            _f, name=name,
            parameters=[Parameter("logmass", None, "log10 Msun", "total mass formed"),
                        Parameter("logsfr_ratios", 0.0, "log10", "log10 SFR_j/SFR_j+1", n=nbins - 1),
                        Parameter("zred", 0.0, "", "redshift", shared=True)],
            outputs_quantities=["sfr_young", "mass_formed"])
