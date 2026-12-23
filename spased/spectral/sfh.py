"""Star-formation-history helpers (xp-generic) and the ``sfr_young`` contract.

``sfr_young`` is the quantity nebular components consume: the mean SFR
(Msun/yr) in the two canonical young-age windows ``YOUNG_WINDOWS_YR`` =
[0, 10) Myr and [10, 20) Myr, shape ``(n_pix, 2)``.  The windows match how
FSPS attaches nebular emission (SSPs younger than 20 Myr) and splits birth-cloud
dust (``dust_tesc`` = 10 Myr).  Any SFH parameterisation - continuity bins,
parametric Bagpipes-style SFHs, a free parameter - just has to deliver this.
"""

import numpy as np

from .base import LN10, Parameter, matmul
from ..utils.cosmology import age_of_universe_yr

__all__ = ["YOUNG_WINDOWS_YR", "PROSPECTOR_ALPHA_AGEBINS",
           "zred_to_agebins", "continuity_ln_sfrs", "window_sfrs", "window_sfrs_linear",
           "BinSFH", "ContinuityBins", "DirichletBins",
           "ParametricSFH", "ExponentialSFH", "DelayedTauSFH", "ConstantSFH",
           "BurstSFH", "DoublePowerLawSFH", "LogNormalSFH", "BinnedSFH",
           "age_grid_weights", "ssp_share"]

YOUNG_WINDOWS_YR = np.array([[0.0, 1e7], [1e7, 2e7]])

# log10(yr) edges of the first two Prospector-alpha bins (0-30 Myr, 30-100 Myr)
PROSPECTOR_ALPHA_AGEBINS = np.array([[0.0, 7.4772], [7.4772, 8.0]])


def zred_to_agebins(zred, nbins, xp=np, first_bins=PROSPECTOR_ALPHA_AGEBINS,
                    tbinmax_frac=0.85):
    """Prospector-alpha age bins at ``zred`` (log10 yr), for numpy or JAX.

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

    Vectorised over pixels and evaluated in log space.  With ``r_j = log10(SFR_j / SFR_{j+1})`` and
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
    """Mean SFR in each window from piecewise-constant bin SFRs (given as ln).

    Returns
    -------
    sfr : (n_pix, n_windows) Msun/yr
    """
    return window_sfrs_linear(xp.exp(ln_sfr_bins), agebins, xp=xp, windows=windows)


def window_sfrs_linear(sfr_bins, agebins, xp=np, windows=YOUNG_WINDOWS_YR):
    """:func:`window_sfrs` from linear bin SFRs ``(n_pix, n_bins)`` [Msun/yr].

    Use this when the SFRs are already linear: a log/exp round trip through a
    floor (``log(max(sfr, 1e-30))``) changes empty bins' SFR from 0 to the
    floor and makes second derivatives overflow float32 (``1 / sfr^2``) for
    nearly empty bins.
    """
    lo, hi = 10**agebins[:, 0], 10**agebins[:, 1]
    lo = xp.where(agebins[:, 0] <= 0.0, 0.0, lo)     # Prospector's 0 edge means t=0
    cols = []
    for w0, w1 in windows:
        overlap = xp.clip(xp.minimum(hi, w1) - xp.maximum(lo, w0), 0.0, None)
        cols.append(matmul(sfr_bins, overlap / (w1 - w0), xp))
    return xp.stack(cols, axis=1)


# ---------------------------------------------------------------------------
# ages and SFRs of a history (analysis of finished fits, numpy; the forward model uses none of this)
# ---------------------------------------------------------------------------

def _bins_mean_age(fractions, agebins):
    """Mass-weighted age [yr] of mass ``fractions`` (n_pix, n_bins) formed at constant SFR in each bin."""
    lo = np.where(agebins[:, 0] <= 0.0, 0.0, 10**agebins[:, 0])
    return fractions @ (0.5 * (lo + 10**agebins[:, 1]))


def _bins_ln_window_sfr(fractions, agebins, windows):
    lo = np.where(agebins[:, 0] <= 0.0, 0.0, 10**agebins[:, 0])
    sfr = window_sfrs_linear(fractions / (10**agebins[:, 1] - lo), agebins, windows=windows)
    with np.errstate(divide="ignore"):
        return np.log(sfr)


def _ln_sum(ln, w):
    """ln of ``sum_t w_t exp(ln_t)`` over the last axis (weights >= 0), without underflow."""
    use = w > 0
    if not use.any():
        return np.full(len(ln), -np.inf)
    a = ln[:, use] + np.log(w[use])
    m = np.max(a, axis=1, keepdims=True)
    return (m + np.log(np.sum(np.exp(a - m), axis=1, keepdims=True)))[:, 0]


def _p2(x):
    """P(2, x) = 1 - (1 + x) e^{-x} (the regularized lower incomplete gamma function, a = 2) without
    cancellation: its series below x = 1e-2 (error ~x^7 / 840), the expm1 form above."""
    x = np.asarray(x, dtype=float)
    small = x < 1e-2
    xs = np.where(small, x, 0.0)
    series = xs ** 2 / 2 - xs ** 3 / 3 + xs ** 4 / 8 - xs ** 5 / 30 + xs ** 6 / 144
    xl = np.where(small, 1.0, x)
    return np.where(small, series, -np.expm1(-xl) - xl * np.exp(-xl))


def _ln_recent_fraction(tage, tau, T):
    """ln of the fraction of a delayed-tau SFH's mass formed in the last ``T`` (same units as tage, tau).

    With x = tage / tau, d = T / tau, x_o = x - d: mass(t) ~ tau^2 P(2, t / tau), so the fraction is
    [Q(2, x_o) - Q(2, x)] / P(2, x) with Q(2, y) = (1 + y) e^{-y}, i.e.
    exp(-x_o) [x_o (1 - e^{-d}) + P(2, d)] / P(2, x): every term non-negative, no cancellation, finite in
    log form however far in the past the burst is (2026-11-23: the difference of the two integrals used before
    rounded to 0 for tau << tage - T and gave the 1e-300 floor, log10 SFR = -300)."""
    tage, tau = np.asarray(tage, dtype=float), np.asarray(tau, dtype=float)
    x, d = tage / tau, T / tau
    x_o = np.maximum(x - d, 0.0)
    with np.errstate(divide="ignore"):
        ln_num = -x_o + np.log(x_o * -np.expm1(-d) + _p2(d))
        ln_frac = ln_num - np.log(_p2(x))
    return np.where(x <= d, 0.0, ln_frac)                             # started within the window: all of it


# ---------------------------------------------------------------------------
# SFH families for SSPStars (plain helpers: SSPStars declares their parameters)
# ---------------------------------------------------------------------------

_LN_OFF = -1e4      # "log zero" that stays finite in float32 arithmetic


class BinSFH:
    """Base for SFHs on fixed age bins (``SSPStars(basis="bins")``).

    Subclasses define ``parameters`` and ``fractions(p, agebins, xp)`` ->
    ``(n_pix, n_bins)`` mass fractions (sum to 1).
    """
    kind = "bins"
    parameters = []

    def fractions(self, p, agebins, xp):
        raise NotImplementedError


class ContinuityBins(BinSFH):
    """Continuity SFH (Leja+19): ``logsfr_ratios`` = log10 SFR_j / SFR_j+1, youngest first."""

    def __init__(self, nbins=7):
        self.nbins = nbins
        self.parameters = [Parameter("logsfr_ratios", 0.0, "log10",
                                     "log10 SFR_j/SFR_j+1", n=nbins - 1)]

    def fractions(self, p, agebins, xp):
        r = p["logsfr_ratios"]
        r = r[:, None] if r.ndim == 1 else r
        ln_sfr = continuity_ln_sfrs(xp.zeros_like(r[:, 0]), r, agebins, xp=xp)
        dt = 10**agebins[:, 1] - 10**agebins[:, 0]
        return xp.exp(ln_sfr) * dt[None, :]


class DirichletBins(BinSFH):
    """Dirichlet SFH (Leja+17): ``z_fraction`` in (0, 1), stick-breaking of SFR fractions.

    The stick-breaking transform of Leja et al. (2017).
    """

    def __init__(self, nbins=7):
        self.nbins = nbins
        self.parameters = [Parameter("z_fraction", 0.5, "", "Dirichlet latent variables",
                                     n=nbins - 1)]

    def fractions(self, p, agebins, xp):
        z = p["z_fraction"]
        z = z[:, None] if z.ndim == 1 else z
        ones = xp.ones_like(z[:, :1])
        keep = xp.concatenate([ones, xp.cumprod(z, axis=1)], axis=1)      # prod_{j<i} z_j
        sfr = keep * xp.concatenate([1 - z, ones], axis=1)
        dt = 10**agebins[:, 1] - 10**agebins[:, 0]
        m = sfr * dt[None, :]
        return m / xp.sum(m, axis=1, keepdims=True)


def ssp_share(t, ssp_logage):
    """(n_t, n_age) share of each SSP at lookback times ``t`` [yr].

    Linear interpolation in log(age) between SSP ages, clamped to the
    first/last SSP (FSPS's rule for tabular SFHs); rows sum to 1.
    """
    la = np.asarray(ssp_logage, dtype=float)
    lt = np.log10(np.clip(t, 10**la[0], 10**la[-1]))
    i = np.clip(np.searchsorted(la, lt, side="right") - 1, 0, len(la) - 2)
    f = np.clip((lt - la[i]) / (la[i + 1] - la[i]), 0.0, 1.0)
    share = np.zeros((len(t), len(la)))
    share[np.arange(len(t)), i] += 1 - f
    share[np.arange(len(t)), i + 1] += f
    return share


def age_grid_weights(ssp_logage, t_max_yr=None, n_t=3000, windows=YOUNG_WINDOWS_YR):
    """Integration matrices for parametric SFHs on an SSP age grid.

    A fine lookback-time grid ``t`` (0 and log-spaced from 1e4 yr) with
    trapezoid weights, and each SSP's share of every time: linear
    interpolation in log(age) between SSP ages, clamped to the first/last SSP
    (as FSPS interpolates SSPs for tabular SFHs).

    Returns
    -------
    t : (n_t,) lookback times [yr]
    tw : (n_t,) trapezoid weights [yr]
    H : (n_t, n_age) ``tw * share`` so that ``sfr(t) @ H`` is the mass per SSP
    W : (n_t, n_windows) ``tw`` restricted to each young window, divided by its width
    """
    la = np.asarray(ssp_logage, dtype=float)
    t_max = t_max_yr or 10**la[-1]
    t = np.concatenate([[0.0], np.logspace(4.0, np.log10(t_max), n_t - 1)])
    edges = np.unique(np.concatenate([t, np.ravel(windows)]))
    t = edges[edges <= t_max]
    tw = np.zeros_like(t)
    d = np.diff(t)
    tw[:-1] += d / 2
    tw[1:] += d / 2
    share = ssp_share(t, la)
    # trapezoid weights restricted to each window (its edges are grid points)
    W = np.zeros((len(t), len(windows)))
    for k, (w0, w1) in enumerate(windows):
        idx = np.where((t >= w0) & (t <= w1))[0]
        wk = np.zeros_like(t)
        dk = np.diff(t[idx])
        wk[idx[:-1]] += dk / 2
        wk[idx[1:]] += dk / 2
        W[:, k] = wk / (w1 - w0)
    return t, tw, tw[:, None] * share, W


class ParametricSFH:
    """Base for SFHs defined by a formula (``SSPStars(basis="ssp")``).

    Subclasses define ``parameters`` and ``ln_sfr(t_lb, p, t_univ, xp)``:
    unnormalised ln SFR on the lookback-time grid ``t_lb`` [yr], shape
    ``(n_pix, n_t)``; times with no star formation get a large negative value
    (not ``-inf``, to stay finite in float32).  Mass fractions per SSP age and
    ``sfr_young`` per unit mass follow from :func:`age_grid_weights`
    (``integrator="native"``: trapezoid in time, linear in log age between
    SSPs).  This is FSPS's interpolation rule but not its exact quadrature;
    the parametric SFHs are not bit-level FSPS parity.

    ``mean_age`` and ``ln_window_sfr`` (analysis only) follow from ``ln_sfr``; a
    subclass that replaces ``weights`` instead defines them itself.
    """
    kind = "ssp"
    parameters = []

    @property
    def has_ages(self):
        """Whether ``mean_age`` and ``ln_window_sfr`` are available."""
        cls = type(self)
        return cls.ln_sfr is not ParametricSFH.ln_sfr or cls.mean_age is not ParametricSFH.mean_age

    @property
    def fast_ages(self):
        """Whether they are formulas, cheap enough for every sweep of a sampler, rather than integrals over time."""
        return type(self).mean_age is not ParametricSFH.mean_age

    def mean_age(self, p, t_univ):
        """Mass-weighted age (mean lookback time of star formation) [yr], ``(n_pix,)``."""
        t, tw, _, _ = age_grid_weights(self._logage)
        ln = np.asarray(self.ln_sfr(t[None, :], p, t_univ, np), float)
        return np.exp(_ln_sum(ln, tw * t) - _ln_sum(ln, tw))

    def ln_window_sfr(self, p, windows, t_univ):
        """ln of the mean SFR per unit mass formed [1/yr] in each lookback-time window [yr], ``(n_pix, n_windows)``;
        ``-inf`` where no stars formed."""
        t, tw, _, W = age_grid_weights(self._logage, windows=windows)
        ln = np.asarray(self.ln_sfr(t[None, :], p, t_univ, np), float)
        ln = np.where(ln <= _LN_OFF, -np.inf, ln)
        tot = _ln_sum(ln, tw)
        with np.errstate(invalid="ignore"):
            out = np.stack([_ln_sum(ln, W[:, k]) for k in range(len(windows))], axis=1)
        return np.where(np.isnan(out), -np.inf, out) - tot[:, None]

    def bind(self, ssp_logage):
        """Called by ``SSPStars`` with the SSP age grid (log10 yr)."""
        self._logage = np.asarray(ssp_logage, dtype=float)

    def ln_sfr(self, t_lb, p, t_univ, xp):
        raise NotImplementedError

    def weights(self, p, t_lb, H, W, t_univ, xp):
        """(age fractions (n_pix, n_age), sfr_young per unit mass (n_pix, n_win) [1/yr])."""
        ln = self.ln_sfr(t_lb[None, :], p, t_univ, xp)
        ln = ln - xp.max(ln, axis=1, keepdims=True)
        s = xp.exp(ln)
        per_age = matmul(s, H, xp)
        tot = xp.maximum(xp.sum(per_age, axis=1, keepdims=True), 1e-30)
        return per_age / tot, matmul(s, W, xp) / tot


def _gyr(x):
    return x * 1e9


def _since_start(t_lb, tage_gyr, t_univ, xp):
    """Time since the start of star formation [yr] and a mask of formed times."""
    start = xp.minimum(_gyr(tage_gyr), t_univ)[:, None]
    t = start - t_lb
    return xp.maximum(t, 0.0), t >= 0


class ExponentialSFH(ParametricSFH):
    """SFR ~ exp(-t/tau), started ``tage`` ago (FSPS ``sfh=1`` without burst/constant)."""

    def __init__(self):
        self.parameters = [Parameter("tage", 5.0, "Gyr", "time since star formation began"),
                           Parameter("tau", 1.0, "Gyr", "e-folding time")]

    def ln_sfr(self, t_lb, p, t_univ, xp):
        t, on = _since_start(t_lb, p["tage"], t_univ, xp)
        return xp.where(on, -t / _gyr(p["tau"])[:, None], _LN_OFF)


class DelayedTauSFH(ParametricSFH):
    """SFR ~ t exp(-t/tau), started ``tage`` ago (FSPS ``sfh=4`` without extras)."""

    def __init__(self):
        self.parameters = [Parameter("tage", 5.0, "Gyr", "time since star formation began",
                                     coordinate="log"),
                           Parameter("tau", 1.0, "Gyr", "e-folding time", coordinate="log")]

    def ln_sfr(self, t_lb, p, t_univ, xp):
        t, on = _since_start(t_lb, p["tage"], t_univ, xp)
        tau = _gyr(p["tau"])[:, None]
        return xp.where(on, xp.log(xp.maximum(t, 1.0) / tau) - t / tau, _LN_OFF)

    # exact forms, for this SFR only (not for a subclass with another one)
    @property
    def fast_ages(self):
        return type(self).ln_sfr is DelayedTauSFH.ln_sfr

    def mean_age(self, p, t_univ):
        if not self.fast_ages:
            return super().mean_age(p, t_univ)
        t, tau = np.minimum(_gyr(p["tage"]), t_univ), _gyr(p["tau"])
        x = t / tau
        e = np.exp(-x)
        return t - tau * (2.0 - (x * x + 2.0 * x + 2.0) * e) / (1.0 - (1.0 + x) * e)

    def ln_window_sfr(self, p, windows, t_univ):
        if not self.fast_ages or any(w0 > 0 for w0, _ in windows):
            return super().ln_window_sfr(p, windows, t_univ)
        t, tau = np.minimum(_gyr(p["tage"]), t_univ), _gyr(p["tau"])
        return np.stack([_ln_recent_fraction(t, tau, w1) - np.log(w1) for _, w1 in windows], axis=1)


class ConstantSFH(ParametricSFH):
    """Constant SFR since ``tage`` ago."""

    def __init__(self):
        self.parameters = [Parameter("tage", 5.0, "Gyr", "time since star formation began")]

    def ln_sfr(self, t_lb, p, t_univ, xp):
        _, on = _since_start(t_lb, p["tage"], t_univ, xp)
        return xp.where(on, 0.0, _LN_OFF)


class DoublePowerLawSFH(ParametricSFH):
    """SFR ~ 1 / ((t/tau)^alpha + (t/tau)^-beta), t = time since the Big Bang.

    The form used by Bagpipes (Carnall et al. 2018); ``dpl_tau`` is roughly the
    time (after the Big Bang) of the peak, ``dpl_alpha`` the falling and
    ``dpl_beta`` the rising slope.
    """

    def __init__(self):
        self.parameters = [Parameter("dpl_tau", 3.0, "Gyr", "turnover time since the Big Bang"),
                           Parameter("dpl_alpha", 2.0, "", "falling slope"),
                           Parameter("dpl_beta", 2.0, "", "rising slope")]

    def ln_sfr(self, t_lb, p, t_univ, xp):
        t = t_univ - t_lb
        on = t > 0
        x = xp.log(xp.maximum(t, 1.0) / _gyr(p["dpl_tau"])[:, None])
        a = p["dpl_alpha"][:, None] * x
        b = -p["dpl_beta"][:, None] * x
        m = xp.maximum(a, b)
        ln = -(m + xp.log(xp.exp(a - m) + xp.exp(b - m)))
        return xp.where(on, ln, _LN_OFF)


class LogNormalSFH(ParametricSFH):
    """SFR ~ exp(-(ln t - T0)^2 / 2 tau^2) / t, t = time since the Big Bang [Gyr].

    Gladders et al. (2013) / Diemer et al. (2017) parameters: ``lognorm_t0``
    (ln Gyr) and ``lognorm_tau``.
    """

    def __init__(self):
        self.parameters = [Parameter("lognorm_t0", 1.5, "ln Gyr", "log-normal centre"),
                           Parameter("lognorm_tau", 0.5, "", "log-normal width")]

    def ln_sfr(self, t_lb, p, t_univ, xp):
        t = (t_univ - t_lb) / 1e9
        on = t > 0
        lt = xp.log(xp.maximum(t, 1e-9))
        ln = -lt - (lt - p["lognorm_t0"][:, None])**2 / (2 * p["lognorm_tau"][:, None]**2)
        return xp.where(on, ln, _LN_OFF)


class BurstSFH(ParametricSFH):
    """All mass formed in one burst ``burst_logage`` (log10 yr) ago, i.e. one SSP.

    Weights are the linear-in-log-age share of the two bracketing SSPs.
    """

    def __init__(self):
        self.parameters = [Parameter("burst_logage", 8.0, "log10 yr", "age of the burst")]

    def weights(self, p, t_lb, H, W, t_univ, xp):
        la = self._logage
        x = p["burst_logage"]
        g = xp.asarray(la)
        i = xp.clip(xp.searchsorted(g, x, side="right") - 1, 0, len(la) - 2)
        f = xp.clip((x - g[i]) / (g[i + 1] - g[i]), 0.0, 1.0)
        cols = xp.arange(len(la))
        w = ((cols[None, :] == i[:, None]) * (1 - f)[:, None]
             + (cols[None, :] == (i + 1)[:, None]) * f[:, None])
        age = 10**x
        win = xp.asarray(np.asarray(YOUNG_WINDOWS_YR, dtype=float))
        inside = (age[:, None] >= win[None, :, 0]) & (age[:, None] < win[None, :, 1])
        return w, xp.where(inside, 1.0 / (win[None, :, 1] - win[None, :, 0]), 0.0)

    def mean_age(self, p, t_univ):
        return 10**np.asarray(p["burst_logage"], float)

    def ln_window_sfr(self, p, windows, t_univ):
        age = self.mean_age(p, t_univ)
        return np.stack([np.where((age >= w0) & (age < w1), -np.log(w1 - w0), -np.inf) for w0, w1 in windows], axis=1)


class BinnedSFH(ParametricSFH):
    """Piecewise-constant SFR in age bins, on the SSP basis (``SSPStars(basis="ssp")``).

    Unlike ``SSPStars(basis="bins")`` no per-bin table is needed, so any bins
    work without a rebuild, including bins that move with a free ``zred``.
    Each bin's mass is spread over the SSPs by exact integration of the SSP
    shares (linear in log age, FSPS's tabular-SFH rule) across the bin, via a
    precomputed cumulative integral, so bin edges are exact and gradients
    w.r.t. the edges exist.

    Parameters
    ----------
    agebins : "zred", (n_bins, 2) array or callable
        ``"zred"``: Prospector-alpha bins from :func:`zred_to_agebins` of the
        scene's ``zred`` (``first_bins`` kept fixed).  An array: fixed
        log10(yr) lookback edges, youngest first (a 0 edge means t = 0).  A
        callable ``f(p, xp) -> (n_bins, 2)`` for anything else (e.g.
        flexible edges driven by parameters).
    bins : BinSFH, optional
        How mass is distributed over the bins; default
        ``ContinuityBins(nbins)`` (bounded ``logsfr_ratios``), or
        ``DirichletBins(nbins)``.  Its parameters become the SFH's.
    nbins : int
        Number of bins when ``bins`` is not given.
    """

    def __init__(self, agebins="zred", bins=None, nbins=7, first_bins=PROSPECTOR_ALPHA_AGEBINS,
                 n_t=6000):
        self.bins = bins if bins is not None else ContinuityBins(nbins)
        self.nbins = self.bins.nbins
        self.first_bins = first_bins
        self.n_t = n_t
        if isinstance(agebins, str):
            if agebins != "zred":
                raise ValueError("agebins must be 'zred', an array or a callable")
            self._fixed = None
        elif callable(agebins):
            self._fixed = None
        else:
            self._fixed = np.asarray(agebins, dtype=float)
            if self._fixed.shape != (self.nbins, 2):
                raise ValueError(f"agebins has shape {self._fixed.shape}, expected "
                                 f"({self.nbins}, 2)")
        self.agebins = agebins
        self.parameters = list(self.bins.parameters)

    def bind(self, ssp_logage):
        super().bind(ssp_logage)
        la = self._logage
        t = np.unique(np.concatenate([[0.0], np.logspace(3.0, la[-1] + 0.1, self.n_t),
                                      10**la]))
        share = ssp_share(t, la)
        cum = np.zeros_like(share)
        cum[1:] = np.cumsum(0.5 * (share[1:] + share[:-1]) * np.diff(t)[:, None], axis=0)
        self._tc, self._cum = t, cum
        if self._fixed is not None:
            self._D = self._bin_matrix(self._fixed, np)

    @staticmethod
    def _interp_rows(grid, table, x, xp):
        g = xp.asarray(grid)
        i = xp.clip(xp.searchsorted(g, x, side="right") - 1, 0, len(grid) - 2)
        f = xp.clip((x - g[i]) / (g[i + 1] - g[i]), 0.0, 1.0)
        return (1 - f)[:, None] * table[i] + f[:, None] * table[i + 1]

    def _bin_matrix(self, agebins, xp):
        """(n_bins, n_age): mass per SSP for unit mass formed at constant SFR in each bin."""
        lo = xp.where(agebins[:, 0] <= 0.0, 0.0, 10**agebins[:, 0])
        hi = 10**agebins[:, 1]
        cum = xp.asarray(self._cum)
        d = (self._interp_rows(self._tc, cum, hi, xp)
             - self._interp_rows(self._tc, cum, lo, xp))
        return d / (hi - lo)[:, None]

    def edges(self, p, xp):
        """The (n_bins, 2) log10(yr) bin edges for parameters ``p``."""
        if self._fixed is not None:
            return xp.asarray(self._fixed)
        if callable(self.agebins):
            return self.agebins(p, xp)
        return zred_to_agebins(p["zred"], self.nbins, xp=xp, first_bins=self.first_bins)

    def weights(self, p, t_lb, H, W, t_univ, xp):
        ab = self.edges(p, xp)
        frac = self.bins.fractions(p, ab, xp)                          # (n_pix, n_bins)
        D = xp.asarray(self._D) if self._fixed is not None else self._bin_matrix(ab, xp)
        per_age = matmul(frac, D, xp)
        tot = xp.maximum(xp.sum(per_age, axis=1, keepdims=True), 1e-30)
        dt = 10**ab[:, 1] - xp.where(ab[:, 0] <= 0.0, 0.0, 10**ab[:, 0])
        sfr_young = window_sfrs_linear(frac / dt[None, :], ab, xp=xp)
        return per_age / tot, sfr_young

    def mean_age(self, p, t_univ):
        ab = np.asarray(self.edges(p, np), float)
        return _bins_mean_age(self.bins.fractions(p, ab, np), ab)

    def ln_window_sfr(self, p, windows, t_univ):
        ab = np.asarray(self.edges(p, np), float)
        return _bins_ln_window_sfr(self.bins.fractions(p, ab, np), ab, windows)
