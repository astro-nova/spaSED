"""
information.py -- prior-to-posterior information gain of one-dimensional quantities (numpy / scipy only).

Phase 1 of ``todo/information_gain_design.md``: the marginal Kullback-Leibler divergence

    I(q) = KL[ p(q | D) || p(q) ]   in bits

estimated from posterior states of q and either the prior's analytic CDF or exact draws from the full joint prior.
Values are mapped to the prior-CDF scale ``u = F_prior(q)`` (KL is invariant under this map; the prior becomes
uniform). With prior draws, ``u`` is the empirical CDF interpolated linearly between draws, so the estimate depends
on q only through ranks up to the gap scale: invariant to monotone transforms of q and to the prior's shape.

- :func:`kl_to_prior_1d`: the estimate in bits, its status, the coverage check, the prior-side spread and the
  half-split stability check (diagnostics, reported separately).
- :func:`prior_cdf_values`: ``u`` from an analytic CDF or from prior draws (explicit treatment of values beyond the
  extreme draws: the open tail gaps, mass ~ Beta(1, M), at their expected position).
- :func:`kl_kde`, :func:`kl_histogram`: the two candidate estimators on ``u``.
- :func:`coverage_check`: prior draws in equal-posterior-mass intervals, and the conditional lower bound for an
  interval without prior draws.
- :func:`isj_bandwidth`: Botev, Grotowski & Kroese (2010) improved Sheather-Jones bandwidth.

Nothing here is a decision rule about how much information is "enough": no thresholds.
"""

import math

import numpy as np
from scipy import fft as _fft
from scipy import optimize as _opt
from scipy import special as _sp
from scipy import stats as _st

__all__ = ["kl_to_prior_1d", "prior_cdf_values", "kl_kde", "kl_histogram", "coverage_check", "isj_bandwidth",
           "binary_kl_bits", "gaussian_bound_bits"]

LN2 = math.log(2.0)


# ---------------------------------------------------------------------------------------------------------------
# prior-CDF coordinate
# ---------------------------------------------------------------------------------------------------------------
def prior_cdf_values(values, prior_draws=None, prior_cdf=None):
    """``u = F_prior(values)`` in (0, 1).

    ``prior_cdf``: an analytic CDF (callable). Values where it returns exactly 0 or 1 (a state on a bound) are moved
    to the nearest representable interior float.
    ``prior_draws``: M exact prior draws. The k-th sorted draw sits at its expected position ``k / (M + 1)``;
    a value between two draws is interpolated linearly between them (posterior states inside one gap stay
    distinct: mid-ranks alone would tie them, and a KDE resolves ties as spikes). A value beyond the extreme draws
    sits at the centre of the open tail gap (expected mass 1 / (M + 1)), never extrapolated towards the physical
    bounds. Interpolation uses q's own coordinate inside a gap, so invariance under monotone transforms of q
    holds up to the gap scale.
    """
    values = np.asarray(values, float).reshape(-1)
    if not np.all(np.isfinite(values)):
        raise ValueError("prior_cdf_values: non-finite posterior values")
    if prior_cdf is not None:
        u = np.asarray(prior_cdf(values), float)
        tiny = np.nextafter(0.0, 1.0)
        return np.clip(u, tiny, np.nextafter(1.0, 0.0))
    if prior_draws is None:
        raise ValueError("prior_cdf_values: give prior_cdf or prior_draws")
    s = np.sort(np.asarray(prior_draws, float).reshape(-1))
    if not np.all(np.isfinite(s)):
        raise ValueError("prior_cdf_values: non-finite prior draws")
    M = len(s)
    return np.interp(values, s, np.arange(1, M + 1) / (M + 1.0), left=0.5 / (M + 1.0), right=(M + 0.5) / (M + 1.0))


def _weights(n, weights):
    if weights is None:
        return np.full(n, 1.0 / n)
    w = np.asarray(weights, float).reshape(-1)
    if len(w) != n or np.any(w < 0) or not np.sum(w) > 0:
        raise ValueError("weights: one non-negative weight per state, positive sum")
    return w / np.sum(w)


def _kish(w):
    return 1.0 / np.sum(w ** 2)


# ---------------------------------------------------------------------------------------------------------------
# KDE in z = Phi^-1(u) with the ISJ bandwidth
# ---------------------------------------------------------------------------------------------------------------
def _isj_fixed_point(t, N, I, a2):
    """Botev et al. (2010), eq. (29)-(30): the fixed-point function of the improved Sheather-Jones rule, as in
    their reference implementation (l = 7 stages)."""
    l = 7
    f = 2.0 * np.pi ** (2 * l) * np.sum(I ** l * a2 * np.exp(-I * np.pi ** 2 * t))
    for s in range(l - 1, 1, -1):
        K0 = np.prod(np.arange(1, 2 * s, 2, dtype=float)) / np.sqrt(2.0 * np.pi)
        const = (1.0 + 0.5 ** (s + 0.5)) / 3.0
        time = (2.0 * const * K0 / N / f) ** (2.0 / (3.0 + 2.0 * s))
        f = 2.0 * np.pi ** (2 * s) * np.sum(I ** s * a2 * np.exp(-I * np.pi ** 2 * time))
    return t - (2.0 * N * np.sqrt(np.pi) * f) ** (-2.0 / 5.0)


def _isj_root(N, I, a2):
    """The reference implementation's root search: a bracket [0, tol] widened until the fixed point is found."""
    n = max(min(1050, N), 50)
    tol = 1e-12 + 0.01 * (n - 50) / 1000.0
    while True:
        try:
            lo, hi = _isj_fixed_point(0.0, N, I, a2), _isj_fixed_point(tol, N, I, a2)
            if np.isfinite(lo) and np.isfinite(hi) and lo * hi < 0:
                return _opt.brentq(_isj_fixed_point, 0.0, tol, args=(N, I, a2))
        except (FloatingPointError, ValueError, ZeroDivisionError):
            pass
        if tol >= 0.1:
            grid = np.linspace(0.0, 0.1, 200)[1:]
            vals = np.abs([_isj_fixed_point(t, N, I, a2) for t in grid])
            return float(grid[int(np.nanargmin(vals))])
        tol = min(2.0 * tol, 0.1)


def _binned(x, w, n_grid, pad):
    """Weighted histogram of ``x`` on ``n_grid`` cells over [min - pad * range, max + pad * range]."""
    lo, hi = float(np.min(x)), float(np.max(x))
    R0 = hi - lo
    MIN, MAX = lo - pad * R0, hi + pad * R0
    p, _ = np.histogram(x, bins=n_grid, range=(MIN, MAX), weights=w)
    return p / np.sum(p), MIN, MAX


def isj_bandwidth(x, weights=None, n=None, n_grid=2 ** 14):
    """Improved Sheather-Jones bandwidth (Botev, Grotowski & Kroese 2010, Ann. Stat. 38, 2916) of ``x``.

    ``n``: the sample size the rule assumes (default: the Kish size of the weights, i.e. the number of states).
    The grid size and the padding of half the data range are the reference implementation's defaults."""
    x = np.asarray(x, float).reshape(-1)
    w = _weights(len(x), weights)
    N = float(n) if n is not None else _kish(w)
    if np.ptp(x) == 0:
        return 0.0
    p, MIN, MAX = _binned(x, w, n_grid, 0.5)
    a = _fft.dct(p, type=2, norm=None)
    I = np.arange(1, n_grid, dtype=float) ** 2
    a2 = (a[1:] / 2.0) ** 2
    t = _isj_root(N, I, a2)
    return float(np.sqrt(t) * (MAX - MIN))


def kl_kde(u, weights=None, n=None, n_grid=2 ** 14):
    """KL (bits) of the distribution of ``u`` against Uniform(0, 1), from a Gaussian KDE of ``z = Phi^-1(u)``
    against N(0, 1). Bandwidth: ISJ with sample size ``n`` (default: the Kish size of the weights). The KDE is
    the heat-kernel smoothing of the binned data (reflecting ends), as in Botev et al.; the integral is the
    midpoint sum on its grid. Returns ``(bits, bandwidth_z)``."""
    u = np.asarray(u, float).reshape(-1)
    z = _sp.ndtri(u)
    w = _weights(len(z), weights)
    N = float(n) if n is not None else _kish(w)
    if np.ptp(z) == 0:
        return np.nan, 0.0
    p, MIN, MAX = _binned(z, w, n_grid, 0.5)
    R = MAX - MIN
    a = _fft.dct(p, type=2, norm=None)
    k = np.arange(n_grid, dtype=float)
    I = k[1:] ** 2
    t = _isj_root(N, I, (a[1:] / 2.0) ** 2)
    sm = _fft.idct(_fft.dct(p, type=2, norm="ortho") * np.exp(-k ** 2 * np.pi ** 2 * t / 2.0), type=2,
                   norm="ortho")
    sm = np.clip(sm, 0.0, None)
    sm /= np.sum(sm)
    dz = R / n_grid
    zc = MIN + (np.arange(n_grid) + 0.5) * dz
    f = sm / dz
    m = sm > 0
    kl = np.sum(sm[m] * (np.log(f[m]) - _st.norm.logpdf(zc[m])))
    return float(kl / LN2), float(np.sqrt(t) * R)


# ---------------------------------------------------------------------------------------------------------------
# equal-prior-mass histogram in u
# ---------------------------------------------------------------------------------------------------------------
def kl_histogram(u, weights=None, n=None, bins="fd", n_prior=None):
    """Plug-in KL (bits) over bins of equal prior mass: ``sum_b p_b log2(p_b / pi_b)``.

    ``bins``: an integer number of bins, or ``"fd"`` (Freedman-Diaconis on ``u``: width 2 IQR n^(-1/3), with
    ``n`` the sample size, default the Kish size). With ``n_prior`` = M (empirical u), bin edges fall on gap
    boundaries of the prior draws (multiples of 1 / (M + 1), at least one gap per bin), so each bin's prior mass
    is a sum of whole spacings with expectation ``pi_b``. Returns ``(bits, number_of_bins)``."""
    u = np.asarray(u, float).reshape(-1)
    w = _weights(len(u), weights)
    N = float(n) if n is not None else _kish(w)
    if bins == "fd":
        q25, q75 = _wquantile(u, w, [0.25, 0.75])
        h = 2.0 * (q75 - q25) * N ** (-1.0 / 3.0)
        if not h > 0:
            h = 1.0 / (n_prior + 1.0) if n_prior else np.nan
        K = int(np.ceil(1.0 / h)) if np.isfinite(h) else 1
    else:
        K = int(bins)
    if n_prior:
        G = int(n_prior) + 1                                   # gaps
        j = max(1, int(round(G / K)))
        edges = np.unique(np.concatenate([np.arange(0, G, j), [G]])) / G
    else:
        edges = np.linspace(0.0, 1.0, K + 1)
    pi = np.diff(edges)
    idx = np.clip(np.searchsorted(edges, u, side="right") - 1, 0, len(pi) - 1)
    p = np.bincount(idx, weights=w, minlength=len(pi))
    m = p > 0
    return float(np.sum(p[m] * np.log2(p[m] / pi[m]))), len(pi)


def _wquantile(x, w, qs):
    o = np.argsort(x)
    xs, cw = x[o], np.cumsum(w[o])
    cw = (cw - 0.5 * w[o]) / cw[-1]
    return np.interp(qs, cw, xs)


# ---------------------------------------------------------------------------------------------------------------
# prior coverage
# ---------------------------------------------------------------------------------------------------------------
def binary_kl_bits(p, pi):
    """KL (bits) of Bernoulli(p) against Bernoulli(pi)."""
    out = 0.0
    if p > 0:
        out += p * math.log2(p / pi)
    if p < 1:
        out += (1 - p) * math.log2((1 - p) / (1 - pi))
    return out


def coverage_check(values, prior_draws, weights=None, intervals=2, confidence=None):
    """Prior draws inside each of ``intervals`` equal-posterior-mass intervals of ``values``.

    The intervals come from the posterior alone (its quantiles, the outer ones closed at the extreme states), so
    the count in each is Binomial(M, prior mass). ``covered`` is False when any interval holds no prior draw.
    With ``confidence`` (e.g. 0.95, a user choice), each empty interval A gets the one-sided Clopper-Pearson limit
    ``pi_U = 1 - (alpha / B)^(1/M)`` on its prior mass (Bonferroni over the B intervals) and the data-processing
    lower bound ``I >= KL(Bernoulli(1/B) || Bernoulli(pi_U))``; ``lower_bound_bits`` is the largest. **Conditional**
    on the posterior mass of A being exactly 1/B: the posterior quantiles' own Monte Carlo error is not included."""
    x = np.asarray(values, float).reshape(-1)
    w = _weights(len(x), weights)
    s = np.sort(np.asarray(prior_draws, float).reshape(-1))
    M = len(s)
    B = int(intervals)
    qs = _wquantile(x, w, np.linspace(0.0, 1.0, B + 1)[1:-1])
    edges = np.concatenate([[np.min(x)], qs, [np.max(x)]])
    counts = (np.searchsorted(s, edges[1:], side="right") - np.searchsorted(s, edges[:-1], side="left"))
    out = {"intervals": B, "counts": counts, "edges": edges, "covered": bool(np.all(counts > 0)),
           "lower_bound_bits": np.nan, "confidence": confidence}
    if confidence is not None and not out["covered"]:
        alpha = 1.0 - float(confidence)
        pi_u = -np.expm1(np.log(alpha / B) / M)
        out["pi_upper"] = float(pi_u)
        out["lower_bound_bits"] = binary_kl_bits(1.0 / B, pi_u) if pi_u < 1.0 / B else 0.0
    return out


def _dirichlet_u(g, M, rng):
    """``u`` of each value under one draw of the uniform order statistics of M prior draws, keeping each value's
    position inside its gap: ``g = u (M + 1)`` is gap index + fraction; ``U_(r) + frac (U_(r+1) - U_(r))`` with
    U_(0) = 0, U_(M+1) = 1 (spacings Dirichlet(1, ..., 1))."""
    e = rng.exponential(size=M + 1)
    U = np.concatenate([[0.0], np.cumsum(e)]) / np.sum(e)
    r = np.clip(np.floor(g).astype(int), 0, M)
    frac = g - r
    return U[r] + frac * (U[r + 1] - U[r])


def gaussian_bound_bits(u, weights=None):
    """``1/2 [mu^2 + s^2 - 1 - ln s^2] / ln 2`` of ``z = Phi^-1(u)``: a lower bound on the population KL. Its
    finite-sample estimate can exceed the true KL and is positive under the null: internal validation only."""
    z = _sp.ndtri(np.asarray(u, float))
    w = _weights(len(z), weights)
    mu = np.sum(w * z)
    s2 = np.sum(w * (z - mu) ** 2)
    return float(0.5 * (mu ** 2 + s2 - 1.0 - np.log(s2)) / LN2)


# ---------------------------------------------------------------------------------------------------------------
# the estimate
# ---------------------------------------------------------------------------------------------------------------
def _estimate(u, w, n, estimator, bins, n_prior):
    if estimator == "kde":
        return kl_kde(u, w, n=n)[0]
    if estimator == "histogram":
        return kl_histogram(u, w, n=n, bins=bins, n_prior=n_prior)[0]
    raise ValueError("estimator: 'kde' or 'histogram'")


def kl_to_prior_1d(posterior, prior_draws=None, prior_cdf=None, weights=None, n=None, estimator="kde",
                   bins="fd", coverage_intervals=2, confidence=None, prior_spread=0, half_split=True, seed=0):
    """Marginal information gain (bits) of one quantity.

    Parameters
    ----------
    posterior : (n_states,) array
        Posterior values of the quantity, in recording order (the half split uses the order).
    prior_draws : (M,) array, optional
        Values of the quantity on exact draws of the full joint prior.
    prior_cdf : callable, optional
        Analytic prior CDF (only where the marginal truly is analytic). Takes precedence over ``prior_draws``.
    weights : (n_states,) array, optional
    n : float, optional
        Sample size the bandwidth / bin rule assumes (default: the Kish size of the weights). Whether to pass an
        effective sample size is a Phase 1 validation question.
    estimator : "kde" | "histogram"
    bins : int or "fd"
        Histogram bins (histogram estimator only).
    coverage_intervals : int
        Equal-posterior-mass intervals checked for prior draws (prior draws only).
    confidence : float, optional
        Confidence level of the conditional lower bound reported when coverage fails (a user choice).
    prior_spread : int
        Replicates of the Dirichlet spacing law propagated through the estimate (0: off). Conditional on the
        observed gaps and posterior occupancy; a diagnostic, reported separately.
    half_split : bool
        Estimate on the first and the second half of the states (a stability diagnostic, not a standard error).

    Returns
    -------
    dict with ``bits``, ``status`` ("resolved" | "unresolved"), ``reason``, ``estimator``, ``n_states``, ``M``
    (None with an analytic CDF), ``coverage`` (the :func:`coverage_check` result), ``lower_bound_bits``,
    ``prior_spread_sd`` and ``prior_spread_bits``, ``half_split_bits``. ``bits`` is NaN when unresolved for lack
    of coverage: no estimate is made there."""
    x = np.asarray(posterior, float).reshape(-1)
    w = _weights(len(x), weights)
    out = {"estimator": estimator, "n_states": len(x), "M": None, "bits": np.nan, "status": "resolved",
           "reason": "", "coverage": None, "lower_bound_bits": np.nan, "prior_spread_sd": np.nan,
           "prior_spread_bits": None, "half_split_bits": None}
    analytic = prior_cdf is not None
    if not analytic:
        if prior_draws is None:
            raise ValueError("kl_to_prior_1d: give prior_cdf or prior_draws")
        prior_draws = np.asarray(prior_draws, float).reshape(-1)
        out["M"] = M = len(prior_draws)
        cov = coverage_check(x, prior_draws, w, intervals=coverage_intervals, confidence=confidence)
        out["coverage"] = cov
        if not cov["covered"]:
            out["status"] = "unresolved"
            out["reason"] = (f"{int(np.sum(cov['counts'] == 0))} of {cov['intervals']} equal-posterior-mass "
                             f"intervals contain no prior draw (M = {M})")
            out["lower_bound_bits"] = cov["lower_bound_bits"]
            return out
    else:
        M = None
    u = prior_cdf_values(x, prior_draws=None if analytic else prior_draws, prior_cdf=prior_cdf)
    out["bits"] = _estimate(u, w, n, estimator, bins, M)
    if not np.isfinite(out["bits"]):
        out["status"], out["reason"] = "unresolved", "the estimator is undefined on these values"
    if prior_spread and not analytic:
        rng = np.random.default_rng(seed)
        g = u * (M + 1)
        reps = [_estimate(_dirichlet_u(g, M, rng), w, n, estimator, bins, M) for _ in range(int(prior_spread))]
        out["prior_spread_bits"] = np.asarray(reps)
        out["prior_spread_sd"] = float(np.std(reps, ddof=1)) if len(reps) > 1 else np.nan
    if half_split and len(x) >= 4:
        h = len(x) // 2
        halves = []
        for sl in (slice(0, h), slice(h, 2 * h)):
            wh = w[sl] / np.sum(w[sl])
            nh = None if n is None else n / 2.0
            halves.append(_estimate(u[sl], wh, nh, estimator, bins, M))
        out["half_split_bits"] = tuple(halves)
    return out
