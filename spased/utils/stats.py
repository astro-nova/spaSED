"""Weighted summaries shared by every report (maps, SED bands, corners, tables).

One implementation of weighted quantiles, so that uncertainty bands drawn by
different plots of the same result agree. Weights are posterior sample
weights (unequal after combining regions); ``None`` means equal weights.
"""

import numpy as np

__all__ = ["weighted_quantile", "weighted_mean", "kish_ess", "normalize_weights"]


def normalize_weights(weights, n):
    """Weights summing to one (equal when None); negative or non-finite
    weights are refused."""
    if weights is None:
        return np.full(n, 1.0 / max(n, 1))
    w = np.asarray(weights, dtype=float).reshape(-1)
    if w.size != n:
        raise ValueError(f"{w.size} weights for {n} samples")
    if not np.all(np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be finite, non-negative and not all zero")
    return w / w.sum()


def weighted_quantile(values, q, weights=None, axis=0):
    """Quantiles ``q`` (fractions in [0, 1]) of ``values`` along ``axis`` with
    sample ``weights`` (the weighted empirical CDF, linearly interpolated
    between sample midpoints; equal weights reproduce ``np.quantile``'s
    ``"hazen"`` rule). NaN values are ignored. Returns shape
    ``(len(q),) + values.shape without axis``."""
    x = np.moveaxis(np.asarray(values, dtype=float), axis, 0)
    n = x.shape[0]
    w = normalize_weights(weights, n)
    q = np.atleast_1d(np.asarray(q, dtype=float))
    cols = np.ascontiguousarray(x.reshape(n, -1).T)       # (n_columns, n)
    # All columns at once: excluded entries (non-finite or zero weight) sort
    # last with zero weight, and the interpolation is clamped to each
    # column's n_ok included entries (np.interp's end rule).
    ok = np.isfinite(cols) & (w > 0)
    if ok.all() and np.all(w == w[0]):           # the same CDF in every column
        v = np.sort(cols, axis=1)
        cdf = np.broadcast_to((np.arange(n) + 0.5) / n, cols.shape).copy()
    else:
        order = np.argsort(np.where(ok, cols, np.inf), axis=1, kind="stable")
        v = np.take_along_axis(cols, order, axis=1)
        ww = np.where(ok, w, 0.0)[np.arange(len(cols))[:, None], order]
        total = ww.sum(axis=1, keepdims=True)
        ww /= np.where(total > 0, total, 1.0)
        cdf = np.cumsum(ww, axis=1) - 0.5 * ww
    n_ok = ok.sum(axis=1)
    last = np.maximum(n_ok - 1, 0)[:, None]
    cdf[np.arange(n)[None, :] >= n_ok[:, None]] = np.inf  # never counted below q
    out = np.empty((len(q), len(cols)))
    with np.errstate(invalid="ignore", divide="ignore"):
        for i, qi in enumerate(q):
            k = np.sum(cdf <= qi, axis=1, keepdims=True)
            lo, hi = np.minimum(np.maximum(k - 1, 0), last), np.minimum(k, last)
            v_lo, v_hi = (np.take_along_axis(v, j, axis=1)[:, 0] for j in (lo, hi))
            c_lo, c_hi = (np.take_along_axis(cdf, j, axis=1)[:, 0] for j in (lo, hi))
            t = np.where(c_hi > c_lo, (qi - c_lo) / (c_hi - c_lo), 0.0)
            out[i] = v_lo + t * (v_hi - v_lo)
    out[:, n_ok == 0] = np.nan
    return out.reshape((len(q),) + x.shape[1:])


def weighted_mean(values, weights=None, axis=0):
    x = np.moveaxis(np.asarray(values, dtype=float), axis, 0)
    w = normalize_weights(weights, x.shape[0])
    return np.tensordot(w, x, axes=(0, 0))


def kish_ess(weights):
    """Kish effective number of equally weighted samples, ``1 / sum w^2``.
    A property of the weights only; it is not a time-correlation ESS."""
    w = normalize_weights(weights, len(np.asarray(weights)))
    return float(1.0 / np.sum(w ** 2))
