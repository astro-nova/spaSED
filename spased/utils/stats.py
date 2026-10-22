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
    flat = x.reshape(n, -1)
    out = np.full((len(q), flat.shape[1]), np.nan)
    for j in range(flat.shape[1]):
        col = flat[:, j]
        ok = np.isfinite(col) & (w > 0)
        if not ok.any():
            continue
        order = np.argsort(col[ok])
        v, ww = col[ok][order], w[ok][order]
        ww = ww / ww.sum()
        cdf = np.cumsum(ww) - 0.5 * ww
        out[:, j] = np.interp(q, cdf, v)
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
