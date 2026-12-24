"""
autocorr.py -- autocorrelation times and effective sample sizes of sampler traces (host, float64, numpy only).

Convention (Dau & Chopin 2022): ``tau = v_inf / (2 Var)``, so an uncorrelated chain has tau = 1/2 and the
effective sample size of ``P`` draws is ``P / (2 tau)``.

- :func:`tau_geyer_ims`: Geyer's (1992) initial monotone sequence on the (pooled) autocovariances. Valid for
  reversible kernels only.
- :func:`tau_tukey_hanning`: the spectral estimate with a Tukey-Hanning window of bandwidth ``floor(sqrt(P))``
  (Flegal & Jones 2010); valid for nonreversible kernels.
- :func:`tau_batch_means`: non-overlapping batch means with batch length ``floor(sqrt(P))`` (Flegal & Jones
  2010, the n^(1/2) rule); valid for nonreversible kernels.
- :func:`tau_chain_means`: from the spread of whole chains' means, for several chains only. It sees correlations
  the chains' own series are too short to show (2026-12-22: those gave 1.7 times too many independent draws on the
  3 x 3 mock).
- :func:`assess_trace`: all of them, the effective sample size from the largest, and whether the trace's
  correlation time is resolved (:data:`RESOLUTION_RULE`).

The first three are the estimators of the development drivers (``spased.dev.smc_mutation`` and
``spased.dev.nrpt_physical``); batch means also take several chains here.
"""

import numpy as np

__all__ = ["mchain_autocovariance", "tau_geyer_ims", "tau_tukey_hanning", "tau_batch_means", "tau_chain_means", "assess_trace",
           "RESOLUTION_RULE"]


def mchain_autocovariance(X):
    """Autocovariances ``gamma_k``, k = 0..P-1, pooled over M chains ``X`` ``(M, P)`` around the overall mean
    (Dau & Chopin 2022, §4.3): ``gamma_k = sum_m sum_t xc[m, t] xc[m, t + k] / (M P)``."""
    X = np.asarray(X, dtype=np.float64)
    M, P = X.shape
    xc = X - X.mean()
    n = 1 << int(np.ceil(np.log2(2 * P)))
    f = np.fft.rfft(xc, n=n, axis=1)
    acf = np.fft.irfft(f * np.conj(f), n=n, axis=1)[:, :P].sum(axis=0)
    return acf / (M * P)


def _tau(v, gamma0):
    if not (np.isfinite(v) and np.isfinite(gamma0)) or gamma0 <= 0 or v <= 0:
        return np.nan
    return float(v / (2.0 * gamma0))


def tau_geyer_ims(X):
    """``tau = v_inf / (2 Var)`` of chains ``X`` ``(M, P)`` with v_inf from Geyer's (1992) initial monotone
    sequence on the pooled autocovariances (reversible kernels). NaN when undefined."""
    g = mchain_autocovariance(X)
    n = len(g) // 2
    if n < 1:
        return np.nan
    G = g[0:2 * n:2] + g[1:2 * n:2]
    bad = np.flatnonzero(G <= 0)
    m = int(bad[0]) if bad.size else n
    if m == 0:
        return np.nan
    G = np.minimum.accumulate(G[:m])
    return _tau(-g[0] + 2.0 * G.sum(), g[0])


def tau_tukey_hanning(X):
    """Spectral (Tukey-Hanning window) version of :func:`tau_geyer_ims` for nonreversible kernels (Flegal &
    Jones 2010), bandwidth ``b = floor(sqrt(P))``."""
    g = mchain_autocovariance(X)
    P = len(g)
    b = max(1, int(np.floor(np.sqrt(P))))
    k = np.arange(1, min(b, P))
    w = 0.5 * (1.0 + np.cos(np.pi * k / b))
    return _tau(g[0] + 2.0 * np.sum(w * g[k]), g[0])


def tau_batch_means(x):
    """Autocorrelation time of one chain ``x`` (P,), or of chains (M, P) around their common mean, by non-overlapping
    batch means, batch size b = floor(sqrt(P)) (Flegal & Jones 2010); valid for nonreversible kernels. NaN when
    undefined (fewer than 2 batches, constant chain)."""
    x = np.atleast_2d(np.asarray(x, np.float64))
    P = x.shape[1]
    b = int(np.floor(np.sqrt(P)))
    a = P // b if b >= 1 else 0
    v = float(np.var(x, ddof=1)) if x.size > 1 else np.nan
    if a < 2 or not np.isfinite(v) or v <= 0:
        return np.nan
    m = x[:, :a * b].reshape(-1, b).mean(axis=1)
    return float(b * np.var(m, ddof=1) / (2.0 * v))


def tau_chain_means(X):
    """Autocorrelation time of chains ``X`` ``(M, P)`` from the spread of their means: batch means with a whole chain as
    the batch. Chains that stay apart give about ``P / 2``. NaN for one chain or constant values."""
    X = np.atleast_2d(np.asarray(X, np.float64))
    v = float(np.var(X, ddof=1)) if X.size > 1 else np.nan
    if len(X) < 2 or not np.isfinite(v) or v <= 0:
        return np.nan
    return float(X.shape[1] * np.var(X.mean(axis=1), ddof=1) / (2.0 * v))


RESOLUTION_RULE = ("resolved when all estimates are finite and the longest correlation length any of them "
                   "gives, 2 tau_max (the integrated autocorrelation time in recorded steps), is shorter than the "
                   "window floor(sqrt(P)) of the batch-means and Tukey-Hanning estimators. Those two cannot see "
                   "correlations longer than their window (they saturate near window / 2 and are then biased low, "
                   "Flegal & Jones 2010); Geyer's sequence has no window, so a long correlation it finds marks the "
                   "windowed estimates as truncated. Geyer's estimator assumes reversibility and is used here only as "
                   "this conservative check and in tau_max, as the NRPT report has always done. For several chains, P is "
                   "the length of one, and the spread of the chains' means is a further estimate. A condition of the "
                   "estimators, not a statistical threshold.")


def assess_trace(x):
    """Autocorrelation times of one trace ``x`` (P,), or of chains (M, P), by the estimators above, the effective sample
    size ``n / (2 tau_max)`` of the n values from the largest (the conservative choice of the NRPT report), and whether the correlation
    time is resolved (:data:`RESOLUTION_RULE`). Returns ``{"n", "tau_geyer", "tau_tukey_hanning",
    "tau_batch_means", "tau_chain_means", "tau_max", "ess", "window", "resolved", "reason"}``; when ``resolved`` is False, ``ess`` is
    an upper bound. A trace with values that are not finite is not resolved, and gets no estimates: without them the
    remaining values are no longer evenly spaced."""
    x = np.atleast_2d(np.asarray(x, np.float64))
    n, P = x.size, x.shape[1]
    bad = int(np.sum(~np.isfinite(x)))
    out = {"n": n, "tau_geyer": np.nan, "tau_tukey_hanning": np.nan, "tau_batch_means": np.nan, "tau_chain_means": np.nan,
           "tau_max": np.nan, "ess": np.nan, "window": int(np.floor(np.sqrt(P))) if P else 0,
           "resolved": False, "reason": ""}
    if bad:
        out["reason"] = f"{bad} of {n} values are not finite"
        return out
    if P < 4 or not np.var(x) > 0:
        out["reason"] = "fewer than 4 values or a constant trace"
        return out
    out["tau_geyer"] = tau_geyer_ims(x)
    out["tau_tukey_hanning"] = tau_tukey_hanning(x)
    out["tau_batch_means"] = tau_batch_means(x)
    used = [out["tau_geyer"], out["tau_tukey_hanning"], out["tau_batch_means"]]
    if len(x) > 1:
        out["tau_chain_means"] = tau_chain_means(x)
        used.append(out["tau_chain_means"])
    fin = [t for t in used if np.isfinite(t) and t > 0]
    if fin:
        out["tau_max"] = max(fin)
        out["ess"] = n / (2.0 * out["tau_max"])
    if len(fin) < len(used):
        out["reason"] = "an estimator is undefined on this trace"
    elif 2.0 * out["tau_max"] < out["window"]:
        out["resolved"] = True
    else:
        out["reason"] = (f"correlation length 2 tau = {2 * out['tau_max']:.0f} recorded steps reaches the "
                         f"windowed estimators' window ({out['window']}): the effective sample size is an upper "
                         "bound")
    return out
