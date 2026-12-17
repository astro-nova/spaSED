"""
readiness.py -- warmup readiness statistics for the physical NRPT (development; numpy only).

Design: todo/nrpt_readiness.md (revised 2026-12-17). The check decides whether the ladder, metric and step
distributions can be frozen together, from one fixed window of W post-swap observations per sweep at each rung of
the band containing beta = 1 (time order, repeats included; whole pairs of sweeps so that the DEO parity is kept):

* within each rung (``within_rung``): the two halves E, F of the window compared per scalar trace (mean shift
  ``d_x`` in pooled within-half sd, variance change ``d_v``), the change of correlation ``r_ij`` between pairs of
  the original collective coordinates, and the information per half (``u`` at block lengths b and 2b, b the largest
  power of two <= sqrt(n), n = W/2);
* at the build rung (``build_rung``): the window's states against the metric's source in its whitened collective
  coordinates z = L^{-1}(a - D c), L L^T = C_a: the centre displacement ``g = ||mean z||`` and the largest
  log-spread change ``h = max |log lambda_i(cov z)| / 2``;
* ``scores`` collects the seven maxima T; ``decide`` applies the priority table of the design once scales ``s_j``
  and a joint cutoff ``q`` exist. Without them (the first implementation: diagnostic mode) it returns
  ``"diagnostic"`` with the scores, so nothing acts on an uncalibrated rule.

**The tests that act (user, 2026-12-17: simple statistical tests, reported with their p-value and sigma; warn beyond
2 sigma; the user may continue):** :func:`trend_test` (is the mean still drifting? Spearman rank correlation between
time and the batch means of each collective coordinate at the cold rung, Bonferroni over coordinates) and
:func:`centre_test` (was the metric built where the chain now is? the Mahalanobis distance of the window's mean at the build
rung from the metric's centre in the metric's covariance, against chi-square), combined by :func:`check`. The seven scores below remain
as diagnostics.

Decisions of the seven-score diagnostics: ``"invalid"`` (missing / non-finite traces, an immobile free coordinate, a rank failure, unresolved
periodicity: blocks the freeze), ``"drift"`` and ``"mismatch"`` (rebuild, recalibrate, reassess),
``"information_limited"`` (freeze with a warning), ``"ready"``. These are diagnostics on possibly drifting data,
not stationary confidence statements.
"""

import numpy as np

__all__ = ["READINESS_VERSION", "block_lengths", "trailing_window", "within_rung", "whiten", "build_rung",
           "scores", "decide", "SCORE_NAMES", "sigma_from_p", "trend_test", "centre_test", "check"]

READINESS_VERSION = "2026-12-17b"     # b: trend and centre tests (user 2026-12-17)
SCORE_NAMES = ("d_mean", "d_var", "d_corr", "g", "h", "u", "u_growth")
_RANK_TOL = 1e-12          # as physical_kernel._RANK_TOL: eigenvalue <= tol x the largest counts as rank deficient
_MIN_BLOCKS = 4            # the design's feasibility guard per scale and half (an experimental choice)


def block_lengths(n):
    """``(b, 2b)``: b the largest power of two <= sqrt(n) (n the half-window length)."""
    n = int(n)
    if n < 1:
        raise ValueError("block_lengths: n >= 1")
    b = 1 << int(np.floor(np.log2(np.sqrt(n))))
    while (2 * b) * (2 * b) <= n:                                    # guard float rounding
        b *= 2
    while b * b > n:
        b //= 2
    return b, 2 * b


def trailing_window(X, W=None):
    """The trailing whole-pair window of ``X`` (T, ...): its last ``W`` rows (default: the largest multiple of four),
    with the number of leading rows discarded."""
    X = np.asarray(X)
    T = len(X)
    W = (T // 4) * 4 if W is None else int(W)
    if W % 4 or W > T or W < 4:
        raise ValueError(f"trailing_window: W must be a multiple of four within the record (W {W}, T {T})")
    return X[T - W:], T - W


def _info(h, b):
    """u at block length b for each column of one half ``h`` (n, m): sqrt(V_b / (n_used var)), V_b = b var(block
    means); with the block count, a flag for vanishing block variance with varying observations (periodicity), and
    inf where the half does not vary (no information)."""
    n = len(h)
    m_ = n // b
    if m_ < 2:
        return np.full(h.shape[1], np.inf), m_, np.zeros(h.shape[1], bool)
    hb = h[n - m_ * b:]                                              # whole blocks from the end of the half
    means = hb.reshape(m_, b, -1).mean(axis=1)
    V = b * np.var(means, axis=0, ddof=1)
    v = np.var(h, axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.sqrt(V / (m_ * b * v))
    u = np.where(v > 0, u, np.inf)
    periodic = (v > 0) & (V == 0)
    return u, m_, periodic


def _products(Z):
    """Centred squares and cross-products of the columns of ``Z`` (n, k), each centred on its own (half's) mean:
    the traces whose drift and information concern the covariance."""
    Zc = Z - Z.mean(axis=0)
    i, j = np.triu_indices(Z.shape[1])
    return Zc[:, i] * Zc[:, j], list(zip(i.tolist(), j.tolist()))


def within_rung(X, names=None, pair_cols=None, product_cols=None, min_blocks=_MIN_BLOCKS):
    """The within-window statistics of one rung.

    ``X`` (W, m): scalar traces in time order, one post-swap observation per sweep, W a multiple of four (use
    :func:`trailing_window`). ``names``: the traces' labels. ``pair_cols``: columns whose pairwise correlations are
    compared between the halves (the original collective coordinates). ``product_cols``: columns (normally the
    whitened coordinates z) whose centred squares and cross-products enter the information score.
    Returns a dict of per-trace arrays, the responsible traces of each maximum and validity flags."""
    X = np.asarray(X, np.float64)
    if X.ndim != 2 or len(X) % 4 or len(X) < 8:
        raise ValueError("within_rung: X must be (W, m) with W a multiple of four and at least 8")
    W, m = X.shape
    names = list(names) if names is not None else [f"x{i}" for i in range(m)]
    n = W // 2
    E, F = X[:n], X[n:]
    out = {"W": W, "n": n, "names": names, "problems": []}
    finite = np.all(np.isfinite(X), axis=0)
    if not finite.all():
        out["problems"].append("non-finite trace: " + ", ".join(np.asarray(names)[~finite]))
    vE, vF = np.var(E, axis=0, ddof=1), np.var(F, axis=0, ddof=1)
    s2 = 0.5 * (vE + vF)
    immobile = finite & (s2 == 0)
    if immobile.any():
        out["problems"].append("immobile (constant over the window): " + ", ".join(np.asarray(names)[immobile]))
    with np.errstate(divide="ignore", invalid="ignore"):
        d_mean = np.where(s2 > 0, np.abs(F.mean(0) - E.mean(0)) / np.sqrt(s2), np.nan)
        d_var = np.where(s2 > 0, np.abs(vF - vE) / (2.0 * s2), np.nan)
    out.update(d_mean=d_mean, d_var=d_var, var_E=vE, var_F=vF, mean_E=E.mean(0), mean_F=F.mean(0))
    # correlation change between pairs
    r = np.zeros((0,))
    pairs = []
    if pair_cols is not None and len(pair_cols) > 1:
        pc = list(pair_cols)
        cE, cF = np.corrcoef(E[:, pc].T), np.corrcoef(F[:, pc].T)
        i, j = np.triu_indices(len(pc), 1)
        r = np.abs(cF[i, j] - cE[i, j])
        pairs = [(names[pc[a]], names[pc[b]]) for a, b in zip(i, j)]
    out.update(d_corr=r, corr_pairs=pairs)
    # information, scalars and (optionally) products
    b, b2 = block_lengths(n)
    out["blocks"] = (b, b2)
    traces = [E, F]
    labels = list(names)
    if product_cols is not None and len(product_cols):
        PE, lab = _products(E[:, list(product_cols)])
        PF, _ = _products(F[:, list(product_cols)])
        traces = [np.concatenate([E, PE], 1), np.concatenate([F, PF], 1)]
        labels += [f"{names[product_cols[a]]}*{names[product_cols[c]]}" for a, c in lab]
    u_b, u_2b, periodic, nblocks = [], [], np.zeros(len(labels), bool), []
    for h in traces:
        ub, mb, pb = _info(h, b)
        u2, m2, p2 = _info(h, b2)
        u_b.append(ub)
        u_2b.append(u2)
        periodic |= pb & p2
        nblocks.append((mb, m2))
    u_b, u_2b = np.max(u_b, axis=0), np.max(u_2b, axis=0)            # the worse half
    if b < 2 or min(min(nb_) for nb_ in nblocks) < int(min_blocks):
        out["short_record"] = True
    else:
        out["short_record"] = False
    if periodic.any():
        out["problems"].append("unresolved periodicity: " + ", ".join(np.asarray(labels)[periodic]))
    with np.errstate(invalid="ignore"):                               # inf - inf for traces without information
        growth = np.where(np.isfinite(u_2b) & np.isfinite(u_b), np.maximum(0.0, u_2b - u_b), np.inf)
    out.update(u=np.maximum(u_b, u_2b), u_growth=growth, info_labels=labels, blocks_per_half=nblocks)
    return out


def whiten(a, c_a, Ca):
    """``z = L^{-1}(a - c_a)`` for rows ``a`` (n, k), ``L L^T = Ca`` (Cholesky). Raises ValueError for a covariance
    that is not numerically positive definite (a failed build)."""
    Ca = 0.5 * (np.asarray(Ca, np.float64) + np.asarray(Ca, np.float64).T)
    ev = np.linalg.eigvalsh(Ca)
    if not (np.all(np.isfinite(ev)) and ev.min() > _RANK_TOL * ev.max()):
        raise ValueError(f"whiten: the source covariance is not numerically positive definite ({ev.tolist()})")
    L = np.linalg.cholesky(Ca)
    d = np.asarray(a, np.float64) - np.asarray(c_a, np.float64)
    return np.linalg.solve(L, d.T).T


def build_rung(Z):
    """Centre displacement and spread change of whitened coordinates ``Z`` (W, k) (the window's states at the build
    rung against the metric's source): ``g = ||mean z||`` (the largest displacement over unit-variance directions of
    the source metric), ``h = max_i |log lambda_i(S)| / 2`` with S the window's covariance of z (exp(h): the largest
    change in directional sd, either way), the directions, and a rank flag."""
    Z = np.asarray(Z, np.float64)
    zbar = Z.mean(axis=0)
    S = np.cov(Z.T, ddof=1).reshape(Z.shape[1], Z.shape[1])
    S = 0.5 * (S + S.T)
    lam, U = np.linalg.eigh(S)
    full_rank = bool(np.all(np.isfinite(lam)) and lam.min() > _RANK_TOL * lam.max())
    g = float(np.linalg.norm(zbar))
    if full_rank:
        logs = np.log(lam)
        i = int(np.argmax(np.abs(logs)))
        h, h_dir = 0.5 * float(abs(logs[i])), U[:, i]
    else:
        h, h_dir = np.inf, None
    return {"g": g, "g_direction": zbar / g if g > 0 else zbar, "h": h, "h_direction": h_dir,
            "eigenvalues": lam, "full_rank": full_rank}


def scores(rungs, build=None):
    """The seven scores T of one look: maxima over the band's rungs (``rungs``: :func:`within_rung` results) and the
    build rung's :func:`build_rung` result. Returns ``(T dict, details)`` with the responsible traces and every
    problem found; empty families give NaN (omitted by design)."""
    T = {k: np.nan for k in SCORE_NAMES}
    who = {}
    problems = []

    def upd(key, vals, labels, tag):
        vals = np.asarray(vals, float)
        ok = np.isfinite(vals)
        if ok.any():
            i = int(np.nanargmax(np.where(ok, vals, -np.inf)))
            if not np.isfinite(T[key]) or vals[i] > T[key]:
                T[key] = float(vals[i])
                who[key] = (tag, labels[i])

    short = False
    for tag, ro in enumerate(rungs):
        problems += [f"rung {tag}: {p}" for p in ro["problems"]]
        short |= bool(ro["short_record"])
        upd("d_mean", ro["d_mean"], ro["names"], tag)
        upd("d_var", ro["d_var"], ro["names"], tag)
        if len(ro["d_corr"]):
            upd("d_corr", ro["d_corr"], [f"{a}~{b}" for a, b in ro["corr_pairs"]], tag)
        upd("u", ro["u"], ro["info_labels"], tag)
        upd("u_growth", ro["u_growth"], ro["info_labels"], tag)
    if build is not None:
        T["g"], T["h"] = float(build["g"]), float(build["h"])
        if not build["full_rank"]:
            problems.append("build rung: the window's covariance of z is rank deficient")
    return T, {"responsible": who, "problems": problems, "short_record": short}


def decide(T, details, scales=None, q=None):
    """The decision of one look (the design's priority table). ``scales`` ``{score: s_j}`` and the joint cutoff
    ``q`` come from a calibration; without them the result is ``"diagnostic"`` (scores only, nothing acts).
    Returns ``(decision, reasons)``; every failing reason is listed."""
    reasons = list(details.get("problems", []))
    if any(not np.isfinite(T[k]) for k in ("d_mean", "d_var")) and not reasons:
        reasons.append("missing within-rung statistics")
    if reasons:
        return "invalid", reasons
    if scales is None or q is None:
        return "diagnostic", ["no calibrated scales: scores recorded only"]

    def over(k):
        return np.isfinite(T[k]) and k in scales and T[k] > float(q) * float(scales[k])

    drift = [k for k in ("d_mean", "d_var", "d_corr") if over(k)]
    mismatch = [k for k in ("g", "h") if over(k)]
    info = [k for k in ("u", "u_growth") if over(k)] + (["short record"] if details.get("short_record") else [])
    if drift:
        return "drift", [f"{k} {T[k]:.3g} > {q:g} x {scales[k]:.3g}" for k in drift] + \
            [f"also {k}" for k in mismatch + info]
    if mismatch:
        return "mismatch", [f"{k} {T[k]:.3g} > {q:g} x {scales[k]:.3g}" for k in mismatch] + \
            [f"also {k}" for k in info]
    if info:
        return "information_limited", [f"{k}" + (f" {T[k]:.3g} > {q:g} x {scales[k]:.3g}" if k in T else "")
                                       for k in info]
    return "ready", []


# ---------------------------------------------------------------------------------------------------------------------
# the tests that act (user, 2026-12-17)
# ---------------------------------------------------------------------------------------------------------------------

def sigma_from_p(p):
    """The two-sided Gaussian equivalent of a p-value (p 0.0455 -> 2 sigma, 0.0027 -> 3 sigma)."""
    from scipy.stats import norm
    p = float(np.clip(p, 1e-300, 1.0))
    return float(norm.isf(p / 2.0))


def trend_test(A, names=None):
    """Is the mean still drifting? For each column of ``A`` (W, k) (the collective coordinates at one rung, one
    post-swap observation per sweep, time order): the Spearman rank correlation between time and the batch means
    (batch length b: the largest power of two <= sqrt(W), the driver's sqrt rule; batch means, not sweeps, because
    successive sweeps are strongly correlated), with its two-sided p-value; overall p = Bonferroni over the columns
    (k x the smallest). A long correlation time makes even batch means correlated, so the test then fires more readily
    than its nominal rate (a rebuild, never a silently frozen stale metric). Columns constant over the window are
    reported as immobile. Returns per-column rho, p, sigma and the overall p, sigma and worst column."""
    from scipy.stats import spearmanr
    A = np.asarray(A, np.float64)
    W, k = A.shape
    names = list(names) if names is not None else [f"x{i}" for i in range(k)]
    b = 1
    while (2 * b) * (2 * b) <= W:
        b *= 2
    m_ = W // b
    out = {"b": b, "batches": m_, "names": names, "immobile": [], "rho": np.full(k, np.nan),
           "p": np.ones(k), "sigma": np.zeros(k)}
    if m_ < 4:
        out.update(p_overall=np.nan, sigma_overall=np.nan, worst=None, too_short=True)
        return out
    bm = A[W - m_ * b:].reshape(m_, b, k).mean(axis=1)
    t = np.arange(m_)
    for j in range(k):
        if np.ptp(A[:, j]) == 0:
            out["immobile"].append(names[j])
            continue
        if np.ptp(bm[:, j]) == 0:
            continue
        rho, p = spearmanr(t, bm[:, j])
        out["rho"][j], out["p"][j] = float(rho), float(p)
        out["sigma"][j] = sigma_from_p(p)
    j = int(np.argmin(out["p"]))
    p_all = float(min(1.0, k * out["p"][j]))
    out.update(p_overall=p_all, sigma_overall=sigma_from_p(p_all), worst=names[j], too_short=False)
    return out


def centre_test(A, centre, cov, names=None):
    """Was the metric built where the chain now is? The Mahalanobis distance of the window's mean (states ``A`` (W, k)
    at the build rung) from the metric's centre ``centre`` (k,), measured in the **metric's own covariance** ``cov``
    (k, k) (its collective block C_a: the widths the sampler works in), against chi-square with k degrees of freedom
    (user 2026-12-17; in the window's own covariance the drifting quasar window looked unremarkable, 1.8 sigma, while
    the chain sat 13.5 metric widths away). Comparing a mean with a single-draw chi-square reference is conservative:
    it flags clear mismatches only and needs no correlation time. A metric too narrow inflates the distance (caught); a
    metric too wide shrinks it (not caught: a lesser problem for the kernel). Also reported: the per-coordinate offsets
    in metric sd and, as a diagnostic, the distance in the window's own covariance."""
    from scipy.stats import chi2
    A = np.asarray(A, np.float64)
    W, k = A.shape
    names = list(names) if names is not None else [f"x{i}" for i in range(k)]
    mu = A.mean(axis=0)
    d = mu - np.asarray(centre, float)
    C = 0.5 * (np.asarray(cov, np.float64) + np.asarray(cov, np.float64).T)
    ev = np.linalg.eigvalsh(C)
    out = {"names": names, "offset_sd": d / np.sqrt(np.maximum(np.diag(C), 1e-300))}
    Cw = np.atleast_2d(np.cov(A.T, ddof=1))
    Cw = 0.5 * (Cw + Cw.T)
    evw = np.linalg.eigvalsh(Cw)
    out["distance_window_sd"] = (float(np.sqrt(d @ np.linalg.solve(Cw, d)))
                                 if np.all(np.isfinite(evw)) and evw.min() > _RANK_TOL * evw.max() else np.nan)
    if not (np.all(np.isfinite(ev)) and ev.min() > _RANK_TOL * ev.max()):
        out.update(D2=np.nan, distance=np.nan, p=np.nan, sigma=np.nan, rank_deficient=True)
        return out
    D2 = float(d @ np.linalg.solve(C, d))
    p = float(chi2.sf(D2, k))
    out.update(D2=D2, distance=float(np.sqrt(D2)), p=p, sigma=sigma_from_p(p), rank_deficient=False)
    return out


def check(A_cold, A_build, centre, cov, names=None, sigma_level=3.0, warn_level=2.0):
    """The two tests of one look (user 2026-12-17: warn beyond ``warn_level`` = 2 sigma, act beyond ``sigma_level`` =
    3 sigma).
    ``A_cold`` (W, k): the collective coordinates at the cold rung (trend); ``A_build`` (W, k), ``centre`` (k,) and
    ``cov`` (k, k): the states at the rung the metric was built at, the metric's centre and its covariance (centre). Returns a dict with both tests, ``drift`` and
    ``off_centre`` (beyond the action level), ``invalid`` reasons (immobile coordinates, rank deficiency) and
    ``warnings`` (text: every test beyond the warning level, and a window too short to test)."""
    tr = trend_test(A_cold, names)
    ce = centre_test(A_build, centre, cov, names)
    invalid = []
    if tr["immobile"]:
        invalid.append("immobile coordinates at the cold rung: " + ", ".join(tr["immobile"]))
    if ce.get("rank_deficient"):
        invalid.append("the metric's collective covariance is rank deficient")
    s_tr = tr["sigma_overall"] if np.isfinite(tr["sigma_overall"]) else -np.inf
    s_ce = ce["sigma"] if np.isfinite(ce["sigma"]) else -np.inf
    drift, off = bool(s_tr > sigma_level), bool(s_ce > sigma_level)
    warnings = []
    if tr.get("too_short"):
        warnings.append(f"window too short for the trend test ({tr['batches']} batch means)")
    if s_tr > warn_level:
        warnings.append(f"the mean may still be drifting: {tr['worst']} trend p {tr['p_overall']:.2g} "
                        f"({tr['sigma_overall']:.1f} sigma, Bonferroni over {len(tr['names'])} coordinates)"
                        + ("" if drift else f"; below the action level {sigma_level:g} sigma"))
    if s_ce > warn_level:
        warnings.append(f"the metric was built away from the chain: the window's mean is {ce['distance']:.1f} metric "
                        f"widths from its centre (Mahalanobis), p {ce['p']:.2g} ({ce['sigma']:.1f} sigma)"
                        + ("" if off else f"; below the action level {sigma_level:g} sigma"))
    return {"trend": tr, "centre": ce, "drift": drift, "off_centre": off, "invalid": invalid,
            "warnings": warnings, "sigma_level": float(sigma_level), "warn_level": float(warn_level)}
