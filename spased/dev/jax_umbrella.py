"""
jax_umbrella.py -- restrained windows along a collective variable (U0).

Evaluation tooling for todo/new_plan.md Phase 3c (U0-U2): fixed-temperature
chains, each restrained to a window ``c_k`` of one linear CV ``s = theta @
A[:, j]`` (``A`` the run's summary matrix: regional field means in physical
coordinates and shared parameters), reweighted by MBAR into the CV's free
energy ``F(s)`` at that temperature, with the checks the plan's verdict needs.

The restrained chains themselves run in :func:`spased.fitting.jax_pt.replica_exchange`
(``exchange=False`` with ``bias=...``; one compiled kernel serves every
window). This module is NumPy only:

- :func:`origin_labels`, :func:`front_slot`: origin groups of a replica-exchange
  result (last end visited) and the slot where P1's ``f_up`` is closest to 0.5;
- :func:`select_cv`: the automatic CV rule (largest standardized origin-group
  difference at the target slot; where the groups are degenerate, as at
  ``beta = 1``, the largest integrated autocorrelation time there);
- :func:`quench_direction`, :func:`ratio_along`, :func:`cv_support`: a CV
  that combines summaries, by a rule without parameter names (the
  between- vs within-chain generalized eigenvector over dispersed chains,
  e.g. hot states quenched to ``beta = 1``; A3f), its held-out check and
  its range over the prior box; :func:`umbrella_start` takes such weights;
- :func:`window_centers`, :func:`window_starts`, :func:`umbrella_start`:
  windows over the CV's 1st-99th percentile plus one spacing, ``kappa =
  1 / ds^2``, and dispersed starts (one per window and origin group);
- :func:`mbar`, :func:`overlap_matrix`: MBAR (Shirts & Chodera 2008) for
  biases that depend only on ``s``;
- :func:`window_check` and :func:`adjust_kappa`: the short timing/scale test
  (restraint displacement, mean force, the frozen kappa rule, cost);
- :func:`umbrella_analysis` / :func:`analyze_umbrella_run`: profiles per start
  set and per half, block-bootstrap errors, overlap, within-window agreement
  of every unrestrained summary between the two starts, region probabilities
  with their effect on reported means, and the pass / fail / inconclusive
  verdict.

Scans are evaluation evidence, never a stop rule: a single well along one CV
does not exclude regions that differ only in coordinates the CV does not see,
and MBAR cannot reveal a state that every window missed.
"""

import numpy as np

__all__ = ["origin_labels", "front_slot", "tau_int", "select_cv", "quench_direction",
           "ratio_along", "cv_support", "window_centers", "centers_from_values",
           "window_starts", "umbrella_start", "mbar", "overlap_matrix", "window_check",
           "adjust_kappa", "umbrella_analysis", "analyze_umbrella_run"]


# ---------------------------------------------------------------------------
# origin groups, the front slot and the CV rule
# ---------------------------------------------------------------------------

def origin_labels(result):
    """Per production sweep and slot, the origin group of the replica there:
    0 if its last end visited was the reference (slot 0), 1 if ``beta = 1``,
    -1 before it reached either. ``(n_sweeps, N)``."""
    ID = np.asarray(result["identity"])
    N = ID.shape[1]
    last = np.full(N, -1)
    LAB = np.empty_like(ID)
    for t in range(len(ID)):
        last[ID[t, 0]] = 0
        last[ID[t, -1]] = 1
        LAB[t] = last[ID[t]]
    return LAB


def front_slot(result, burn=0.2):
    """P1's ``f_up`` per slot (fraction of labelled replicas whose last end
    was the reference, production after ``burn``) and the slot where it is
    closest to 0.5 (slots 1 .. N-2)."""
    LAB = origin_labels(result)
    L = LAB[int(burn * len(LAB)):]
    ok = L >= 0
    with np.errstate(invalid="ignore"):
        fup = np.where(ok.sum(0) > 0, (L == 0).sum(0) / np.maximum(ok.sum(0), 1), np.nan)
    inner = np.arange(1, len(fup) - 1)
    k = int(inner[np.nanargmin(np.abs(fup[inner] - 0.5))])
    return k, fup


def tau_int(x, c=5.0):
    """Integrated autocorrelation time of a 1-D series (FFT autocorrelation,
    Sokal's adaptive window ``M >= c tau``); in sweeps."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 8 or np.std(x) == 0:
        return np.nan
    x = x - x.mean()
    f = np.fft.rfft(x, n=2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    return _tau_from_acf(ac / ac[0], c)


def _tau_from_acf(ac, c=5.0):
    """Sokal's adaptive-window tau from a normalized autocorrelation."""
    n = len(ac)
    taus = 1.0 + 2.0 * np.cumsum(ac[1:])                 # tau with window m = 1 .. n-1
    m = np.arange(1, n)
    ok = np.flatnonzero(m >= c * taus)
    tau = taus[ok[0]] if ok.size else taus[-1]
    return float(max(tau, 1.0))


def pooled_tau(S, c=5.0, n_batch=2):
    """Integrated autocorrelation time per summary from many short chains
    ``S`` ``(n_sweeps, n_chains, n_summ)``: the larger of two estimates.

    - Sokal's window on the autocorrelations averaged over chains (each chain
      centred on its own mean, weighted by its variance): stable for summaries
      much faster than the run, but it underestimates tau badly once tau
      approaches the run length (the window never reaches it).
    - Batch means with ``n_batch`` long batches of length ``b`` (default 2,
      the two halves): ``tau ~ b Var(batch means) / Var(x)``, pooled over
      chains (``M (n_batch - 1)`` degrees of freedom; the factor ``n_batch /
      (n_batch - 1)`` undoes centring on each chain's own mean). It cannot
      miss slowness on the scale of the run: a summary that only drifts gets
      ``tau`` of order ``n / 2``, so ``n / tau`` stays near 2, below any
      useful ``min_neff`` (with more batches its ceiling ``n / tau`` rises to
      ~``n_batch``, which is why two are used).
    """
    S = np.asarray(S, dtype=float)
    n = S.shape[0]
    X = S - S.mean(axis=0, keepdims=True)
    f = np.fft.rfft(X, n=2 * n, axis=0)
    ac = np.fft.irfft(f * np.conj(f), axis=0)[:n].sum(axis=1)            # (n, n_summ)
    out = np.full(S.shape[2], np.nan)
    for j in range(S.shape[2]):
        if ac[0, j] > 0:
            out[j] = _tau_from_acf(ac[:, j] / ac[0, j], c)
    b = n // int(n_batch)
    if b >= 2:
        Bm = X[:b * n_batch].reshape(n_batch, b, *X.shape[1:]).mean(axis=1)   # (n_batch, M, n_s)
        with np.errstate(divide="ignore", invalid="ignore"):
            tau_bm = (b * (Bm ** 2).sum(axis=(0, 1)) / (n_batch - 1)
                      / ((X ** 2).sum(axis=(0, 1)) / n))
        out = np.where(np.isfinite(tau_bm), np.fmax(out, tau_bm), out)
    return out


def _slot_records(result, slot, burn):
    """Summary records at ``slot`` after ``burn`` and their origin groups."""
    S = np.asarray(result["summaries"], dtype=float)          # (n_rec, N, n_summ)
    sw = np.asarray(result["summary_sweeps"], dtype=int)
    LAB = origin_labels(result)
    keep = sw >= int(burn * len(LAB))
    return S[keep, slot], LAB[sw[keep], slot]


def select_cv(result, slot, burn=0.2, min_records=10, tie=0.05, exclude=()):
    """The automatic CV rule (the same on every image).

    Primary score per recorded summary: the standardized origin-group
    difference at ``slot`` (A3a's memory statistic, ``|mean_0 - mean_1| /
    sd`` over the slot's records) when both groups have at least
    ``min_records`` records there. Where they do not (``beta = 1``, where
    every replica's last end is ``beta = 1``), the primary score is the
    integrated autocorrelation time at the slot (the top slot's per-sweep
    summaries when ``slot`` is the top). Ties (within ``tie`` of the best,
    relative) are broken by the integrated autocorrelation time at ``beta =
    1``. ``exclude``: summary names or indices never chosen.

    Returns a dict: ``index``, ``name``, ``rule`` (``"origin"`` or
    ``"tau_int"``), ``score`` and ``tau_beta1`` per summary, group sizes.
    """
    names = list(result["summary_names"])
    S, lab = _slot_records(result, slot, burn)
    top = np.asarray(result["top_summaries"], dtype=float)
    top = top[int(burn * len(top)):]
    tau1 = np.array([tau_int(top[:, j]) for j in range(top.shape[1])])
    n0, n1 = int(np.sum(lab == 0)), int(np.sum(lab == 1))
    N = np.asarray(result["identity"]).shape[1]
    if n0 >= min_records and n1 >= min_records and slot < N - 1:
        sd = np.maximum(S[lab >= 0].std(0), 1e-12)
        score = np.abs(S[lab == 0].mean(0) - S[lab == 1].mean(0)) / sd
        rule = "origin"
    else:
        if slot == N - 1:
            score = tau1.copy()
        else:
            score = np.array([tau_int(S[:, j]) for j in range(S.shape[1])])
        rule = "tau_int"
    ex = {names.index(e) if isinstance(e, str) else int(e) for e in exclude}
    sc = np.where(np.isfinite(score), score, -np.inf)
    sc[list(ex)] = -np.inf
    best = np.max(sc)
    close = np.flatnonzero(sc >= best - tie * abs(best))
    j = int(close[np.nanargmax(np.nan_to_num(tau1[close], nan=-np.inf))]) if len(close) > 1 \
        else int(np.argmax(sc))
    return {"index": j, "name": names[j], "rule": rule, "score": score, "tau_beta1": tau1,
            "n_records": (n0, n1), "slot": int(slot)}


def _between_within(S, strata=None, late=0.5):
    """Chain means, stratum-centred chain means, the mean within-chain
    covariance and the between-chain covariance of ``S`` ``(n, M, J)`` over
    its last ``1 - late`` fraction of records."""
    X = np.asarray(S, dtype=float)
    X = X[int(late * len(X)):]
    M = X.shape[1]
    m = X.mean(axis=0)
    W = np.mean([np.cov(X[:, i], rowvar=False) for i in range(M)], axis=0)
    st = np.zeros(M, int) if strata is None else np.asarray(strata, int)
    mc = m.copy()
    for g in np.unique(st):
        mc[st == g] -= m[st == g].mean(axis=0)
    B = mc.T @ mc / max(M - len(np.unique(st)), 1)
    return m, mc, W, B


def _gen_eig(Bs, Ws, shrink):
    Li = np.linalg.inv(np.linalg.cholesky((1 - shrink) * Ws + shrink * np.eye(len(Ws))))
    lam, U = np.linalg.eigh(Li @ Bs @ Li.T)
    return lam[::-1], Li.T @ U[:, ::-1]


def quench_direction(S, strata=None, toward=None, shrink=0.1, late=0.5, exclude=None):
    """The slowest direction across dispersed chains, by a rule without
    parameter names: the generalized eigenvector of the between-chain
    covariance of the chain means against the mean within-chain covariance
    (a multivariate R-hat; LDA between chains), over every summary that
    varies within chains, standardized by the within-chain sd, the within
    covariance shrunk toward its diagonal by ``shrink``.

    ``S``: summaries ``(n, M, J)`` of ``M`` chains at one temperature (e.g.
    dispersed states quenched to ``beta = 1``); the last ``1 - late`` of the
    records are used. ``strata``: labels per chain whose means are removed
    first (e.g. umbrella windows, so the direction is the start-set
    difference at a fixed CV). ``toward``: boolean per chain; the direction
    is oriented so these chains have the larger mean projection.
    ``exclude``: summary weights ``(J,)`` or ``(k, J)`` of directions already
    found (e.g. the restrained CV); the result is uncorrelated with them
    within chains (the next slow direction).

    Returns a dict: ``weights`` ``(J,)`` (the CV is ``summaries @ weights``;
    unit = one within-chain sd), ``ratios`` (between/within eigenvalues,
    descending; in-sample, inflated when chains are few against features:
    check on a held-out run with :func:`ratio_along`), ``used`` (summaries
    entering), ``corr`` (correlation of each summary's chain means with the
    projection), ``chain_proj`` (chain-mean projections).
    Diagnostics and CV choice only; agreement or disagreement between
    chains does not establish distinct posterior regions."""
    m, mc, W, B = _between_within(S, strata, late)
    sd = np.sqrt(np.clip(np.diag(W), 0, None))
    use = np.isfinite(sd) & (sd > 1e-6 * np.nanmax(sd))
    sdu = sd[use]
    Ws = W[np.ix_(use, use)] / np.outer(sdu, sdu)
    Bs = B[np.ix_(use, use)] / np.outer(sdu, sdu)
    if exclude is not None:
        # projector W-orthogonal to the excluded directions (standardized coordinates): the
        # optimum of (Pv)' B (Pv) / v' W v then has no component along them
        U = np.atleast_2d(np.asarray(exclude, float))[:, use].T * sdu[:, None]
        Wsh = (1 - shrink) * Ws + shrink * np.eye(len(Ws))
        Pm = np.eye(len(Ws)) - U @ np.linalg.solve(U.T @ Wsh @ U, U.T @ Wsh)
        Bs = Pm.T @ Bs @ Pm
    lam, D = _gen_eig(Bs, Ws, shrink)
    w = D[:, 0] / np.sqrt(D[:, 0] @ Ws @ D[:, 0])
    weights = np.zeros(len(sd))
    weights[use] = w / sdu
    p = m @ weights
    if toward is not None:
        tw = np.asarray(toward, bool)
        if p[tw].mean() < p[~tw].mean():
            weights, p = -weights, -p
    pc = mc @ weights
    corr = np.array([np.corrcoef(mc[:, j], pc)[0, 1] if np.std(mc[:, j]) > 0 else 0.0
                     for j in range(len(sd))])
    return {"weights": weights, "ratios": lam, "used": use, "corr": corr, "chain_proj": p}


def ratio_along(S, weights, strata=None, shrink=0.1, late=0.5):
    """Between/within ratio of chains ``S`` along given summary ``weights``
    (e.g. held out: another run, other data or other starts), and the top
    ratio of those chains themselves (with the same shrinkage)."""
    m, mc, W, B = _between_within(S, strata, late)
    w = np.asarray(weights, float)
    use = w != 0
    sd = np.sqrt(np.clip(np.diag(W), 0, None))
    use_all = np.isfinite(sd) & (sd > 1e-6 * np.nanmax(sd))
    sdu = sd[use_all]
    lam, _ = _gen_eig(B[np.ix_(use_all, use_all)] / np.outer(sdu, sdu),
                      W[np.ix_(use_all, use_all)] / np.outer(sdu, sdu), shrink)
    return float((w[use] @ B[np.ix_(use, use)] @ w[use]) / (w[use] @ W[np.ix_(use, use)] @ w[use])), \
        float(lam[0])


def cv_support(A, weights, lo, hi):
    """Range of the CV ``theta @ A @ weights`` over the prior box ``[lo,
    hi]`` (None when an unbounded coordinate enters)."""
    a = np.asarray(A, float) @ np.asarray(weights, float)
    on = a != 0
    lo_, hi_ = np.asarray(lo, float)[on], np.asarray(hi, float)[on]
    if not (np.all(np.isfinite(lo_)) and np.all(np.isfinite(hi_))):
        return None
    x = np.stack([a[on] * lo_, a[on] * hi_])
    return float(x.min(0).sum()), float(x.max(0).sum())


# ---------------------------------------------------------------------------
# windows and starts
# ---------------------------------------------------------------------------

def window_centers(result, slot, cv, n_windows=16, q=(0.01, 0.99), burn=0.2, cv_range=None):
    """Window centres: ``n_windows`` evenly spaced over the CV's ``q``
    percentiles in the slot's labelled records (both origin groups), plus one
    spacing of margin at each end; ``kappa = 1 / ds^2``. ``cv_range``: the
    CV's support (e.g. from the prior box); the margins are clipped to it.

    Returns ``(centers, kappa, ds)``.
    """
    S, lab = _slot_records(result, slot, burn)
    s = S[lab >= 0, int(cv)] if np.any(lab >= 0) else S[:, int(cv)]
    return centers_from_values(s, n_windows, q, cv_range)


def centers_from_values(s, n_windows=16, q=(0.01, 0.99), cv_range=None):
    """:func:`window_centers` from given CV values ``s`` (e.g. of pooled
    dispersed states)."""
    lo, hi = np.quantile(np.asarray(s, float), q)
    if not hi > lo:
        raise ValueError("window_centers: the CV does not vary")
    n = int(n_windows)
    ds = (hi - lo) / (n - 3) if n > 3 else (hi - lo) / max(n - 1, 1)
    a, b = (lo - ds, hi + ds) if n > 3 else (lo, hi)
    if cv_range is not None:
        a, b = max(a, cv_range[0] + 0.25 * ds), min(b, cv_range[1] - 0.25 * ds)
        ds = (b - a) / (n - 1)
    centers = np.linspace(a, b, n)
    return centers, np.full(n, 1.0 / ds ** 2), float(ds)


def window_starts(result, slot, cv_values_fn, centers, burn=0.2, min_states=None,
                  max_halfwidth=None, max_beta_ratio=2.0, pools=None):
    """Dispersed starts: for every window, one state from each origin group,
    the one whose CV is nearest the centre (each state used once while
    unused ones remain). States are the result's kept ladder states
    (``ladder_samples``) after ``burn``, labelled by origin. A group with
    fewer than ``min_states`` (default: the number of windows) states at
    ``slot`` takes states from the nearest slots as well (index distance 1, 2,
    ... up to ``max_halfwidth``), but only from slots whose beta is within a
    factor ``max_beta_ratio`` of the target's (states from much hotter slots
    are far from the target's typical set); the source slots are returned.
    ``pools``: ``{group: (n, ndim) physical states}`` replacing the ladder
    pool of that group (e.g. independently started states where the pilot
    has none of a group near the target, as at ``beta = 1`` without tours;
    source slot -1). A group with no states raises ``ValueError``.

    ``cv_values_fn(theta (n, ndim)) -> (n,)``: the CV of physical states
    (``theta @ A[:, cv]``).

    Returns a dict: ``theta`` ``(2 W, ndim)`` (window-major: window 0 group 0,
    window 0 group 1, ...), ``window``, ``group``, ``source_slot``,
    ``start_cv``, ``halfwidth`` per group.
    """
    LS = np.asarray(result["ladder_samples"])
    lsw = np.asarray(result["ladder_sweeps"], dtype=int)
    LAB = origin_labels(result)
    keep = lsw >= int(burn * len(LAB))
    LS, lsw = LS[keep], lsw[keep]
    N = LS.shape[1]
    betas = np.asarray(result["betas"], dtype=float)
    W = len(centers)
    need = W if min_states is None else int(min_states)
    hmax = N if max_halfwidth is None else int(max_halfwidth)
    near = np.abs(np.log(np.maximum(betas, 1e-300)) - np.log(betas[slot])) \
        <= np.log(float(max_beta_ratio))
    pools_in = dict(pools or {})
    pools, hw = {}, {}
    for g in (0, 1):
        if g in pools_in:
            X = np.atleast_2d(np.asarray(pools_in[g]))
            pools[g] = (X, np.full(len(X), -1), np.asarray(cv_values_fn(X), dtype=float))
            hw[g] = None
            continue
        for h in range(0, hmax + 1):
            ks = [k for k in range(max(1, slot - h), min(N - 1, slot + h) + 1) if near[k]]
            X, src = [], []
            for i, t in enumerate(lsw):
                for k in ks:
                    if LAB[t, k] == g:
                        X.append(LS[i, k])
                        src.append(k)
            if len(X) >= need or h == hmax:
                break
        if not X:
            raise ValueError(
                f"window_starts: no states of origin group {g} within a factor {max_beta_ratio} "
                f"in beta of slot {slot}; pass pools={{{g}: states}} (e.g. independently started "
                "states relaxed at the target beta)")
        X = np.asarray(X)
        pools[g] = (X, np.asarray(src), np.asarray(cv_values_fn(X), dtype=float))
        hw[g] = h
    theta, win, grp, srcs, scv = [], [], [], [], []
    used = {0: np.zeros(len(pools[0][0]), bool), 1: np.zeros(len(pools[1][0]), bool)}
    for w, c in enumerate(centers):
        for g in (0, 1):
            X, src, s = pools[g]
            d = np.abs(s - c)
            if not used[g].all():
                d = np.where(used[g], np.inf, d)
            i = int(np.argmin(d))
            used[g][i] = True
            theta.append(X[i])
            win.append(w)
            grp.append(g)
            srcs.append(src[i])
            scv.append(s[i])
    return {"theta": np.asarray(theta), "window": np.asarray(win), "group": np.asarray(grp),
            "source_slot": np.asarray(srcs), "start_cv": np.asarray(scv), "halfwidth": hw}


def umbrella_start(result, slot, starts, centers, kappa, cv, phase="warmup",
                   keep_adaptation=True):
    """A ``continue_from`` for the restrained chains: every chain at the
    temperature of ``slot`` (:func:`~spased.fitting.jax_pt.fixed_temperature_start`;
    ``phase="warmup"``: step sizes, metric and integration times re-adapted
    per window, as the plan asks, starting from the slot's adapted ones with
    ``keep_adaptation``; from scratch without it, which at hot slots costs
    ~10x per sweep in long NUTS/HMC trajectories), with its window's restraint on the CV
    (``kappa`` per window). ``cv``: a summary column index, or weights over
    the summary columns ``(n_summaries,)`` for a CV that combines them
    (:func:`quench_direction`), or ``(n_summaries, m)`` for ``m`` CVs at once
    (then ``centers`` and ``kappa`` are ``(W, m)``; a zero kappa leaves that
    CV free in that window; the first CV is the one the analysis profiles). Run it with
    ``run_replica_exchange(..., continue_from=start, exchange=False,
    trace_every=1)``; the bias is inherited. The chain labels (``window``,
    ``group``) travel in the bias record."""
    from ..fitting.jax_pt import fixed_temperature_start
    th = np.asarray(starts["theta"])
    win = np.asarray(starts["window"], dtype=int)
    n = len(th)
    start = fixed_temperature_start(result, np.full(n, int(slot)), th, phase=phase,
                                    keep_adaptation=keep_adaptation and phase == "warmup")
    def per_lane(x):
        x = np.asarray(x, float)
        x = x[:, None] if x.ndim == 1 else x
        return np.concatenate([np.zeros((1, x.shape[1])), x[win]])
    c, k = per_lane(centers), per_lane(kappa)
    if np.ndim(cv) == 0:
        cv_spec = {"cv": np.array([int(cv)])}
    else:
        wcv = np.asarray(cv, float)
        cv_spec = {"cv_weights": wcv[:, None] if wcv.ndim == 1 else wcv}
    if c.shape[1] != (1 if "cv" in cv_spec else cv_spec["cv_weights"].shape[1]):
        raise ValueError("umbrella_start: centers / kappa need one column per CV")
    start["bias"] = dict(cv_spec, center=c, kappa=k, window=np.concatenate([[-1], win]),
                         group=np.concatenate([[-1], np.asarray(starts["group"], int)]))
    return start


# ---------------------------------------------------------------------------
# MBAR
# ---------------------------------------------------------------------------

def _logsumexp(a, axis=None, b=None):
    a = np.asarray(a, dtype=float)
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    e = np.exp(a - m) if b is None else b * np.exp(a - m)
    out = np.log(np.sum(e, axis=axis, keepdims=True)) + m
    return np.squeeze(out, axis=axis) if axis is not None else out.item()


def mbar(u_kn, N_k, f_init=None, tol=1e-9, max_iter=100):
    """MBAR free energies for states with reduced potentials ``u_kn`` ``(K,
    n)`` evaluated at every pooled sample (Shirts & Chodera 2008).
    ``N_k``: samples drawn from each state (the pooled samples are their
    union). Solved by damped Newton on the convex objective ``F(f) = sum_n
    ln sum_k N_k exp(f_k - u_kn) - sum_k N_k f_k`` with ``f_0 = 0`` (its
    stationary point is the MBAR self-consistency equation; ~10-20
    iterations, where the fixed-point iteration needs thousands). Returns
    ``f_k`` and the log weights ``ln W_n`` of the samples for the unbiased
    state (``u = 0``), normalized to sum to one."""
    u = np.asarray(u_kn, dtype=float)
    Nk = np.asarray(N_k, dtype=float)
    K = u.shape[0]
    lN = np.log(np.maximum(Nk, 1e-300))
    f = np.zeros(K) if f_init is None else np.asarray(f_init, dtype=float) - f_init[0]

    def parts(f):
        a = lN[:, None] + f[:, None] - u
        log_den = _logsumexp(a, axis=0)                                  # (n,)
        return a, log_den, float(np.sum(log_den) - Nk @ f)

    a, log_den, obj = parts(f)
    for _ in range(int(max_iter)):
        if K == 1:
            break
        W = np.exp(a - log_den[None, :])                                 # N_k w_kn, columns sum to 1
        g = W.sum(axis=1) - Nk
        H = np.diag(W.sum(axis=1)) - W @ W.T
        H1 = H[1:, 1:] + 1e-10 * np.trace(H) / K * np.eye(K - 1)
        step = np.zeros(K)
        step[1:] = np.linalg.solve(H1, g[1:])
        t = 1.0
        while True:                                                      # backtracking on F
            f_new = f - t * step
            a_n, ld_n, obj_n = parts(f_new)
            if obj_n <= obj + 1e-12 * abs(obj) or t < 1e-6:
                break
            t *= 0.5
        f, a, log_den, obj = f_new, a_n, ld_n, obj_n
        if np.max(np.abs(t * step)) < tol:
            break
    lw = -log_den
    lw -= _logsumexp(lw)
    return f, lw


def overlap_matrix(u_kn, N_k, f_k):
    """MBAR overlap matrix ``O_ij = sum_n W_ni W_nj N_j`` (rows sum to one);
    a neighbour overlap below ~0.03 means the windows do not connect."""
    u = np.asarray(u_kn, dtype=float)
    Nk = np.asarray(N_k, dtype=float)
    log_den = _logsumexp(np.log(np.maximum(Nk, 1e-300))[:, None] + f_k[:, None] - u, axis=0)
    W = np.exp(f_k[:, None] - u - log_den[None, :])                     # (K, n)
    return (W @ W.T) * Nk[None, :]


def _restraint_u(s, centers, kappa):
    """Reduced potentials ``u_kn = -B_k(s_n) = kappa_k (s_n - c_k)^2 / 2``."""
    s = np.asarray(s, dtype=float)
    return 0.5 * np.asarray(kappa, float)[:, None] * (s[None, :] - np.asarray(centers, float)[:, None]) ** 2


# ---------------------------------------------------------------------------
# short timing / scale test
# ---------------------------------------------------------------------------

def _run_arrays(result, settle=0):
    """Per-chain production arrays of a restrained run: summaries ``(n, M,
    n_summ)``, the CV column, centres, kappa, window and group per chain
    (slot 0 dropped). CVs given as summary weights are appended as more
    columns (the last ones); with several CVs the returned column, centres
    and kappa are the first CV's."""
    b = result.get("bias")
    if b is None:
        raise ValueError("not a restrained run (no 'bias' in the result)")
    S = np.asarray(result["summaries"], dtype=float)[int(settle):, 1:]
    if b.get("cv") is None:
        w = np.asarray(b["cv_weights"], float)
        cv = S.shape[2]
        S = np.concatenate([S, S @ w], axis=2)
    else:
        cv = int(np.atleast_1d(b["cv"])[0])
    c = np.asarray(b["center"], float)[1:, 0]
    k = np.asarray(b["kappa"], float)[1:, 0]
    win = np.asarray(b.get("window", np.arange(len(c) + 1) - 1))[1:]
    grp = np.asarray(b.get("group", np.zeros(len(c) + 1, int)))[1:]
    return S, cv, c, k, win.astype(int), grp.astype(int)


def window_check(result, settle=0, verbose=True):
    """The short timing and scale test of a restrained run: per window, the
    mean CV against its centre (displacement ``d`` in spacings), the mean
    force ``kappa (c - <s>)``, the within-window sd of ``s`` in spacings
    (overlap needs it near 1), acceptance and step size per chain, and
    seconds per sweep. Returns a dict (also printed)."""
    S, cv, c, k, win, grp = _run_arrays(result, settle)
    s = S[:, :, cv]
    W = int(win.max()) + 1
    cen = np.array([c[win == w][0] for w in range(W)])
    ds = float(np.median(np.diff(np.sort(cen)))) if W > 1 else np.nan
    mean_s = np.array([s[:, win == w].mean() for w in range(W)])
    sd_s = np.array([s[:, win == w].std() for w in range(W)])
    kap = np.array([k[win == w][0] for w in range(W)])
    force = kap * (cen - mean_s)
    acc = np.asarray(result.get("acceptance", np.full((1, len(c) + 1), np.nan)), float)[int(settle):, 1:]
    sec = np.asarray(result.get("seconds", [np.nan]), float)[int(settle):]
    eps = np.asarray(result["step_size"], float)[1:]
    # per chain, over the second half: a chain still in transit from a far start does not measure
    # the force, so the kappa rule uses each window's best-settled chain
    late = s[s.shape[0] // 2:]
    disp_chain = (late.mean(axis=0) - c) / ds
    disp_settled = np.array([disp_chain[win == w][np.argmin(np.abs(disp_chain[win == w]))]
                             for w in range(W)])
    out = {"centers": cen, "spacing": ds, "mean_s": mean_s, "sd_s": sd_s, "kappa": kap,
           "mean_force": force, "displacement": (mean_s - cen) / ds,
           "displacement_chain": disp_chain, "displacement_settled": disp_settled,
           "acceptance": np.nanmean(acc, axis=0) if acc.size else np.full(len(c), np.nan),
           "step_size": eps, "seconds_per_sweep": float(np.median(sec)) if sec.size else np.nan,
           "n_sweeps": int(s.shape[0])}
    if verbose:
        print(f"[umbrella] {W} windows, spacing {ds:.4g}, {s.shape[0]} sweeps after {settle} "
              f"settling; {out['seconds_per_sweep']:.2f} s/sweep")
        print("   window  centre     <s>   (s-c)/ds  sd/ds   force    acc(g0/g1)  eps(g0/g1)")
        for w in range(W):
            i0 = np.flatnonzero((win == w) & (grp == 0))
            i1 = np.flatnonzero((win == w) & (grp == 1))
            a = [f"{out['acceptance'][i[0]]:.2f}" if len(i) else "  - " for i in (i0, i1)]
            e = [f"{eps[i[0]]:.3g}" if len(i) else "-" for i in (i0, i1)]
            print(f"   {w:5d} {cen[w]:8.4g} {mean_s[w]:8.4g} {out['displacement'][w]:+8.2f} "
                  f"{sd_s[w] / ds:6.2f} {force[w]:+8.3g}   {a[0]}/{a[1]}   {e[0]}/{e[1]}")
    return out


def adjust_kappa(check, threshold=1.0):
    """The plan's frozen kappa rule from the short test: where the mean force
    exceeds ``kappa ds`` (the restrained mean sits more than ``threshold``
    spacings from its centre), raise kappa so that the same force would
    displace it by half a spacing: ``kappa <- 2 kappa |d| / ds``. ``d`` is
    the window's best-settled chain's displacement over the second half of
    the test (``displacement_settled``): a chain still being pulled in from a
    far start does not measure the force (U2's first timing test raised 7
    windows up to 11x from such transits). Returns the new kappa per window
    and the windows raised."""
    kap = np.asarray(check["kappa"], float).copy()
    d = np.abs(np.asarray(check.get("displacement_settled", check["displacement"]), float))
    raise_ = d > float(threshold)
    kap[raise_] = 2.0 * kap[raise_] * d[raise_]
    return kap, np.flatnonzero(raise_)


# ---------------------------------------------------------------------------
# analysis and verdict
# ---------------------------------------------------------------------------

def _block_means(x, block):
    """Means of consecutive blocks along axis 0 (a trailing partial block dropped)."""
    nb = len(x) // block
    return x[:nb * block].reshape((nb, block) + x.shape[1:]).mean(axis=1)


def _profile(s, lw, edges):
    """``F`` per bin (``-ln p``, min 0; NaN where empty) from weighted samples."""
    idx = np.digitize(s, edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    p = np.zeros(len(edges) - 1)
    np.add.at(p, idx[ok], np.exp(lw[ok]))
    with np.errstate(divide="ignore"):
        F = -np.log(p)
    F[~np.isfinite(F)] = np.nan
    return F - np.nanmin(F)


def _mbar_set(s, chain_win, centers, kappa):
    """MBAR on the samples ``s`` (n,) whose windows are ``chain_win`` (n,)."""
    W = len(centers)
    Nk = np.bincount(chain_win, minlength=W).astype(float)
    use = Nk > 0
    u = _restraint_u(s, np.asarray(centers)[use], np.asarray(kappa)[use])
    f, lw = mbar(u, Nk[use])
    return f, lw, u, Nk[use]


def _wells(F, centers_grid, min_barrier=1.0):
    """Region boundaries on a profile: local minima separated by a barrier of
    at least ``min_barrier`` nats on both sides; boundaries at the maxima
    between consecutive retained minima."""
    good = np.isfinite(F)
    x, y = centers_grid[good], F[good]
    if len(y) < 3:
        return np.array([])
    mins = [i for i in range(len(y)) if (i == 0 or y[i] <= y[i - 1]) and
            (i == len(y) - 1 or y[i] <= y[i + 1])]
    keep = [mins[0]]
    for i in mins[1:]:
        j = keep[-1]
        top = np.max(y[j:i + 1])
        if top - y[j] >= min_barrier and top - y[i] >= min_barrier:
            keep.append(i)
        elif y[i] < y[j]:
            keep[-1] = i
    bounds = []
    for a, b in zip(keep[:-1], keep[1:]):
        bounds.append(x[a + int(np.argmax(y[a:b + 1]))])
    return np.asarray(bounds)


def umbrella_analysis(S, cv, center, kappa, window, group, names=None, block=25,
                      n_boot=200, n_bins=40, alpha=0.01, min_overlap=0.03,
                      min_barrier=1.0, min_neff=5.0, relax_ratio=0.5, tau=None, rng_seed=0,
                      verbose=True):
    """Analysis and verdict of one restrained scan (plan U1/U2).

    Parameters
    ----------
    S : (n_sweeps, n_chains, n_summ)
        Every summary of every chain per sweep, settling already removed.
    cv : int
        The restrained summary column.
    center, kappa, window, group : (n_chains,)
        Each chain's restraint, window index and start set (0 / 1).
    block : int
        Minimum block length (sweeps) of the profile bootstrap; raised to
        ``2 tau`` of the CV when that is longer.
    min_neff : float
        A summary is assessable for the start-agreement test only when every
        chain has ``n_sweeps / tau >= min_neff`` effective samples of it
        (``tau`` from :func:`pooled_tau`).
    relax_ratio : float
        A start disagreement counts as persisting (hysteresis) only when the
        late half's gap is at least ``relax_ratio`` of the early half's;
        otherwise it is still relaxing.
    tau : (n_summ,) array, optional
        Integrated autocorrelation times to use instead of the estimate
        (:func:`pooled_tau`), e.g. to test the decision logic separately from
        the estimator.

    Checks (Bonferroni over all tests of a kind at level ``alpha``):

    1. **within-window agreement** of every summary (the CV included) between
       the two starts: difference of the chain means over its standard error
       ``sd sqrt(tau / n)`` per chain (autocorrelation-aware; short blocks
       underestimate it for slow summaries);
    2. **profiles per start set** (MBAR on one start set's chains only) agree
       within block-bootstrap errors, and **early vs late halves** agree;
    3. **overlap**: every neighbour overlap of the pooled windows >=
       ``min_overlap``.

    Verdict (the plan's, with the precautions above): ``"fail"`` (hysteresis:
    a hidden slow coordinate) if a within-window start disagreement on an
    assessable summary is beyond errors and persisting; ``"pass"`` if every
    check passes and every summary is assessable; ``"inconclusive"``
    otherwise (including disagreements that are still relaxing, and
    summaries too slow for the run's length). Only a pass reports region
    probabilities as weights; they are always computed (pooled MBAR) for
    inspection.

    Returns a dict with the profiles (``edges``, ``F`` pooled / per start set
    / per half, bootstrap sd), the within-window z table, the overlap, the
    regions (``boundaries``, ``prob`` with sd), the effect of each region on
    every summary's mean (``p (mu_R - mu_rest)`` with sd), and the verdict
    with its reasons.
    """
    rng = np.random.default_rng(int(rng_seed))
    S = np.asarray(S, dtype=float)
    n_t, M, n_s = S.shape
    names = list(names) if names is not None else [f"s{j}" for j in range(n_s)]
    center, kappa = np.asarray(center, float), np.asarray(kappa, float)
    window, group = np.asarray(window, int), np.asarray(group, int)
    W = int(window.max()) + 1
    cen_w = np.array([center[window == w][0] for w in range(W)])
    kap_w = np.array([kappa[window == w][0] for w in range(W)])
    s = S[:, :, cv]
    from scipy.stats import norm

    # 1. within-window agreement between the two starts, autocorrelation-aware
    tau = pooled_tau(S) if tau is None else np.asarray(tau, dtype=float)    # (n_s,)
    neff = n_t / tau
    assessable = np.isfinite(tau) & (neff >= float(min_neff))
    block = int(max(int(block), np.ceil(2 * tau[cv]) if np.isfinite(tau[cv]) else 1))
    nb = n_t // block
    half_t = n_t // 2
    z = np.full((W, n_s), np.nan)
    diff = np.full((W, n_s), np.nan)
    gap_early = np.full((W, n_s), np.nan)
    gap_late = np.full((W, n_s), np.nan)
    for w in range(W):
        i0 = np.flatnonzero((window == w) & (group == 0))
        i1 = np.flatnonzero((window == w) & (group == 1))
        if not len(i0) or not len(i1) or n_t < 4:
            continue
        x0, x1 = S[:, i0], S[:, i1]                                        # (n_t, k, n_s)
        # per-chain variance of the mean: sd^2 tau / n, averaged over a set's chains
        v0 = (x0.var(axis=0, ddof=1) * tau / n_t).mean(0) / len(i0)
        v1 = (x1.var(axis=0, ddof=1) * tau / n_t).mean(0) / len(i1)
        diff[w] = x0.mean((0, 1)) - x1.mean((0, 1))
        gap_early[w] = x0[:half_t].mean((0, 1)) - x1[:half_t].mean((0, 1))
        gap_late[w] = x0[half_t:].mean((0, 1)) - x1[half_t:].mean((0, 1))
        with np.errstate(divide="ignore", invalid="ignore"):
            z[w] = np.where(assessable, diff[w] / np.sqrt(v0 + v1), np.nan)
    n_tests = int(np.isfinite(z).sum())
    z_crit = float(norm.isf(alpha / 2 / max(n_tests, 1)))
    flag = np.abs(np.nan_to_num(z)) > z_crit
    # stationarity per chain and summary (Geweke: an early segment vs the last 50%, each with its
    # own sd^2 tau / n); a drifting chain cannot show equilibrium agreement or hysteresis. The early
    # segment is the first 10%, but at least 5 tau of that summary: a segment shorter than a few tau
    # underestimates its own error (U2: 50-sweep segments at tau ~ 40 flagged stationary chains).
    # Where 5 tau does not fit before the last half, stationarity is not testable for that summary.
    nB = max(n_t // 2, 2)
    B_ = S[n_t - nB:]
    vB = B_.var(axis=0, ddof=1) * pooled_tau(B_)[None, :] / nB
    z_geweke = np.full((M, n_s), np.nan)
    untestable = np.zeros(n_s, bool)
    for j in range(n_s):
        if not np.isfinite(tau[j]):
            continue
        nA = int(max(n_t // 10, np.ceil(5 * tau[j]), 2))
        if nA > n_t - nB:
            untestable[j] = True
            continue
        A_ = S[:nA, :, j:j + 1]
        vA = A_.var(axis=0, ddof=1)[:, 0] * pooled_tau(A_)[0] / nA
        with np.errstate(divide="ignore", invalid="ignore"):
            z_geweke[:, j] = (A_.mean(0)[:, 0] - B_.mean(0)[:, j]) / np.sqrt(vA + vB[:, j])
    n_g = int(np.isfinite(z_geweke).sum())
    zg_crit = float(norm.isf(alpha / 2 / max(n_g, 1)))
    drifting = np.abs(np.nan_to_num(z_geweke)) > zg_crit                 # (M, n_s)
    drift_w = np.zeros((W, n_s), bool)
    for w in range(W):
        drift_w[w] = drifting[window == w].any(axis=0)
    gap_holds = np.abs(gap_late) >= float(relax_ratio) * np.abs(gap_early)
    # hysteresis needs chains shown stationary: a drifting window, or a summary whose stationarity
    # cannot be tested in this run, gives "not yet a hysteresis reading"
    unsure = drift_w | untestable[None, :]
    persisting = flag & gap_holds & ~unsure
    bad = np.argwhere(persisting)
    relaxing = np.argwhere(flag & ~gap_holds)                 # the gap shrinks
    drift_held = np.argwhere(flag & gap_holds & unsure)       # the gap holds, stationarity not shown

    # 2. profiles: pooled, per start set, per half; block bootstrap
    lo, hi = cen_w.min(), cen_w.max()
    edges = np.linspace(lo, hi, int(n_bins) + 1)
    mid = 0.5 * (edges[1:] + edges[:-1])
    win_of = np.broadcast_to(window, (n_t, M))

    def prof(t_idx, chains):
        ss = s[np.ix_(t_idx, chains)].ravel()
        ww = win_of[np.ix_(t_idx, chains)].ravel()
        f, lw, u, Nk = _mbar_set(ss, ww, cen_w, kap_w)
        return _profile(ss, lw, edges), ss, lw, u, Nk, (t_idx, chains)

    all_t, all_c = np.arange(n_t), np.arange(M)
    F_pool, s_pool, lw_pool, u_pool, Nk_pool, _ = prof(all_t, all_c)
    F_g = {g: prof(all_t, np.flatnonzero(group == g))[0] for g in (0, 1)
           if np.any(group == g)}
    half = n_t // 2
    F_h = {"early": prof(np.arange(half), all_c)[0], "late": prof(np.arange(half, n_t), all_c)[0]}

    def boot_profiles(chains):
        out = []
        starts = np.arange(0, nb * block, block)
        for _ in range(int(n_boot)):
            pick = rng.choice(starts, size=len(starts), replace=True)
            t_idx = (pick[:, None] + np.arange(block)).ravel()
            out.append(prof(t_idx, chains)[0])
        return np.asarray(out)

    if nb >= 2:
        B_g = {g: boot_profiles(np.flatnonzero(group == g)) for g in F_g}
        sd_g = {g: np.nanstd(B, axis=0) for g, B in B_g.items()}
        B_pool = boot_profiles(all_c)
        sd_pool = np.nanstd(B_pool, axis=0)
    else:
        sd_g = {g: np.full(len(mid), np.nan) for g in F_g}
        sd_pool = np.full(len(mid), np.nan)

    def compare(Fa, Fb, sa, sb):
        """max |z| of two profiles (aligned by their weighted mean on common bins)."""
        ok = np.isfinite(Fa) & np.isfinite(Fb) & np.isfinite(sa) & np.isfinite(sb) & \
            (sa + sb > 0)
        if ok.sum() < 3:
            return np.nan, 0
        w = 1.0 / (sa[ok] ** 2 + sb[ok] ** 2)
        off = np.sum(w * (Fa[ok] - Fb[ok])) / np.sum(w)
        zz = (Fa[ok] - Fb[ok] - off) * np.sqrt(w)
        return float(np.max(np.abs(zz))), int(ok.sum())

    if 0 in F_g and 1 in F_g:
        z_starts, n_bins_s = compare(F_g[0], F_g[1], sd_g[0], sd_g[1])
    else:
        z_starts, n_bins_s = np.nan, 0
    # halves: errors of half the run each, approximated by the pooled profile's
    # bootstrap sd x sqrt 2 (a second bootstrap per half would double the cost)
    z_halves, n_bins_h = compare(F_h["early"], F_h["late"], np.sqrt(2) * sd_pool,
                                 np.sqrt(2) * sd_pool)
    zc_prof = float(norm.isf(alpha / 2 / max(n_bins_s, n_bins_h, 1)))

    # 3. overlap of the pooled windows (sorted by centre)
    f_pool = mbar(u_pool, Nk_pool)[0]
    O = overlap_matrix(u_pool, Nk_pool, f_pool)
    order = np.argsort(cen_w[np.bincount(window, minlength=W) > 0])
    neigh = np.array([O[order[i], order[i + 1]] for i in range(len(order) - 1)])

    # regions on the pooled profile, probabilities and effects on the means
    bounds = _wells(F_pool, mid, float(min_barrier))
    reg = np.digitize(s_pool, bounds) if len(bounds) else np.zeros(len(s_pool), int)
    n_reg = len(bounds) + 1
    S_pool = S.reshape(-1, n_s)
    p = np.array([np.exp(lw_pool[reg == r]).sum() if np.any(reg == r) else 0.0
                  for r in range(n_reg)])
    wts = np.exp(lw_pool)
    effect = np.zeros((n_reg, n_s))
    for r in range(n_reg):
        inr = reg == r
        if 0 < p[r] < 1:
            mu_r = (wts[inr, None] * S_pool[inr]).sum(0) / p[r]
            mu_o = (wts[~inr, None] * S_pool[~inr]).sum(0) / (1 - p[r])
            effect[r] = p[r] * (mu_r - mu_o)
    p_boot, eff_boot = [], []
    if nb >= 2 and n_reg > 1:
        starts = np.arange(0, nb * block, block)
        for _ in range(int(n_boot)):
            pick = rng.choice(starts, size=len(starts), replace=True)
            t_idx = (pick[:, None] + np.arange(block)).ravel()
            _, ss, lw, _, _, _ = prof(t_idx, all_c)
            Sb = S[t_idx].reshape(-1, n_s)
            rg = np.digitize(ss, bounds)
            wb = np.exp(lw)
            pb = np.array([wb[rg == r].sum() for r in range(n_reg)])
            eb = np.zeros((n_reg, n_s))
            for r in range(n_reg):
                inr = rg == r
                if 0 < pb[r] < 1:
                    eb[r] = pb[r] * ((wb[inr, None] * Sb[inr]).sum(0) / pb[r]
                                     - (wb[~inr, None] * Sb[~inr]).sum(0) / (1 - pb[r]))
            p_boot.append(pb)
            eff_boot.append(eb)
    p_sd = np.std(p_boot, axis=0) if p_boot else np.full(n_reg, np.nan)
    eff_sd = np.std(eff_boot, axis=0) if eff_boot else np.full((n_reg, n_s), np.nan)

    # verdict
    reasons = []
    hysteresis = len(bad) > 0

    def lead(idx):
        order = np.argsort(-np.abs(z[idx[:, 0], idx[:, 1]]))
        return ", ".join(f"{names[j]} (w{w}, z {z[w, j]:+.1f}, gap early/late "
                         f"{gap_early[w, j]:+.3g}/{gap_late[w, j]:+.3g})" for w, j in idx[order][:4])

    if hysteresis:
        reasons.append(f"start sets disagree within {len(np.unique(bad[:, 0]))} window(s) beyond "
                       f"errors and persisting (|z| > {z_crit:.2f}), led by " + lead(bad))
    if len(relaxing):
        reasons.append(f"{len(relaxing)} start disagreement(s) beyond errors but still relaxing "
                       "(late gap < " + f"{relax_ratio} x early), led by " + lead(relaxing))
    if len(drift_held):
        reasons.append(f"{len(drift_held)} start disagreement(s) beyond errors with the gap holding, "
                       "where the chains drift or stationarity is not testable (not yet a hysteresis "
                       "reading), led by " + lead(drift_held))
    slow = np.flatnonzero(~assessable & np.isfinite(tau))      # (constant summaries: no test)
    n_drift = int(drifting.sum())
    if n_drift:
        dj = np.flatnonzero(drifting.any(axis=0))
        reasons.append(f"not stationary: {n_drift} chain x summary pairs drift between an early "
                       f"segment (>= 10%, >= 5 tau) and the last 50% (Geweke |z| > {zg_crit:.2f}), in "
                       + ", ".join(f"{names[j]} ({', '.join(f'w{window[c]}g{group[c]}' for c in np.flatnonzero(drifting[:, j]))})"
                                   for j in dj[:6]))
    if untestable.any():
        reasons.append(f"stationarity not testable (5 tau does not fit before the last half) for "
                       f"{int(untestable.sum())} summaries: "
                       + ", ".join(f"{names[j]} (tau {tau[j]:.0f})" for j in np.flatnonzero(untestable)))
    if len(slow):
        reasons.append(f"{len(slow)} summaries too slow to assess (n/tau < {min_neff}): "
                       + ", ".join(f"{names[j]} (tau {tau[j]:.0f})"
                                   for j in slow[np.argsort(-np.nan_to_num(tau[slow]))][:6]))
    starts_ok = np.isfinite(z_starts) and z_starts <= zc_prof
    halves_ok = np.isfinite(z_halves) and z_halves <= zc_prof
    overlap_ok = len(neigh) > 0 and np.all(neigh >= float(min_overlap))
    if not starts_ok:
        reasons.append(f"start-set profiles: max |z| {z_starts:.2f} (limit {zc_prof:.2f})")
    if not halves_ok:
        reasons.append(f"early vs late profiles: max |z| {z_halves:.2f} (limit {zc_prof:.2f})")
    if not overlap_ok:
        reasons.append(f"neighbour overlap min {neigh.min() if len(neigh) else np.nan:.3f} "
                       f"< {min_overlap}")
    if nb < 2:
        reasons.append(f"fewer than two blocks of {block} sweeps (2 tau of the CV)")
    verdict = ("fail" if hysteresis else
               "pass" if (starts_ok and halves_ok and overlap_ok and nb >= 2 and not len(relaxing)
                          and not len(drift_held) and not len(slow) and not n_drift
                          and not untestable.any())
               else "inconclusive")
    out = {"verdict": verdict, "reasons": reasons, "edges": edges, "F": F_pool,
           "F_sd": sd_pool, "F_start": F_g, "F_start_sd": sd_g, "F_half": F_h,
           "z_starts": z_starts, "z_halves": z_halves, "z_limit_profiles": zc_prof,
           "within_z": z, "within_diff": diff, "gap_early": gap_early, "gap_late": gap_late,
           "z_limit_within": z_crit, "z_geweke": z_geweke, "drifting": drifting, "stationarity_untestable": untestable, "tau": tau, "n_eff": neff, "assessable": assessable,
           "block": block, "overlap": O, "neighbour_overlap": neigh, "boundaries": bounds,
           "prob": p, "prob_sd": p_sd, "effect": effect, "effect_sd": eff_sd,
           "names": names, "cv": int(cv), "centers": cen_w, "kappa": kap_w}
    if verbose:
        print(f"[umbrella] CV {names[cv]}: {W} windows x starts, {n_t} sweeps, profile blocks of "
              f"{block} (2 tau of the CV = {2 * tau[cv]:.0f})")
        top = np.argsort(-np.nan_to_num(tau))[:5]
        print("   tau (sweeps) of the slowest summaries: "
              + ", ".join(f"{names[j]} {tau[j]:.0f} (n_eff {neff[j]:.1f})" for j in top))
        print(f"   within-window start agreement: {n_tests} tests on {int(assessable.sum())} assessable "
              f"summaries, max |z| {np.nanmax(np.abs(z)) if n_tests else np.nan:.2f} (limit "
              f"{z_crit:.2f}); beyond it: {int(flag.sum())}, of which persisting {len(bad)}, "
              f"relaxing {len(relaxing)}, gap holding but stationarity not shown {len(drift_held)}; "
              f"drifting chain x summary pairs {int(drifting.sum())}")
        print(f"   profiles: start sets max |z| {z_starts:.2f}, halves {z_halves:.2f} "
              f"(limit {zc_prof:.2f}); neighbour overlap min "
              f"{neigh.min() if len(neigh) else np.nan:.3f}")
        print(f"   regions on the pooled profile (barrier >= {min_barrier} nat): {n_reg}"
              + (f", boundaries {np.round(bounds, 4).tolist()}" if len(bounds) else "")
              + "; P = " + ", ".join(f"{a:.3f} +- {b:.3f}" for a, b in zip(p, p_sd)))
        print(f"   verdict: {verdict.upper()}" + (" -- " + "; ".join(reasons) if reasons else "")
              + ("" if verdict == "pass" else " (region probabilities are not reported as weights)"))
    return out


def analyze_umbrella_run(result, settle=100, **kw):
    """:func:`umbrella_analysis` of a restrained run of
    :func:`~spased.fitting.jax_pt.run_replica_exchange` (``trace_every=1``),
    dropping the first ``settle`` production sweeps."""
    if int(result["settings"].get("trace_every", 1)) != 1:
        raise ValueError("analyze_umbrella_run: run with trace_every=1 (every sweep's summaries)")
    if np.asarray(result["bias"]["center"]).shape[1] > 1:
        raise NotImplementedError("analyze_umbrella_run: the MBAR profile is for one restrained CV; "
                                  "runs restrained on several CVs are not analysed yet")
    S, cv, c, k, win, grp = _run_arrays(result, settle)
    names = list(result["summary_names"])
    names = names + ["cv"] * (S.shape[2] - len(names))         # a combined CV's column
    V = np.asarray(result.get("V", []), dtype=float)
    if V.ndim == 2 and len(V) == len(S) + int(settle):
        # the unbiased V of every chain as one more unrestrained summary: start sets that differ
        # in fit quality at the same CV (unrelaxed, or a competing configuration) show here
        S = np.concatenate([S, V[int(settle):, 1:, None]], axis=2)
        names = names + ["V"]
    return umbrella_analysis(S, cv, c, k, win, grp, names=names, **kw)
