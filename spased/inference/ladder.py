"""
ladder.py -- the temperature ladder of non-reversible parallel tempering (numpy only).

Placement and respacing (Syed et al. 2021, JRSS-B 84, 321): :func:`first_ladder` places the hot rungs from
importance-weighted reference draws at a target pair rejection; :func:`respace_ladder` respaces a ladder to equal
estimated rejection per pair; :func:`nearest_slots` carries states and tuning to the new rungs.

After a run, from its own records: :func:`round_trips`, :func:`ladder_split` (fronts: bands of rungs no replica
traverses although state-independent swaps would) and :func:`lineage_sides`.

Copied unchanged from ``spased.fitting.jax_pt`` (placement) and ``spased.dev.nrpt_physical`` (after-run tools).
"""

import numpy as np

__all__ = ["first_ladder", "respace_ladder", "nearest_slots", "pair_rejection", "round_trips", "ladder_split",
           "lineage_sides", "R_NULL"]

R_NULL = 7          # the random-stream purpose of ladder_split's null replicates (as in the dev driver)


def _ref_weights(Vr, b):
    """Normalized importance weights of reference draws at temperature ``b``."""
    lw = b * Vr
    lw = lw - lw.max()
    w = np.exp(lw)
    return w / w.sum()


def pair_rejection(Vr, a, b):
    """Exact swap rejection between temperatures ``a < b`` from weighted reference draws:
    ``1 - E min(1, exp((b - a)(V_X - V_Y)))``, ``X ~ pi_a``, ``Y ~ pi_b`` independent."""
    wa, wb = _ref_weights(Vr, a), _ref_weights(Vr, b)
    acc = np.exp(np.minimum(0.0, (b - a) * (Vr[:, None] - Vr[None, :])))
    return float(1.0 - wa @ acc @ wb)


def first_ladder(Vr, n_total, target_rejection, min_ess):
    """Hot rungs placed greedily at the target pair rejection from weighted reference draws (while their
    importance ESS >= ``min_ess``), then a geometric fill to 1. Returns ``(betas, n_hot)`` or None when no hot rung
    can be placed (too few finite draws)."""
    Vr = np.asarray(Vr, dtype=np.float64)
    Vr = Vr[np.isfinite(Vr)]
    if Vr.size < 2 * min_ess or n_total < 3:
        return None
    hot, a = [0.0], 0.0
    while len(hot) < n_total - 2:
        if pair_rejection(Vr, a, 1.0) <= target_rejection:
            break
        lo, hi = (np.log(a) if a > 0 else -690.0), 0.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if pair_rejection(Vr, a, np.exp(mid)) < target_rejection:
                lo = mid
            else:
                hi = mid
        b = float(np.exp(lo))
        w = _ref_weights(Vr, b)
        if b <= a * (1.0 + 1e-9) or 1.0 / np.sum(w ** 2) < min_ess:
            break
        hot.append(b)
        a = b
    if len(hot) < 2:
        return None
    fill = np.geomspace(hot[-1], 1.0, n_total - len(hot) + 1)[1:]
    return np.concatenate([hot, fill]), len(hot) - 1


def respace_ladder(betas, rejection, n_new):
    """Ladder with equal estimated rejection per pair (Syed et al. 2021). The cumulative rejection is known at the
    current temperatures; between them it is interpolated linearly in ``beta`` on the first interval and in
    ``ln beta`` above. The new temperatures sit at equal steps of it."""
    r = np.maximum(np.nan_to_num(np.asarray(rejection, float), nan=1.0), 1e-4)
    cum = np.concatenate([[0.0], np.cumsum(r)])
    targets = np.linspace(0.0, cum[-1], int(n_new))
    i = np.clip(np.searchsorted(cum, targets, side="right") - 1, 0, len(r) - 1)
    f = np.clip((targets - cum[i]) / r[i], 0.0, 1.0)
    lo, hi = betas[i], betas[i + 1]
    new = np.where(i == 0, f * hi,
                   np.exp(np.log(np.maximum(lo, 1e-300))
                          + f * (np.log(hi) - np.log(np.maximum(lo, 1e-300)))))
    new[0], new[-1] = 0.0, 1.0
    return np.maximum.accumulate(new)


def nearest_slots(new_betas, old_betas):
    """Old slot closest in ln beta to every new slot (slot 0 -> slot 0)."""
    out = np.zeros(len(new_betas), dtype=int)
    lo = np.log(old_betas[1:])
    for k, b in enumerate(new_betas):
        if b > 0:
            out[k] = 1 + int(np.argmin(np.abs(lo - np.log(b))))
    return out


def round_trips(index_history, n_rungs):
    """Round trips 0 -> N-1 -> 0 per replica from the rung -> replica index records ``(sweeps, N)``."""
    idx = np.asarray(index_history)
    n_rep = int(idx.max()) + 1 if idx.size else 0
    up = np.zeros(n_rep, bool)
    seen_bottom = np.zeros(n_rep, bool)
    trips = np.zeros(n_rep, int)
    for row in idx:
        b, t = int(row[0]), int(row[n_rungs - 1])
        if up[b] and seen_bottom[b]:
            trips[b] += 1
        up[b], seen_bottom[b] = False, True
        if seen_bottom[t]:
            up[t] = True
    return int(trips.sum()), trips


def _band_sides(pos, a, b):
    """Per replica and sweep, the side of band [a, b] it was last on: -1 (rung <= a, the hot side), +1 (rung >= b),
    0 (not yet at either). ``pos`` (T, R): the rung of each replica. Returns (last side (T, R) int8, the number of
    traversals: changes of the last side between -1 and +1, all replicas)."""
    s = np.where(pos <= a, -1, np.where(pos >= b, 1, 0)).astype(np.int8)
    T = len(s)
    idx = np.maximum.accumulate(np.where(s != 0, np.arange(T)[:, None], -1), axis=0)
    last = np.where(idx >= 0, np.take_along_axis(s, np.maximum(idx, 0), axis=0), 0).astype(np.int8)
    return last, int(np.sum((last[1:] != last[:-1]) & (last[:-1] != 0)))


def _positions(rep):
    """(T, N) rung -> replica records to (T, R) replica -> rung."""
    return np.argsort(np.asarray(rep, np.int64), axis=1)


def _null_index_process(rep0, attempted, acc, rng):
    """The replica index process with state-INDEPENDENT swaps: the run's DEO pattern (``attempted`` (T, N-1)) and
    each pair accepted with its mean acceptance probability ``acc`` (N-1,). Returns rung -> replica records (T, N)."""
    T, N = attempted.shape[0], len(rep0)
    out = np.empty((T, N), np.int64)
    rep = np.asarray(rep0, np.int64).copy()
    out[0] = rep
    for t in range(1, T):
        ks = np.where(attempted[t] & (rng.uniform(size=N - 1) < acc))[0]
        r = rep.copy()
        r[ks], r[ks + 1] = rep[ks + 1], rep[ks]
        rep = r
        out[t] = rep
    return out


def ladder_split(rep, swap, n_null=8, seed=0):
    """Fronts in a ladder from the run's own records, without labels: a band of rungs [a, b] that no replica
    traverses although state-independent swaps with the same pair acceptance would traverse it often. ``rep``
    (T, N): rung -> replica after each sweep; ``swap`` (T, N-1): swap acceptance probabilities (NaN where not
    attempted).

    The null is the independent-swap index process (same DEO pattern and initial arrangement, pair k accepted with
    its mean acceptance probability); ``n_null`` Monte Carlo replicates (a precision setting) give the expected
    number of traversals of every band. A *minimal* zero band is one whose two immediate sub-bands are traversed.
    Each band is also judged against the run's own baseline: the median observed / null ratio over all bands of its
    width. Returns ``{"obs", "null", "p0", "ratio"}`` ((N, N), entry [a, b] for a < b; p0 = exp(-null)),
    ``"baseline"`` (N,) by width, and ``"bands"``: the minimal zero bands with ``expected_rel`` = baseline x null and
    ``p_rel`` = exp(-expected_rel), sorted by p_rel. A score, not a significance; the reading is the user's."""
    rep = np.asarray(rep, np.int64)
    swap = np.asarray(swap, np.float64)
    T, N = rep.shape
    attempted = np.isfinite(swap)
    acc = np.nan_to_num(np.nanmean(np.where(attempted, swap, np.nan), axis=0), nan=0.0)

    def counts(rp):
        pos = _positions(rp)
        c = np.full((N, N), -1, np.int64)
        for a in range(N - 1):
            for b in range(a + 1, N):
                c[a, b] = _band_sides(pos, a, b)[1]
        return c

    obs = counts(rep)
    rng = np.random.default_rng([int(seed), R_NULL])
    null = np.mean([counts(_null_index_process(rep[0], attempted, acc, rng)) for _ in range(int(n_null))], axis=0)
    p0 = np.where(obs >= 0, np.exp(-np.maximum(null, 0.0)), np.nan)
    ratio = np.where((obs >= 0) & (null > 0), obs / np.where(null > 0, null, 1.0), np.nan)
    baseline = np.full(N, np.nan)
    for w in range(1, N):
        r_w = np.array([ratio[a, a + w] for a in range(N - w)])
        if np.isfinite(r_w).any():
            baseline[w] = float(np.nanmedian(r_w))
    bands = []
    for a in range(N - 1):
        for b in range(a + 1, N):
            if obs[a, b] != 0:
                continue
            sub_hot = (b - 1 == a) or obs[a, b - 1] > 0
            sub_cold = (a + 1 == b) or obs[a + 1, b] > 0
            if sub_hot and sub_cold:
                m_rel = float(null[a, b] * baseline[b - a]) if np.isfinite(baseline[b - a]) else 0.0
                bands.append({"a": a, "b": b, "null": float(null[a, b]), "p0": float(p0[a, b]),
                              "baseline": float(baseline[b - a]), "expected_rel": m_rel, "p_rel": float(np.exp(-m_rel))})
    bands.sort(key=lambda d: d["p_rel"])
    return {"obs": obs, "null": null, "p0": p0, "ratio": ratio, "baseline": baseline, "bands": bands,
            "pair_acceptance": acc, "sweeps": T}


def lineage_sides(rep, a, b):
    """The lineage of every rung's state for the band [a, b]: -1 if the replica holding it was last on the hot side
    (rung <= a), +1 on the cold side (rung >= b), 0 not yet seen at either. Returns (T, N) by rung (and (T, R) by
    replica)."""
    rep = np.asarray(rep, np.int64)
    last, _ = _band_sides(_positions(rep), a, b)
    return np.take_along_axis(last, rep, axis=1), last
