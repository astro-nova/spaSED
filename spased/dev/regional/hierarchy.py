"""
hierarchy.py -- frozen regions, the tree of anchors and the region weights
(numpy + scipy; the pipeline's stages 3-5).

The estimator of ``todo/hierarchical_weights_design.md`` as validated on the
known-answer toy (HW1) and run on the scene (SR1/SR1c):

    ln Z_leaf(1) = sum over the path root -> leaf of
                   [ ln p(child | parent, beta_a(parent))
                     + sum of edge-wise BAR free-energy differences of the
                       child's restricted ladder from beta_a(parent) to its
                       own anchor (a leaf: to beta = 1) ],

relative to ln Z_root at its anchor, which cancels in the weights.

Pieces: shrinkage LDA / QDA (binary, as region constraints, and multiclass
for labelling frames), held-out-by-lane validation, committed crossings, the
agglomerative tree (merge order and anchors from measured communication),
BAR and ladder sums, moving-block bootstrap, the gates, and the final
weights with an explicit incomplete outcome.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logsumexp

__all__ = ["lda_fit", "lda_predict", "qda_fit", "qda_predict", "multiclass_qda_fit",
           "multiclass_qda_predict", "heldout_accuracy", "lane_folds", "freeze_split", "committed_crossings",
           "build_tree", "bar", "bar_overlap", "ladder_sum", "ladder_sum_ragged",
           "ladder_min_overlap", "moving_blocks", "log_odds",
           "anchor_gate", "ladder_gate", "leaf_log_z", "dominance", "combine_weights"]

SHRINK = 0.1


# ---------------------------------------------------------------------------
# classifiers (standardized features; FR1/FR1b conventions)
# ---------------------------------------------------------------------------

def lda_fit(X, y, shrink=SHRINK):
    """Shrinkage LDA: ``{mu, sd, w, thr}`` (class 1 where ``z . w > thr``),
    the format :func:`~spased.dev.regional.jax_pt.region_constraint` reads."""
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Z = (X - mu) / sd
    m0, m1 = Z[y == 0].mean(0), Z[y == 1].mean(0)
    Sw = (np.cov(Z[y == 0].T, ddof=0) + np.cov(Z[y == 1].T, ddof=0)
          + shrink * np.eye(Z.shape[1]))
    w = np.linalg.solve(np.atleast_2d(Sw), m1 - m0)
    return {"mu": mu, "sd": sd, "w": w, "thr": float(0.5 * (m0 + m1) @ w)}


def lda_predict(m, X):
    return ((((X - m["mu"]) / m["sd"]) @ m["w"]) > m["thr"]).astype(int)


def _gauss_class(Z, shrink):
    C = np.atleast_2d(np.cov(Z.T, ddof=0)) + shrink * np.eye(Z.shape[1])
    return Z.mean(0), np.linalg.inv(C), float(np.linalg.slogdet(C)[1])


def qda_fit(X, y, shrink=SHRINK):
    """Shrinkage QDA: ``{mu, sd, cl}``, ``cl[k] = (mean, precision, logdet,
    log prior)`` (region_constraint's format)."""
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Z = (X - mu) / sd
    cl = []
    for k in (0, 1):
        m, P, ld = _gauss_class(Z[y == k], shrink)
        cl.append((m, P, ld, float(np.log(np.mean(y == k)))))
    return {"mu": mu, "sd": sd, "cl": cl}


def _qda_scores(m, X):
    Z = (X - m["mu"]) / m["sd"]
    return np.stack([lp - 0.5 * ld - 0.5 * np.einsum("ij,jk,ik->i", Z - c, P, Z - c)
                     for c, P, ld, lp in m["cl"]], axis=1)


def qda_predict(m, X):
    return _qda_scores(m, X).argmax(1).astype(int)


def multiclass_qda_fit(X, y, shrink=SHRINK):
    """Shrinkage QDA over the classes ``0 .. K-1`` (frame labelling)."""
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Z = (X - mu) / sd
    cl = []
    for k in range(int(y.max()) + 1):
        m, P, ld = _gauss_class(Z[y == k], shrink)
        cl.append((m, P, ld, float(np.log(max(np.mean(y == k), 1e-300)))))
    return {"mu": mu, "sd": sd, "cl": cl}


multiclass_qda_predict = qda_predict


def heldout_accuracy(fit, predict, X, y, lane, n_folds=2):
    """Accuracy per fold, folds by lane (``lane % n_folds``); NaN where a
    fold's training part has one class only."""
    acc = []
    for f in range(n_folds):
        tr, te = (lane % n_folds) != f, (lane % n_folds) == f
        if te.sum() == 0 or len(np.unique(y[tr])) < 2:
            acc.append(np.nan)
            continue
        acc.append(float(np.mean(predict(fit(X[tr], y[tr]), X[te]) == y[te])))
    return acc


def lane_folds(lane, y, n_folds=2):
    """Fold per frame for held-out-by-lane validation: the lanes grouped by
    their majority class, each class's lanes dealt to the folds in turn (a
    class held by ``>= n_folds`` lanes is in every fold's training part)."""
    lane, y = np.asarray(lane), np.asarray(y)
    ids = np.unique(lane)
    major = np.array([np.bincount(y[lane == l]).argmax() for l in ids])
    fold = np.zeros(len(lane), int)
    for k in np.unique(major):
        for r, l in enumerate(ids[major == k]):
            fold[lane == l] = r % n_folds
    return fold


def freeze_split(X, y, lane, acc_min=0.98):
    """A frozen binary split: LDA if its held-out-by-lane accuracy (folds
    from :func:`lane_folds`) is at least ``acc_min`` in every fold, else QDA
    if it is, else None (NaN folds: a class in one fold only, not
    validated). Returns ``(kind, model, accuracies)`` with the model fitted
    on all frames."""
    tried = {}
    folds = lane_folds(lane, y)
    for kind, fit, pred in (("lda", lda_fit, lda_predict), ("qda", qda_fit, qda_predict)):
        acc = heldout_accuracy(fit, pred, X, y, folds)
        tried[kind] = acc
        if np.all(np.isfinite(acc)) and min(acc) >= acc_min:
            return kind, fit(X, y), tried
    return None, None, tried


# ---------------------------------------------------------------------------
# communication
# ---------------------------------------------------------------------------

def committed_crossings(labels, a, b, dwell=5):
    """Committed switches between label sets ``a`` and ``b`` (iterables of
    labels) along lanes. ``labels`` ``(n_t, n_lanes)``. Frames in neither set
    are skipped. Along each lane the frames form runs of one side; a run is
    committed when it lasts at least ``dwell`` frames, and a crossing is a
    change of side between consecutive committed runs (a brief flicker into
    the other side and back counts nothing). Returns ``(a -> b, b -> a)``."""
    a, b = list(np.atleast_1d(a).tolist()), list(np.atleast_1d(b).tolist())
    lab = np.asarray(labels)
    side = np.where(np.isin(lab, a), 0, np.where(np.isin(lab, b), 1, -1))
    up = dn = 0
    for j in range(side.shape[1]):
        x = side[:, j]
        x = x[x >= 0]
        if len(x) == 0:
            continue
        edges = np.flatnonzero(np.diff(x)) + 1
        starts = np.concatenate([[0], edges])
        lengths = np.diff(np.concatenate([starts, [len(x)]]))
        committed = x[starts][lengths >= dwell]
        for p_, q_ in zip(committed[:-1], committed[1:]):
            if p_ != q_:
                if q_ == 1:
                    up += 1
                else:
                    dn += 1
    return up, dn


def build_tree(leaves, rung_labels, rung_betas, n_cross=20, dwell=5):
    """Agglomerative tree of the leaves from measured communication.

    Parameters
    ----------
    leaves : list of int
        Leaf ids (the labels used in ``rung_labels``).
    rung_labels : list of ``(n_t, n_lanes)`` int arrays
        Leaf labels of the discovery frames at each rung (-1: none).
    rung_betas : list of float
        The rungs' temperatures.
    n_cross : int
        Committed crossings needed each way for two groups to communicate.

    Rule: repeatedly merge the two groups whose coldest communicating rung
    (``min(a -> b, b -> a) >= n_cross``) is coldest (ties: more crossings);
    that rung is the merged node's anchor. Groups that never communicate stay
    separate roots.

    Returns
    -------
    dict ``nodes`` (id -> ``{"children": (i, j) or (), "leaves": [...],
    "anchor_rung": int or None, "crossings": (up, dn)}``), ``roots`` (ids)
    and ``comm`` (per merge, the crossing table that decided it).
    """
    nodes = {int(l): {"children": (), "leaves": [int(l)], "anchor_rung": None,
                      "crossings": None} for l in leaves}
    groups = [int(l) for l in leaves]
    next_id = max(nodes) + 1 if nodes else 0
    order = np.argsort(rung_betas)[::-1]                      # coldest first
    log = []
    while len(groups) > 1:
        best = None
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                gi, gj = groups[i], groups[j]
                for r in order:
                    up, dn = committed_crossings(rung_labels[r], nodes[gi]["leaves"],
                                                 nodes[gj]["leaves"], dwell)
                    if min(up, dn) >= n_cross:
                        key = (rung_betas[r], min(up, dn))
                        if best is None or key > best[0]:
                            best = (key, gi, gj, int(r), (up, dn))
                        break
        if best is None:
            break
        _, gi, gj, r, cr = best
        nodes[next_id] = {"children": (gi, gj), "leaves": nodes[gi]["leaves"] + nodes[gj]["leaves"],
                          "anchor_rung": r, "crossings": cr}
        log.append((gi, gj, r, cr))
        groups = [g for g in groups if g not in (gi, gj)] + [next_id]
        next_id += 1
    return {"nodes": nodes, "roots": groups, "merges": log}


# ---------------------------------------------------------------------------
# free energies
# ---------------------------------------------------------------------------

def bar(w_f, w_r):
    """BAR free-energy difference ``ln Z1 - ln Z0`` from forward works
    ``w_f = u1 - u0`` on draws of 0 and reverse ``w_r = u0 - u1`` on draws of
    1 (``u`` = log densities; equal-variance-free Bennett solution)."""
    w_f, w_r = np.asarray(w_f, float), np.asarray(w_r, float)
    M = np.log(len(w_f) / len(w_r))
    g = lambda c: np.sum(expit(w_f - c - M)) - np.sum(expit(w_r + c + M))
    c0 = 0.5 * (np.median(w_f) - np.median(w_r))
    lo, hi = c0 - 50, c0 + 50
    while g(lo) < 0:
        lo -= 100
    while g(hi) > 0:
        hi += 100
    return brentq(g, lo, hi)


def bar_overlap(w_f, w_r, delta):
    """Overlap of two neighbouring ensembles (the off-diagonal element of
    MBAR's overlap matrix for two states): ``sum_n p0(x_n) p1(x_n) / N0`` over
    the pooled samples, ``p1`` the mixture membership of state 1 given the BAR
    estimate ``delta``. About 0.5 for identical ensembles at equal sample
    sizes, near 0 for disjoint ones (pymbar warns below ~0.03)."""
    w_f, w_r = np.asarray(w_f, float), np.asarray(w_r, float)
    n0, n1 = len(w_f), len(w_r)
    d = np.concatenate([w_f, -w_r])                   # u1 - u0 at every pooled sample
    p1 = expit(d - delta + np.log(n1 / n0))
    return float(np.sum(p1 * (1 - p1)) / n0)


def ladder_min_overlap(V_by_rung, betas):
    """Smallest neighbour overlap (:func:`bar_overlap`) along a ladder from
    per-rung ``V`` samples (equal or unequal sizes)."""
    betas = np.asarray(betas, float)
    out = np.inf
    for k in range(len(betas) - 1):
        db = betas[k + 1] - betas[k]
        v0, v1 = np.asarray(V_by_rung[k], float), np.asarray(V_by_rung[k + 1], float)
        delta = bar(db * v0, -db * v1)
        out = min(out, bar_overlap(db * v0, -db * v1, delta))
    return float(out)


def ladder_sum(V_list, betas, k0=0, k1=None):
    """``ln Z(betas[k1]) - ln Z(betas[k0])`` of a restricted ladder from its
    recorded ``V``: edge-wise BAR between neighbouring rungs, pooled over
    ladders (``V_list``: arrays ``(n_sweeps, n_rungs)``, rung order =
    ``betas``). The reference and the region indicator cancel within the
    ladder, so the tempered log densities reduce to ``beta * V``."""
    betas = np.asarray(betas, float)
    k1 = len(betas) - 1 if k1 is None else int(k1)
    s = 0.0
    for k in range(int(k0), k1):
        v0 = np.concatenate([np.asarray(v)[:, k] for v in V_list])
        v1 = np.concatenate([np.asarray(v)[:, k + 1] for v in V_list])
        db = betas[k + 1] - betas[k]
        s += bar(db * v0, -db * v1)
    return float(s)


def ladder_sum_ragged(V_by_rung, betas):
    """:func:`ladder_sum` from per-rung samples of unequal size (e.g. the
    in-region states of an unrestricted ladder at each rung):
    ``V_by_rung[k]`` holds the ``V`` of the states at ``betas[k]``."""
    betas = np.asarray(betas, float)
    s = 0.0
    for k in range(len(betas) - 1):
        db = betas[k + 1] - betas[k]
        s += bar(db * np.asarray(V_by_rung[k], float), -db * np.asarray(V_by_rung[k + 1], float))
    return float(s)


def moving_blocks(n, blk, rng):
    """Indices of a moving-block bootstrap resample of ``n`` sweeps."""
    blk = int(max(1, min(blk, n)))
    st = rng.integers(0, n - blk + 1, int(np.ceil(n / blk)))
    return np.concatenate([np.arange(a, a + blk) for a in st])[:n]


def log_odds(inside):
    """``ln(p / (1 - p))`` of a boolean array (NaN at 0 or 1)."""
    p = float(np.mean(inside))
    return float(np.log(p / (1 - p))) if 0 < p < 1 else np.nan


def anchor_gate(in_child, group, tol=2.0, n_cross=20, dwell=5, n_boot=100, rng=None):
    """Gate of an anchor (fixed-beta lanes restricted to the parent).
    ``in_child`` ``(n_t, n_lanes)``: True in the first child; ``group``
    ``(n_lanes,)``: start group 0 / 1. Passes when the two start groups'
    log-odds agree (``|d| + 2 se < tol``, se by lane bootstrap) and there are
    ``>= n_cross`` committed crossings each way."""
    rng = np.random.default_rng(0) if rng is None else rng
    g = np.asarray(group)
    lo = [log_odds(in_child[:, g == k]) for k in (0, 1)]
    bs = []
    for _ in range(n_boot):
        r = [log_odds(in_child[:, rng.choice(np.flatnonzero(g == k), int(np.sum(g == k)))])
             for k in (0, 1)]
        bs.append(r[0] - r[1])
    d, se = lo[0] - lo[1], float(np.nanstd(bs))
    up, dn = committed_crossings(in_child.astype(int), [0], [1], dwell)    # into, out of the child
    ok = bool(np.isfinite(d) and np.isfinite(se) and abs(d) + 2 * se < tol and min(up, dn) >= n_cross)
    return {"d": float(d), "se": se, "into_child": up, "out_of_child": dn, "ok": ok,
            "log_odds": log_odds(in_child)}


def ladder_gate(V_a, V_b, betas, tours, tol=2.0, min_tours=2, blk=50, n_boot=30, rng=None,
                overlap_min=0.03):
    """Gate of a restricted segment run as two independently started ladders:
    their ladder sums agree (``|d| + 2 se < tol``, se by moving-block
    bootstrap) and every neighbour pair overlaps (``>= overlap_min``). Fewer
    than ``min_tours`` bottom -> top tours is a warning, not a veto (round
    trips are evidence of communication, neither necessary nor sufficient)."""
    rng = np.random.default_rng(0) if rng is None else rng
    sums, ses = [], []
    for V in (V_a, V_b):
        sums.append(ladder_sum([V], betas))
        ses.append(float(np.std([ladder_sum([V[moving_blocks(len(V), blk, rng)]], betas)
                                 for _ in range(n_boot)])))
    d, se = sums[0] - sums[1], float(np.hypot(*ses))
    V_all = [np.concatenate([V_a[:, k], V_b[:, k]]) for k in range(V_a.shape[1])]
    ov = ladder_min_overlap(V_all, betas)
    ok = bool(abs(d) + 2 * se < tol and ov >= overlap_min)
    warn = [f"{min(tours)} tours < {min_tours}"] if min(tours) < min_tours else []
    return {"d": float(d), "se": se, "sums": sums, "tours": list(tours), "min_overlap": ov,
            "ok": ok, "warnings": warn}


# ---------------------------------------------------------------------------
# weights
# ---------------------------------------------------------------------------

def leaf_log_z(tree, root, anchor_log_p, segment_sum):
    """``ln Z`` of every leaf under ``root`` at beta = 1, relative to the
    root at its anchor. ``anchor_log_p[node]``: ``(ln p(child_0), ln
    p(child_1))`` at the node's anchor; ``segment_sum[node]``: the node's
    restricted ladder sum (from its parent's anchor to its own anchor, or to
    beta = 1 for a leaf). Returns ``{leaf: ln Z}``."""
    nodes = tree["nodes"]
    out = {}

    def walk(n, acc):
        ch = nodes[n]["children"]
        if not ch:
            out[n] = acc
            return
        for c, lp in zip(ch, anchor_log_p[n]):
            if segment_sum.get(c) is not None:          # None: a subtree not followed (negligible)
                walk(c, acc + lp + segment_sum[c])
    walk(root, 0.0)
    return out


def dominance(log_z, log_z_boot, tol=1e-3, z=3.0):
    """Leaves whose beta = 1 weight is negligible, from one planned check.

    For leaf ``i``, ``D_i = ln(sum_{j != i} Z_j / Z_i)`` with its bootstrap
    standard error; the upper bound of its weight is ``w_up_i = 1 / (1 +
    exp(D_i - z SE_i))``. Leaves are dropped in order of increasing
    ``w_up`` while the **sum** of the dropped bounds stays at most ``tol``;
    at least one leaf is kept. ``z`` is the planned allowance of this single
    check (repeated checks would need a larger one). Returns ``{"w_up":
    {leaf: bound}, "dropped": [...], "omitted_upper": sum}``."""
    leaves = sorted(log_z)
    if len(leaves) < 2:
        return {"w_up": {l: 1.0 for l in leaves}, "dropped": [], "omitted_upper": 0.0}

    def D(lz, i):
        others = [lz[j] for j in leaves if j != i]
        return float(logsumexp(others) - lz[i])
    w_up = {}
    for i in leaves:
        d = D(log_z, i)
        se = float(np.std([D(b, i) for b in log_z_boot])) if log_z_boot else np.inf
        w_up[i] = float(expit(-(d - z * se))) if np.isfinite(se) else 1.0
    dropped, total = [], 0.0
    for i in sorted(leaves, key=lambda l: w_up[l]):
        if len(dropped) == len(leaves) - 1 or total + w_up[i] > tol:
            break
        dropped.append(i)
        total += w_up[i]
    return {"w_up": w_up, "dropped": dropped, "omitted_upper": float(total), "z": float(z),
            "tol": float(tol)}


def combine_weights(log_z, log_z_boot, n_samples, unresolved=()):
    """Region weights and per-sample weights.

    ``log_z`` ``{leaf: ln Z}``; ``log_z_boot``: list of such dicts (bootstrap
    replicates of the whole calculation); ``n_samples`` ``{leaf: retained
    cold samples}``. With any ``unresolved`` leaf the result is incomplete:
    no normalized weights (``weights`` None). Returns ``weights``,
    ``weight_quantiles`` (16/50/84 per leaf), ``sample_weight`` (per leaf,
    ``w_i / n_i``), ``complete``."""
    leaves = sorted(log_z)
    if unresolved:
        return {"complete": False, "unresolved": sorted(unresolved), "weights": None,
                "weight_quantiles": None, "sample_weight": None, "log_z": dict(log_z)}
    lz = np.array([log_z[l] for l in leaves])
    w = np.exp(lz - logsumexp(lz))
    wb = np.array([np.exp(np.array([b[l] for l in leaves]) - logsumexp([b[l] for l in leaves]))
                   for b in log_z_boot]) if log_z_boot else np.zeros((0, len(leaves)))
    q = (np.percentile(wb, [16, 50, 84], axis=0) if len(wb)
         else np.full((3, len(leaves)), np.nan))
    return {"complete": True, "unresolved": [], "leaves": leaves,
            "weights": dict(zip(leaves, w.tolist())),
            "weight_quantiles": {l: q[:, i].tolist() for i, l in enumerate(leaves)},
            "sample_weight": {l: float(w[i] / max(int(n_samples.get(l, 0)), 1))
                              for i, l in enumerate(leaves)},
            "log_z": dict(log_z)}
