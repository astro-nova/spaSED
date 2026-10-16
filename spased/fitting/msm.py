"""
msm.py -- kinetic sets from fixed-temperature trajectories (numpy + scipy).

Markov-state-model pieces used by the pipeline's discovery stage
(``todo/hierarchical_weights_design.md``; the MS1/MS2 cells): time-lagged
independent components (TICA), k-means microstates, strongly connected sets,
the reversible maximum-likelihood transition matrix, implied timescales and
PCCA by the inner-simplex algorithm. deeptime is not used (it crashed the
pinned environment).

:func:`kinetic_sets` applies the pre-stated decision rule: a split needs a
spectral gap (or a disconnected component), so a single metastable set is a
possible outcome, and small disconnected components are reported as weak
candidates rather than dropped or merged.
"""

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

__all__ = ["standardize", "tica", "microstates", "count_matrix", "strong_sets",
           "reversible_mle", "spectrum", "pcca", "kinetic_sets"]


def standardize(trajs):
    """Trajectories ``(n_t, F)`` standardized with the pooled mean and sd;
    near-constant columns dropped. Returns ``(trajs, keep, mu, sd)``."""
    allx = np.concatenate(trajs)
    keep = allx.std(0) > 1e-8 * (np.abs(allx).mean(0) + 1e-30)
    mu, sd = allx[:, keep].mean(0), allx[:, keep].std(0)
    return [(x[:, keep] - mu) / sd for x in trajs], keep, mu, sd


def tica(trajs, lag, k=6):
    """TICA coordinates (kinetic map) of each trajectory: the leading ``k``
    eigenvectors of the symmetrized time-lagged covariance in whitened
    coordinates, scaled by their eigenvalues. Returns ``(coords, timescales)``."""
    use = [x for x in trajs if len(x) > lag]
    X0 = np.concatenate([x[:-lag] for x in use])
    X1 = np.concatenate([x[lag:] for x in use])
    mu = 0.5 * (X0.mean(0) + X1.mean(0))
    X0, X1 = X0 - mu, X1 - mu
    C0 = 0.5 * (X0.T @ X0 + X1.T @ X1) / len(X0)
    Ct = 0.5 * (X0.T @ X1 + X1.T @ X0) / len(X0)
    w, U = np.linalg.eigh(C0)
    keep = w > 1e-10 * w.max()
    Wh = U[:, keep] / np.sqrt(w[keep])
    lam, R = np.linalg.eigh(Wh.T @ Ct @ Wh)
    o = np.argsort(-lam)[:k]
    proj = Wh @ R[:, o] * lam[o]
    ts = -lag / np.log(np.clip(np.abs(lam[o]), 1e-12, 1 - 1e-12))
    return [(x - mu) @ proj for x in trajs], ts


def microstates(coords, n_micro, seed=0, max_fit=20000):
    """k-means microstates (``kmeans2``, k-means++) fitted on at most
    ``max_fit`` frames; returns the discrete trajectories and the centres."""
    rng = np.random.default_rng(seed)
    allc = np.concatenate(coords)
    fit = allc if len(allc) <= max_fit else allc[rng.choice(len(allc), max_fit, replace=False)]
    n_micro = int(min(n_micro, len(fit)))
    centres, _ = kmeans2(fit, n_micro, iter=50, minit="++", seed=int(seed))

    def assign(y):
        return np.concatenate([np.argmin(((y[i:i + 2000, None, :] - centres[None]) ** 2).sum(-1),
                                         axis=1) for i in range(0, len(y), 2000)])
    return [assign(y) for y in coords], centres


def count_matrix(dtrajs, lag, n):
    C = np.zeros((n, n))
    for d in dtrajs:
        if len(d) > lag:
            np.add.at(C, (d[:-lag], d[lag:]), 1.0)
    return C


def strong_sets(C):
    """Strongly connected sets of the count graph that hold transitions,
    largest first."""
    nc, lab = connected_components(csr_matrix(C > 0), directed=True, connection="strong")
    sets = [np.flatnonzero(lab == k) for k in range(nc)]
    return sorted([s for s in sets if C[np.ix_(s, s)].sum() > 0], key=len, reverse=True)


def reversible_mle(C, tol=1e-11, maxit=20000):
    """Reversible maximum-likelihood transition matrix (Prinz et al. 2011
    fixed point). Returns ``(T, pi)``."""
    Cs = C + C.T
    ci = C.sum(1)
    X = Cs / Cs.sum()
    for _ in range(maxit):
        xi = X.sum(1)
        Xn = Cs / (ci[:, None] / xi[:, None] + ci[None, :] / xi[None, :])
        Xn /= Xn.sum()
        done = np.max(np.abs(Xn - X)) < tol
        X = Xn
        if done:
            break
    pi = X.sum(1)
    return X / pi[:, None], pi


def spectrum(T, pi, k):
    """Leading eigenvalues and right eigenvectors (first = 1) of a reversible T."""
    d = np.sqrt(pi)
    S = d[:, None] * T / d[None, :]
    w, U = np.linalg.eigh(0.5 * (S + S.T))
    o = np.argsort(-w)[:k]
    R = U[:, o] / d[:, None]
    return w[o], R / R[:, :1]


def pcca(R, m):
    """PCCA by the inner-simplex algorithm: fuzzy memberships ``(n, m)``."""
    Y = R[:, :m]
    idx = [int(np.argmax(np.linalg.norm(Y, axis=1)))]
    for _ in range(1, m):
        Q, _ = np.linalg.qr(Y[idx].T)
        idx.append(int(np.argmax(np.linalg.norm(Y - (Y @ Q) @ Q.T, axis=1))))
    chi = np.clip(Y @ np.linalg.inv(Y[idx]), 0, None)
    return chi / np.maximum(chi.sum(1, keepdims=True), 1e-300)


def kinetic_sets(trajs, lag=10, tica_lag=10, n_micro=60, gap_min=10.0, n_leading=6,
                 min_component_share=0.05, seed=0):
    """Metastable sets of fixed-temperature trajectories, by a pre-stated rule.

    Parameters
    ----------
    trajs : list of ``(n_t, F)`` arrays
        Feature trajectories (one per lane), e.g. summaries + V after burn-in.
    lag, tica_lag, n_micro :
        MSM lag (sweeps), TICA lag, number of k-means microstates.
    gap_min : float
        Inside the largest connected component, a split into ``m`` sets
        needs ``t_{m-1} / t_m >= gap_min`` among the leading ``n_leading``
        implied timescales (the largest such ratio decides ``m``); otherwise
        the component is one set.
    min_component_share : float
        Connected components other than the largest are separate sets when
        they hold at least this share of the frames; smaller ones are weak
        candidates (label -1, listed in ``weak``).

    Returns
    -------
    dict
        ``labels``: per trajectory, the set of each frame (-1: weak
        candidate); ``membership``: per trajectory, the PCCA membership of
        the frame's own set (1 for component sets, NaN for weak ones);
        ``n_sets``; ``timescales`` and ``gap`` (largest ratio) of the largest
        component; ``split_by``: ``"gap"``, ``"components"``, both or
        ``None``; ``weak``: the weak candidates' frame counts; ``shares``.
    """
    z, _, _, _ = standardize(trajs)
    coords, _ = tica(z, tica_lag)
    dtr, _ = microstates(coords, n_micro, seed=seed)
    n_micro = int(max(int(d.max()) for d in dtr) + 1)
    C = count_matrix(dtr, lag, n_micro)
    comps = strong_sets(C)
    n_frames = sum(len(d) for d in dtr)
    occ = np.bincount(np.concatenate(dtr), minlength=n_micro)
    big = comps[0]
    T, pi = reversible_mle(C[np.ix_(big, big)])
    w, R = spectrum(T, pi, min(n_leading + 1, len(big)))
    ts = -lag / np.log(np.clip(np.abs(w[1:]), 1e-12, 1 - 1e-12))
    ratios = ts[:-1] / np.maximum(ts[1:], 1e-12) if len(ts) > 1 else np.zeros(0)
    gap = float(ratios.max()) if ratios.size else 0.0
    m = int(np.argmax(ratios)) + 2 if (ratios.size and gap >= gap_min) else 1
    set_of = np.full(n_micro, -1)
    conf_of = np.full(n_micro, np.nan)
    if m > 1:
        chi = pcca(R, m)
        set_of[big], conf_of[big] = chi.argmax(1), chi.max(1)
    else:
        set_of[big], conf_of[big] = 0, 1.0
    n_sets, weak, split_comp = m, [], False
    for c in comps[1:]:
        share = occ[c].sum() / n_frames
        if share >= min_component_share:
            set_of[c], conf_of[c] = n_sets, 1.0
            n_sets += 1
            split_comp = True
        else:
            weak.append(int(occ[c].sum()))
    labels = [set_of[d] for d in dtr]
    allab = np.concatenate(labels)
    shares = [float(np.mean(allab == k)) for k in range(n_sets)]
    split_by = ("gap" if m > 1 else None)
    if split_comp:
        split_by = "gap+components" if split_by else "components"
    return {"labels": labels, "membership": [conf_of[d] for d in dtr], "n_sets": int(n_sets),
            "timescales": ts, "gap": gap, "split_by": split_by, "weak": weak, "shares": shares,
            "settings": dict(lag=lag, tica_lag=tica_lag, n_micro=n_micro, gap_min=gap_min,
                             n_leading=n_leading, min_component_share=min_component_share)}
