"""
collective_basis.py -- the expanded collective block of M3 (development; numpy only).

Design: todo/nrpt_m3.md (§ 1 coordinates, § 3 covariance estimate and weight selection). The pieces that need no
JAX and no metric build:

* ``collective_rows`` / ``detail_rows`` / ``expanded_rows``: D (shared values, then each map component's grid mean,
  the order of ``scalable_metric._collective_rows``) and the orthonormal DCT-II detail rows F per map component, modes
  (k_y, k_x) with k_y + k_x <= 2 except the constant, stored as (0,1), (0,2), (1,0), (1,1), (2,0); E = [D; F];
* ``dct_contrasts``: the centre and axis contrasts from the (0,2) and (2,0) coefficients (diagnostics; never rows);
* ``Moments``: centred float64 moments with the pairwise merge (Chan et al.), for M1's coordinates and E's alike;
* ``weighted_covariance``: the reliability-weighted estimate with denominator 1 - sum w^2;
* ``exact_leading_block``: C_0 with its leading p x p block replaced by C_a, keeping the regression and residual;
* ``split_training``: the chronological training / gap / validation split of § 3;
* ``select_weight``: the held-out Gaussian score relative to ordinary M1 on a grid of convex weights and the
  one-standard-error choice of § 3.

The selected weight is an experimental choice (the design labels the rule as such): it scores the metric, with no
claim that the posterior is Gaussian.
"""

import math

import numpy as np

__all__ = ["DETAIL_MODES", "collective_rows", "detail_rows", "expanded_rows", "dct_contrasts", "Moments",
           "weighted_covariance", "exact_leading_block", "variance_ratio", "split_training", "select_weight",
           "blend"]

DETAIL_MODES = ((0, 1), (0, 2), (1, 0), (1, 1), (2, 0))      # (k_y, k_x), storage order (lexicographic)
_RANK_TOL = 1e-12


def _phi(j, n):
    """The orthonormal DCT-II vector of frequency j on n points."""
    i = np.arange(n)
    return math.sqrt((2.0 - (j == 0)) / n) * np.cos(np.pi * j * (i + 0.5) / n)


def collective_rows(shared_idx, pix_idx, ndim):
    """D ``(n_s + n_b, ndim)``: unit rows on the shared values, then each map component's grid mean (1 / n_pix).
    ``pix_idx`` ``(n_pix, n_b)``: theta index of pixel p (C order) of component b."""
    shared_idx = np.asarray(shared_idx, int).reshape(-1)
    pix_idx = np.asarray(pix_idx, int)
    n_pix, n_b = pix_idx.shape
    D = np.zeros((len(shared_idx) + n_b, int(ndim)))
    D[np.arange(len(shared_idx)), shared_idx] = 1.0
    for b in range(n_b):
        D[len(shared_idx) + b, pix_idx[:, b]] = 1.0 / n_pix
    return D


def detail_rows(grid_shape, pix_idx, ndim, modes=DETAIL_MODES):
    """F ``(q, ndim)`` and the row names: for each map component (columns of ``pix_idx``, in order) the orthonormal
    DCT-II rows phi_{k_y}(y) phi_{k_x}(x) of ``modes`` that exist on the grid (k_y < n_y, k_x < n_x; others omitted)."""
    ny, nx = (int(v) for v in grid_shape)
    pix_idx = np.asarray(pix_idx, int)
    if pix_idx.shape[0] != ny * nx:
        raise ValueError(f"detail_rows: pix_idx has {pix_idx.shape[0]} pixels, the grid {ny} x {nx}")
    rows, names = [], []
    for b in range(pix_idx.shape[1]):
        for (j, l) in modes:
            if (j, l) == (0, 0):
                raise ValueError("detail_rows: the constant is the map mean of D, not a detail row")
            if j >= ny or l >= nx:
                continue
            r = np.zeros(int(ndim))
            r[pix_idx[:, b]] = np.outer(_phi(j, ny), _phi(l, nx)).reshape(-1)
            rows.append(r)
            names.append((b, (j, l)))
    return (np.array(rows) if rows else np.zeros((0, int(ndim)))), names


def expanded_rows(shared_idx, pix_idx, grid_shape, ndim, modes=DETAIL_MODES):
    """E = [D; F] with ``p`` (D's row count) and F's row names."""
    D = collective_rows(shared_idx, pix_idx, ndim)
    F, names = detail_rows(grid_shape, pix_idx, ndim, modes)
    return np.concatenate([D, F], axis=0), D.shape[0], names


def dct_contrasts(f02, f20):
    """Centre contrast -(f02 + f20) / sqrt 2 (positive for a centrally peaked map) and axis contrast
    (f02 - f20) / sqrt 2, from the (0,2) and (2,0) coefficients (any shapes)."""
    f02, f20 = np.asarray(f02, float), np.asarray(f20, float)
    return -(f02 + f20) / math.sqrt(2.0), (f02 - f20) / math.sqrt(2.0)


class Moments:
    """Centred float64 moments of vectors: count, mean and the centred sum of products, updated by batches and merged
    by the pairwise formula (adjacent blocks of lengths n1, n2: M = M1 + M2 + n1 n2 / n (m1 - m2)(m1 - m2)^T)."""

    def __init__(self, k):
        self.n = 0
        self.mean = np.zeros(int(k))
        self.M = np.zeros((int(k), int(k)))

    def add(self, Y):
        """Add the rows of ``Y`` (m, k) (or one row)."""
        Y = np.atleast_2d(np.asarray(Y, np.float64))
        other = Moments(Y.shape[1])
        other.n = len(Y)
        other.mean = Y.mean(axis=0)
        Yc = Y - other.mean
        other.M = Yc.T @ Yc
        self.merge(other)
        return self

    def merge(self, other):
        if other.n == 0:
            return self
        if self.n == 0:
            self.n, self.mean, self.M = other.n, other.mean.copy(), other.M.copy()
            return self
        n = self.n + other.n
        delta = other.mean - self.mean
        self.M = self.M + other.M + np.outer(delta, delta) * (self.n * other.n / n)
        self.mean = self.mean + delta * (other.n / n)
        self.n = n
        return self

    def covariance(self):
        """The unbiased (n - 1) covariance, symmetrised."""
        if self.n < 2:
            raise ValueError("Moments.covariance: fewer than two observations")
        C = self.M / (self.n - 1)
        return 0.5 * (C + C.T)

    def state(self):
        return {"n": int(self.n), "mean": self.mean.copy(), "M": self.M.copy()}

    @classmethod
    def from_state(cls, s):
        m = cls(len(s["mean"]))
        m.n, m.mean, m.M = int(s["n"]), np.asarray(s["mean"], float).copy(), np.asarray(s["M"], float).copy()
        return m


def weighted_covariance(Y, w):
    """Mean and covariance of rows ``Y`` with weights ``w`` (normalised here): sum w (y - ybar)(y - ybar)^T /
    (1 - sum w^2); equal weights give the n - 1 convention."""
    Y = np.asarray(Y, np.float64)
    w = np.asarray(w, np.float64).reshape(-1)
    w = w / w.sum()
    den = 1.0 - float(np.sum(w ** 2))
    if not den > 0:
        raise ValueError("weighted_covariance: 1 - sum w^2 must be positive (more than one effective state)")
    ybar = w @ Y
    Yc = Y - ybar
    C = (Yc * w[:, None]).T @ Yc / den
    return ybar, 0.5 * (C + C.T)


def exact_leading_block(C0, Ca, p):
    """C_0 with its leading ``p`` x ``p`` block set to C_a exactly, keeping C_0's regression of the remaining
    coordinates on the leading ones (R = C_fa C_aa^{-1}) and their residual covariance K: [[C_a, C_a R^T],
    [R C_a, K + R C_a R^T]]."""
    C0 = 0.5 * (np.asarray(C0, np.float64) + np.asarray(C0, np.float64).T)
    Ca = 0.5 * (np.asarray(Ca, np.float64) + np.asarray(Ca, np.float64).T)
    p = int(p)
    Caa, Cfa, Cff = C0[:p, :p], C0[p:, :p], C0[p:, p:]
    La = np.linalg.cholesky(Caa)
    R = np.linalg.solve(La.T, np.linalg.solve(La, Cfa.T)).T          # C_fa C_aa^{-1}
    K = Cff - R @ Caa @ R.T
    out = np.empty_like(C0)
    out[:p, :p] = Ca
    out[p:, :p] = R @ Ca
    out[:p, p:] = out[p:, :p].T
    out[p:, p:] = K + R @ Ca @ R.T
    return 0.5 * (out + out.T)


def variance_ratio(Y, b):
    """t: the largest finite V_l / var at block lengths b and 2b over the columns of ``Y`` (n, k) and their centred
    squares and cross-products (structurally constant traces skipped), at least one. The driver's batch-means
    convention (2 tau = V / var); bounded by the block lengths, so it cannot see longer correlation times."""
    Y = np.asarray(Y, np.float64)
    Yc = Y - Y.mean(axis=0)
    i, j = np.triu_indices(Y.shape[1])
    traces = np.concatenate([Y, Yc[:, i] * Yc[:, j]], axis=1)
    best = 1.0
    for ell in (int(b), 2 * int(b)):
        m_ = len(traces) // ell
        if m_ < 2:
            continue
        tb = traces[len(traces) - m_ * ell:]
        V = ell * np.var(tb.reshape(m_, ell, -1).mean(axis=1), axis=0, ddof=1)
        v = np.var(traces, axis=0, ddof=1)
        ok = v > 0
        if ok.any():
            best = max(best, float(np.max(V[ok] / v[ok])))
    return best


def split_training(n, t, b, min_blocks=4):
    """The chronological split of § 3 for a source of ``n`` sweeps: training = the first half (an even count), then
    a gap g and whole validation blocks of g sweeps, g the smallest even integer >= max(2b, t). Returns a dict
    (``train`` slice, ``gap``, ``blocks`` list of slices) or None when fewer than ``min_blocks`` blocks fit."""
    n = int(n)
    n_tr = (n // 2) - ((n // 2) % 2)
    g = int(math.ceil(max(2.0 * b, float(t))))
    g += g % 2
    rest = n - n_tr - g
    nb = rest // g if g > 0 else 0
    if nb < int(min_blocks):
        return None
    start = n_tr + g
    blocks = [slice(start + i * g, start + (i + 1) * g) for i in range(nb)]
    return {"n_train": n_tr, "train": slice(0, n_tr), "gap": g, "blocks": blocks}


def blend(C0, C, lam):
    """(1 - lam) C0 + lam C, symmetrised."""
    out = (1.0 - float(lam)) * np.asarray(C0, np.float64) + float(lam) * np.asarray(C, np.float64)
    return 0.5 * (out + out.T)


def select_weight(C0_tr, C_tr, ybar_tr, Y_blocks, n_grid, rank_ok=True):
    """The convex weight of § 3: the held-out Gaussian negative log score relative to ordinary M1 (lam = 0),
    Delta_lam(y) = 1/2 sum_i [log s_i + u_i^2 (1/s_i - 1)], u = Q^T L_0^{-1}(y - ybar_tr), s_i = 1 + lam (b_i - 1),
    B = L_0^{-1} C_tr L_0^{-T} = Q diag(b) Q^T, on the grid lam = j / n_grid, j = 0..n_grid (lam = 1 only with
    ``rank_ok``). The scores are averaged over the validation blocks ``Y_blocks`` (list of (g, k) arrays); the chosen
    weight is the smallest whose mean excess over the best, paired by block, is at most one standard error (sd of
    the paired differences / sqrt(number of blocks)). Training quantities only: nothing is centred on validation.
    Returns ``(lam, report)``."""
    C0_tr = 0.5 * (np.asarray(C0_tr, np.float64) + np.asarray(C0_tr, np.float64).T)
    C_tr = 0.5 * (np.asarray(C_tr, np.float64) + np.asarray(C_tr, np.float64).T)
    L0 = np.linalg.cholesky(C0_tr)
    Bw = np.linalg.solve(L0, np.linalg.solve(L0, C_tr).T).T
    Bw = 0.5 * (Bw + Bw.T)
    b, Q = np.linalg.eigh(Bw)
    if b.min() < -1e-8 * max(1.0, b.max()):
        raise ValueError(f"select_weight: whitened sample covariance has a negative eigenvalue ({b.min():.3g})")
    b = np.maximum(b, 0.0)
    u2 = []                                                          # per block: the mean of u_i^2 over its states
    for Yb in Y_blocks:
        U = Q.T @ np.linalg.solve(L0, (np.asarray(Yb, np.float64) - np.asarray(ybar_tr, np.float64)).T)
        u2.append(np.mean(U ** 2, axis=1))
    u2 = np.array(u2)                                                # (n_blocks, k)
    lams, S = [], []
    for j in range(int(n_grid) + 1):
        lam = j / int(n_grid)
        if lam >= 1.0 and not rank_ok:
            continue
        s = 1.0 + lam * (b - 1.0)
        if np.any(s <= 0):
            continue
        S.append(0.5 * (np.sum(np.log(s)) + u2 @ (1.0 / s - 1.0)))  # per block
        lams.append(lam)
    S = np.array(S)                                                  # (n_lam, n_blocks)
    mean = S.mean(axis=1)
    j_best = int(np.argmin(mean))                                    # ties: the smaller weight (first)
    diff = S - S[j_best][None, :]
    nb = S.shape[1]
    se = diff.std(axis=1, ddof=1) / math.sqrt(nb) if nb > 1 else np.full(len(lams), np.inf)
    ok = np.flatnonzero(diff.mean(axis=1) <= se + 1e-15)
    j_sel = int(ok.min()) if len(ok) else j_best
    return lams[j_sel], {"grid": lams, "block_scores": S, "mean_score": mean, "best": lams[j_best],
                         "excess": diff.mean(axis=1), "se": se, "whitened_eigenvalues": b, "n_blocks": nb}
