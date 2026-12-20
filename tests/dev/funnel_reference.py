"""The bounded Gaussian funnel of todo/stiffness_remedy_design.md § 5.1, numpy only (no JAX): its specification,
exact independent reference draws and the log density. Used by ``nrpt_targets.funnel_target`` (the NRPT target),
the dynesty validation and the scoring; testable without a GPU.

Target on theta = (s, x), x an n x n field in the box [-B, B]^(n^2), s uniform on [0, 1]:
    p(s, x) ∝ det(P(s))^(1/2) exp(-x^T P(s) x / 2) 1[x in box],   P(s) = Q + w(s) I,   w(s) = w0 exp(kappa s),
Q = q x (the four-neighbour graph Laplacian). Without the box, s is uniform and x | s ~ N(0, P(s)^-1) (the determinant
makes the marginal of s flat, so the stiff end is occupied); the box is wide, and its truncation is measured by the
reference sampler's rejection rate. NRPT decomposition (design): log q = -x^T Q x / 2 on the box (s uniform), V =
(log det P(s) - w(s) x^T x) / 2.

Draft values (design § 7, user to confirm): n 8, q 0.25 (neighbour-difference sd 2), w0 1, kappa log(1e3) (w x1e3 over
s's box), B 10. Then the largest eigenvalue of P runs from ~3 to ~1e3 (Q's largest eigenvalue is 8 q = 2): about the
x340 spread measured on mock galaxy v2.
"""
import numpy as np


def laplacian(n):
    """The four-neighbour graph Laplacian of an n x n grid (C order), dense (n^2, n^2)."""
    N = n * n
    Lp = np.zeros((N, N))
    for iy in range(n):
        for ix in range(n):
            i = iy * n + ix
            for dy, dx in ((1, 0), (0, 1)):
                jy, jx = iy + dy, ix + dx
                if jy < n and jx < n:
                    j = jy * n + jx
                    Lp[i, i] += 1
                    Lp[j, j] += 1
                    Lp[i, j] -= 1
                    Lp[j, i] -= 1
    return Lp


def funnel_spec(n=8, q=0.25, w0=1.0, kappa=np.log(1e3), B=10.0):
    """Everything the target, the reference and the scoring need."""
    Q = q * laplacian(n)
    lam, U = np.linalg.eigh(Q)
    lam = np.clip(lam, 0.0, None)                              # the constant mode: exactly 0 up to rounding
    return {"n": int(n), "q": float(q), "w0": float(w0), "kappa": float(kappa), "B": float(B), "Q": Q,
            "lam": lam, "U": U, "d": 1 + n * n,
            "lo": np.concatenate([[0.0], np.full(n * n, -B)]), "hi": np.concatenate([[1.0], np.full(n * n, B)])}


def w_of(spec, s):
    return spec["w0"] * np.exp(spec["kappa"] * np.asarray(s, float))


def log_density(spec, theta):
    """log p(s, x) up to a constant (-inf outside the box), for states (m, d) or (d,)."""
    th = np.atleast_2d(np.asarray(theta, float))
    s, x = th[:, 0], th[:, 1:]
    w = w_of(spec, s)
    inside = np.all((th >= spec["lo"]) & (th <= spec["hi"]), axis=1)
    logdet = np.sum(np.log(spec["lam"][None, :] + w[:, None]), axis=1)
    quad = np.einsum("mi,ij,mj->m", x, spec["Q"], x) + w * np.sum(x * x, axis=1)
    out = 0.5 * logdet - 0.5 * quad
    return np.where(inside, out, -np.inf)


def reference_draws(spec, rng, m, max_batches=10_000):
    """Exact independent draws of the bounded target: s ~ U(0, 1), x | s ~ N(0, P(s)^-1) in Q's eigenbasis, the pair
    rejected (s redrawn too) when x leaves the box. Returns (draws (m, d), acceptance fraction)."""
    n2 = spec["n"] ** 2
    out, tried = [], 0
    for _ in range(max_batches):
        k = max(2 * (m - sum(len(o) for o in out)), 64)
        s = rng.uniform(0.0, 1.0, k)
        w = w_of(spec, s)
        z = rng.standard_normal((k, n2)) / np.sqrt(spec["lam"][None, :] + w[:, None])
        x = z @ spec["U"].T
        ok = np.all(np.abs(x) <= spec["B"], axis=1)
        tried += k
        out.append(np.column_stack([s[ok], x[ok]]))
        if sum(len(o) for o in out) >= m:
            break
    D = np.concatenate(out)[:m]
    return D, len(np.concatenate(out)) / tried


def prior_draws(spec, rng, m, max_batches=10_000):
    """Exact draws of q (beta = 0): s ~ U(0, 1); x from the box-truncated intrinsic continuity prior
    exp(-x^T Q x / 2) 1[box]: x = mu 1 + y with y ~ N(0, Q^+) (the constant mode removed) and mu ~ U(-B, B) (the
    prior is flat along the constant mode, and any x in the box has its mean in [-B, B]), rejected outside the box."""
    n2 = spec["n"] ** 2
    lam, U = spec["lam"], spec["U"]
    keep = lam > 1e-12 * lam.max()
    out = []
    for _ in range(max_batches):
        k = max(2 * (m - sum(len(o) for o in out)), 64)
        y = (rng.standard_normal((k, int(keep.sum()))) / np.sqrt(lam[keep])[None, :]) @ U[:, keep].T
        x = y + rng.uniform(-spec["B"], spec["B"], (k, 1))
        ok = np.all(np.abs(x) <= spec["B"], axis=1)
        out.append(np.column_stack([rng.uniform(0.0, 1.0, int(ok.sum())), x[ok]]))
        if sum(len(o) for o in out) >= m:
            break
    return np.concatenate(out)[:m]


def analytic_unbounded(spec, s_grid=None):
    """Cross-checks without the box: s uniform on [0, 1]; E[x] = 0; Var(x_i) = mean over s of (P(s)^-1)_ii."""
    s_grid = np.linspace(0.0, 1.0, 2001) if s_grid is None else np.asarray(s_grid, float)
    U, lam = spec["U"], spec["lam"]
    var = np.mean([(U ** 2) @ (1.0 / (lam + w_of(spec, s))) for s in s_grid], axis=0)
    return {"s_mean": 0.5, "s_sd": np.sqrt(1.0 / 12.0), "x_var": var}


def summaries(spec, theta):
    """The scoring summaries of states (m, d): s, w(s) in log10, the map mean, the map's largest-scale (lowest
    non-constant) DCT-like mode (projection on Q's first non-constant eigenvector), one corner and one centre pixel."""
    th = np.atleast_2d(np.asarray(theta, float))
    n = spec["n"]
    x = th[:, 1:]
    v1 = spec["U"][:, 1]
    c = (n // 2) * n + n // 2
    return {"s": th[:, 0], "log10 w": np.log10(w_of(spec, th[:, 0])), "map mean": x.mean(axis=1),
            "broad mode": x @ v1, "pixel corner": x[:, 0], "pixel centre": x[:, c]}
