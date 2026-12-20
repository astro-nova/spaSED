"""Does the galaxy-wide tau control the stiffness of the mock galaxy's cold posterior? (one pasteable printout; GPU,
minutes)

    python tau_check.py                         # all six runs' recorded cold states, 64 each

All curvature in ONE common metric (arm A's frozen cold metric, rebuilt from its stored moments), so differences come
from the states, not from the runs' metrics. lambda_max by Lanczos (largest algebraic eigenvalue; 40 iterations,
residual printed) of
  - the full Hessian of the negative log density (as stiffness_check.py), and
  - the Gauss-Newton curvature A^T (J^T W J + Q) A (J the Jacobian of the noise-weighted predictions, Q the exact
    continuity-prior curvature): it does not depend on the residuals, so it stays meaningful at states moved off the
    posterior (the scans below), where the full Hessian picks up residual terms.
Sections:
  1. recorded states of every run: Spearman correlation of log lambda_max with tau, logzsol and the mean tage, dust2,
     logmass and tage / tau; a least-squares fit of log lambda_max on the standardised summaries; lambda_max in tau
     bins; full vs Gauss-Newton agreement;
  2. scans at fixed maps (Gauss-Newton, common metric) for each of A, B and s0/seed2's median-tau state: tau over its
     prior box (geometric grid), logzsol over its box (control), and a common scale factor on the tage map (tests
     whether the SFH shape tage / tau is what matters).
Readings fixed before looking:
  - log lambda_max strongly and monotonically tied to tau in the recorded states, the tau scan rising steeply at short
    tau and the logzsol scan flat -> the shared tau controls the stiffness: a step conditioned on the shared values
    (fixed L, Gibbs split) targets it;
  - lambda_max following tage / tau (the tage-scale scan acting like the inverse tau scan) -> the SFH shape per pixel
    controls it; tau alone does not set the scale for every pixel, so a conditional step on tau is incomplete and a
    locally adaptive step is the general remedy;
  - no summary predicting lambda_max -> generic heterogeneity (locally adaptive steps).
The truth is not used.
"""
import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def parse():
    from cascade_replay import RUNS
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=list(RUNS), choices=list(RUNS))
    p.add_argument("--n-states", type=int, default=64)
    p.add_argument("--lanczos", type=int, default=40)
    p.add_argument("--n-grid", type=int, default=13)
    p.add_argument("--chunk", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def make_lanczos(jax, jnp, hvp, m):
    """vmapped (z, key) -> (lambda_max, residual) for the symmetric operator v -> hvp(z, v)."""
    def one(z, key):
        d = z.shape[0]
        v0 = jax.random.normal(key, (d,), z.dtype)
        Q = jnp.zeros((m + 1, d), z.dtype).at[0].set(v0 / jnp.linalg.norm(v0))

        def body(j, carry):
            Q, al, be = carry
            w = hvp(z, Q[j])
            a = w @ Q[j]
            mask = (jnp.arange(m + 1) <= j).astype(z.dtype)[:, None]
            Qm = Q * mask
            w = w - Qm.T @ (Qm @ w)
            w = w - Qm.T @ (Qm @ w)
            b = jnp.linalg.norm(w)
            return Q.at[j + 1].set(w / jnp.maximum(b, jnp.asarray(1e-30, z.dtype))), al.at[j].set(a), be.at[j].set(b)

        Q, al, be = jax.lax.fori_loop(0, m, body, (Q, jnp.zeros(m, z.dtype), jnp.zeros(m, z.dtype)))
        ev, evec = jnp.linalg.eigh(jnp.diag(al) + jnp.diag(be[:-1], 1) + jnp.diag(be[:-1], -1))
        return ev[-1], jnp.abs(be[m - 1] * evec[m - 1, -1])
    return jax.jit(jax.vmap(one))


def spearman(x, y):
    from scipy.stats import spearmanr
    ok = np.isfinite(x) & np.isfinite(y)
    return float(spearmanr(x[ok], y[ok])[0]) if ok.sum() > 3 else np.nan


def main():
    a = parse()
    import jax
    import jax.numpy as jnp
    from spased.fitting import load_result
    from spased.dev import smc_mutation as sm
    from spased.dev import nrpt_physical as nr
    from spased.dev import physical_kernel as pk
    from spased.dev.scalable_metric import make_structured_ops
    from spased.utils.jax_dtype import float_dtype
    from cascade_replay import RUNS
    from stiffness_check import batched

    dtype = float_dtype()
    prepared = load_result(str(HERE / "fitting"), 1)
    model = prepared.model
    lay = model.layout
    init = load_result(str(HERE / "fitting"), 3)
    model.set_parameters(np.asarray(init.best_start, float))
    target = sm.scene_target(prepared.observations, model, model.components, model.spatial_priors,
                             preconditioners="identity", slices=False)
    space = sm._space(target, False)
    stA = nr.load_checkpoint(str(HERE / RUNS["A"][0]))                       # the common metric: A's cold slot
    sA = dataclasses.replace(nr._run_settings(stA), resident=False)
    kA = len(stA["betas"]) - 1
    slot = int(stA["slot_of"][kA])
    met = nr._Metrics(space, sA, stA["betas"], np.array([int(stA["slot_rung"][slot])]), [stA["sources"][slot]],
                      verbose=False)
    M = {kk: jnp.asarray(v, dtype) for kk, v in met.per[0].items()}
    c = jnp.asarray(met.cs[0], dtype)
    ops = make_structured_ops(space["metric_parts"]["structure"], sA.kind, int(sA.patch))(M)
    beta = 1.0
    lo, hi = jnp.asarray(space["lo"]), jnp.asarray(space["hi"])
    lo_w, hi_w = space["lo_w"], space["hi_w"]
    log_q, V = space["log_q"], space["V"]
    wp = space["metric_parts"]["weighted_predictions"]

    def theta_of(z):
        return jnp.clip(pk.to_theta(space, jnp.clip(c + ops["apply"](z), lo_w, hi_w)), lo, hi)

    U = lambda z: -(log_q(theta_of(z)) + beta * V(theta_of(z)))
    gU = jax.grad(U)
    gq = jax.grad(lambda th: -log_q(th))

    def hvp_full(z, v):
        return jax.jvp(gU, (z,), (v,))[1]

    def hvp_gn(z, v):
        th = theta_of(z)
        u = ops["apply"](v)
        _, Ju = jax.jvp(wp, (th,), (u,))
        _, back = jax.vjp(wp, th)
        Gu = back(Ju)[0]
        Qu = jax.jvp(gq, (th,), (u,))[1]
        return ops["apply_T"](beta * Gu + Qu)

    lan_full = make_lanczos(jax, jnp, hvp_full, a.lanczos)
    lan_gn = make_lanczos(jax, jnp, hvp_gn, a.lanczos)
    to_z = jax.jit(jax.vmap(lambda th: ops["solve"](pk.to_w(space, th) - c)))

    def lam(thetas, which):
        Z = np.asarray(to_z(jnp.asarray(thetas, dtype)))
        keys = np.asarray(jax.random.split(jax.random.PRNGKey(a.seed), len(Z)))
        lm, res = batched(lan_full if which == "full" else lan_gn, [Z, keys], a.chunk)
        return lm, res

    def summaries(T):
        out = {k: [] for k in ("tau", "logzsol", "tage mean", "dust2 mean", "logmass mean", "tage/tau mean")}
        for th in T:
            f = lay.unpack(th, xp=np)
            tau = float(np.ravel(f["tau"])[0])
            out["tau"].append(tau)
            out["logzsol"].append(float(np.ravel(f["logzsol"])[0]))
            out["tage mean"].append(float(np.mean(f["tage"])))
            out["dust2 mean"].append(float(np.mean(f["dust2"])))
            out["logmass mean"].append(float(np.mean(f["logmass"])))
            out["tage/tau mean"].append(float(np.mean(np.asarray(f["tage"]) / tau)))
        return {k: np.asarray(v) for k, v in out.items()}

    # 1. recorded states
    T_all, run_of = [], []
    for name in a.runs:
        path = HERE / RUNS[name][0]
        if not path.exists():
            print(f"{name}: missing {path}")
            continue
        X = np.asarray(np.stack(nr.load_checkpoint(str(path))["prod"]["cold"]), np.float64)
        idx = np.linspace(0, len(X) - 1, a.n_states).round().astype(int)
        T_all.append(X[idx])
        run_of += [name] * len(idx)
    T_all = np.concatenate(T_all)
    run_of = np.asarray(run_of)
    lf, rf = lam(T_all, "full")
    lg, rg = lam(T_all, "gn")
    S = summaries(T_all)
    print(f"dtype {np.dtype(dtype).name}; common metric: arm A's cold slot; Lanczos {a.lanczos}; {len(T_all)} states "
          f"from {list(dict.fromkeys(run_of))}")
    print(f"Lanczos residual / lambda_max median: full {np.median(rf / np.abs(lf)):.2g}, GN {np.median(rg / np.abs(lg)):.2g}; "
          f"full vs GN: Spearman {spearman(np.log(np.abs(lf)), np.log(np.abs(lg))):.2f}, median ratio full / GN "
          f"{np.median(lf / lg):.2f}")
    ll = np.log10(np.maximum(lf, 1e-30))
    print("\n=== 1. recorded states: Spearman correlation of log10 lambda_max (full) with each summary, pooled and per run")
    names = list(S)
    print(f"  {'':12s} " + " ".join(f"{n:>13s}" for n in names))
    print(f"  {'pooled':12s} " + " ".join(f"{spearman(ll, S[n]):13.2f}" for n in names))
    for r in dict.fromkeys(run_of):
        m = run_of == r
        print(f"  {r:12s} " + " ".join(f"{spearman(ll[m], S[n][m]):13.2f}" for n in names)
              + f"   (lambda_max median {np.median(lf[m]):.3g}, tau median {np.median(S['tau'][m]):.2f})")
    Xs = np.column_stack([np.log(S["tau"]), S["logzsol"], S["tage mean"], S["dust2 mean"], S["logmass mean"]])
    Xs = (Xs - Xs.mean(0)) / np.where(Xs.std(0) > 0, Xs.std(0), 1.0)
    D = np.column_stack([np.ones(len(Xs)), Xs])
    coef, *_ = np.linalg.lstsq(D, ll, rcond=None)
    r2 = 1 - np.sum((ll - D @ coef) ** 2) / np.sum((ll - ll.mean()) ** 2)
    print(f"  least squares of log10 lambda_max on standardised [log tau, logzsol, tage mean, dust2 mean, logmass mean]: "
          f"coefficients {np.round(coef[1:], 2).tolist()} (dex per sd), R^2 {r2:.2f}; on log tau alone R^2 "
          f"{np.corrcoef(np.log(S['tau']), ll)[0, 1] ** 2:.2f}, slope d log10 lambda / d log10 tau "
          f"{np.polyfit(np.log10(S['tau']), ll, 1)[0]:.2f}")
    edges = np.quantile(S["tau"], np.linspace(0, 1, 7))
    print("  tau bins (pooled): " + "; ".join(
        f"{edges[i]:.2f}-{edges[i + 1]:.2f}: full {np.median(lf[(S['tau'] >= edges[i]) & (S['tau'] <= edges[i + 1])]):.3g}, "
        f"GN {np.median(lg[(S['tau'] >= edges[i]) & (S['tau'] <= edges[i + 1])]):.3g}" for i in range(6)))

    # 2. scans at fixed maps (Gauss-Newton)
    print(f"\n=== 2. scans at fixed maps (Gauss-Newton lambda_max, common metric); state = the run's median-tau state")
    b_lo, b_hi = (np.asarray(x, float) for x in lay.bounds())
    labels = np.array(lay.labels())
    i_tau = int(np.where(labels == "tau")[0][0])
    i_z = int(np.where(labels == "logzsol")[0][0])
    i_tage = np.where(np.char.startswith(labels, "tage["))[0]
    span = lambda i: (b_lo[i] + 1e-3 * (b_hi[i] - b_lo[i]), b_hi[i] - 1e-3 * (b_hi[i] - b_lo[i]))
    t_grid = np.geomspace(*span(i_tau), a.n_grid)
    z_grid = np.linspace(*span(i_z), 9)
    s_grid = np.geomspace(0.25, 2.0, 9)
    for r in ("A", "B", "s0/seed2"):
        m = run_of == r
        if not m.any():
            continue
        j = np.where(m)[0][np.argsort(S["tau"][m])[m.sum() // 2]]
        th0 = T_all[j]
        rows = []
        for lab_, i_, grid in (("tau", i_tau, t_grid), ("logzsol", i_z, z_grid)):
            T = np.repeat(th0[None], len(grid), 0)
            T[:, i_] = grid
            lmg, _ = lam(T, "gn")
            rows.append((lab_, grid, lmg))
        T = np.repeat(th0[None], len(s_grid), 0)
        lo_t, hi_t = span(i_tage)                                   # per-pixel box (arrays over the tage entries)
        T[:, i_tage] = np.clip(th0[i_tage][None] * s_grid[:, None], lo_t, hi_t)
        lms, _ = lam(T, "gn")
        rows.append(("tage x", s_grid, lms))
        print(f"  {r}: state tau {th0[i_tau]:.2f}, logzsol {th0[i_z]:.2f}, tage mean {th0[i_tage].mean():.2f}")
        for lab_, grid, lmg in rows:
            print(f"    {lab_:8s} " + "  ".join(f"{g:.3g}:{v:.3g}" for g, v in zip(grid, lmg)))
        g, v = rows[0][1], rows[0][2]
        short = g <= np.median(g)
        print(f"    tau scan slope d log10 lambda / d log10 tau at short tau: "
              f"{np.polyfit(np.log10(g[short]), np.log10(np.maximum(v[short], 1e-30)), 1)[0]:.2f}; max / min over the "
              f"box: tau {v.max() / v.min():.3g}, logzsol {rows[1][2].max() / rows[1][2].min():.3g}, "
              f"tage scale {rows[2][2].max() / rows[2][2].min():.3g}")


if __name__ == "__main__":
    main()
