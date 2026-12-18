"""Why are the frozen cold steps unstable in some states? Local leapfrog stability of the recorded cold states under each
run's frozen cold metric (one pasteable printout; GPU, minutes).

    python stiffness_check.py                  # runs A, B, s0/seed2; 64 cold states each (the replay's states)

For theta = c + A z (each run's exact frozen cold metric, rebuilt from its stored moments), the largest ALGEBRAIC
eigenvalue lambda_max of H_z = A^T H_theta A (H the Hessian of the negative log density at beta = 1), by Lanczos with
full reorthogonalisation from Hessian-vector products (``--lanczos`` iterations, default 40, a diagnostic setting;
the residual is printed as a convergence check), and eps_crit = 2 / sqrt(lambda_max): the leapfrog stability limit
for a quadratic potential, a local diagnostic otherwise (Neal 2011 § 4.2). P_unstable(theta) = sum_j p_j 1[eps_j >
eps_crit(theta)] over a kernel's frozen step distribution (probability-weighted). Sections (review 2026-12-18):
  1. every run's states under every run's metric (and that run's steps): median lambda_max, eps_crit, P_unstable;
  2. own metric: per state, the replay's drawn eps (same draws as cascade_replay.py) predicted unstable or not,
     against the trajectory's observed outcome (runaway = capped or energy error above the divergence threshold);
  3. failed trajectories: eps sqrt(lambda_max) at the start, at the last step with |energy error| <= 1 nat and at the
     first step beyond it (1 nat: where the acceptance probability starts to fall, e^-1);
  4. where the stiffest direction sits: per field, the share of A v (v the top Ritz vector) in units of each
     coordinate's posterior sd (the run's cold chain); participation ratio; the top coordinates with their distance
     to the nearest bound in posterior sd.
Readings fixed before looking:
  - one metric (with its steps) stable on every run's states while the others are not -> metric construction or
    calibration;
  - one run's states stiff under every metric -> intrinsic state-dependent geometry;
  - similar lambda_max for every metric on the same states -> the metric is not the difference; the step
    selection is the leading suspect (compare the step distributions);
  - each metric stable only on its own states -> strongly heterogeneous geometry across regions;
  - runaways predicted by the start state's eps_crit -> local stability explains them; runaways stable at the start
    (eps sqrt(lambda) < 2) but beyond 2 at the onset -> trajectories enter stiffer regions (path dependence);
  - the stiffest direction concentrated on one field near a bound (small participation ratio) -> localised physical
    stiffness (next: separate likelihood, prior and emulator-derivative curvature); spread -> collective geometry.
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
    p.add_argument("--runs", nargs="+", default=["A", "B", "s0/seed2"], choices=list(RUNS))
    p.add_argument("--n-states", type=int, default=64)
    p.add_argument("--lanczos", type=int, default=40)
    p.add_argument("--obs-cap", type=int, default=2000)
    p.add_argument("--chunk", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def make_lanczos(jax, jnp, pk, space, ops, c, beta, m):
    """(z, key) -> (lambda_max, lambda_min, top Ritz vector in z, residual) of the Hessian of -log density in z."""
    lo, hi, lo_w, hi_w = space["lo"], space["hi"], space["lo_w"], space["hi_w"]
    V, log_q = space["V"], space["log_q"]

    def U(z):
        th = jnp.clip(pk.to_theta(space, jnp.clip(c + ops["apply"](z), lo_w, hi_w)), lo, hi)
        return -(log_q(th) + beta * V(th))

    gU = jax.grad(U)

    def one(z, key):
        d = z.shape[0]
        hvp = lambda v: jax.jvp(gU, (z,), (v,))[1]
        v0 = jax.random.normal(key, (d,), z.dtype)
        v0 = v0 / jnp.linalg.norm(v0)
        Q = jnp.zeros((m + 1, d), z.dtype).at[0].set(v0)

        def body(j, carry):
            Q, al, be = carry
            w = hvp(Q[j])
            a = w @ Q[j]
            mask = (jnp.arange(m + 1) <= j).astype(z.dtype)[:, None]
            Qm = Q * mask
            w = w - Qm.T @ (Qm @ w)                                   # full reorthogonalisation (twice)
            w = w - Qm.T @ (Qm @ w)
            b = jnp.linalg.norm(w)
            Q = Q.at[j + 1].set(w / jnp.maximum(b, jnp.asarray(1e-30, z.dtype)))
            return Q, al.at[j].set(a), be.at[j].set(b)

        Q, al, be = jax.lax.fori_loop(0, m, body, (Q, jnp.zeros(m, z.dtype), jnp.zeros(m, z.dtype)))
        T = jnp.diag(al) + jnp.diag(be[:-1], 1) + jnp.diag(be[:-1], -1)
        ev, evec = jnp.linalg.eigh(T)
        ritz = Q[:m].T @ evec[:, -1]
        return ev[-1], ev[0], ritz, jnp.abs(be[m - 1] * evec[m - 1, -1])

    return jax.jit(jax.vmap(one))


def batched(fn, arrays, chunk):
    out = None
    n = len(arrays[0])
    for i in range(0, n, chunk):
        sl = [x[i:i + chunk] for x in arrays]
        pad = chunk - len(sl[0])
        if pad:
            sl = [np.concatenate([x, np.repeat(x[-1:], pad, 0)]) for x in sl]
        r = [np.asarray(v)[:chunk - pad] for v in fn(*sl)]
        out = r if out is None else [np.concatenate([o, v]) for o, v in zip(out, r)]
    return out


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
    from cascade_replay import RUNS, make_integrator, run_batched

    dtype = float_dtype()
    prepared = load_result(str(HERE / "fitting"), 1)
    model = prepared.model
    labels = np.array(model.layout.labels())
    field = np.array([lab.split("[")[0] for lab in labels])
    fields = list(dict.fromkeys(field))
    targets, K = {}, {}
    for name in a.runs:
        path, wd, start = RUNS[name]
        if not (HERE / path).exists():
            print(f"{name}: missing {path}")
            continue
        key = (wd, start)
        if key not in targets:
            init = load_result(str(HERE / wd), 3)
            ref = init.best_start if start is None else np.asarray(init.starts, float)[start]
            model.set_parameters(np.asarray(ref, float))
            targets[key] = sm.scene_target(prepared.observations, model, model.components, model.spatial_priors,
                                           preconditioners="identity", slices=False)
        space = sm._space(targets[key], False)
        st = nr.load_checkpoint(str(HERE / path))
        s = dataclasses.replace(nr._run_settings(st), resident=False)
        k = len(st["betas"]) - 1
        slot = int(st["slot_of"][k])
        met = nr._Metrics(space, s, st["betas"], np.array([int(st["slot_rung"][slot])]), [st["sources"][slot]],
                          verbose=False)
        M = {kk: jnp.asarray(v, dtype) for kk, v in met.per[0].items()}
        c = jnp.asarray(met.cs[0], dtype)
        ops = make_structured_ops(space["metric_parts"]["structure"], s.kind, int(s.patch))(M)
        dist = st["dist"][k]
        pd, ed, Ld = (np.asarray(dist[x], float) for x in ("p", "eps", "L"))
        pd = pd / pd.sum()
        X = np.asarray(np.stack(st["prod"]["cold"]), np.float64)
        rng = np.random.default_rng([a.seed, list(RUNS).index(name)])          # the replay's draws, in its order
        idx = np.linspace(0, len(X) - 1, a.n_states).round().astype(int)
        pick = rng.choice(len(pd), size=a.n_states, p=pd)
        to_z = jax.jit(jax.vmap(lambda th, ops=ops, c=c: ops["solve"](pk.to_w(space, th) - c)))
        Z0 = np.asarray(to_z(jnp.asarray(X[idx], dtype)), np.float64)
        P0 = rng.standard_normal(Z0.shape)
        K[name] = dict(space=space, ops=ops, c=c, beta=float(st["betas"][k]), pd=pd, ed=ed, Ld=Ld, X=X, idx=idx,
                       pick=pick, Z0=Z0, P0=P0, sd=X.std(axis=0, ddof=1),
                       cap=int(s.max_collisions) if s.max_collisions is not None else np.inf,
                       thr=float(s.divergence_threshold), lan=make_lanczos(jax, jnp, pk, space, ops, c,
                                                                           float(st["betas"][k]), a.lanczos))
    names = list(K)
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(a.seed), a.n_states))

    def wq(x, w, q):
        o = np.argsort(x)
        return np.interp(q, np.cumsum(w[o]), x[o])

    print(f"dtype {np.dtype(dtype).name}; Lanczos {a.lanczos} iterations; {a.n_states} cold states per run")
    print("frozen cold step distributions (probability-weighted eps 50 / 90 / 99%; mass on eps > 0.03):")
    for n_ in names:
        r = K[n_]
        print(f"  {n_:9s} " + " / ".join(f"{wq(r['ed'], r['pd'], q):.4f}" for q in (0.5, 0.9, 0.99))
              + f"; {r['pd'][r['ed'] > 0.03].sum():.3f}")

    print("\n=== 1. states (rows) under each run's metric and steps (columns): median lambda_max, median / 10% eps_crit, "
          "mean P_unstable")
    res = {}
    for sname in names:
        row = []
        for mname in names:
            m = K[mname]
            th = jnp.asarray(K[sname]["X"][K[sname]["idx"]], dtype)
            Z = np.asarray(jax.jit(jax.vmap(lambda t: m["ops"]["solve"](pk.to_w(m["space"], t) - m["c"])))(th))
            lmax, lmin, ritz, resid = batched(m["lan"], [Z.astype(np.dtype(dtype)), keys], a.chunk)
            ec = np.where(lmax > 0, 2.0 / np.sqrt(np.maximum(lmax, 1e-300)), np.inf)
            pu = np.array([m["pd"][m["ed"] > e].sum() for e in ec])
            res[(sname, mname)] = dict(lmax=lmax, lmin=lmin, ritz=ritz, resid=resid, ec=ec, pu=pu)
            row.append(f"{np.median(lmax):9.3g} {np.median(ec):7.4f}/{np.percentile(ec, 10):7.4f} {pu.mean():5.2f}")
        print(f"  states {sname:9s} | " + " | ".join(f"metric {mn}: {cell}" for mn, cell in zip(names, row)))
    for n_ in names:
        r = res[(n_, n_)]
        print(f"  {n_}: own metric lambda_min median {np.median(r['lmin']):.3g}; Lanczos residual / lambda_max median "
              f"{np.median(r['resid'] / np.abs(r['lmax'])):.2g}, max {np.max(r['resid'] / np.abs(r['lmax'])):.2g}")

    print("\n=== 2-3. own metric: the replay's drawn eps vs eps_crit at the start, against the observed outcome; "
          "curvature along failed trajectories")
    for n_ in names:
        r, o = K[n_], res[(n_, n_)]
        eps0, L0 = r["ed"][r["pick"]], r["Ld"][r["pick"]].astype(int)
        fn = make_integrator(jax, jnp, pk, r["space"], r["ops"], r["c"], r["beta"], a.obs_cap, int(r["Ld"].max()),
                             record_path=True)
        fw = run_batched(fn, jnp, [r["Z0"], r["P0"], eps0, L0], a.chunk, dtype)
        n = fw["n"]
        nmax = np.where(n >= 0, n, 0).max(axis=1)
        emax = np.nanmax(np.where(n >= 0, fw["e"], -np.inf), axis=1)
        runaway = (nmax > r["cap"]) | fw["stopped"] | (emax > r["thr"])
        pred = eps0 > o["ec"]
        print(f"  {n_}: predicted unstable / observed runaway: both {np.sum(pred & runaway)}, predicted only "
              f"{np.sum(pred & ~runaway)}, observed only {np.sum(~pred & runaway)}, neither {np.sum(~pred & ~runaway)}")
        fail = np.where(runaway)[0]
        if not len(fail):
            continue
        pts, which = [], []
        for j in fail:
            ae = np.abs(fw["e"][j])
            beyond = np.where(np.isfinite(ae) & (ae > 1.0))[0]
            t_last = int(np.where(n[j] >= 0)[0][-1])                  # the last recorded step (stops at the obs cap)
            t_on = min(int(beyond[0]) if len(beyond) else int(L0[j]) - 1, t_last)
            z_h = r["Z0"][j] if t_on == 0 else fw["zpath"][j, t_on - 1]
            pts += [r["Z0"][j], z_h, fw["zpath"][j, t_on]]
            which.append(t_on)
        P = np.nan_to_num(np.asarray(pts), nan=0.0).astype(np.dtype(dtype))
        kk = np.asarray(jax.random.split(jax.random.PRNGKey(a.seed + 1), len(P)))
        lm, _, _, _ = batched(r["lan"], [P, kk], a.chunk)
        lm = lm.reshape(-1, 3)
        q = eps0[fail][:, None] * np.sqrt(np.maximum(lm, 0.0))
        print(f"    {len(fail)} failed: eps sqrt(lambda_max) at start / last healthy step / onset: median "
              f"{np.median(q[:, 0]):.2f} / {np.median(q[:, 1]):.2f} / {np.median(q[:, 2]):.2f}; start < 2 in "
              f"{np.mean(q[:, 0] < 2):.0%}, onset > 2 in {np.mean(q[:, 2] > 2):.0%}; onset step median "
              f"{np.median(which):.0f} of L median {np.median(L0[fail]):.0f}")
        for j in range(min(6, len(fail))):
            print(f"      traj {fail[j]:2d}: eps {eps0[fail[j]]:.4f}, L {L0[fail[j]]}, onset step {which[j]}, "
                  f"eps sqrt(lambda) {q[j, 0]:.2f} -> {q[j, 1]:.2f} -> {q[j, 2]:.2f}")

    print("\n=== 4. the stiffest direction (own metric): share per field of A v in posterior-sd units; participation "
          "ratio; top coordinates (value, distance to the nearest bound in sd)")
    for n_ in names:
        r, o = K[n_], res[(n_, n_)]
        lo, hi = np.asarray(r["space"]["lo"], float), np.asarray(r["space"]["hi"], float)
        Av = np.asarray(jax.vmap(r["ops"]["apply"])(jnp.asarray(o["ritz"], dtype)), np.float64)
        u = Av / np.where(r["sd"] > 0, r["sd"], 1.0)
        u2 = u ** 2 / np.sum(u ** 2, axis=1, keepdims=True)
        shares = {f: u2[:, field == f].sum(axis=1) for f in fields}
        pr = 1.0 / np.sum(u2 ** 2, axis=1)
        order = np.argsort(o["lmax"])[::-1]
        print(f"  {n_}: all states, median share: " + ", ".join(f"{f} {np.median(shares[f]):.2f}" for f in fields)
              + f"; participation ratio median {np.median(pr):.1f}")
        top8 = order[:8]
        print(f"    8 stiffest states (lambda_max {np.min(o['lmax'][top8]):.3g}-{np.max(o['lmax'][top8]):.3g}): share "
              + ", ".join(f"{f} {np.median(shares[f][top8]):.2f}" for f in fields)
              + f"; participation ratio median {np.median(pr[top8]):.1f}")
        for j in top8[:4]:
            th = r["X"][r["idx"][j]]
            top = np.argsort(u2[j])[::-1][:3]
            desc = "; ".join(f"{labels[i]} = {th[i]:.3g} ({min(th[i] - lo[i], hi[i] - th[i]) / max(r['sd'][i], 1e-30):.1f} sd "
                             f"from a bound, share {u2[j, i]:.2f})" for i in top)
            print(f"      state {j:2d} (lambda_max {o['lmax'][j]:.3g}, eps_crit {o['ec'][j]:.4f}): {desc}")


if __name__ == "__main__":
    main()
