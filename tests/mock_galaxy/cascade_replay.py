"""Are the cold-rung collision cascades geometric trapping or numerical instability? A bounded replay with each run's
own frozen cold metric (one pasteable printout; GPU, minutes).

    python cascade_replay.py                         # runs A, B, s0/seed2; 64 cold states each
    python cascade_replay.py --x64                   # the same in float64 (forward-reverse accuracy)

Statistical replay, not a bitwise one (the device is not bitwise reproducible and filled sweeps hold several
transitions): from cold states recorded in production (evenly spaced), fresh momenta and (eps, L) drawn from the frozen
step distribution of the cold rung, integrated with the run's exact frozen metric (rebuilt from the stored float64
moments, as a resume does) by an instrumented copy of the production kernel's leapfrog and reflective drift. Recorded
per leapfrog step: energy error, momentum norm, collisions in the drift; for each trajectory's worst drift the
sequence of walls hit. Each trajectory is integrated at (eps, L), (eps/2, 2L) and (eps/4, 4L) (same eps L), then
reversed (momentum flipped) to measure the forward-reverse error in z (metric widths).

Cascades are followed up to ``--obs-cap`` collisions per drift (default 2000, the temporary cap of the 2026-11-17
float64 cascade replay; a diagnostic bound, not a method setting); "capped" means a drift beyond the run's own
max_collisions, as production would reject.

Readings fixed before looking (review 2026-12-18):
  - energy error or momentum norm growing in the steps before a cascade -> numerical instability; folding cannot fix
    it (integration / step questions instead);
  - no such growth, cascades alternating between a few walls of coupled (adjacent-pixel or same-pixel) coordinates,
    and total collisions per trajectory roughly unchanged at eps/2 and eps/4 -> geometric trapping (acute corners);
    removing reflection events (folding) or decoupling those coordinates addresses it;
  - capped fraction falling sharply at smaller eps with total collisions also falling -> the step size drives it;
  - forward-reverse error well above float32 rounding (~1e-5 metric widths) for cascading trajectories -> accuracy
    is compromised in cascades (a correctness concern, bounded by the cap).
The truth is not used.
"""
import argparse
import dataclasses
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RUNS = {"A": ("fitting/nrpt_armA_seed0.pkl", "fitting", None),
        "B": ("fitting/nrpt_armB_seed0.pkl", "fitting", None),
        "s0/seed2": ("fitting_repeat/nrpt_start0_seed2.pkl", "fitting_repeat", 0),
        "s0/seed1": ("fitting_repeat/nrpt_start0_seed1.pkl", "fitting_repeat", 0),
        "s1/seed3": ("fitting_repeat/nrpt_start1_seed3.pkl", "fitting_repeat", 1),
        "s1/seed4": ("fitting_repeat/nrpt_start1_seed4.pkl", "fitting_repeat", 1)}


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=["A", "B", "s0/seed2"], choices=list(RUNS))
    p.add_argument("--n-states", type=int, default=64)
    p.add_argument("--obs-cap", type=int, default=2000)
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--x64", action="store_true")
    return p.parse_args()


def make_integrator(jax, jnp, pk, space, ops, c, beta, K, Lmax, record_path=False):
    """Instrumented leapfrog with reflective drifts (the production kernel's arithmetic; module docstring).
    ``record_path``: also return the position z after every step ("zpath", (Lmax, d))."""
    lo, hi, lo_w, hi_w = space["lo"], space["hi"], space["lo_w"], space["hi_w"]
    V, log_q = space["V"], space["log_q"]

    def f(z):
        th = pk.to_theta(space, jnp.clip(c + ops["apply"](z), lo_w, hi_w))
        return log_q(jnp.clip(th, lo, hi)) + beta * V(jnp.clip(th, lo, hi))

    vg = jax.value_and_grad(f)

    def drift(z, p, x, eps):
        big = jnp.asarray(jnp.inf, z.dtype)

        def cond(s):
            return (s[3] > 0) & (s[4] <= K)

        def body(s):
            z, p, x, trem, n, ids = s
            v = ops["apply"](p)
            t_hi = jnp.where(v > 0, (hi_w - x) / jnp.where(v > 0, v, 1.0), big)
            t_lo = jnp.where(v < 0, (lo_w - x) / jnp.where(v < 0, v, 1.0), big)
            t = jnp.maximum(jnp.minimum(t_hi, t_lo), 0.0)
            i = jnp.argmin(t)
            hit = t[i] < trem
            step = jnp.where(hit, t[i], trem)
            z = z + step * p
            x = x + step * v
            row = ops["row"](i)
            p_ref = p - 2.0 * (row @ p) / (row @ row) * row
            x_wall = x.at[i].set(jnp.where(v[i] > 0, hi_w[i], lo_w[i]))
            code = jnp.where(v[i] > 0, i + 1, -(i + 1)).astype(jnp.int32)    # +: upper wall, -: lower wall
            slot = jnp.minimum(n, K - 1)
            ids = ids.at[slot].set(jnp.where(hit, code, ids[slot]))
            return (z, jnp.where(hit, p_ref, p), jnp.where(hit, x_wall, x), trem - step,
                    n + hit.astype(jnp.int32), ids)

        init = (z, p, x, jnp.asarray(eps, z.dtype), jnp.zeros((), jnp.int32), jnp.zeros(K, jnp.int32))
        z, p, x, _, n, ids = jax.lax.while_loop(cond, body, init)
        return z, p, x, n, ids

    def integrate(z0, p0, eps, L):
        x0 = c + ops["apply"](z0)
        lp0, g0 = vg(z0)
        H0 = -lp0 + 0.5 * (p0 @ p0)

        def step(t, carry):
            z, p, x, g, nrec, erec, prec, wn, wids, wt, stop, zp = carry
            go = (t < L) & ~stop
            p1 = p + 0.5 * eps * g
            z1, p1, x1, n1, ids1 = drift(z, p1, x, jnp.where(go, eps, 0.0))
            lp1, g1 = vg(z1)
            p1 = p1 + 0.5 * eps * g1
            e = (-lp1 + 0.5 * (p1 @ p1)) - H0
            e = jnp.where(jnp.isnan(e), jnp.inf, e)
            nrec = nrec.at[t].set(jnp.where(go, n1, -1))
            erec = erec.at[t].set(jnp.where(go, e, jnp.nan))
            prec = prec.at[t].set(jnp.where(go, jnp.sqrt(p1 @ p1), jnp.nan))
            better = go & (n1 > wn)
            sel = lambda a, b: jnp.where(go, a, b)
            if record_path:
                zp = zp.at[t].set(jnp.where(go, z1, jnp.nan))
            return (sel(z1, z), sel(p1, p), sel(x1, x), sel(g1, g), nrec, erec, prec, jnp.where(better, n1, wn),
                    jnp.where(better, ids1, wids), jnp.where(better, t, wt), stop | (go & (n1 > K)), zp)

        dt = z0.dtype
        zp0 = jnp.full((Lmax, z0.shape[0]), jnp.nan, dt) if record_path else jnp.zeros((), dt)
        carry = (z0, p0, x0, g0, -jnp.ones(Lmax, jnp.int32), jnp.full(Lmax, jnp.nan, dt), jnp.full(Lmax, jnp.nan, dt),
                 jnp.zeros((), jnp.int32), jnp.zeros(K, jnp.int32), -jnp.ones((), jnp.int32), jnp.zeros((), bool), zp0)
        o = jax.lax.fori_loop(0, Lmax, step, carry)
        out = {"zL": o[0], "pL": o[1], "n": o[4], "e": o[5], "pn": o[6], "wn": o[7], "wids": o[8], "wt": o[9],
               "stopped": o[10], "p0n": jnp.sqrt(p0 @ p0)}
        if record_path:
            out["zpath"] = o[11]
        return out

    return jax.jit(jax.vmap(integrate))


def run_batched(fn, jnp, args, chunk, dtype):
    out = None
    n = len(args[0])
    for i in range(0, n, chunk):
        sl = [a[i:i + chunk] for a in args]
        pad = chunk - len(sl[0])
        if pad:
            sl = [np.concatenate([a, np.repeat(a[-1:], pad, 0)]) for a in sl]
        r = fn(jnp.asarray(sl[0], dtype), jnp.asarray(sl[1], dtype), jnp.asarray(sl[2], dtype), jnp.asarray(sl[3]))
        r = {k: np.asarray(v)[:chunk - pad] for k, v in r.items()}
        out = r if out is None else {k: np.concatenate([out[k], r[k]]) for k in out}
    return out


def main():
    a = parse()
    if a.x64:
        import jax
        jax.config.update("jax_enable_x64", True)
    import jax
    import jax.numpy as jnp
    from spased.fitting import load_result
    from spased.dev import smc_mutation as sm
    from spased.dev import nrpt_physical as nr
    from spased.dev import physical_kernel as pk
    from spased.dev.scalable_metric import make_structured_ops
    from spased.utils.jax_dtype import float_dtype

    dtype = float_dtype()
    print(f"dtype {np.dtype(dtype).name}; obs cap {a.obs_cap} collisions per drift; {a.n_states} cold states per run")
    prepared = load_result(str(HERE / "fitting"), 1)
    model = prepared.model
    labels = list(model.layout.labels())
    targets = {}
    for name in a.runs:
        path, wd, start = RUNS[name]
        path = HERE / path
        if not path.exists():
            print(f"\n{name}: missing {path}")
            continue
        key = (wd, start)
        if key not in targets:                                   # each run's own reference (V's constant only)
            init = load_result(str(HERE / wd), 3)
            ref = init.best_start if start is None else np.asarray(init.starts, float)[start]
            model.set_parameters(np.asarray(ref, float))
            targets[key] = sm.scene_target(prepared.observations, model, model.components, model.spatial_priors,
                                           preconditioners="identity", slices=False)
        target = targets[key]
        space = sm._space(target, False)
        st = nr.load_checkpoint(str(path))
        s = dataclasses.replace(nr._run_settings(st), resident=False)
        N = len(st["betas"])
        k = N - 1
        slot = int(st["slot_of"][k])
        build_rung = int(st["slot_rung"][slot])
        met = nr._Metrics(space, s, st["betas"], np.array([build_rung]), [st["sources"][slot]], verbose=False)
        M = {kk: jnp.asarray(v, dtype) for kk, v in met.per[0].items()}
        c = jnp.asarray(met.cs[0], dtype)
        ops = make_structured_ops(space["metric_parts"]["structure"], s.kind, int(s.patch))(M)
        beta = float(st["betas"][k])
        cap = int(s.max_collisions) if s.max_collisions is not None else np.inf
        thr = float(s.divergence_threshold)
        dist = st["dist"][k]
        pd, ed, Ld = (np.asarray(dist[x], float) for x in ("p", "eps", "L"))
        rng = np.random.default_rng([a.seed, list(RUNS).index(name)])
        X = np.asarray(np.stack(st["prod"]["cold"]), np.float64)
        idx = np.linspace(0, len(X) - 1, a.n_states).round().astype(int)
        pick = rng.choice(len(pd), size=a.n_states, p=pd / pd.sum())
        eps0, L0 = ed[pick], Ld[pick].astype(int)
        to_z = jax.jit(jax.vmap(lambda th: ops["solve"](pk.to_w(space, th) - c)))
        Z0 = np.asarray(to_z(jnp.asarray(X[idx], dtype)), np.float64)
        P0 = rng.standard_normal(Z0.shape)
        print(f"\n=== {name}: N {N}, cold rung {k} (metric slot {slot} built at rung {build_rung}), max_collisions {cap}, "
              f"E[eps L] {float(pd @ (ed * Ld)) / pd.sum():.2f}, eps {ed.min():.3g}-{ed.max():.3g}, L {int(Ld.min())}-{int(Ld.max())}")
        print(f"  {'eps/f':>6s} {'capped':>7s} {'>obs':>5s} {'acc':>5s} {'diverg':>6s} {'coll/traj 50/90%':>17s} "
              f"{'max/drift 50/90/99%':>20s} {'fwd-rev |dz| no cascade / cascade (median, max)':>48s}")
        first = None
        for f in (1, 2, 4):
            Lmax = int(f * Ld.max())
            fn = make_integrator(jax, jnp, pk, space, ops, c, beta, a.obs_cap, Lmax)
            fw = run_batched(fn, jnp, [Z0, P0, eps0 / f, L0 * f], a.chunk, dtype)
            bw = run_batched(fn, jnp, [fw["zL"], -fw["pL"], eps0 / f, L0 * f], a.chunk, dtype)
            n = fw["n"]
            valid = n >= 0
            nmax = np.where(valid, n, 0).max(axis=1)
            ntot = np.where(valid, n, 0).sum(axis=1)
            capped = (nmax > cap) | fw["stopped"]
            last = np.array([fw["e"][j, L0[j] * f - 1] for j in range(len(L0))])
            emax = np.nanmax(np.where(valid, fw["e"], -np.inf), axis=1)
            div = (~capped) & (emax > thr)
            acc = np.where(capped | ~np.isfinite(last), 0.0, np.exp(np.minimum(0.0, -np.nan_to_num(last, nan=np.inf))))
            dz = np.max(np.abs(bw["zL"] - Z0), axis=1)
            ok = ~fw["stopped"] & ~bw["stopped"]
            casc = nmax > cap
            fmt = lambda x: f"{np.median(x):.2g}, {np.max(x):.2g}" if len(x) else "-"
            print(f"  {'1/' + str(f):>6s} {capped.mean():7.3f} {fw['stopped'].mean():5.2f} {acc.mean():5.2f} {div.mean():6.3f} "
                  f"{np.percentile(ntot, 50):8.0f}/{np.percentile(ntot, 90):6.0f}  "
                  f"{np.percentile(nmax, 50):6.0f}/{np.percentile(nmax, 90):5.0f}/{np.percentile(nmax, 99):5.0f}   "
                  f"{fmt(dz[ok & ~casc]):>20s} / {fmt(dz[ok & casc]):<20s}")
            if f == 1:
                first = (fw, capped, casc, L0)
        fw, capped, casc, L0_ = first
        n, e, pn = fw["n"], fw["e"], fw["pn"]
        pre_e, pre_p, base_e = [], [], []
        for j in range(len(L0_)):
            over = np.where(n[j] > cap)[0]
            if len(over):
                t = over[0]
                pre_e.append(abs(e[j, t - 1]) if t > 0 else 0.0)
                pre_p.append((pn[j, t - 1] if t > 0 else fw["p0n"][j]) / fw["p0n"][j])
            else:
                base_e.extend(np.abs(e[j, :L0_[j]]).tolist())
        allp = (pn / fw["p0n"][:, None])[n >= 0]
        if pre_e:
            print(f"  before the first capped drift ({len(pre_e)} trajectories): |energy error| median "
                  f"{np.median(pre_e):.3g} (steps of uncapped trajectories: {np.median(base_e) if base_e else np.nan:.3g}); "
                  f"|p| / |p0| median {np.median(pre_p):.2f}, max {np.max(pre_p):.2f} (all steps: median "
                  f"{np.median(allp):.2f}, 99% {np.percentile(allp, 99):.2f})")
        rows = []
        for j in np.where(casc)[0]:
            m = min(int(fw["wn"][j]), a.obs_cap)
            codes = fw["wids"][j][:m]
            codes = codes[codes != 0]
            if not len(codes):
                continue
            u, cnt = np.unique(codes, return_counts=True)
            o = np.argsort(cnt)[::-1]
            top = u[o[:2]]
            share = cnt[o[:2]].sum() / cnt.sum()

            def dec(cd):
                i = abs(int(cd)) - 1
                lab = labels[i]
                side = "hi" if cd > 0 else "lo"
                if "[" in lab:
                    fld, rest = lab.split("[", 1)
                    yx = tuple(int(v) for v in rest.rstrip("]").split(",")[:2])
                else:
                    fld, yx = lab, None
                return fld, yx, side
            d1 = dec(top[0])
            d2 = dec(top[1]) if len(top) > 1 else d1
            adj = (d1[1] is not None and d2[1] is not None and
                   ((d1[0] == d2[0] and abs(d1[1][0] - d2[1][0]) + abs(d1[1][1] - d2[1][1]) == 1) or d1[1] == d2[1]))
            rows.append((len(u), share, adj, f"{d1[0]} {d1[2]} / {d2[0]} {d2[2]}"))
        if rows:
            types = {}
            for r in rows:
                types[r[3]] = types.get(r[3], 0) + 1
            print(f"  cascade anatomy ({len(rows)} worst drifts beyond the cap): distinct walls median "
                  f"{np.median([r[0] for r in rows]):.0f}; share of the two most-hit walls median "
                  f"{np.median([r[1] for r in rows]):.2f}; those two adjacent pixels or the same pixel in "
                  f"{np.mean([r[2] for r in rows]):.0%}; pairs: " +
                  ", ".join(f"{k_} x{v}" for k_, v in sorted(types.items(), key=lambda kv: -kv[1])[:5]))
        else:
            print("  no drift beyond the cap in this sample")


if __name__ == "__main__":
    main()
