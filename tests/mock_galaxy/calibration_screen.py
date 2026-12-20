"""Retrospective screen of the step-ceiling calibration rule (todo/stiffness_remedy_design.md § 3.2 item 1) on the
recorded cold states of the six mock galaxy v2 runs (A, B, test 1). A diagnostic: production records cannot reconstruct
the historical pilot, and disjoint blocks of one chain stay correlated. GPU, minutes per run.

    python calibration_screen.py                     # all six runs, 4 blocks, 32 calibration / 64 validation states
    python calibration_screen.py --replay-retry      # retry + fixed-budget arms after calibration_screen.pkl (even exit 1)

Retry replay reads the saved settings, ceilings and validation indices. The original screen stores only aggregate
proposal results, so regenerate both single-transition controls with the original draws and check them against the
record before comparing delayed rejection and within-trajectory step selection (adaptive_replay.py). The latter
and its fixed-step control both use the run's saved L_max for every state. No new fit, curvature estimation,
candidate search or cross-run stress test. Compare realised moves per leapfrog step (including retry and ghost),
without filling in any arm.
This diagnostic leaves the screen verdict unchanged. It cannot measure chain mixing or end-to-end GPU efficiency.
Separate output calibration_retry.pkl is checkpointed per block. Repeat the command to resume.

Per run (cold rung, its own frozen metric and step distribution), production is split by time into ``--blocks``
blocks. For each calibration block b (all but the last) the rule of ``spased.dev.step_calibration.calibrate`` (status
per rung, Lanczos bound with every eigenpair resolved, candidate halvings, the paired movement objective) runs on
``--n-cal`` states of block b. Then, on ``--n-val`` states of the later blocks (within-run validation):
  - the capped fallback, one transition per state at the capped pair of an original pair (fresh streams, the proposal
    kernel): runaway count, mean acceptance probability, paired movement objective; Fisher's exact test against the
    calibration's runaway count kept as a diagnostic (``validation_test``); the verdict is
    ``step_calibration.rate_verdict`` against ``--max-runaway`` (the user's tolerable rate; none set -> unresolved);
  - the same states uncapped (paired: same pairs and keys), for the cost of capping;
  - lambda_max of every validation state (unresolved eigenpairs counted); "beyond coverage" = a resolved validation
    lambda above the largest calibration lambda, i.e. exactly the eigenpairs that set eps_limit;
  - runaway, acceptance and displacement cross-tabulated by coverage and by validation lambda tercile.
A stress check (cross-run, kept separate) evaluates each run's block-0 ceiling and metric on s0/seed2's later states.
Verdict per run-block: "pass" (the runaway rate is bounded below ``--max-runaway`` and the capped fallback moves:
finite, positive paired objective, ``step_calibration.paired_scores``), "fail" (the rate's lower bound exceeds it) or
"unresolved" (calibration unresolved, missing inputs, no tolerable rate, insufficient precision, no finite positive
movement, or every validation eigenpair unresolved). Acceptance-weighted movement and work are shown separately for
typical and stiff states (stiff = own stability limit below the top step of the frozen distribution, as in the driver);
coverage gaps and the absence of stiff states are reported beside it.

Random streams: each run has a stable ID (from its name, independent of ``--runs`` and their order); the JAX keys fold
in the seed, the run ID, the block and a purpose tag one small integer at a time, then the lane; the NumPy generators
use the same integers. Capped and uncapped proposals share pairs and keys. Output:
``calibration_screen.pkl`` (indices, candidate records, metric provenance, every number printed). Exit code 1 when any
run-block fails or is unresolved (the overnight sequence stops: design § 3.2, revisit calibration first).

L_max: old checkpoints keep the L_max after the last pilot's update, not the range that pilot drew from; it is used and
labelled. The truth is not used.
"""
import argparse
import dataclasses
import hashlib
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def run_id(name):
    """A stable small integer per run name (independent of the selection and order of runs; < 2**28)."""
    return int(hashlib.sha1(name.encode()).hexdigest()[:7], 16)


def retry_transition(nr, r, states, keys, eps, lengths, eps_cap, first, dtype):
    """Treat the sampled cold states as positive rungs sharing metric slot 0. The driver skips index 0
    (the reference), so prepend a dummy lane. _retry_stage updates its own copies of the first-stage outputs."""
    n = len(states)
    idx = np.r_[0, np.arange(n)]
    st = {"slot_of": np.zeros(n + 1, int), "L_max_pilot": np.full(n + 1, r["Lmax"]),
          "ceiling": {"eps_cap": np.full(n + 1, eps_cap)}}
    out = {i: x[idx] for i, x in first.items()}
    kernel = nr._retry_compiled(r["target"], r["s"], r["space"])
    rec, cost = nr._retry_stage(kernel, st, out, eps[idx], lengths[idx], keys[idx], states[idx],
                                np.full(n + 1, r["beta"]), r["met"], dtype, int(r["s"].batch_size))
    rec = {k: v[1:] for k, v in rec.items()}
    # The replay's runaway: first-stage failures not rescued (the driver's definition before 2026-12-20c, kept so the
    # saved replay stays comparable). From 20c the driver counts numerical failures of the final trajectory
    # (tests/mock_galaxy/retry_strata.py prints both).
    return dict(accepted=out[5][1:], runaway=rec["num1"] & ~rec["take"], diagnostics=rec, cost=cost,
                dA=r["coll"](out[0][1:]) - r["coll"](states),
                L=lengths + rec["L2"] + rec["elig"] * lengths)


def replay_retry(screen, digest, runs, evaluate, objective, nr, dtype):
    path = HERE / "calibration_retry.pkl"
    args = screen["args"]
    order = ("uncapped", "capped", "retry", "fixed", "adaptive")
    result = dict(screen_sha256=digest, version=nr.VERSION, dtype=np.dtype(dtype).name,
                  protocol="fixed-budget-secant-v1", args=args, records={})
    if path.exists():
        with path.open("rb") as f:
            old = pickle.load(f)
        if all(old.get(k) == result[k] for k in ("screen_sha256", "version", "dtype", "protocol")):
            result = old
        else:
            print("Replay inputs or protocol changed. Recomputing paired controls and proposals.")
    print(f"Paired single-transition diagnostic only. Original screen max_runaway={args['max_runaway']}. "
          f"Order: {' / '.join(order)}. Movement uses realised accepts, including retry and ghost work.")
    for rec in screen["records"]:
        name, b = rec["run"], rec["block"]
        label = f"{name} block {b} (screen {rec['verdict']})"
        if "eps_cap" not in rec:
            print(f"{label}: skipped, no calibrated ceiling")
            continue
        r = runs[name]
        if rec["provenance"] != r["prov"]:
            raise SystemExit(f"{label}: checkpoint metric differs from saved screen")
        key = (name, b)
        if key not in result["records"]:
            states = r["X"][rec["val_idx"]]
            tag = (run_id(name), b, 3)
            ev = evaluate(r, states, rec["eps_cap"], np.random.default_rng([args["seed"], *tag]), tag, retry=True)
            var = np.var(r["coll"](states), axis=0, ddof=1)
            if (ev["capped"]["runaway"].sum() != rec["k_val"] or
                    ev["uncapped"]["runaway"].mean() != rec["runaway_uncapped"]):
                raise SystemExit(f"{label}: replay runaway counts differ from saved screen")
            for arm in ("uncapped", "capped"):
                x = ev[arm]
                obj, _ = objective(x["dA"], x["alpha"], x["L"], var)
                if not np.isclose(obj, rec["objective_" + arm], rtol=1e-6, atol=0, equal_nan=True):
                    raise SystemExit(f"{label}: {arm} objective differs from saved screen")
            for x in ev.values():
                x["movement"], x["error"] = objective(x["dA"], x["accepted"], x["L"], var)
            result["records"][key] = dict(screen_verdict=rec["verdict"], val_idx=rec["val_idx"],
                                          eps_cap=rec["eps_cap"], arms=ev)
            tmp = path.with_suffix(".pkl.tmp")
            with tmp.open("wb") as f:
                pickle.dump(result, f)
            tmp.replace(path)
        else:
            print(f"{label}: using saved replay")
        ev = result["records"][key]["arms"]
        dr = ev["retry"]["diagnostics"]
        arms = [ev[k] for k in order]
        print(f"{label}, n={len(dr['take'])}: runaways {[int(x['runaway'].sum()) for x in arms]}, "
              f"accepted {[int(x['accepted'].sum()) for x in arms]}, "
              f"movement/step " + " / ".join(f"{x['movement']:.4g}" for x in arms)
              + f"; retries accepted {dr['take'].sum()}/{dr['elig'].sum()}, "
              f"runaways rescued {(dr['take'] & dr['num1']).sum()}/{dr['num1'].sum()}, "
              f"extra steps {ev['retry']['cost']['actual']}")
        ad = ev["adaptive"]
        valid = ~ad["invalid"]
        print(f"  Fixed and adaptive budget {ad['L'][0]} leaps each. Adaptive completed {valid.sum()}/{len(valid)}, "
              f"switched step size on {(valid & (ad['switches'] > 0)).sum()} completed paths.")
        if valid.any():
            raw = np.exp(np.minimum(0., -ad["dH"][valid]))
            print(f"  Completed paths: larger step fraction {ad['large_steps'][valid].sum()/ad['L'][valid].sum():.3f}, "
                  f"mean acceptance before / after selection correction {raw.mean():.3f} / {ad['alpha'][valid].mean():.3f}")
        eligible = dr["elig"]
        if eligible.any():
            ordinary, corrected = (np.exp(dr[k][eligible]).mean() for k in ("lord", "la2"))
            print(f"  Mean retry acceptance probability before / after reverse correction: "
                  f"{ordinary:.3f} / {corrected:.3f}")
    if not result["records"]:
        raise SystemExit("No calibrated blocks available for retry replay")
    print(f"Retry diagnostic saved to {path}. Original screen verdicts unchanged.")


def main():
    from cascade_replay import RUNS
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=list(RUNS), choices=list(RUNS))
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--n-cal", type=int, default=32, help="calibration states (the design's 32 per rung)")
    p.add_argument("--n-val", type=int, default=None,
                   help="validation states per block; default: the fewest runaway-free transitions whose bound reaches "
                        "--max-runaway at --sigma (step_calibration.min_transitions_for: 129 for 5%% at 3 sigma), "
                        "64 without a tolerable rate")
    p.add_argument("--candidates", type=int, default=6)
    p.add_argument("--lanczos", type=int, default=40)
    p.add_argument("--resid-tol", type=float, default=1e-2)
    p.add_argument("--sigma", type=float, default=3.0, help="level of the one-sided exact bounds (the readiness level)")
    p.add_argument("--max-runaway", type=float, default=None,
                   help="tolerable runaway rate per transition (the user's decision; none -> unresolved verdicts)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--replay-retry", action="store_true", help="replay delayed rejection and fixed-budget controls")
    a = p.parse_args()
    replay = vars(a).pop("replay_retry")  # preserve the saved screen format
    if replay:
        if len(sys.argv) != 2:
            p.error("--replay-retry uses the saved screen settings and cannot take overrides")
        source = HERE / "calibration_screen.pkl"
        if not source.exists():
            p.error(f"missing {source}, wait for the screen to finish writing its results")
        data = source.read_bytes()
        screen = pickle.loads(data)
        digest = hashlib.sha256(data).hexdigest()
        a = argparse.Namespace(**screen["args"])
    import jax
    import jax.numpy as jnp
    from spased.fitting import load_result
    from spased.dev import smc_mutation as sm
    from spased.dev import nrpt_physical as nr
    from spased.dev import step_calibration as sc
    from spased.dev.scalable_metric import make_structured_ops
    from spased.utils.jax_dtype import float_dtype

    if a.n_val is None:   # the validation sample the verdict needs (no tolerable rate: the verdict is unresolved anyway)
        a.n_val = sc.min_transitions_for(a.max_runaway, a.sigma) if a.max_runaway else 64
    dtype = float_dtype()
    ft = np.dtype(dtype).type
    missing = [n for n in a.runs if not (HERE / RUNS[n][0]).exists()]
    if missing:
        print(f"UNRESOLVED: missing checkpoints {missing}")
        raise SystemExit(1)
    prepared = load_result(str(HERE / "fitting"), 1)
    model = prepared.model
    targets, runs = {}, {}
    for name in a.runs:
        path, wd, start = RUNS[name]
        key = (wd, start)
        if key not in targets:
            init = load_result(str(HERE / wd), 3)
            ref = init.best_start if start is None else np.asarray(init.starts, float)[start]
            model.set_parameters(np.asarray(ref, float))
            targets[key] = sm.scene_target(prepared.observations, model, model.components, model.spatial_priors,
                                           preconditioners="identity", slices=False)
        target = targets[key]
        space = sm._space(target, False)
        st = nr.load_checkpoint(str(HERE / path))
        s = dataclasses.replace(nr._run_settings(st), resident=False)
        k = len(st["betas"]) - 1
        slot = int(st["slot_of"][k])
        src = st["sources"][slot]
        met = nr._Metrics(space, s, st["betas"], np.array([int(st["slot_rung"][slot])]), [src], verbose=False)
        ops_fn = make_structured_ops(space["metric_parts"]["structure"], s.kind, int(s.patch))
        prov = {"checkpoint": str(path), "slot": slot, "build_rung": int(st["slot_rung"][slot]),
                "source_sha1": hashlib.sha1(np.asarray(src[1][0], np.float64).tobytes()).hexdigest()}
        runs[name] = dict(target=target, space=space, st=st, s=s, k=k, met=met, prov=prov,
                          kern=nr._calib_compiled(target, s, space),
                          lan=sc.lanczos_fn(space, ops_fn, a.lanczos), toz=sc.to_z_fn(space, ops_fn),
                          coll=sc.collective_fn(space["metric_parts"]["structure"]),
                          X=np.asarray(np.stack(st["prod"]["cold"]), np.float32),
                          dist=st["dist"][k], Lmax=int(st["L_max"][k]), beta=float(st["betas"][k]))
        if replay:
            from adaptive_replay import make_kernel
            runs[name]["adaptive"] = make_kernel(space, ops_fn, s, runs[name]["Lmax"])
    def keyf(tag, n):
        """n lane keys: fold the seed's key with each small integer of ``tag`` in turn, then with the lane."""
        k = jax.random.PRNGKey(a.seed)
        for t in tag:
            k = jax.random.fold_in(k, int(t))
        return jax.vmap(lambda i: jax.random.fold_in(k, i))(jnp.arange(n))

    def lam_of(r, states, tag):
        B = int(r["s"].batch_size)
        out_l, out_r = [], []
        for b0 in range(0, len(states), B):
            th = states[b0:b0 + B]
            pad = np.concatenate([th, np.repeat(th[-1:], B - len(th), 0)])
            Md, cd = r["met"].get(np.zeros(B, int))                     # always B slots (review: the padding fix)
            Z = r["toz"](jnp.asarray(pad, dtype), Md, cd)
            l_, s_, _ = r["lan"](Z, keyf(tag + (b0,), B), Md, cd, jnp.full(B, r["beta"], dtype))
            out_l.append(np.asarray(l_)[:len(th)])
            out_r.append(np.asarray(s_)[:len(th)])
        return np.concatenate(out_l), np.concatenate(out_r)

    def evaluate(r, states, eps_cap, rng, tag, retry=False):
        """One transition per state, capped and uncapped (same original pairs, states and keys): per state the
        acceptance probability, runaway, proposal displacement of the collective coordinates and work."""
        dk = r["dist"]
        pp = np.asarray(dk["p"], float)
        pick = rng.choice(len(pp), size=len(states), p=pp / pp.sum())
        e0, l0 = np.asarray(dk["eps"], float)[pick], np.asarray(dk["L"], int)[pick]
        B = int(r["s"].batch_size)
        keys_all = keyf(tag, len(states))
        res = {}
        controls = [("uncapped", None), ("capped", eps_cap)]
        if retry:
            controls.append(("fixed", eps_cap))
        for lab, cap in controls:
            prs = [sc.cap_pair(e, l_, cap, r["Lmax"], ft) for e, l_ in zip(e0, l0)]
            eps = np.array([q[0] for q in prs])
            Ls = np.array([q[1] for q in prs], int)
            if lab == "fixed":
                Ls.fill(r["Lmax"])
                batches = []
            al, run, prop = [], [], []
            first = {i: [] for i in ((0, 1, 2, 5, 6) if lab == "uncapped" else (5,))}
            for b0 in range(0, len(states), B):
                idx = np.arange(b0, min(b0 + B, len(states)))
                pad = np.concatenate([idx, np.repeat(idx[-1:], B - len(idx))])
                Md, cd = r["met"].get(np.zeros(B, int))
                th, h = jnp.asarray(states[pad], dtype), jnp.asarray(eps[pad], dtype)
                beta = jnp.full(B, r["beta"], dtype)
                o = r["kern"](keys_all[pad], th, h, jnp.asarray(Ls[pad], jnp.int32),
                              jnp.int32(int(Ls[pad].max())), beta, Md, cd, jnp.zeros(1, dtype))
                o = [np.asarray(x)[:len(idx)] for x in o]
                al.append(o[3])
                run.append(o[6])
                prop.append(o[12])
                if retry:
                    for i in first:
                        first[i].append(o[i])
                if lab == "fixed":
                    ad = r["adaptive"](keys_all[pad], th, jnp.asarray(e0[pad], dtype), h, beta, Md, cd)
                    batches.append({k: np.asarray(v)[:len(idx)] for k, v in ad.items()})
            al, run, prop = np.concatenate(al).astype(float), np.concatenate(run).astype(bool), np.concatenate(prop)
            dA = r["coll"](prop) - r["coll"](states)
            res[lab] = {"alpha": al, "runaway": run, "dA": dA, "L": Ls, "changed": np.array([q[2] for q in prs])}
            if retry:
                first = {i: np.concatenate(parts) for i, parts in first.items()}
                res[lab]["accepted"] = first[5]
                if lab == "uncapped":
                    res["retry"] = retry_transition(nr, r, states, keys_all, eps, Ls, eps_cap, first, dtype)
                if lab == "fixed":
                    ad = {k: np.concatenate([batch[k] for batch in batches]) for k in batches[0]}
                    ad.update(L=Ls.copy(), original_eps=e0.astype(ft), small_eps=eps.astype(ft),
                              dA=r["coll"](ad.pop("proposal")) - r["coll"](states))
                    res["adaptive"] = ad
        return res

    def objective(dA, al, L, var):
        """The shared paired objective; (value, error) with a non-finite accepted proposal as the error."""
        try:
            return sc.paired_scores(al, dA, L, var)[1], None
        except ValueError as e:
            return np.nan, str(e)

    if replay:
        return replay_retry(screen, digest, runs, evaluate, objective, nr, dtype)

    print(f"dtype {np.dtype(dtype).name}; blocks {a.blocks}; {a.n_cal} calibration / {a.n_val} validation states; "
          f"candidates {a.candidates}; Lanczos {a.lanczos} (residual tol {a.resid_tol}); bounds at {a.sigma} sigma; "
          f"tolerable runaway rate {a.max_runaway}")
    out_all, verdicts, cal0 = [], [], {}
    for name, r in runs.items():
        X = r["X"]
        n = len(X)
        rid = run_id(name)
        edges = np.linspace(0, n, a.blocks + 1).round().astype(int)
        print(f"\n=== {name}: cold rung {r['k']}, beta {r['beta']:.3g}, {n} production states; metric {r['prov']}; "
              f"L_max (next-round range) {r['Lmax']}")
        for b in range(a.blocks - 1):
            ci = np.linspace(edges[b], edges[b + 1] - 1, a.n_cal).round().astype(int)
            vi = np.unique(np.linspace(edges[b + 1], n - 1, a.n_val).round().astype(int))   # distinct states only
            if len(vi) < a.n_val:
                print(f"  block {b}: only {len(vi)} distinct later states for {a.n_val} requested (the verdict uses {len(vi)})")
            Xc = X[ci]
            Xv = np.stack([np.zeros_like(Xc), Xc], axis=1)
            res = sc.calibrate(r["kern"], r["lan"], r["toz"], r["met"].get, np.array([-1, 0]), np.array([0.0, r["beta"]]),
                               Xv, [None, r["dist"]], np.array([0, r["Lmax"]]), [1],
                               lambda tag, m: keyf((rid, b, 1) + tuple(tag), m),
                               np.random.default_rng([a.seed, rid, b, 1]), int(r["s"].batch_size), a.candidates,
                               r["coll"], dtype, a.resid_tol)
            status = res["status"][1]
            rec = {"run": name, "block": b, "cal_idx": ci, "val_idx": vi, "status": status, "calibration": res,
                   "provenance": r["prov"]}
            if status != sc.STATUS_OK:
                print(f"  block {b}: UNRESOLVED calibration ({status})")
                rec["verdict"] = "unresolved"
                out_all.append(rec)
                verdicts.append("unresolved")
                continue
            eps_cap, eps_lim = float(res["eps_cap"][1]), float(res["eps_limit"][1])
            lam_c = res["lambda"][1]
            lam_v, rv = lam_of(r, X[vi], (rid, b, 2))
            okv = np.isfinite(lam_v) & (rv <= a.resid_tol)
            beyond = okv & (lam_v > np.max(lam_c))
            ev = evaluate(r, X[vi], eps_cap, np.random.default_rng([a.seed, rid, b, 3]), (rid, b, 3))
            var = np.var(r["coll"](X[vi]), axis=0, ddof=1)
            cap_, unc = ev["capped"], ev["uncapped"]
            k_val = int(cap_["runaway"].sum())
            pval = sc.validation_test(res["k_runaway"][1], res["n_cal"], k_val, len(vi), a.sigma)[0]   # diagnostic
            rv_, bounds, why = sc.rate_verdict(k_val, len(vi), a.max_runaway, a.sigma)
            obj_c, err_c = objective(cap_["dA"], cap_["alpha"], cap_["L"], var)
            obj_u, err_u = objective(unc["dA"], unc["alpha"], unc["L"], var)
            moves = err_c is None and np.isfinite(obj_c) and obj_c > 0
            reasons = [] if rv_ == "pass" else [why]
            if not moves:
                reasons.append(err_c or f"no finite positive movement (objective {obj_c:.3g})")
            if not okv.any():
                reasons.append("every validation eigenpair unresolved")
            verdict = ("fail" if rv_ == "fail" else "pass" if not reasons else "unresolved")
            eps_top = float(res["eps_top"][1])
            with np.errstate(divide="ignore", invalid="ignore"):
                stiff = okv & (2.0 / np.sqrt(np.where(lam_v > 0, lam_v, np.nan)) < eps_top)
            al0 = np.nan_to_num(cap_["alpha"])
            mv = np.where((al0 > 0)[:, None], al0[:, None] * np.nan_to_num(cap_["dA"]) ** 2, 0.0)
            mv = (mv / np.where(var > 0, var, np.inf)).sum(axis=1)
            terc = np.quantile(lam_v[okv], [1 / 3, 2 / 3]) if okv.sum() >= 3 else [np.nan, np.nan]
            tab = []
            for lab, m in (("typical", okv & ~stiff), ("stiff", stiff), ("within coverage", okv & ~beyond),
                           ("beyond coverage", beyond), ("lambda low", okv & (lam_v <= terc[0])),
                           ("lambda mid", okv & (lam_v > terc[0]) & (lam_v <= terc[1])),
                           ("lambda high", okv & (lam_v > terc[1])), ("eigenpair unresolved", ~okv)):
                if m.any():
                    tab.append((lab, int(m.sum()), float(cap_["runaway"][m].mean()), float(cap_["alpha"][m].mean()),
                                float(mv[m].mean()), float(cap_["L"][m].mean())))
            rec.update(eps_cap=eps_cap, eps_limit=eps_lim, eps_top=eps_top, k_val=k_val, n_val=len(vi), p_fisher=pval,
                       rate_verdict=rv_, bounds=bounds, reasons=reasons, verdict=verdict, lam_val=lam_v, resid_val=rv,
                       beyond=beyond, stiff=stiff, n_stiff=int(stiff.sum()), table=tab,
                       objective_capped=obj_c, objective_uncapped=obj_u, objective_error=(err_c, err_u),
                       runaway_uncapped=float(unc["runaway"].mean()))
            out_all.append(rec)
            verdicts.append(verdict)
            if b == 0:
                cal0[name] = (eps_cap, r)
            cand = res["records"][1]
            print(f"  block {b}: eps_limit {eps_lim:.4f}, eps_cap {eps_cap:.4f} (candidates "
                  f"{np.round(res['candidates'][1], 4).tolist()}); mass above cap {res['mass_above_cap'][1]:.2f}")
            print("     calibration per candidate (eps: objective / runaway typical-stiff / alpha / work / length-limited): "
                  + "; ".join(f"{c_['eps']:.4f}: {c_['objective']:.3g} / {c_['runaway_typical']:.2f}-{c_['runaway_stiff']:.2f} "
                              f"/ {c_['alpha_mean']:.2f} / {c_['work']:.0f} / {c_['length_limited']:.2f}" for c_ in cand[1:]))
            print(f"     validation : runaway capped {k_val}/{len(vi)} (bounds [{bounds[0]:.3g}, {bounds[1]:.3g}]; rate "
                  f"{rv_}) vs calibration {res['k_runaway'][1]}/{res['n_cal']} (Fisher p {pval:.2g}, diagnostic); uncapped {unc['runaway'].mean():.3f}; mean alpha capped {cap_['alpha'].mean():.2f} / "
                  f"uncapped {unc['alpha'].mean():.2f}; objective capped {obj_c:.3g} / uncapped {obj_u:.3g}; validation eigenpairs unresolved {int((~okv).sum())}/{len(vi)}; "
                  f"beyond coverage {int(beyond.sum())}; stiff states {int(stiff.sum())}"
                  f"{' (none in this sample)' if not stiff.any() else ''} -> {verdict.upper()}"
                  + (f" ({'; '.join(reasons)})" if reasons else ""))
            for lab, nn, rr, aa, mm, ww in tab:
                print(f"       {lab:20s} n {nn:3d}: runaway {rr:.2f}, alpha {aa:.2f}, acceptance-weighted movement "
                      f"{mm:.3g}, work {ww:.0f}")
    if "s0/seed2" in runs and cal0:
        print("\n=== stress (cross-run; not a validation): each run's block-0 ceiling and metric on s0/seed2's later states")
        r2 = runs["s0/seed2"]
        n2 = len(r2["X"])
        vi = np.unique(np.linspace(n2 // a.blocks, n2 - 1, a.n_val).round().astype(int))
        for name, (eps_cap, r) in cal0.items():
            ev = evaluate(r, r2["X"][vi], eps_cap, np.random.default_rng([a.seed, run_id(name), 0, 4]),
                          (run_id(name), 0, 4))
            print(f"  {name:9s} eps_cap {eps_cap:.4f}: runaway capped {ev['capped']['runaway'].mean():.3f} / uncapped "
                  f"{ev['uncapped']['runaway'].mean():.3f}; mean alpha {ev['capped']['alpha'].mean():.2f} / "
                  f"{ev['uncapped']['alpha'].mean():.2f}")
    with open(HERE / "calibration_screen.pkl", "wb") as f:
        pickle.dump({"args": vars(a), "records": out_all}, f)
    c = {v: verdicts.count(v) for v in ("pass", "fail", "unresolved")}
    for name in runs:
        rr = [x for x in out_all if x["run"] == name and "n_stiff" in x]
        if len(rr) > 1 and all(x["n_stiff"] == 0 for x in rr):
            print(f"  {name}: no stiff state in any validation sample ({len(rr)} blocks): the stiff region is not tested")
    print(f"\nsummary: run-blocks {c}; machine-readable output {HERE / 'calibration_screen.pkl'}")
    if c["fail"] or c["unresolved"]:
        print("the shared calibration rule is NOT established on this record: revisit calibration before comparing arms "
              "(design § 3.2)")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
