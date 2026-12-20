"""Global-weighting screen on the transition target (todo/global_weights_review.md § Review 2026-11-23, agreed
experiment). CPU. Component labels are evaluation tools only: nothing here feeds them into a sampler.

- ``nrpt``: NRPT with the shared kernel, Buchholz step rule, the same five seeds and warmup (n_rounds 8) as the
  step-rule screen, 4096 production sweeps. Records: the cold rung's component history (crossings both ways,
  occupancy by time block), every rung's component history (occupancy per rung against the APPROXIMATE
  ``occupancy_at(beta)``), round trips, moments.
- ``smc``: standalone waste-free SMC (the toy's affine_scalable kernel settings: physical reflective coordinates, M1
  metric, pilot-divergence step limit, collision cap ndim; chain-length monitor "V", Dau & Chopin's published rule,
  after the "V+collective" extension's tau grew with P on this target; a wall cap per run, --smc-budget-min, as a
  budget), 5 independent runs at M = 256 and at M = 512 (review: the baseline and a doubling; experimental sizes,
  not a sufficiency claim). Records per stage (``run_smc(probe=)``): the narrow component's weight before resampling,
  particles and selected seeds in it, (1 - p)^M, distinct roots in it; losses (no seed while represented) and
  rediscoveries (represented again after a stage without seeds); the final occupancy, moments, log Z vs exact.
- Readings fixed beforehand (review): NRPT - better occupancy and repeated component changes: the 256-sweep budget was
  insufficient; persistent seed dependence and few changes: poor practical mixing at 4096. SMC - per-seed occupancy
  across independent runs at each M, with the stage records showing kept / lost / rediscovered. Error from
  independent-run variation; every seed reported (opposite failures can average to ~0.3). Moment tolerances (|z| <
  0.5, sd ratio 0.6-1.5) stay basic checks; no occupancy tolerance is set here (the user's).

  JAX_PLATFORMS=cpu python scripts/cells/transition_weighting_screen.py probe     # timing only, then decide
  JAX_PLATFORMS=cpu python scripts/cells/transition_weighting_screen.py run --what nrpt smc
  python scripts/cells/transition_weighting_screen.py report
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
for p_ in (os.path.join(_ROOT, "tests", "dev"), os.path.join(_ROOT, "tests")):
    if p_ not in sys.path:
        sys.path.insert(0, p_)

SEEDS = [1, 2, 3, 4, 5]
R_NRPT, PROD_NRPT = 8, 4096
SMC_M = (256, 512)
N_BLOCKS = 8


def _target():
    from nrpt_targets import transition_target
    t = transition_target(tag="weighting_trans")
    return t, np.asarray(t["truth"]["component_means"][0], np.float32)        # cold rungs / no SMC start: comp 1


def _c2_from_s(s, tr):
    """Narrow-component indicator from the shared offset s (evaluation only)."""
    up = tr["component_means"][1][0] > tr["component_means"][0][0]
    return (np.asarray(s, np.float64) > tr["s_split"]) == up


def _moments(theta, tr):
    th = np.asarray(theta, np.float64)
    z = (th.mean(0) - tr["mean"]) / tr["sd"]
    sdr = th.std(0) / tr["sd"]
    return {"max_abs_z": float(np.max(np.abs(z))), "sd_ratio_min": float(sdr.min()), "sd_ratio_max": float(sdr.max()),
            "checks_pass": bool(np.all(np.abs(z) < 0.5) and np.all((sdr > 0.6) & (sdr < 1.5)))}


def nrpt_method(production):
    """Result label: "nrpt" for the original 4096 production sweeps, "nrpt<P>" for another length."""
    return "nrpt" if int(production) == PROD_NRPT else f"nrpt{int(production)}"


def run_nrpt_one(t, init, seed, progress=True, production=PROD_NRPT):
    from spased.dev import nrpt_physical as nr
    tr = t["truth"]
    s = nr.NRPTSettings(n_rounds=R_NRPT, n_production=int(production), keep_every=1, checkpoint_every=10 ** 9,
                        seed=seed)
    t0 = time.time()
    st = nr.run_nrpt(t, s, init_theta=init, verbose=0, progress=progress)
    wall = time.time() - t0
    P = st["prod"]
    S = np.stack(P["S"])                                            # (sweeps, N, n_summ); column 0 = s
    lab = _c2_from_s(S[:, :, 0], tr)                                # (sweeps, N)
    cold = lab[:, -1].astype(int)
    d = np.diff(cold)
    blocks = np.array_split(cold, N_BLOCKS)
    betas = np.asarray(st["betas"])
    steps = sum(r_["time"]["pilot"]["steps"] + r_["time"]["tuned"]["steps"] for r_ in st["rounds"]) + P["time"]["steps"]
    rep = nr.nrpt_report(st, t, verbose=False)
    return {"method": nrpt_method(production), "production": int(production), "seed": seed, "wall_s": wall,
            "steps": steps, "N": len(betas),
            "round_trips": rep["round_trips"], "occupancy": float(cold.mean()), "occupancy_true": tr["p2"],
            "occupancy_blocks": [float(b.mean()) for b in blocks], "cold_into_c2": int(np.sum(d == 1)),
            "cold_out_of_c2": int(np.sum(d == -1)), "betas": betas.tolist(),
            "occupancy_per_rung": lab.mean(0).tolist(),
            # for the matched-cost comparison (review): the cold history per sweep and the work before / per sweep
            "cold_history": cold.tolist(), "warmup_steps": float(steps - P["time"]["steps"]),
            "prod_steps_per_sweep": float(P["time"]["steps"]) / len(cold),
            # measured elapsed time (the driver's own accounting): warmup incl. adaptation and metric builds (and
            # compilation in a process's first run), production per sweep
            "warmup_s": float(P["t0"]), "production_s": float(st["seconds"] - P["t0"]),
            "prod_s_per_sweep": float(st["seconds"] - P["t0"]) / len(cold),
            "occupancy_at_approx": [float(tr["occupancy_at"](b)) if b > 0 else None for b in betas],
            **_moments(np.stack(P["cold"]), tr)}


def run_smc_one(t, seed, M, progress=True, budget_s=None, chain_length=None):
    from spased.dev import smc_mutation as sm
    tr = t["truth"]

    def probe(beta, beta_new, theta, V, logW, seeds, roots):
        c2 = _c2_from_s(np.asarray(theta, np.float64)[:, 0], tr)
        w = np.exp(np.asarray(logW, np.float64) - np.max(logW))
        w /= w.sum()
        p = float(w[c2].sum())
        return {"beta": beta, "beta_new": beta_new, "n": int(len(c2)), "n_c2": int(c2.sum()), "w_c2": p,
                "seeds_c2": int(c2[np.asarray(seeds)].sum()), "p_no_seed": float((1.0 - p) ** M),
                "roots_c2": int(len(np.unique(np.asarray(roots)[c2])))}

    # chain-length monitor "V": Dau & Chopin's published rule (phi = log G_t, i.e. V; §4.4); the screen's first
    # attempt used this project's "V+collective" extension, whose "mean s" tau grew ~P/3 per doubling (history
    # 2026-11-23). Estimator: ALGORITHM_VERSION 2026-11-23a (the paper's M P normalization).
    # chain_length: a FIXED P (controlled experiment agreed 2026-11-23: "with a specified amount of local movement, can
    # this SMC population recover the correct weights?"; no automatic chain-length rule follows from it)
    s = sm.SMCSettings(seed=seed, n_seeds=M, batch_size=256, coordinates="physical_reflective",
                       metric="affine_scalable", scalable_kind="m1", chain_length_monitor="V",
                       max_collisions="ndim", step_limit="pilot_divergence",
                       **({} if chain_length is None else {"chain_length": int(chain_length)}))
    meth = smc_method(M, chain_length)
    t0 = time.time()
    # plain lines, no redrawn bar: one per committed stage and one per chain-length doubling
    st = sm.run_smc(t, s, verbose=1 if progress else 0, progress=False, probe=probe, time_budget=budget_s)
    wall = time.time() - t0
    if st["status"] != "done":
        pend = st.get("pending") or {}
        return {"method": meth, "seed": seed, "M": M, "chain_length": chain_length, "status": st["status"],
                "wall_s": wall, "monitor": "V", "beta_reached": float(st["beta"]), "stages": len(st["records"]),
                "pending_beta_new": pend.get("beta_new"), "pending_P_target": pend.get("P_target"),
                "pending_taus": pend.get("taus"), "stage_probe": [r_["probe"] for r_ in st["records"]],
                "pending_probe": pend.get("probe")}           # the unfinished stage's selection record
    pop = sm.final_population(st)
    th = np.asarray(pop["theta"], np.float64)
    occ = float(_c2_from_s(th[:, 0], tr).mean())
    pr = [r_["probe"] for r_ in st["records"]]
    lost = [i for i, q in enumerate(pr) if q["n_c2"] > 0 and q["seeds_c2"] == 0]
    redisc = [i for i in range(1, len(pr)) if pr[i - 1]["seeds_c2"] == 0 and pr[i]["n_c2"] > 0]
    # work ~ M x (pilot mean L + (P - 1) x selected mean L) per stage (approximate)
    steps = 0.0
    for r_ in st["records"]:
        pt = r_["pretuning"] or {}
        mL = (pt.get("step_limit") or {}).get("selected_mean_L", pt.get("selected_mean_L", np.nan))
        steps += M * ((pt.get("L_max", 0) + 1) / 2.0 + (r_["P"] - 1) * mL)
    return {"method": meth, "seed": seed, "M": M, "chain_length": chain_length, "status": "done", "monitor": "V",
            "wall_s": wall,
            "steps_approx": steps,
            "stages": len(st["records"]), "occupancy": occ, "occupancy_true": tr["p2"],
            "log_Z": float(st["log_Z"]), "log_Z_true": float(tr["log_Z"]),
            "log_Z_error": float(st["log_Z"] - tr["log_Z"]), "n_losses": len(lost),
            "last_loss_beta": None if not lost else pr[lost[-1]]["beta_new"], "n_rediscoveries": len(redisc),
            "stage_probe": pr, **_moments(th, tr)}


def smc_method(M, chain_length=None):
    """Result label: adaptive chain length ("smc256") or a fixed one ("smc256_P20", a controlled experiment)."""
    return f"smc{M}" if chain_length is None else f"smc{M}_P{int(chain_length)}"


def _path(out, method, seed):
    return os.path.join(out, f"{method}_s{seed}.json")


def probe_timing(args):
    """Timing only (review 2026-11-23): NRPT's warmup and production measured separately (a second run gives them
    without compilation) and production extrapolated from production timings; SMC at each M under a time budget
    (the driver's own), with no extrapolation when it does not finish (its adaptive schedule need not scale with M)."""
    from spased.dev import nrpt_physical as nr
    from spased.dev import smc_mutation as sm
    t, init = _target()
    n_short = 64
    for k, seed in enumerate(SEEDS[:2]):
        s = nr.NRPTSettings(n_rounds=R_NRPT, n_production=n_short, keep_every=1, checkpoint_every=10 ** 9, seed=seed)
        print(f"[probe] NRPT run {k + 1} (short production) ...", flush=True)
        st = nr.run_nrpt(t, s, init_theta=init, verbose=0, progress=True)
        warm, prod = float(st["prod"]["t0"]), float(st["seconds"] - st["prod"]["t0"])
        print(f"[probe] NRPT run {k + 1}: warmup {warm:.0f} s{' (incl. compilation)' if k == 0 else ''}, production "
              f"{prod / n_short * 1e3:.1f} ms per sweep")
    proj = len(SEEDS) * (warm + PROD_NRPT * prod / n_short)
    print(f"[probe] NRPT projection: {len(SEEDS)} x ({warm:.0f} s + {PROD_NRPT} x {prod / n_short * 1e3:.1f} ms) "
          f"~{proj / 60:.1f} min (+ one compilation)")
    for M in SMC_M:
        s = sm.SMCSettings(seed=SEEDS[0], n_seeds=M, batch_size=256, coordinates="physical_reflective",
                           metric="affine_scalable", scalable_kind="m1", chain_length_monitor="V",
                           max_collisions="ndim", step_limit="pilot_divergence")
        t0 = time.time()
        print(f"[probe] SMC M {M} (cap {args.probe_budget_s:.0f} s) ...", flush=True)
        st = sm.run_smc(t, s, verbose=1, progress=False, time_budget=args.probe_budget_s)
        w = time.time() - t0
        if st["status"] == "done":
            print(f"[probe] SMC M {M}: one run {w:.0f} s ({len(st['records'])} stages; the first also compiles) "
                  f"-> {len(SEEDS)} runs ~{len(SEEDS) * w / 60:.1f} min")
        else:
            print(f"[probe] SMC M {M}: not finished within {args.probe_budget_s:.0f} s (beta {st['beta']:.3g}, "
                  f"{len(st['records'])} stages): no projection")
    print("[probe] No statistics shown.")


def run(args):
    os.makedirs(args.out, exist_ok=True)
    t, init = _target()
    t_all = time.time()
    jobs = []
    if "nrpt" in args.what:
        jobs += [(nrpt_method(args.production), s_, None) for s_ in args.seeds]
    if "smc" in args.what:
        jobs += [(smc_method(M, args.chain_length), s_, M) for M in args.M for s_ in args.seeds]
    for method, seed, M in jobs:
        p = _path(args.out, method, seed)
        if os.path.exists(p):
            continue
        n_done = sum(os.path.exists(_path(args.out, m_, s_)) for m_, s_, _ in jobs)
        print(f"[run] {method} seed {seed}: started ({n_done} of {len(jobs)} runs of this call done; elapsed "
              f"{(time.time() - t_all) / 60:.1f} min)", flush=True)
        res = (run_nrpt_one(t, init, seed, production=args.production) if method.startswith("nrpt")
               else run_smc_one(t, seed, M, budget_s=60.0 * args.smc_budget_min, chain_length=args.chain_length))
        with open(p, "w") as f:
            json.dump(res, f, default=float)
        print(f"[run] {method} seed {seed}: {res['wall_s']:.0f} s (elapsed {(time.time() - t_all) / 60:.1f} min)",
              flush=True)
    print(f"[run] done in {(time.time() - t_all) / 60:.1f} min; results in {args.out}")


def report(args):
    warnings.simplefilter("ignore", RuntimeWarning)
    rows = []
    for fn in sorted(os.listdir(args.out)):
        if fn.endswith(".json"):
            with open(os.path.join(args.out, fn)) as f:
                rows.append(json.load(f))
    if not rows:
        print(f"no results in {args.out}")
        return
    methods = (sorted({r["method"] for r in rows if r["method"].startswith("nrpt")})
               + sorted({r["method"] for r in rows if not r["method"].startswith("nrpt")}))
    for method in methods:
        sel = sorted([r for r in rows if r["method"] == method], key=lambda r: r["seed"])
        if not sel:
            continue
        print(f"\n== {method} (exact occupancy {sel[0].get('occupancy_true', 0.3)}); basic moment checks passed "
              f"{sum(bool(r.get('checks_pass')) for r in sel)} of {len(sel)}")
        for r in sel:
            if r.get("status", "done") != "done":
                print(f"  seed {r['seed']}: {r['status']} after {r['wall_s']:.0f} s at beta {r.get('beta_reached', 0):.3g} "
                      f"({r.get('stages')} stages; pending stage to beta {r.get('pending_beta_new')}, P target "
                      f"{r.get('pending_P_target')}, (P, tau) {r.get('pending_taus')})")
                q_ = r.get("pending_probe")
                if q_:
                    print(f"    pending stage selection: weight {q_['w_c2']:.3f} / particles {q_['n_c2']} / seeds "
                          f"{q_['seeds_c2']} / P(no seed) {q_['p_no_seed']:.2g} / roots {q_['roots_c2']}")
                if r.get("stage_probe"):
                    print("    per stage (beta_new: weight / particles / seeds / P(no seed) / roots): " + "; ".join(
                        f"{q['beta_new']:.3g}: {q['w_c2']:.3f}/{q['n_c2']}/{q['seeds_c2']}/{q['p_no_seed']:.2g}/"
                        f"{q['roots_c2']}" for q in r["stage_probe"]))
                continue
            base = (f"  seed {r['seed']}: occupancy {r['occupancy']:.3f}, max|z| {r['max_abs_z']:.2f}, sd ratio "
                    f"{r['sd_ratio_min']:.2f}-{r['sd_ratio_max']:.2f}, wall {r['wall_s']:.0f} s, ")
            if method.startswith("nrpt"):
                print(base + f"steps {r['steps']:.3g}, round trips {r['round_trips']}, cold crossings into / out of "
                      f"the narrow component {r['cold_into_c2']} / {r['cold_out_of_c2']}")
                print("    occupancy by block: " + " ".join(f"{x:.2f}" for x in r["occupancy_blocks"]))
                print("    per rung (beta: observed / approx tempered): " + "; ".join(
                    f"{b:.3g}: {o:.2f}/{'-' if a is None else f'{a:.2f}'}"
                    for b, o, a in zip(r["betas"], r["occupancy_per_rung"], r["occupancy_at_approx"])))
            else:
                llb = "-" if r["last_loss_beta"] is None else f"{r['last_loss_beta']:.3g}"
                print(base + f"steps ~{r['steps_approx']:.3g}, stages {r['stages']}, log Z error "
                      f"{r['log_Z_error']:+.2f}, losses {r['n_losses']} (last at beta {llb}), "
                      f"rediscoveries {r['n_rediscoveries']}")
                print("    per stage (beta_new: weight / particles / seeds / P(no seed) / roots): " + "; ".join(
                    f"{q['beta_new']:.3g}: {q['w_c2']:.3f}/{q['n_c2']}/{q['seeds_c2']}/{q['p_no_seed']:.2g}/"
                    f"{q['roots_c2']}" for q in r["stage_probe"]))
        occ = np.array([r["occupancy"] for r in sel if "occupancy" in r])
        if len(occ) > 1:
            true = sel[0].get("occupancy_true", 0.3)
            print(f"  occupancy over independent runs: mean {occ.mean():.3f}, sd {occ.std(ddof=1):.3f} "
                  f"(sd of the mean {occ.std(ddof=1) / np.sqrt(len(occ)):.3f}); values {np.round(occ, 3).tolist()}")
            n_ext = int(np.sum(occ == 0.0))
            line = (f"  RMS error {np.sqrt(np.mean((occ - true) ** 2)):.3f}; extinctions (final occupancy 0) {n_ext} of "
                    f"{len(occ)}")
            if args.tolerance is not None:
                line += (f"; within {true} ± {args.tolerance}: {int(np.sum(np.abs(occ - true) <= args.tolerance))} of "
                         f"{len(occ)}")
            stopped = sum(1 for r in sel if r.get("status", "done") != "done")
            print(line + (f"; {stopped} run(s) stopped at the cap (not in these numbers)" if stopped else ""))
    matched_cost(rows)


def matched_cost(rows):
    """Review 2026-11-23: compare at comparable computational cost. For each SMC population size, NRPT's cold-rung
    occupancy from the first K production sweeps, K such that NRPT's warmup + K sweeps use about SMC's mean leapfrog
    steps (SMC's count is approximate: M x (pilot mean L + (P - 1) x selected mean L) per stage). Error measure: the
    root-mean-square occupancy error over the independent runs, every run listed."""
    nrpt_all = [r for r in rows if r["method"].startswith("nrpt") and "cold_history" in r]
    if not nrpt_all:
        return
    longest = max({r["method"] for r in nrpt_all}, key=lambda m_: max(len(r["cold_history"]) for r in nrpt_all
                                                                       if r["method"] == m_))
    nrpt = sorted([r for r in nrpt_all if r["method"] == longest], key=lambda r: r["seed"])     # truncated per match
    true = nrpt[0]["occupancy_true"]
    rmse = lambda x: float(np.sqrt(np.mean((np.asarray(x) - true) ** 2)))
    full = [r["occupancy"] for r in nrpt]
    print(f"\n== matched cost (exact occupancy {true}); NRPT full run ({len(nrpt[0]['cold_history'])} production "
          f"sweeps, mean steps {np.mean([r['steps'] for r in nrpt]):.3g}): RMS error {rmse(full):.3f}")
    for meth in sorted({r["method"] for r in rows if not r["method"].startswith("nrpt")}):
        sm_ = [r for r in rows if r["method"] == meth and r.get("status") == "done"]
        n_stop = sum(1 for r in rows if r["method"] == meth and r.get("status", "done") != "done")
        if n_stop:
            print(f"  {meth}: {n_stop} run(s) stopped at the budget cap: no cost comparison (a median over the finished "
                  f"runs alone would be biased toward the cheap ones)")
            continue
        if not sm_:
            continue
        S_M = float(np.mean([r["steps_approx"] for r in sm_]))
        occ_n, ks = [], []
        for r in nrpt:
            K = int(np.clip(np.floor((S_M - r["warmup_steps"]) / r["prod_steps_per_sweep"]), 0,
                            len(r["cold_history"])))
            ks.append(K)
            occ_n.append(float(np.mean(r["cold_history"][:K])) if K > 0 else np.nan)
        occ_s = [r["occupancy"] for r in sm_]
        print(f"  {meth}: mean steps ~{S_M:.3g}; occupancy {np.round(occ_s, 3).tolist()}, RMS error "
              f"{rmse(occ_s):.3f}")
        print(f"  NRPT at that leapfrog count (supplementary): production sweeps {ks}; occupancy "
              f"{[None if np.isnan(x) else round(x, 3) for x in occ_n]}, RMS error "
              f"{rmse([x for x in occ_n if np.isfinite(x)]) if np.any(np.isfinite(occ_n)) else float('nan'):.3f}"
              + (" (SMC cost below NRPT's warmup for some seeds)" if np.any(np.asarray(ks) == 0) else "")
              + (" (SMC cost above NRPT's whole run for some seeds: NRPT's full length used)"
                 if any(k == len(r["cold_history"]) for k, r in zip(ks, nrpt)) else ""))
        # the practical comparison (review): measured elapsed time incl. adaptation; medians over runs (a process's
        # first run of each method also pays compilation)
        if not all("warmup_s" in r for r in nrpt):
            print("  elapsed-time match: NRPT results lack measured warmup / production times (written before "
                  "2026-11-23's update): delete nrpt_*.json and rerun `run --what nrpt` (~10 min)")
            continue
        T_M = float(np.median([r["wall_s"] for r in sm_]))
        w_med = float(np.median([r["warmup_s"] for r in nrpt]))
        p_med = float(np.median([r["prod_s_per_sweep"] for r in nrpt]))
        K = int(np.clip(np.floor((T_M - w_med) / p_med), 0, len(nrpt[0]["cold_history"])))
        occ_t = [float(np.mean(r["cold_history"][:K])) if K > 0 else np.nan for r in nrpt]
        print(f"  ELAPSED-TIME MATCH: {meth} median wall {T_M:.0f} s; NRPT median warmup {w_med:.0f} s + "
              f"{p_med * 1e3:.1f} ms per production sweep -> {K} sweeps; NRPT occupancy "
              f"{[None if np.isnan(x) else round(x, 3) for x in occ_t]}, RMS error "
              + (f"{rmse(occ_t):.3f}" if K > 0 else "n/a (SMC took less than NRPT's warmup)")
              + (" (NRPT's full length: SMC took longer than the whole NRPT run)"
                 if K == len(nrpt[0]["cold_history"]) else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("probe", "run", "report"))
    ap.add_argument("--what", nargs="+", default=["nrpt", "smc"], choices=["nrpt", "smc"])
    ap.add_argument("--out", default=os.path.join(os.getcwd(), "transition_weighting_screen"))
    ap.add_argument("--probe-budget-s", type=float, default=300.0, help="probe: wall cap per SMC run (cost only)")
    ap.add_argument("--production", type=int, default=PROD_NRPT, help="NRPT production sweeps (label nrpt<P>)")
    ap.add_argument("--tolerance", type=float, default=None,
                    help="report: occupancy tolerance for the 'within' count (the user's; none agreed yet)")
    ap.add_argument("--chain-length", type=int, default=None,
                    help="SMC: a fixed chain length P (controlled experiment); default: the adaptive rule")
    ap.add_argument("--M", type=int, nargs="+", default=list(SMC_M), help="SMC population sizes (seeds M)")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS), help="run seeds (default all five)")
    ap.add_argument("--smc-budget-min", type=float, default=10.0,
                    help="wall cap per SMC run in minutes (a budget, not a statistical setting; a run hitting it is "
                         "reported as stopped with the beta reached)")
    args = ap.parse_args()
    {"probe": probe_timing, "run": run, "report": report}[args.step](args)


if __name__ == "__main__":
    main()
