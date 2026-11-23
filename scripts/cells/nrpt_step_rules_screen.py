"""Stage-2 CPU screen of NRPT's step rule (todo/nrpt_shared_kernel.md § Review 2026-11-23; settings by the user and
the review, 2026-11-23).

Variants: ``buchholz`` (D2: the tuned half draws (eps, L) from the pilot's categorical distribution; production from
the last pilot), ``da090`` / ``da085`` (dual averaging of eps only toward 0.90 / 0.85; L keeps the pilot-learned
distribution; the last round runs in full, its second half being the calibration). Targets: ``lin`` (the
linear-Gaussian grid of test_scalable_metric, exact moments) and ``trans`` (tests/dev/nrpt_targets.py: a two-component
likelihood whose narrow component's weight rises steeply toward beta = 1; exact beta = 1 occupancy 0.3; the cold rungs
start in the other component). 5 seeds per variant, the same seed ids for every variant (user: 5). Method settings are
the driver's defaults; only the schedule (n_rounds R, production 2^R), the stored cold states (every sweep) and the
checkpointing are screen settings. Budget: <= 30 min in all including compilation (user).

Order (review: size the schedule from timings BEFORE looking at any statistical result):
  1. ``probe``  one Buchholz run per target at a small schedule (compilation), a second one (cost per sweep after
     compilation), then the projected total for R = 5..10 and the largest R within the budget. No statistics shown.
  2. ``run --rounds R``  all runs (resumable: finished runs are skipped), one JSON per run in --out. If R must be
     small, drop ``da085`` first (review priority: Buchholz vs DA-0.90), not the run length.
  3. ``report``  per target and variant: every seed, then mean and sd over seeds. Basic correctness checks (user,
     the existing test tolerances): |z| < 0.5 of the true posterior sd for every coordinate's mean, sd ratio 0.6-1.5;
     they are not equivalence tests. Occupancy (trans): the observed fraction, its error and its z with the
     indicator's own ESS (batch-means tau), reported, no threshold.

  JAX_PLATFORMS=cpu python scripts/cells/nrpt_step_rules_screen.py probe
  JAX_PLATFORMS=cpu python scripts/cells/nrpt_step_rules_screen.py run --rounds 7
  python scripts/cells/nrpt_step_rules_screen.py report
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
VARIANTS = {"buchholz": dict(step_rule="buchholz"),
            "da090": dict(step_rule="dual_averaging", target_accept=0.90),
            "da085": dict(step_rule="dual_averaging", target_accept=0.85)}
TARGETS = ("lin", "trans")


def _targets():
    from test_scalable_metric import _linear_grid_target
    from nrpt_targets import transition_target
    lin = _linear_grid_target(tag="screen_lin")
    tr = transition_target(tag="screen_trans")
    return {"lin": (lin, np.asarray(lin["truth"]["mean"], np.float32)),
            "trans": (tr, np.asarray(tr["truth"]["component_means"][0], np.float32))}   # cold rungs start in comp 1


def _settings(variant, seed, R, n_prod):
    from spased.dev import nrpt_physical as nr
    return nr.NRPTSettings(n_rounds=int(R), n_production=int(n_prod), keep_every=1, checkpoint_every=10 ** 9,
                           seed=int(seed), **VARIANTS[variant])


def _sweeps(variant, R):
    """Sweeps of one run: warmup (Buchholz: rounds 1..R-1 + the last pilot half; DA: rounds 1..R) + production 2^R."""
    warm = (2 ** R - 2) + 2 ** (R - 1) if variant == "buchholz" else 2 ** (R + 1) - 2
    return warm + 2 ** R


def one_run(t, init, target_name, variant, seed, R):
    from spased.dev import nrpt_physical as nr
    from spased.dev.smc_mutation import tau_geyer_ims, tau_tukey_hanning
    s = _settings(variant, seed, R, 2 ** R)
    t0 = time.time()
    st = nr.run_nrpt(t, s, init_theta=init, verbose=0, progress=False)
    wall = time.time() - t0
    rep = nr.nrpt_report(st, t, verbose=False)
    tr = t["truth"]
    cold = np.stack(st["prod"]["cold"]).astype(np.float64)
    z = (cold.mean(0) - tr["mean"]) / tr["sd"]
    sdr = cold.std(0) / tr["sd"]
    steps = sum(r_["time"]["pilot"]["steps"] + r_["time"]["tuned"]["steps"] for r_ in st["rounds"]) + \
        st["prod"]["time"]["steps"]
    ess = {nm: v["ess"] for nm, v in rep["cold"].items()}
    ess_min = float(np.nanmin(list(ess.values())))
    out = {"target": target_name, "variant": variant, "seed": seed, "R": R, "wall_s": wall,
           "warmup_s": rep["warmup_hours"] * 3600, "production_s": rep["production_hours"] * 3600, "steps": steps,
           "N": len(st["betas"]), "Lambda_production": rep["Lambda"],
           "max_abs_z": float(np.max(np.abs(z))), "z": z.tolist(), "sd_ratio_min": float(sdr.min()),
           "sd_ratio_max": float(sdr.max()),
           "checks_pass": bool(np.all(np.abs(z) < 0.5) and np.all((sdr > 0.6) & (sdr < 1.5))),
           "ess_min": ess_min, "ess": ess, "ess_min_per_s": ess_min / wall, "ess_min_per_kstep": 1e3 * ess_min / steps,
           "acc_prob_median": float(np.nanmedian(rep["acc_prob"][1:])),
           "mean_T_median": float(np.nanmedian(rep["mean_T"][1:])),
           "movement_median": float(np.nanmedian(rep["movement"][1:])),
           "energy_div": rep["energy_div"], "cap": rep["cap"], "round_trips": rep["round_trips"]}
    if target_name == "trans":
        from nrpt_targets import component_two
        ind = component_two(cold, tr).astype(np.float64)
        occ = float(ind.mean())
        taus = [tau_geyer_ims(ind[None, :]), tau_tukey_hanning(ind[None, :]), nr.tau_batch_means(ind)]
        taus = [x for x in taus if np.isfinite(x) and x > 0]
        ess_i = len(ind) / (2 * max(taus)) if taus else np.nan
        se = np.sqrt(tr["p2"] * (1 - tr["p2"]) / ess_i) if np.isfinite(ess_i) else np.nan
        out.update(occupancy=occ, occupancy_true=tr["p2"], occupancy_error=occ - tr["p2"], occupancy_ess=ess_i,
                   occupancy_z=(occ - tr["p2"]) / se if np.isfinite(se) and se > 0 else np.nan)
    return out


def _path(out, target_name, variant, seed, R):
    return os.path.join(out, f"{target_name}_{variant}_s{seed}_R{R}.json")


def probe(args):
    T = _targets()
    R0 = 5
    rows = {}
    for name, (t, init) in T.items():
        t0 = time.time()
        one_run(t, init, name, "buchholz", SEEDS[0], R0)
        first = time.time() - t0
        t0 = time.time()
        one_run(t, init, name, "buchholz", SEEDS[1], R0)
        second = time.time() - t0
        per = second / _sweeps("buchholz", R0)
        rows[name] = (first - second, per)
        print(f"[probe] {name}: compilation ~{first - second:.0f} s; {per * 1e3:.1f} ms per sweep after it "
              f"(R {R0}; the ladder may grow a little at larger R)")
    print(f"[probe] projected total for {len(SEEDS)} seeds x {len(args.variants)} variants x {len(T)} targets "
          f"(budget {args.budget_min:.0f} min, compilation once per target):")
    best = None
    for R in range(5, 11):
        tot = sum(rows[n][0] for n in T) + sum(len(SEEDS) * rows[n][1] * _sweeps(v, R) for n in T
                                               for v in args.variants)
        fits = tot <= 60 * args.budget_min
        best = R if fits else best
        print(f"  R {R:2d}: production {2 ** R:5d} sweeps, DA calibration {2 ** (R - 1):4d} steps; "
              f"~{tot / 60:5.1f} min {'(fits)' if fits else ''}")
    print(f"[probe] largest R within the budget: {best}. Fix R before running (review); if it is too small for "
          f"informative runs, drop da085 first (--variants buchholz da090).")


def run(args):
    os.makedirs(args.out, exist_ok=True)
    T = _targets()
    t_all = time.time()
    for name in TARGETS:
        t, init = T[name]
        for variant in args.variants:
            for seed in SEEDS:
                p = _path(args.out, name, variant, seed, args.rounds)
                if os.path.exists(p):
                    continue
                res = one_run(t, init, name, variant, seed, args.rounds)
                with open(p, "w") as f:
                    json.dump(res, f, default=float)
                print(f"[run] {name} {variant} seed {seed}: {res['wall_s']:.0f} s "
                      f"(elapsed {(time.time() - t_all) / 60:.1f} min)", flush=True)
    print(f"[run] done in {(time.time() - t_all) / 60:.1f} min; results in {args.out}")


def report(args):
    rows = []
    for fn in sorted(os.listdir(args.out)):
        if fn.endswith(".json"):
            with open(os.path.join(args.out, fn)) as f:
                rows.append(json.load(f))
    if not rows:
        print(f"no results in {args.out}")
        return
    cols = [("wall_s", "wall s", "{:.0f}"), ("steps", "steps", "{:.0f}"), ("N", "N", "{:.0f}"),
            ("Lambda_production", "Lambda", "{:.1f}"), ("round_trips", "trips", "{:.0f}"), ("max_abs_z", "max|z|", "{:.2f}"),
            ("sd_ratio_min", "sd lo", "{:.2f}"), ("sd_ratio_max", "sd hi", "{:.2f}"), ("ess_min", "ESSmin", "{:.0f}"),
            ("ess_min_per_s", "ESS/s", "{:.2f}"), ("ess_min_per_kstep", "ESS/kstp", "{:.2f}"),
            ("acc_prob_median", "acc p", "{:.2f}"), ("mean_T_median", "E[eL]", "{:.3f}"),
            ("movement_median", "move", "{:.3f}"), ("energy_div", "ediv", "{:.4f}"), ("cap", "cap", "{:.4f}")]
    occ_cols = [("occupancy", "occ", "{:.3f}"), ("occupancy_error", "occ err", "{:+.3f}"),
                ("occupancy_ess", "occ ESS", "{:.0f}"), ("occupancy_z", "occ z", "{:+.2f}")]
    w = 9

    def line(head, vals):
        return f"{head:>5s} " + " ".join(v.rjust(w) for v in vals)

    for name in TARGETS:
        for variant in VARIANTS:
            sel = sorted([r for r in rows if r["target"] == name and r["variant"] == variant], key=lambda r: r["seed"])
            if not sel:
                continue
            cc = cols + (occ_cols if name == "trans" else [])
            print(f"\n== {name} / {variant} (R {sel[0]['R']}): basic checks passed "
                  f"{sum(r['checks_pass'] for r in sel)} of {len(sel)}")
            print(line("seed", [lab for _, lab, _ in cc]))
            for r in sel:
                print(line(str(r["seed"]), [f.format(r[c]) for c, _, f in cc]))
            arr = {c: np.array([r[c] for r in sel], float) for c, _, _ in cc}
            warnings.simplefilter("ignore", RuntimeWarning)         # all-NaN columns (occupancy ESS at occ 0)
            print(line("mean", [f.format(np.nanmean(arr[c])) for c, _, f in cc]))
            if len(sel) > 1:
                print(line("sd", [f.format(np.nanstd(arr[c], ddof=1)) for c, _, f in cc]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("probe", "run", "report"))
    ap.add_argument("--rounds", type=int, default=None, help="n_rounds R (production 2^R); fixed after the probe")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--budget-min", type=float, default=30.0, help="total budget incl. compilation (user: 30)")
    ap.add_argument("--out", default=os.path.join(os.getcwd(), "nrpt_step_rules_screen"))
    args = ap.parse_args()
    if args.step == "run" and args.rounds is None:
        ap.error("run needs --rounds (from the probe)")
    {"probe": probe, "run": run, "report": report}[args.step](args)


if __name__ == "__main__":
    main()
