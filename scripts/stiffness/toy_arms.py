"""Stage (d) of todo/stiffness_remedy_design.md: the three arms on the bounded Gaussian funnel (§ 5.1), with the exact
reference. GPU; resumable; one job at a time. Order:

    python scripts/stiffness/toy_arms.py preflight     # reference occupancy, lambda spread in a common M1 metric
    python scripts/stiffness/toy_arms.py timing        # short runs per arm -> matched total-time production lengths
    python scripts/stiffness/toy_arms.py control       # the filling control from one frozen state
    python scripts/stiffness/toy_arms.py run           # arms none / capped / retry x seeds 1-4 at the precommitted lengths
    python scripts/stiffness/toy_arms.py score         # correctness vs the exact reference, efficiency, mechanism

Arms (design § 2): "none" (today's kernel), "capped" (capped step distribution), "retry" (single-retry DR-HMC); arm A's
mock settings (``common.settings``); calibration_on_fail "warn" (a run with a failed or unresolved calibration is
completed for diagnosis and reported as not eligible for the comparison). Starts: one exact prior draw per seed.
The score checks whether the baseline's failures concentrate in stiff states (``common.stiff_failures``: the stiff
failure rate's lower bound above the other states' upper bound, in every baseline run; review 2026-12-20: one failure
anywhere is not evidence of the mechanism); otherwise the efficiency comparison is labelled not attributable to the
stiffness mechanism and only correctness is read (the toy is not retuned afterwards). Aggregates use eligible runs only
(remedy arms need an explicit validation pass); the ranking is withheld when a prescribed run is missing, ineligible
or unresolved. Checkpoints and the timing are accepted only from this driver version with this arm's settings.
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "dev"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = Path(__file__).resolve().parent / "out" / "toy"
ARMS = ["none", "capped", "retry"]
SEEDS = [1, 2, 3, 4]
COLLECTIVE = ("s", "map mean", "broad mode")


def setup():
    from spased.dev import nrpt_physical as nr
    from nrpt_targets import funnel_target
    import funnel_reference as fr
    t = funnel_target()
    spec = t["truth"]["spec"]
    init = lambda seed: fr.prior_draws(spec, np.random.default_rng(1000 + seed), 1)[0].astype(np.float32)
    return nr, t, spec, fr, init


def path_of(arm, seed):
    return OUT / f"{arm}_seed{seed}.pkl"


def preflight():
    import common
    nr, t, spec, fr, _ = setup()
    ref, acc = fr.reference_draws(spec, np.random.default_rng(0), 20000)
    occ = [float(np.mean((ref[:, 0] >= a) & (ref[:, 0] < a + 1 / 3))) for a in (0, 1 / 3, 2 / 3)]
    print(f"funnel n {spec['n']} (d {spec['d']}), q {spec['q']}, w0 {spec['w0']}, kappa {spec['kappa']:.3f}, B {spec['B']}; "
          f"reference box acceptance {acc:.4f}; occupancy of s thirds " + " / ".join(f"{x:.3f}" for x in occ))
    idx = np.random.default_rng(1).choice(len(ref), 256, replace=False)
    lam, res = common.lambda_spread(nr, t, ref[:4000], ref[idx], common.settings(nr, "none", 1))
    ok = res <= 1e-2
    sv = ref[idx, 0]
    print(f"lambda_max in a common M1 metric (the reference's moments at beta 1), 256 reference states: 1 / 50 / 99% "
          f"{np.percentile(lam[ok], 1):.3g} / {np.median(lam[ok]):.3g} / {np.percentile(lam[ok], 99):.3g}; max / min "
          f"{lam[ok].max() / max(lam[ok].min(), 1e-30):.3g}; unresolved {int((~ok).sum())}")
    for a in (0, 1 / 3, 2 / 3):
        m = ok & (sv >= a) & (sv < a + 1 / 3)
        print(f"  s in [{a:.2f}, {a + 1 / 3:.2f}): lambda_max median {np.median(lam[m]):.3g} ({m.sum()} states)")
    print("Reading (design § 5.1): reference mass at both ends and a wide lambda spread are needed; whether the "
          "baseline meets failures is read from the runs (score: mechanism).")


def timing():
    import common
    nr, t, _, _, init = setup()
    common.timing(nr, t, init, OUT, ARMS)


def control():
    import common
    nr, t, _, _, init = setup()
    common.fill_control(nr, t, init, OUT)


def run(cap_hours, arms, seeds):
    import time
    import common
    nr, t, _, _, init = setup()
    lens = common.lengths(OUT, nr)
    t_end = time.time() + 3600 * float(cap_hours)
    for seed in seeds:
        for arm in arms:
            p = path_of(arm, seed)
            if lens.get(arm) is None:
                print(f"[toy] {arm}: infeasible within the matched budget (timing.json): not run")
                continue
            s_ = common.settings(nr, arm, seed, lens[arm])
            if p.exists():
                st0 = nr.load_checkpoint(str(p))
                ok, why = common.checkpoint_matches(nr, st0, s_)
                if not ok:
                    print(f"[toy] {p.name}: {why}: not this arm's run; move it away to rerun")
                    return 1
                if st0["status"] in ("done", "calibration unresolved"):
                    continue
            left = t_end - time.time()
            if left < 60:
                print("[toy] the cap is spent; run again to continue")
                return 2
            print(f"[toy] {p.name}: n_production {lens[arm]}; {left / 3600:.2f} h left")
            st = nr.run_nrpt(t, s_, init_theta=init(seed), checkpoint_path=str(p),
                             time_budget=left, verbose=1)
            print(f"[toy] {p.name}: {st['status']}, {st['seconds'] / 3600:.2f} h")
            if st["status"] not in ("done", "calibration unresolved"):
                return 2
    return 0


def score():
    import common
    from scoring import score_run, print_table
    nr, t, spec, fr, _ = setup()
    ref, _ = fr.reference_draws(spec, np.random.default_rng(0), 20000)
    summ = lambda X: fr.summaries(spec, X)
    stiff = lambda X: np.asarray(X)[:, 0] >= 2 / 3
    lens = common.lengths(OUT, nr)
    results, mech, stiffx = {}, {}, {}
    for seed in SEEDS:
        for arm in ARMS:
            p = path_of(arm, seed)
            if not p.exists():
                continue
            if lens.get(arm) is None:
                print(f"{p.name}: the arm is infeasible within the matched budget: not scored")
                continue
            st = nr.load_checkpoint(str(p))
            ok, why = common.checkpoint_matches(nr, st, common.settings(nr, arm, seed, lens[arm]))
            if not ok:
                print(f"{p.name}: {why}: not scored")
                continue
            if st["status"] != "done":
                print(f"{p.name}: {st['status']} (diagnostics kept; not eligible)")
                if not (st.get("prod") or {}).get("V"):
                    continue
            results[(arm, seed)] = score_run(nr, st, summ, ref=ref, stiff_fn=stiff, collective=COLLECTIVE)
            mech[(arm, seed)] = common.mechanism(nr, t, st)
            stiffx[(arm, seed)] = common.stiff_failures(nr, st, stiff)
    if not results:
        print("no finished runs")
        return 1
    table = print_table(results, list(next(iter(results.values()))["summaries"]),
                        expected=[(a, sd) for sd in SEEDS for a in ARMS])
    print("\nmechanism (design § 5.1):")
    for k, m in sorted(mech.items()):
        common.print_mechanism(f"{k[0]} seed {k[1]}", m)
    print("\ncold-rung failures by entering state (stiff label of the scoring) per run:")
    for k, v in sorted(stiffx.items()):
        print(f"  {k[0]} seed {k[1]}: stiff {v['stiff'][0]}/{v['stiff'][1]}, other {v['other'][0]}/{v['other'][1]}; "
              f"concentrated in stiff states: {v['exercised']}")
    base = [v["exercised"] for (a, _), v in stiffx.items() if a == "none"]
    exercised = (True if base and all(x is True for x in base) else False if base and all(x is False for x in base)
                 else None)
    print(f"\nbaseline failures concentrated in stiff states (every baseline run): {exercised}: "
          + ("efficiency differences can be read against this mechanism" if exercised else
             "the efficiency comparison is NOT attributable to the stiffness mechanism: read correctness only"))
    with open(OUT / "scores.pkl", "wb") as f:
        pickle.dump({"results": results, "mechanism": mech, "stiff_failures": stiffx, "exercised": exercised,
                     "table": table}, f)
    print(f"scores saved to {OUT / 'scores.pkl'}")
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["preflight", "timing", "control", "run", "score"])
    p.add_argument("--cap-hours", type=float, default=3.0)
    p.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    a = p.parse_args()
    rc = {"preflight": preflight, "timing": timing, "control": control, "score": score}.get(
        a.action, lambda: run(a.cap_hours, a.arms, a.seeds))()
    raise SystemExit(rc or 0)


if __name__ == "__main__":
    main()
