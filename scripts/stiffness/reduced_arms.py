"""Stage (e) of todo/stiffness_remedy_design.md: the three arms on the reduced mock (§ 5.2) against the dynesty reference.
GPU; resumable. Needs reduced_mock.py --generate / --fit (the user-confirmed scene, stages 1-3 in
tests/mock_galaxy/fitting_reduced/) and dynesty_reference.py --target reduced with a passing dynesty_status.json.

    python scripts/stiffness/reduced_arms.py preflight     # lambda spread over the reference draws; stiff occupancy
    python scripts/stiffness/reduced_arms.py timing        # matched total-time production lengths
    python scripts/stiffness/reduced_arms.py control       # the filling control from one frozen state
    python scripts/stiffness/reduced_arms.py run
    python scripts/stiffness/reduced_arms.py score

Arms and settings as toy_arms.py (``common.settings``); the start and V's reference = stage 3's best start. Reference:
the independent dynesty runs (equal-weight resamples), their between-run scatter as the reference uncertainty; the
score refuses without a passing status (funnel-validated workflow, the NRPT target matched, consistent runs).
Summaries: tau, logzsol, the three map means, the tage and dust2 broad contrasts (top minus bottom half, left minus
right half of the grid) and pixel (0, 0); "stiff occupancy" = tau < 1 (the stiffness peak of the 2026-12-18 tau check
is at tau 0.5-0.7; a reporting indicator, not a tuning input).
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "mock_galaxy"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
WD = ROOT / "tests" / "mock_galaxy" / "fitting_reduced"
OUT = WD / "arms"
ARMS = ["none", "capped", "retry"]
SEEDS = [1, 2, 3, 4]
COLLECTIVE = ("tau", "logzsol", "logmass mean", "tage mean", "dust2 mean", "tage top-bottom", "dust2 top-bottom")


def build():
    from spased.fitting import load_result
    from spased.dev import smc_mutation as sm
    from spased.dev import nrpt_physical as nr
    prepared = load_result(str(WD), 1)
    model = prepared.model
    ref = np.asarray(load_result(str(WD), 3).best_start, float)
    model.set_parameters(ref)
    t = sm.scene_target(prepared.observations, model, model.components, model.spatial_priors,
                        preconditioners="identity", slices=False)
    return nr, t, model, (lambda seed: ref.astype(np.float32))


def summ_fn(model):
    lay = model.layout

    def summ(X):
        X = np.atleast_2d(X)
        keys = ("tau", "logzsol", "logmass mean", "tage mean", "dust2 mean", "tage top-bottom", "tage left-right",
                "dust2 top-bottom", "dust2 left-right", "tage[0,0]", "dust2[0,0]")
        out = {k: [] for k in keys}
        for th in X:
            f = lay.unpack(th, xp=np)
            out["tau"].append(float(np.ravel(f["tau"])[0]))
            out["logzsol"].append(float(np.ravel(f["logzsol"])[0]))
            for m in ("logmass", "tage", "dust2"):
                out[f"{m} mean"].append(float(np.mean(f[m])))
            for m in ("tage", "dust2"):
                a = np.asarray(f[m], float)
                h, w = a.shape[0] // 2, a.shape[1] // 2
                out[f"{m} top-bottom"].append(float(a[:h].mean() - a[-h:].mean()))
                out[f"{m} left-right"].append(float(a[:, :w].mean() - a[:, -w:].mean()))
                out[f"{m}[0,0]"].append(float(a[0, 0]))
        return {k: np.asarray(v) for k, v in out.items()}
    return summ


def reference_groups(fingerprint=None):
    """The dynesty runs named by a passing ``dynesty_status.json`` (exactly its distinct seeds, each file's sha1 as
    recorded, the reference script's version and, when given, the model fingerprint); (groups, None) or (None, why)."""
    import hashlib
    import dynesty_reference as dr
    sp = WD / "dynesty_status.json"
    if not sp.exists():
        return None, f"no {sp}: the reference cannot support an accuracy verdict"
    st = json.loads(sp.read_text())
    if not st.get("passed", False):
        return None, f"{sp} did not pass"
    seeds = list(st.get("seeds") or [])
    files = st.get("files") or {}
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        return None, f"{sp}: seeds {seeds} (two or more distinct seeds needed)"
    if st.get("version") != dr.REFERENCE_VERSION:
        return None, f"{sp}: written by reference script {st.get('version')} (now {dr.REFERENCE_VERSION})"
    if fingerprint is not None and st.get("fingerprint") != fingerprint:
        return None, f"{sp}: made for another model (fingerprint differs: grid, scale, priors or start changed)"
    groups = []
    for sd in seeds:
        fp = WD / f"dynesty_reduced_seed{sd}.npz"
        if not fp.exists():
            return None, f"{fp} missing"
        if files.get(str(sd)) != hashlib.sha1(fp.read_bytes()).hexdigest():
            return None, f"{fp} differs from the verified run (sha1)"
        groups.append(np.load(fp)["equal"])
    return groups, None


def preflight():
    import common
    nr, t, model, _ = build()
    groups, why = reference_groups(model.fingerprint())
    if groups is None:
        print(why)
        return 1
    ref = np.concatenate(groups)
    lay = model.layout
    i_tau = int(np.where(np.array(lay.labels()) == "tau")[0][0])
    print(f"reference: {len(groups)} dynesty runs, {len(ref)} pooled equal-weight samples; occupancy tau < 1: "
          f"{np.mean(ref[:, i_tau] < 1):.3f}")
    idx = np.random.default_rng(1).choice(len(ref), min(256, len(ref)), replace=False)
    lam, res = common.lambda_spread(nr, t, ref, ref[idx], common.settings(nr, "none", 1))
    ok = res <= 1e-2
    print(f"lambda_max in a common M1 metric (the reference's moments at beta 1): 1 / 50 / 99% "
          f"{np.percentile(lam[ok], 1):.3g} / {np.median(lam[ok]):.3g} / {np.percentile(lam[ok], 99):.3g}; max / min "
          f"{lam[ok].max() / max(lam[ok].min(), 1e-30):.3g}; unresolved {int((~ok).sum())}; median at tau < 1 "
          f"{np.median(lam[ok & (ref[idx, i_tau] < 1)]) if np.any(ok & (ref[idx, i_tau] < 1)) else np.nan:.3g} vs "
          f"tau >= 1 {np.median(lam[ok & (ref[idx, i_tau] >= 1)]) if np.any(ok & (ref[idx, i_tau] >= 1)) else np.nan:.3g}")
    return 0


def timing():
    import common
    nr, t, _, init = build()
    common.timing(nr, t, init, OUT, ARMS)


def control():
    import common
    nr, t, _, init = build()
    common.fill_control(nr, t, init, OUT)


def run(cap_hours, arms, seeds):
    import time
    import common
    nr, t, _, init = build()
    lens = common.lengths(OUT, nr)
    t_end = time.time() + 3600 * float(cap_hours)
    for seed in seeds:
        for arm in arms:
            p = OUT / f"{arm}_seed{seed}.pkl"
            if lens.get(arm) is None:
                print(f"[reduced] {arm}: infeasible within the matched budget (timing.json): not run")
                continue
            s_ = common.settings(nr, arm, seed, lens[arm])
            if p.exists():
                st0 = nr.load_checkpoint(str(p))
                ok, why = common.checkpoint_matches(nr, st0, s_)
                if not ok:
                    print(f"[reduced] {p.name}: {why}: not this arm's run; move it away to rerun")
                    return 1
                if st0["status"] in ("done", "calibration unresolved"):
                    continue
            left = t_end - time.time()
            if left < 60:
                print("[reduced] the cap is spent; run again to continue")
                return 2
            print(f"[reduced] {p.name}: n_production {lens[arm]}; {left / 3600:.2f} h left")
            st = nr.run_nrpt(t, s_, init_theta=init(seed), checkpoint_path=str(p),
                             time_budget=left, verbose=1)
            print(f"[reduced] {p.name}: {st['status']}, {st['seconds'] / 3600:.2f} h")
            if st["status"] not in ("done", "calibration unresolved"):
                return 2
    return 0


def score():
    import common
    from scoring import score_run, print_table
    nr, t, model, _ = build()
    groups, why = reference_groups(model.fingerprint())
    if groups is None:
        print(f"UNRESOLVED: {why}")
        return 1
    summ = summ_fn(model)
    i_tau = int(np.where(np.array(model.layout.labels()) == "tau")[0][0])
    stiff = lambda X: np.asarray(X)[:, i_tau] < 1.0
    lens = common.lengths(OUT, nr)
    results, mech, stiffx = {}, {}, {}
    for seed in SEEDS:
        for arm in ARMS:
            p = OUT / f"{arm}_seed{seed}.pkl"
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
            results[(arm, seed)] = score_run(nr, st, summ, ref_groups=groups, stiff_fn=stiff, collective=COLLECTIVE)
            mech[(arm, seed)] = common.mechanism(nr, t, st)
            stiffx[(arm, seed)] = common.stiff_failures(nr, st, stiff)
    if not results:
        print("no finished runs")
        return 1
    print(f"reference: {len(groups)} dynesty runs (between-run scatter as its uncertainty)")
    table = print_table(results, list(next(iter(results.values()))["summaries"]),
                        expected=[(a, sd) for sd in SEEDS for a in ARMS])
    print("\nmechanism:")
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
