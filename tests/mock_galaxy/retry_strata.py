"""CPU-only follow-up to the five-way replay (`calibration_screen.py --replay-retry`, history 2026-12-20).

Reads `calibration_screen.pkl` and `calibration_retry.pkl` and runs no transitions. Two descriptive checks:

1. Unrescued first-stage runaways of the retry arm by cause:
   - not eligible (original step <= the cap, so there was no retry),
   - retry failed (diverged, collision cap or inadmissible),
   - retry completed and was rejected, split by whether the ghost ran away.
   Prints two counts against the screen's tolerable rate and sigma:
   - current: first-stage runaways not rescued (the replay's count; the driver's before 2026-12-20c),
   - like-for-like: the final trajectory itself failed (ineligible runaways + failed retries), as the capped arm counts;
     the driver's validation from 2026-12-20c (user 2026-12-20; it counts the collision cap and energy flag only).
2. Each arm's runaway rate, realised acceptance and movement per scheduled leap by validation curvature stratum
   (the screen's lambda terciles and stiff / beyond-coverage flags, same definitions). The replay did not save the
   summaries' variances, so movement is a ratio to the capped arm on the same states, momenta and uniforms, per
   collective summary (median and range over summaries); the variances cancel.

Validation states of different blocks overlap (each block's sample runs to the end of the chain), so pooled numbers
are descriptive. Realised accepts use one uniform per transition (noisy, paired across arms). This locates where the
arms move; it cannot establish mixing, efficiency per GPU second or G4.

Run on the server (needs the pickles and spased.dev; forced to CPU, no GPU job):
    python tests/mock_galaxy/retry_strata.py [--detail]
"""

import argparse
import os
import pickle
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ("uncapped", "capped", "retry", "fixed", "adaptive")


def runaway_of(arm, x):
    """Each arm's runaway flag as the replay printed it (the definitions differ; see the module docstring)."""
    if arm == "retry":
        d = x["diagnostics"]
        return np.asarray(d["num1"], bool) & ~np.asarray(d["take"], bool)
    return np.asarray(x["runaway"], bool)


def retry_causes(d):
    """Check 1 for one block: counts of first-stage runaways by what happened to them, and the two runaway counts."""
    num1, elig, take = (np.asarray(d[k], bool) for k in ("num1", "elig", "take"))
    failed = elig & (np.asarray(d["div"], bool) | np.asarray(d["cap"], bool) | ~np.asarray(d["adm"], bool))
    ghost_ran = np.asarray(d["gdiv"], bool) | np.asarray(d["gcap"], bool) | ~np.asarray(d["gadm"], bool)
    if np.any(take & ~(elig & ~failed)):
        raise SystemExit("retry record inconsistent: an accepted retry that was not eligible or did not complete")
    rejected = num1 & elig & ~take & ~failed
    return dict(n=len(num1), first=int(num1.sum()), rescued=int((num1 & take).sum()),
                ineligible=int((num1 & ~elig).sum()), retry_failed=int((num1 & failed).sum()),
                rejected_ghost_ran=int((rejected & ghost_ran).sum()), rejected_ghost_ok=int((rejected & ~ghost_ran).sum()),
                retry_failed_any=int(failed.sum()), eligible=int(elig.sum()),
                current=int((num1 & ~take).sum()), like_for_like=int(((num1 & ~elig) | failed).sum()))


def strata(rec, resid_tol):
    """The screen's strata for one block (same definitions as calibration_screen.py). Returns [(label, mask)]."""
    lam, rv = np.asarray(rec["lam_val"], float), np.asarray(rec["resid_val"], float)
    okv = np.isfinite(lam) & (rv <= resid_tol)
    stiff, beyond = np.asarray(rec["stiff"], bool), np.asarray(rec["beyond"], bool)
    terc = np.quantile(lam[okv], [1 / 3, 2 / 3]) if okv.sum() >= 3 else [np.nan, np.nan]
    out = [("all", np.ones(len(lam), bool)), ("lambda low", okv & (lam <= terc[0])),
           ("lambda mid", okv & (lam > terc[0]) & (lam <= terc[1])), ("lambda high", okv & (lam > terc[1])),
           ("stiff", stiff), ("beyond coverage", beyond), ("eigenpair unresolved", ~okv)]
    return [(lab, m) for lab, m in out if m.any()]


def movement(x, m):
    """Per-summary realised movement per scheduled leap over the states in m (variances omitted: they cancel in ratios)."""
    acc = np.asarray(x["accepted"], bool)[m]
    dA = np.asarray(x["dA"], float)[m]
    L = np.asarray(x["L"], float)[m]
    contrib = np.where(acc[:, None], np.where(np.isfinite(dA), dA, 0.0) ** 2, 0.0)
    return contrib.sum(axis=0) / L.sum()


def ratio_summary(num, den):
    """Median and range over collective summaries of num / den, summaries without capped movement left out."""
    ok = den > 0
    if not ok.any():
        return np.nan, np.nan, np.nan
    r = num[ok] / den[ok]
    return float(np.median(r)), float(r.min()), float(r.max())


def analyse(screen, retry, verdict, detail=False):
    """Both checks. ``verdict(k, n)`` returns the screen's rate verdict string ("pass" / "unresolved" / "fail")."""
    args = screen["args"]
    resid_tol = args["resid_tol"]
    screen_by = {(r["run"], r["block"]): r for r in screen["records"] if "eps_cap" in r}
    keys = [k for k in retry["records"] if k in screen_by]
    if not keys:
        raise SystemExit("no block appears in both pickles")
    missing = sorted(set(screen_by) - set(retry["records"]))
    if missing:
        print(f"blocks in the screen without a replay record (skipped): {missing}")

    print("Check 1. Retry arm: first-stage runaways by outcome; two runaway counts against the screen's rate "
          f"({args['max_runaway']} at {args['sigma']} sigma)")
    print(f"{'block':16s} {'1st':>4s} {'rescued':>7s} {'no retry':>8s} {'retry failed':>12s} "
          f"{'rej, ghost ran':>14s} {'rej, ghost ok':>13s} | {'current':>11s} {'like-for-like':>17s} | retry failed / eligible")
    tot = {}
    verdicts = {"current": [], "like_for_like": []}
    for key in keys:
        rr = retry["records"][key]
        if not np.array_equal(np.asarray(rr["val_idx"]), np.asarray(screen_by[key]["val_idx"])):
            raise SystemExit(f"{key}: validation states differ between the pickles")
        c = retry_causes(rr["arms"]["retry"]["diagnostics"])
        for k_, v in c.items():
            tot[k_] = tot.get(k_, 0) + v
        vc, vl = verdict(c["current"], c["n"]), verdict(c["like_for_like"], c["n"])
        verdicts["current"].append(vc)
        verdicts["like_for_like"].append(vl)
        print(f"{key[0] + ' ' + str(key[1]):16s} {c['first']:4d} {c['rescued']:7d} {c['ineligible']:8d} "
              f"{c['retry_failed']:12d} {c['rejected_ghost_ran']:14d} {c['rejected_ghost_ok']:13d} | "
              f"{c['current']:3d} {vc:>7s} {c['like_for_like']:3d} {vl:>13s} | {c['retry_failed_any']}/{c['eligible']}")
    print(f"{'total':16s} {tot['first']:4d} {tot['rescued']:7d} {tot['ineligible']:8d} {tot['retry_failed']:12d} "
          f"{tot['rejected_ghost_ran']:14d} {tot['rejected_ghost_ok']:13d} | {tot['current']:3d} {'':7s} "
          f"{tot['like_for_like']:3d} {'':13s} | {tot['retry_failed_any']}/{tot['eligible']}")
    for k_, v in verdicts.items():
        print(f"  verdicts, {k_.replace('_', '-')}: " + ", ".join(f"{s} {v.count(s)}" for s in ("pass", "unresolved", "fail")))

    print("\nCheck 2. By validation curvature stratum, per arm: runaway % / accepted % / movement per leap relative to "
          "capped on the same states (median [min-max] over collective summaries)")
    pooled = {}
    for key in keys:
        rr, sr = retry["records"][key], screen_by[key]
        arms = rr["arms"]
        rows = []
        for lab, m in strata(sr, resid_tol):
            ref = movement(arms["capped"], m)
            cells = []
            for arm in ARMS:
                x = arms[arm]
                run_pct = 100 * runaway_of(arm, x)[m].mean()
                acc_pct = 100 * np.asarray(x["accepted"], bool)[m].mean()
                med, lo, hi = ratio_summary(movement(x, m), ref)
                cells.append((run_pct, acc_pct, med, lo, hi))
                pooled.setdefault((lab, arm), []).append((m.sum(), run_pct, acc_pct, med))
            rows.append((lab, int(m.sum()), cells))
        if detail:
            print(f"\n{key[0]} block {key[1]} (screen {sr['verdict']}, eps_cap {sr['eps_cap']:.4g}, "
                  f"stiff {int(np.sum(sr['stiff']))}, beyond coverage {int(np.sum(sr['beyond']))})")
            print(f"  {'stratum':20s} {'n':>4s}  " + "  ".join(f"{a:>22s}" for a in ARMS))
            for lab, n, cells in rows:
                print(f"  {lab:20s} {n:4d}  " + "  ".join(
                    f"{r_:4.0f} /{a_:4.0f} / {md:5.2f} [{lo:.2f}-{hi:.2f}]".rjust(22) for r_, a_, md, lo, hi in cells))

    print(f"\nPooled over {len(keys)} blocks (overlapping states; blocks with the stratum): median over blocks of the "
          "runaway % / accepted % / median movement ratio to capped")
    labels = []
    for lab, _ in pooled:
        if lab not in labels:
            labels.append(lab)
    print(f"  {'stratum':20s} {'blocks':>6s} {'states':>6s}  " + "  ".join(f"{a:>18s}" for a in ARMS))
    for lab in labels:
        cells, nb, ns = [], 0, 0
        for arm in ARMS:
            v = np.array(pooled[(lab, arm)], float)
            nb, ns = len(v), int(v[:, 0].sum())
            cells.append(f"{np.median(v[:, 1]):4.0f} /{np.median(v[:, 2]):4.0f} / {np.nanmedian(v[:, 3]):5.2f}")
        print(f"  {lab:20s} {nb:6d} {ns:6d}  " + "  ".join(f"{c_:>18s}" for c_ in cells))
    print("\nDescriptive only: it locates where each arm moves. Mixing, GPU time and G4 need end-to-end runs.")
    return dict(totals=tot, verdicts=verdicts, pooled=pooled)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--detail", action="store_true", help="print the per-block strata tables too")
    a = p.parse_args()
    os.environ.setdefault("JAX_PLATFORMS", "cpu")   # one GPU job at a time: this script needs no GPU
    from spased.dev import step_calibration as sc
    with (HERE / "calibration_screen.pkl").open("rb") as f:
        screen = pickle.load(f)
    with (HERE / "calibration_retry.pkl").open("rb") as f:
        retry = pickle.load(f)
    args = screen["args"]
    print(f"Replay protocol {retry['protocol']}, driver {retry['version']}, dtype {retry['dtype']}")
    analyse(screen, retry, lambda k, n: sc.rate_verdict(k, n, args["max_runaway"], args["sigma"])[0], a.detail)


if __name__ == "__main__":
    main()
