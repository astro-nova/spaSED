"""Reliability test 1, analysis: do four fresh NRPT fits of mock v2 (two dispersed starts x two seeds,
``repeat_runs.py``) recover the same posterior? One pasteable printout.

    python reproducibility.py                  # every finished run in fitting_repeat/
    python reproducibility.py --arm log-half-t --against log --sweeps 8192     # also a figure of both arms and the truth

Criterion (user + reviewer 2026-12-18; Vehtari et al. 2021): per predefined summary, R-hat = max(rank-normalised
split-R-hat, folded split-R-hat) over the four runs (``spased.fitting.diagnostics.split_rhat``), threshold 1.01,
supplemented by Monte Carlo errors. Readings fixed before the runs:
  - R-hat < 1.01, every run's tau profile resolved, consistent estimates  -> reproducibility supported;
  - R-hat >= 1.01 with resolved profiles (disagreement beyond reliable MC error) -> reproducibility failure;
  - a rising tau profile in any run, or too little precision           -> unresolved;
  - all runs agree on the same miss of the truth                        -> proceed to the reference-posterior test.
Pairwise differences (6 pairs x 16 summaries) are supporting diagnostics only: single 2-3 sigma gaps are expected.
Verdict (review 2026-12-20): G4 asks for consistency judged against the Monte Carlo errors as well as R-hat, and no
numerical pairwise criterion is agreed yet. The script therefore never prints an automatic PASS: with the R-hat rule
met on every summary the verdict is "PENDING REVIEW" with the largest pairwise differences listed for the reviewer;
R-hat >= 1.01 with resolved profiles is FAIL; anything else UNRESOLVED. A verdict at all needs every prescribed run
(``repeat_runs.json``, the seed offset applied): written by this driver version with ``repeat_runs.settings(seed, arm)``,
finished, eligible (step-ceiling arms: calibration resolved, validation passed), the full production length, and every
summary present in every run; otherwise the verdict is withheld.
Bulk / tail ESS use the batch-means tau per run (lesson 8: Geyer's estimator assumes reversibility, NRPT is not)
on the rank-normalised draws (bulk) and on the 5% / 95% quantile indicators (tail; the smaller of the two); tau is
the largest of the batch-length profile (the driver's convention), so the ESS is conservative (four AR(1) chains with
phi 0.9, 4,096 draws each: bulk 500 against the exact 862; R-hat 1.003, and 1.023 with one chain shifted 0.44 sd).
V is put on a common scale per run: chi^2 = chi^2_ref(start) - 2 V. The truth enters only the last section.
"""
import argparse
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from repeat_runs import ARMS  # noqa: E402
RHAT_MAX = 1.01                     # Vehtari et al. (2021), adopted by the user 2026-12-18


def tau_of(nr, x):
    x = np.asarray(x, np.float64)
    prof = nr.tau_profile(x)
    fin = [t for t in (prof["tau_max"], nr.tau_batch_means(x)) if np.isfinite(t) and t > 0]
    return (max(fin) if fin else np.nan), bool(prof["resolved"]), prof


def bulk_tail_ess(nr, X):
    """X (n_runs, n): bulk ESS on rank-normalised draws, tail ESS on the 5% / 95% indicators (batch-means tau)."""
    from scipy.special import ndtri
    from scipy.stats import rankdata
    R, n = X.shape
    z = ndtri((rankdata(X, method="average").reshape(X.shape) - 0.375) / (X.size + 0.25))
    bulk = sum(n / (2 * tau_of(nr, z[r])[0]) for r in range(R))
    tails = []
    for q in (0.05, 0.95):
        I = (X <= np.quantile(X, q)).astype(float)
        taus = [tau_of(nr, I[r])[0] for r in range(R)]
        tails.append(sum(n / (2 * t) for t in taus) if all(np.isfinite(taus)) else np.nan)
    return bulk, np.nanmin(tails) if np.isfinite(tails).any() else np.nan


def g4_reading(nr, split_rhat, X):
    """One summary's reading over runs ``X`` (n_runs, n): R-hat, resolved tau profiles, the largest pairwise mean
    difference in combined Monte Carlo errors (max |z|) and in posterior sd; reading "agree (R-hat)" / "DISAGREE" /
    "unresolved". The R-hat reading alone; the pairwise columns are for the reviewer."""
    rh = float(split_rhat(X))
    per = [tau_of(nr, x) for x in X]
    mc = [x.std(ddof=1) / np.sqrt(len(x) / (2 * t)) for x, (t, _, _) in zip(X, per)]
    zs, ds = [], []
    for i, j in itertools.combinations(range(len(X)), 2):
        d = X[j].mean() - X[i].mean()
        zs.append(abs(d) / np.hypot(mc[i], mc[j]))
        ds.append(abs(d) / np.sqrt(0.5 * (X[i].var(ddof=1) + X[j].var(ddof=1))))
    resolved = all(ok for _, ok, _ in per)
    reading = ("unresolved" if not (resolved and np.isfinite(rh)) else "agree (R-hat)" if rh < RHAT_MAX else "DISAGREE")
    return {"rhat": rh, "per": per, "max_z": float(max(zs)), "max_d": float(max(ds)), "resolved": resolved,
            "reading": reading}


def g4_overall(readings, complete):
    """The arm's verdict from the per-summary readings: None when withheld (incomplete), else "FAIL" (any DISAGREE),
    "UNRESOLVED" (any unresolved) or "PENDING REVIEW" (the R-hat rule met everywhere; never an automatic PASS)."""
    if not complete:
        return None
    v = [r["reading"] for r in readings.values()]
    return "FAIL" if "DISAGREE" in v else "UNRESOLVED" if "unresolved" in v else "PENDING REVIEW"


def kernel_quarters(st):
    P = st["prod"]
    N = len(st["betas"])
    acc = np.stack(P["acc"]).astype(float)[:, N - 1]
    cap = np.stack(P["cap"]).astype(float)
    cap = cap[:, N - 1] if cap.ndim == 2 else np.full(len(acc), np.nan)
    ed = np.stack(P["ediv"]).astype(float)
    ed = ed[:, N - 1] if ed.ndim == 2 else np.full(len(acc), np.nan)
    q = np.array_split(np.arange(len(acc)), 4)
    f = lambda x: " ".join(f"{x[i].mean():.2f}" for i in q)
    pil = st["rounds"][-1].get("pilot_acc_prob")
    pil = np.nan if pil is None else float(np.asarray(pil)[N - 1])
    return (f"cold acceptance {acc.mean():.2f} (pilot {pil:.2f}; quarters {f(acc)}), cap {cap.mean():.3f} "
            f"(quarters {f(cap)}), energy div {ed.mean():.3f} (quarters {f(ed)})")


def figure(arms, truth, path):
    """Every summary of every run, one arm above the other: median, 16-84% (thick) and 2.5-97.5% (thin); the truth."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors, ink, soft = ("#257de0", "#f47230"), "#191919", "#666666"
    plt.rcParams.update({"font.size": 9, "text.color": ink, "xtick.color": soft, "axes.edgecolor": "#d8d8d8"})
    names = [n for n in arms[0][1][0]["vals"]]
    fig, axes = plt.subplots(4, 4, figsize=(13, 8.5), layout="constrained")
    for ax, nm in zip(axes.flat, names):
        y, ticks = 0, []
        for (arm, runs), col in zip(arms, colors):
            for r in runs:
                q = np.percentile(np.asarray(r["vals"][nm], float), [2.5, 16, 50, 84, 97.5])
                ax.plot(q[[0, 4]], [y, y], color=col, lw=1)
                ax.plot(q[[1, 3]], [y, y], color=col, lw=4, solid_capstyle="round", label=arm if r is runs[0] else None)
                ax.plot(q[2], y, "o", ms=5, color="white", mec=col, mew=1.5, zorder=3)
                ticks.append((y, r["name"])); y -= 1
            y -= 0.6
        if nm in truth:
            ax.axvline(truth[nm], color=ink, lw=1.2, ls="--", label="truth")
        ax.set_yticks([t for t, _ in ticks], [n for _, n in ticks], fontsize=7, color=soft)
        ax.set_title(nm, loc="left", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper right", ncols=3, frameon=False)
    fig.suptitle(f"{path.parent.parent.name}, 18 x 18: posterior of each run (median, 68% and 95%)", x=0.01, ha="left")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"figure: {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mock", type=Path, default=HERE, help="the mock's folder, as given to repeat_runs.py")
    p.add_argument("--workdir", default=None, help="default: fitting_repeat/ in the mock's folder")
    p.add_argument("--arm", default="none", choices=ARMS,
                   help="which arm's four runs (repeat_runs.py --arm; design § 5.3)")
    p.add_argument("--sweeps", type=int, default=4096, help="as given to repeat_runs.py")
    p.add_argument("--seed-offset", type=int, default=0, help="as given to repeat_runs.py")
    p.add_argument("--against", default=None, choices=ARMS, help="a second arm of the same length to draw beside this one")
    a = p.parse_args()
    from astropy.io import fits
    from spased.fitting import load_result
    from spased.fitting.quantities import batch_fields, resolve_quantities, evaluate_quantities
    from spased.fitting.diagnostics import split_rhat
    from spased.dev import nrpt_physical as nr
    import generate_mock as gm
    from compare_arms import REPORT, regions, spatial_quantities
    from repeat_runs import settings as run_settings, run_path

    data = a.mock.resolve() / "data"
    wd = a.mock.resolve() / "fitting_repeat" if a.workdir is None else Path(a.workdir)
    side = json.loads((wd / "repeat_runs.json").read_text())
    model = load_result(str(wd), 1).model
    ny, nx = model.layout.grid_shape
    geo = json.load(open(data / "summary.json"))["config"]["sersic"]
    reg = regions(gm, geo, ny, nx)
    qs = resolve_quantities(model, REPORT, verbose=False)

    def load(arm):
        runs = []
        for r in side["runs"]:
            r = dict(r, seed=int(r["seed"]) + int(a.seed_offset))
            path = wd / run_path(r["start"], r["seed"], arm).name
            if not path.exists():
                print(f"missing: {path.name}")
                continue
            st = nr.load_checkpoint(str(path))
            want = run_settings(r["seed"], arm, a.sweeps)
            same = (st.get("version") == nr.VERSION and nr._without_recording(nr._with_defaults(st["settings"]))
                    == nr._without_recording(want.to_dict()))
            if not same:
                print(f"other driver version or settings: {path.name} ({st.get('version')}): not this arm's run")
                continue
            if st["status"] != "done":
                print(f"not finished: {path.name} ({st['status']}, {st['phase']})")
                continue
            if len(st["prod"]["V"]) != int(want.n_production):
                print(f"production length {len(st['prod']['V'])} != {want.n_production}: {path.name}")
                continue
            P = st["prod"]
            X = np.asarray(np.stack(P["cold"]), np.float64)
            sw = np.asarray(P.get("cold_sweep", np.arange(len(X))), int)
            vals = dict(zip(REPORT, evaluate_quantities(model, qs, X).T))
            vals.update(spatial_quantities(batch_fields(model, X), reg))
            vals["chi2 (common scale)"] = side["starts"][str(r["start"])]["chi2_ref"] - 2 * np.stack(P["V"])[:, -1][sw]
            runs.append(dict(name=f"s{r['start']}/seed{r['seed']}", st=st, rep=nr.nrpt_report(st, None, verbose=False),
                             vals=vals))
        return runs

    runs = load(a.arm)
    if len(runs) < 2:
        print("fewer than two finished runs")
        return
    print(f"=== {len(runs)} finished runs in {wd} (A and B excluded by design)")
    for r in runs:
        st, rep = r["st"], r["rep"]
        rd = (st.get("readiness") or [{}])[-1]
        tr, ce = rd.get("trend") or {}, rd.get("centre") or {}
        fin = np.asarray(st["prod"]["origin"][-1], int)
        print(f"{r['name']:12s} warmup {rep['warmup_hours']:.2f} h, production {rep['production_hours']:.2f} h; N "
              f"{len(st['betas'])}, Lambda {rep['Lambda']:.2f}, round trips {rep['round_trips']}; readiness "
              f"(diagnostic) trend {tr.get('sigma_overall', np.nan):.1f} sigma, centre {ce.get('sigma', np.nan):.1f} sigma "
              f"-> {rd.get('decision')}; lineages from start {int(np.sum(fin == 0))}/{len(fin)}")
        print(f"{'':12s} {kernel_quarters(st)}")
        if st.get("ceiling") is not None or st.get("calibration_warning"):
            va = st.get("validation") or {}
            bad = {k_: v_ for k_, v_ in enumerate(st["ceiling"]["status"]) if v_ not in (None, "ok")} if st.get("ceiling") else {}
            r["eligible"] = bool(va.get("pass_all", False) and not bad and not st.get("calibration_warning"))
            print(f"{'':12s} step ceiling {st['ceiling'].get('mode') if st.get('ceiling') else '-'}: calibration "
                  f"{'unresolved at ' + str(sorted(bad)) if bad else 'resolved'}; validation "
                  f"{'pass' if va.get('pass_all') else 'NOT PASSED'}; warnings {st.get('calibration_warning') or '-'}"
                  f" -> {'eligible' if r['eligible'] else 'NOT eligible for a G4 verdict (diagnostic only)'}")
        else:
            r["eligible"] = True

    names = list(runs[0]["vals"])
    n = min(len(r["vals"][names[0]]) for r in runs)
    print(f"\n=== per summary over {len(runs)} runs x {n} cold states (R-hat < {RHAT_MAX}; '<' a rising tau profile; "
          f"pairs: max |diff| in combined MC errors and in posterior sd)")
    print(f"{'summary':22s} {'R-hat':>6s} {'bulk':>6s} {'tail':>6s} {'pooled mean':>11s} {'sd':>8s}  "
          f"{'per-run mean (tau)':<58s} {'max|z|':>6s} {'max d/sd':>8s} reading")
    readings = {}
    for nm in names:
        X = np.stack([np.asarray(r["vals"][nm], np.float64)[:n] for r in runs])
        bulk, tail = bulk_tail_ess(nr, X)
        g = g4_reading(nr, split_rhat, X)
        readings[nm] = g
        per_s = " ".join(f"{x.mean():.4g}({t:.0f}{'' if ok else '<'})" for x, (t, ok, _) in zip(X, g["per"]))
        print(f"{nm:22s} {g['rhat']:6.3f} {bulk:6.0f} {tail:6.0f} {X.mean():11.4g} {X.std(ddof=1):8.3g}  {per_s:<58s} "
              f"{g['max_z']:6.1f} {g['max_d']:8.2f} {g['reading']}")
    c = {k: sum(g["reading"] == k for g in readings.values()) for k in ("agree (R-hat)", "DISAGREE", "unresolved")}
    print(f"\nreadings: {c} of {len(readings)} summaries")
    names_all = set(runs[0]["vals"])
    n_want = int(run_settings(0, a.arm, a.sweeps).n_production) // int(run_settings(0, a.arm).keep_every)
    full = all(set(r_["vals"]) == names_all and min(len(v) for v in r_["vals"].values()) >= n_want for r_ in runs)
    prescribed = {(int(r_["start"]), int(r_["seed"]) + int(a.seed_offset)) for r_ in side["runs"]}
    have = {tuple(int(x) for x in r_["name"][1:].split("/seed")) for r_ in runs}
    complete = bool(have == prescribed and all(r_.get("eligible", True) for r_ in runs) and full)
    g4 = g4_overall(readings, complete)
    if g4 is None:
        print(f"G4 VERDICT WITHHELD: runs {sorted(have)} of the prescribed {sorted(prescribed)}"
              f"{'' if all(r_.get('eligible', True) for r_ in runs) else '; some runs are not eligible (calibration / validation)'}"
              f"{'' if full else '; summaries missing or short in some runs'}: the readings above are descriptive only "
              f"(design § 5.3, review 2026-12-20)")
    else:
        worst = sorted(readings.items(), key=lambda kv: -kv[1]["max_z"])[:3]
        print(f"G4 verdict for this arm (all prescribed runs, all eligible): {g4}"
              + ("" if g4 != "PENDING REVIEW" else
                 "; the R-hat rule holds on every summary; judge the pairwise differences against the Monte Carlo errors "
                 "before calling it a pass (largest max |z|: " + ", ".join(f"{k} {v['max_z']:.1f}" for k, v in worst) + ")"))

    print("\n=== recovery (evaluation only; pooled runs): (truth - pooled mean) / pooled sd")
    with fits.open(data / "truth.fits") as h:
        tm = {k: np.asarray(h[k.upper()].data, float)[None] for k in ("logmass", "tage", "dust2")}
    true_model = gm.load_model(data / "summary.json")
    truth = dict(zip(REPORT, evaluate_quantities(true_model, resolve_quantities(true_model, REPORT, verbose=False),
                                                 np.asarray(true_model.theta)[None])[0]))
    truth.update({k: float(v[0]) for k, v in spatial_quantities(tm, reg).items()})
    if a.against:
        other = load(a.against)
        if other:
            figure([(a.against, other), (a.arm, runs)], truth, wd / f"compare_{a.against}_{a.arm}.png")
    for nm in names:
        if nm in truth:
            X = np.concatenate([np.asarray(r["vals"][nm])[:n] for r in runs])
            print(f"  {nm:22s} truth {truth[nm]:9.4g}  pooled {X.mean():9.4g} +- {X.std(ddof=1):.3g}  "
                  f"z {(truth[nm] - X.mean()) / X.std(ddof=1):6.2f}")


if __name__ == "__main__":
    main()
