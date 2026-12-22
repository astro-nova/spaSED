"""Reliability test 1, analysis: do four fresh NRPT fits of mock v2 (two dispersed starts x two seeds,
``repeat_runs.py``) recover the same posterior? One pasteable printout.

    python reproducibility.py                  # every finished run in fitting_repeat/
    python reproducibility.py --arm log-half-t --against log --sweeps 8192     # also a figure of both arms and the truth

Criterion (user, 2026-12-22): ``agreement.py``. Every quantity's centre must agree between runs within 0.5 posterior sd and its
width within 30%, beyond Monte Carlo error. It replaces the R-hat < 1.01 rule of 2026-12-18, which called correct runs wrong or
unresolved at every practical length; R-hat (max of the rank-normalised and folded split-R-hat) is still printed. Agreement on
the same miss of the truth is a question about the posterior, not the sampler. A verdict needs at least two eligible runs of the
full length (``repeat_runs.json``; the same driver version and settings; step-ceiling arms: calibration resolved, validation passed).
V is put on a common scale per run: chi^2 = chi^2_ref(start) - 2 V. The truth enters only the last section.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from repeat_runs import ARMS  # noqa: E402
import agreement  # noqa: E402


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
    p.add_argument("--any-version", action="store_true", help="also read runs made by an earlier driver version (same settings)")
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
            same = ((st.get("version") == nr.VERSION or a.any_version) and nr._without_recording(nr._with_defaults(st["settings"]))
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
    eligible = [r for r in runs if r["eligible"]]
    judged = eligible if len(eligible) > 1 else runs
    Q = {nm: np.stack([np.asarray(r["vals"][nm], np.float64)[:n] for r in judged]) for nm in names}
    verdict, table = agreement.judge(Q)
    print(f"\n=== agreement of {len(judged)} runs x {n} cold states (limits: centre {agreement.CENTRE:g} posterior sd, width "
          f"{100 * (agreement.WIDTH - 1):.0f}%; largest gap between two runs +- its error)")
    print(f"{'summary':22s} {'pooled mean':>11s} {'sd':>8s}  {'per-run mean':<{10 * len(judged)}s} {'draws/run':>9s} "
          f"{'centre gap [sd]':>16s} {'width gap [%]':>14s} {'R-hat':>6s}  reading")
    for nm, X in Q.items():
        c = table[nm]
        a_, b_ = int(np.argmax(c["centre"])), int(np.argmax(c["width"]))
        w = np.exp(c["width"][b_])
        per_s = " ".join(f"{v:<9.4g}" for v in X.mean(1))
        print(f"{nm:22s} {X.mean():11.4g} {X.std(ddof=1):8.3g}  {per_s:<{10 * len(judged)}s} {c['draws']:9.0f} "
              f"{c['centre'][a_]:8.2f} +- {c['centre_err'][a_]:.2f} {100 * (w - 1):7.0f} +- {100 * w * c['width_err'][b_]:<3.0f} "
              f"{split_rhat(X):6.3f}  {c['reading']}{' (' + c['why'] + ')' if c['why'] else ''}")
    planned = {(int(r_["start"]), int(r_["seed"]) + int(a.seed_offset)) for r_ in side["runs"]}
    starts = {r["name"].split("/")[0] for r in judged}
    count = {k: sum(c["reading"] == k for c in table.values()) for k in ("agree", "unresolved", "DISAGREE")}
    if len(eligible) < 2:
        print("VERDICT WITHHELD: fewer than two eligible runs (calibration / validation); the table is descriptive only")
    else:
        print(f"\nVERDICT: {verdict.upper()} ({count['agree']} agree, {count['unresolved']} unresolved, {count['DISAGREE']} disagree); "
              f"{len(judged)} of {len(planned)} planned runs, from {len(starts)} start{'s' if len(starts) > 1 else ' ONLY'}")
        if verdict == "unresolved":
            print(f"  the slowest quantity has {min(c['draws'] for c in table.values()):.0f} independent draws per run; correct runs "
                  "usually need 300-400")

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
