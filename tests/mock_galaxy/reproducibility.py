"""Reliability test 1, analysis: do four fresh NRPT fits of mock v2 (two dispersed starts x two seeds,
``repeat_runs.py``) recover the same posterior? One pasteable printout.

    python reproducibility.py                  # every finished run in fitting_repeat/

Criterion (user + reviewer 2026-12-18; Vehtari et al. 2021): per predefined summary, R-hat = max(rank-normalised
split-R-hat, folded split-R-hat) over the four runs (``spased.fitting.diagnostics.split_rhat``), threshold 1.01,
supplemented by Monte Carlo errors. Readings fixed before the runs:
  - R-hat < 1.01, every run's tau profile resolved, consistent estimates  -> reproducibility supported;
  - R-hat >= 1.01 with resolved profiles (disagreement beyond reliable MC error) -> reproducibility failure;
  - a rising tau profile in any run, or too little precision           -> unresolved;
  - all runs agree on the same miss of the truth                        -> proceed to the reference-posterior test.
Pairwise differences (6 pairs x 16 summaries) are supporting diagnostics only: single 2-3 sigma gaps are expected.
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workdir", default=str(HERE / "fitting_repeat"))
    a = p.parse_args()
    from astropy.io import fits
    from spased.fitting import load_result
    from spased.fitting.quantities import batch_fields, resolve_quantities, evaluate_quantities
    from spased.fitting.diagnostics import split_rhat
    from spased.dev import nrpt_physical as nr
    import generate_mock as gm
    from compare_arms import REPORT, regions, spatial_quantities

    wd = Path(a.workdir)
    side = json.loads((wd / "repeat_runs.json").read_text())
    model = load_result(str(wd), 1).model
    ny, nx = model.layout.grid_shape
    geo = json.load(open(HERE / "data" / "summary.json"))["config"]["sersic"]
    reg = regions(gm, geo, ny, nx)
    qs = resolve_quantities(model, REPORT, verbose=False)

    runs = []
    for r in side["runs"]:
        path = wd / f"nrpt_start{r['start']}_seed{r['seed']}.pkl"
        if not path.exists():
            print(f"missing: {path.name}")
            continue
        st = nr.load_checkpoint(str(path))
        if st["status"] != "done":
            print(f"not finished: {path.name} ({st['status']}, {st['phase']})")
            continue
        P = st["prod"]
        X = np.asarray(np.stack(P["cold"]), np.float64)
        sw = np.asarray(P.get("cold_sweep", np.arange(len(X))), int)
        vals = dict(zip(REPORT, evaluate_quantities(model, qs, X).T))
        vals.update(spatial_quantities(batch_fields(model, X), reg))
        vals["chi2 (common scale)"] = side["starts"][str(r["start"])]["chi2_ref"] - 2 * np.stack(P["V"])[:, -1][sw]
        runs.append(dict(name=f"s{r['start']}/seed{r['seed']}", st=st, rep=nr.nrpt_report(st, None, verbose=False),
                         vals=vals))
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

    names = list(runs[0]["vals"])
    n = min(len(r["vals"][names[0]]) for r in runs)
    print(f"\n=== per summary over {len(runs)} runs x {n} cold states (R-hat < {RHAT_MAX}; '<' a rising tau profile; "
          f"pairs: max |diff| in combined MC errors and in posterior sd)")
    print(f"{'summary':22s} {'R-hat':>6s} {'bulk':>6s} {'tail':>6s} {'pooled mean':>11s} {'sd':>8s}  "
          f"{'per-run mean (tau)':<58s} {'max|z|':>6s} {'max d/sd':>8s} reading")
    verdicts = {}
    for nm in names:
        X = np.stack([np.asarray(r["vals"][nm], np.float64)[:n] for r in runs])
        rh = split_rhat(X)
        bulk, tail = bulk_tail_ess(nr, X)
        per = [tau_of(nr, x) for x in X]
        mc = [x.std(ddof=1) / np.sqrt(len(x) / (2 * t)) for x, (t, _, _) in zip(X, per)]
        zs, ds = [], []
        for i, j in itertools.combinations(range(len(X)), 2):
            d = X[j].mean() - X[i].mean()
            zs.append(abs(d) / np.hypot(mc[i], mc[j]))
            ds.append(abs(d) / np.sqrt(0.5 * (X[i].var(ddof=1) + X[j].var(ddof=1))))
        resolved = all(ok for _, ok, _ in per)
        reading = ("unresolved" if not resolved else "agree" if rh < RHAT_MAX else "DISAGREE")
        verdicts[nm] = reading
        per_s = " ".join(f"{x.mean():.4g}({t:.0f}{'' if ok else '<'})" for x, (t, ok, _) in zip(X, per))
        print(f"{nm:22s} {rh:6.3f} {bulk:6.0f} {tail:6.0f} {X.mean():11.4g} {X.std(ddof=1):8.3g}  {per_s:<58s} "
              f"{max(zs):6.1f} {max(ds):8.2f} {reading}")
    c = {k: sum(v == k for v in verdicts.values()) for k in ("agree", "DISAGREE", "unresolved")}
    print(f"\nreadings: {c} of {len(verdicts)} summaries")

    print("\n=== recovery (evaluation only; pooled runs): (truth - pooled mean) / pooled sd")
    with fits.open(HERE / "data" / "truth.fits") as h:
        tm = {k: np.asarray(h[k.upper()].data, float)[None] for k in ("logmass", "tage", "dust2")}
    true_model = gm.load_model(HERE / "data" / "summary.json")
    truth = dict(zip(REPORT, evaluate_quantities(true_model, resolve_quantities(true_model, REPORT, verbose=False),
                                                 np.asarray(true_model.theta)[None])[0]))
    truth.update({k: float(v[0]) for k, v in spatial_quantities(tm, reg).items()})
    for nm in names:
        if nm in truth:
            X = np.concatenate([np.asarray(r["vals"][nm])[:n] for r in runs])
            print(f"  {nm:22s} truth {truth[nm]:9.4g}  pooled {X.mean():9.4g} +- {X.std(ddof=1):.3g}  "
                  f"z {(truth[nm] - X.mean()) / X.std(ddof=1):6.2f}")


if __name__ == "__main__":
    main()
