"""Why do the cold rungs of the mock galaxy's NRPT runs mix badly? From the six existing checkpoints (arms A, B and the
four reliability-test runs); no sampling; one pasteable printout.

    python kernel_attribution.py

Per run, at the three coldest rungs (they share one metric slot): realised acceptance, cap rejections, energy
divergences, collisions per transition and the largest collisions in one drift; the cold states' coordinates within
one trajectory's reach of a prior wall, by parameter and side (reach = the frozen E[eps L] at the cold rung times the
coordinate's posterior sd from the run's own cold chain: the metric approximates the posterior covariance, so a
trajectory travels about E[eps L] posterior sd); whether cap rejections and divergences happen more often when more
coordinates are within reach (the state entering each sweep); and the cold rung's lineage origin over production.

Readings fixed before looking (history 2026-12-18, "Reading of the G4 failure"):
  - cap rejections rising with the number of coordinates within reach (across runs and within a run), with the
    largest collisions per drift at the cap -> walls meeting the collision cap;
  - energy divergences not associated with wall reach -> step / metric adaptation;
  - the cold rung descending from the start (origin 0) for much of production in the s0 runs -> the ladder does not
    connect the cold end (start dependence), separate from the kernel.
Several can hold together. The truth is not used.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RUNS = [("A", "fitting/nrpt_armA_seed0.pkl"), ("B", "fitting/nrpt_armB_seed0.pkl"),
        ("s0/seed1", "fitting_repeat/nrpt_start0_seed1.pkl"), ("s1/seed3", "fitting_repeat/nrpt_start1_seed3.pkl"),
        ("s0/seed2", "fitting_repeat/nrpt_start0_seed2.pkl"), ("s1/seed4", "fitting_repeat/nrpt_start1_seed4.pkl")]


def rung_stats(P, k):
    acc = np.stack(P["acc"]).astype(float)[:, k]
    cap = np.stack(P["cap"]).astype(float)[:, k]
    ed = np.stack(P["ediv"]).astype(float)[:, k]
    ntr = np.stack(P["ntr"]).astype(float)[:, k] if P.get("ntr") else np.ones(len(acc))
    coll = np.stack(P["coll"]).astype(float)[:, k] / np.maximum(ntr, 1)
    maxd = np.stack(P["maxd"]).astype(float)[:, k]
    return acc, cap, ed, coll, maxd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default=str(HERE))
    a = p.parse_args()
    from spased.fitting import load_result
    from spased.dev import nrpt_physical as nr

    model = load_result(os.path.join(a.base, "fitting"), 1).model
    lo, hi = (np.asarray(x, float) for x in model.layout.bounds())
    field = np.array([lab.split("[")[0] for lab in model.layout.labels()])
    names = list(dict.fromkeys(field))
    summary = []
    for name, rel in RUNS:
        path = os.path.join(a.base, rel)
        if not os.path.exists(path):
            print(f"\n{name}: missing {rel}")
            continue
        st = nr.load_checkpoint(path)
        P, N = st["prod"], len(st["betas"])
        cap_max = st["settings"].get("max_collisions")
        cold = [N - 3, N - 2, N - 1]
        d_ = st["dist"][N - 1]
        reach_T = float(d_["p"] @ (np.asarray(d_["eps"]) * np.asarray(d_["L"])))
        X = np.asarray(np.stack(P["cold"]), np.float64)
        sd = X.std(axis=0, ddof=1)
        reach = reach_T * sd
        near_lo = (X - lo) < reach                                   # (sweeps, ndim)
        near_hi = (hi - X) < reach
        n_near = (near_lo | near_hi).sum(axis=1)
        print(f"\n=== {name}: status {st['status']}, N {N}, max_collisions {cap_max}, ndim {X.shape[1]}, cold E[eps L] "
              f"{reach_T:.2f}")
        print(f"  {'rung':>4s} {'beta':>7s} {'acc':>5s} {'cap':>6s} {'ediv':>6s} {'coll/tr':>8s} {'maxd 50/90/99%':>16s} "
              f"{'P(maxd>=cap)':>12s}")
        for k in cold:
            acc, cap, ed, coll, maxd = rung_stats(P, k)
            q = np.percentile(maxd, [50, 90, 99])
            print(f"  {k:4d} {st['betas'][k]:7.3f} {acc.mean():5.2f} {cap.mean():6.3f} {ed.mean():6.3f} {coll.mean():8.1f} "
                  f"{q[0]:5.0f}/{q[1]:4.0f}/{q[2]:4.0f}  {np.mean(maxd >= (cap_max or np.inf)):12.3f}")
        print("  cold-state coordinates within one trajectory's reach of a wall (mean over production; lower / upper):")
        print("    " + "; ".join(f"{n} {near_lo[:, field == n].sum(1).mean():.1f} / {near_hi[:, field == n].sum(1).mean():.1f}"
                                 f" of {int(np.sum(field == n))}" for n in names))
        acc, cap, ed, coll, maxd = rung_stats(P, N - 1)
        m = min(len(n_near) - 1, len(cap) - 1)
        before = n_near[:m]                                          # state entering sweep j = recorded after j-1
        cap_j, ed_j, coll_j = cap[1:m + 1], ed[1:m + 1], coll[1:m + 1]
        hi_m = before > np.median(before)
        print(f"  cold rung, by wall reach of the entering state (median {np.median(before):.0f} coordinates): cap "
              f"{cap_j[hi_m].mean():.3f} above / {cap_j[~hi_m].mean():.3f} at or below; divergences {ed_j[hi_m].mean():.3f} / "
              f"{ed_j[~hi_m].mean():.3f}; collisions per transition {coll_j[hi_m].mean():.1f} / {coll_j[~hi_m].mean():.1f}")
        O = np.stack(P["origin"]).astype(int)
        f0 = float(np.mean(O[:, N - 1] == 0))
        held = np.where(O[-1] == 0)[0].tolist()
        print(f"  lineage: cold rung descends from the start in {f0:.0%} of production; rungs from the start at the end "
              f"{held}")
        summary.append((name, acc.mean(), cap.mean(), ed.mean(), coll.mean(), n_near.mean(), f0))
    if summary:
        print(f"\n=== across runs (cold rung): {'run':>9s} {'acc':>5s} {'cap':>6s} {'ediv':>6s} {'coll/tr':>8s} "
              f"{'near-wall':>9s} {'from start':>10s}")
        for r in summary:
            print(f"{'':31s}{r[0]:>9s} {r[1]:5.2f} {r[2]:6.3f} {r[3]:6.3f} {r[4]:8.1f} {r[5]:9.1f} {r[6]:10.0%}")
        arr = np.array([r[1:] for r in summary])
        if len(arr) >= 3:
            print(f"  corr over runs: cap vs near-wall {np.corrcoef(arr[:, 1], arr[:, 4])[0, 1]:+.2f}; divergences vs "
                  f"near-wall {np.corrcoef(arr[:, 2], arr[:, 4])[0, 1]:+.2f}; acceptance vs near-wall "
                  f"{np.corrcoef(arr[:, 0], arr[:, 4])[0, 1]:+.2f}")


if __name__ == "__main__":
    main()
