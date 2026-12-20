"""Where the mock galaxy's metallicity-dust solution comes from: the one-zone (stage 2) posterior, and the report
quantities along each arm's temperature ladder (production snapshots), from existing results (no sampling).

    python ladder_profile.py --workdir fitting            # arms A and B, seed 0

Readings fixed before looking (todo/history.md 2026-12-18):
  - one-zone logzsol near the scene posterior's (-1.15, dust high): the integrated light alone already picks the
    metal-poor, dusty side; the scene inherits a data + model degeneracy. Near -0.3: the scene moves away from what the
    integrated light prefers (map volume / priors, or the sampler), to be resolved next.
  - along the ladder: logzsol moving smoothly from the prior to the cold value, no band of rungs near -0.3 -> no
    sign of a competing configuration held at intermediate beta. A band near -0.3 and a jump at colder beta (a front)
    -> a competing configuration whose cold weight rests on transport across the front.
The truth is not used.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPORT = ["log_mass_formed", "mw_age", "tau", "logzsol", "dust2"]


def wq(x, w, q):
    i = np.argsort(x)
    c = np.cumsum(w[i]) / np.sum(w)
    return np.interp(q, c, x[i])


def wcorr(x, y, w):
    w = w / w.sum()
    mx, my = w @ x, w @ y
    return float(w @ ((x - mx) * (y - my)) / np.sqrt((w @ (x - mx) ** 2) * (w @ (y - my) ** 2)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arms", nargs="+", default=["A", "B"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workdir", default=str(HERE / "fitting"))
    a = p.parse_args()
    from spased.fitting import load_result
    from spased.fitting.quantities import resolve_quantities, evaluate_quantities
    from spased.dev import nrpt_physical as nr

    wd = a.workdir
    integ = load_result(wd, 2)
    th, w = np.asarray(integ.nested["samples"], float), np.asarray(integ.weights, float)
    names = list(integ.model1.layout.free_names)
    print(f"=== stage 2 one-zone posterior ({len(th)} nested samples, Kish ESS {w.sum() ** 2 / (w ** 2).sum():.0f}): "
          f"2.5 / 16 / 50 / 84 / 97.5%")
    for j, n in enumerate(names):
        print(f"  {n:10s} " + " ".join(f"{v:9.4g}" for v in wq(th[:, j], w, [0.025, 0.16, 0.5, 0.84, 0.975])))
    if "logzsol" in names:
        jz = names.index("logzsol")
        print("  weighted corr with logzsol: " + ", ".join(f"{n} {wcorr(th[:, jz], th[:, j], w):+.2f}"
                                                         for j, n in enumerate(names) if j != jz))

    model = load_result(wd, 1).model
    qs = resolve_quantities(model, REPORT, verbose=False)
    for arm in a.arms:
        st = nr.load_checkpoint(os.path.join(wd, f"nrpt_arm{arm}_seed{a.seed}.pkl"))
        snaps = [s for s in st.get("snaps", []) if str(s["label"]).startswith("production")]
        if not snaps:
            print(f"\narm {arm}: no production snapshots")
            continue
        betas = np.asarray(snaps[0]["betas"])
        T = np.stack([s["theta"] for s in snaps]).astype(np.float64)          # (n_snap, N, ndim)
        Vs = np.stack([s["V"] for s in snaps]).astype(np.float64)             # (n_snap, N)
        n_s, N, d = T.shape
        Q = evaluate_quantities(model, qs, T.reshape(-1, d)).reshape(n_s, N, len(qs))
        print(f"\n=== arm {arm}: report quantities per rung over {n_s} production snapshots (median [16-84%])")
        print(f"{'rung':>4s} {'beta':>9s} " + " ".join(f"{q.name[:15]:>23s}" for q in qs) + f" {'V median':>10s}")
        for k in range(N):
            cells = []
            for j in range(len(qs)):
                lo, md, hi = np.percentile(Q[:, k, j], [16, 50, 84])
                cells.append(f"{md:7.3f} [{lo:6.3f},{hi:6.3f}]")
            print(f"{k:4d} {betas[k]:9.3g} " + " ".join(f"{c:>23s}" for c in cells) + f" {np.median(Vs[:, k]):10.1f}")
        X = np.asarray(np.stack(st["prod"]["cold"]), np.float64)
        C = evaluate_quantities(model, qs, X)
        jz = REPORT.index("logzsol")
        print(f"cold rung, {len(X)} states: corr with logzsol: " + ", ".join(
            f"{q.name} {np.corrcoef(C[:, jz], C[:, j])[0, 1]:+.2f}" for j, q in enumerate(qs) if j != jz))


if __name__ == "__main__":
    main()
