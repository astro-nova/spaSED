"""Do last night's chains under-sample low tau because their steps are too long there? (mock quasar, GPU, ~1.2 h)

    python scripts/quasar_short_steps.py              # start 0; the same command continues a stopped run
    python scripts/quasar_short_steps.py --start 1    # the other start, if the first is not clear
    python scripts/quasar_short_steps.py --report     # only the figure and the numbers (CPU, safe while it runs)

The same 16 starting states, frozen metric and random numbers as last night's chains, with every step half as long and twice as many
steps, so that a trajectory covers the same distance: the step size is the only change. A quick test on a borrowed kernel; it adopts nothing.

READING, fixed beforehand. Share of time below the corner's edge (the lowest tenth of last night's tau), both runs at equal
length, errors from the spread between chains:
  higher with short steps by more than 2 errors   last night under-sampled low tau, and shorter steps are the remedy
  no such rise, error below 2 percentage points   last night's share was right; the Gaussian approximation (16%) is off
  anything else                                   unresolved: more sweeps (--sweeps) or the other start
Output: tests/mock_quasar/overnight/short_steps.png and short_steps_start<i>.pkl.
"""
import argparse
import os
import sys
import time
from pathlib import Path

if "--report" in sys.argv:
    os.environ.update(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu")                      # before JAX is imported
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quasar_overnight as q

GAUSS = {"edge": 16.4, "one": 4.8}          # tests/misc/tau_profile, 2026-12-23: Gaussian approximation, in % (edge = 2.20 Gyr)


def shorter(st, factor):
    """The frozen beta = 1 kernel with steps ``1 / factor`` as long and ``factor`` times as many."""
    from spased.dev import nrpt_physical as nr
    top = len(st["betas"]) - 1
    slot = int(st["slot_of"][top])
    d = st["dist"][top]
    kernel = {"rung": top, "beta": 1.0, "build_rung": int(st["slot_rung"][slot]), "source": st["sources"][slot],
              "dist": {"eps": np.asarray(d["eps"]) / factor, "L": np.asarray(d["L"], int) * int(factor), "p": np.asarray(d["p"])}}
    kernel["digest"] = nr._kernel_digest(kernel)
    return kernel


def share(x, edge, burn=0.25):
    """Mean and error [%] of the time below ``edge``; ``x`` (sweeps, chains), and the shares per chain."""
    s = 100 * (x[int(burn * len(x)):] < edge).mean(0)
    return s.mean(), s.std(ddof=1) / np.sqrt(len(s)), s


def report(out, prepared, starts, i):
    import matplotlib.pyplot as plt
    from spased.dev import nrpt_physical as nr
    k = list(nr.summary_names(q.make_target(prepared, starts[0]))).index("mean tau")
    both = [np.stack(nr.load_checkpoint(str(out / f"chains_start{j}.pkl"))["rec"]["S"])[..., k] for j in (0, 1)]
    m = min(map(len, both))
    edge = np.quantile(np.concatenate([b[int(0.25 * m):m] for b in both], 1), 0.1)       # as quasar_corner.py
    old = nr.load_checkpoint(str(out / f"chains_start{i}.pkl"))["rec"]
    new = nr.load_checkpoint(str(out / f"short_steps_start{i}.pkl"))
    hours, new = new["seconds"] / 3600, new["rec"]
    n = min(len(old["S"]), len(new["S"]))
    X = [np.stack(r["S"])[:n, :, k] for r in (old, new)]
    A = [np.stack(r["accp"])[:n] for r in (old, new)]
    labels, cols = ("last night's steps", "half as long"), ("#257de0", "#f47230")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3), layout="constrained")
    res = []
    for j in (0, 1):
        mean, e, s = share(X[j], edge)
        res.append((mean, e))
        ax[0].plot(np.arange(len(s)) + j * (len(s) + 2), s, "o", ms=6, c=cols[j], label=f"{labels[j]}: {mean:.1f} +- {e:.1f}%")
        ax[1].hist(X[j][n // 4:].ravel(), np.linspace(0.1, 10, 45), density=True, histtype="step", lw=2, color=cols[j], label=labels[j])
        x0, y = X[j][:-1].ravel(), A[j][1:].ravel()
        b = np.quantile(X[0], np.linspace(0, 1, 11))
        g = np.clip(np.digitize(x0, b) - 1, 0, 9)
        ax[2].plot((b[1:] + b[:-1]) / 2, [y[g == u].mean() if (g == u).any() else np.nan for u in range(10)], "o-", ms=5, lw=2,
                   c=cols[j], label=labels[j])
    ax[0].axhline(GAUSS["edge"], c="#666666", ls=":", label=f"Gaussian approximation {GAUSS['edge']:.0f}%")
    ax[0].set(title=f"Time spent below tau = {edge:.2f} Gyr", ylabel="% of sweeps", xlabel="one dot per chain", xticks=[])
    ax[1].axhline(1 / 9.9, c="#666666", ls=":", label="uniform prior")
    ax[1].set(title="Posterior of tau", xlabel="tau [Gyr]", ylabel="density")
    ax[2].set(title="Acceptance", xlabel="tau where the move started [Gyr]", ylabel="mean acceptance", ylim=(0, 1))
    ax[0].set_ylim(top=1.35 * ax[0].get_ylim()[1])                                       # room for the legend
    for p in ax:
        p.grid(axis="y", c="#e7e7e7", lw=0.6)
        p.set_axisbelow(True)
        p.spines[["top", "right"]].set_visible(False)
        p.legend(fontsize=8, frameon=False)
    fig.savefig(out / "short_steps.png", dpi=130)
    rise, err = res[1][0] - res[0][0], np.hypot(res[0][1], res[1][1])
    print(f"start {i}, {n} sweeps x {X[0].shape[1]} each, short steps {hours:.2f} h")
    for lab, x in zip(labels, X):
        a, b = share(x, edge)[:2], share(x, 1.0)[:2]
        print(f"  {lab:20s} tau < {edge:.2f}: {a[0]:5.1f} +- {a[1]:.1f}%   tau < 1: {b[0]:4.1f} +- {b[1]:.1f}%")
    print(f"  {'Gaussian approx.':20s} tau < 2.20: {GAUSS['edge']:5.1f}%          tau < 1: {GAUSS['one']:4.1f}%")
    print("VERDICT: " + (f"low tau WAS under-sampled (+{rise:.1f} +- {err:.1f} points); shorter steps help" if rise > 2 * err else
                         f"no under-sampling seen ({rise:+.1f} +- {err:.1f} points)" if err < 2 else
                         f"unresolved ({rise:+.1f} +- {err:.1f} points): more sweeps or the other start"))
    print(f"figure: {out / 'short_steps.png'}")


def main():
    from spased.dev import nrpt_physical as nr
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--start", type=int, default=0, choices=(0, 1))
    a.add_argument("--sweeps", type=int, default=4096, help="larger continues a finished run")
    a.add_argument("--check", action="store_true", help="8 sweeps on the rehearsal's files")
    a.add_argument("--report", action="store_true")
    a = a.parse_args()
    out = q.ROOT / "tests" / "mock_quasar" / "overnight"
    prepared, starts, _ = q.stages(out)
    if a.check:
        out, a.sweeps = out / "check", 8
    if not a.report:
        st = nr.load_checkpoint(str(out / f"ladder_start{a.start}.pkl"))
        if st["status"] != "done":
            sys.exit(f"ladder {a.start} has not finished: wait for quasar_overnight.py (one GPU job at a time)")
        ref = nr.load_checkpoint(str(out / f"chains_start{a.start}.pkl"))
        kernel = shorter(st, 2)
        with q.faster_gradient(prepared, starts[0])():
            t = time.time()
            nr.run_fixed_beta(q.make_target(prepared, starts[a.start]), st, ref["rungs"], ref["theta0"], a.sweeps, seed=a.start + 1,
                              checkpoint_path=str(out / f"short_steps_start{a.start}.pkl"), kernel=kernel)
            print(f"{(time.time() - t) / 3600:.2f} h in this call")
    report(out, prepared, starts, a.start)


if __name__ == "__main__":
    main()
