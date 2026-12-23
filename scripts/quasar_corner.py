"""Two questions about the overnight mock-quasar run, from its saved files: no sampling, no GPU, safe while it runs.

    python scripts/quasar_corner.py            # --check: the short rehearsal's files instead

1. Low tau. The ladder of start 1 piled up near tau = 1. Do all 32 chains enter and leave that corner, or do some stick there?
   The corner is the lowest tenth of tau over all chains together, so a chain that samples well spends 10% of its time in it.
   The two right-hand panels say why moves are refused there: too long a step (then short steps are accepted), or too long a
   trajectory, or neither.
2. Origin. Did the states the chains started from come down from the ladder's hot end, or descend from the run's own start? In
   the second case the ladder only tuned the kernel here, and exploration is still untested.

Output: tests/mock_quasar/overnight/corner.png and a few printed lines.
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", MPLBACKEND="Agg")       # before JAX is imported
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quasar_overnight as q

BURN, EXPLORE = 0.25, 1024                  # quasar_overnight.py's: sweeps dropped by its report, --explore
COLORS = ("#257de0", "#f47230")             # start 0, start 1
INK, GRID = "#666666", "#e7e7e7"


def frozen_run(x):
    """The longest stretch of sweeps without any move, per column of ``x`` (sweeps, chains)."""
    best = now = np.zeros(x.shape[1], int)
    for same in np.diff(x, axis=0) == 0:
        now = np.where(same, now + 1, 0)
        best = np.maximum(best, now)
    return best


def rhat(x):
    T, v = len(x), x.var(0, ddof=1).mean()
    return np.sqrt((T - 1) / T + x.mean(0).var(ddof=1) / v) if v > 0 else np.nan


def by_group(x, y, most=10):
    """Mean of ``y`` in groups of ``x``: its distinct values, or ``most`` equally filled bins when there are more."""
    v = np.unique(x)
    if len(v) > most:
        v = np.unique(np.quantile(x, np.linspace(0, 1, most + 1)))
        g = np.clip(np.digitize(x, v) - 1, 0, len(v) - 2)
    else:
        g = np.searchsorted(v, x)
    k = np.unique(g)
    return np.array([x[g == j].mean() for j in k]), np.array([np.nanmean(y[g == j]) for j in k])


def main():
    import matplotlib.pyplot as plt
    from spased.dev import nrpt_physical as nr
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--check", action="store_true", help="read the rehearsal's files")
    a = a.parse_args()
    out = q.ROOT / "tests" / "mock_quasar" / "overnight"
    prepared, starts, truth = q.stages(out)
    names = list(nr.summary_names(q.make_target(prepared, starts[0])))
    k = names.index("mean tau")
    out, explore = (out / "check", 16) if a.check else (out, EXPLORE)
    lad = [nr.load_checkpoint(str(out / f"ladder_start{i}.pkl")) for i in (0, 1)]
    cha = [nr.load_checkpoint(str(out / f"chains_start{i}.pkl"))["rec"] for i in (0, 1)]
    C = [np.stack(c["S"])[..., k] for c in cha]                                         # (sweeps, chains)
    L = [np.stack(st["prod"]["S"])[:, -1, k][:, None] for st in lad]                    # the beta = 1 rung
    CA = [np.stack(c["accp"]) for c in cha]
    LA = [np.stack(st["prod"]["accp"])[:, -1][:, None] for st in lad]
    n = min(map(len, C))
    late = [c[int(BURN * n):n] for c in C]
    edge = np.quantile(np.concatenate(late, 1), 0.1)

    fig, ax = plt.subplots(2, 3, figsize=(16, 7.4), layout="constrained")
    share = [100 * (c < edge).mean(0) for c in late]
    lshare = [100 * (x < edge).mean() for x in L]
    froze, lfroze = [frozen_run(c) for c in late], [frozen_run(x)[0] for x in L]
    for p, per, one in ((ax[0, 0], share, lshare), (ax[1, 0], froze, lfroze)):
        for i in (0, 1):
            pos = np.arange(len(per[i])) + i * (len(per[0]) + 1)
            p.plot(pos, per[i], "o", ms=6, c=COLORS[i], label=f"chains, start {i}")
            p.axhline(one[i], c=COLORS[i], ls=":", lw=1.5, label=f"ladder, start {i}")
        p.set_xticks([])
        p.set_xlabel("one dot per chain")
    ax[0, 0].axhline(10, c="#191919", lw=1, label="all chains together: 10%")
    ax[0, 0].set(title=f"Time spent in the low-tau corner (tau < {edge:.2f} Gyr)", ylabel="% of sweeps")
    ax[1, 0].set(title="Longest stretch without a single move", ylabel="sweeps")

    bins = np.quantile(np.concatenate(late, 1), np.linspace(0, 1, 11))
    for i in (0, 1):
        for x, acc, ls, what in ((C[i], CA[i], "-", "chains"), (L[i], LA[i], ":", "ladder")):
            b = np.clip(np.digitize(x[:-1], bins) - 1, 0, 9).ravel()                    # the state each move started from
            y = acc[1:].ravel()
            m = np.array([np.nanmean(y[b == j]) if (b == j).any() else np.nan for j in range(10)])
            ax[0, 1].plot((bins[1:] + bins[:-1]) / 2, m, ls=ls, marker="o", ms=5, lw=2 if ls == "-" else 1.5, c=COLORS[i],
                          label=f"{what}, start {i}")
        ax[1, 1].plot(L[i], ".", ms=2, c=COLORS[i], label=f"ladder, start {i}")
    ax[0, 1].set(title="Are moves refused at low tau?", xlabel="tau where the move started [Gyr]", ylabel="mean acceptance",
                 ylim=(0, 1))
    ax[1, 1].axhline(edge, c="#191919", lw=1, label="edge of the corner")
    ax[1, 1].set(title="tau in the ladders at beta = 1", xlabel="production sweep", ylabel="tau [Gyr]")
    x0, y0 = np.concatenate([c[:-1].ravel() for c in C]), np.concatenate([a_[1:].ravel() for a_ in CA])
    eps, L_ = (np.concatenate([np.stack(c[q_])[1:].ravel() for c in cha]).astype(float) for q_ in ("eps", "L"))
    low = x0 < edge
    steps = {}
    for p, z, lab in ((ax[0, 2], eps, "step size"), (ax[1, 2], eps * L_, "trajectory length (step size x steps)")):
        for m, col, what in ((low, "#00b894", "moves from the low-tau corner"), (~low, INK, "all other moves")):
            if m.any():
                steps[lab, what] = by_group(z[m], y0[m])
                p.plot(*steps[lab, what], "o-", ms=5, lw=2, c=col, label=what)
        p.set(xscale="log", ylim=(0, 1), xlabel=lab, ylabel="mean acceptance", title=f"Acceptance against {lab.split(' (')[0]}")
    for p in ax.ravel():
        p.grid(axis="y", c=GRID, lw=0.6)
        p.set_axisbelow(True)
        p.spines[["top", "right"]].set_visible(False)
        p.tick_params(colors=INK)
        p.legend(fontsize=7, frameon=False, markerscale=1)
    fig.savefig(out / "corner.png", dpi=130)

    both = np.concatenate(share)
    print(f"corner: tau < {edge:.2f}. Share of time per chain {both.min():.1f}-{both.max():.1f}% (10% expected), ladders "
          f"{lshare[0]:.1f}% and {lshare[1]:.1f}%; R-hat of being in the corner {rhat(np.concatenate(late, 1) < edge):.3f}")
    print(f"longest stretch without a move: chains {max(f.max() for f in froze)} of {len(late[0])} sweeps, ladders {lfroze[0]} of "
          f"{len(L[0])} and {lfroze[1]} of {len(L[1])}")
    if ("step size", "moves from the low-tau corner") in steps:
        e, m = steps["step size", "moves from the low-tau corner"]
        print("moves from the corner, step size: mean acceptance  " + "  ".join(f"{u:.3g}: {v:.2f}" for u, v in zip(e, m)))
    for i, st in enumerate(lad):
        o = np.stack(st["prod"]["origin"])[:, -1]
        pick = np.linspace(0, min(explore, len(o)) - 1, q.CHAINS).astype(int)
        print(f"start {i}: {np.sum(o[pick] == 0)} of the {q.CHAINS} chains began from a descendant of the run's own start; at beta = 1 "
              f"that lineage held {100 * np.mean(o == 0):.0f}% of the ladder's production")
    print(f"figure: {out / 'corner.png'}")


if __name__ == "__main__":
    main()
