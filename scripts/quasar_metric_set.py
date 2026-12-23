"""Do three metrics, relearned by the chains themselves, sample low tau on the mock quasar? (GPU, ~0.75 h)

    python scripts/quasar_metric_set.py                  # start 0; the same command continues a stopped run
    python scripts/quasar_metric_set.py --report         # figure and numbers of what is finished (CPU, safe while it runs)
    python scripts/quasar_metric_set.py --metrics 1      # control, if the first is a success: relearning alone, one metric

Last night's 16 starting states and step distribution (start 0 of quasar_overnight.py). For each move a chain picks one of K metrics at
random, whatever its state: a mixture of ordinary HMC kernels, exact without a correction. The metrics come from this run only: k-means
groups of states (galaxy-wide coordinates, whitened), one metric per group. Learned from the ladder's first 1,024 cold states, relearned
from the chains after 500 and 1,000 sweeps, then frozen; only the 4,096 frozen sweeps are scored. K = 3 and the two learning stages are the
prototype's (tests/misc/adaptive_steps), not derived: a real version must choose them from the run. A quick test; it adopts nothing.

READING, fixed beforehand. Against last night's chains over the same sweeps (1,000 to 5,096), errors from the spread between chains:
  works        share below 2.20 Gyr higher by more than 2 errors, and within 2 errors of the Gaussian approximation (16.4%)
  helps        higher by more than 2 errors, but still short of 16.4%
  no gain      anything else. Low tau can be missed by all chains at once, so this would not show that last night's share was right.
Output: tests/mock_quasar/overnight/metric_set<K>.png and metric_set<K>_start<i>.pkl.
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

EXPLORE = 1024                              # quasar_overnight.py's --explore: the ladder states its chains started from
EDGE = 2.2                                  # Gyr; the lowest tenth of last night's tau (quasar_corner.py)
GAUSS = {"edge": 16.4, "one": 4.8}          # tests/misc/tau_profile, 2026-12-23: Gaussian approximation, in %


def groups(space, X, K, seed):
    """k-means labels of the states ``X`` (n, d) in the metric's galaxy-wide coordinates (shared values and map means), whitened."""
    from spased.dev import physical_kernel as pk
    s = space["metric_parts"]["structure"]
    W = pk._map_to_w(space, X)
    a = np.concatenate([W[:, np.asarray(s["shared_idx"], int)], W[:, np.asarray(s["pix_idx"], int)].mean(axis=1)], axis=1)
    U = np.linalg.solve(np.linalg.cholesky(np.cov(a.T)), (a - a.mean(0)).T).T
    rng = np.random.default_rng(seed)
    m = U[rng.choice(len(U), K, replace=False)]
    for _ in range(100):
        g = ((U[:, None] - m) ** 2).sum(-1).argmin(1)
        new = np.stack([U[g == j].mean(0) if (g == j).any() else m[j] for j in range(K)])
        if np.allclose(new, m):
            break
        m = new
    return g


def learn(space, s, X, K, seed, k_tau):
    """K metrics at beta = 1 from states ``X``; a group that gives no valid covariance uses the metric of all states."""
    from spased.dev import nrpt_physical as nr
    X = np.asarray(X, np.float64)
    g = groups(space, X, K, seed) if K > 1 else np.zeros(len(X), int)
    whole = ("states", X)
    src = [("states", X[g == j]) if np.sum(g == j) > 1 else whole for j in range(K)]
    M = nr._Metrics(space, s, np.array([0.0, 1.0]), np.ones(K, int), src, verbose=False, fallback=[whole] * K)
    tau = X[:, k_tau]
    print("[metrics] from " + f"{len(X)} states: " + ", ".join(f"{np.mean(g == j):.0%} near tau {np.median(tau[g == j]):.1f}" for j in range(K)
                                                              if (g == j).any()) + f"; {M.n_fallback} fallbacks, "
          f"{M.nbytes_per_metric / 1e6:.0f} MB each, built in {M.build_seconds:.0f} s", flush=True)
    return M


def run(target, st, theta0, K, stages, seed, path, first, same_as=None):
    """The chains: ``stages`` sweeps per stage, metrics relearned after every stage but the last. ``first``: the states the first metrics are
    learned from. ``same_as`` (testing): the metric sources to use throughout instead of learning."""
    import jax.numpy as jnp
    from spased.dev import nrpt_physical as nr
    from spased.dev.smc_mutation import _space
    from spased.utils.progress import tqdm
    s = nr._run_settings(st)
    space = _space(target, False, s.coordinates)
    kern, V_fn = nr._compiled(target, s, space)
    dtype, B, C = nr._float_dtype(), int(s.batch_size), len(theta0)
    k_tau = int(np.ravel(space["log"]["idx"])[-1])                  # log coordinates: tage, tau
    d = st["dist"][-1]
    ends = np.cumsum(stages)
    fx = nr.load_checkpoint(str(path)) if path.exists() else None
    if fx is None:
        fx = {"K": K, "stages": list(stages), "sweep": 0, "seconds": 0.0, "theta": np.asarray(theta0, np.float32).copy(), "sources": None,
              "learning": [], "rec": {k: [] for k in ("S", "V", "accp", "ediv", "slot", "L")}}
    elif fx["K"] != K or list(fx["stages"])[:-1] != list(stages)[:-1]:
        raise SystemExit(f"{path} was made with other settings: {fx['K']} metrics, stages {fx['stages']}")
    fx["stages"] = list(stages)
    t0 = time.time()
    if same_as is not None:
        M = nr._Metrics(space, s, np.array([0.0, 1.0]), np.ones(K, int), same_as, verbose=False)
    elif fx["sources"] is None:
        M = learn(space, s, first, K, seed, k_tau)
    else:
        M = nr._Metrics(space, s, np.array([0.0, 1.0]), np.ones(K, int), fx["sources"], verbose=False)
    fx["sources"] = M.sources
    bar = tqdm(total=int(ends[-1]), initial=fx["sweep"], desc=f"[{K} metrics]")
    while fx["sweep"] < ends[-1]:
        j = fx["sweep"]
        rng = np.random.default_rng([int(s.seed), nr._R_FIXED, int(seed), j])           # as run_fixed_beta: same steps, same momenta
        pick = [rng.choice(len(d["p"]), p=d["p"]) for _ in range(C)]
        eps, L = np.asarray(d["eps"], float)[pick], np.asarray(d["L"], int)[pick]
        slot = np.random.default_rng([int(s.seed), nr._R_FIXED, int(seed), j, 1]).integers(K, size=C)      # not looking at the states
        keys, order, out_all = nr._keys(s, (nr._R_FIXED, int(seed), j), C), np.argsort(L, kind="stable"), None
        for b0 in range(0, C, B):
            ks = order[b0:b0 + B]
            pad = np.concatenate([ks, np.repeat(ks[-1:], B - len(ks))])
            Md, cd = M.get(slot[pad])
            out = kern(keys[pad], jnp.asarray(fx["theta"][pad], dtype), jnp.asarray(eps[pad], dtype), jnp.asarray(L[pad], jnp.int32),
                       jnp.int32(int(L[pad].max())), jnp.ones(B, dtype), Md, cd, jnp.zeros(1, dtype))
            out = [np.asarray(o)[:len(ks)] for o in out]
            if out_all is None:
                out_all = [np.zeros((C,) + o.shape[1:], o.dtype) for o in out]
            for a, o in zip(out_all, out):
                a[ks] = o
        fx["theta"] = out_all[0].astype(np.float32)
        for k, v in (("S", nr._summaries(target, fx["theta"]).astype(np.float32)), ("V", out_all[1].astype(np.float64)), ("slot", slot),
                     ("accp", np.clip(out_all[3].astype(np.float32), 0, 1)), ("ediv", nr._ediv(out_all, s)), ("L", L)):
            fx["rec"][k].append(v)
        if j < sum(stages[:-1]):
            fx["learning"].append(fx["theta"].copy())
        fx["sweep"] = j + 1
        bar.update(1)
        if fx["sweep"] in ends[:-1]:                                # relearn from this stage's states, its first quarter dropped
            n = stages[int(np.searchsorted(ends, fx["sweep"]))]
            if same_as is None:
                M = learn(space, s, np.concatenate(fx["learning"][-n:][n // 4:]), K, seed + fx["sweep"], k_tau)
                fx["sources"] = M.sources
            fx["learning"] = []
        if fx["sweep"] % int(s.checkpoint_every) == 0 or fx["sweep"] in ends:
            fx["seconds"] += time.time() - t0
            t0 = time.time()
            nr._save(str(path), fx)
    bar.close()
    return fx


def report(out, prepared, starts, i, K):
    import matplotlib.pyplot as plt
    from spased.dev import nrpt_physical as nr
    names = [n[5:] for n in nr.summary_names(q.make_target(prepared, starts[0])) if n.startswith("mean ")]
    k = names.index("tau")
    path = out / f"metric_set{K}_start{i}.pkl"
    if not path.exists():
        raise SystemExit(f"no checkpoint yet: {path}")
    new, old = nr.load_checkpoint(str(path)), nr.load_checkpoint(str(out / f"chains_start{i}.pkl"))["rec"]
    a = sum(new["stages"][:-1])
    n = min(len(old["S"]), new["sweep"])
    if n - a < 4:
        raise SystemExit(f"still learning: sweep {new['sweep']}, scored from {a} on")
    X = [np.stack(r["S"])[a:n].astype(float) for r in (old, new["rec"])]
    A = [np.stack(r["accp"])[a:n] for r in (old, new["rec"])]
    lab, col = ("last night: 1 metric", f"{K} metric{'s' * (K > 1)}, relearned"), ("#257de0", "#f47230")

    def share(x, edge):
        s = 100 * (x < edge).mean(0)
        return s.mean(), s.std(ddof=1) / np.sqrt(len(s)), s
    print(f"start {i}: sweeps {a} to {n}, 16 chains each; {new['seconds'] / 3600:.2f} h for {new['sweep']} sweeps, divergent "
          f"{np.stack(new['rec']['ediv'])[a:].mean():.3f}")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3), layout="constrained")
    res = []
    b = np.quantile(X[0][..., k], np.linspace(0, 1, 11))
    for j in (0, 1):
        t = X[j][..., k]
        m, e, s = share(t, EDGE)
        m1, e1, _ = share(t, 1.0)
        res.append((m, e))
        c = t[:-1] < EDGE
        print(f"  {lab[j]:24s} tau < {EDGE}: {m:5.1f} +- {e:.1f}%   tau < 1: {m1:4.1f} +- {e1:.1f}%   acceptance at low tau "
              f"{A[j][1:][c].mean() if c.any() else np.nan:.2f}, elsewhere {A[j][1:][~c].mean():.2f}")
        ax[0].plot(np.arange(len(s)) + j * (len(s) + 2), s, "o", ms=6, c=col[j], label=f"{lab[j]}: {m:.1f} +- {e:.1f}%")
        ax[1].hist(t.ravel(), np.linspace(0.1, 10, 45), density=True, histtype="step", lw=2, color=col[j], label=lab[j])
        g = np.clip(np.digitize(t[:-1].ravel(), b) - 1, 0, 9)
        y = A[j][1:].ravel()
        ax[2].plot((b[1:] + b[:-1]) / 2, [y[g == u].mean() if (g == u).any() else np.nan for u in range(10)], "o-", ms=5, lw=2, c=col[j], label=lab[j])
    print(f"  {'Gaussian approximation':24s} tau < {EDGE}: {GAUSS['edge']:5.1f}%          tau < 1: {GAUSS['one']:4.1f}%")
    low = X[1][:-1, :, k] < EDGE
    sl = np.stack(new["rec"]["slot"])[a:n][1:]
    print("  acceptance of each metric at low tau / elsewhere: " + ", ".join(
        f"{A[1][1:][low & (sl == j)].mean() if (low & (sl == j)).any() else np.nan:.2f} / {A[1][1:][~low & (sl == j)].mean():.2f}" for j in range(K)))
    gap = []
    for kk, nm in enumerate(names):                                  # the other quantities must not move
        sd = X[0][..., kk].std()
        if sd > 0 and kk != k:
            gap.append((abs(X[1][..., kk].mean() - X[0][..., kk].mean()) / sd, nm))
    print("  largest shift of another quantity: " + "{1} by {0:.2f} sd".format(*max(gap)))
    rise, err = res[1][0] - res[0][0], np.hypot(res[0][1], res[1][1])
    near = abs(res[1][0] - GAUSS["edge"]) <= 2 * res[1][1]
    print(f"VERDICT: {'WORKS' if rise > 2 * err and near else 'HELPS, still not 16.4%' if rise > 2 * err else 'no clear gain'} (low-tau share "
          f"{rise:+.1f} +- {err:.1f} points)" + ("" if new["sweep"] >= sum(new["stages"]) else "; run not finished"))
    ax[0].axhline(GAUSS["edge"], c="#666666", ls=":", label="Gaussian approximation 16.4%")
    ax[0].set(title=f"Time spent below tau = {EDGE} Gyr", ylabel="% of sweeps", xlabel="one dot per chain", xticks=[], ylim=(0, 1.35 * ax[0].get_ylim()[1]))
    ax[1].axhline(1 / 9.9, c="#666666", ls=":", label="uniform prior")
    ax[1].set(title="Posterior of tau", xlabel="tau [Gyr]", ylabel="density")
    ax[2].set(title="Acceptance", xlabel="tau where the move started [Gyr]", ylabel="mean acceptance", ylim=(0, 1))
    for p in ax:
        p.grid(axis="y", c="#e7e7e7", lw=0.6)
        p.set_axisbelow(True)
        p.spines[["top", "right"]].set_visible(False)
        p.legend(fontsize=8, frameon=False)
    fig.savefig(out / f"metric_set{K}.png", dpi=130)
    print(f"figure: {out / f'metric_set{K}.png'}")


def main():
    from spased.dev import nrpt_physical as nr
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--start", type=int, default=0, choices=(0, 1))
    a.add_argument("--metrics", type=int, default=3)
    a.add_argument("--sweeps", type=int, default=4096, help="frozen sweeps; larger continues a finished run")
    a.add_argument("--check", action="store_true", help="a few sweeps on the rehearsal's files")
    a.add_argument("--report", action="store_true")
    a = a.parse_args()
    out = q.ROOT / "tests" / "mock_quasar" / "overnight"
    prepared, starts, _ = q.stages(out)
    learning = (500, 500)
    if a.check:
        out, a.sweeps, learning = out / "check", 4, (2, 2)
    if not a.report:
        st, ref = (nr.load_checkpoint(str(out / f"{n}_start{a.start}.pkl")) for n in ("ladder", "chains"))
        with q.faster_gradient(prepared, starts[0])():
            run(q.make_target(prepared, starts[a.start]), st, ref["theta0"], a.metrics, (*learning, a.sweeps), a.start + 1,
                out / f"metric_set{a.metrics}_start{a.start}.pkl", np.stack(st["prod"]["cold"][:EXPLORE]))
    report(out, prepared, starts, a.start, a.metrics)


if __name__ == "__main__":
    main()
