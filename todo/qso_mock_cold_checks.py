# CPU checks requested by the review of todo/qso_mock_cold_slow_mode.md (numpy only).
# Needs: st_n (nr.load_checkpoint), samples (cold states, keep_every 1), model.
import numpy as np
from scipy.linalg import eigh

idx = np.arange(model.ndim)
shared_names = sorted([n for n in model.theta_index if n != "logmass"],
                      key=lambda n: idx[model.theta_index[n]].min())
sh = np.concatenate([idx[model.theta_index[n]].ravel() for n in shared_names])
pix = idx[model.theta_index["logmass"]].ravel()
lab_a = list(shared_names) + ["mean logmass"]


def coll(X):
    """M1's collective coordinates: the shared values, then the grid mean of logmass."""
    X = np.asarray(X, np.float64)
    return np.column_stack([X[:, sh], X[:, pix].mean(1)])


def log_mtot(X):
    return np.log10(np.sum(10.0 ** np.asarray(X, np.float64)[:, pix], axis=1))


def frozen_cold(st):
    """(slot, rung it was built at, N, collective mean c_a, C_a) of the cold rung's frozen metric."""
    N = len(st["betas"])
    slot = int(st["slot_of"][N - 1])
    kind, mom = st["sources"][slot]
    assert kind == "moments" and mom is not None, kind
    c, Ca = mom
    return slot, int(st["slot_rung"][slot]), N, coll(np.asarray(c)[None])[0], np.asarray(Ca, np.float64)


def leading_pc(Q):
    """Leading PC of the standardized columns: (mean, sd, unit loading e); score = ((Q - mean) / sd) @ e."""
    mu, sd = Q.mean(0), Q.std(0)
    w, E = np.linalg.eigh(np.corrcoef(((Q - mu) / sd).T))
    return mu, sd, E[:, -1]


# ---------------------------------------------------------------------------------------------------------------
# 1. the frozen cold metric against production, along PC1 defined in the metric's own coordinates
# ---------------------------------------------------------------------------------------------------------------
X1 = np.asarray(samples, np.float64)
a1 = coll(X1)
q1 = np.column_stack([X1[:, sh], log_mtot(X1)])                   # the note's PC1 variables (log of summed mass)
print(f"corr(mean logmass, log M_total) = {np.corrcoef(a1[:, -1], q1[:, -1])[0, 1]:+.3f}")

mu_q, sd_q, e_q = leading_pc(q1)                                  # the note's PC1
mu_a, sd_a, e_a = leading_pc(a1)                                  # PC1 in M1's coordinates (same standardization)
pc_q = ((q1 - mu_q) / sd_q) @ e_q
pc_a = ((a1 - mu_a) / sd_a) @ e_a
sgn = np.sign(np.corrcoef(pc_q, pc_a)[0, 1]); e_a, pc_a = sgn * e_a, sgn * pc_a
print(f"corr(PC1 note, PC1 metric coords) = {np.corrcoef(pc_q, pc_a)[0, 1]:+.3f}")
print("PC1 (metric coords) loadings:", ", ".join(f"{n} {v:+.2f}" for n, v in zip(lab_a, e_a) if abs(v) > 0.15))
d = e_a / sd_a                                                    # fixed direction in raw collective units (run 1)


def metric_check(st, X, label):
    slot, rung, N, c_a, Ca = frozen_cold(st)
    a = coll(X)
    Cp = np.cov(a.T)
    sm = np.sqrt(d @ Ca @ d)
    print(f"\n[{label}] cold slot {slot}, built at rung {rung} of {N - 1}; {len(a)} states")
    print(f"  along PC1: production / frozen variance {d @ Cp @ d / sm ** 2:.2f}; "
          f"frozen mean offset {(c_a @ d - (a @ d).mean()) / np.sqrt(d @ Cp @ d):+.2f} production sd")
    print(f"  {'block':>5s} {'var ratio':>9s} {'mean - frozen (frozen sd)':>26s}")
    for b, blk in enumerate(np.array_split(np.arange(len(a)), 8)):
        s_ = a[blk] @ d
        print(f"  {b:5d} {s_.var(ddof=1) / sm ** 2:9.2f} {(s_.mean() - c_a @ d) / sm:+26.2f}")
    ev, W = eigh(Cp, Ca)
    w = W[:, -1] / np.linalg.norm(W[:, -1] * sd_a)
    print("  generalized eigenvalues (production / frozen):", np.round(ev[::-1], 2))
    print("  largest, in standardized units:", ", ".join(f"{n} {v:+.2f}" for n, v in zip(lab_a, w * sd_a)
                                                          if abs(v) > 0.15))
    print(f"  per coordinate sd ratio:", ", ".join(f"{n} {np.sqrt(Cp[i, i] / Ca[i, i]):.2f}"
                                                for i, n in enumerate(lab_a)))


metric_check(st_n, X1, "run 1")
# second run, if it is the same target (same model / data); scored with run 1's direction d:
# st_2 = nr.load_checkpoint(...); metric_check(st_2, np.stack(st_2["prod"]["cold"]), "run 2")

# ---------------------------------------------------------------------------------------------------------------
# 2. what moves the cold rung: local HMC vs the top swap (exact, from the per-sweep records)
# ---------------------------------------------------------------------------------------------------------------
P = st_n["prod"]
S = np.stack(P["S"]).astype(np.float64)           # (T, N, n_summ) after each sweep's swaps
R = np.stack(P["rep"]).astype(np.int64)            # (T, N) replica id at each rung, after swaps
Ap = np.stack(P["swap"])                           # (T, N-1) swap acceptance PROBABILITIES, NaN = not attempted
T_, N, n_s = S.shape
top = N - 1
assert len(X1) == T_, "needs keep_every = 1 (one cold state per sweep)"

# summary columns matching the note's PC1 variables on the cold rung (log M_total -> its best column)
cols = [int(np.argmax([abs(np.corrcoef(q1[:, j], S[:, top, i])[0, 1]) for i in range(n_s)]))
        for j in range(q1.shape[1])]
names_q = list(shared_names) + ["log M_total"]
print("\nsummary columns:", ", ".join(f"{n}->s{c} (r {np.corrcoef(q1[:, j], S[:, top, c])[0, 1]:+.2f})"
                                       for j, (n, c) in enumerate(zip(names_q, cols))))
Sq = S[:, :, cols]                                                 # (T, N, 9)
mu_s, sd_s = Sq[:, top].mean(0), Sq[:, top].std(0)
pcS = ((Sq - mu_s) / sd_s) @ e_q                                   # PC1 proxy at every rung, (T, N)
print(f"corr(PC1 proxy, PC1) on the cold rung = {np.corrcoef(pcS[:, top], pc_q)[0, 1]:+.3f}")
it = names_q.index("tage")
tg = Sq[:, :, it]

acc = R[1:, top] != R[:-1, top]                                    # accepted top swap at sweep t (t = 1..T-1)
att = np.isfinite(Ap[1:, -1])
assert not np.any(acc & ~att), "rep changed without an attempted top swap"
print(f"top pair: attempted on {att.mean():.0%} of sweeps, accepted on {acc.mean():.0%} "
      f"(mean acceptance when attempted {np.nanmean(Ap[1:, -1]):.2f}; p == 1 on {(Ap[1:, -1] == 1).mean():.0%})")

# post-HMC, pre-swap value of the cold replica: where that replica sits after the swaps
r_prev = R[:-1, top]
pos = np.array([np.flatnonzero(R[t + 1] == r_prev[t])[0] for t in range(T_ - 1)])
assert np.all((pos == top) | (pos == top - 1))
for name, Z in (("tage", tg), ("PC1", pcS)):
    before, mid, after = Z[:-1, top], Z[1:][np.arange(T_ - 1), pos], Z[1:, top]
    dl, ds = mid - before, after - mid
    tot = after[-1] - Z[0, top]
    print(f"\n{name}: net change {tot:+.3f} = local {dl.sum():+.3f} + swap {ds.sum():+.3f}; "
          f"sum of squares local {np.sum(dl ** 2):.3g}, swap {np.sum(ds ** 2):.3g}")
    thr = 0.05 if name == "tage" else 1.0
    big = np.abs(after - before) > thr
    print(f"  |step| > {thr}: {big.sum()} sweeps; dominated by local {np.sum(big & (np.abs(dl) >= np.abs(ds)))}, "
          f"by the swap {np.sum(big & (np.abs(ds) > np.abs(dl)))}")
    print(f"  {'eighth':>6s} {'local net':>9s} {'swap net':>9s} {'rms local':>9s} {'cold mean':>9s} {'N-2 mean':>9s}")
    for b, blk in enumerate(np.array_split(np.arange(T_ - 1), 8)):
        print(f"  {b:6d} {dl[blk].sum():+9.3f} {ds[blk].sum():+9.3f} {np.sqrt(np.mean(dl[blk] ** 2)):9.3f} "
              f"{Z[blk + 1, top].mean():+9.3f} {Z[blk + 1, top - 1].mean():+9.3f}")

# residence of the replicas at the cold rung: does an incoming (older) state persist?
runs, start = [], 0
for t in range(1, T_ + 1):
    if t == T_ or R[t, top] != R[t - 1, top]:
        runs.append((start, t - start)); start = t
runs = runs[1:-1]                                                  # complete visits only (entered by a swap)
dur = np.array([n for _, n in runs])
jump_in = np.array([pcS[s0, top] - pcS[s0 - 1, top] for s0, _ in runs])
print(f"\ncold-rung visits: {len(runs)}, length median {np.median(dur):.0f}, "
      f"10-90% {np.percentile(dur, 10):.0f}-{np.percentile(dur, 90):.0f} sweeps; "
      f"visits <= 2 sweeps: {np.mean(dur <= 2):.0%}")
for lo_, hi_ in ((-np.inf, -1.0), (-1.0, 1.0), (1.0, np.inf)):
    m = (jump_in > lo_) & (jump_in <= hi_)
    if m.any():
        print(f"  entering PC1 jump in ({lo_:+.0f}, {hi_:+.0f}]: {m.sum():4d} visits, median length "
              f"{np.median(dur[m]):.0f}, <= 2 sweeps {np.mean(dur[m] <= 2):.0%}")

import matplotlib.pyplot as plt
before, mid, after = pcS[:-1, top], pcS[1:][np.arange(T_ - 1), pos], pcS[1:, top]
fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
ax[0].plot(np.cumsum(mid - before), label="local HMC"); ax[0].plot(np.cumsum(after - mid), label="top swap")
ax[0].plot(pcS[1:, top] - pcS[0, top], "k", lw=0.5, label="total"); ax[0].set_ylabel("cumulative ΔPC1"); ax[0].legend()
ax[1].plot(pcS[:, top], lw=0.5, label="cold"); ax[1].plot(pcS[:, top - 1], lw=0.5, alpha=0.6, label="rung N-2")
ax[1].set_ylabel("PC1 proxy"); ax[1].set_xlabel("production sweep"); ax[1].legend()
