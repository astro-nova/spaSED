# === N2: NRST weight profile by BAR, with joint block-bootstrap errors (CPU, numpy only) ===
# log Z(beta_k) relative to the reference from the pilot's production V: all occupation samples
# at each slot, repeats included. l = (beta_b - beta_a) V is the log ratio of adjacent tempered
# densities. Errors: contiguous time blocks resampled jointly across slots (moving blocks), so the
# covariance between edges enters the whole-profile error. Bias checks: time halves, and origin
# groups (states whose last end was the reference vs beta = 1). Runs alongside a GPU job.
import os
os.environ["JAX_PLATFORMS"] = "cpu"
import pickle, numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from tqdm.auto import tqdm

assert TAG in ("agn", "tng")                # TAG from the notebook
PILOT = f"pt_pilot_{TAG}.pkl"
BURN = 0.2                                   # fraction of production sweeps dropped
BLOCKS = (25, 100)                           # block lengths (sweeps); the longer one is saved for N1
N_BOOT = 200
MIN_GROUP = 30                               # samples per slot and origin group
rng = np.random.default_rng(0)

with open(PILOT, "rb") as f:
    base = pickle.load(f)
betas = np.asarray(base["betas"], float)
V_all = np.asarray(base["V"], float)         # (sweeps, N): V of the state at each slot, after swaps
ID_all = np.asarray(base["identity"])
T0 = int(BURN * len(V_all))
V = V_all[T0:]
T, N = V.shape
print(f"{TAG}: {N} slots, {len(V_all)} production sweeps, {T} after burn-in; "
      f"pilot Lambda {float(base['Lambda']):.1f}")

def bar(l0, l1):
    """log(Z1/Z0) by BAR from l = log q1 - log q0 on draws of 0 (l0) and of 1 (l1)."""
    M = np.log(len(l0) / len(l1))
    fin = np.concatenate([l0[np.isfinite(l0)], l1[np.isfinite(l1)]])
    g = lambda C: expit(l0 - C).sum() - expit(C - l1).sum()
    return brentq(g, fin.min() - 60.0, fin.max() + 60.0, xtol=1e-10) - M

def edges(Vs):
    """Per-edge log Z differences from per-slot sample arrays."""
    return np.array([bar((betas[k + 1] - betas[k]) * Vs[k], (betas[k + 1] - betas[k]) * Vs[k + 1])
                     for k in range(N - 1)])

def profile(Vm):
    return np.r_[0.0, np.cumsum(edges([Vm[:, k] for k in range(N)]))]

F = profile(V)
# coarse check against thermodynamic integration from slot 1 on (slot 0's E V is prior-dominated)
EV = np.array([np.mean(V[np.isfinite(V[:, k]), k]) for k in range(N)])
F_ti = np.r_[0.0, np.cumsum(0.5 * (EV[1:] + EV[:-1]) * np.diff(betas))]
print(f"log Z(1) - log Z(0) by BAR: {F[-1]:.1f}; slots 1 -> N-1: BAR {F[-1] - F[1]:.1f}, "
      f"trapezoid TI {F_ti[-1] - F_ti[1]:.1f} (coarse grid)")

# ---- joint moving-block bootstrap ----
boot = {}
for L in BLOCKS:
    nb, starts = T // L, np.arange(T - L + 1)
    out = np.empty((N_BOOT, N))
    for b in tqdm(range(N_BOOT), desc=f"bootstrap, blocks of {L}"):
        idx = (rng.choice(starts, nb)[:, None] + np.arange(L)).ravel()
        out[b] = profile(V[idx])
    boot[L] = out
    sd = out.std(0)
    E = np.diff(out, axis=1)
    c = [np.corrcoef(E[:, k], E[:, k + 1])[0, 1] for k in range(N - 2)
         if E[:, k].std() > 0 and E[:, k + 1].std() > 0]
    # occupancy with weights from F when a bootstrap profile is the truth: p_k ~ exp(e_k)
    e = out - F
    occ = np.exp(e - e.max(1, keepdims=True))
    occ = N * occ / occ.sum(1, keepdims=True)
    q = lambda x: f"{np.median(x):.2f} [{np.quantile(x, 0.1):.2f}, {np.quantile(x, 0.9):.2f}]"
    print(f"\nblocks of {L} ({nb} per resample):")
    print(f"  profile sd: endpoint {sd[-1]:.2f} nats, max {sd.max():.2f} (slot {sd.argmax()}, "
          f"beta {betas[sd.argmax()]:.3g}); per-edge sd median {E.std(0).mean():.3f}, max {E.std(0).max():.3f}")
    print(f"  adjacent-edge error correlation: mean {np.mean(c):+.2f}")
    print(f"  NRST occupancy x N (1 = uniform), median [10%, 90%]: beta = 1 level {q(occ[:, -1])}; "
          f"least-occupied level {q(occ.min(1))}")
sdL = boot[max(BLOCKS)].std(0)

# ---- bias checks ----
h = T // 2
Fa, Fb = profile(V[:h]), profile(V[h:])
d = Fa - Fb
print(f"\ntime halves: endpoint difference {d[-1]:+.2f} nats ({d[-1] / (2 * sdL[-1]):+.1f} sd); "
      f"max |difference| {np.abs(d).max():.2f} at slot {np.abs(d).argmax()} "
      f"(beta {betas[np.abs(d).argmax()]:.3g})")

last = np.full(N, -1)                        # last end per identity: 0 reference, 1 beta = 1
LAB = np.empty_like(ID_all)
for t in range(len(ID_all)):
    last[ID_all[t, 0]] = 0
    last[ID_all[t, -1]] = 1
    LAB[t] = last[ID_all[t]]
LAB = LAB[T0:]
dg = np.full((2, N - 1), np.nan)
for k in range(N - 1):
    db = betas[k + 1] - betas[k]
    for g in (0, 1):
        s0, s1 = V[LAB[:, k] == g, k], V[LAB[:, k + 1] == g, k + 1]
        if len(s0) >= MIN_GROUP and len(s1) >= MIN_GROUP:
            dg[g, k] = bar(db * s0, db * s1)
both = np.isfinite(dg).all(0)
E_sd = np.diff(boot[max(BLOCKS)], axis=1)
if both.any():
    diff = dg[0] - dg[1]
    sd_sum = np.sum(E_sd[:, both], axis=1).std()
    z = diff / np.where(E_sd.std(0) > 0, E_sd.std(0), np.nan)
    print(f"origin groups (reference-last minus beta = 1-last), {both.sum()} edges with both groups "
          f">= {MIN_GROUP} (beta {betas[np.flatnonzero(both).min()]:.3g}-{betas[np.flatnonzero(both).max() + 1]:.3g}): "
          f"summed difference {np.nansum(diff[both]):+.2f} nats (pooled sd of that sum {sd_sum:.2f})")
    top = np.argsort(-np.nan_to_num(np.abs(z)))[:5]
    print("  largest per-edge differences: " + ", ".join(
        f"edge {k} (beta {betas[k]:.3g}) {diff[k]:+.3f} ({z[k]:+.1f} sd)" for k in top))
else:
    print("origin groups: no edge with both groups present")

with open(f"n2_{TAG}.pkl", "wb") as f:
    pickle.dump({"betas": betas, "profile": F, "boot": boot, "halves": (Fa, Fb),
                 "origin_edges": dg, "burn": BURN}, f)
print(f"saved n2_{TAG}.pkl")
