# Fronts in a finished NRPT run, and whether each lineage persists beyond its front (user 2026-11-23, options 1 and 2
# after the TNG origin-memory finding; history). Driver functions: nrpt_physical.ladder_split / lineage_sides /
# run_fixed_beta (CPU tests: tests/dev/test_nrpt_physical.py -k "ladder_split or fixed_beta").
# Option 1 (CPU, ~1-3 min): a front = a band of rungs no replica traverses although state-independent swaps with the
#   run's own pair acceptances would (the null); the replicas on its two sides are lineages, labelled by the side they
#   were last on. No labels, summaries or thresholds chosen by hand: the reading of p0 is the user's.
# Option 2 (GPU): chains at fixed rungs with exactly the run's frozen production kernel there (metric slot + (eps, L)
#   distribution), no swaps, started from the OTHER lineage's final states: hot-lineage states at three rungs colder
#   than the front (the first rung the cold lineage holds alone, the log-beta midpoint to 1, and beta = 1), cold-
#   lineage states at the last rung the hot lineage holds alone. Duration: the run's production length (would such a
#   state, carried there, decay within one production run?). Measure: the RMS over all summaries of z-scores against
#   the rung's production distribution (the resident lineage); the envelope = the largest such distance of any
#   production sample at that rung (run-derived).
# Pre-stated reading per arm: chains enter the envelope and stay -> that lineage's state decays at that beta (not a
#   separate configuration there, for this kernel and duration); chains stay outside with no trend over the last half
#   -> it persists (a separate configuration; at beta = 1 it needs a weight: step 3); still trending -> undecided at
#   this duration. Kernel health is printed with it (low acceptance = the frozen metric fits the foreign state badly:
#   then "persists" may be the kernel, not the posterior).
# V of the two lineages at the band's rungs (history 2026-11-23; corrected on review): the standardized separation d
#   and overlap say how well V CLASSIFIES the configurations. They describe states inside the two configurations, not
#   the connecting states (scarcely visited), so they neither establish nor rule out that a V-bias (multicanonical)
#   would improve crossings. p0 / p_rel assume Poisson counts (correlated traversals, many overlapping bands): a
#   diagnostic score, not a calibrated significance.
# Option 2's reading is limited (review): staying separate can be poor movement under the resident lineage's frozen
#   metric (high acceptance does not guarantee useful movement); entering the envelope is evidence of relaxation, not
#   proof that the full distributions agree. TNG only: the AGN host needs the same test on its own model.
# Needs: N_PATH (nrpt_physical_cell.py [N0]); `target` (scene_target_cell.py [S0], the same image); WORKDIR.
# Option 2 is one GPU job: run when nothing else uses the GPU.
import os
import time
import numpy as np
from spased.dev import nrpt_physical as nr

# %% [F0] option 1: fronts from the replica index records (CPU)
F_NULL = 8                      # Monte Carlo replicates of the null index process (precision of its expectation)
st_f = nr.load_checkpoint(N_PATH)
P_f = st_f["prod"]
b_f = np.asarray(st_f["betas"], np.float64)
rep_f = np.stack(P_f["rep"]).astype(np.int64)
swap_f = np.stack(P_f["swap"]).astype(np.float64)
T_f, N_f = rep_f.shape
t0 = time.perf_counter()
sp_f = nr.ladder_split(rep_f, swap_f, n_null=F_NULL, seed=0)
print(f"[F0] {T_f} production sweeps, {N_f} rungs; {len(sp_f['bands'])} minimal untraversed bands "
      f"({time.perf_counter() - t0:.0f} s). Smallest p_rel first (p_rel = chance of no traversal at the run's own "
      f"typical transport, baseline x null; p0 = under the raw independent-swap null):")
for d in sp_f["bands"][:6]:
    a, b = d["a"], d["b"]
    print(f"   rungs {a:3d}-{b:3d} (beta {b_f[a]:.3g}-{b_f[b]:.3g}): 0 traversals, null expects {d['null']:.1f}, "
          f"baseline ratio {d['baseline']:.2f} -> expected {d['expected_rel']:.1f}, p_rel {d['p_rel']:.2g} "
          f"(p0 {d['p0']:.2g})")
FRONT = sp_f["bands"][0] if sp_f["bands"] else None
if FRONT is None:
    print("[F0] no untraversed band: no front in this run")
else:
    a_f, b_f_ = FRONT["a"], FRONT["b"]
    print(f"[F0] FRONT = rungs {a_f}-{b_f_} (beta {b_f[a_f]:.3g}-{b_f[b_f_]:.3g}); is p_rel {FRONT['p_rel']:.2g} a front? "
          f"(the user's reading). Neighbouring bands observed / null: "
          f"[{a_f + 1}, {b_f_}] {sp_f['obs'][a_f + 1, b_f_]} / {sp_f['null'][a_f + 1, b_f_]:.1f}; "
          f"[{a_f}, {b_f_ - 1}] {sp_f['obs'][a_f, b_f_ - 1]} / {sp_f['null'][a_f, b_f_ - 1]:.1f}")

# %% [F0b] (added 2026-11-23 after [F0]) a front or generally slow transport? Observed / null traversals for bands
# of fixed width at every position: a front is a narrow dip in the ratio; slow transport everywhere (the null is
# optimistic: history §3.5) is a uniformly low ratio. Widths: the front's own and the wider bands' (from [F0]).
w_list = sorted({d["b"] - d["a"] for d in sp_f["bands"][:5]})
for w in w_list:
    rr = []
    for a in range(0, N_f - w):
        nl = sp_f["null"][a, a + w]
        rr.append((a, sp_f["obs"][a, a + w], nl))
    print(f"[F0b] width {w}: band start / beta: observed / null (ratio)")
    print("   " + "; ".join(f"{a} ({b_f[a]:.2g}): {o}/{nl:.0f} ({o / nl:.2f})" if nl > 0 else f"{a}: {o}/0"
                          for a, o, nl in rr[::max(1, len(rr) // 24)]))

# %% [F1] lineages at the front; check against the benchmark label of scripts/archive/cells/tng_origin_memory_cell [O3] if it ran
# (evaluation only); V separation of the lineages at the band's rungs (step-3 feasibility)
lin_f, lin_rep_f = nr.lineage_sides(rep_f, a_f, b_f_)                   # (T, N): -1 hot, +1 cold, 0 unseen
V_f = np.stack(P_f["V"]).astype(np.float64)
show_f = range(max(1, a_f - 2), min(N_f, b_f_ + 3))
has_lab = "young" in globals() and np.shape(young) == (T_f, N_f)
print(f"[F1] {'rung':>4s} {'beta':>9s} {'hot':>6s} {'cold':>6s} {'unseen':>6s}"
      + (f" {'agree w/ [O3]':>13s}" if has_lab else "") + f" {'V sep d':>8s} {'overlap':>8s}")


def _overlap(x, y):
    """Overlap coefficient of two samples on a shared histogram (sqrt of the pooled count bins; descriptive)."""
    e = np.histogram_bin_edges(np.concatenate([x, y]), bins=int(np.sqrt(len(x) + len(y))))
    px = np.histogram(x, e)[0] / len(x)
    py = np.histogram(y, e)[0] / len(y)
    return float(np.minimum(px, py).sum())


for k in show_f:
    h, c, u = (lin_f[:, k] == -1), (lin_f[:, k] == 1), (lin_f[:, k] == 0)
    row = f"[F1] {k:4d} {b_f[k]:9.3g} {h.mean():6.3f} {c.mean():6.3f} {u.mean():6.3f}"
    if has_lab:
        sn = ~u
        row += f" {np.mean((lin_f[sn, k] == -1) == young[sn, k]):13.3f}"
    if h.sum() > 2 and c.sum() > 2:
        vh, vc = V_f[h, k], V_f[c, k]
        sd = np.sqrt(0.5 * (vh.var(ddof=1) + vc.var(ddof=1)))
        row += f" {(vc.mean() - vh.mean()) / sd:8.2f} {_overlap(vh, vc):8.2f}"
    print(row)
print("[F1] V sep d = (mean V cold - mean V hot) / pooled sd at that rung; overlap 1 = identical V distributions, "
      "0 = disjoint. Multicanonical in V needs d >> 1 (V tells the lineages apart)")

# %% [F2] option 2: design of the fixed-beta chains (CPU; prints the cost before any GPU work)
F_PER_ARM = 8                   # chains per arm (cost); distinct starts when the run has enough final states
F_SWEEPS = T_f                  # the run's production length
F_INBAND = False                # also both lineages at the band's most mixed rung (crossing check; ~+2 arms of cost)
hot_only = [k for k in range(1, N_f) if not np.any(lin_f[:, k] == 1)]
cold_only = [k for k in range(1, N_f) if not np.any(lin_f[:, k] == -1)]
h0 = max(k for k in hot_only if k <= b_f_)
c0 = min(k for k in cold_only if k >= a_f)
mid = int(np.argmin(np.abs(np.log(b_f[1:]) - 0.5 * (np.log(b_f[c0]) + np.log(b_f[-1]))))) + 1
fin = lin_f[-1]                                                         # lineage of each rung's final state
hot_starts = [k for k in sorted(range(1, N_f), reverse=True) if fin[k] == -1]
cold_starts = [k for k in range(1, N_f) if fin[k] == 1]


def _starts(ks, n):
    return [ks[i % len(ks)] for i in range(n)]


arms_f = [("hot lineage @ first cold-only rung", c0, _starts(hot_starts, F_PER_ARM)),
          ("hot lineage @ log-midpoint", mid, _starts(hot_starts, F_PER_ARM)),
          ("hot lineage @ beta 1", N_f - 1, _starts(hot_starts, F_PER_ARM)),
          ("cold lineage @ last hot-only rung", h0, _starts(cold_starts, F_PER_ARM))]
if F_INBAND:
    k_mix = int(np.argmin(np.abs((lin_f == -1).mean(axis=0)[1:] - 0.5))) + 1
    arms_f += [("hot lineage @ most mixed rung", k_mix, _starts(hot_starts, F_PER_ARM)),
               ("cold lineage @ most mixed rung", k_mix, _starts(cold_starts, F_PER_ARM))]
rungs_f = np.concatenate([[k] * len(s_) for _, k, s_ in arms_f])
src_f = np.concatenate([s_ for _, _, s_ in arms_f])
arm_of = np.concatenate([[i] * len(s_) for i, (_, _, s_) in enumerate(arms_f)])
th0_f = np.asarray(st_f["theta"], np.float32)[src_f]
tp_ = P_f.get("time") or {}
B_f = int(st_f["settings"]["batch_size"])
if tp_.get("calls"):
    s_call = tp_["kernel"] / tp_["calls"]
else:                                   # older checkpoints without timing records: production seconds / calls made
    s_call = (st_f["seconds"] - P_f["t0"]) / (T_f * -(-(N_f - 1) // B_f))
n_calls = -(-len(rungs_f) // B_f)
for (nm, k, s_) in arms_f:
    print(f"[F2] {nm:36s}: rung {k:3d} (beta {b_f[k]:.3g}); starts from rungs {sorted(set(s_))} "
          f"({len(set(s_))} distinct)")
print(f"[F2] {len(rungs_f)} chains x {F_SWEEPS} sweeps; {n_calls} kernel calls per sweep at ~{s_call:.2f} s per call "
      f"(production's mean) -> ~{n_calls * s_call * F_SWEEPS / 3600:.2f} h (beta-1 arms have longer L: more)")

# %% [F3] option 2: run (GPU; resumable; F3_CAP_H the wall cap of this call)
F3_CAP_H = None
assert F3_CAP_H is not None, "set F3_CAP_H (hours for this call) after reading [F2]'s cost"
F_PATH = os.path.join(WORKDIR, "nrpt_front_fixed.pkl")
fx_f = nr.run_fixed_beta(target, st_f, rungs_f, th0_f, F_SWEEPS, seed=1, checkpoint_path=F_PATH,
                         time_budget=3600 * F3_CAP_H)
print(f"[F3] status {fx_f['status']}, sweep {fx_f['sweep']} of {F_SWEEPS}, {fx_f['seconds'] / 3600:.2f} h")

# %% [F4] option 2: reading (CPU)
fx_f = nr.load_checkpoint(F_PATH)
S_prod = np.stack(P_f["S"]).astype(np.float64)                          # (T, N, Q)
S_fx = np.stack(fx_f["rec"]["S"]).astype(np.float64)                    # (n, C, Q)
V_fx = np.stack(fx_f["rec"]["V"]).astype(np.float64)
A_fx = np.stack(fx_f["rec"]["accp"]).astype(np.float64)
n_fx = len(S_fx)
qs = [0, n_fx // 4, n_fx // 2, 3 * n_fx // 4, n_fx - 1]
print(f"[F4] {n_fx} sweeps per chain. D = RMS z over the {S_prod.shape[2]} summaries vs the rung's production "
      f"distribution; envelope = max D of the production samples there")
# (fixed 2026-11-23 after the TNG run: the reference is the RESIDENT lineage's production samples only; a rung inside
# the band also holds a few states of the other / unseen lineage, which inflated the envelope at rung 26)
resident = {i: (1 if nm.startswith("hot") else -1) for i, (nm, _, _) in enumerate(arms_f)}
for i, (nm, k, _) in enumerate(arms_f):
    rs = lin_f[:, k] == resident[i]
    Sk = S_prod[rs, k]
    mu, sd = Sk.mean(0), Sk.std(0, ddof=1)
    sd = np.where(sd > 0, sd, np.nan)
    D_prod = np.sqrt(np.nanmean(((Sk - mu) / sd) ** 2, axis=1))
    env = float(D_prod.max())
    vmu, vsd = V_f[rs, k].mean(), V_f[rs, k].std(ddof=1)
    print(f"[F4] reference at rung {k}: {int(rs.sum())} production samples of the resident lineage "
          f"({'cold' if resident[i] == 1 else 'hot'})")
    cs = np.where(arm_of == i)[0]
    acc_k = (np.nanmean(np.stack(P_f["accp"])[:, k]) if P_f.get("accp")      # older runs: realised acceptance
             else np.mean(np.stack(P_f["acc"])[:, k]))
    print(f"[F4] {nm} (rung {k}, beta {b_f[k]:.3g}): envelope {env:.2f} (production median {np.median(D_prod):.2f}); "
          f"acceptance probability {A_fx[:, cs].mean():.2f} (production at this rung {acc_k:.2f}; far below = the "
          f"frozen kernel does not fit the foreign state: then the arm says nothing about the posterior)")
    for c in cs:
        D = np.sqrt(np.nanmean(((S_fx[:, c] - mu) / sd) ** 2, axis=1))
        inside = D <= env
        first = int(np.argmax(inside)) if inside.any() else None
        hq = D[n_fx // 2:]
        print(f"      chain {c:3d} (start rung {src_f[c]:3d}): D at {qs} = "
              + " ".join(f"{D[q]:6.2f}" for q in qs)
              + f"; first inside {first if first is not None else 'never'}; inside in the last half "
              f"{inside[n_fx // 2:].mean():.2f}; last-half trend (Q4 - Q3 mean) "
              f"{hq[len(hq) // 2:].mean() - hq[:len(hq) // 2].mean():+.2f}; V z end {(V_fx[-1, c] - vmu) / vsd:+.1f}")
