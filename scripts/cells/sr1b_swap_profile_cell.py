# === SR1b (CPU seconds, numpy only; standalone, runs beside SR1): is a restricted ladder blocked, or just slow? ===
# The restricted ladders confine each child to one frozen region, so the configuration-switching barrier at the front is
# removed by construction; what remains should be the ordinary traversal time (~N (1 + Lambda) sweeps one way). Two ways
# this can fail: a within-basin front (a pair with rejection near 1 inside the ladder) or sub-basins inside the region.
# From a COPY of SR1's state file (SR1 rewrites it): per ladder, the swap rejection per adjacent pair (beta), the
# bottleneck pairs (rejection > 0.8), Lambda inside the ladder (slot 0's decoupled pair excluded), and how far each
# replica has travelled along the ladder (range of slots visited; the share that has spanned the slots below and above
# the bottleneck). Reading: no pair > 0.9 and replicas spreading steadily -> slow, as expected; a persistent pair near
# 1.0 with replicas confined to one side -> blocked (the region's ladder needs a different design, not more sweeps).
# Run: python scripts/cells/sr1b_swap_profile_cell.py   (from the directory holding sr1_agn_state.pkl)
import pickle, shutil, numpy as np

shutil.copy("sr1_agn_state.pkl", "sr1_agn_state_copy.pkl")
with open("sr1_agn_state_copy.pkl", "rb") as f:
    ST = pickle.load(f)
for (c, g), res in ST["ladders"].items():
    b = np.asarray(res["betas"], float)
    sp = np.asarray(res["swap_prob"], float)                         # (n, N - 1); NaN where the pair was not attempted
    n = len(sp)
    with np.errstate(invalid="ignore"):
        rej = 1.0 - np.nanmean(sp, axis=0)
    inner = rej[1:]                                                  # pairs (1,2) .. (N-2, N-1); pair 0 is the reference
    lam = float(np.nansum(inner))
    worst = np.argsort(-np.nan_to_num(inner))[:3] + 1
    ident = np.asarray(res["identity"], int)                         # (n, N): replica id at each slot
    N = ident.shape[1]
    slot_of = np.zeros((n, N), int)
    for t in range(n):
        slot_of[t, ident[t]] = np.arange(N)
    rs = slot_of[:, 1:] if np.all(ident[:, 0] == ident[0, 0]) else slot_of
    lo, hi = rs.min(0), rs.max(0)
    span = hi - lo
    k_w = int(worst[0])
    cross = np.mean((lo <= k_w) & (hi >= k_w + 1))
    halves = [np.median((slot_of[t0:t1].max(0) - slot_of[t0:t1].min(0))[1:]) for t0, t1 in ((0, n // 2), (n // 2, n))]
    print(f"ladder {c}{g} ({n} sweeps, {N - 1} rungs): Lambda inside {lam:.1f}; mean rejection {np.nanmean(inner):.2f}; "
          f"worst pairs " + ", ".join(f"{b[k]:.4f}->{b[k + 1]:.4f} {rej[k]:.2f}" for k in worst)
          + f"; replicas' slot range median {np.median(span):.0f} (max {span.max()}), per half {halves[0]:.0f} / "
          f"{halves[1]:.0f}; share that crossed the worst pair {cross:.2f}; round trips {res.get('round_trips', 0)}, "
          f"tours {res.get('tours', 0)}")
    bad = np.flatnonzero(inner > 0.8) + 1
    if bad.size:
        print("   pairs with rejection > 0.8: " + ", ".join(f"{b[k]:.4f}->{b[k + 1]:.4f} ({rej[k]:.2f})" for k in bad))

# ---- SR1's gate log (latest entry per part) and phases ----
print(f"\nSR1 phases: anchors {ST['anchor']['phase']} ({len(ST['anchor']['res'].get('V', []))} sweeps), children "
      + ", ".join(f"{c} {ST['child_phase'][c]}" for c in "LM") + f"; settle ends {ST.get('settle_end', {})}; GPU h "
      f"{ST['seconds'] / 3600:.2f}")
last = {}
for part, n_, g_ in ST["log"]:
    last[part] = (n_, g_)
for part, (n_, g_) in last.items():
    if part == "anchor":
        print(f"   anchors at {n_} sweeps: " + "; ".join(
            f"slot {s}: d {v['d']:+.2f} +- {v['se']:.2f}, crossings L->M {v['up']} M->L {v['dn']}, p(L) {v['p_L']:.3f}"
            for s, v in g_.items()))
    else:
        print(f"   child {part} at {n_} sweeps: ladder sums {g_['sums'][0]:.2f} / {g_['sums'][1]:.2f}, d {g_['d']:+.2f} +- "
              f"{g_['se']:.2f}, round trips {g_['trips']}, gate {'PASS' if g_['ok'] else 'no'}")
hist = {}
for part, n_, g_ in ST["log"]:
    if part != "anchor":
        hist.setdefault(part, []).append((n_, g_["d"], g_["se"]))
for part, h in hist.items():
    print(f"   child {part} d +- se by check: " + ", ".join(f"{n_}: {d:+.2f}+-{s:.2f}" for n_, d, s in h[::max(1, len(h) // 8)]))
