# === K0 (CPU, minutes; reads P2's stored runs): what is slow in today's kernel, and is it tied to the prior bounds? ===
# Runs beside a GPU job in a SECOND kernel started with JAX_PLATFORMS=cpu (set os.environ before importing jax), after
# the notebook setup cell (needs `model` for the layout: names, theta_index, bounds), with WD = the P2 work directory.
# Old pipeline (commit 6d0ddb8) for the readers; nothing is written. Diagnostics only (benchmark rule: no method input).
#
# Question (history 2026-10-15 "top lead", never intervened on): do the persistent slow directions live where
# parameters pile up against their prior bounds? The sampler maps doubly bounded parameters through a sigmoid, so mass
# piled at a bound becomes a long tail in the sampling coordinates with position-dependent curvature: "locally stiff
# but extended over 5-7 sd" (G2a'/G2a'') would follow.
# Per discovery rung (fixed-beta lanes without swaps: discovery own/seed lanes + heating lanes; quench lanes excluded):
#   (a) the slowest summaries by name: between-lane persistence within one frozen region (batch means, lanes as
#       batches: n_t var(lane means) / within-lane variance; > n_t = not resolved in the window) and within-lane tau;
#   (b) bound occupancy: share of values within EDGE of the prior width from either bound, per bounded free parameter
#       (all pixels), from the lanes' kept states;
#   (c) the link: across lanes, Spearman correlation of each slow summary's lane mean with each parameter's lane
#       bound-occupancy.
# Pre-stated reading:
#   - supported: at beta = 1 (and 0.2793) most of the top-5 slow summaries involve parameters with occupancy >= 0.2, and
#     their lane offsets correlate with occupancy (|rho| >= 0.6 for at least half of them) -> a bound-handling kernel
#     change (e.g. reflective HMC in the physical box for bounded parameters) is the screen to design for after P2b;
#   - not supported: slow summaries mostly in parameters with occupancy < 0.05, or |rho| < 0.3 throughout -> the lead
#     weakens; the collective levels (logzsol / logmass / AGN core) are the next target;
#   - otherwise mixed; report as such.

import numpy as np
from scipy.stats import spearmanr
try:                                            # old code (commit 6d0ddb8)
    from spased.fitting import pipeline as pl
except ImportError:                             # after the six-stage rework: frozen copy
    from spased.dev import p2_pipeline_frozen as pl

WD = WD if "WD" in globals() else "../data/manda-agn/obj800993163492677125/pipeline_test"
EDGE = 0.02                        # "at the bound": within 2% of the prior width
TOP = 6                            # slow summaries listed per rung
pipe = pl._Pipeline(None, None, None, None, WD, None, None, None, 0)
ST, D = pipe.ST, pipe.ST["discovery"]
ex = pl._load(pipe.path("explore.pkl"))
NAMES = list(ex["summary_names"])
PQ = ST["partition"].get("p2b", {}).get("original") or ST["partition"]
LEAVES = list(PQ["leaves"])
lay = model.layout
lo, hi = lay.bounds() if callable(lay.bounds) else lay.bounds
lo, hi = np.asarray(lo, float), np.asarray(hi, float)
BOUNDED = [n for n in lay.free_names
           if np.all(np.isfinite(lo[model.theta_index[n]])) and np.all(np.isfinite(hi[model.theta_index[n]]))]


def tau_int(x):
    x = np.asarray(x, float)
    x = x - x.mean(0)
    n, var = len(x), (x ** 2).mean(0)
    ok = var > 0
    if n < 20 or not ok.any():
        return np.nan
    f = np.fft.rfft(x[:, ok], 2 * n, axis=0)
    acf = (np.fft.irfft(f * np.conj(f), axis=0)[:n] / (n * var[ok])).mean(1)
    tau = 1.0
    for m in range(1, n):
        tau = 1.0 + 2.0 * acf[1:m + 1].sum()
        if m >= 5 * tau:
            break
    return float(max(tau, 1.0))


def majority_leaf(Xs):
    S, V = Xs[..., :-1], Xs[..., -1]
    lab = np.full(S.shape[:2], -1)
    fS, fV = S.reshape(-1, S.shape[-1]), V.reshape(-1)
    for l in LEAVES:
        lab[pl._inside(PQ["regions"][l], fS, fV).reshape(S.shape[:2])] = l
    return np.array([np.bincount(c[c >= 0], minlength=max(LEAVES) + 1).argmax() if (c >= 0).any() else -1
                     for c in lab.T])


def occupancy(th):
    """(n_states, ndim) -> {param: share of entries within EDGE of a bound}."""
    out = {}
    for n in BOUNDED:
        idx = model.theta_index[n]
        w = hi[idx] - lo[idx]
        v = th[:, idx]
        out[n] = float(np.mean((v - lo[idx] < EDGE * w) | (hi[idx] - v < EDGE * w)))
    return out


sources = [("discovery", np.asarray(D["lane_slot"]), np.asarray(D["lane_kind"]))]
if ST.get("heat"):
    sources.append(("heat", np.asarray(ST["heat"]["lane_slot"]), None))
frames = {w: pipe.frames(w) for w, _, _ in sources}
summary = {}
for s, b in zip(D["slots"], D["rung_betas"]):
    Xb, Tb = [], []
    for w, lane_slot, kind in sources:
        cols = lane_slot == s
        if kind is not None:
            cols &= kind != "quench"
        if cols.any():
            X, kept = frames[w]
            Xb.append(X[:, cols])
            Tb.append(kept["theta"][:, cols])
    if not Xb:
        continue
    n_t = min(len(x) for x in Xb)
    n_k = min(len(t) for t in Tb)
    Xs = np.concatenate([x[:n_t] for x in Xb], axis=1)                    # (n_t, lanes, F + 1)
    Ts = np.concatenate([t[:n_k] for t in Tb], axis=1)                    # (n_kept, lanes, ndim)
    major = majority_leaf(Xs)
    # (a) slow summaries
    ratio = np.full(Xs.shape[-1] - 1, np.nan)
    for l in LEAVES:
        cols = major == l
        if cols.sum() < 3:
            continue
        Z = Xs[:, cols, :-1]
        r = len(Z) * Z.mean(0).var(0, ddof=1) / np.maximum(Z.var(0).mean(0), 1e-30)
        ratio = np.fmax(ratio, r)
    order = [j for j in np.argsort(-np.nan_to_num(ratio, nan=-1))[:TOP]]
    tau_w = {j: tau_int(Xs[..., j]) for j in order}
    # (b) occupancy, pooled and per lane
    occ = occupancy(Ts.reshape(-1, Ts.shape[-1]))
    occ_lane = [occupancy(Ts[:, j]) for j in range(Ts.shape[1])]
    # (c) link across lanes
    print(f"\n=== beta {b:.4f}: {Xs.shape[1]} lanes x {n_t} frames (kept states {n_k} per lane); leaves per lane "
          f"{dict(zip(*np.unique(major, return_counts=True)))} ===")
    print("   bound occupancy (share within {:.0%} of the prior width of a bound), params >= 0.05: ".format(EDGE)
          + (", ".join(f"{n} {v:.2f}" for n, v in sorted(occ.items(), key=lambda kv: -kv[1]) if v >= 0.05) or "none"))
    lane_means = Xs[..., :-1].mean(0)                                     # (lanes, F)
    rows = []
    for j in order:
        best = []
        for n in BOUNDED:
            o = np.array([ol[n] for ol in occ_lane])
            if np.ptp(o) == 0:
                continue
            rho = spearmanr(lane_means[:, j], o).correlation
            if np.isfinite(rho):
                best.append((abs(rho), rho, n))
        best.sort(reverse=True)
        rows.append((NAMES[j], ratio[j], tau_w[j], best[:3]))
        print(f"   slow: {NAMES[j]:28s} between-lane {ratio[j]:8.1f}{' (> n_t: unresolved)' if ratio[j] > n_t else ''}, "
              f"within-lane tau {tau_w[j]:5.1f}; lane offsets vs occupancy: "
              + (", ".join(f"{n} rho {r:+.2f}" for _, r, n in best[:3]) or "no varying occupancy"))
    summary[float(b)] = {"occ": occ, "rows": rows}

# ---- reading (pre-stated) ----
print("\n=== reading ===")
for b in (1.0, 0.2793):
    key = min(summary, key=lambda x: abs(x - b)) if summary else None
    if key is None:
        continue
    rows, occ = summary[key]["rows"], summary[key]["occ"]
    top5 = rows[:5]
    involved = [any(p in name for p in occ if occ[p] >= 0.2) for name, *_ in top5]
    linked = [bool(best) and best[0][0] >= 0.6 for *_, best in top5]
    weak = all((not best) or best[0][0] < 0.3 for *_, best in top5)
    low_occ = sum(any(p in name for p in occ if occ[p] < 0.05) for name, *_ in top5) >= 3
    verdict = ("supported" if sum(involved) >= 3 and sum(linked) >= len(top5) / 2 else
               "not supported" if low_occ or weak else "mixed")
    print(f"   beta {key:.4f}: top-5 slow summaries with a parameter at occupancy >= 0.2: {sum(involved)}/5; "
          f"lane offsets linked (|rho| >= 0.6): {sum(linked)}/5 -> {verdict}")
