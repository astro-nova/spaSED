# === SMC0 (CPU, minutes; reads P2's stored runs only): projected cost of adaptive tempered SMC with today's kernel ===
# Runs beside a GPU job: start a terminal with `JAX_PLATFORMS=cpu python` (or a second notebook kernel with that
# environment variable set before importing jax), set WD to the P2 work directory, paste this. Old pipeline (commit
# 6d0ddb8) for the readers; nothing is written.
#
# What it projects (a model, not a test of SMC; history 2026-10-22):
#   (1) schedule length: an adaptive SMC keeps the conditional ESS per step at a fraction RHO; for a population whose V
#       has sd sigma(beta) a step dbeta costs ~ dbeta^2 sigma^2 nats of ln ESS (Gaussian approximation), so the number
#       of steps over the path is M = sum dbeta * sigma / sqrt(-ln RHO). sigma(beta) from the exploration ladder's
#       per-slot V record (it includes between-island spread, which SMC's population also carries);
#   (2) rejuvenation per step: integrated autocorrelation times (Sokal window, acf averaged over lanes) of V and of
#       every standardized summary in the fixed-beta discovery and heating lanes (no swaps: SMC's mutation situation),
#       per rung; with ~250 frames per lane a tau above ~25 sweeps is a lower bound;
#   (3) cost = N particles x sum over steps of K(beta) sweeps x seconds per replica-sweep (the exploration ladder's
#       measured production rate), for K = tau_V (weights refresh) and K = tau_slow (slowest summary decorrelates once
#       per step; conservative: SMC need not equilibrate each step, review 2026-10-22).
# Pre-stated reading: GPU h at N = 512 and K = tau_slow below ~10 h -> a bounded SMC screen is worth considering after
# P2b; above ~30 h -> defer SMC firmly; in between -> undecided (the cheaper K = tau_V column then matters).
# Not measured here: island-weight reproducibility, genealogy collapse, behaviour of populations far from equilibrium.

import numpy as np
try:                                            # old code (commit 6d0ddb8)
    from spased.fitting import pipeline as pl
except ImportError:                             # after the six-stage rework: frozen copy
    from spased.dev import p2_pipeline_frozen as pl

WD = WD if "WD" in globals() else "../data/manda-agn/obj800993163492677125/pipeline_test"   # the P2 work directory
RHO = 0.5                                 # conditional ESS fraction kept per step
N_PARTICLES = (256, 512, 1024)

pipe = pl._Pipeline(None, None, None, None, WD, None, None, None, 0)     # reads the state and run files only
ST, D = pipe.ST, pipe.ST["discovery"]
ex = pl._load(pipe.path("explore.pkl"))
bex = np.asarray(ex["betas"], float)
Vex = np.asarray(ex["V"], float)                                          # (sweeps, slots)
n_sw, n_sl = Vex.shape
sec_rep = float(np.median(np.asarray(ex["seconds"], float))) / n_sl     # per replica-sweep (per-sweep records)


def tau_int(series):
    """Integrated autocorrelation time of equal-length series (n_t, n_series): acf averaged over the series,
    Sokal's automatic window (c = 5)."""
    x = np.asarray(series, float)
    x = x - x.mean(0)
    n = len(x)
    var = (x ** 2).mean(0)
    ok = var > 0
    if n < 20 or not ok.any():
        return np.nan
    f = np.fft.rfft(x[:, ok], 2 * n, axis=0)
    acf = np.fft.irfft(f * np.conj(f), axis=0)[:n] / (n * var[ok])
    acf = acf.mean(1)
    tau = 1.0
    for m in range(1, n):
        tau = 1.0 + 2.0 * acf[1:m + 1].sum()
        if m >= 5 * tau:
            break
    return float(max(tau, 1.0))


# ---- (2b) persistence between lanes within one island (added after the first run, 2026-10-22) ----
# tau_int centres every lane on its own mean, so persistent lane offsets (SC1: lane means spread 5-13x beyond the
# within-lane prediction) are invisible to it. Batch means with each lane as one batch see them: tau ~ n_t x
# var(lane means) / pooled within-lane variance, per feature, with lanes grouped by the frozen region (leaf) they
# mostly occupy (islands are carried by SMC's weights; only within-island persistence must be mixed away).
PQ = ST["partition"].get("p2b", {}).get("original") or ST["partition"]
LEAVES = list(PQ["leaves"])


def lane_tau(Xs, min_lanes=3):
    S, V = Xs[..., :-1], Xs[..., -1]
    lab = np.full(S.shape[:2], -1)
    fS, fV = S.reshape(-1, S.shape[-1]), V.reshape(-1)
    for l in LEAVES:
        lab[pl._inside(PQ["regions"][l], fS, fV).reshape(S.shape[:2])] = l
    major = np.array([np.bincount(c[c >= 0], minlength=max(LEAVES) + 1).argmax() if (c >= 0).any() else -1
                      for c in lab.T])
    out = []
    for l in LEAVES:
        cols = major == l
        if cols.sum() < min_lanes:
            continue
        Z = Xs[:, cols]
        out.append(len(Z) * Z.mean(0).var(0, ddof=1) / np.maximum(Z.var(0).mean(0), 1e-30))
    return np.max(out, axis=0) if out else None


# ---- (2) tau per rung from the fixed-beta lanes ----
rungs = {}
X, _ = pipe.frames()
sources = [("discovery", X, np.asarray(D["lane_slot"]), np.asarray(D["lane_kind"]))]
if ST.get("heat"):
    Xh, _ = pipe.frames("heat")
    sources.append(("heat", Xh, np.asarray(ST["heat"]["lane_slot"]), None))
for s, b in zip(D["slots"], D["rung_betas"]):
    blocks = []
    for name, XX, lane_slot, kind in sources:
        cols = lane_slot == s
        if kind is not None:
            cols &= kind != "quench"                                       # quench lanes are relaxation transients
        if cols.any():
            blocks.append(XX[:, cols])
    if not blocks:
        continue
    n_t = min(len(x) for x in blocks)
    Xs = np.concatenate([x[:n_t] for x in blocks], axis=1)                 # (n_t, lanes, F + 1)
    moving = np.std(Xs[..., -1], axis=0) > 1e-6                            # drop lanes whose V never changes (frozen)
    Xs = Xs[:, moving]
    tv = tau_int(Xs[..., -1])
    Z = (Xs[..., :-1] - Xs[..., :-1].mean((0, 1))) / (Xs[..., :-1].std((0, 1)) + 1e-12)
    ts = np.array([tau_int(Z[..., j]) for j in range(Z.shape[-1])])
    tl = lane_tau(Xs)
    rungs[float(b)] = {"tau_V": tv, "tau_slow": float(np.nanmax(ts)), "tau_med": float(np.nanmedian(ts)),
                       "lanes": int(Xs.shape[1]), "frames": n_t, "frozen": int((~moving).sum()),
                       "lane_V": np.nan if tl is None else float(tl[-1]),
                       "lane_slow": np.nan if tl is None else float(np.nanmax(tl[:-1]))}
    r = rungs[float(b)]
    r["tau_lane_slow"] = float(np.nanmax([r["tau_slow"], r["lane_slow"]]))
print("=== rejuvenation: integrated autocorrelation times in fixed-beta lanes (sweeps; > ~25 = lower bound) ===")
for b, r in rungs.items():
    print(f"   beta {b:.4f}: tau_V {r['tau_V']:6.1f}, summaries median {r['tau_med']:6.1f}, slowest {r['tau_slow']:6.1f} "
          f"({r['lanes']} lanes x {r['frames']} frames; frozen lanes dropped {r['frozen']})\n"
          f"      between lanes within an island (batch means): V {r['lane_V']:7.1f}, slowest summary {r['lane_slow']:7.1f}"
          f"  -> K used for the last column {r['tau_lane_slow']:.1f}")
rb = np.array(sorted(rungs))


def k_at(beta, key):
    """Sweeps per step at beta: log-beta interpolation between rungs, constant beyond them."""
    vals = np.array([rungs[b][key] for b in rb])
    return float(np.interp(np.log(max(beta, rb[0])), np.log(rb), vals))


# ---- (1) schedule from the exploration ladder's V spread ----
sig = Vex.std(0)
KEYS = ("tau_V", "tau_slow", "tau_lane_slow")
steps, ks = [], {k: [] for k in KEYS}
print(f"\n=== schedule: steps for conditional ESS {RHO} per step (Gaussian approximation; K below beta "
      f"{rb[0]:.4f} is that rung's value, an extrapolation) ===")
band_edges = [0, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0 + 1e-9]
band = {i: [0.0] * (1 + len(KEYS)) for i in range(len(band_edges) - 1)}
for k in range(1, n_sl - 1):
    db = bex[k + 1] - bex[k]
    m = db * 0.5 * (sig[k] + sig[k + 1]) / np.sqrt(-np.log(RHO))
    bm = 0.5 * (bex[k] + bex[k + 1])
    steps.append(m)
    i = int(np.searchsorted(band_edges, bm, side="right") - 1)
    band[i][0] += m
    for j, key in enumerate(KEYS):
        ks[key].append(m * k_at(bm, key))
        band[i][1 + j] += ks[key][-1]
for i, row in band.items():
    if row[0] > 0:
        print(f"   beta {band_edges[i]:.0e}-{min(band_edges[i + 1], 1):.0e}: {row[0]:7.1f} steps; sweeps per particle "
              + ", ".join(f"K={key} {v:7.0f}" for key, v in zip(KEYS, row[1:])))
M = float(np.sum(steps))
sw = {key: float(np.sum(ks[key])) for key in KEYS}
print(f"   total: {M:.0f} steps (from beta {bex[1]:.2g}; the prior-to-slot-1 step is not counted); sweeps per particle "
      + ", ".join(f"{sw[key]:.0f} (K = {key})" for key in KEYS))

# ---- (3) cost ----
print(f"\n=== projected GPU cost at {sec_rep:.3f} s per replica-sweep (exploration ladder's production rate) ===")
for n in N_PARTICLES:
    print(f"   N = {n:5d}: " + "; ".join(f"K = {key} {n * sw[key] * sec_rep / 3600:7.1f} GPU h" for key in KEYS))
print(f"   compare: this source's run so far {ST['seconds'] / 3600:.1f} GPU h (exploration, discovery, heating, stage 4)")
h512 = 512 * sw["tau_lane_slow"] * sec_rep / 3600
print("   reading (pre-stated; K = tau_lane_slow, which sees persistent lane offsets): "
      + ("a bounded SMC screen is worth considering after P2b" if h512 < 10 else
         "defer SMC firmly" if h512 > 30 else "undecided; see the K = tau_V column"))
