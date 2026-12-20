# === K3 (CPU, minutes; reads P2b's stored runs): can one region's segment be assembled from two sources? ===
# Runs beside a GPU job: a terminal with `JAX_PLATFORMS=cpu python` (no model needed), WD = the P2 work directory.
# Old pipeline (commit 6d0ddb8) for the readers; nothing is written. Review (Astra) 2026-10-22, first choice.
#
# Idea: ln Z_c(1) - ln Z_c(beta_a) = [ln Z_c(beta*) - ln Z_c(beta_a)] + [ln Z_c(1) - ln Z_c(beta*)], and the two terms
# need not come from one simulation. The unrestricted exploration ladder's states INSIDE region c at a slot follow the
# restricted distribution there (if the ladder is in equilibrium at that beta), so the hot part can come from the
# ladder, where it visits region c's bulk-like and condensed states by leaving and re-entering the region, and the cold
# part from the restricted ladders A / B, where region c is one condensed island. The restricted ladders' trouble is
# at the hot slots (K2: region 2 at beta 0.0174-0.021).
# For each hand-off slot k* from the anchor slot s0 up to beta = 1:
#   hot part  = ragged ladder sum (pipeline estimator, H.ladder_sum_ragged) over the exploration ladder's in-region V,
#               slots s0..k*; se by moving-block bootstrap over ladder rows (one shared resample across slots);
#   cold part = H.ladder_sum over restricted ladder A (and B) V, slots k*..top, second half of their records; se by
#               moving blocks over sweeps;
#   total_A, total_B with se; coverage (in-region frames per ladder slot up to k*), the minimum neighbour overlap of
#   the hot part, and at k* the overlap and mean-V difference between the ladder's in-region V and A's / B's V.
# Pre-stated reading (revised 2026-10-22 after review, before the next data): a hand-off window exists if for >= 3
# consecutive k*: |total_A - total_B| + 2 se < 2 nats (se = max over block lengths); every hot slot has >= 50 in-region
# ladder frames; the hot part's two time halves differ by < 2 nats; its neighbouring-rung BAR overlap is >= 0.03; at
# k* the energy histogram overlap (ladder vs restricted, a different quantity from the BAR overlap) is >= 0.3 and the
# largest summary-mean difference is <= 1 ladder sd (composition) for A and B; and over the window the range of total_A
# and of total_B each stays < 2 nats; and (added 2026-10-22 at 300 sweeps, before the 400-sweep data) each
# restricted ladder's half-to-half segment-sum drift is < 1 nat. A pass is feasibility on this data, not a weight: the anchor and the hot part
# need joint uncertainty, and the chosen hand-off must be confirmed on fresh data.
# Caveats: the anchor (ladder at s0) and the hot part share the ladder record (their bootstrap should be joint in an
# engine version); the restricted ladders are still running (rerun when P2b stops); totals here exclude the anchor.

import os
import numpy as np
try:                                            # old code (commit 6d0ddb8)
    from spased.fitting import pipeline as pl
except ImportError:                             # after the six-stage rework: frozen copy
    from spased.dev import p2_pipeline_frozen as pl
from spased.dev.regional import hierarchy as H

WD = WD if "WD" in globals() else "../data/manda-agn/obj800993163492677125/pipeline_test"
REGIONS = (2, 1)                      # leaves with restricted segment ladders to test
BLOCK, N_BOOT, MIN_FR = 50, 100, 50
BLOCKS_HOT = (25, 50, 200)            # ladder-row block lengths (se = the largest)
AGREE, RANGE, HOT_HALF = 2.0, 2.0, 2.0  # nats
BAR_MIN = 0.03                        # neighbouring-rung BAR overlap of the hot part (pipeline overlap_min)
VHIST_MIN, COMP_MAX = 0.3, 1.0        # hand-off: energy histogram overlap; max |summary mean diff| / sd
DRIFT_MAX = 1.0                       # each restricted ladder's half-to-half segment-sum drift (nats)
rng = np.random.default_rng(0)
pipe = pl._Pipeline(None, None, None, None, WD, None, None, None, 0)
ST = pipe.ST
P = ST["partition"]
E = pipe.ladder_frames()
bex, n_rows = E["betas"], len(E["rows"])


def boot_counts(n):
    return np.bincount(H.moving_blocks(n, BLOCK, rng), minlength=n)


for c in REGIONS:
    files = [pipe.path(f"segment_{c}_{g}.pkl") for g in "AB"]
    if not all(os.path.exists(f) for f in files):
        print(f"region {c}: no restricted ladders"); continue
    runs = [pl._load(f) for f in files]
    if min(len(r.get("V", [])) for r in runs) < 20:
        print(f"region {c}: restricted ladders have too few sweeps"); continue
    b_r = np.asarray(runs[0]["betas"], float)[1:]
    slots = [int(np.argmin(np.abs(bex - b))) for b in b_r]                 # ladder slot of each restricted rung
    reg = P["regions"][c]
    # ladder in-region V and summaries per slot (all rows)
    Vin, Tin, Sin = [], [], []
    for k in slots:
        ins = pl._inside(reg, E["S"][:, k], E["V"][:, k])
        Vin.append(E["V"][ins, k]); Tin.append(np.flatnonzero(ins)); Sin.append(E["S"][ins, k])
    cnt = [len(v) for v in Vin]
    # restricted V and summaries over the SAME sweep window for A and B: the second half of the sweeps both have
    n_common = min(len(r["V"]) for r in runs)
    Vfull = [np.asarray(r["V"], float)[:n_common, 1:] for r in runs]
    Sfull = [np.asarray(r["summaries"], float)[:n_common, 1:] for r in runs]
    Vr = [V[n_common // 2:] for V in Vfull]
    Sr = [S_[n_common // 2:] for S_ in Sfull]
    n_r = len(Vr[0])
    # each ladder's own drift: its full-segment sum over the first vs second half of the window
    q = n_r // 2
    drift = [H.ladder_sum([V[:q]], b_r) - H.ladder_sum([V[q:]], b_r) for V in Vr]
    blk_r = sorted({max(2, n_r // 10), max(2, n_r // 5), max(2, n_r // 3)})      # block-length sensitivity
    print(f"\n=== region {c}: restricted rungs beta {b_r[0]:.4f}..{b_r[-1]:.4f} ({len(b_r)}), common window "
          f"{n_common // 2}..{n_common} ({n_r} sweeps); ladder rows {n_rows}; segment-sum drift between the window's "
          f"halves A {drift[0]:+.2f}, B {drift[1]:+.2f} nats; se = max over blocks {blk_r} (restricted) / "
          f"{list(BLOCKS_HOT)} rows (ladder); totals EXCLUDE the anchor ===")
    print("   k*  beta*   lad.fr  hot (se) [half d]  BARovl  cold A (se)      cold B (se)      total A  total B  "
          "|A-B|+2se  Vhist A/B   comp A/B")
    rows_out = []
    half_row = n_rows // 2
    for j in range(len(b_r)):
        if min(cnt[:j + 1]) < 2:
            break
        # hot part from the ladder, its se (max over block lengths), its time-half stability, its BAR overlap
        hot = H.ladder_sum_ragged(Vin[:j + 1], b_r[:j + 1]) if j > 0 else 0.0
        hse, hhalf, hovl = 0.0, 0.0, 1.0
        if j > 0:
            ses = []
            for blk in BLOCKS_HOT:
                hb = []
                for _ in range(N_BOOT):
                    w = np.bincount(H.moving_blocks(n_rows, blk, rng), minlength=n_rows)
                    Vb = [np.repeat(v, w[t]) for v, t in zip(Vin[:j + 1], Tin[:j + 1])]
                    if all(len(x) for x in Vb):
                        hb.append(H.ladder_sum_ragged(Vb, b_r[:j + 1]))
                ses.append(float(np.std(hb)) if hb else np.inf)
            hse = max(ses)
            halves = []
            for sel in (lambda t: t < half_row, lambda t: t >= half_row):
                Vh = [v[sel(t)] for v, t in zip(Vin[:j + 1], Tin[:j + 1])]
                halves.append(H.ladder_sum_ragged(Vh, b_r[:j + 1]) if all(len(x) >= 2 for x in Vh) else np.nan)
            hhalf = abs(halves[0] - halves[1])
            hovl = H.ladder_min_overlap(Vin[:j + 1], b_r[:j + 1])
        # cold parts from the restricted ladders, se = max over block lengths
        cold, cse = [], []
        for V in Vr:
            if j < len(b_r) - 1:
                cold.append(H.ladder_sum([V[:, j:]], b_r[j:]))
                cse.append(max(float(np.std([H.ladder_sum([V[H.moving_blocks(n_r, blk, rng), j:]], b_r[j:])
                                             for _ in range(N_BOOT)])) for blk in blk_r))
            else:
                cold.append(0.0); cse.append(0.0)
        tot = [hot + x for x in cold]
        agree = abs(tot[0] - tot[1]) + 2 * float(np.hypot(cse[0], cse[1]))
        # hand-off consistency: energy histogram overlap (not a BAR overlap) and composition (summary means)
        vl, sl = Vin[j], Sin[j]
        vh, comp = [], []
        for V, S_ in zip(Vr, Sr):
            if len(vl) >= 10:
                lo_, hi_ = np.percentile(np.r_[vl, V[:, j]], [1, 99])
                bins = np.linspace(lo_, hi_, 31)
                p_, _ = np.histogram(vl, bins, density=True)
                q_, _ = np.histogram(V[:, j], bins, density=True)
                vh.append(float(np.sum(np.minimum(p_, q_)) * (bins[1] - bins[0])))
                sd = sl.std(0) + 1e-12
                comp.append(float(np.max(np.abs(S_[:, j].mean(0) - sl.mean(0)) / sd)))
            else:
                vh.append(np.nan); comp.append(np.nan)
        rows_out.append({"j": j, "tot": tot, "agree": agree, "cover": min(cnt[:j + 1]), "hhalf": hhalf,
                         "hovl": hovl, "vh": min(vh), "comp": max(comp)})
        print(f"   {j:2d}  {b_r[j]:.4f}  {cnt[j]:5d}  {hot:8.2f} ({hse:4.2f}) [{hhalf:4.2f}]  {hovl:5.3f}  "
              f"{cold[0]:8.2f} ({cse[0]:4.2f})  {cold[1]:8.2f} ({cse[1]:4.2f})  {tot[0]:8.2f} {tot[1]:8.2f}  "
              f"{agree:7.2f}  {np.round(vh, 2).tolist()}  {np.round(comp, 2).tolist()}")
    # pre-stated window search (revised 2026-10-22 after review): every criterion enforced, stability per ladder
    def flag(r):
        return (r["agree"] < AGREE and r["cover"] >= MIN_FR and r["hhalf"] < HOT_HALF and r["hovl"] >= BAR_MIN
                and r["vh"] >= VHIST_MIN and r["comp"] <= COMP_MAX)
    best, cur = [], []
    for r in rows_out:
        cur = cur + [r] if flag(r) else []
        while len(cur) > 1 and any(np.ptp([x["tot"][i] for x in cur]) >= RANGE for i in (0, 1)):
            cur = cur[1:]
        if len(cur) > len(best):
            best = list(cur)
    settled = all(abs(x) < DRIFT_MAX for x in drift)
    print(f"   hand-off window (>= 3 consecutive k*, all criteria, per-ladder range < {RANGE}): "
          + ((f"beta {b_r[best[0]['j']]:.4f}..{b_r[best[-1]['j']]:.4f} ({len(best)} slots) -> feasible on this data "
              "(not yet a weight: anchor, joint uncertainty and fresh data still needed)") if len(best) >= 3 and settled
             else (f"beta {b_r[best[0]['j']]:.4f}..{b_r[best[-1]['j']]:.4f} meets the per-k* criteria, but REJECTED: "
                   f"restricted ladders still drifting (A {drift[0]:+.2f}, B {drift[1]:+.2f}; need |drift| < {DRIFT_MAX})")
             if len(best) >= 3 else "none"))
    fails = {}
    for r in rows_out:
        for name, bad in (("A/B agreement", r["agree"] >= AGREE), ("coverage", r["cover"] < MIN_FR),
                          ("hot-part halves", r["hhalf"] >= HOT_HALF), ("hot BAR overlap", r["hovl"] < BAR_MIN),
                          ("energy overlap at hand-off", r["vh"] < VHIST_MIN),
                          ("composition at hand-off", r["comp"] > COMP_MAX)):
            fails[name] = fails.get(name, 0) + int(bad)
    print(f"   criteria failed (count of k*): {fails}")
