# === K2 (CPU, minutes; reads P2/P2b's stored runs): the dust1 split along the weighting paths (review 2026-10-22, #2) ===
# Runs beside a GPU job: a terminal with `JAX_PLATFORMS=cpu python` (no model needed), WD = the P2 work directory.
# Old pipeline (commit 6d0ddb8) for the readers; nothing is written. EVALUATION ONLY: the dust1 grouping below is a
# diagnostic label (benchmark rule), never an input to a method.
#
# Question: K1 found two dust1 / logmass groups among fixed-beta lanes inside frozen leaf 0 at beta 0.0466. Does each
# weighting path (the exploration ladder's slots, P2b's restricted ladders A / B) sample both groups where both occur,
# with switching along individual replica trajectories and stable shares? Or does a frozen region hold a sub-barrier
# that one ladder can sit on one side of (then its A / B gate could pass while missing part of the region)?
# Grouping: dust1 frames split in two by a 1-D two-means threshold on log(dust1) pooled over all frames read here
# (printed). Per source and slot (beta 0.0174-0.3, and the restricted ladders' slots):
#   frames per leaf, the high-dust1 share per leaf (first / second half of the record), conditional mean V per leaf x
#   group, committed group switches (dwell DWELL) along each replica's own trajectory inside the leaf (replica tracks
#   from the `identity` records; slot series where those are missing).
# Pre-stated reading:
#   - both groups in one leaf at a beta, with track switches (>= ~1 per replica per 1000 sweeps) and half-to-half
#     shares within ~0.1: the path samples the split -> no sub-barrier issue at that beta;
#   - both groups in one leaf, no track switches, shares drifting between halves or differing between A and B by
#     > 0.2: a sub-barrier inside the frozen region -> that region's segment estimate is at risk (needs a finer split);
#   - the high-dust1 group present in a leaf only at the hot end and vanishing above some beta: it is the condensing
#     phase there; matters for anchors, not for the segments above it.

import os
import numpy as np
try:                                            # old code (commit 6d0ddb8)
    from spased.fitting import pipeline as pl
except ImportError:                             # after the six-stage rework: frozen copy
    from spased.dev import p2_pipeline_frozen as pl
from spased.dev.regional import hierarchy as H

WD = WD if "WD" in globals() else "../data/manda-agn/obj800993163492677125/pipeline_test"
DWELL = 5
BETA_RANGE = (0.0174, 0.3)
pipe = pl._Pipeline(None, None, None, None, WD, None, None, None, 0)
ST = pipe.ST
ex = pl._load(pipe.path("explore.pkl"))
NAMES = list(ex["summary_names"])
J1 = NAMES.index("dust1")
PQ = ST["partition"].get("p2b", {}).get("original") or ST["partition"]
LEAVES = list(PQ["leaves"])


def leaf_labels(S, V):
    shp = V.shape
    fS, fV = S.reshape(-1, S.shape[-1]), V.reshape(-1)
    lab = np.full(fV.shape, -1)
    for l in LEAVES:
        lab[pl._inside(PQ["regions"][l], fS, fV)] = l
    return lab.reshape(shp)


def tracks(S, V, ident):
    """Per replica: its own (n, F) summaries and (n,) V, following `identity` (slot -> replica) over sweeps.
    Returns (S_r, V_r, slot_r) with replicas on axis 1; None if identity is missing."""
    if ident is None or ident.shape != V.shape:
        return None
    n, N = V.shape
    reps = np.unique(ident[0])
    slot = np.stack([np.argmax(ident == r, axis=1) for r in reps], 1)          # (n, R)
    t = np.arange(n)[:, None]
    return S[t, slot], V[t, slot], slot


# ---- sources: the exploration ladder and every P2b restricted ladder present ----
sources = [("exploration ladder", ex)]
for f in sorted(os.listdir(WD)):
    if f.startswith("segment_") and f.endswith(".pkl"):
        r = pl._load(pipe.path(f))
        if len(r.get("V", [])):
            sources.append((f[:-4], r))
data = {}
for name, r in sources:
    rows = np.asarray(r.get("summary_sweeps", np.arange(len(r["V"]))), int)
    S = np.asarray(r["summaries"], float)
    V = np.asarray(r["V"], float)[rows]
    ident = np.asarray(r["identity"], int)[rows] if r.get("identity") is not None and len(r["identity"]) else None
    data[name] = (np.asarray(r["betas"], float), S, V, ident)

pooled = np.concatenate([d[1][..., J1][:, (d[0] >= BETA_RANGE[0]) & (d[0] <= 1.0)].ravel() for d in data.values()])
x = np.log(np.clip(pooled, 1e-6, None))
thr = np.median(x)
for _ in range(50):                                                     # 1-D two-means
    lo_, hi_ = x[x <= thr].mean(), x[x > thr].mean()
    thr = 0.5 * (lo_ + hi_)
THR = float(np.exp(thr))
print(f"dust1 groups (diagnostic): low < {THR:.3g} <= high (two-means on log dust1 over {len(x)} frames; "
      f"group means {np.exp(lo_):.3g} / {np.exp(hi_):.3g})")


def committed_switches(g):
    """Committed changes (runs >= DWELL frames) of a 0/1 series, counted only WITHIN contiguous stretches inside the
    leaf (-1 = outside): leaving the leaf in one group and returning in the other is not a switch (review 2026-10-22;
    the first version concatenated across exits and overstated in-leaf communication)."""
    total = 0
    inside = g >= 0
    edges = np.flatnonzero(np.diff(inside.astype(int))) + 1
    for seg in np.split(np.arange(len(g)), edges):
        if not len(seg) or not inside[seg[0]]:
            continue
        x = g[seg]
        if len(x) < 2:
            continue
        e = np.flatnonzero(np.diff(x)) + 1
        starts = np.concatenate([[0], e])
        lengths = np.diff(np.concatenate([starts, [len(x)]]))
        committed = x[starts][lengths >= DWELL]
        total += int(np.sum(committed[1:] != committed[:-1]))
    return total


for name, (betas, S, V, ident) in data.items():
    lab = leaf_labels(S, V)                                               # (n, N)
    grp = (S[..., J1] >= THR).astype(int)
    n, N = V.shape
    tr = tracks(S, V, ident)
    track_note = "replica tracks" if tr is not None else "slot series (no identity record)"
    slots = [k for k in range(1, N) if BETA_RANGE[0] - 1e-9 <= betas[k] <= BETA_RANGE[1] + 1e-9] \
        if name == "exploration ladder" else list(range(1, N))
    print(f"\n=== {name}: {n} sweeps, {len(slots)} slots shown; switches counted along {track_note} ===")
    if tr is not None:
        Sr, Vr, slr = tr
        lab_r = leaf_labels(Sr, Vr)
        grp_r = (Sr[..., J1] >= THR).astype(int)
        for l in LEAVES:
            sw = [committed_switches(np.where(lab_r[:, j] == l, grp_r[:, j], -1)) for j in range(lab_r.shape[1])]
            inl = (lab_r == l).sum(0)
            both = [((grp_r[:, j][lab_r[:, j] == l]) == 1).any() and ((grp_r[:, j][lab_r[:, j] == l]) == 0).any()
                    for j in range(lab_r.shape[1])]
            if inl.sum():
                print(f"   leaf {l}: replicas visiting it {int((inl > 0).sum())}; visiting both dust1 groups inside it "
                      f"{int(np.sum(both))}; committed group switches per replica per 1000 sweeps "
                      f"{1000 * np.sum(sw) / max((inl > 0).sum(), 1) / n:.2f}")
    h = n // 2
    for k in slots:
        parts = []
        for l in LEAVES:
            m = lab[:, k] == l
            if m.sum() < 10:
                continue
            g = grp[m, k]
            sh = [np.mean(grp[:h, k][lab[:h, k] == l]) if (lab[:h, k] == l).any() else np.nan,
                  np.mean(grp[h:, k][lab[h:, k] == l]) if (lab[h:, k] == l).any() else np.nan]
            vl = V[m, k][g == 0].mean() if (g == 0).any() else np.nan
            vh = V[m, k][g == 1].mean() if (g == 1).any() else np.nan
            ss = committed_switches(np.where(lab[:, k] == l, grp[:, k], -1))
            parts.append(f"leaf {l}: {int(m.sum())} fr, high {np.round(sh, 2).tolist()}, V lo/hi "
                         f"{vl:.0f}/{vh:.0f}, slot-series switches {ss}")
        if parts:
            print(f"   beta {betas[k]:.4f}: " + " | ".join(parts))

print("\n=== A vs B (restricted ladders): high-dust1 share per leaf and slot, A - B ===")
for name in [n for n in data if n.endswith("_A")]:
    other = name[:-2] + "_B"
    if other not in data:
        continue
    (bA, SA, VA, _), (bB, SB, VB, _) = data[name], data[other]
    labA, labB = leaf_labels(SA, VA), leaf_labels(SB, VB)
    gA, gB = SA[..., J1] >= THR, SB[..., J1] >= THR
    out = []
    for k in range(1, min(len(bA), len(bB))):
        for l in LEAVES:
            mA, mB = labA[:, k] == l, labB[:, k] == l
            if mA.sum() >= 10 and mB.sum() >= 10:
                d = gA[mA, k].mean() - gB[mB, k].mean()
                if abs(d) >= 0.05:
                    out.append(f"beta {bA[k]:.4f} leaf {l}: {d:+.2f}")
    print(f"   {name[:-2]}: " + ("; ".join(out) if out else "no slot with |A - B| >= 0.05"))
