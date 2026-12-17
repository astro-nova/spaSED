# === K1 (CPU, minutes; reads P2/P2b's stored runs): what is slow inside one frozen region? (review 2026-10-22, check 1) ===
# Runs beside a GPU job: a terminal with `JAX_PLATFORMS=cpu python` (no model needed), WD = the P2 work directory.
# Old pipeline (commit 6d0ddb8) for the readers; nothing is written. Diagnostics only.
#
# [A] Fixed-beta lanes (discovery own / seed / quench lanes, heating lanes by candidate) at each rung, grouped by start
#     kind x the frozen region (leaf) they mostly occupy. Own-start lanes are another estimate, not equilibrium. Per
#     group: region membership over time (shares per half, label switches), V early / mid / late, between-lane vs
#     within-lane spread, HMC acceptance, divergences, leapfrog steps, movement per sweep split into the gradient
#     kernel alone (kernel_change) and the complete local update incl. slices / independence (local_change), and raw
#     displacements (no detrending) over lags for V and the slow summaries (MSD in within-lane variance units: ~lag =
#     diffusion, flattening = trapped, ~lag^2 = drift).
#     Decision per rung: does the own vs quench energy gap survive conditioning on the region (gap in within-lane sd and
#     in lane-level standard errors)? Disappears -> regional composition; persists with healthy acceptance -> a
#     defined local-kernel problem; traces still drifting -> report relaxation, not a stationary tau.
# [B] Lane-mean clustering within a region (beta >= 0.04): sorted lane means of the slow summaries in within-lane sd;
#     gaps >= 3 sd between clusters -> discrete sub-states (barriers), an even spread -> continuous slow drift.
# [C] P2b's restricted runs: per slot, acceptance vs the distance of the state to its region's boundary (signed
#     frozen-split discriminant margins along the path to the leaf, in units of each discriminant's MAD over the run;
#     the smallest counts). Rejection caused by the restriction needs a different remedy than interior slowness.

import os
import numpy as np
try:                                            # old code (commit 6d0ddb8)
    from spased.fitting import pipeline as pl
except ImportError:                             # after the six-stage rework: frozen copy
    from spased.dev import p2_pipeline_frozen as pl
from spased.dev.regional import hierarchy as H

WD = WD if "WD" in globals() else "../data/manda-agn/obj800993163492677125/pipeline_test"
BURN_SHOW = 150
SLOW = ("dust1", "logmass[core]", "dust2[core]", "logzsol[core]", "tage", "dust4", "dust_index")
LAGS = (1, 10, 50, 100, 200)
pipe = pl._Pipeline(None, None, None, None, WD, None, None, None, 0)
ST, D = pipe.ST, pipe.ST["discovery"]
ex = pl._load(pipe.path("explore.pkl"))
NAMES = list(ex["summary_names"])
PQ = ST["partition"].get("p2b", {}).get("original") or ST["partition"]
LEAVES = list(PQ["leaves"])
SLOWJ = [NAMES.index(n) for n in SLOW if n in NAMES]


def leaf_labels(S, V):
    """Leaf of every frame (-1: none), S (..., F), V (...)."""
    shp = V.shape
    fS, fV = S.reshape(-1, S.shape[-1]), V.reshape(-1)
    lab = np.full(fV.shape, -1)
    for l in LEAVES:
        lab[pl._inside(PQ["regions"][l], fS, fV)] = l
    return lab.reshape(shp)


def arr(rec, key, shape_like=None):
    a = rec.get(key)
    return None if a is None or len(a) == 0 else np.asarray(a, float)


runs = [("discovery", pl._load(pipe.path(D["file"])), np.asarray(D["lane_slot"]), np.asarray(D["lane_kind"]))]
if ST.get("heat"):
    Hs = ST["heat"]
    runs.append(("heat", pl._load(pipe.path(Hs["file"])), np.asarray(Hs["lane_slot"]),
                 np.array([f"heat c{c}" for c in Hs["lane_cand"]])))
if ST.get("confirm"):
    Cs = ST["confirm"]
    runs.append(("confirm", pl._load(pipe.path(Cs["file"])), np.full(len(Cs["lane_cand"]), D["slots"][-1]),
                 np.array([f"confirm c{c}" for c in Cs["lane_cand"]])))

print("=== [A] fixed-beta lanes within frozen regions ===")
for s, b in zip(D["slots"], D["rung_betas"]):
    groups = {}
    for name, rec, lane_slot, kind in runs:
        cols = np.flatnonzero(lane_slot == s)
        if not len(cols):
            continue
        V = arr(rec, "V")[:, cols + 1]
        S = arr(rec, "summaries")[:, cols + 1]
        acc, dv, nl = (arr(rec, k)[:, cols + 1] for k in ("acceptance", "divergent", "n_leapfrog"))
        kc, lc = arr(rec, "kernel_change"), arr(rec, "local_change")
        lab = leaf_labels(S, V)
        post = lab[BURN_SHOW:]
        for j, c in enumerate(cols):
            lj = post[:, j]
            major = np.bincount(lj[lj >= 0], minlength=max(LEAVES) + 1).argmax() if (lj >= 0).any() else -1
            g = groups.setdefault((str(kind[c]), int(major)), {k: [] for k in
                                  ("V", "S", "acc", "dv", "nl", "kc", "lc", "lab")})
            g["V"].append(V[:, j]); g["S"].append(S[:, j]); g["acc"].append(acc[:, j]); g["dv"].append(dv[:, j])
            g["nl"].append(nl[:, j]); g["lab"].append(lab[:, j])
            g["kc"].append(None if kc is None else kc[:, c + 1]); g["lc"].append(None if lc is None else lc[:, c + 1])
    if not groups:
        continue
    print(f"\n--- beta {b:.4f} ---")
    late = {}
    for (kind, leaf), g in sorted(groups.items()):
        V = np.stack(g["V"], 1); S = np.stack(g["S"], 1); lab = np.stack(g["lab"], 1)
        n, L = V.shape
        h = n // 2
        sh = [{int(k): round(float(np.mean(lab[a:z] == k)), 2) for k in LEAVES if np.any(lab[a:z] == k)}
              for a, z in ((BURN_SHOW, h), (h, n))]
        switches = float(np.mean([np.sum(np.diff(lab[BURN_SHOW:, j]) != 0) for j in range(L)]))
        within = float(np.mean(V[BURN_SHOW:].std(0)))
        lm = V[-100:].mean(0)
        late[(kind, leaf)] = (lm, within)
        mv = lambda xs: (np.nan if xs[0] is None else
                         float(np.nanmedian(np.sqrt(np.nanmean(np.stack(xs, 1)[-200:] ** 2, axis=-1)))))
        print(f"  {kind:11s} leaf {leaf:2d}: {L:2d} lanes | region shares 1st/2nd half {sh[0]} / {sh[1]}, label switches "
              f"per lane {switches:.1f} | V early {V[:50].mean():8.0f} mid {V[BURN_SHOW:BURN_SHOW + 50].mean():8.0f} "
              f"late {lm.mean():8.0f}; between-lane sd {lm.std(ddof=1) if L > 1 else np.nan:6.1f} vs within {within:6.1f}")
        print(f"      acceptance {np.nanmean(np.stack(g['acc'], 1)[-200:]):.2f}, divergences/sweep "
              f"{np.nanmean(np.stack(g['dv'], 1)[-200:]):.3f}, leapfrog {np.nanmean(np.stack(g['nl'], 1)[-200:]):.0f}; "
              f"movement per sweep (RMS over summaries, reference sd): HMC alone {mv(g['kc']):.3f}, complete update "
              f"{mv(g['lc']):.3f}")
        Wsd = S[BURN_SHOW:].std(0).mean(0)                                   # within-lane sd per summary
        for lab_name, x, sd in [("V", V[BURN_SHOW:], within)] + [(NAMES[j], S[BURN_SHOW:, :, j], Wsd[j]) for j in SLOWJ]:
            msd = [float(np.mean((x[k:] - x[:-k]) ** 2)) / max(sd ** 2, 1e-30) if k < len(x) else np.nan for k in LAGS]
            print(f"      MSD/within-var {lab_name:15s} lags {LAGS}: {np.round(msd, 2).tolist()}")
    # decision: own vs quench within the same leaf
    for leaf in LEAVES:
        own, q = late.get(("own", leaf)), late.get(("quench", leaf))
        if own is None or q is None:
            continue
        gap = float(q[0].mean() - own[0].mean())
        se = float(np.sqrt((own[0].var(ddof=1) / len(own[0]) if len(own[0]) > 1 else 0)
                           + (q[0].var(ddof=1) / len(q[0]) if len(q[0]) > 1 else 0)))
        print(f"  DECISION leaf {leaf}: quench - own late V {gap:+.1f} = {gap / own[1]:+.2f} within-lane sd = "
              f"{gap / se if se > 0 else np.nan:+.1f} lane-level SE ({len(own[0])} own, {len(q[0])} quench lanes)")

print("\n=== [B] lane-mean clustering within a region (beta >= 0.04) ===")
for s, b in zip(D["slots"], D["rung_betas"]):
    if b < 0.04:
        continue
    cols_all, S_all, V_all = [], [], []
    for name, rec, lane_slot, kind in runs:
        cols = np.flatnonzero(lane_slot == s)
        if name == "discovery":
            cols = cols[kind[cols] != "quench"]
        if len(cols):
            S_all.append(arr(rec, "summaries")[BURN_SHOW:, cols + 1])
            V_all.append(arr(rec, "V")[BURN_SHOW:, cols + 1])
    n_t = min(len(x) for x in V_all)
    S_ = np.concatenate([x[:n_t] for x in S_all], 1)
    V_ = np.concatenate([x[:n_t] for x in V_all], 1)
    lab = leaf_labels(S_, V_)
    major = np.array([np.bincount(c[c >= 0], minlength=max(LEAVES) + 1).argmax() if (c >= 0).any() else -1
                      for c in lab.T])
    print(f"--- beta {b:.4f} ---")
    for j in SLOWJ:
        for l in LEAVES:
            cols = major == l
            if cols.sum() < 3:
                continue
            m, sd = S_[:, cols, j].mean(0), S_[:, cols, j].std(0).mean()
            o = np.sort(m)
            print(f"   {NAMES[j]:15s} leaf {l} ({cols.sum():2d} lanes): lane means from the lowest, in within-lane sd "
                  f"{np.round((o - o[0]) / sd, 1).tolist()}; largest gap {np.diff(o).max() / sd:.1f}")

print("\n=== [C] P2b restricted runs: acceptance vs distance to the region boundary ===")
NODES = PQ["nodes"]
SPLITS = ST["partition"]["splits"]


def path_to(leaf):
    """[(split node, side)] from the root to leaf: side +1 = second child (the +1 constraint)."""
    out, n = [], ST["partition"]["root"]
    while NODES[n]["children"]:
        c0, c1 = NODES[n]["children"]
        side = -1 if leaf in NODES[c0]["leaves"] else 1
        out.append((n, side))
        n = c0 if side < 0 else c1
    return out


def margins(leaf, S, V):
    X = np.concatenate([S, V[..., None]], -1).reshape(-1, S.shape[-1] + 1)
    ms = []
    for n, side in path_to(leaf):
        sp = SPLITS.get(n)
        if sp is None:
            continue
        m, kind = sp["model"], sp["kind"]
        if kind == "lda":
            sc = ((X - m["mu"]) / m["sd"]) @ m["w"] - m["thr"]
        else:
            q = H._qda_scores(m, X)
            sc = q[:, 1] - q[:, 0]
        mad = np.median(np.abs(sc - np.median(sc))) + 1e-12
        ms.append(side * sc / mad)
    return (np.min(ms, 0) if ms else np.full(len(X), np.inf)).reshape(V.shape)


for c in LEAVES + [n for n in SPLITS]:
    for g in "AB":
        fp = pipe.path(f"segment_{c}_{g}.pkl")
        if not os.path.exists(fp):
            continue
        rr = pl._load(fp)
        if not len(rr.get("V", [])) or c not in LEAVES:
            continue
        V = np.asarray(rr["V"], float)[:, 1:]
        S = np.asarray(rr["summaries"], float)[:, 1:]
        acc = np.asarray(rr["acceptance"], float)[:, 1:]
        b = np.asarray(rr["betas"], float)[1:]
        mg = margins(c, S, V)
        print(f"--- segment {c} {g} ({len(V)} sweeps; region_outside {rr.get('region_outside')}) ---")
        for k in range(len(b)):
            near = mg[:, k] < 0.5
            a_near = np.nanmean(acc[near, k]) if near.any() else np.nan
            a_far = np.nanmean(acc[~near, k]) if (~near).any() else np.nan
            print(f"   beta {b[k]:.4f}: margin median {np.median(mg[:, k]):6.2f} MAD-units, near-boundary sweeps "
                  f"{near.mean():.2f}; acceptance near {a_near:.2f} / interior {a_far:.2f}")
