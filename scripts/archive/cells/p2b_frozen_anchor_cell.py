# === P2b (AGN host; server, OLD pipeline at commit 6d0ddb8): anchor rungs from the frozen splits, partial weights ===
# Option (I) of 2026-10-22, tested on P2's stored work directory before it goes into the reworked engine. Runs against
# the old `spased.fitting.pipeline` (run_scene_pipeline, _Pipeline): do NOT sync the 2026-10-21 rework to the server
# before this is done. Run after P2 cell [0] (TAG = "agn"; WD, state(), load(), ladder_kw(), restore_reference(),
# print_quantiles(), plot_maps(), S_ defined), in the notebook that ran P2.
#
# Why: the tree chose both anchor rungs (beta 0.2793) from multiclass-label crossings; under the frozen splits node 3
# (0 vs 1) exchanges at beta ~0.02-0.06 and node 4 (2 vs {0, 1}) only at or below the global front, never with
# n_cross committed crossings each way (history 2026-10-22). Rule tested here (to go into the engine afterwards):
#   - each split's anchor = the coldest exploration-ladder slot (not hotter than its parent's anchor) where the frozen
#     split itself shows >= n_cross committed crossings each way (dwell frames), counting the exploration ladder's
#     record at that slot plus the discovery and heating lanes when the slot is a discovery rung;
#   - a split with no such slot is unanchored: its children are weighted separately (groups); the result gives
#     weights within each group and says the groups are not weighted against each other.
# The old engine weights one subtree: block [2] restricts the partition to the largest anchored group (here {0, 1}:
# weights conditional on "not region 2"). Region 2's conditional samples are exported from its restricted runs.

# %% [1] anchor rungs from the frozen splits, groups (CPU, seconds; reads only)
try:                                            # old code (commit 6d0ddb8)
    from spased.fitting import pipeline as pl
except ImportError:                             # after the six-stage rework: frozen copy
    from spased.dev import p2_pipeline_frozen as pl
from spased.dev.regional import hierarchy as H
assert hasattr(pl, "_Pipeline") and hasattr(pl, "run_scene_pipeline"), "needs the OLD pipeline (commit 6d0ddb8)"
pipe = pl._Pipeline(obs_list, model, sm, spatial_priors, WD, None, None, None, 0)
ST, P, D = pipe.ST, pipe.ST["partition"], pipe.ST["discovery"]
E = pipe.ladder_frames()
N = len(E["betas"])
X, _ = pipe.frames()
Xh = pipe.frames("heat")[0] if ST.get("heat") else None
NC, DW = int(ST["settings"]["n_cross"]), int(ST["settings"]["dwell"])
ORIG = P.get("p2b", {}).get("original") or {k: P[k] for k in ("nodes", "regions", "splits", "leaves", "root")}


def split_crossings(n, k):
    """Committed crossings (into, out of child 0) of split n's frozen constraint inside its node region at slot k:
    the exploration ladder's record there, and the discovery + heating lanes if k is a discovery rung."""
    reg, c0 = ORIG["regions"][n], ORIG["regions"][ORIG["nodes"][n]["children"][0]][-1]
    S, V = E["S"][:, k], E["V"][:, k]
    lab = np.where(pl._inside(reg, S, V), pl._inside([c0], S, V).astype(int), -1)
    lad = H.committed_crossings(lab[:, None], [0], [1], DW)
    lan = (0, 0)
    if k in D["slots"]:
        r = list(D["slots"]).index(k)
        Xs = X[:, D["lane_slot"] == k]
        if Xh is not None and r < len(D["slots"]) - 1:
            Xe = Xh[:, ST["heat"]["lane_slot"] == k]
            n_t = min(len(Xs), len(Xe))
            Xs = np.concatenate([Xs[:n_t], Xe[:n_t]], axis=1)
        Sl, Vl = Xs[..., :-1].reshape(-1, Xs.shape[-1] - 1), Xs[..., -1].reshape(-1)
        labl = np.where(pl._inside(reg, Sl, Vl), pl._inside([c0], Sl, Vl).astype(int), -1).reshape(Xs.shape[:2])
        lan = H.committed_crossings(labl, [0], [1], DW)
    return lad, lan


ANCHOR, SCAN = {}, {}


def choose(n, lo):
    if n not in ORIG["splits"]:
        return
    best, rows = None, []
    for k in range(N - 1, lo - 1, -1):                          # coldest first
        lad, lan = split_crossings(n, k)
        rows.append((k, lad, lan))
        if min(lad[0] + lan[0], lad[1] + lan[1]) >= NC:
            best = k
            break
    ANCHOR[n], SCAN[n] = best, rows
    for c in ORIG["nodes"][n]["children"]:
        choose(c, best if best is not None else lo)


choose(ORIG["root"], 1)
GROUPS = {}


def gvisit(n, g):
    if n in ORIG["leaves"]:
        GROUPS.setdefault(g, []).append(n)
        return
    for c in ORIG["nodes"][n]["children"]:
        gvisit(c, g if ANCHOR.get(n) is not None else c)


gvisit(ORIG["root"], ORIG["root"])
print(f"=== anchor rungs from the frozen splits (n_cross {NC} each way, dwell {DW}) ===")
for n in ANCHOR:
    old = ORIG["splits"][n]["anchor_slot"]
    hits = [(round(float(E["betas"][k]), 4), lad, lan) for k, lad, lan in SCAN[n] if sum(lad) + sum(lan) > 0]
    print(f"   node {n} -> children {ORIG['nodes'][n]['children']}: tree anchor beta {E['betas'][old]:.4f}; frozen-split "
          f"anchor " + (f"beta {E['betas'][ANCHOR[n]]:.4f} (slot {ANCHOR[n]})" if ANCHOR[n] is not None else "NONE")
          + f"\n      slots with crossings (beta, ladder in/out, lanes in/out), coldest first: {hits}")
print(f"   groups (weighted within, not against each other): {GROUPS}")
cand = {g: ls for g, ls in GROUPS.items() if len(ls) > 1}
GROUP = max(cand, key=lambda g: len(cand[g])) if cand else None
print(f"   group weighted in this test: {GROUP} (leaves {cand.get(GROUP)}); unweighted single regions: "
      f"{[ls[0] for g, ls in GROUPS.items() if len(ls) == 1]}")

# %% [2] ONE-TIME (CPU): back up, export unweighted regions' samples, restrict the partition to GROUP
# Set APPLY = True, run once, set it back to False. Reversible: the state and the restricted-run files are copied to
# WD/pre_p2b/ first (restore by copying them back).
APPLY = False
N_PROD = None                     # None keeps the stored n_prod (600); e.g. 300 for a cheaper production window
if APPLY:
    import shutil, glob
    assert GROUP is not None, "no group with two or more leaves to weight"
    bk = os.path.join(WD, "pre_p2b")
    os.makedirs(bk, exist_ok=True)
    for f in ["pipeline_state.pkl"] + [os.path.basename(p) for p in glob.glob(os.path.join(WD, "segment_*.pkl"))
                                       + glob.glob(os.path.join(WD, "anchor_*.pkl"))]:
        if not os.path.exists(os.path.join(bk, f)):
            shutil.copy2(os.path.join(WD, f), os.path.join(bk, f))
    # conditional beta = 1 samples of every unweighted single region, from its restricted runs' production window
    for g, ls in GROUPS.items():
        if len(ls) != 1:
            continue
        l = ls[0]
        out = os.path.join(WD, f"region{l}_conditional.npz")
        if os.path.exists(out):                                   # exported by an earlier APPLY
            continue
        part = (ST.get("parts") or {}).get(("segment", l), {})
        se = (part.get("runs") or {}).get("settle_end")
        smp = []
        for gname in "AB":
            fp = os.path.join(WD, f"segment_{l}_{gname}.pkl")
            if se is None or not os.path.exists(fp):
                continue
            r = pl._load(fp)
            sw = np.asarray(r.get("sample_sweeps", []), int)
            smp.append(np.asarray(r.get("samples", np.zeros((0, model.ndim))), np.float32)[sw >= se])
        smp = np.concatenate(smp) if smp else np.zeros((0, model.ndim), np.float32)
        np.savez(out, samples=smp)
        print(f"   region {l}: {len(smp)} conditional beta = 1 samples (its restricted ladders' production window) -> "
              f"region{l}_conditional.npz (not weighted against the other groups)")
    # the subtree of GROUP with the frozen-split anchors
    keep = []

    def sub(n):
        keep.append(n)
        for c in ORIG["nodes"][n]["children"]:
            sub(c)
    sub(GROUP)
    assert all(ANCHOR.get(k) is not None for k in keep if k in ORIG["splits"]), \
        "a split inside the group has no anchor: the old engine cannot weight it"
    ST = state()
    P = ST["partition"]
    P["p2b"] = {"original": ORIG, "anchors": ANCHOR, "groups": GROUPS, "group": GROUP,
                "scan": {n: [(k, lad, lan) for k, lad, lan in rows] for n, rows in SCAN.items()}}
    P["nodes"] = {k: dict(ORIG["nodes"][k]) for k in keep}
    P["regions"] = {k: list(ORIG["regions"][k]) for k in keep}
    P["splits"] = {k: dict(ORIG["splits"][k], anchor_slot=int(ANCHOR[k])) for k in keep if k in ORIG["splits"]}
    P["leaves"] = [l for l in ORIG["leaves"] if l in keep]
    P["root"] = GROUP
    ST["log_pre_p2b"] = ST.get("log", [])
    ST["log"] = []
    for k in ("parts", "dominance", "checks"):
        ST.pop(k, None)
    if N_PROD is not None:
        ST["settings"]["n_prod"] = int(N_PROD)
    ST["stage"] = "estimate"
    pl._save(os.path.join(WD, "pipeline_state.pkl"), ST)
    print(f"applied: partition restricted to node {GROUP} (leaves {P['leaves']}), anchors "
          f"{ {n: round(float(E['betas'][s['anchor_slot']]), 4) for n, s in P['splits'].items()} }; freeze_row kept "
          f"({ST.get('freeze_row')}); stage 'estimate'. Set APPLY = False.")

# %% [3] stage 4 on the group (GPU; rerun to continue until the stage is 'combine' or 'done')
restore_reference()
r = pl.run_scene_pipeline(obs_list, model, sm, spatial_priors, workdir=WD, ladder_kwargs=ladder_kw(),
                          time_budget=60 * BUDGET_MIN, stop_after="estimate")
ST = state()
print(f"\n=== P2b stage 4: stage '{ST['stage']}'; GPU time so far {ST['seconds'] / 3600:.1f} h; weighted group "
      f"{ST['partition'].get('p2b', {}).get('group')} ===")
for key, part in ST.get("parts", {}).items():
    runs = part.get("runs") or {}
    last = next((g for k, n, g in reversed(ST["log"]) if k == key), None)
    print(f"   {key[0]} {key[1]}: source {part.get('source')}, {part['phase']}"
          + (f"; runs {runs.get('phase')} {runs.get('n')}, settle end {runs.get('settle_end')}" if runs else "")
          + (f"; last gate { {k: (round(v, 2) if isinstance(v, float) else v) for k, v in last.items() if k != 'sums'} }"
             if last else "")
          + (f"; FROZEN {part['frozen']}" if part.get("frozen") else "")
          + (f"; UNRESOLVED {part['unresolved']}" if part.get("unresolved") else "")
          + (f"; empty segment" if part.get("empty") else ""))
    if part.get("ladder_gate"):
        print(f"      ladder gate: { {k: (round(v, 2) if isinstance(v, float) else v) for k, v in part['ladder_gate'].items() if k != 'halves'} }")

# %% [4] stage 5: weights within the group (CPU, seconds; only after [3] reports 'combine' or 'done')
assert state()["stage"] in ("combine", "done"), f"stage is '{state()['stage']}': rerun [3]"
restore_reference()
res = pl.run_scene_pipeline(obs_list, model, sm, spatial_priors, workdir=WD, ladder_kwargs=ladder_kw())
p2b = state()["partition"].get("p2b", {})
print(f"\n=== P2b stage 5: complete {res.get('complete')} -- weights CONDITIONAL on group {p2b.get('group')} "
      f"(leaves {res.get('leaves')}); regions outside it are not weighted against it ===")
if res.get("complete"):
    for l in res["leaves"]:
        print(f"   leaf {l}: weight {res['weights'][l]:.3g} (16/50/84 {np.round(res['weight_quantiles'][l], 3).tolist()}), "
              f"ln Z {res['log_z'][l]:+.2f} +- {res.get('log_z_boot_sd', {}).get(l, np.nan):.2f}, "
              f"{int(np.sum(res['sample_leaf'] == l))} cold samples")
    print(f"   sources: {res.get('sources')}; warnings: {res.get('warnings')}; repetitions: {res.get('repetitions')}")
    smp, sw = np.asarray(res["samples"], float), np.asarray(res["sample_weight"], float)
    print_quantiles(smp, sw, title=f"weighted posterior within group {p2b.get('group')}")
    plot_maps(smp, sw, title=f"weighted posterior within group {p2b.get('group')}")
    np.savez(os.path.join(WD, "posterior_samples_group.npz"), samples=smp.astype(np.float32), weight=sw,
             leaf=res["sample_leaf"], group=p2b.get("group"))
    print(f"   saved {WD}/posterior_samples_group.npz; unweighted regions: "
          f"{[g for g, ls in p2b.get('groups', {}).items() if g != p2b.get('group')]} (regionN_conditional.npz)")
else:
    print(f"   INCOMPLETE: {res.get('unresolved_reasons') or res.get('reason')}")
