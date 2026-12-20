# === P2 (AGN host; GPU, resumable): the pipeline stage by stage, with diagnostics after each stage ===
# Spec: todo/cleanup_review.md, C4-C6 (run_scene_pipeline v1). One notebook cell per "# %%" block, run in order after
# the notebook setup (TAG = "agn", obs_list, model with its emulator, sm, spatial_priors). Every stage call is
# resumable: rerunning a cell continues where it stopped (state and checkpoints in WD). Each stage cell calls
# run_scene_pipeline(..., stop_after=<stage>), so a cell never runs past its own stage.
# Stage 1 reuses NS1's dynesty fit (ns1_agn_integrated.pkl; the pipeline runs dynesty exactly as NS1 did: integrated
# fluxes over the model footprint, 2% floor, the same one-zone layout), checked column by column.
# The known configurations (L/M/H) are used ONLY to evaluate the discovered partition (cell 4, EVAL_BENCHMARK); they
# give the pipeline no starts, labels or counts (benchmark rule, 2026-10-15).
# Cost rule: cell 2 projects the GPU hours; bring them to the user before cell 3.

# %% [0] setup: settings, files, diagnostic helpers (CPU, seconds)
import os, pickle, time, numpy as np
import matplotlib.pyplot as plt
from spased.fitting import run_scene_pipeline, production_feasibility, pt_report, PIPELINE_SETTINGS
from spased.fitting import pipeline as pl
from spased.fitting.integrated import one_zone_model, amplitude_names
from spased.likelihood.image_noise import image_noise

assert TAG == "agn" and getattr(model, "emulator", None) is not None, "notebook setup (AGN) with the emulator first"
WD = "pipeline_agn"
NS1_FILE = "ns1_agn_integrated.pkl"
SETTINGS = {}                    # overrides of PIPELINE_SETTINGS (POC defaults); fixed at the first call
LADDER = {"batch_size": 16}
BUDGET_MIN = 180                 # per call of the GPU stages (cells 3 and 6); rerun the cell to continue
EVAL_BENCHMARK = True            # cell 4: cross-tabulate the leaves against the L/M/H labels (evaluation only)
PC_FILE = os.path.join(WD, "preconditioners.pkl")
os.makedirs(WD, exist_ok=True)
S_ = dict(PIPELINE_SETTINGS, **SETTINGS)
lay = model.layout
AMP = amplitude_names(model, sm)                 # {name: "log10" | "linear"}
NY, NX = lay.grid_shape


def state():
    with open(os.path.join(WD, "pipeline_state.pkl"), "rb") as f:
        return pickle.load(f)


def load(name):
    p = os.path.join(WD, name)
    if not os.path.exists(p):
        return None
    with open(p, "rb") as f:
        return pickle.load(f)


def ladder_kw():
    kw = dict(LADDER)
    if os.path.exists(PC_FILE):
        with open(PC_FILE, "rb") as f:
            kw["preconditioners"] = pickle.load(f)
    return kw


def restore_reference():
    if os.path.exists(os.path.join(WD, "pipeline_state.pkl")):
        model.set_parameters(state()["init"]["theta_ref"])


def chi2_bands(theta):
    """Reduced chi^2 per band of one state (model.predict moves the model; the reference is restored)."""
    pred, _ = model.predict(np.asarray(theta), obs_list, sps=sm)
    out = {}
    for o, p in zip(obs_list, pred):
        nz = image_noise(o, lay)
        w, d = np.asarray(nz.weight_image(o), float), np.asarray(nz.flux_image(o), float)
        out[o.filter_name] = float(np.sum(w * (np.asarray(p, float) - d) ** 2) / max(np.sum(w > 0), 1))
    restore_reference()
    return out


def summaries(thetas):
    """Per state: shared parameters; spatial fields as the log10 total (log10 amplitudes), the total (linear
    amplitudes) or the pixel mean (other fields). Returns {label: (n,) array}."""
    thetas = np.atleast_2d(np.asarray(thetas, float))
    out = {}
    for name in lay.free_names:
        spec = lay.spec(name)
        v = np.stack([np.asarray(lay.unpack(t, xp=np)[name], float) for t in thetas])
        if not spec.spatial:
            for c in range(spec.n):
                out[name if spec.n == 1 else f"{name}_{c}"] = v.reshape(len(v), -1)[:, c]
        elif AMP.get(name) == "log10":
            out[f"log10 total {name}"] = np.log10(np.sum(10 ** v.reshape(len(v), -1), axis=1))
        elif AMP.get(name) == "linear":
            out[f"total {name}"] = v.reshape(len(v), -1).sum(1)
        else:
            out[f"mean {name}"] = v.reshape(len(v), -1).mean(1)
    return out


def print_quantiles(thetas, weights=None, title=""):
    sm_ = summaries(thetas)
    w = None if weights is None else np.asarray(weights, float) / np.sum(weights)
    print(f"--- {title} ({len(np.atleast_2d(thetas))} states) ---")
    for k, v in sm_.items():
        if w is None:
            q = np.percentile(v, [16, 50, 84])
        else:
            o = np.argsort(v)
            cw = np.cumsum(w[o])
            q = [v[o][np.searchsorted(cw, p)] for p in (0.16, 0.5, 0.84)]
        print(f"   {k:32s} {q[0]:+9.3f} {q[1]:+9.3f} {q[2]:+9.3f}")


def plot_maps(thetas, weights=None, title=""):
    """Posterior mean and sd maps of every free spatial parameter (first component of multi-component ones)."""
    thetas = np.atleast_2d(np.asarray(thetas, float))
    w = np.full(len(thetas), 1.0 / len(thetas)) if weights is None else np.asarray(weights, float) / np.sum(weights)
    names = [n for n in lay.free_names if lay.spec(n).spatial]
    fig, ax = plt.subplots(2, len(names), figsize=(3.2 * len(names), 6), squeeze=False)
    for j, name in enumerate(names):
        f = np.stack([np.asarray(lay.unpack(t, xp=np)[name], float).reshape(NY, NX, -1)[..., 0] for t in thetas])
        m = np.tensordot(w, f, axes=1)
        sd = np.sqrt(np.tensordot(w, (f - m) ** 2, axes=1))
        for i, (img, lab) in enumerate(((m, "mean"), (sd, "sd"))):
            im = ax[i, j].imshow(img, origin="lower")
            ax[i, j].set_title(f"{name} {lab}", fontsize=9)
            plt.colorbar(im, ax=ax[i, j], fraction=0.046)
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


print(f"workdir {WD}; stage so far: {state()['stage'] if os.path.exists(os.path.join(WD, 'pipeline_state.pkl')) else 'none'}; "
      f"amplitude fields {AMP}; grid {NY} x {NX}, {model.ndim} free parameters")

# %% [1] stage 1: initialization from NS1's integrated draws (CPU/GPU, minutes: one amplitude fit per seed)
with open(NS1_FILE, "rb") as f:
    ns1 = pickle.load(f)
m1 = one_zone_model(model)
lay1 = m1.layout
names1 = [n for n in lay1.free_names for _ in range(lay1.theta_index[n].stop - lay1.theta_index[n].start)]
assert list(ns1["names"]) == names1, f"NS1 columns {ns1['names']} differ from the one-zone layout {names1}"
print(f"NS1: {len(ns1['post'])} equal-weight draws, ln Z_int {ns1['logz']:.2f} (not a weight); settings {ns1['settings']}")
t0 = time.time()
run_scene_pipeline(obs_list, model, sm, spatial_priors, workdir=WD, settings=SETTINGS, ladder_kwargs=LADDER,
                   init_draws=ns1["post"], stop_after="init")
ST = state()
init = ST["init"]
print(f"\n=== stage 1 diagnostics ({(time.time() - t0) / 60:.1f} min this call) ===")
for b in init["info"].get("bands", []):
    print(f"   {b['band']:12s} F {b['flux']:.3e} maggies, S/N {b['flux'] / b['sigma']:7.1f}, masked {b['masked_share']:.1%}, "
          f"outside the footprint {b['outside_share']:+.1%}")
print(f"   seeds: {len(init['seeds'])} (k-means over the integrated draws), resolved log posterior (ascending; the last "
      f"is the reference): {np.round(init['log_posterior'], 1).tolist()}")
sd_ = np.asarray(init["info"].get("seed_draws", np.zeros((0, len(names1)))), float)
print(f"--- seed draws (one-zone; totals for the spatial parameters), {len(sd_)} ---")
for j, nm in enumerate(names1):
    if len(sd_):
        print(f"   {nm:24s} " + " ".join(f"{v:+8.3f}" for v in sd_[:, j]))
print_quantiles(init["seeds"], title="lifted seeds (resolved)")
print("   reference chi^2 per band:", {k: round(v, 2) for k, v in chi2_bands(init["theta_ref"]).items()})
plot_maps(init["seeds"][-1:], title="reference (best lifted seed)")

# %% [2] cost screen before any long GPU run (GPU, ~10-30 min): short production-configuration ladder from the reference
FEAS_ROUNDS, FEAS_MAX_REPLICAS = (8, 16, 32), 64
restore_reference()
if not os.path.exists(PC_FILE):
    t0 = time.time()
    feas, proj = production_feasibility(obs_list, model, sm, spatial_priors, init_theta=state()["init"]["seeds"],
                                        rounds=FEAS_ROUNDS, max_replicas=FEAS_MAX_REPLICAS, num_sweeps=0, **LADDER)
    with open(PC_FILE, "wb") as f:
        pickle.dump(feas["preconditioners"], f)
    with open(os.path.join(WD, "cost_screen.pkl"), "wb") as f:
        pickle.dump({"proj": proj, "rounds": feas["rounds"], "minutes": (time.time() - t0) / 60}, f)
cs = load("cost_screen.pkl")
proj = cs["proj"]
print(f"\n=== cost screen ({cs['minutes']:.1f} min) ===")
if proj is None:
    print("   no ladder round finished: rerun this cell")
else:
    N, sps = proj["n_replicas"], proj["sec_per_sweep"]
    per_rep = sps / max(N, 1)
    n_rungs = len(S_["disc_fractions"]) + 1
    h_explore = proj["hours_compile"] + proj["hours_warmup"] + S_["n_explore"] * sps / 3600
    h_disc = S_["n_disc"] * n_rungs * S_["n_disc_lanes"] * per_rep / 3600
    h_anchor = (S_["min_settle"] + S_["n_prod"]) * S_["n_anchor_lanes"] * per_rep / 3600
    h_child = (S_["min_settle"] + S_["n_prod"]) * 2 * (N / 2) * per_rep / 3600
    print(f"   Lambda per round {np.round(proj['Lambda'], 1).tolist()}, projected {N} replicas, {sps:.2f} s/sweep")
    print(f"   stage 2: exploration {h_explore:.1f} h (warmup {proj['hours_warmup']:.1f} h + {S_['n_explore']} sweeps), "
          f"discovery lanes {h_disc:.1f} h")
    print(f"   stage 4, per split at the minimum settling: anchor {h_anchor:.1f} h + two children x two ladders "
          f"~{2 * h_child:.1f} h (settling capped at {S_['max_settle']} sweeps: up to x{S_['max_settle'] / S_['min_settle']:.0f})")
    print("   -> bring these numbers to the user before cell 3")

# %% [3] stage 2: exploration ladder + discovery lanes (GPU, hours; rerun to continue). Beta = 1 samples to look at.
restore_reference()
r = run_scene_pipeline(obs_list, model, sm, spatial_priors, workdir=WD, ladder_kwargs=ladder_kw(),
                       time_budget=60 * BUDGET_MIN, stop_after="explore")
print(f"\n=== stage 2 diagnostics: pipeline stage now '{state()['stage']}' ===")
ex = load("explore.pkl")
if ex is not None and ex["state"]["phase"] == "production" and len(ex.get("V", [])):
    pt_report(ex)
    smp, ssw = np.asarray(ex["samples"], float), np.asarray(ex["sample_sweeps"], int)
    V1 = np.asarray(ex["V"], float)[ssw, -1]
    print(f"   beta = 1 samples: {len(smp)} (every {S_['keep_every']} sweeps of {len(ex['V'])}); V (= ln L) "
          f"{np.percentile(V1, 16):.1f} / {np.median(V1):.1f} / {np.percentile(V1, 84):.1f}")
    print("   NOTE: the beta = 1 stream of the ladder, not yet region-weighted (stage 5 gives the weights)")
    print_quantiles(smp, title="beta = 1 samples (exploration ladder)")
    print("   chi^2 per band at the highest-V sample:", {k: round(v, 2) for k, v in chi2_bands(smp[int(np.argmax(V1))]).items()})
    plot_maps(smp, title="beta = 1 samples of the exploration ladder (unweighted)")
    np.save(os.path.join(WD, "explore_beta1_samples.npy"), smp.astype(np.float32))
else:
    print("   exploration still in warmup (or not started): rerun this cell")
D = state().get("discovery")
if D is not None:
    dres = load(D["file"])
    print(f"   discovery lanes: rungs beta {np.round(D['rung_betas'], 4).tolist()} (slots {D['slots']}), "
          f"{len(D['lane_slot'])} lanes ({dict(zip(*np.unique(D['lane_kind'], return_counts=True)))}); "
          f"{len(dres.get('V', [])) if dres else 0} of {S_['n_disc']} sweeps")

# %% [3b] ONE-TIME: rerun stage 3 onward on the stored exploration + discovery data (no exploration/discovery GPU
# repeated). Set RESTART to the stage, run this cell ONCE, set it back to None, then run the cells from that stage on.
#   "discover": a run whose stage 3 used the first version (V in the cross-temperature labels, no heating lanes);
#               then cells [4], [4b], [5], ...
#   "heat":     a run whose stage 3 predates the beta = 1 confirmation lanes (2026-10-21); the stored heating run is
#               kept, the confirmation lanes (GPU, minutes) and the tree are redone; then cells [4b], [5], ...
#   "estimate": rerun stage 4 on the frozen regions (restricted runs restarted, e.g. after the 2026-10-21 start fix;
#               the exploration ladder's rows are kept and still count toward ladder_patience); then cell [6]
#   RESTART_SETTINGS: settings applied from the restarted stage on (e.g. {"keep_every": 1, "sample_every": 1} to keep
#               every cold sample from then on; earlier stored samples keep their thinning).
RESTART = None
RESTART_SETTINGS = {}
if RESTART:
    restore_reference()
    run_scene_pipeline(obs_list, model, sm, spatial_priors, workdir=WD, ladder_kwargs=ladder_kw(),
                       settings=RESTART_SETTINGS, restart_from=RESTART, stop_after="discover")
    print(f"restarted from {RESTART!r} with {RESTART_SETTINGS}: stage now '{state()['stage']}'; set RESTART = None")

# %% [4] stage 3a: kinetic sets per rung; the beta = 1 sets are the candidate leaves (CPU, minutes)
restore_reference()
run_scene_pipeline(obs_list, model, sm, spatial_priors, workdir=WD, ladder_kwargs=ladder_kw(), stop_after="discover")
ST = state()
P = ST["partition"]
D = ST["discovery"]
print("\n=== stage 3a diagnostics: kinetic sets (spectral-gap rule; one set allowed) ===")
for b, k in zip(D["rung_betas"], P["kinetic"]):
    print(f"   beta {b:.4f}: {k['n_sets']} set(s), split by {k['split_by']}, lanes per set {k.get('lanes_per_set')}, "
          f"gap {k['gap']:.1f}, leading timescales {np.round(k['timescales'], 1).tolist()} sweeps, shares "
          f"{np.round(k['shares'], 3).tolist()}, weak candidates (frames) {k['weak']}")
cols_top = np.flatnonzero(D["lane_slot"] == D["slots"][-1])
kinds_top = np.asarray(D["lane_kind"])[cols_top]
leaf = P["leaf_labels_top"]
print("   beta = 1 candidates by lane start (own: the ladder's beta = 1 states; quench: hotter rung; seed: lifted "
      "integrated draws):")
for l in np.unique(leaf):
    lanes = np.flatnonzero(np.any(leaf == l, axis=0))
    print(f"      candidate {l}: lanes {lanes.tolist()} ({dict(zip(*np.unique(kinds_top[lanes], return_counts=True)))}), "
          f"{int(np.sum(leaf == l))} frames")
if P["single"]:
    print("   one set at beta = 1: one region (no weighting); stage 5 returns the exploration samples")
if EVAL_BENCHMARK and os.path.exists("u4_agn_plan.pkl"):
    # evaluation only: the summary-CV labels L/M/H of the beta = 1 discovery frames against the candidates
    with open("u4_agn_plan.pkl", "rb") as f:
        P4 = pickle.load(f)
    Wcv, cen, route = np.stack([P4["w1"], P4["w2"]], axis=1), np.asarray(P4["clusters"]), list(P4["route"])
    CN = {c: "LMHPQRS"[i] for i, c in enumerate(route)}
    X, _ = pl._Pipeline(obs_list, model, sm, spatial_priors, WD, None, None, None, 0).frames()
    Sx = X[:, cols_top, :-1]
    lab = np.vectorize(lambda c: CN.get(c, str(c)))(np.argmin((((Sx @ Wcv)[..., None, :] - cen) ** 2).sum(-1), -1))
    print("   [evaluation] beta = 1 frames, candidate x benchmark label:")
    for l in np.unique(leaf):
        q, n_ = np.unique(lab[leaf == l], return_counts=True)
        print(f"      candidate {l}: " + ", ".join(f"{a} {c}" for a, c in zip(q, n_)))

# %% [4b] stage 3b: heating lanes from every beta = 1 candidate at each hotter rung, then the tree (GPU, ~0.5-1 h)
restore_reference()
r = run_scene_pipeline(obs_list, model, sm, spatial_priors, workdir=WD, ladder_kwargs=ladder_kw(),
                       time_budget=60 * BUDGET_MIN, stop_after="heat")
ST = state()
P, D = ST["partition"], ST["discovery"]
print(f"\n=== stage 3b diagnostics: pipeline stage now '{ST['stage']}' ===")
if P.get("single"):
    print("   one region: no heating needed")
elif "tree" not in P:
    print("   heating lanes still running: rerun this cell")
else:
    Hs = ST.get("heat")
    if Hs:
        print(f"   heating lanes: {len(Hs['lane_slot'])} ({S_['n_heat_lanes']} per candidate per hotter rung); start "
              f"pools per candidate {Hs['pool_sizes']}")
    Cs = ST.get("confirm")
    if Cs:
        cl = P["confirm_labels"]
        print(f"   confirmation lanes at beta = 1: {len(Cs['lane_cand'])} (discovery lanes per candidate "
              f"{Cs['lanes_before']}, topped up to {S_['min_candidate_lanes']})")
        for j, k in enumerate(Cs["lane_cand"]):
            print(f"      lane {j} from candidate {k}: labels (share of frames) "
                  f"{ {int(a): round(float(np.mean(cl[:, j] == a)), 2) for a in np.unique(cl[:, j])} }")
    print("   frames per candidate label per rung (summaries-only labels; discovery + heating lanes; beta = 1 with "
          "the confirmation lanes):")
    for b, c in zip(D["rung_betas"], P["rung_label_counts"]):
        print(f"      beta {b:.4f}: {c}")
    for gi, gj, rr, cr in P["tree"]["merges"]:
        print(f"   merge {gi} + {gj}: anchor rung beta {D['rung_betas'][rr]:.4f}, committed crossings {cr}")
    print(f"   roots: {P['tree']['roots']}" + (f"; INCOMPLETE: {P['incomplete']}" if P.get("incomplete") else ""))

# %% [5] stage 3c: frozen regions on the summaries (CPU, seconds)
restore_reference()
run_scene_pipeline(obs_list, model, sm, spatial_priors, workdir=WD, ladder_kwargs=ladder_kw(), stop_after="freeze")
ST = state()
P = ST["partition"]
print(f"\n=== stage 3b diagnostics: pipeline stage now '{ST['stage']}' ===")
if P["single"]:
    print("   one region: no splits to freeze")
elif P.get("incomplete"):
    print(f"   INCOMPLETE (discovery): {P['incomplete']}")
elif P.get("unvalidated"):
    print(f"   INCOMPLETE (freezing): {P['unvalidated']}")
else:
    betas_ex = np.asarray(load("explore.pkl")["betas"], float)
    for n, sp in P["splits"].items():
        print(f"   split {n} -> {P['nodes'][n]['children']}: {sp['kind'].upper()}, held-out accuracy by lane "
              f"{np.round(sp['accuracy'][sp['kind']], 3).tolist()}, anchor beta {betas_ex[sp['anchor_slot']]:.4f}")
    for n, acc in P["collapsed"].items():
        print(f"   node {n}: split not frozen ({acc}); one coarse leaf")
    if P.get("coarse_root"):
        print("   the root collapsed: one coarse region; stage 4 gates the exploration ladder's mixing between its "
              "candidates (part 'mix')")
    _, kept = pl._Pipeline(obs_list, model, sm, spatial_priors, WD, None, None, None, 0).frames()
    Sk, Vk = kept["S"].reshape(-1, kept["S"].shape[-1]), kept["V"].reshape(-1)
    ins = np.stack([pl._inside(P["regions"][l], Sk, Vk) for l in P["leaves"]])
    print(f"   leaves {P['leaves']}: share of kept discovery states per leaf {np.round(ins.mean(1), 3).tolist()}; "
          f"states in exactly one leaf {np.mean(ins.sum(0) == 1):.4f} (must be 1)")

# %% [6] stage 4: the concurrent loop (GPU, hours; rerun to continue): the exploration ladder continues, restricted
# runs start alongside only where it falls short, dominance checks stop negligible regions
restore_reference()
r = run_scene_pipeline(obs_list, model, sm, spatial_priors, workdir=WD, ladder_kwargs=ladder_kw(),
                       time_budget=60 * BUDGET_MIN, stop_after="estimate")
ST = state()
print(f"\n=== stage 4 diagnostics: pipeline stage now '{ST['stage']}'; GPU time so far {ST['seconds'] / 3600:.1f} h ===")
rnd = lambda g: {k: (round(v, 2) if isinstance(v, float) else v) for k, v in (g or {}).items()
                 if k not in ("halves",)}
ex_ = load("explore.pkl")
print(f"   exploration ladder: {len(ex_['V'])} production sweeps"
      + (f" ({len(ex_['V']) - ST['freeze_row']} since the regions froze)" if "freeze_row" in ST
         else " (no stage-4 sampling: no parts to estimate)")
      + f", round trips {ex_.get('round_trips')}, tours {ex_.get('tours')} (a warning, not a gate)")
for key, part in ST.get("parts", {}).items():
    line = f"   {key[0]} {key[1]}: source {part.get('source')}, {part['phase']}"
    if part.get("empty"):
        print(line + " (empty segment)")
        continue
    if part.get("settle_row") is not None:
        line += f", settled on the ladder at row {part['settle_row']}"
    runs = part.get("runs")
    if runs:
        n = min(len((load(f) or {}).get("V", [])) for f in runs["files"])
        last = next((g for k, nn, g in reversed(ST["log"]) if k == key), None)
        line += (f"; restricted runs {runs['phase']}, {n} sweeps, settle end {runs.get('settle_end')}"
                 + (f", last gate {rnd(last)}" if last else ""))
    if part.get("runs_failed"):
        line += f"; runs not started: {part['runs_failed']}"
    if part.get("skipped"):
        line += f"; SKIPPED ({part['skipped']})"
    if part.get("frozen"):
        line += f"; FROZEN replicas (acceptance < 1%, slots/lanes per file) {part['frozen']}"
    if part.get("unresolved"):
        line += f"; UNRESOLVED: {part['unresolved']}"
    if part.get("warnings"):
        line += f"; warnings {part['warnings']}"
    print(line)
    print(f"      ladder gate: {rnd(part.get('ladder_gate'))}")
dom = ST.get("dominance")
if dom:
    print(f"   dominance (check {dom.get('check')}, tol {S_['dominance_tol']:g}, overall alpha {S_['dominance_alpha']:g} "
          f"over <= {int(np.ceil((S_['max_settle'] + S_['n_prod']) / S_['chunk'])) + 1} checks): negligible leaves "
          f"{dom.get('dropped')} (bounds { {l: f'{w:.2g}' for l, w in dom.get('w_up', {}).items()} }, combined "
          f"{dom.get('omitted_upper', 0):.2g})" + (f"; {dom['skipped']}" if dom.get("skipped") else ""))

# %% [7] stage 5: weights and the weighted posterior (CPU, seconds). Only after cell [6] reports stage 'combine' or
# 'done': with stage 4 unfinished, this call would continue the GPU loop without a time budget.
assert state()["stage"] in ("combine", "done"), \
    f"stage is '{state()['stage']}': rerun cell [6] until it reports 'combine' (or 'done')"
restore_reference()
res = run_scene_pipeline(obs_list, model, sm, spatial_priors, workdir=WD, ladder_kwargs=ladder_kw())
print(f"\n=== stage 5: status {res['status']}, complete {res.get('complete')} ===")
if res["status"] == "done" and res.get("complete"):
    for l in res["leaves"]:
        n_l = int(np.sum(res["sample_leaf"] == l))
        print(f"   leaf {l}: weight {res['weights'][l]:.3g} (16/50/84 {np.round(res['weight_quantiles'][l], 3).tolist()}), "
              f"ln Z {res['log_z'][l]:+.2f}" + (f" +- {res['log_z_boot_sd'][l]:.2f}" if "log_z_boot_sd" in res else "")
              + f", {n_l} cold samples")
    if res.get("negligible"):
        print(f"   negligible at beta = 1 (not sampled): { {l: f'w <= {w:.2g}' for l, w in res['negligible'].items()} }, "
              f"combined omitted weight <= {res['omitted_upper']:.2g}")
    print(f"   sources: {res.get('sources')}; warnings: {res.get('warnings')}")
    if res.get("repetitions"):
        print(f"   repetitions (ladders A / B; parts from the exploration ladder enter both): {res['repetitions']}")
    smp, sw = np.asarray(res["samples"], float), np.asarray(res["sample_weight"], float)
    print_quantiles(smp, sw, title="weighted posterior")
    plot_maps(smp, sw, title="weighted posterior (all leaves)")
    for l in res["leaves"]:
        sel = res["sample_leaf"] == l
        if sel.sum() > 1 and len(res["leaves"]) > 1:
            print_quantiles(smp[sel], title=f"leaf {l} (conditional)")
    np.savez(os.path.join(WD, "posterior_samples.npz"), samples=smp.astype(np.float32), weight=sw,
             leaf=res["sample_leaf"])
    print(f"   saved {WD}/posterior_samples.npz (samples, weight = w_i / n_i, leaf)")
elif res["status"] == "done":
    print(f"   INCOMPLETE: {res.get('unresolved_reasons') or res.get('reason')}; ln Z found so far {res.get('log_z')}")
else:
    print(f"   stopped in stage {res['stage']}: run that stage's cell")
print(f"   manifest: ladder {res.get('manifest', {}).get('ladder')}")
