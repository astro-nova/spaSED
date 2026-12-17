# === SMC-S: standalone waste-free SMC with adaptive HMC on the toy of nbs/09 "Pipeline example" ===
# PARKED for scenes (2026-11-23: plan, history). Kept as the record of the SMC-S runs: [S3] / [S7] and other cells
# read its variants' checkpoints and settings (_NAME / _VARIANT_SETTINGS), so the variants stay. For the scene target
# alone use scene_target_cell.py.
# Design: todo/smc_standalone_design.md (revision 3); code: spased/dev/smc_mutation.py (tests passed 2026-11-17).
# The published baseline (Dau & Chopin waste-free SMC with adaptive P; Buchholz et al. HMC pretuning and diagonal
# mass; ESS-rule temperatures), settings at their documented defaults (SMCSettings). No replica exchange: it needs
# only the notebook's stages 1-3 (prepared, initial, model, config); stages 4-6 are not used. The preconditioner
# bands are rebuilt here at stage 3's reference with the config's preconditioner settings (clean run, nothing
# borrowed from the NRPT warmup).
# Append after the notebook's stage-3 cell (or anywhere after it). One GPU job at a time.
# [S0] setup (GPU, a few minutes: preconditioner bands and compilation); [S1] bounded feasibility run with a cost
# projection (cap S1_CAP_H) -> bring the projection to the user; [S2] continue the same run to beta = 1 (same
# checkpoint, its own cap, user's go); [S3] comparison with the truth (and with SMC-T / NRPT when available).

# %% [S0] setup
import json, os, time
import numpy as np
from spased.dev import smc_mutation as sm
from spased.dev.regional.jax_pt import build_tempered_preconditioners

# VARIANT "baseline": the published baseline (run 2026-11-17: underdispersed along the galaxy-wide ridge, history).
# VARIANT "slices": + collective slice moves after each HMC transition (extension; the composed kernel is
# nonreversible, so tau uses the Tukey-Hanning estimator; slice settings 5 patterns / sweep, width 0.1 prior
# scales, <= 8 steps: the values of the earlier NUTS / NRPT tests, to be confirmed). Run 2026-11-17: NOT a test of
# slices -- the Tukey-Hanning bandwidth floor(sqrt(P)) caps tau at ~1.5 at P = 10, so P never grew (history).
# VARIANT "collective" (user, 2026-11-17: options 1 + 2): the baseline plus (1) the chain-length rule on V, every
# galaxy-wide coordinate (shared values, grid means) and every regional summary (core / mid / outer means), and
# (2) a low-rank mass-matrix correction on the galaxy-wide subspace with shape and scale from the population.
# Separate checkpoints: each variant is a clean run from beta = 0.
VARIANT = "affine_dense_shear"
# VARIANT "collective_indep": "collective" plus independence proposals from the exact prior (one change on top of
# "collective"; written 2026-11-17 for the near-prior stages, which needed P 320-640). The switch-off rule
# ("until_zero" here, or "always") is the user's choice.
# VARIANT "collective_cslices": "collective" plus slice moves along the galaxy-wide subspace in physical
# coordinates (principal axes of the population's covariance of the shared values and grid means, width = the
# population sd along each axis, stepping-out <= 8 widths), HMC and slices in random order per sweep (reversible,
# Geyer). Written 2026-11-17 after the collective run: dust2 level tau 30-45 at every beta to 1.8e-3.
# VARIANT "cslices" (proposed next, 2026-11-17): Buchholz's diagonal metric (no galaxy-wide metric) + the extended
# monitor + collective slices: do the slices alone fix the dust level? If so, the custom metric can be dropped.
# VARIANT "physical" (2026-11-17): HMC in physical theta with Buchholz's diagonal metric and exact reflections at the
# prior box (no sigmoid / amplitude-map Jacobians: at beta 0.014 the cslices population had sd(E) 59 in the sampler's
# coordinates vs 15.0 in physical theta, and every regional coupling to E vanished there), extended monitor, no slices.
# Run 2026-11-17: stage 1 grid-mean logmass tau ~226 at P 640 (diagonal metric vs the continuity prior; stopped).
# VARIANT "affine_dense" (option 3, design §9; VALIDATION ONLY on the toy, never a pipeline option): reflective HMC in
# physical theta with the dense metric Q (continuity) + beta G (Gauss-Newton at the population mean), the collective
# block (constant modes + shared parameters) replaced by the population covariance (block construction: the
# collective marginal is exactly the population's, the contrasts keep their conditional curvature), no collision
# cap (counts reported), no jitter (a non-positive-definite block stops the run). If it works: the scalable form next.
# Run 2026-11-17: stage 1 fine (P 10, tau 0.88, acceptance 0.98, 25.8 s); stage 2's first sweep stalled: 3 of 256
# chains needed 7e3 to 1e5+ collisions in one transition (the rest <= 17); cause under investigation.
# VARIANT "affine_dense_cap": the same with max_collisions="ndim" per drift (provisional runtime safeguard, a cost
# limit, not a derived threshold; whole proposal rejected; cap rejections reported separately; review 2026-11-17).
# Run 2026-11-17: 13 stages to beta 2.3e-3 in 0.3 h; cap rejections / energy divergences up to 3.7% / 13.5% of
# transitions; [S6] at beta 2.99e-3: steps limited to the pilot's largest stable step gave 1.3-2.1x ESS/s.
# VARIANT "affine_dense_step": "affine_dense_cap" + step_limit="pilot_divergence" (each stage's own pilot sets the
# limit; integration time kept; inert without pilot divergences). Clean restart from beta = 0.
# Run 2026-11-17: 26 stages to beta 0.033 (17 min to beta 0.012); then P 1280 -> 2560 (tau 377, mean tau): stopped.
# VARIANT "affine_dense_shear": "affine_dense_step" + amplitude_shear (shared kernel spased.dev.physical_kernel:
# u = logmass + g(phi), the log10 noise-weighted flux response; design todo/physical_kernel.md). Clean run.
# VARIANT "affine_scalable_shear" (2026-11-18; design todo/physical_kernel.md § Scalable metric): "affine_dense_shear"
# with the dense metric replaced by the scalable M1 (per-pixel blocks + exact 2 x 2-cell coarse level + collective
# correction + collective decoupling; spased.dev.scalable_metric); every other setting identical, so the comparison
# isolates the metric. max_collisions "ndim" kept from the dense run for comparability (still provisional). Replay
# records (tests / development only) in WORKDIR/replay_affine_scalable_shear. Clean run.
# TNG 2026-11-18: stage 1 (the prior) did not converge (tau of the galaxy-wide levels >> P); [S8] traced it to the
# shear's boundary rejections (tau 30-44 vs < 1 without the shear). Paused.
# VARIANT "affine_scalable" (2026-11-18): "affine_scalable_shear" without amplitude_shear (logmass keeps its
# axis-aligned reflective walls), to locate on TNG where the kernel without the shear slows (the toy's no-shear run,
# affine_dense_step, stalled at beta 0.033). Clean run from beta = 0; replay records in WORKDIR/replay_affine_scalable.
_NAME = {"baseline": "smc_standalone_toy", "slices": "smc_standalone_toy_slices",
         "collective": "smc_standalone_toy_collective", "collective_indep": "smc_standalone_toy_collective_indep",
         "collective_cslices": "smc_standalone_toy_collective_cslices", "cslices": "smc_standalone_toy_cslices",
         "physical": "smc_standalone_toy_physical", "affine_dense": "smc_standalone_toy_affine_dense",
         "affine_dense_cap": "smc_standalone_toy_affine_dense_cap",
         "affine_dense_step": "smc_standalone_toy_affine_dense_step",
         "affine_dense_shear": "smc_standalone_toy_affine_dense_shear",
         "affine_scalable_shear": "smc_standalone_toy_affine_scalable_shear",
         "affine_scalable": "smc_standalone_toy_affine_scalable"}
_VARIANT_SETTINGS = {"baseline": {}, "slices": {"slices": True, "variance": "tukey_hanning"},
                     "collective": {"metric": "collective", "chain_length_monitor": "V+collective+regions"},
                     "collective_indep": {"metric": "collective", "chain_length_monitor": "V+collective+regions",
                                          "independence": "until_zero"},
                     "collective_cslices": {"metric": "collective", "chain_length_monitor": "V+collective+regions",
                                            "collective_slices": True},
                     "cslices": {"chain_length_monitor": "V+collective+regions", "collective_slices": True},
                     "physical": {"coordinates": "physical_reflective", "chain_length_monitor": "V+collective+regions"},
                     "affine_dense": {"coordinates": "physical_reflective", "metric": "affine_dense",
                                      "chain_length_monitor": "V+collective+regions"},
                     "affine_dense_cap": {"coordinates": "physical_reflective", "metric": "affine_dense",
                                          "chain_length_monitor": "V+collective+regions", "max_collisions": "ndim"},
                     "affine_dense_step": {"coordinates": "physical_reflective", "metric": "affine_dense",
                                           "chain_length_monitor": "V+collective+regions", "max_collisions": "ndim",
                                           "step_limit": "pilot_divergence"},
                     "affine_dense_shear": {"coordinates": "physical_reflective", "metric": "affine_dense",
                                            "chain_length_monitor": "V+collective+regions", "max_collisions": "ndim",
                                            "step_limit": "pilot_divergence", "amplitude_shear": True},
                     "affine_scalable_shear": {"coordinates": "physical_reflective", "metric": "affine_scalable",
                                               "scalable_kind": "m1", "chain_length_monitor": "V+collective+regions",
                                               "max_collisions": "ndim", "step_limit": "pilot_divergence",
                                               "amplitude_shear": True,
                                               "replay_dir": os.path.join(WORKDIR, "replay_affine_scalable_shear")},
                     "affine_scalable": {"coordinates": "physical_reflective", "metric": "affine_scalable",
                                         "scalable_kind": "m1", "chain_length_monitor": "V+collective+regions",
                                         "max_collisions": "ndim", "step_limit": "pilot_divergence",
                                         "replay_dir": os.path.join(WORKDIR, "replay_affine_scalable")}}
SMC_S_CKPT = os.path.join(WORKDIR, _NAME[VARIANT] + ".pkl")
SMC_S_WALL = os.path.join(WORKDIR, _NAME[VARIANT] + "_wall.json")
S = sm.SMCSettings(seed=int(config.basic.seed), **_VARIANT_SETTINGS[VARIANT])   # documented defaults otherwise
S1_CAP_H = 0.3                                            # feasibility cap (wall, this call)

theta_ref = np.asarray(initial.starts[-1], float)         # stage 3's reference (highest posterior start)
model.set_parameters(theta_ref)
t0 = time.time()
pcs = build_tempered_preconditioners(prepared.observations, model, model.components, model.spatial_priors,
                                     **config.sampling.preconditioner_settings())
target = sm.scene_target(prepared.observations, model, model.components, model.spatial_priors,
                         preconditioners=pcs, slices=(VARIANT == "slices"))
if target["slice"] is not None:
    print(f"slice patterns: {np.asarray(target['slice']['patterns']).shape[0]} "
          f"({target['slice']['n_per']} per sweep)")
print(f"galaxy-wide directions: {target['collective']['names']}; regional summaries: {target['summary_names']}")
print(f"reference: {target['reference']}; bands at beta {target['band_betas']}; ndim {target['ndim']}; "
      f"setup {(time.time() - t0) / 60:.1f} min")
print(f"settings ({'baseline' if S.is_baseline else 'EXTENSION'}): {S.to_dict()}")


def smc_call(cap_h):
    """One resumable call with its wall time logged (setup excluded; every call's wall time is kept)."""
    walls = json.load(open(SMC_S_WALL)) if os.path.exists(SMC_S_WALL) else []
    t = time.time()
    try:
        model.set_parameters(theta_ref)
        return sm.run_smc(target, S, checkpoint_path=SMC_S_CKPT, time_budget=3600 * cap_h, verbose=1)
    finally:
        walls.append({"seconds": time.time() - t, "cap_h": cap_h, "ended": time.strftime("%Y-%m-%d %H:%M")})
        json.dump(walls, open(SMC_S_WALL, "w"))
        model.set_parameters(theta_ref)


def stage_table(st):
    print("stage  beta        P   tau    limited by          eps*    mean L  acc   seeds roots  log Z       s   metric")
    for r in st["records"]:
        pr, mi = r["pretuning"], r["metric"]
        lim = r.get("taus_detail", [{}])[-1].get("limit", "V") if r.get("taus_detail") else "V"
        ev = mi.get("eigenvalues")
        dec = mi.get("decoupling")
        ssi = mi.get("shear_strength")
        met = (f"{mi['kind']}" + (f" ev {min(ev):.2g}..{max(ev):.2g}" if ev else "")
               + ("" if not ssi else " strength " + ", ".join(
                   f"{f_['name']} median {f_['quantiles_0_5_25_50_75_95_100'][3]:.2f} "
                   f"[{f_['quantiles_0_5_25_50_75_95_100'][1]:.2f}, {f_['quantiles_0_5_25_50_75_95_100'][5]:.2f}]"
                   for f_ in ssi["fields"] if f_["quantiles_0_5_25_50_75_95_100"]))
               + (" FALLBACK" if mi.get("fallback") else "")
               + ("" if not dec else f" kappa_ritz {dec['kappa_ritz']:.3g}, CG {dec['iterations']}, "
                                     f"build {mi['build_seconds']['total']:.2f} s"))
        coll = r.get("collisions_per_transition")
        capr = r.get("cap_rejections")
        slim = pr.get("step_limit")
        bndr = r.get("boundary_rejections")
        print(f"{r['stage']:5d}  {r['beta_new']:.4e}  {r['P']:3d} {r['taus'][-1][1]:5.2f}  {lim:>18s}  "
              f"{pr.get('eps_next', np.nan):.3g}  {pr.get('selected_mean_L', np.nan):6.1f}  {r['acceptance']:.2f}  "
              f"{r['n_distinct_seeds']:5d} {r['n_roots']:5d}  {r['log_Z']:10.3f}  {r['seconds']:6.1f}  {met}"
              + ("" if coll is None else f"  collisions/transition {coll:.1f}, max/drift {r.get('max_drift_collisions')}")
              + ("" if capr is None else f", cap rejections {capr['total']} (chains repeated {capr['chains_repeated']}, "
                                         f"worst {capr['max_per_chain']}), energy divergences "
                                         f"{r['divergent'] - capr['total'] - ((r.get('boundary_rejections') or {}).get('total') or 0)}")
              + ("" if slim is None or slim["eps_s"] is None else
                 f", step limit {slim['eps_s']:.3g} (pilot divergences {slim['energy_divergences']}/{slim['pilot_size']}, "
                 f"limited mass {slim['limited_mass']:.2f}, mean L {slim['selected_mean_L']:.1f})")
              + ("" if bndr is None or not bndr["total"] else
                 f", boundary rejections {bndr['total']} (chains repeated {bndr['chains_repeated']})")
              + ("" if not r.get("max_drift_hist") else
                 ", largest-drift tail " + " ".join(f"{('0' if j == 0 else f'>={2 ** (j - 1)}')}:{n}"
                                                    for j, n in enumerate(r["max_drift_hist"]) if n)))


# %% [S1] bounded feasibility run and projection (GPU, cap S1_CAP_H)
st = smc_call(S1_CAP_H)
stage_table(st)
R = st["records"]
print(f"status {st['status']}; beta {st['beta']:.4g} after {len(R)} stages, {st['seconds'] / 60:.1f} min of work")
if st["status"] != "done" and len(R) >= 3:
    # Remaining stages from the ESS rule with equal incoming weights: ESS/N ~ exp(-dbeta^2 sd(V)^2), so
    # dbeta ~ sqrt(-ln alpha) / sd(V). For a likelihood-dominated posterior sd(V) ~ c / beta (c ~ sqrt(d_eff / 2)),
    # giving ~ c ln(1 / beta) / sqrt(-ln alpha) stages to beta = 1, with c measured as sd(V) x beta now.
    # Assumptions (stated, not checked): that scaling holds from here on; the cost per stage stays at the last
    # stages' level (P may still grow, as may L).
    sdV = float(np.std(st["V"]))
    c = sdV * st["beta"]
    n_rest = c * np.log(1.0 / st["beta"]) / np.sqrt(-np.log(S.ess_target))
    sec_stage = float(np.median([r["seconds"] for r in R[-3:]]))
    print(f"sd(V) {sdV:.3g} at beta {st['beta']:.3g} (c = {c:.3g}); ~{n_rest:.0f} more stages at ~{sec_stage:.0f} s "
          f"-> ~{n_rest * sec_stage / 3600:.2f} h more (rough; P {R[-1]['P']} at the last stage)")

# %% [S1d] the stage in progress (CPU only; reads the checkpoint, so run it after a call has stopped): where the
# time goes (sweep cost, step distribution, collisions) and which monitored coordinates set P
std = sm.load_checkpoint(SMC_S_CKPT)
pd_ = std["pending"]
assert pd_ is not None and pd_["phase"] == "chains", f"no stage in its chains phase ({std['status']})"
nsw = len(pd_["chain_theta"]) - 1
pr_, d_, mi_ = pd_["pr_info"], pd_["dist"], pd_["metric_info"]
walls_ = json.load(open(SMC_S_WALL)) if os.path.exists(SMC_S_WALL) else []
print(f"stage {std['stage'] + 1}: beta {std['beta']:.3g} -> {pd_['beta_new']:.3g}; {nsw} sweeps of P_target "
      f"{pd_['P_target']}; stage work {pd_['seconds'] / 60:.1f} min (~{pd_['seconds'] / max(nsw, 1):.0f} s per sweep "
      f"incl. metric + pilot); calls {[round(w['seconds'] / 60, 1) for w in walls_]} min")
print(f"metric: build {mi_.get('build_seconds')}; decoupling "
      f"{ {k: (mi_.get('decoupling') or {}).get(k) for k in ('kappa_ritz', 'iterations')} }")
print("pilot:", {k: pr_.get(k) for k in ("eps_next", "L_max", "L_max_next", "mass_at_L_max", "pilot_acceptance",
                                          "pilot_zero_scores", "selected_mean_eps", "selected_mean_L",
                                          "pilot_divergent")})
print("step limit:", pr_.get("step_limit"))
top_ = np.argsort(d_["p"])[::-1][:8]
print("most selected (eps, L, p):", [(round(float(d_["eps"][i]), 4), int(d_["L"][i]), round(float(d_["p"][i]), 3))
                                     for i in top_])
print(f"acceptance {np.mean(pd_['accepted']):.3f}, acc prob {np.mean(pd_['acc_prob']):.3f}, "
      f"rejections (divergent + cap + boundary) per sweep {np.mean(pd_['divergent']):.1f} of {S.n_seeds}")
print(f"collisions per transition {np.mean(pd_.get('collisions', [np.nan])):.1f}, largest per drift "
      f"{pd_.get('max_drift_collisions')} (cap {target['ndim'] if S.max_collisions == 'ndim' else S.max_collisions})")
if pd_.get("max_drift_hist"):
    print("largest-drift tail (transitions):", " ".join(f"{('0' if j == 0 else f'>={2 ** (j - 1)}')}:{n}"
                                                       for j, n in enumerate(pd_["max_drift_hist"]) if n))
for nm_ in ("cap_by_chain", "boundary_by_chain"):
    if pd_.get(nm_) is not None:
        print(f"{nm_}: total {int(pd_[nm_].sum())}, chains >= 2 {int(np.sum(pd_[nm_] >= 2))}, worst {int(pd_[nm_].max())}")
for td_ in pd_.get("taus_detail", []):
    rest_ = sorted(((k, v) for k, v in td_.items() if k not in ("P", "limit") and v is not None and np.isfinite(v)),
                   key=lambda kv: -kv[1])[:6]
    print(f"P {td_['P']}: limit {td_['limit']}; largest taus " + ", ".join(f"{k} {v:.1f}" for k, v in rest_))
print(f"chain states in memory: {(nsw + 1) * S.n_seeds * target['ndim'] * 4 / 1e9:.2f} GB")

# %% [S2] continue to beta = 1 (GPU; the user's go and cap; rerun to continue after an interruption)
S2_CAP_H = None                                           # set from [S1]'s projection before running
assert S2_CAP_H is not None, "set S2_CAP_H from [S1]'s projection (user's go)"
st = smc_call(S2_CAP_H)
stage_table(st)
print(f"status {st['status']}; beta {st['beta']:.4g}; log Z {st['log_Z']:.3f}; "
      f"wall {sum(w['seconds'] for w in json.load(open(SMC_S_WALL))) / 3600:.2f} h over all calls")

# %% [S3] comparison with the truth (CPU, plus 32 forward models per run for chi^2); SMC-T and NRPT when available
# TOY ONLY (needs the toy's truth `data`, TRUTH_SHARED, BANDS): skip on real images (TNG, AGN host).
from spased.fitting.quantities import resolve_quantities, evaluate_quantities

st = sm.load_checkpoint(SMC_S_CKPT)
assert st["status"] == "done", f"not finished: {st['status']} at beta {st['beta']:.4g}"
pop = sm.final_population(st)
th_new, w_new = np.asarray(pop["theta"], float), pop["weights"]
theta_true = model.layout.pack({"logmass": data["truth_logmass"], "dust2": data["truth_dust2"],
                                **{k: [v] for k, v in TRUTH_SHARED.items()}})
qs = [q for q in resolve_quantities(model, None, verbose=False)
      if not (q.name.startswith("mw_") and q.name[3:] in TRUTH_SHARED)]
x_true = evaluate_quantities(model, qs, theta_true[None])[0]
runs = {f"SMC-S {VARIANT}": (th_new, w_new)}
for _other in [v for v in _NAME if v != VARIANT]:          # other finished variants (read only)
    _p = os.path.join(WORKDIR, _NAME[_other] + ".pkl")
    if os.path.exists(_p) and sm.load_checkpoint(_p)["status"] == "done":
        _po = sm.final_population(sm.load_checkpoint(_p))
        runs[f"SMC-S {_other}"] = (np.asarray(_po["theta"], float), _po["weights"])
if "fit" in globals():                                    # NRPT (stage 6 of the notebook)
    o = fit.export()
    runs["NRPT"] = (np.asarray(o["theta"], float), np.asarray(o["weight"], float) / np.sum(o["weight"]))
if os.path.exists(os.path.join(WORKDIR, "smc_wf_toy.pkl")):  # SMC-T (mixed baseline)
    from spased.dev import jax_smc2
    stt = jax_smc2.load_smc_checkpoint(os.path.join(WORKDIR, "smc_wf_toy.pkl"))
    runs["SMC-T"] = (np.asarray(stt["theta"], float), np.full(len(stt["theta"]), 1.0 / len(stt["theta"])))


def rows_of(th_, w_):
    out_ = {k: weighted_quantile(th_[:, model.theta_index[k]].ravel(), [0.16, 0.5, 0.84], w_) for k in TRUTH_SHARED}
    Q_ = weighted_quantile(evaluate_quantities(model, qs, th_), [0.16, 0.5, 0.84], w_)
    out_.update({q.name: Q_[:, j] for j, q in enumerate(qs)})
    return out_


truths = {**TRUTH_SHARED, **{q.name: x_true[j] for j, q in enumerate(qs)}}
R_all = {k: rows_of(*v) for k, v in runs.items()}
zf = lambda t, q: (t - q[1]) / max(0.5 * (q[2] - q[0]), 1e-12)
print(f"SMC-S: {len(st['records'])} stages, {st['seconds'] / 3600:.2f} h of work, log Z {st['log_Z']:.2f}; "
      f"population {pop['M']} chains x {pop['P']}; roots {st['records'][-1]['n_roots']}")
print(f"{'':>16s}  {'truth':>8s}  " + "  ".join(f"{k + ' median [16, 84]':>30s}  z    " for k in runs))
for name, t in truths.items():
    print(f"{name:>16s}  {t:8.3f}  " + "  ".join(
        f"{R_all[k][name][1]:8.3f} [{R_all[k][name][0]:8.3f}, {R_all[k][name][2]:8.3f}]  {zf(t, R_all[k][name]):+.2f}"
        for k in runs))
for name in ("logmass", "dust2"):
    t = data[f"truth_{name}"].ravel()
    for k, (th_, w_) in runs.items():
        P_ = weighted_quantile(th_[:, model.theta_index[name]], [0.16, 0.5, 0.84], w_)
        zp = (t - P_[1]) / np.maximum(0.5 * (P_[2] - P_[0]), 1e-12)
        print(f"{name:>8s} {k:>6s}: truth inside 16-84% in {np.mean((t >= P_[0]) & (t <= P_[2])):.2f} of the "
              f"pixels; pixel z mean {zp.mean():+.2f}, sd {zp.std():.2f}")
obs_p = prepared.observations
good = [np.asarray(o_.good, bool) for o_ in obs_p]
chi2 = lambda imgs: float(sum(np.sum((((np.asarray(m_, float) - o_.flux) / o_.uncertainty) ** 2)[g_])
                              for m_, o_, g_ in zip(imgs, obs_p, good)))
current = model.theta.copy()
for k, (th_, w_) in runs.items():
    pick = np.random.default_rng(1).choice(len(th_), size=32, p=w_)
    c2 = np.array([chi2(model.predict(th_[i], obs_p)[0]) for i in pick])
    print(f"chi^2 {k}: draws {c2.mean():.0f} (sd {c2.std():.0f})")
model.set_parameters(current)
print(f"chi^2 true images {chi2([data[f'{b}_true'] for b in BANDS]):.0f}")

# %% [S4] mixing of the final population (CPU, seconds): does the stage's chain length cover the slow quantities?
# Per quantity: tau (Geyer, M chains; Tukey-Hanning with slices), P / tau, within-chain / total variance, and the
# share of the variance between surviving families (roots). Baseline run 2026-11-17: V tau 1.5, galaxy-wide
# quantities tau 7-9 at P = 10, within-chain / total 0.01-0.27 (underdispersed along the ridge).
# Self-contained (no [S3], no truth: runs on any image): the free shared parameters, the report quantities, the
# target's regional summaries (all-spatial models such as TNG have no shared parameters) and V.
from spased.fitting.quantities import resolve_quantities, evaluate_quantities
pop = sm.final_population(sm.load_checkpoint(SMC_S_CKPT))
M, P = pop["M"], pop["P"]
X = np.asarray(pop["theta"], float)
cols = {k: X[:, model.theta_index[k]].ravel() for k in model.layout.shared_names if k in model.theta_index}
qs4 = resolve_quantities(model, None, verbose=False)
Q = evaluate_quantities(model, qs4, X)
cols.update({q.name: Q[:, j] for j, q in enumerate(qs4)})
if target.get("summary_matrix") is not None:
    Sm4 = X @ target["summary_matrix"]
    cols.update({f"region {n}": Sm4[:, j] for j, n in enumerate(target["summary_names"] or range(Sm4.shape[1]))})
cols["V"] = np.asarray(pop["V"], float)
roots = np.asarray(pop["root"])
tau_fn = sm.tau_tukey_hanning if S.variance == "tukey_hanning" else sm.tau_geyer_ims
print(f"{VARIANT}: final population {M} chains x {P}, {len(np.unique(roots))} roots")
print(f"{'':>16s}  {'tau':>6s}  {'P/tau':>6s}  within-chain / total var  between-root share")
for name, x in cols.items():
    C = x.reshape(M, P)
    tau = tau_fn(C)
    within = C.var(axis=1, ddof=1).mean() / x.var(ddof=1)
    mr = {r: x[roots == r].mean() for r in np.unique(roots)}
    between = np.var([mr[r] for r in roots]) / x.var()
    print(f"{name:>16s}  {tau:6.2f}  {P / tau:6.1f}  {within:24.2f}  {between:18.2f}")

# %% [S5] potential-energy diagnostic of the final population (GPU briefly, ~1 min): the relaxation ratio
# mean((U_t+1 - U_t)^2) / Var(U) of the POTENTIAL energy U per sweep (an E-BFMI-like quantity, not the standard
# E-BFMI of Betancourt 2016, which uses the Hamiltonian energy including momentum; after composite HMC / slice sweeps
# its reading is further limited), U's spread, and its coupling to the galaxy-wide coordinates, in the coordinates
# the kernel moves in. The collective run (2026-11-17, stage 12): ratio 0.116, sd(U) 51.5 vs ~15 for a Gaussian in
# 453 dims, corr(ridge, U) +0.53 entirely from the prior + Jacobian part. Describes the sampled population only.
import jax, jax.numpy as jnp
st5 = sm.load_checkpoint(SMC_S_CKPT)
P5, b5 = st5["records"][-1]["P"], st5["beta"]
TH5 = np.asarray(st5["theta"], np.float32).reshape(-1, P5, st5["theta"].shape[1])
sub5 = np.random.default_rng(0).choice(TH5.shape[0], min(64, TH5.shape[0]), replace=False)
flat5 = TH5[sub5].reshape(-1, TH5.shape[2])
kb5 = sm._band_index(target, b5)
if S.coordinates == "physical_reflective":      # the energy of the coordinates the kernel moves in
    X5 = flat5
    f_parts5 = jax.jit(jax.vmap(lambda th: (target["slice"]["phys_log_ref"](th), target["V_theta"](th))))
else:
    X5 = sm._batched(sm._compiled(target, "to_u", kb5), [jnp.asarray(flat5)], 16, len(flat5))
    f_parts5 = jax.jit(jax.vmap(target["bands"][kb5]["parts"]))
a5, v5 = [], []
for i in range(0, len(X5), 256):
    a_, v_ = f_parts5(jnp.asarray(X5[i:i + 256]))
    a5.append(np.asarray(a_, np.float64)); v5.append(np.asarray(v_, np.float64))
a5, v5 = np.concatenate(a5), np.concatenate(v5)
E5 = -(a5 + b5 * v5)
Ec5 = E5.reshape(len(sub5), P5)
acf5 = sm.mchain_autocovariance(Ec5)
lags5 = [l for l in (1, 5, 20) if l < P5]
print(f"{VARIANT}, beta {b5:.3g}, P {P5}: potential-energy relaxation ratio "
      f"{np.mean((Ec5[:, 1:] - Ec5[:, :-1]) ** 2) / E5.var():.3f} (not standard E-BFMI); "
      f"sd(E) {E5.std():.1f} (Gaussian in {flat5.shape[1]} dims: ~{np.sqrt(flat5.shape[1] / 2):.0f}); energy "
      f"autocorrelation at lags {lags5}: {np.round(acf5[lags5] / acf5[0], 2).tolist()}")
C5 = flat5.astype(np.float64) @ sm._collective_matrix(target)
for j, n in enumerate(target["collective"]["names"]):
    print(f"  corr({n} mean, E) {np.corrcoef(C5[:, j], E5)[0, 1]:+.2f} (prior + Jacobian part "
          f"{np.corrcoef(C5[:, j], -a5)[0, 1]:+.2f}, beta V {np.corrcoef(C5[:, j], b5 * v5)[0, 1]:+.2f})")

# # %% [S6] fixed-beta step-size test (review 2026-11-17; GPU ~15 min): at the pending stage's beta, with its metric,
# # seeds and pretuned (eps, L) distribution, the current kernel (A) vs a smaller fixed step at EQUAL integration time
# # (B: eps_B = min(eps, eps_s), L_B = round(eps L / eps_B) per draw), same draws and momenta per sweep. eps_s comes
# # from a discarded pilot of this run: the largest pilot step below the smallest step that gave an energy divergence.
# # Question: when integration is stable, does this kernel explore well enough to be worth accelerating? Reading
# # (review): B mixes well but wastes work -> locally adaptive steps have a purpose; B still mixes poorly or
# # reflections stay costly -> stop extending this kernel; B already competitive -> keep it. Criterion: exploration per
# # wall time (ESS / s, movement per sweep), not divergences alone. Nothing is written to the checkpoint.
# import jax, jax.numpy as jnp
# from tqdm.auto import tqdm
# S6_SWEEPS = 160                                   # states per chain and kernel (stage 13's P; tau up to ~32 under kappa 5)
# st6 = sm.load_checkpoint(SMC_S_CKPT)
# pd6 = st6["pending"]
# if pd6 is None or pd6["phase"] != "chains":
#     raise RuntimeError("[S6] needs a pending stage in its chains phase (metric, seeds, (eps, L) distribution)")
# b6, met6, d6 = pd6["beta_new"], pd6["metric"], pd6["dist"]
# th6 = np.asarray(pd6["chain_theta"][0], np.float32)
# V6 = np.asarray(pd6["chain_V"][0], float)
# M6 = len(th6)
# kern6 = sm._kernel(target, S, pd6["band"], False)


# def keys6(tag, j, n):
#     base = jax.random.fold_in(jax.random.PRNGKey(606), tag * 100000 + j)
#     return jax.vmap(lambda i: jax.random.fold_in(base, i))(jnp.arange(n))


# # discarded pilot (as Buchholz's: eps ~ U[0, eps_max], L ~ U{1..L_max}), two transitions per seed
# r6 = np.random.default_rng(606)
# pil = np.tile(np.arange(M6), 2)
# eps_p = r6.uniform(0.0, st6["eps_max"], len(pil))
# L_p = r6.integers(1, st6["L_max"] + 1, len(pil))
# out_p = sm._hmc_call(kern6, keys6(0, 0, len(pil)), th6[pil], eps_p, L_p, b6, met6, S.batch_size)
# ediv_p = np.asarray(out_p[6], bool) & ~np.asarray(out_p[10], bool)
# if ediv_p.any() and np.any(eps_p < eps_p[ediv_p].min()):
#     eps_s = float(eps_p[eps_p < eps_p[ediv_p].min()].max())
# else:
#     eps_s = float(eps_p.max())
# print(f"[S6] beta {b6:.4g}, M {M6}; pilot: {int(ediv_p.sum())} energy divergences in {len(pil)}, smallest diverging "
#       f"step {eps_p[ediv_p].min() if ediv_p.any() else float('nan'):.4f} -> eps_s {eps_s:.4f} "
#       f"(stage distribution: median eps {np.median(d6['eps']):.4f}, eps* {st6['eps_max']:.4f})")


# def run6(label, small):
#     th, V = th6.copy(), V6.copy()
#     ch_th, ch_V, ch_S = [th], [V], [sm._summaries(target, th)]
#     fail = np.zeros(M6, int)
#     acc, ediv_r, cap_r, coll, steps = [], [], [], [], []
#     t0 = time.time()
#     for j in tqdm(range(1, S6_SWEEPS), desc=f"[S6] {label}"):
#         r = np.random.default_rng([606, j])                          # same draws for A and B
#         idx = r.choice(len(d6["p"]), size=M6, p=d6["p"])
#         eps, L = d6["eps"][idx].astype(float), d6["L"][idx].astype(int)
#         if small:
#             e2 = np.minimum(eps, eps_s)
#             L = np.maximum(1, np.round(eps * L / e2)).astype(int)
#             eps = e2
#         out = sm._hmc_call(kern6, keys6(1, j, M6), th, eps, L, b6, met6, S.batch_size)
#         th, V = np.asarray(out[0], np.float32), np.asarray(out[1], float)
#         capf = np.asarray(out[10], bool)
#         ed = np.asarray(out[6], bool) & ~capf
#         fail += capf | ed
#         acc.append(float(np.mean(out[5]))); ediv_r.append(float(ed.mean())); cap_r.append(float(capf.mean()))
#         coll.append(float(np.mean(out[7]))); steps.append(float(L.mean()))
#         ch_th.append(th); ch_V.append(V); ch_S.append(sm._summaries(target, th))
#     sec = time.time() - t0
#     tv, det = sm._monitored_taus(target, S, {"chain_theta": ch_th, "chain_V": ch_V, "chain_S": ch_S})
#     TH = np.stack(ch_th, axis=1).astype(np.float64)
#     SS = np.stack(ch_S, axis=1)
#     funcs = {"V": np.stack(ch_V, axis=1)}
#     funcs.update({f"mean {n}": TH @ c for n, c in zip(target["collective"]["names"], sm._collective_matrix(target).T)})
#     funcs.update({n: SS[:, :, i] for i, n in enumerate(target["summary_names"])})
#     msj = {n: float(np.mean((x[:, 1:] - x[:, :-1]) ** 2) / x.var()) if x.var() > 0 else np.nan
#            for n, x in funcs.items()}
#     tau = {"V": tv, **det}
#     P = len(ch_th)
#     return {"sec": sec, "tau": tau, "msj": msj,
#             "ess_s": {n: (M6 * P / (2 * t) / sec if t is not None and np.isfinite(t) and t > 0 else np.nan)
#                       for n, t in tau.items()},
#             "acc": np.mean(acc), "ediv": np.mean(ediv_r), "cap": np.mean(cap_r), "coll": np.mean(coll),
#             "steps": np.mean(steps), "chains_failing_25pct": int(np.sum(fail >= 0.25 * (P - 1))),
#             "worst_chain_failures": int(fail.max())}


# res6 = {"A current": run6("A current", False), "B small step": run6("B small step", True)}
# A6, B6 = res6["A current"], res6["B small step"]
# for lab, r in res6.items():
#     print(f"{lab:13s}: {r['sec'] / 60:5.1f} min, mean L {r['steps']:6.1f}, acceptance {r['acc']:.2f}, energy divergences "
#           f"{r['ediv']:.3%}, cap rejections {r['cap']:.3%}, collisions/transition {r['coll']:.1f}, chains failing in "
#           f">= 25% of sweeps {r['chains_failing_25pct']}, worst chain {r['worst_chain_failures']} of {S6_SWEEPS - 1}")
# print(f"{'function':22s} {'tau A':>7s} {'tau B':>7s}  {'move/sweep A':>12s} {'B':>6s}  {'ESS/s A':>8s} {'ESS/s B':>8s}  B/A")
# for n in A6["tau"]:
#     ta, tb = A6["tau"][n], B6["tau"][n]
#     ea, eb = A6["ess_s"][n], B6["ess_s"][n]
#     print(f"{n:22s} {ta if ta is not None else np.nan:7.2f} {tb if tb is not None else np.nan:7.2f}  "
#           f"{A6['msj'][n]:12.3f} {B6['msj'][n]:6.3f}  {ea:8.2f} {eb:8.2f}  {eb / ea if ea > 0 else np.nan:5.2f}")

# %% [S7] fixed-beta kernel test of the luminosity shear (GPU ~20-30 min; design todo/physical_kernel.md): at the
# affine_dense_step checkpoint's pending stage (its beta, weighted population and seeds), kernel A = affine_dense_step
# (no shear) and kernel B = + amplitude_shear, EACH with its own metric (from the same weighted population) and its
# own pilot and tuning by the same rules (Buchholz PR + step_limit, one pilot transition per seed), then S7_SWEEPS
# states per chain with the same (eps, L) draw indices and momentum keys per sweep. Judged by ESS / s on the
# galaxy-wide and regional quantities, numerical reliability (energy divergences, cap, boundary rejections,
# persistently failing chains) and cost per transition (review 2026-11-17). Nothing is written to the checkpoint.
# The low-beta check is the clean [S1] screen of VARIANT "affine_dense_shear" (its stages vs affine_dense_step's).
import dataclasses
import jax, jax.numpy as jnp
from tqdm.auto import tqdm
from spased.dev import physical_kernel as pk
S7_SWEEPS = 160                                   # states per chain and kernel (tau up to ~32 resolvable under kappa 5)
st7 = sm.load_checkpoint(os.path.join(WORKDIR, _NAME["affine_dense_step"] + ".pkl"))
pd7 = st7["pending"]
if pd7 is None:
    raise RuntimeError("[S7] needs the affine_dense_step checkpoint stopped inside a stage (a pending stage)")
b7 = pd7["beta_new"]
th7 = np.asarray(st7["theta"], np.float32)[pd7["seeds"]]
V7 = np.asarray(st7["V"], float)[pd7["seeds"]]
M7 = len(th7)
S_by = {"A no shear": sm.SMCSettings(seed=int(config.basic.seed), **_VARIANT_SETTINGS["affine_dense_step"]),
        "B shear": sm.SMCSettings(seed=int(config.basic.seed), **_VARIANT_SETTINGS["affine_dense_shear"])}


def keys7(tag, j, n):
    base = jax.random.fold_in(jax.random.PRNGKey(707), tag * 100000 + j)
    return jax.vmap(lambda i: jax.random.fold_in(base, i))(jnp.arange(n))


def tune7(label, s_):
    """Metric from the weighted population, then the stage calibration as run_smc does it (one pilot per seed)."""
    t0 = time.time()
    met, info = sm._stage_metric(target, s_, st7, pd7)
    kern = sm._kernel(target, s_, pd7["band"], False)
    r = np.random.default_rng([707, 0])                            # same pilot draws for A and B
    eps = r.uniform(0.0, st7["eps_max"], M7)
    L = r.integers(1, st7["L_max"] + 1, M7)
    out = sm._hmc_call(kern, keys7(0, 0, M7), th7, eps, L, b7, met, s_.batch_size)
    dist, pr = sm.pretune_update(eps, L, out[2], out[3], out[4], st7["L_max"], s_)
    ed = pk.energy_divergent(out)
    eps_s = sm.pilot_step_limit(eps, ed)
    if eps_s is not None:
        dist = sm.limit_step_distribution(dist, eps_s)
    print(f"[S7] {label}: metric {info['kind']} (shear {info.get('shear')}), sd {info['sd_min']:.3g}..{info['sd_max']:.3g}; "
          f"pilot: energy divergences {int(ed.sum())}, cap {int(np.sum(out[10]))}, boundary {int(np.sum(out[11]))}; "
          f"step limit {eps_s}; selected mean L {float(dist['p'] @ dist['L']):.1f}; setup {time.time() - t0:.0f} s")
    return met, kern, dist


def run7(label, s_, met, kern, dist):
    th, V = th7.copy(), V7.copy()
    ch_th, ch_V, ch_S = [th], [V], [sm._summaries(target, th)]
    fail = np.zeros(M7, int)
    acc, ediv, cap, bnd, coll, steps = [], [], [], [], [], []
    t0 = time.time()
    for j in tqdm(range(1, S7_SWEEPS), desc=f"[S7] {label}"):
        r = np.random.default_rng([707, j])                       # same draw indices for A and B
        idx = r.choice(len(dist["p"]), size=M7, p=dist["p"])
        out = sm._hmc_call(kern, keys7(1, j, M7), th, dist["eps"][idx], dist["L"][idx], b7, met, s_.batch_size)
        th, V = np.asarray(out[0], np.float32), np.asarray(out[1], float)
        e_, c_, b_ = pk.energy_divergent(out), np.asarray(out[10], bool), np.asarray(out[11], bool)
        fail += e_ | c_ | b_
        acc.append(float(np.mean(out[5]))); ediv.append(e_.mean()); cap.append(c_.mean()); bnd.append(b_.mean())
        coll.append(float(np.mean(out[7]))); steps.append(float(np.mean(dist["L"][idx])))
        ch_th.append(th); ch_V.append(V); ch_S.append(sm._summaries(target, th))
    sec = time.time() - t0
    tv, det = sm._monitored_taus(target, s_, {"chain_theta": ch_th, "chain_V": ch_V, "chain_S": ch_S})
    tau = {"V": tv, **det}
    P = len(ch_th)
    n_tr = M7 * (P - 1)
    return {"sec": sec, "tau": tau, "ms_per_transition": 1000 * sec / n_tr,
            "ess_s": {n: (M7 * P / (2 * t) / sec if t is not None and np.isfinite(t) and t > 0 else np.nan)
                      for n, t in tau.items()},
            "acc": np.mean(acc), "ediv": np.mean(ediv), "cap": np.mean(cap), "bnd": np.mean(bnd),
            "coll": np.mean(coll), "steps": np.mean(steps), "failing_25pct": int(np.sum(fail >= 0.25 * (P - 1))),
            "worst": int(fail.max())}


res7 = {}
for lab, s_ in S_by.items():
    res7[lab] = run7(lab, s_, *tune7(lab, s_))
print(f"\n[S7] beta {b7:.4g}, M {M7}, {S7_SWEEPS} states per chain")
for lab, r in res7.items():
    print(f"{lab:11s}: {r['sec'] / 60:5.1f} min ({r['ms_per_transition']:.2f} ms / transition), mean L {r['steps']:5.1f}, "
          f"acceptance {r['acc']:.2f}, energy div {r['ediv']:.2%}, cap {r['cap']:.2%}, boundary {r['bnd']:.2%}, "
          f"collisions {r['coll']:.1f}; chains failing >= 25% of sweeps {r['failing_25pct']} (worst {r['worst']})")
A7, B7 = res7["A no shear"], res7["B shear"]
print(f"{'function':22s} {'tau A':>7s} {'tau B':>7s}   {'ESS/s A':>8s} {'ESS/s B':>8s}   B/A")
for n in A7["tau"]:
    ta, tb = A7["tau"][n], B7["tau"][n]
    ea, eb = A7["ess_s"][n], B7["ess_s"][n]
    print(f"{n:22s} {ta if ta is not None else np.nan:7.1f} {tb if tb is not None else np.nan:7.1f}   "
          f"{ea:8.2f} {eb:8.2f}   {eb / ea if ea > 0 else np.nan:5.2f}")

# %% [S8] which kernel component slows the pending stage (GPU ~30 min; any image; nothing written to the checkpoint).
# Written 2026-11-18 for TNG stage 1 of affine_scalable_shear (beta 9.3e-8, the prior): tau of the galaxy-wide tage /
# logzsol levels grew with P (7.9 / 14 / 23 / 37 at P 10-80, i.e. tau >> P) while 25% of transitions were boundary
# rejections (an amplitude leaving its box under the shear; every chain >= 2 times). Arms at the SAME stage (its beta,
# weighted population for the metric, a random subset of its seeds), each with its own metric and the stage's
# calibration rules (Buchholz PR + step limit, one pilot per chain), then S8_SWEEPS states with the same (eps, L) draw
# indices and momentum keys per sweep:
#   "M1 shear"    = the run's kernel (reference);
#   "M1 no shear" = the same without amplitude_shear (axis-aligned reflective walls for logmass): isolates the shear;
#   "B0 no shear" = the DCT benchmark (exact at the prior: kappa 1 vs M1's 12): isolates M1's remaining mismatch.
#   "M1 zero shear" (review 2026-11-18) = g = 0 with the amplitude-rejection rule: wall handling alone.
#   "M1 adaptive shear" / "M1 pooled shear" (design 2026-11-18, reviewed; physical_kernel.md § Stage-adaptive shear
#   strength) = the shear with a strength s from this stage's weighted population, per pixel / one per field;
#   the rejection rule kept. Expect s ~ 0 at the prior and tau near the zero-shear arm; the strength diagnostics
#   (quantiles, neighbour differences, split halves) are printed per arm.
# Run 2026-11-18 (first three arms): shear tau 30-44 on the levels, no shear 0.6-0.8 (history). Then set
# S8_RUN = ["M1 zero shear"] to add the fourth arm in the same session.
# Reading: tau per monitored function (resolvable up to ~S8_SWEEPS / 5), ESS/s, ms per transition, rejections by kind.
import jax, jax.numpy as jnp
from tqdm.auto import tqdm
from spased.dev import physical_kernel as pk
S8_SWEEPS = 80                                    # states per chain and arm (tau up to ~16 resolvable under kappa 5)
S8_CHAINS = 64                                    # of the stage's seeds (cost; tau estimates over 64 chains)
S8_CKPT = SMC_S_CKPT                              # the paused shear run: os.path.join(WORKDIR, _NAME["affine_scalable_shear"] + ".pkl")
st8 = sm.load_checkpoint(S8_CKPT)
pd8 = st8["pending"]
assert pd8 is not None, "[S8] needs the checkpoint stopped inside a stage"
b8 = pd8["beta_new"]
sub8 = np.sort(np.random.default_rng([808, 0]).choice(len(pd8["seeds"]), S8_CHAINS, replace=False))
th8 = np.asarray(st8["theta"], np.float32)[pd8["seeds"][sub8]]
V8 = np.asarray(st8["V"], float)[pd8["seeds"][sub8]]
_base8 = dict(_VARIANT_SETTINGS["affine_scalable_shear"], replay_dir=None)
S8_ARMS = {"M1 shear": sm.SMCSettings(seed=int(config.basic.seed), **_base8),
           "M1 no shear": sm.SMCSettings(seed=int(config.basic.seed), **dict(_base8, amplitude_shear=False)),
           "B0 no shear": sm.SMCSettings(seed=int(config.basic.seed),
                                         **dict(_base8, amplitude_shear=False, scalable_kind="b0")),
           # review 2026-11-18: g = 0 with the amplitude-rejection rule kept (identity coordinates, so its metric
           # equals the no-shear one); vs "M1 no shear" it isolates the wall handling (rejection vs reflection),
           # vs "M1 shear" the coupling through g. Its own target copy (same amplitude indices) and compiled caches.
           "M1 zero shear": sm.SMCSettings(seed=int(config.basic.seed), **_base8),
           "M1 adaptive shear": sm.SMCSettings(seed=int(config.basic.seed), **dict(_base8, shear_strength="per_pixel")),
           "M1 pooled shear": sm.SMCSettings(seed=int(config.basic.seed), **dict(_base8, shear_strength="pooled"))}
_n_amp8 = len(target["shear"]["idx"])
TARGET8 = {lab: target for lab in S8_ARMS}
TARGET8["M1 zero shear"] = dict(target, _compiled={},
                                shear=dict(target["shear"], g=lambda th: jnp.zeros(_n_amp8, th.dtype)))
S8_RUN = list(S8_ARMS)                            # arms to run (e.g. ["M1 zero shear"] after the first three)


def keys8(tag, j, n):
    base = jax.random.fold_in(jax.random.PRNGKey(808), tag * 100000 + j)
    return jax.vmap(lambda i: jax.random.fold_in(base, i))(jnp.arange(n))


def run8(label, s_):
    tgt = TARGET8[label]
    t0 = time.time()
    met, info = sm._stage_metric(tgt, s_, st8, pd8)
    kern = sm._kernel(tgt, s_, pd8["band"], False)
    r = np.random.default_rng([808, 1])                            # same pilot draws for every arm
    eps = r.uniform(0.0, st8["eps_max"], S8_CHAINS)
    L = r.integers(1, st8["L_max"] + 1, S8_CHAINS)
    out = sm._hmc_call(kern, keys8(0, 0, S8_CHAINS), th8, eps, L, b8, met, s_.batch_size)
    dist, pr = sm.pretune_update(eps, L, out[2], out[3], out[4], st8["L_max"], s_)
    ed = pk.energy_divergent(out)
    eps_s = sm.pilot_step_limit(eps, ed)
    if eps_s is not None:
        dist = sm.limit_step_distribution(dist, eps_s)
    dec = info.get("decoupling") or {}
    if info.get("shear_strength"):
        ss_ = info["shear_strength"]
        print(f"[S8] {label}: strength {ss_['kind']}, unresolved {ss_['unresolved']}, {ss_['seconds']:.1f} s; "
              + "; ".join(f"{f_['name']}: quantiles 0/5/25/50/75/95/100 "
                          f"{np.round(f_['quantiles_0_5_25_50_75_95_100'], 3).tolist()}, outside [0, 1] "
                          f"{f_['outside_0_1']}, neighbour |diff| 50/95/max {f_.get('neighbour_abs_diff_50_95_max')}"
                          for f_ in ss_["fields"]) + f"; split halves {ss_.get('split_half')}")
    print(f"[S8] {label}: kappa_ritz {dec.get('kappa_ritz')}; pilot energy div {int(ed.sum())}, boundary "
          f"{int(np.sum(out[11]))}; step limit {eps_s}; selected mean eps {float(dist['p'] @ dist['eps']):.3g}, "
          f"mean L {float(dist['p'] @ dist['L']):.1f}; setup {time.time() - t0:.0f} s")
    th, V = th8.copy(), V8.copy()
    ch_th, ch_V, ch_S = [th], [V], [sm._summaries(target, th)]
    acc, ediv, cap, bnd, coll, steps = [], [], [], [], [], []
    t0 = time.time()
    for j in tqdm(range(1, S8_SWEEPS), desc=f"[S8] {label}"):
        r = np.random.default_rng([808, 2, j])                    # same draw indices for every arm
        idx = r.choice(len(dist["p"]), size=S8_CHAINS, p=dist["p"])
        out = sm._hmc_call(kern, keys8(1, j, S8_CHAINS), th, dist["eps"][idx], dist["L"][idx], b8, met,
                           s_.batch_size)
        th, V = np.asarray(out[0], np.float32), np.asarray(out[1], float)
        e_, c_, b_ = pk.energy_divergent(out), np.asarray(out[10], bool), np.asarray(out[11], bool)
        acc.append(float(np.mean(out[5]))); ediv.append(e_.mean()); cap.append(c_.mean()); bnd.append(b_.mean())
        coll.append(float(np.mean(out[7]))); steps.append(float(np.mean(dist["L"][idx])))
        ch_th.append(th); ch_V.append(V); ch_S.append(sm._summaries(target, th))
    sec = time.time() - t0
    tv, det = sm._monitored_taus(target, s_, {"chain_theta": ch_th, "chain_V": ch_V, "chain_S": ch_S})
    tau = {"V": tv, **det}
    n_st = S8_CHAINS * len(ch_th)
    return {"sec": sec, "tau": tau, "ms": 1000 * sec / (S8_CHAINS * (len(ch_th) - 1)),
            "ess_s": {n: (n_st / (2 * t) / sec if t is not None and np.isfinite(t) and t > 0 else np.nan)
                      for n, t in tau.items()},
            "acc": np.mean(acc), "ediv": np.mean(ediv), "cap": np.mean(cap), "bnd": np.mean(bnd),
            "coll": np.mean(coll), "steps": np.mean(steps)}


_unknown8 = [lab for lab in S8_RUN if lab not in S8_ARMS]
assert not _unknown8, f"[S8] unknown arms {_unknown8}; defined: {list(S8_ARMS)}"
res8 = globals().get("res8", {}) if globals().get("res8_key") == (S8_CKPT, b8) else {}  # same stage only
res8_key = (S8_CKPT, b8)                          # results from another checkpoint / stage are dropped
for lab in S8_RUN:                                # one arm at a time: a finished arm is kept if a later one fails
    res8[lab] = run8(lab, S8_ARMS[lab])
print(f"\n[S8] beta {b8:.4g}, {S8_CHAINS} chains, {S8_SWEEPS} states each")
for lab, r in res8.items():
    print(f"{lab:12s}: {r['sec'] / 60:5.1f} min ({r['ms']:.1f} ms / transition), mean L {r['steps']:5.1f}, acceptance "
          f"{r['acc']:.2f}, energy div {r['ediv']:.1%}, cap {r['cap']:.1%}, boundary {r['bnd']:.1%}, "
          f"collisions {r['coll']:.1f}")
labs8 = list(res8)
print(f"{'function':22s} " + " ".join(f"{'tau ' + l:>16s}" for l in labs8) + "   "
      + " ".join(f"{'ESS/s ' + l:>18s}" for l in labs8))
for n in res8[labs8[0]]["tau"]:
    ts = [res8[l]["tau"].get(n) for l in labs8]
    print(f"{n:22s} " + " ".join(f"{(t if t is not None else np.nan):16.1f}" for t in ts) + "   "
          + " ".join(f"{res8[l]['ess_s'].get(n, np.nan):18.2f}" for l in labs8))
