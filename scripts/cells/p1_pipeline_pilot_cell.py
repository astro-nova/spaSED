# === P1 (AGN host first, then the TNG galaxy; GPU, resumable): the global-sampling pipeline pilot ===
# Spec: todo/cleanup_review.md, C4-C6 (spased.fitting.run_scene_pipeline, v1 proof of concept). No benchmark files:
# the pipeline starts from the images, the model and the priors in the notebook setup; the known configurations
# (L/M/H, TNG's origin populations) may only evaluate the result afterwards.
# MODE "feasibility" (run first; minutes to ~1 h): stage 1 (integrated nested sampling -> seeds -> lifted resolved
#   states; without dynesty: the configured state with fitted amplitudes), then a short ladder screen from the
#   reference (production_feasibility, the production configuration, the lifted seeds as cold starts): Lambda, the
#   replica count, s/sweep and the projected exploration hours. The discovery / estimation costs are projected from
#   the same s/sweep per replica. Bring the numbers to the user before MODE "run" (cost rule).
# MODE "run": run_scene_pipeline with BUDGET_MIN per call; rerun to resume (state and every checkpoint in WORKDIR).
#   The screen's preconditioners are reused (saved in WORKDIR). Prints the stage reached; at the end the region
#   weights (or an explicit incomplete result) and the manifest.
# Needs the notebook setup (TAG, obs_list, model with its emulator, sm, spatial_priors); dynesty for stage 1's
# integrated fit (pip install dynesty).
import os, pickle, time, numpy as np
from spased.fitting import run_scene_pipeline, production_feasibility, PIPELINE_SETTINGS

MODE = "feasibility"                     # "feasibility" first, then "run" (user decides after the projection)
WORKDIR = f"pipeline_{TAG}"
BUDGET_MIN = 120                         # per "run" call
SETTINGS = {}                            # overrides of PIPELINE_SETTINGS (POC defaults); fixed at the first call
LADDER = {"batch_size": 16}
FEAS_ROUNDS, FEAS_MAX_REPLICAS = (8, 16, 32), 64
PC_FILE = os.path.join(WORKDIR, "preconditioners.pkl")
assert getattr(model, "emulator", None) is not None, "set model.emulator first"
os.makedirs(WORKDIR, exist_ok=True)

if MODE == "feasibility":
    t0 = time.time()
    run_scene_pipeline(obs_list, model, sm, spatial_priors, workdir=WORKDIR, settings=SETTINGS,
                       ladder_kwargs=LADDER, stop_after="init")
    with open(os.path.join(WORKDIR, "pipeline_state.pkl"), "rb") as f:
        st = pickle.load(f)
    init = st["init"]
    info = init["info"]
    print(f"stage 1 ({(time.time() - t0) / 60:.1f} min): {len(init['seeds'])} seeds, resolved log posterior "
          f"{np.round(init['log_posterior'], 1).tolist()}"
          + (f"; integrated skipped: {info['integrated_skipped']}" if "integrated_skipped" in info else
             f"; {info.get('n_draws')} integrated draws, {info['nested']['ncall']} calls"))
    model.set_parameters(init["theta_ref"])
    t1 = time.time()
    feas, proj = production_feasibility(obs_list, model, sm, spatial_priors, init_theta=init["seeds"],
                                        rounds=FEAS_ROUNDS, max_replicas=FEAS_MAX_REPLICAS,
                                        num_sweeps=0, **LADDER)
    with open(PC_FILE, "wb") as f:
        pickle.dump(feas["preconditioners"], f)
    print(f"ladder screen: {(time.time() - t1) / 60:.1f} min")
    if proj is not None:
        S_ = dict(PIPELINE_SETTINGS, **SETTINGS)
        N, sps = proj["n_replicas"], proj["sec_per_sweep"]
        per_rep = sps / max(N, 1)
        n_rungs = len(S_["disc_fractions"]) + 1
        h_explore = proj["hours_warmup"] + S_["n_explore"] * sps / 3600 + proj["hours_compile"]
        h_disc = S_["n_disc"] * n_rungs * S_["n_disc_lanes"] * per_rep / 3600
        h_anchor = (S_["min_settle"] + S_["n_prod"]) * S_["n_anchor_lanes"] * per_rep / 3600
        h_ladder = (S_["min_settle"] + S_["n_prod"]) * 2 * (N / 2) * per_rep / 3600
        print(f"projection: Lambda {proj['Lambda'][-1]:.1f}, {N} replicas, {sps:.2f} s/sweep; exploration "
              f"{h_explore:.1f} h (warmup {proj['hours_warmup']:.1f} + {S_['n_explore']} sweeps); discovery "
              f"{h_disc:.1f} h; per split (minimum settling): anchor {h_anchor:.1f} h + two half-ladders per child "
              f"~{2 * h_ladder:.1f} h; caps x{S_['max_settle'] / S_['min_settle']:.0f} on the settling part")
    print("feasibility done: bring the projection to the user before MODE = 'run'")
else:
    lk = dict(LADDER)
    if os.path.exists(PC_FILE):
        with open(PC_FILE, "rb") as f:
            lk["preconditioners"] = pickle.load(f)
    res = run_scene_pipeline(obs_list, model, sm, spatial_priors, workdir=WORKDIR, settings=SETTINGS,
                             ladder_kwargs=lk, time_budget=60 * BUDGET_MIN)
    if res["status"] == "stopped":
        print(f"stopped in stage {res['stage']}: rerun to continue")
    else:
        print(f"pipeline done: complete {res.get('complete')}")
        if res.get("complete"):
            for l in res["leaves"]:
                print(f"   leaf {l}: weight {res['weights'][l]:.3g} (16/50/84 {np.round(res['weight_quantiles'][l], 3).tolist()}),"
                      f" {int(np.sum(res['sample_leaf'] == l))} cold samples")
        else:
            print(f"   INCOMPLETE: {res.get('unresolved_reasons') or res.get('reason')}")
        man = res.get("manifest", {})
        print(f"   manifest: {man.get('ladder')}; partition {man.get('partition')}")
