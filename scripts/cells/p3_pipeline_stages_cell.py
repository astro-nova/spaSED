# === P3: the six-stage pipeline on the notebook scene (TAG) ===
# Replaces P1/P2 (scripts/cells/archive/, the removed run_scene_pipeline). Needs the notebook setup cell
# (notebook_setup_cell.py: obs_list, sm, params, grid, spatial_priors, model with its emulator) and dynesty, h5py,
# pyyaml. One notebook cell per "# %%" block. Every stage call is resumable: rerun a cell to continue it (a stopped
# stage continues; a finished one is read back). Old pipeline_{TAG}/ directories (P1/P2 format) cannot be resumed:
# use a new WORKDIR.
# 2026-12-17: the six-stage pipeline is frozen in spased.dev.regional (this cell keeps old workdirs usable); new
# fits: workflow_cell.py (spased.fitting: prepare_model ... warmup, fit).
from spased.dev.regional.config import BasicConfig, SamplingConfig, PipelineConfig
from spased.dev.regional.stages import (prepare_model, fit_integrated, initialize_model, warmup, explore,
                                        sample)

WORKDIR = f"stages_{TAG}"
basic = BasicConfig(workdir=WORKDIR, integrated_error_floor=0.02, refine_amplitudes=True,
                    max_call_minutes=180, max_total_hours=10, seed=0,
                    report_fields=["logmass", "dust2", "logzsol"])
sampling = SamplingConfig.load_default()          # or SamplingConfig.load("sampling.yaml")
config = PipelineConfig(basic=basic, sampling=sampling)

# %% [1] model and data (emulator: the notebook's own, saved to a file first)
import pickle
with open(f"emu_{TAG}_for_stages.pkl", "wb") as f:
    pickle.dump(model.emulator, f)
prepared = prepare_model(obs_list, model=model, workdir=WORKDIR, emulator=f"emu_{TAG}_for_stages.pkl",
                         config=config)
prepared.report()

# %% [2] integrated SED
integrated = fit_integrated(prepared, source="fit")
integrated.report()

# %% [3] initialization (one maximum-likelihood dynesty sample + amplitude refinement)
initial = initialize_model(prepared, integrated)
initial.report()

# %% [4] warmup and cost (bring the projected hours to the user before [5])
adapted = warmup(initial)
adapted.report()

# %% [5] exploration
discovery = explore(adapted)
discovery.report()

# %% [6] sampling and results
fit = sample(discovery)
fit.report()
