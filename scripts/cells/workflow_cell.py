# === W: the fitting workflow on the notebook scene (TAG), 2026-12-17 (design todo/pipeline_redesign.md) ===
# The five stages of spased.fitting with NRPT (spased.inference.nrpt, the copy of the dev driver: same chain) behind
# warmup / fit. Needs the notebook setup (notebook_setup_pipeline_cell.py: `obs` ObservationSet, `model` with its
# spectral components, spatial priors and emulator), dynesty, h5py, pyyaml. One notebook cell per "# %%" block; every
# stage is resumable (rerun a cell to continue it; a finished one is read back). GPU for stages 1-5 (stage 2 CPU).
# Stage 1-3 results saved by the six-stage pipeline in the same WORKDIR are reused (their configuration is converted;
# the stage fingerprints are unchanged). One GPU job at a time.
from spased.fitting import (FitConfig, ScienceConfig, InferenceConfig, ExecutionConfig, prepare_model,
                            fit_integrated, initialize_model, warmup, fit, compare_runs, load_result)

WORKDIR = f"stages_{TAG}"
science = ScienceConfig(integrated_error_floor=0.02,
                        report_quantities=None,           # None: the supported defaults (definitions printed once)
                        report_fields=["logmass", "dust2", "logzsol"])
inference = InferenceConfig.load_default(seed=0)          # or InferenceConfig.load("inference.yaml")
# Memory settings are measured per image (scripts/archive/cells/scalable_metric_tng_probe_cell.py), never copied from another image:
# e.g. InferenceConfig.from_dict({"sampler": {"nrpt": {"patch": 3, "rungs_per_band": 3}}}, seed=0)
execution = ExecutionConfig(workdir=WORKDIR, max_call_minutes=180, max_total_hours=12,
                            snapshot_every=128)           # all-rung snapshots every 128 production sweeps (storage)
config = FitConfig(science=science, inference=inference, execution=execution)

# %% [1] model and data (emulator: the notebook's own file, or "build")
prepared = prepare_model(obs, model=model, emulator=EMULATOR_PATH, config=config)
prepared.report()                     # model at a glance, bands, emulator accuracy, sampler reference

# %% [2] integrated SED
integrated = fit_integrated(prepared, source="fit")
integrated.report()

# %% [3] initialization (best integrated sample + amplitude refinement; refine="joint" also fits shared parameters)
initial = initialize_model(prepared, integrated)
initial.report()

# %% [4] warmup: the sampler adapts and freezes; read the report before production (bring the cost line to the user
# before a long [5])
adapted = warmup(initial)             # rerun the cell to continue a stopped warmup
adapted.report()

# %% [5] production and what it supports, quantity by quantity
posterior = fit(adapted)              # rerun to continue; fit(adapted, n_production=4096) extends a finished fit
posterior.report()

# %% [5b] a second run from another start (or the same start with another seed) and the comparison (never pooled)
# adapted2 = warmup(initial, start=0, run="second", config=FitConfig(science, InferenceConfig.load_default(seed=1),
#                                                                     execution))
# posterior2 = fit(adapted2)
# compare_runs([posterior, posterior2])

# %% [R] after a restart of the kernel: read the results back
# prepared = load_result(WORKDIR, 1); adapted = load_result(WORKDIR, 4); posterior = load_result(WORKDIR, 5)
