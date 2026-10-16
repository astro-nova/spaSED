"""Fitting: the production scene sampler and its building blocks.

Production path (scene models):

- :func:`run_scene_pipeline` (:mod:`.pipeline`): the resumable five-stage
  pipeline (initialization, exploration, discovery and frozen regions,
  region weights and samples, combination); building blocks in
  :mod:`.integrated`, :mod:`.msm` and :mod:`.hierarchy`.
- :func:`run_production_ladder` / :data:`PRODUCTION_SETTINGS`
  (:mod:`.production`): adaptive non-reversible replica exchange in the
  measured baseline configuration, with a run manifest.
- :func:`build_tempered_preconditioners`, :func:`run_replica_exchange`,
  :func:`replica_exchange` (:mod:`.jax_pt`): the driver and its target.
- :func:`draw_exact_prior` (:mod:`.prior_draws`): the ladder's reference.
- Hierarchical stages: :func:`fixed_temperature_start` (fixed-beta lanes from
  stored states), :func:`region_constraint` (frozen regions).
- Reports: :func:`pt_report`, :func:`compare_pt_runs`, :func:`sampler_manifest`,
  cost: :func:`pt_feasibility`, :func:`project_pt_cost`; emulator validation:
  :func:`pt_emulator_check`.

Local fitting (:mod:`.jax_sampling`): optimization, preconditioner
estimators and single-chain NUTS, used for initialization and diagnostics.

Experimental samplers and moves live in :mod:`spased.dev`.
"""

from .jax_sampling import (run_jax_nuts, run_jax_optimize,
                           run_multistart_optimize, make_map_starts,
                           estimate_coarse_correction,
                           make_slice_patterns, prepare_sampling,
                           estimate_gn_block_diag_imm_fast,
                           estimate_shared_block,
                           assess_inverse_mass_matrix)
from .prior_draws import draw_exact_prior
from .jax_pt import (replica_exchange, run_replica_exchange,
                     build_tempered_preconditioners,
                     fixed_temperature_start, region_constraint,
                     pt_feasibility, project_pt_cost, pt_report, compare_pt_runs,
                     pt_emulator_check, clear_kernel_cache,
                     DRIVER_REVISION)
from .production import (PRODUCTION_SETTINGS, run_production_ladder, production_feasibility,
                         sampler_manifest)
from .diagnostics import (profile_forward_model, diagnose_posterior,
                          compare_chains, split_rhat, summary_matrix)
from .pipeline import PIPELINE_SETTINGS, run_scene_pipeline, load_pipeline_result

__all__ = [# the pipeline
           "PIPELINE_SETTINGS", "run_scene_pipeline", "load_pipeline_result",
           # production scene sampler
           "PRODUCTION_SETTINGS", "run_production_ladder", "production_feasibility",
           "sampler_manifest",
           "replica_exchange", "run_replica_exchange", "build_tempered_preconditioners",
           "draw_exact_prior", "fixed_temperature_start", "region_constraint",
           "pt_feasibility", "project_pt_cost", "pt_report", "compare_pt_runs",
           "pt_emulator_check", "clear_kernel_cache", "DRIVER_REVISION",
           # local fitting
           "run_jax_nuts", "run_jax_optimize",
           "run_multistart_optimize", "make_map_starts",
           "estimate_coarse_correction", "assess_inverse_mass_matrix",
           "make_slice_patterns", "prepare_sampling",
           "estimate_gn_block_diag_imm_fast", "estimate_shared_block",
           # diagnostics
           "profile_forward_model", "diagnose_posterior",
           "compare_chains", "split_rhat", "summary_matrix"]
