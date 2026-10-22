"""Fitting: the six-stage pipeline and the sampler underneath it.

The pipeline (import everything from here)::

    from spased.fitting import (BasicConfig, SamplingConfig, PipelineConfig,
                                prepare_model, fit_integrated, initialize_model,
                                warmup, explore, sample)

- Configuration: :class:`BasicConfig` (notebook choices),
  :class:`SamplingConfig` (every numerical choice, from the packaged
  ``sampling.default.yaml``), :class:`PipelineConfig` (both).
- Stages: :func:`prepare_model` (1), :func:`fit_integrated` (2),
  :func:`initialize_model` (3), :func:`warmup` (4), :func:`explore` (5),
  :func:`sample` (6); optional :func:`optimize_model`; :func:`load_result`.
- Results: :class:`Result` and its subclasses :class:`ModelResult`,
  :class:`IntegratedResult`, :class:`InitializationResult`,
  :class:`OptimizationResult`, :class:`WarmupResult`,
  :class:`ExplorationResult`, :class:`FitResult`.
- Physical quantities for reports: :class:`Quantity` and the built-ins in
  :mod:`.quantities`.

Underneath (for development and diagnostics):

- :mod:`.engine` (stages 4-6), :mod:`.integrated`, :mod:`.msm`,
  :mod:`.hierarchy`, :mod:`.storage` (every sampling step, HDF5).
- :func:`run_production_ladder` / :data:`PRODUCTION_SETTINGS`
  (:mod:`.production`): adaptive non-reversible replica exchange in the
  measured baseline configuration, with a run manifest.
- :func:`build_tempered_preconditioners`, :func:`run_replica_exchange`,
  :func:`replica_exchange` (:mod:`.jax_pt`): the driver and its target.
- :func:`draw_exact_prior` (:mod:`.prior_draws`): the ladder's reference.
- Reports of sampler runs: :func:`pt_report`, :func:`compare_pt_runs`,
  :func:`sampler_manifest`; cost: :func:`pt_feasibility`,
  :func:`project_pt_cost`; emulator validation: :func:`pt_emulator_check`.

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
from .config import BasicConfig, SamplingConfig, PipelineConfig
from .quantities import (Quantity, stellar_mass_formed, mass_weighted_mean, shared_parameter,
                         delayed_tau_sfr, delayed_tau_mass_weighted_age, log_luminosity_sum)
from .results import (Result, ModelResult, IntegratedResult, InitializationResult,
                      OptimizationResult, WarmupResult, ExplorationResult, FitResult,
                      load_result)
from .stages import (prepare_model, fit_integrated, initialize_model, warmup, explore, sample,
                     optimize_model)

__all__ = [# the pipeline
           "BasicConfig", "SamplingConfig", "PipelineConfig",
           "prepare_model", "fit_integrated", "initialize_model", "warmup", "explore",
           "sample", "optimize_model", "load_result",
           "Result", "ModelResult", "IntegratedResult", "InitializationResult",
           "OptimizationResult", "WarmupResult", "ExplorationResult", "FitResult",
           "Quantity", "stellar_mass_formed", "mass_weighted_mean", "shared_parameter",
           "delayed_tau_sfr", "delayed_tau_mass_weighted_age", "log_luminosity_sum",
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
