"""Fitting: the workflow from images to posterior maps.

::

    from spased.fitting import (FitConfig, ScienceConfig, InferenceConfig, ExecutionConfig,
                                prepare_model, fit_integrated, initialize_model, warmup, fit)

    config     = FitConfig(science=ScienceConfig(...), execution=ExecutionConfig(workdir="my_fit"))
    prepared   = prepare_model(obs_set, model=model, emulator="build", config=config)
    integrated = fit_integrated(prepared)
    initial    = initialize_model(prepared, integrated)
    adapted    = warmup(initial)          # inspect: adapted.report()
    posterior  = fit(adapted)             # posterior.report(); posterior.export()

- Configuration (:mod:`.config`): :class:`ScienceConfig` (what is fitted and reported), :class:`InferenceConfig`
  (every numerical choice, from the packaged ``inference.default.yaml``; the sampler is ``sampler.method``),
  :class:`ExecutionConfig` (work directory, time, cadence, memory: never part of a result's identity),
  :class:`FitConfig` (the three).
- Stages (:mod:`.stages`): :func:`prepare_model` (1), :func:`fit_integrated` (2), :func:`initialize_model` (3),
  :func:`warmup` (4), :func:`fit` (5); optional :func:`optimize_model`; :func:`load_result`.
- Results (:mod:`.results`): :class:`ModelResult`, :class:`IntegratedResult`, :class:`InitializationResult`,
  :class:`OptimizationResult`, :class:`WarmupResult`, :class:`FitResult`; :func:`compare_runs` for independent
  runs; per-quantity assessments (:mod:`.assessment`); :func:`prior_posterior_distance` for KS tables and maps.
- Physical quantities (:mod:`.quantities`): :class:`Quantity` and the built-ins, shared by the sampler's records and
  the reports.

Underneath: the samplers and their machinery are in :mod:`spased.inference` (NRPT with the physical kernel,
records, autocorrelation times, the backend interface); :mod:`.integrated` (one-zone fit, lifting, refinement),
:mod:`.storage` (HDF5 helpers), :mod:`.prior_draws` (exact prior draws), :mod:`.diagnostics`.

Local fitting (:mod:`.jax_sampling`): optimization, preconditioner estimators and single-chain NUTS, for
initialization and diagnostics. The old six-stage regional pipeline is frozen in :mod:`spased.dev.regional`;
experimental samplers and moves live in :mod:`spased.dev`.
"""

from .jax_sampling import (run_jax_nuts, run_jax_optimize, run_multistart_optimize, make_map_starts,
                           estimate_coarse_correction, make_slice_patterns, prepare_sampling,
                           estimate_gn_block_diag_imm_fast, estimate_shared_block, assess_inverse_mass_matrix)
from .prior_draws import draw_exact_prior
from .information import ks_distance, prior_posterior_distance
from .diagnostics import (profile_forward_model, diagnose_posterior, compare_chains, split_rhat, summary_matrix)
from .config import ScienceConfig, InferenceConfig, ExecutionConfig, FitConfig
from .quantities import (Quantity, stellar_mass_formed, mass_weighted_mean, pixel_mean, shared_parameter,
                         recent_sfr, mass_weighted_age, light_weighted_age, delayed_tau_sfr,
                         delayed_tau_mass_weighted_age, log_luminosity_sum)
from .results import (Result, ModelResult, IntegratedResult, InitializationResult, OptimizationResult,
                      WarmupResult, FitResult, load_result, compare_runs)
from .stages import prepare_model, fit_integrated, initialize_model, optimize_model, warmup, fit

__all__ = [# the workflow
           "ScienceConfig", "InferenceConfig", "ExecutionConfig", "FitConfig",
           "prepare_model", "fit_integrated", "initialize_model", "optimize_model", "warmup", "fit",
           "load_result", "compare_runs",
           "Result", "ModelResult", "IntegratedResult", "InitializationResult", "OptimizationResult",
           "WarmupResult", "FitResult",
           "Quantity", "stellar_mass_formed", "mass_weighted_mean", "pixel_mean", "shared_parameter",
           "recent_sfr", "mass_weighted_age", "light_weighted_age", "delayed_tau_sfr",
           "delayed_tau_mass_weighted_age", "log_luminosity_sum",
           # exact prior draws and marginal distances
           "draw_exact_prior", "ks_distance", "prior_posterior_distance",
           # local fitting
           "run_jax_nuts", "run_jax_optimize", "run_multistart_optimize", "make_map_starts",
           "estimate_coarse_correction", "assess_inverse_mass_matrix", "make_slice_patterns", "prepare_sampling",
           "estimate_gn_block_diag_imm_fast", "estimate_shared_block",
           # diagnostics
           "profile_forward_model", "diagnose_posterior", "compare_chains", "split_rhat", "summary_matrix"]
