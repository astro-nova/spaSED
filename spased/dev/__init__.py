"""Development code: samplers, moves and diagnostics that were built as
experiments and are not part of the production pipeline
(``todo/cleanup_review.md``; results in ``todo/history.md``).

Kept importable for the experiment cells (``scripts/cells``) and for
revisiting under the conditions recorded in the plan. The workflow
(:mod:`spased.fitting`, :mod:`spased.inference`) never imports from here,
except to read configurations saved before 2026-12-17
(:mod:`.regional.config`).

- :mod:`.nrpt_physical`, :mod:`.physical_kernel`, :mod:`.scalable_metric`:
  the development copies of NRPT with the physical kernel and its metric.
  The workflow's copies are :mod:`spased.inference.nrpt`,
  :mod:`spased.inference.physical_kernel` and
  :mod:`spased.inference.scalable_metric` (same sampling, records outside
  the checkpoint); experiments (e.g. todo/12_17_plan.md) change these first.
- :mod:`.regional`: the old six-stage pipeline's regional sampler and its
  stages 4-6, frozen on 2026-12-17 (replica-exchange driver ``jax_pt``,
  ``engine``, ``msm``, ``hierarchy``, ``production``).

- :mod:`.jax_pt_dev`: the replica-exchange driver with its development hooks
  (frozen copy of revision 2026-10-16a): transport swaps, CV restraints
  (umbrella windows), extra moves, MAMS, ``hmc_length="adapt"``, pooled
  metrics, preconditioner re-estimation, Gaussian references,
  shared-parameter slices, photometric shared coupling, per-lane HMC lengths,
  tempered transitions. Every experiment cell and the modules below use it.
- :mod:`.jax_st`: non-reversible simulated tempering (NRST), BAR helpers.
- :mod:`.jax_umbrella`: umbrella windows, MBAR, origin labels, CV selection.
- :mod:`.smc_mutation`: standalone waste-free SMC with adaptive HMC (Dau & Chopin
  2022 + Buchholz, Chopin & Jacob 2021; design ``todo/smc_standalone_design.md``),
  no replica-exchange driver; extensions (structured metric, slices) behind switches.
- :mod:`.physical_kernel`: reflective HMC in physical coordinates shared by the samplers
  (box reflections, affine metric from weighted samples, luminosity shear of the
  amplitudes; per-chain or shared metric and beta; design ``todo/physical_kernel.md``).
- :mod:`.scalable_metric`: the kernel's exactly invertible structured metric for large grids
  (collective completion, per-pixel blocks, CDF 5/3 lifting or the DCT benchmark, collective
  correction; design ``todo/physical_kernel.md`` § Scalable metric).
- :mod:`.jax_smc`: adaptive tempered SMC, prior-only NUTS draws
  (``sample_joint_prior``), summary-distance region classifier.
- :mod:`.jax_batched`: lockstep batched NUTS at fixed temperatures.
- :mod:`.jax_transport`: ridge-transport moves for single-chain NUTS.
- :mod:`.jax_pt_transport`: transport-assisted replica swaps.
- :mod:`.jax_compensated`: compensated collective moves (maps A/B).
- :mod:`.jax_chees`: ChEES adaptive HMC (never worked reliably).
- :mod:`.utils.native_resampling`: native-scale observations from images resampled onto a finer
  common grid (native-grid phase and correlated-noise sigma factor measured from the noise).
  Not re-exported; import ``spased.dev.utils.native_resampling``.
"""

from .jax_chees import run_jax_chees
from .jax_smc import (run_tempered_smc, tempered_smc, sample_joint_prior,
                      make_region_classifier, load_smc_checkpoint)
from .jax_batched import run_batched_nuts, compare_starts, global_sampler_preflight
from .jax_transport import (find_degeneracies, build_ridges, make_transport_moves,
                            region_occupancy, heat_capacity, transport_move_costs)
from .jax_pt_transport import (fit_pt_transport, fit_scene_pt_transport,
                               evaluate_pt_transport, build_scene_curvature_transport,
                               select_transport_strength)
from .jax_st import (st_start_from_pt, simulated_tempering, run_simulated_tempering,
                     bar_log_ratio, ratio_ess, st_report, compare_tempering)
from .jax_umbrella import (origin_labels, select_cv, quench_direction, umbrella_start,
                           mbar, overlap_matrix, window_check, adjust_kappa,
                           umbrella_analysis, analyze_umbrella_run)
from .jax_pt_dev import reestimate_preconditioners, tempered_transition_log_ratio

__all__ = ["run_jax_chees",
           "run_tempered_smc", "tempered_smc", "sample_joint_prior",
           "make_region_classifier", "load_smc_checkpoint",
           "run_batched_nuts", "compare_starts", "global_sampler_preflight",
           "find_degeneracies", "build_ridges", "make_transport_moves",
           "region_occupancy", "heat_capacity", "transport_move_costs",
           "fit_pt_transport", "fit_scene_pt_transport", "evaluate_pt_transport",
           "build_scene_curvature_transport", "select_transport_strength",
           "st_start_from_pt", "simulated_tempering", "run_simulated_tempering",
           "bar_log_ratio", "ratio_ess", "st_report", "compare_tempering",
           "origin_labels", "select_cv", "quench_direction", "umbrella_start",
           "mbar", "overlap_matrix", "window_check", "adjust_kappa",
           "umbrella_analysis", "analyze_umbrella_run",
           "reestimate_preconditioners", "tempered_transition_log_ratio"]
