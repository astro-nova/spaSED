"""Development code: samplers, moves and diagnostics that were built as
experiments and are not part of the production pipeline
(``todo/cleanup_review.md``; results in ``todo/history.md``).

Kept importable for the experiment cells and for revisiting under the
conditions recorded in the plan. Nothing in :mod:`spased.fitting`'s
production path imports these modules except through the driver's
development hooks (``transport=``, ``bias=``, ``extra_move=``).

- :mod:`.jax_st`: non-reversible simulated tempering (NRST), BAR helpers.
- :mod:`.jax_umbrella`: umbrella windows, MBAR, origin labels, CV selection.
- :mod:`.jax_smc`: adaptive tempered SMC, prior-only NUTS draws
  (``sample_joint_prior``), summary-distance region classifier.
- :mod:`.jax_batched`: lockstep batched NUTS at fixed temperatures.
- :mod:`.jax_transport`: ridge-transport moves for single-chain NUTS.
- :mod:`.jax_pt_transport`: transport-assisted replica swaps.
- :mod:`.jax_compensated`: compensated collective moves (maps A/B).
- :mod:`.jax_chees`: ChEES adaptive HMC (never worked reliably).

Development functions still living in core modules are re-exported here:
``reestimate_preconditioners`` (per-band preconditioner re-estimation) and
``tempered_transition_log_ratio`` (tempered transitions).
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
from ..fitting.jax_pt import reestimate_preconditioners, tempered_transition_log_ratio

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
