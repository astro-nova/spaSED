# Notebook cells: status and navigation

Updated **2026-10-15**. The [plan](../../todo/new_plan.md) decides what to run;
[history](../../todo/history.md) holds the results. These files are notebook cells, not
standalone programs. They use the notebook's `TAG` (`agn` or `tng`), `obs_list`, `model`,
`sm`, `spatial_priors` and saved artifacts in its working directory (e.g.
`pt_pilot_{TAG}.pkl`, `emu_{TAG}.pkl`). A cell's existence or runtime estimate is not a
request to rerun it; scripts stay in place for reproducibility. K1 uses `c3*` filenames.

## Workstream G (inherited geometry, AGN host, β = 1)

| Cell | Status / how to run | Inputs → output |
|---|---|---|
| [g1pb_metric_followup_cell.py](g1pb_metric_followup_cell.py) — G1′b | Completed 2026-10-15 (measurement credible; bulk z-variance ≈ 1.9; two ~100-sweep slow modes; logzsol level = L/M/H axis). CPU-light, no sampling or likelihood; needs `model` with the pilot's emulator, `obs_list`, `sm`, `spatial_priors` (band transforms only); minutes. | `pt_pilot_agn.pkl`, `g0_agn_diag.pkl`, `u4_agn_plan.pkl`, `a3b_agn.pkl`, `a3b_agn_states_cold_real.npy`, `c2_agn_roundtrip.pkl`, `c2c_agn_relax.pkl` → `g1pb_agn_followup.pkl` |
| [g1p_metric_scale_cell.py](g1p_metric_scale_cell.py) — G0b + G1′ | Completed 2026-10-15. Same requirements as G1′b. Its θ-space R columns (R_emp, R_series) are invalid for bounded quantities; use R_lin. | `g0_agn_diag.pkl`, `pt_pilot_agn.pkl`, `c2_agn_roundtrip.pkl`, `c2c_agn_relax.pkl`, `a3b_agn_states_cold_real.npy` → `g1p_agn_scale.pkl` |
| [g0_record_diagnostic_cell.py](g0_record_diagnostic_cell.py) — G0 | Completed 2026-10-15. CPU, < 1 min; `ENDPOINT_SPLIT=True` (not run) needs the model. Its "4 s_w²/(MSD(K)/K)" and "crossing" columns are window artifacts (header note). | `u4_agn_plan.pkl`, `a3b_agn.pkl`, `c2_agn_roundtrip.pkl`, `c2c_agn_relax.pkl` → `g0_agn_diag.pkl` |
| [g2a_pooled_metric_cell.py](g2a_pooled_metric_cell.py) — G2a | **Next; written, not run.** Run the unit tests below first. Then `DRY_RUN=True` (setup and chain counts only), then `DRY_RUN=False`: GPU fixed-β warmup of the training chains with `metric_pool=True`, `metric_rank=128`, `metric_window=64` (~30–45 min, `BUDGET_MIN` per call, rerun to resume), then CPU verification on the held-out evaluation chains. Needs `model` with the pilot's emulator, `obs_list`, `sm`, `spatial_priors`. | `pt_pilot_agn.pkl`, `g0_agn_diag.pkl`, `u4_agn_plan.pkl`, `a3b_agn.pkl`, `a3b_agn_states_cold_real.npy`, `c2_agn_roundtrip.pkl`, `c2c_agn_relax.pkl` → checkpoint `g2a_agn_warm.pkl` (the new metric), `g2a_agn_metric.pkl` |
| G2b arm 1 vs arm 2 | Proposed; no cell; only after G2a passes. | Arm 2 from `g2a_agn_warm.pkl`; held-out L/M/M′ starts |

**G2a unit tests (server; driver revision 2026-10-15a).** New and directly affected:
`python -m pytest tests/test_replica_exchange.py -k "pooled or larger_metric_rank or fit_metric or metric_maps or fixed_temperature" tests/test_slice_moves.py`.
Every local kernel's output tuple gained the slice count, so then the rest of the sampler suite:
`python -m pytest tests/test_replica_exchange.py tests/test_simulated_tempering.py tests/test_umbrella.py`
(covers posterior preservation across metric modes, exact resume and the scene smoke tests).

What the existing records hold: C2c's checkpoint keeps per-lane acceptance, divergences,
leapfrog counts, `kernel_change`/`local_change`, V and summaries every sweep, and states at
sweep 0 and the end. A3b keeps acceptance, V, summaries, seconds and final step sizes, with
states every 25 sweeps, but no divergences, leapfrog counts or re-adapted metric. The pilot's
`rounds[i]["trace"]` keeps per-sweep warmup acceptance and step sizes.

## Pending feature-coordinate tests (no cells yet)

[FC1–FC4 design and agent handoff](../../todo/feature_chart_tests.md): conditional on
G2a/G2b leaving start dependence unresolved. First develop the bounded CPU comparison of
observed monotonicity margins, a candidate uniform bound and retained compensation;
solver/density code, timing and sampling require the subsequent gates. No run is queued.

## Paused workstream: K1

| Cell | Status | Purpose / result |
|---|---|---|
| [c3a_m_residual_direction_cell.py](c3a_m_residual_direction_cell.py) | Completed CPU diagnostic; direction provisional | Whole-chain and time holdouts on A3b M versus C2c M-labelled arrivals. At T = 494, vector agreement 0.94; τ rule unresolved. User permitted provisional use for K1b. No extension queued. |
| [c3b_learned_slice_screen_cell.py](c3b_learned_slice_screen_cell.py) | **Screened out, both runs complete** | Physical θ lines pinched by prior bounds; u lines achieve only about 4–7% of the HMC MSD yardstick at comparable time. Raw and patch-smoothed variants fail. No baseline-plus-slice comparison queued. Run 3 (metric-mapped direction) paused for G, not built. |

K1a inputs: `u4_agn_plan.pkl`, `a3b_agn.pkl`, `c2_agn_roundtrip.pkl`,
`c2c_agn_relax.pkl`. K1b also needs the scene/model objects, `pt_pilot_agn.pkl` and
`a3b_agn_states_cold_real.npy`; output is `c3b_agn_slice_screen.pkl`.
The supplied results may exist in the notebook environment without being present
in this repository checkout. Do not recreate expensive upstream runs just to
populate this directory.

## Reusable setup and analysis tools

| Cell | Runs on | Use |
|---|---|---|
| [setup_native_obs.py](setup_native_obs.py) | CPU | Adopted R0b native-scale AGN observation setup and uncertainty factors. |
| [pilot_report_cell.py](pilot_report_cell.py) | CPU | Saved NRPT pilot: tours, ideal-swap comparison, origin memory and cold ESS. |
| [u_lane_cost_cell.py](u_lane_cost_cell.py) | CPU | Locate slow lanes, leapfrog counts and step sizes in a restrained run. |
| [u_chain_trace_cell.py](u_chain_trace_cell.py) | CPU | Inspect drifting/mismatched summary traces, acceptance and trends. |

## Completed AGN diagnosis and intervention screens

| Cell / ID | Outcome | What it establishes |
|---|---|---|
| [a3a_bottleneck_dwell_cell.py](a3a_bottleneck_dwell_cell.py) — A3a/P1 | Diagnostic complete | Memory bands and short passage dwell relative to relaxation; includes feedback placement diagnostic. |
| [a3d_order_parameter_cell.py](a3d_order_parameter_cell.py) — A3d | Diagnostic complete | Coexisting-looking components on the poorly mixed path; not equilibrium weights or proof of a first-order transition. |
| [a3e_scale_move_screen_cell.py](a3e_scale_move_screen_cell.py) — A3e | Stand-alone scale move screened out | Insufficient reach at tested settings. |
| [a3b_relaxation_cell.py](a3b_relaxation_cell.py) — A3b/M9 | Complete; no hot-arm gain | +S/B/Bb hot comparison had little power. Cold real/mock runs show persistent configuration differences; they briefly re-adapted metric/step/integration time (16 sweeps) on the pilot's band, which G0 must account for. `ANALYZE_ONLY=True` reuses records. |
| [a3b_trace_cell.py](a3b_trace_cell.py) | Complete analysis | Physical cold-chain gaps and early changes; reference data for later tests. |
| [a3f_quench_direction_cell.py](a3f_quench_direction_cell.py) — A3f | Complete diagnostic on both images | Finds AGN cold collective separation; TNG U2 negative control. Hot extrapolation and projected labels have limits. |
| [u1_hbeta_check_cell.py](u1_hbeta_check_cell.py) | Complete | Core narrow-line/continuum trade-off, not merely a narrow/broad line split; uses CPU JAX. |
| [u3_second_direction_cell.py](u3_second_direction_cell.py) | Complete | Residual mass/dust separation after excluding U3's first coordinate. |
| [u4_path_pull_cell.py](u4_path_pull_cell.py) — U4 | Complete through 900 sweeps | Two-coordinate pulls move positions; M retains a shared remainder, H relaxes more. No full umbrella sampler adopted. |
| [c1_ncmc_screen_cell.py](c1_ncmc_screen_cell.py) — C1 | Both coordinate versions screened out | Translation plus relaxation under unchanged cold target gives no accepted crossing for K ≤ 50. Steered NCMC remains untested. |
| [c2_biased_roundtrip_cell.py](c2_biased_roundtrip_cell.py) — C2 | Complete, two repetitions | Free/biased forced trips change coarse labels; bias steers destination. Not exact sampling or weights. Actual cost was about 65 min total. |
| [c2b_roundtrip_work_cell.py](c2b_roundtrip_work_cell.py) — C2b | Complete CPU diagnostic | Work magnitude and temperature hysteresis; not exact acceptance for the adaptive/asymmetric construction. |
| [c2c_endpoint_relax_cell.py](c2c_endpoint_relax_cell.py) — C2c | Complete through 600 sweeps | Arrival populations retain residual differences, especially M. K1a uses these records; G0 reads its per-sweep traces. Ran with the pilot's frozen band and adaptation. No rerun/extension is queued. |

## Completed umbrella scans and TNG pool

| Cell | Completed uses / status |
|---|---|
| [u_umbrella_scan_cell.py](u_umbrella_scan_cell.py) | U1 (`TAG=agn`, front): fails within-window agreement. U2 (`TAG=tng`, cold): inconclusive, no detected hysteresis. U3 (`SCAN=U3`, AGN cold): stopped after settle; one coordinate insufficient. `STAGE=analyze` reads saved runs. Other stages generate new work and are not queued. |
| [u_pool_cell.py](u_pool_cell.py) | U2's TNG dispersed-start pool; GPU setup/relaxation helper, not a fresh task. |

## NRST on the prior path: completed, not adopted

| Cell / ID | Status |
|---|---|
| [n2_bar_profile_cell.py](n2_bar_profile_cell.py) — N2 | Completed CPU weight/uncertainty/origin checks. |
| [n1_nrst_budget_cell.py](n1_nrst_budget_cell.py) — N1 | Completed CPU ideal budget estimate; predictions did not establish realized tours. |
| [n3a_nrst_smoke_cell.py](n3a_nrst_smoke_cell.py) — N3a | Completed GPU smoke/revision work. |
| [n3a_level_walk_diag_cell.py](n3a_level_walk_diag_cell.py) | Completed CPU diagnostics on N3a/N3b; carried-state lag and weight issues. |
| [n3b_nrst_tng_cell.py](n3b_nrst_tng_cell.py) — N3b | **Gate failed:** zero tours in 3 h; matched NRPT also zero. N3c was not run. |

## Dropped

| Cell | Status |
|---|---|
| [u3_line_profile_cell.py](u3_line_profile_cell.py) | Dropped before running on 2026-10-14. U4 replaced that proposal. Do not confuse it with completed K1b line-slice screens. |

Older detailed cell descriptions are preserved in the
[pre-cleanup catalogue](../../todo/archive/cells_catalog_2026-10-15.md).
For parked ideas without a current cell, see the [plan](../../todo/new_plan.md).
