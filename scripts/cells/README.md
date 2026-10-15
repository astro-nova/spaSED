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
| [g2a_pooled_metric_cell.py](g2a_pooled_metric_cell.py) — G2a | **Warmup completed 2026-10-15 (46 min): FAIL** (bulk 1.6–1.75; slow-mode R 42/51; history). Rerun done: A3b-only slow-mode R 23/27 (B rejected), no drift flag. Original order: unit tests below, then `DRY_RUN=True` (setup and chain counts only), then `DRY_RUN=False`: GPU fixed-β warmup of the training chains with `metric_pool=True`, `metric_rank=128`, `metric_window=64` (~30–45 min, `BUDGET_MIN` per call, rerun to resume), then CPU verification on the held-out evaluation chains. Analysis also reports, beside the gate, an A3b-late-only sensitivity and a warmup drift check (added 2026-10-15 while the warmup ran; rerun the cell on the finished checkpoint to get them). Needs `model` with the pilot's emulator, `obs_list`, `sm`, `spatial_priors`. | `pt_pilot_agn.pkl`, `g0_agn_diag.pkl`, `u4_agn_plan.pkl`, `a3b_agn.pkl`, `a3b_agn_states_cold_real.npy`, `c2_agn_roundtrip.pkl`, `c2c_agn_relax.pkl` → checkpoint `g2a_agn_warm.pkl` (the new metric), `g2a_agn_metric.pkl` |
| [g2ap_curvature_extent_cell.py](g2ap_curvature_extent_cell.py) — G2a′ | **Completed 2026-10-15.** Valid (Stein 1.01); printed "A", not established: its rule omitted C′ (sample-PC noise; post-run note). Run after the G2a cell; ~600 β = 1 gradients. | G2a cell's variables → `g2ap_agn_curvature.pkl` |
| [g2app_crossfit_kappa_cell.py](g2app_crossfit_kappa_cell.py) — G2a″ | **Completed 2026-10-15: A** for v1/v3 (κ_e 31–76, 90% lower bounds 16–40; post-run note). CPU minutes after the G2a and G2a′ cells; saved their arrays. | → `g2app_agn_crossfit.pkl`, `g2ap_agn_zg.npz` (Z, G, grp, tr, ev, is_a) |
| [g1a_emulator_exact_cell.py](g1a_emulator_exact_cell.py) — G1a | **Completed 2026-10-15 (v2):** construction valid; Δ ln L ≤ 0.02 nat by population, cross-fitted gradient share f = 0.000; shared metallicity-node kinks small (≤ 0.9% of the derivative range); pure-level conditional sd ≈ 0.04–0.05 dex. Standalone; ~3 min compile + seconds. | `pt_pilot_agn.pkl`, `c2c_agn_relax.pkl`, `g0_agn_diag.pkl`, `c2_agn_roundtrip.pkl`, `u4_agn_plan.pkl`, `a3b_agn.pkl`, `g2ap_agn_zg.npz` → `g1a_agn_model_audit.pkl` |
| [cb1_block_coverage_cell.py](cb1_block_coverage_cell.py) — CB1 ([design](../../todo/collective_block_design.md)) | **Completed 2026-10-15:** configuration axis c 0.95, s 0.82, v1/v3 0.01/0.06; no node pile-up; H +1.6 dex in level. Cross-fitted coverage of v1/v3, the configuration axis and s by the 27-dim collective block (shared parameters + radial-hat levels of each field, bare u → z exactly); attribution by group; plus the logzsol positions relative to the SSP metallicity nodes by population, level differences in dex, and local maxima / jumps in G1a v2's profiles. Minutes; small JAX evaluations. Needs `model` with the pilot's emulator, `obs_list`, `sm`, `spatial_priors`. | `pt_pilot_agn.pkl`, `c2c_agn_relax.pkl`, `g0_agn_diag.pkl`, `c2_agn_roundtrip.pkl`, `u4_agn_plan.pkl`, `a3b_agn.pkl`, `a3b_agn_states_cold_real.npy`, `g2ap_agn_zg.npz`, `g1a_agn_model_audit.pkl` → `cb1_agn_coverage.pkl` |
| [cb3a_mode_timing_cell.py](cb3a_mode_timing_cell.py) — CB3a | **Timing and route done 2026-10-15:** solves 0.5–1.5 s; route both directions 1.3 min; fold signature 7/9 checkpoints, forward branch higher everywhere (unconfirmed; see CB3a-2). Needs `model` with the pilot's emulator, `obs_list`, `sm`, `spatial_priors`. | `pt_pilot_agn.pkl`, `c2c_agn_relax.pkl`, `u4_agn_plan.pkl`, `a3b_agn.pkl`, `g2ap_agn_zg.npz` → `cb3a_agn_modes.pkl`, `cb3a_agn_route.pkl` |
| [cb3a2_barrier_cell.py](cb3a2_barrier_cell.py) — CB3a-2 | **Completed 2026-10-15:** separate basins at 9/9 checkpoints (t = 2: 43-nat dip, 30–44 own sd, restart climbs 0). Originally: Run right after the CB3a cell (its globals; it reruns nothing). Straight-segment ln π between the forward and backward modes at each checkpoint (dip / monotone rise), separation in own curvature units, restarts from the backward mode and the midpoint. ~1 min GPU. | `cb3a_agn_route.pkl` → `cb3a2_agn_barrier.pkl` |
| [cb3b_prior_split_cell.py](cb3b_prior_split_cell.py) — CB3b | **Completed 2026-10-15 (context):** H-branch better in lnL and GMRF logmass; L-branch ahead via the log-Jacobian (+41–59) and the AGN prior; γ* 2–3.4. Seconds. Forward − backward branch modes at the 9 checkpoints split into lnL, GMRF per field, 1-D priors, other spatial priors and the sampler log-Jacobian (closure checked); γ* where the GMRF-scaled mode heights are equal. Standalone. Needs `model` with the pilot's emulator, `obs_list`, `sm`, `spatial_priors`. | `pt_pilot_agn.pkl`, `c2c_agn_relax.pkl`, `cb3a_agn_route.pkl` → `cb3b_agn_prior_split.pkl` |
| [de1_population_jump_screen_cell.py](de1_population_jump_screen_cell.py) — DE1 | **Completed 2026-10-15: closed in this form** (median log α ≤ −489 across configurations, acceptance 0.000). Offline screen of population DE jumps in the collective block (b′ = b_i + γ(b_j − b_k), residual fixed, half-population split; symmetric, unit Jacobian) on the stored states; log α by class (random; configuration pairs, labels for the report only), γ ∈ {1, 0.5}. ~1–2 min GPU. Standalone. Needs `model` with the pilot's emulator, `obs_list`, `sm`, `spatial_priors`. | `pt_pilot_agn.pkl`, `c2c_agn_relax.pkl`, `g0_agn_diag.pkl`, `u4_agn_plan.pkl`, `a3b_agn.pkl`, `g2ap_agn_zg.npz` → `de1_agn_screen.pkl` |
| [r1_resolution_basin_cell.py](r1_resolution_basin_cell.py) — R1 | **Completed 2026-10-15:** basins separate at λ = 0 for 1×/2×/4× FWHM bins (resolution ladder closed on this benchmark); θ test invalid (iteration cap). Standalone; needs `model` with the pilot's emulator, `obs_list`, `sm`, `spatial_priors`. | `pt_pilot_agn.pkl`, `c2c_agn_relax.pkl`, `cb3a_agn_route.pkl` → `r1_agn_basins.pkl` |
| [r1b_physical_density_cell.py](r1b_physical_density_cell.py) — R1b | **Completed 2026-10-15:** SEPARATE by rule, but the H solve is unstable (restart moved 418; drift to bounds): suggestive only. Originally: Run right after R1 in the same session: basin test of the physical density through the bijection in metric z (no log-Jacobian), bound counts at the modes; reading pre-stated. GPU minutes. | R1's globals → `r1b_agn_physical.pkl` |
| G2b arm 1 vs arm 2 | Paused (G2a failed; slow axes under investigation, G1a). | — |
| [fc1a_feature_chart_screen_cell.py](fc1a_feature_chart_screen_cell.py) — FC1a ([handoff](../../todo/feature_chart_tests.md)) | **Completed 2026-10-15** (run before G2b): B1/B2 route insufficient (unresolved); guaranteed-inverse cost prohibitive; no compensation of the logzsol-level axis. Its assumption A6 (usefulness monotone in damping) is false (header note). No sampling; needs `model` with the pilot's emulator, `obs_list`, `sm`, `spatial_priors`; minutes on GPU, ~1 h on CPU (it prints a projection after the first base state). | `pt_pilot_agn.pkl`, `g0_agn_diag.pkl`, `g1pb_agn_followup.pkl`, `u4_agn_plan.pkl`, `a3b_agn.pkl`, `a3b_agn_states_cold_real.npy`, `c2_agn_roundtrip.pkl`, `c2c_agn_relax.pkl` → `fc1a_agn_screen.pkl` |

**G2a unit tests (server; driver revision 2026-10-15a).** New and directly affected:
`python -m pytest tests/test_replica_exchange.py -k "pooled or larger_metric_rank or fit_metric or metric_maps or fixed_temperature" tests/test_slice_moves.py`.
Then the targeted checks for the kernel output tuple (it gained the slice count; that path runs
only with slice moves, in the driver, simulated tempering and the umbrella bias kernels):
`python -m pytest tests/test_replica_exchange.py tests/test_simulated_tempering.py tests/test_umbrella.py -k "slice_moves_with_fused or shared_slice_moves or checkpoint_continuation or scene_replica_exchange_with_tempered or per_chain_leapfrog or biased_kernel_density"`.
The full sampler suite (over an hour) is not a prerequisite for G2a; run it when convenient.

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
