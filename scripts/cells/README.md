# Notebook cells: status and navigation

Updated **2026-10-15**. The [plan](../../todo/new_plan.md) decides what to run;
[history](../../todo/history.md) holds the results. These files are notebook cells, not
standalone programs. They use the notebook's `TAG` (`agn` or `tng`), `obs_list`, `model`,
`sm`, `spatial_priors` and saved artifacts in its working directory (e.g.
`pt_pilot_{TAG}.pkl`, `emu_{TAG}.pkl`). A cell's existence or runtime estimate is not a
request to rerun it; scripts stay in place for reproducibility. K1 uses `c3*` filenames.

**Import order:** import scipy (`scipy.optimize`, `scipy.sparse.csgraph`, `scipy.cluster.vq`, `scipy.special`) before jax/spased in the notebook's import cell; importing it later kills the kernel in this environment.

**Notebook setup (reference):** [notebook_setup_cell.py](notebook_setup_cell.py) is the user's setup cell (TAG, obs_list, sm, params, spatial_priors, grid, model + emulator) that every cell assumes. It does not change. Its note flags that `np.argmin` over a generator always selects the first filter; check `grid.pixel_scale == obs.model_pixel_scale` once.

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
| [r1b_physical_density_cell.py](r1b_physical_density_cell.py) — R1b | **Completed 2026-10-15: INVALID** under the extended check (H restart moved 418 > floor 13.6); question parked. Originally: Run right after R1 in the same session: basin test of the physical density through the bijection in metric z (no log-Jacobian), bound counts at the modes; reading pre-stated. GPU minutes. | R1's globals → `r1b_agn_physical.pkl` |
| [w1_weights_feasibility_cell.py](w1_weights_feasibility_cell.py) — W1 | **Ran 2026-10-15 (first version):** the summary-CV rule cannot tell the branch modes apart at equal b (9/9 same label; by construction); cost fine (~26 rungs/region, 4.6 nat at τ 100 / 500 sweeps, ~0.6 GPU h). Anchor rule since revised (below the front; origin groups from `identity`); rerun for the anchor. Needs `model` with the pilot's emulator, `obs_list`, `sm`, `spatial_priors`. | `pt_pilot_agn.pkl`, `c2c_agn_relax.pkl`, `u4_agn_plan.pkl`, `cb3a_agn_route.pkl` → `w1_agn_feasibility.pkl` |
| [w1b_branch_features_cell.py](w1b_branch_features_cell.py) — W1b | **v1 ran 2026-10-15: undetermined** (distance labels: 47/48 "other"). **v2 next:** barrier-based basin labels (segment dip ≤ 1 nat = same basin), dip sizes per population, modes saved to `w1b_agn_modes.npz`. Branch labels of 8 stored states per population (fixed-b basin vs both branch references), cross-table with summary labels, and separability of the branches by general energy features on typical states (held-out LDA by chain). GPU minutes (solves only). Standalone. | `pt_pilot_agn.pkl`, `c2c_agn_relax.pkl`, `g0_agn_diag.pkl`, `u4_agn_plan.pkl`, `a3b_agn.pkl`, `g2ap_agn_zg.npz`, `cb3a_agn_route.pkl` → `w1b_agn_branches.pkl` |
| [ms1_msm_recovery_cell.py](ms1_msm_recovery_cell.py) — MS1 ([design](../../todo/hierarchical_weights_design.md)) | **Completed 2026-10-15: PARTIAL** (L, M+M′, H recovered unsupervised, purity 1.00; the L↔M rate not lag-flat). CPU minutes, no JAX, numpy + scipy only (deeptime 0.4.5 crashed the kernel in the pinned environment). Unsupervised TICA → k-means → reversible MLE MSM → spectral gap → PCCA (inner simplex) on C2c's 64 lanes and A3b's cold chains (β = 1; summaries + V per sweep); evaluated against the known L/M/M′/H labels, with implied timescales across lags and a CK test. | `c2c_agn_relax.pkl`, `a3b_agn.pkl`, `g0_agn_diag.pkl`, `u4_agn_plan.pkl` → `ms1_agn_msm.pkl` |
| [ns1_integrated_nested_cell.py](ns1_integrated_nested_cell.py) — NS1 ([design](../../todo/hierarchical_weights_design.md), discovery probe) | **Ran 2026-10-15:** integrated posterior bimodal (dust1 ~0.8 / tau 2.2 vs dust1 ~3 / tau 9.4); its L/H comparison is discarded as flawed (unweighted pixel levels; 8–13% masked). Originally: Integrated photometry (good-pixel sums, 2% floor) on a 1×1 scene with the same SpectralModel, emulator (exact-model fallback) and TopHat priors, no spatial priors; dynesty (`pip install dynesty`), likelihood timed first; modes by a BIC-selected Gaussian mixture against the configurations' logzsol levels. Seeds only, never weights. CPU/GPU minutes to ~1 h. Needs the notebook setup. | → `ns1_agn_integrated.pkl` |
| [ns1b_configurations_integrated_cell.py](ns1b_configurations_integrated_cell.py) — NS1b | **Completed 2026-10-15:** configurations indistinguishable in integrated light (χ² medians 8.5–12.7, same residuals); they differ in dust1/logzsol/tau/mass; tage at its prior floor in all. The stored L/M/M′/H states in integrated light: own predictions over the same good pixels as the data (integrated χ²), shared and mass-weighted parameters beside NS1's modes, and the reference flux under the masks. GPU minutes. Needs the notebook setup. | `pt_pilot_agn.pkl`, `c2c_agn_relax.pkl`, `g0_agn_diag.pkl`, `u4_agn_plan.pkl`, `a3b_agn.pkl`, `a3b_agn_states_cold_real.npy`, `ns1_agn_integrated.pkl` → `ns1b_agn_configs.pkl` |
| [hw0_isolated_h_lane_cell.py](hw0_isolated_h_lane_cell.py) — HW0 ([design](../../todo/hierarchical_weights_design.md), milestone step 0) | **Completed 2026-10-15: same basin** (dips 4.5–31 within the H–H control, median 21.5, max 43.5: the fixed-b landscape is rugged everywhere). MS1's isolated H lane: energy terms of its end state against the other H lanes (z-scores), and fixed-b barrier dips between its own mode and the other H lanes' modes at its b, with H–H pairs as the control. GPU minutes. Needs the notebook setup. | `pt_pilot_agn.pkl`, `c2c_agn_relax.pkl`, `g0_agn_diag.pkl`, `ms1_agn_msm.pkl` → `hw0_agn_hlane.pkl` |
| [hw1_known_answer_cell.py](hw1_known_answer_cell.py) — HW1 (milestone step 1) | **Mild PASS; rare FAIL v1 and v2 (2026-10-15)**: gate 2, within-region mixing (v2: coverage 0.70 / 0.75; cold anchor +0.27). v3 (restricted PT ladders, PT anchors) FAIL: a common −0.14, anchors agree. v4 (exact per-rung truths, localize) located the bias in child A's non-equilibrated ladder; **v5 next (MODE "run", 40 reps)**: the gate 2' chunked extension; earlier v4 design: exact per-rung truths (bounded-weight IS) and `MODE = "localize"` (BAR bias per edge, spill share per rung, anchors vs exact; saves `hw1_localize_rare.pkl`); `MODE = "run"` is the pass/fail against the exact truths (saves `_v4`); runs as a plain script (`python …/hw1_known_answer_cell.py`) beside a GPU job. numpy + scipy only, CPU minutes. Known-answer test of the hierarchical weight estimator on a tempered 6-D two-basin mixture (a narrow basin rare at the anchors, substantial at β = 1): frozen regions, anchors at β 0.02 / 0.1, restricted ladders, edge-wise BAR, chain-bootstrap errors, 20 replicates. Pass: 2σ coverage ≥ 90% at each anchor, and the anchors agree. | → `hw1_localize_{CASE}.pkl` or `hw1_known_answer_{CASE}_v4.pkl` |
| [ms2_merge_screen_cell.py](ms2_merge_screen_cell.py) — MS2 (milestone step 2; discovery only) | **Ran 2026-10-15** (400 sweeps, 28.6 min): labels exchange at all four rungs, no MSM gap. **Next: `ANALYSE_ONLY = True` reanalysis** (150 burn-in sweeps, committed entries; CPU). Originally: Fixed-β chains, no exchange, at 4 pilot rungs (targets β 0.015 / 0.025 / 0.04 / 0.06), 16 lanes each from the same stored L / M (M′) / H states incl. MS1's isolated lane 36; frozen pilot settings; summaries + V per sweep, states every 5 sweeps; then per rung: occupancy, entries both ways, crossings per GPU hour, lanes changing label, a small MSM (timescales, gap ratio). ~0.5 GPU h, resumable. Runs alongside HW1 (CPU, separate process). Needs the notebook setup. | `pt_pilot_agn.pkl`, `c2c_agn_relax.pkl`, `g0_agn_diag.pkl`, `u4_agn_plan.pkl`, `a3b_agn.pkl`, `a3b_agn_states_cold_real.npy` → checkpoint `ms2_agn_screen_ck.pkl`, `ms2_agn_screen.pkl` |
| [fr1_freeze_regions_cell.py](fr1_freeze_regions_cell.py) — FR1 (milestone step 3) | **Ran 2026-10-15: NONE** (root's check rung had no H set: a rule defect; L vs M 0.907 / agreement 0.923). From MS2's checkpoint (no sampling): MS2's kinetic sets recomputed; shrinkage-LDA classifiers for the root (H vs {L, M}) and node {L, M} (L vs M), trained at β 0.0389 on kept-state frames; F_A (summaries + V) vs F_B (+ energy terms); held-out by lane, agreement at β 0.0612, share at 0.0254. CPU minutes + ~1–2 min GPU for the energy terms. Needs the notebook setup. | `pt_pilot_agn.pkl`, `c2c_agn_relax.pkl`, `u4_agn_plan.pkl`, `ms2_agn_screen.pkl`, `ms2_agn_screen_ck.pkl` → `fr1_agn_regions.pkl` |
| [fr1b_region_errors_cell.py](fr1b_region_errors_cell.py) — FR1b | **Ran 2026-10-15:** root FROZEN (LDA, core [0.999, 0.984], core agreement at 0.0254 0.994); L vs M not frozen (QDA core [1.0, 0.999] at 0.0389 but agreement 0.889 at 0.0612; the printed 'discovery coverage' reason is misattributed). After FR1 in the same kernel; CPU only; every sweep, F_A, PCCA core frames, LDA/QDA/kNN by lane. | FR1's globals → `fr1b_agn_regions.pkl` |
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
