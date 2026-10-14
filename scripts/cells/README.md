# Notebook cells

Diagnostic and run cells for the global-sampler work (`todo/new_plan.md`), meant to be
pasted into a notebook. Each cell uses the notebook's own `TAG` (`"agn"` or `"tng"`) and objects
(`obs_list`, `model`, `sm`, `spatial_priors`); none sets them. File names follow
`pt_pilot_{TAG}.pkl`, `emu_{TAG}.pkl`.

| cell | runs on | what |
|---|---|---|
| `setup_native_obs.py` | CPU | AGN host: builds the observations at native pixel scales (R0b phases and σ factors) |
| `pilot_report_cell.py` | CPU | report of a saved replica-exchange pilot: `pt_report`, Λ by β decade, tours against ideal swaps, origin memory, β = 1 ESS (ratio estimator) |
| `n2_bar_profile_cell.py` | CPU | N2: BAR weight profile with joint block-bootstrap errors and bias checks |
| `n1_nrst_budget_cell.py` | CPU | N1: NRST against NRPT, barriers and simulated budget (after N2) |
| `n3a_nrst_smoke_cell.py` | GPU, ~25 min | N3a: NRST smoke run on the TNG galaxy (rerun with BAR weights and batches of 8) |
| `n3a_level_walk_diag_cell.py` | CPU, ~1–3 min | after N3a or N3b (`SRC`, default the N3b checkpoint): realized vs predicted level-move acceptance (weight error vs unrelaxed carried states), V at arrival, observed vs ideal level walk, validation SE vs chain bootstrap, production occupancy against the cumulative weight error |
| `u_umbrella_scan_cell.py` | CPU, then GPU in short stages | U1 (`TAG="agn"`, the front) / U2 (`TAG="tng"`, β = 1) / U3 (`SCAN="U3"`, AGN, β = 1: CV = A3f's quench direction, starts from A3b's cold states, files `u3_agn_*`): restrained-window scan; `STAGE` = `"plan"` (CPU, seconds: slot, CV rule, windows, dispersed starts) → `"timing"` (~5–10 min: 20 sweeps, cost, κ rule) → `"adapt"` (~20–40 min: per-window warmup + 50 sweeps, preliminary look) → `"full"` (≤ 1.5 h: MBAR, verdict); `"analyze"`: verdict only, on the saved run (no sampling). Each stage saves its result |
| `a3b_relaxation_cell.py` | GPU, ≤ 6 h (overnight) | A3b v2: hot arms at the AGN front (+S shared slices, +B bordered, base 70 min, unbordered B if time is left) and a cold β = 1 pair, real data vs mock (M9's question), base only. Identical starts stratified by slot, equal sweep time with compilation excluded. Scored by time below a permutation null and excess area per category. Saves after each arm and resumes; states saved for offline core-partition scoring. `ANALYZE_ONLY = True`: re-scores the saved arms without sampling (seconds) |
| `a3b_trace_cell.py` | CPU, seconds | after A3b: the cold gap (logzsol levels, dust1, dust_index) and B's dust2 gap in physical units, group means and chain ranges over time, crossings, V by group, against the pilot's own β = 1 range |
| `a3f_quench_direction_cell.py` | CPU, seconds | the slow direction across dispersed chains at β = 1 by a name-free rule (`jax_umbrella.quench_direction`). AGN: A3b's cold chains, held out on the mock. TNG: U2's restrained chains with window means removed, held out on the later half. Then along the pilot's ladder: projection per slot, the start-set side's occupancy, V by side, replica switches by temperature range |
| `u1_hbeta_check_cell.py` | CPU kernel (`JAX_PLATFORMS=cpu`), minutes | U1: per-emitter aperture photometry (narrow / broad AGN lines, others) of the two start sets in windows 1, 2 and a control, against the observed aperture σ: is the Hβ-ratio gap a narrow/broad split (line sum and total unchanged) or compensated elsewhere? |
| `u_lane_cost_cell.py` | CPU, seconds | after a scan stage stops at its budget with low lockstep: per restrained chain, the current window position, leapfrog per sweep (median / max), divergences, acceptance and step size in the current warmup round; which chains hold the batch |
| `u_chain_trace_cell.py` | CPU, seconds | after a scan analysis flags a drifting chain: block-mean trace of that summary for both chains of the window, acceptance, linear trend (relaxing vs excursion vs a level apart) |
| `u_pool_cell.py` | GPU, ~10 min multistart (when no `ref_{TAG}.pkl`; dispersed starts only, not the pilot's reference) + 10–20 min | U2 (TNG): start set 0 at β = 1 from the multistart optima relaxed unrestrained with the pilot's β = 1 settings → `u_{TAG}_pool0.npy`, which the scan's `"plan"` stage picks up; reports V and the CV against the pilot's β = 1 |
| `n3b_nrst_tng_cell.py` | GPU, 3 h | N3b: NRST screen on the TNG galaxy against the pilot's records (resumable) |
| `a3a_bottleneck_dwell_cell.py` | CPU | A3a: memory bands, dwell per passage, memory decay under the pilot's dynamics, P1's f_up, extra local work needed |
| `a3d_order_parameter_cell.py` | CPU | A3d: two coexisting states or one slow state? 1- vs 2-component fits of the band's order parameter per slot, origin composition, V gap, switches (after A3a) |
| `a3e_scale_move_screen_cell.py` | CPU (Part 2: short GPU or CPU-JAX) | A3e: does the front's origin difference look like scaling about the bound; feasible scale range; density along ln g (+G reach) |
