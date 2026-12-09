# Global sampler: current work order

Updated **2026-11-23** (NRPT with the shared kernel finished on TNG in 6.74 h; two NRPT design items under review).
Detailed results and reasoning are in [history.md](history.md); the pipeline spec and cleanup record in [cleanup_review.md](cleanup_review.md) and [pipeline_rework.md](pipeline_rework.md); cells and
how to run them in the [cell index](../scripts/cells/README.md); the previous plan (SMC line on the AGN host, SB and
SB-R, NRPT-era state) in [archive/new_plan_snapshot_2026-11-16.md](archive/new_plan_snapshot_2026-11-16.md).
Labels: **[observed]** measured result · **[reported]** user report, output not yet recorded ·
**[hypothesis]** untested explanation · **[proposed]** test not yet authorized · **[authorized]** cleared to run.

## Goal

One general, adaptive global sampler for scene fits, under 10 h per source (an ~80 × 80 image, user 2026-11-18),
across images, models, filters and supported priors, with no manual regional fits merged with unknown weights. Computed configuration weights are
acceptable when the configurations are discovered by the procedure itself. Adoption needs evidence on both the AGN
host and the TNG galaxy. The sampler choice stays open until one works well (user, 2026-11-17); SMC is being explored.

## Essential rules

- **Design ground rules (user, 2026-11-17; CLAUDE.md):** no arbitrary numbers (automatic from the run, or confirmed
  by the user; statistical thresholds are the user's); no transfer of tuning between images; no mixing of complex
  algorithms (a method never runs on another method's driver or adapted state); a clean restart over continuing a
  mixed run.
- Building blocks: exact prior draws, the emulator, HMC with an adapted metric, preconditioner bands, slice moves.
  Shared low-level pieces, not a sampler. The sampler's coordinates (bijections + amplitude map vs physical θ with
  reflections) are under test.
- Preserve the scientific priors and target; resolve unsupported components explicitly.
- One automatic procedure on every image; learned directions allowed (2026-10-14 rule), no hand-named modes or
  per-image code. Exact density / reverse / Jacobian accounting; frozen settings in production.
- One GPU job at a time, bounded screens first; ask before anything that could ~double cost.
- Scope every verdict to what was tested; never an unweighted region (a validated weight or a credible
  negligible-mass bound).
- Proof of concept first (user, 2026-10-15): a working pipeline, then precision and cost.

## Where things stand

- **[observed 2026-11-17] Toy, six-stage pipeline with NRPT** (`nbs/09`, 15 × 15 mock): truth recovered within ~1σ
  along the age–dust–metallicity ridge. Profile optimizations attribute the offset mostly to the noise realization
  (~0.2 nat from the continuity prior); emulator exact to 0.07 χ². The ladder (86 slots, Λ 25.9, rejection ~0.3 on
  every pair) made 0 round trips in 1000 sweeps; stage 4 had 1.8% numerical failures (limit 0.01, origin unrecorded).
- **[observed, AGN host only] SMC screens** (`spased.dev.jax_smc2`): S1 (adaptive, N 256, K 20) reached β = 1 twice
  (log Z within 0.43 nat, same posterior inside the main region); waste-free SC lagged over β 0.015–0.025, SB (P 40
  through that window) improved both pre-stated readings. All ran through the NRPT driver with NRPT-tuned settings
  and AGN-chosen settings: evidence about that image and that set-up, not general settings.
- **[observed 2026-11-18] Standalone SMC** (`spased/dev/smc_mutation.py`) with the shared physical-coordinate kernel
  + luminosity shear (`spased/dev/physical_kernel.py`, dense metric) passed the toy: posterior equal to NRPT in 1.1 h
  (step 2). The earlier energy limit came from the sampler coordinates' Jacobians; physical θ removed it.
- **Pipeline and config:** the six stages run NRPT (ladder, discovery lanes, MSM/PCCA kinetic sets, LDA/QDA regions,
  heating / confirmation lanes, restricted ladders, BAR): several complex algorithms combined.
  `sampling.default.yaml` holds ~90 numbers, few with a recorded origin (e.g. `hmc_length_scale` 0.25 from short
  AGN-host screens).
- NRPT-era results (SR1 weights, P2, AGN ladders) are background: the AGN rerun uses a new model set-up and SMC, so
  they won't be comparable.

## Open uncertainties

- **[open, parked]** What limits the ridge window (β 0.1–0.35): conditional coupling to the spatial fields, short
  integration times, or the coordinates. Matters for the 80 × 80 budget if it recurs on a real image.
- **[open]** The scalable metric's cost and accuracy against the dense one; β = 1 behaviour of the shear on real data.
- **[observed 2026-11-23, known answer]** At 256 production sweeps NRPT did not weight a narrow configuration that
  dominates only near β = 1 (cold occupancy 0 or ~0.65 vs exact 0.3, despite 3-8 round trips); SMC lost small-mass AGN
  regions by resampling in October. Neither is shown to weight such configurations; test running.

## Active decision

**Global weighting** ([global_weights_review.md](global_weights_review.md), [scaling_plan.md](scaling_plan.md)): SMC
parked for scenes (TNG: ~100 stages; M 1024-2048 at 20-64 h kernel time on this GPU; batching ≤ 1.3x). NRPT is the
cost-feasible baseline, but on TNG its ladder is split at β ~0.01 (§ 3): the open problem is crossing (or at least
detecting) such a transition automatically, before weight precision. Detection works on TNG (`nrpt_front_cell.py`
[F0]–[F1]); [F3]–[F4] (does each lineage decay beyond the front?) running. **Both images in tandem:** the AGN host
needs the same test with the current kernel on its own model before any crossing mechanism (V-bias / learned
direction: candidates, not prioritised) is chosen. Pipeline unchanged.

## Next steps

### 1. Toy known-answer tests [done 2026-11-17; history]
- NRPT and SMC-T (mixed baseline) agree (medians within 0.15 half-widths); truth within ~1.2 half-widths. Pass
  criterion (user): truth reasonably within the posterior.

### 2. Standalone SMC on the toy [passed 2026-11-18 (dense); [design](smc_standalone_design.md); cell `smc_standalone_toy_cell.py`]
- Baseline (default switches): D&C waste-free (multinomial seeds, P doubled to P > κτ, Geyer) + Buchholz HMC PR
  tuning with their diagonal mass; ESS-rule temperatures; settings as config defaults with sources (design §6).
- Extensions behind switches, never the baseline: `chain_length_monitor` (V + galaxy-wide + regional means),
  `metric` (collective / structured), `collective_slices`, `independence`, `coordinates="physical_reflective"`.
- Earlier toy runs (history): baseline (underdispersed ridge), slices (invalid), collective / cslices (dust2 τ up to
  79), `physical` (diagonal metric: stage-1 τ ≈ 226, the continuity prior's collective vs contrast modes). Then
  option 3 (review): an affine metric in θ with reflections, the collective block from the population; **dense =
  validation only**, the scalable form after (design §9).
- **[observed 2026-11-17]** Toy `affine_dense` + cap = ndim + pilot step limit: β 0.012 in 17 min, then τ 377 at β
  0.033 (the shared mass-to-light trade-off, removed by the shear on the toy). NRPT's speed is mostly swaps.
- **[observed 2026-11-18]** Shared kernel `spased.dev.physical_kernel`, switch `amplitude_shear`: toy [S7] at β 0.044
  τ 75–91 → 17–21, ESS/s 6× (toy only: its tage / tau / logzsol are shared; on TNG the shear hurts, § 3).
- **[observed 2026-11-18] Toy passed** with `affine_dense_shear` (history): β = 1 in 1.10 h wall, posterior equal to
  NRPT / SMC-T (medians and intervals within a few hundredths of a half-width), truth |z| ≤ 1.17, τ ≤ 3.5 at β = 1,
  no energy limit. Remaining cost: the delayed-τ tage–tau ridge at β 0.1–0.35 (~43 of 60 min).
- **Next, in order (2026-11-18; start here):**
  1. **Scalable metric** ([physical_kernel.md § Scalable metric](physical_kernel.md); two reviews, D1–D3 by the
     user): completion H0 + D_cᵀC_a⁻¹D_c, per-pixel GN blocks (shear folded in), a multilevel spatial factor, shared
     coupling, exact rank-k collective correction + decoupling. D1 (revised, review): M1 leads, M2 parked, B0 (DCT)
     the low-β reference. D2: replay records, tests only. D3: no pass criterion; compare with dense SMC / SMC-T / NRPT.
     **Status:** toy M1 κ 6–31 (ridge window), 80 (β 1), 7.6 (prior); TNG probe κ_ritz 12–33, build ~6 s/stage.
     **Toy passed with M1** (posterior = dense / SMC-T / NRPT; +17% wall). CG rule: float32 floor. TNG: § 3.
  2. **NRPT driver with the shared kernel** (§ 3): the sampler decision before streamlining. 3. Optional:
     independent-seed toy SMC repeat (~1.1 h). Parked (table): ridge-window test; 2-D ridge map.

### 3. TNG galaxy test [running; reading criteria still to be set by the user]
- **[observed 2026-11-18/19]** The shear hurts on TNG (spatial tage / tau / logzsol, unlike the toy) in every form
  (full, adaptive per pixel or pooled): stage 1 τ 30–44 vs < 1 (the coupling through g, audit clean); β 1.5e-3 ESS/s
  6–10× below no shear. Parked for TNG. `affine_scalable` (M1, no shear): β 1.4e-3 in 13 stages / 1.3 h; from β ~1e-3
  one galaxy-wide slow direction (τ 9–21 on every level, uniform over regions), P 40–80. Stage count from the prior
  is long (Δβ ~1.4e-4 per stage; cf. the earlier TNG SMC "hundreds of temperatures" and NRPT Λ 50.7, history §3.3).
- **[observed 2026-11-23] NRPT, this kernel** ([design](nrpt_shared_kernel.md), toy passed): TNG done in 6.74 h
  (N 98, Λ 48.1), even pair rejection, cold τ 2.5–7.3 (Geyer; provisional for a nonreversible kernel).
- **[observed 2026-11-23] That run is not global** (`tng_origin_memory_cell.py`): a young/dusty vs old/clear
  transition at β 0.005–0.017 (two clusters in mean tage, near-empty gap); 1 + 1 kernel conversions in 13 rungs ×
  1,024 sweeps; no replica crossed the band. Hot half = prior-draw lineage, cold half = the stage-3 start's lineage, so
  β = 1 came from the optimizer's basin. Real in physical coordinates with the current metric; one run, one start.

### 4. Streamline the pipeline and config to SMC only [after 3; before the AGN rerun]
- Stages 4–6 become SMC (adaptation, tempering, posterior and weights); NRPT code to `spased.dev` / archive.
- Config: each setting classified as (i) numerics / cost only, (ii) derivable automatically and robustly (make it so),
  (iii) a statistical threshold (the user's, recorded with its rationale). Origins recorded in the yaml.
- Streamlined by default (user, 2026-11-17): a pipeline user never has to troubleshoot development switches
  (`spased.dev` SMC extensions). Each ends as default behaviour (acting only when the run detects its problem) or
  removed, decided on both images; engine settings stay reachable for experienced users, not in the default config.

### 5. AGN host rerun with the new model set-up [after 4]
- Model concerns raised 2026-11-16 (PSF misalignment, delayed-τ SFH) settled first; then the SMC pipeline unchanged.

## Adoption gates

Both images before adoption; matched wall time when comparing samplers; a screen never waives the gates. The gate
thresholds are the user's to set (to be restated for SMC-only runs; the NRPT-era E1–E5 wording is in the archived plan).

## Parked — revisit only under the stated condition

| Item | Revisit when |
|---|---|
| Ridge-window fixed-β test (toy β 0.1–0.35 took ~43 of 60 min; trajectory length ×1/×2/×4, log vs physical tage/tau) | A real-image run (TNG first) has ridge-limited stages; test at that β from its replay records. Toy's ridge is a shared tage/tau pair, TNG's is per pixel. 2-D ridge map likewise. |
| SB-R (independent repeat of SB on the AGN host) | Superseded by the SMC-only rerun with the new model; only if the user wants an AGN reproducibility check of the old set-up. |
| NRPT diagnostics (round trips, V decorrelation) | Only if SMC is abandoned. |
| Joint MBAR, GMRF perturbation of lifted fields, re-exploration loop | An SMC weight route needs them. |
| Within-region kernel work (K1b, G1, G3, collective moves, NCMC, feature charts) | The SMC mutation layer's relaxation limits the cost. |
| V2a structured reference → V2b bridge | The prior reference limits SMC's early stages. |
| Tempered transitions | Crossings, not relaxation, turn out to limit (toy first). |
| Scientific prior changes | Separate from sampler tests. |

## Records

- [History](history.md): every result, number, correction and failed attempt (toy run and decisions: 2026-11-17).
- [Cleanup review and pipeline spec](cleanup_review.md); [pipeline rework](pipeline_rework.md);
  [weight method](hierarchical_weights_design.md); [waste-free SMC design](waste_free_smc_design.md);
  [SMC screen design](smc_screen_design.md); [QSOGen AGN model (validated 2026-11-18: parity, emulator, resolution; V4 dropped by the user)](qsogen_integration.md).
- [Cell index](../scripts/cells/README.md): cells, inputs, outputs, run status.
- Archived plans: [2026-11-16](archive/new_plan_snapshot_2026-11-16.md) (SMC on the AGN host, SB),
  [2026-10-16](archive/new_plan_snapshot_2026-10-16.md), [2026-10-15b](archive/new_plan_snapshot_2026-10-15b.md),
  [2026-10-15](archive/new_plan_snapshot_2026-10-15.md), [maps/exactness log](archive/new_plan_log_2026-10-07.md).
