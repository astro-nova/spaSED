# Global sampler work order

Updated **2026-12-17**. Physical-coordinate NRPT in [spased/dev](../spased/dev/nrpt_physical.py)
is the leading candidate. The mock quasar's slow direction traced to a cold metric frozen during
warmup relaxation (fixed-β X1/X2, history 2026-12-17). **Next: a warmup readiness check before the
freeze**, developed on a new small mock galaxy with spatial SFH and dust, then replayed on the quasar.
The [17 December plan](12_17_plan.md) includes a required [three-way mock-galaxy comparison](12_17_plan.md#required-end-to-end-comparison-on-the-mock-galaxy)
and the division of work. See the [history](history.md), [cell index](../scripts/cells/README.md) and parallel
[pipeline redesign](pipeline_redesign.md). Earlier designs are in [cleanup_review.md](cleanup_review.md)
and [pipeline_rework.md](pipeline_rework.md).
Labels: **[observed]** measured · **[reported]** user report, not yet recorded · **[hypothesis]** untested ·
**[proposed]** not authorized · **[authorized]** cleared to run.

## Goal

One general, adaptive global sampler for scene fits, under 10 h per source (~80 × 80, user 2026-11-18), across
images, models, filters and supported priors; no manual regional fits merged with unknown weights. Computed
configuration weights are acceptable when the procedure discovers the configurations itself. Adoption needs
evidence on both the AGN host and the TNG galaxy. Fixed hardware (8.78 GB GPU; a better GPU is out of the question).
One fit per image in practice: ±0.1 per-run weight tolerance, failures preferably none (user 2026-11-23).

## Essential rules

- **Design ground rules (user 2026-11-17; CLAUDE.md):** no arbitrary numbers; no transfer of tuning between images;
  no mixing of complex algorithms; a clean restart over continuing a mixed run.
- **Both images in tandem (user 2026-11-23):** every finding and next step states which image it covers; a test on
  one image comes with its counterpart on the other (same procedure, that image's own model). "Usable on TNG" can
  coexist with "unresolved on the AGN host".
- Building blocks: exact prior draws, the emulator, reflective HMC in physical θ with the scalable M1 metric,
  preconditioner bands, slice moves. Shared low-level pieces, not a sampler.
- Preserve the scientific priors and target. One automatic procedure on every image; learned directions allowed
  (2026-10-14 rule); exact density / reverse / Jacobian accounting; frozen settings in production.
- One GPU job at a time, bounded screens first; ask before anything that could ~double cost. Scope every verdict to
  what was tested; never an unweighted region. Proof of concept first, then precision and cost.
- Plan: 100–250 lines (user 2026-11-23: +100 for the recorded lessons); replace, don't append.

## Where things stand

### Samplers (development drivers in `spased/dev`)
- **NRPT with the shared physical kernel** ([design](nrpt_shared_kernel.md)). The current driver
  uses frozen production, supports extensions and records warmup, lineages and snapshots. Version
  2026-11-25a defaults to filling batches and no pilot step limit. December additions include
  `rebuild_rung_kernel` and extendable fixed-temperature comparisons. Older results below used
  different versions. Check the recorded settings before comparing runs.
- **Standalone waste-free SMC** (`smc_mutation.py`): toy passed (dense metric, 1.1 h); TNG reached β 1.4e-3 in
  1.3 h. **Parked for scenes on this GPU [observed]:** ~104 stages on TNG (A1 from NRPT's per-rung V; √π Λ/√ln 2 =
  103); throughput 1.13 ms per chain-gradient at batch 64 (128 out of memory; ≤ 1.3× gain over 16); M 512 / P 20
  projects to 10–16 h kernel time at 69 × 69 (13–21 h at 80 × 80), M 2048 to 39–64 h. Revisit only with shallow
  configuration bottlenecks or other hardware.
- **[Pipeline redesign](pipeline_redesign.md) implemented 2026-12-17 [code; server tests pending]:**
  the workflow (`warmup` / `fit`) runs a copy of the dev NRPT in `spased/inference` (same chain,
  records outside the checkpoint); the dev driver and metric stay in `spased/dev` unchanged for this
  experiment (user: copy, don't move). Port an adopted metric change to the copy afterwards. Share the
  mock galaxy: the workflow's NRPT with ordinary M1 against direct dev NRPT is a like-for-like check.
  Keep the experimental metric opt-in.

### Small benchmark — mock galaxy [in preparation, user 2026-12-17]

- The November 15 × 15 example is lost. `tests/mock_galaxy` (the mock quasar's pattern) makes an 18 × 18
  single-Sérsic galaxy at z = 1 with logmass, tage and dust2 maps (radial age and dust gradients, one
  dusty clump) and shared tau and logzsol: 974 parameters. Fit set-up in `fit_setup.py` (continuity 0.2731 / 0.3 / 0.3).

### Mock quasar [observed, 2026-12-10 → 17; history 2026-12-17]

- [Cold-chain investigation](qso_mock_cold_slow_mode.md): 8 shared parameters, 2,304 pixel masses, 67 rungs,
  4,096 production sweeps. PC1 trades age and mass against dust, metallicity and AGN luminosity. The cold
  metric slot (rungs 64–66) was built mid-relaxation, 8.2 production sd from where production sat.
- **Fixed β = 1, no swaps, 16 stratified starts, 1,024 sweeps:** M1 rebuilt from production states with a
  fresh pilot (X2) moves tage 4.4× further per sweep than the frozen kernel (X1), with fewer divergences
  and at lower cost. The step distributions barely differ: the gain is the metric (centre and scale).
- **Production was not stationary along PC1; at 4,096 fixed-β sweeps neither arm has converged** (flat V;
  [X8]): X2 (rebuilt) pooled at about +1.5 production sd, R-hat 1.36; X1 (frozen) about +0.3, R-hat 2.04, each chain
  ~29% of the pooled variance. τ still rises with batch length in both (≥ ~85 / ~110 sweeps): earlier ESS overstated.
  The gap fits slow mixing, not a demonstrated bug. A well-centred M1 is still slow along PC1 (arm 3 condition met).
- **The mass map shifts nearly uniformly** (−0.08 dex across PC1 quartiles, residual halves r = 0.01): M1 already
  represents it, so the quasar checks M3's overhead. Separate from the observed AGN host; truth for evaluation only.

### TNG galaxy [observed, run 1 = stage-3 start; run 2 = young/dusty start, 2026-11-24]
- **A front at β 0.004–0.019** (rungs 23–37) between a young/dusty state (hot side) and an old/clear state (cold
  side; β = 1 is old/clear, the historical region B). Two clusters in mean tage (~2.0 / ~6.5, near-empty gap) at
  β 0.009–0.013; young fraction 0.97 → 0.01 over β 0.008–0.017.
- **No crossing:** 1 + 1 kernel conversions in 13 rungs × 1,024 sweeps; no replica traversed the band. The hot half
  descends from the prior draws, the cold half from the stage-3 start (rungs 5–9 of the first ladder were start
  copies; the copy at β 0.0048 was erased, the colder ones survived). So the β = 1 state came from the optimizer;
  whether a prior-only start would recover it depends on whether young/dusty decays at cold β (option 2).
- **Detection works without labels** (`nrpt_front_cell.py` [F0]–[F1]): the front found automatically (0 traversals,
  ~17 expected at the run's own transport); lineage = the young/old label at every rung.
- **Transport is ~3–5× slower than the independent-swap model everywhere** ([F0b]); Λ-based round-trip projections
  are optimistic by that factor.
- Within the cold half the ladder works: cold τ 2.5–7.3 sweeps vs the untempered β = 1 control still relaxing after
  3 h (not a controlled comparison).
- **Run 2 (young/dusty start, 5.60 h): β = 1 old/clear, matching run 1** (20 summaries within |d| ≤ 0.64
  half-widths, young fraction 0). Its own lineage converted at the cold end in warmup rounds 8–10; young/dusty stays
  metastable up to β ~0.12, so its front sits at β 0.12–0.14 vs run 1's 0.004–0.019 (**hysteresis**: intermediate-β
  distributions are start-dependent; β = 1 is not). The freeze caught rungs 59–60 mid-conversion (acceptance → 0.01);
  cold ESS 19–65 vs run 1's 70–205 (kernels tuned on still-relaxing states: hypothesis).

### AGN host
- **Old set-up (October, old sampler coordinates) [observed]:** dust1 narrow/broad basins (mixed at β 0.3–0.93,
  low basin at its prior bound), L/H residual branches at β = 1, 0 round trips in 3,442 sweeps. The separating
  evidence came from the old coordinates and bound pile-ups; the physical-density test was invalid; whether
  reflective HMC merges them was never tested.
- **New model (QSOGen template, parametric point-source AGN) [observed 2026-11-24, run 1 = stage-3 start;
  history]:** 4.62 h, N 38, Λ 20.1, 0 round trips. **Front at β 0.032–0.057** ([F0] p_rel 2e-7): shared tage
  prior-wide (hot) → ~0.03 Gyr (cold; bound 0.001), V +1,580, [F1] d 3–4. β 0.0063–1 held by the start's
  lineage; cold ESS 7–85. Kernel poor at the front rung (acceptance 0.02) and at β 0.34–0.82 (caps 13–49%).
- **Second start [observed 2026-11-25, 400 production sweeps, stopped for cost]: β = 1 depends on the start**
  (run 2: tage 11 Myr, dust1 5.6, logmass +1.5 dex; |d| 3.6–41 vs MC sd ~0.2; each β = 1 held by its own start's
  lineage). Not established as separate modes. Cost: the pilot step limit rescaled L without bound on the front
  rungs (L up to 25,177; 104 s per sweep). Both runs used misplaced native bands (dropped `spatial_offset`).
  Check for a corrected run with the intended offsets, native-band phase and attenuation model
  before using this scene to assess the new procedure. The old runs cannot serve as controls for
  a corrected target.

### Known-answer targets [observed]
- Linear grid (toy): NRPT and SMC pass; dual averaging ≈ Buchholz pilot rule.
- **Transition target** (13-d, narrow component weight 0.3 only near β = 1; `tests/dev/nrpt_targets.py`): NRPT
  not stuck (28–700 crossings) but imprecise per run (RMS 0.227 at 4,096 sweeps, 1/5 within ±0.1; 0.159 at
  14,000, 3/5). SMC: M512/P80 RMS 0.147 (4/5, one extinction), M2048/P20 0.087 (4/5, no extinction, 93 s); the
  adaptive P rule fails its budget there (τ grows with P from between-component spread).

## Lessons recorded (2026-11-19 → 23; details in history)

1. **Old "regions" were measured in the old coordinates.** On TNG a front exists in physical θ with the current
   metric, but only at intermediate β; β = 1 holds one state. Whether the AGN configurations survive the current
   kernel is untested.
2. **A ladder forgets its start only on the side connected to the prior, unless the start decays.** Across a front
   with no conversions the cold side keeps a start that is metastable at cold β; TNG's young/dusty is not (run 2).
   The origin line says where a lineage came from, not whether its state left the start.
3. **Swaps never change a state.** Crossing needs the local kernel or a jump move; biasing swaps is either invalid
   or an umbrella / biased target needing reweighting.
4. **The lineages' V overlap does not decide a V-bias (multicanonical):** it describes states inside the
   configurations, not the connecting ones. A learned separating direction is a candidate, not a solution.
5. **p0 / p_rel are diagnostic scores** (Poisson model, correlated traversals, many bands), not significances.
6. **SMC's failure mode is extinction** ((1 − p)^M), visible and pushed back by M at a cost this GPU cannot pay.
7. The earlier freeze change fixed the order of calibration and production. The mock exposes a
   separate issue when the last calibration uses a metric built during ongoing relaxation.
8. **τ:** Geyer assumes reversibility; use batch means / Tukey–Hanning for NRPT; ESS from the largest τ.
9. **Timing on JAX:** block on results; `memory_stats` peak is the process high-water mark.
10. **Failure-rate bounds:** the rule of three only for a pre-planned zero-failure campaign (~60 runs for ~5%).
11. **Option 2's limits:** persistence can be the resident lineage's frozen metric; entering the envelope is
    relaxation evidence, not agreement of full distributions.

## Open uncertainties

- **[answered for two starts, TNG]** β = 1 is the same from the optimizer's start and a young/dusty one (run 2).
  Not completeness; intermediate β is start-dependent (hysteresis).
- **[open, AGN host]** Does the new model have fronts or several configurations at β = 1 with the current kernel?
- **[open, both]** A crossing / weighting mechanism if anything persists at β = 1: V-bias (REMUCA / replica-exchange
  Wang–Landau), a bias along a run-learned direction, computed weights between lineages. None prioritised.
- **[open]** NRPT per-run weight precision on the transition target (write-up offered, deferred until real images
  show a persistent second configuration).
- **[parked]** The ridge window on the toy at β 0.1–0.35. Dense-reference checks for the new
  metric are part of the active experiment.

## Active decision

**Does a warmup readiness check (collective drift and metric-centre displacement before the freeze,
then a rebuild and recalibration) remove the stale-metric slowdown at little cost on clean runs?**
Its thresholds need the user's confirmation. With that same warmup policy, does M3 reach reliable
physical estimates sooner than M1? Include M3 even when spatial diagnostics show no slow pattern.

## Next steps [proposed]

The [17 December plan](12_17_plan.md) links the [warmup statistics](nrpt_readiness.md) and [M3 derivation](nrpt_m3.md).
Both designs await numerical checks and independent review. Assess precision and global exploration separately.

1. **Quasar [authorized: X6 running, X7].** Finish [X6](../scripts/cells/qso_mock_fixed_beta_cell.py) (exploratory)
   and [X7] (round-trip check). **Deferred (review 2026-12-17):** a further standalone rebuild (X9) and the
   luminosity shear: the target is end-to-end NRPT, not converged standalone HMC (cf. TNG cold chains, R-hat 2.7-4.7).
2. **Mock galaxy (CPU, then GPU).** Generator, generated description, manifest and loaders; then a first
   end-to-end NRPT run with ordinary M1 (cost printed first). Section 1 of the plan on its maps.
3. **Warmup readiness check (code, CPU tests).** Diagnostic mode first (arm A, quasar replay, mock
   galaxy), then thresholds with the user. Drift or mismatch in the cold band: rebuild from the latest
   half-window, retune, reassess within budget. Information-limited only: freeze with a warning.
   Invalid or immobile: warmup unresolved. Replay quasar rounds 8–10 and report gaps.
4. **Clean rerun of the mock quasar with the check** against the frozen-rule run, at matched total wall
   time including adaptation. Report age, mass, dust and AGN intervals against the truth.
5. **Complete all three mock-galaxy fits.** Compare A (current M1), B (M1 with improved warmup) and
   C (20-coordinate M3 with six DCT modes per map and the same improved warmup). Compare B and C
   at equal time and equal precision, including setup and adaptation. Track radial contrasts,
   memory, positive M3 weights, geometry-only slots and M1 fallbacks.
6. **Test a common default** if C wins reproducibly. Repeat B versus C on the mock quasar, corrected
   AGN host and TNG from independent starts, each with its own calibration.

Phases (review 2026-12-17): 1 calibrated baseline (readiness; full NRPT on the mock galaxy and the quasar; τ
profiles) → 2 M3 against calibrated M1 → 3 the remaining bottleneck if any (geometry, trajectory scoring on the
collective directions, temperature transport, multimodality) → 4 TNG and the corrected AGN host.

**Sampling precision maps [proposed].** Show per-pixel effective sample size (ESS) for fitted and derived maps
(including SFR and sSFR). Mark unreliable estimates **unresolved**. Report the fraction below ~100 ESS and
suggest more sampling if those regions matter to the user. This warning alone should never extend a fit automatically.

### Separate question about global exploration

- TNG's earlier two starts agreed at β = 1 despite different intermediate distributions. In the
  [fixed-temperature checks](history.md), young/dusty states at β = 0.14 and 1 barely moved under
  the resident kernels. At β = 0.0063, six of eight old/clear states persisted for 1,024 sweeps.
  A poorly matched frozen kernel can make a foreign state appear persistent.
- For both real scenes, use [front and lineage diagnostics](../scripts/cells/nrpt_front_cell.py)
  and compare the states on either side of a flagged band. Distinguish poor transport from separate
  physical solutions. Check the cold physical distributions across starts. A front alone does
  not establish different answers at β = 1.
- If different answers persist with healthy local sampling, revisit the parked crossing and
  weighting options. Never combine unresolved solutions with arbitrary weights. Preserve the
  historical run settings and compare only records available for both versions.
- Pending diagnostic refinement for `ladder_split` is to exclude bands containing an already
  detected front from the baseline at that width. A front contaminated the earlier TNG baseline.

## Adoption gates

Use the same comparison procedure on both real images, with the mock as a controlled recovery
test. Require consistent physical results across starts, precision for the quantities being reported,
known-answer checks and a reproducible benefit at matched total wall time within the hardware budget.
Adopt M3 broadly if gains hold across scenes without loss of reliability. Retain M1 as a fallback.
A fixed-temperature screen alone cannot justify changing defaults. Record inconclusive runs explicitly.

## To do (user 2026-11-25; remembered, not scheduled ahead of the queue)

- **WCS geometry per band:** offset and rotation of each band's pixel grid from its WCS, inside the forward model
  (rotation needs a general area-overlap resampling matrix instead of the separable Wy · image · Wxᵀ). The DECam
  bands were likely rotated onto the Euclid grid: their noise is then correlated along the rotated native lattice,
  which the axis-aligned native binning cannot undo (phase and σ factor only approximate).
- **Lockstep filling (NRPT): implemented 2026-11-25** (VERSION 2026-11-25a, `fill=True` default, with
  `step_limit="none"`); first used by the new model's run 1. Still open: automatic metric grouping of adjacent rungs
  (slots from memory, boundaries by least step loss) and a fixed metric set per rung for heterogeneous states.

- **Emulator validation at the prior boundaries (user 2026-11-25):** besides the uniform-box statistics, states
  with one parameter at its lower / upper bound (every free parameter and generated field), the same per-band
  requirement per face, failing faces flagged in stage 1. Design choices open: block or warn; budget per face.

## Parked — revisit only under the stated condition

| Item | Revisit when |
|---|---|
| SMC for scenes (M ≥ 512) | Shallow configuration bottlenecks on real images, or other hardware |
| NRPT weight-precision write-up (run-derived per-configuration uncertainty) | A real image shows a persistent second configuration at β = 1 |
| Multicanonical / Wang–Landau in V or bias along a learned direction | Independent starts still give different β = 1 answers with healthy local sampling on either image |
| Ridge-window fixed-β test (toy β 0.1–0.35) | A real-image run has ridge-limited stages |
| Old AGN set-up (modular) runs | The user wants an old-set-up comparison |
| Joint MBAR, restricted ladders, umbrella windows (October machinery) | A weight route needs them and the user agrees |
| Within-region kernel work (collective moves, NCMC, feature charts) | Local relaxation limits cost on a real image |
| Tempered transitions, structured / variational reference (V0b failed) | Crossings limit and the path is the cause |
| Per-band tempering path (each band's weight 0 → 1 along one frozen ladder; exact swap ratio Σ_b Δβ_b ΔV_b). Screen: per-band V (summing to the sampler's V) on both lineages and intermediate snapshots (TNG run 2 rungs 59–60; corrected AGN states); bands moving in proportion → park. Then a two-band toy, three fixed paths at matched wall time (bidirectional conversions, ±0.1 weights); a label-free rule only if one path helps. Λ alone is not the objective | The Calzetti AGN host still gives start-dependent β = 1 with healthy kernels |
| Scientific prior changes | Separate from sampler tests |

## Records

- [History](history.md): every result, number, correction and failed attempt.
- Designs: [NRPT shared kernel](nrpt_shared_kernel.md), [global weights review](global_weights_review.md), [scaling plan](scaling_plan.md), [physical kernel](physical_kernel.md),
  [standalone SMC](smc_standalone_design.md), [QSOGen AGN model](qsogen_integration.md), [weight method](hierarchical_weights_design.md).
- [Cell index](../scripts/cells/README.md) covers inputs, outputs and run status, including `tng_origin_memory_cell.py` and `nrpt_front_cell.py`.
- Archived plans: [2026-11-23](archive/new_plan_snapshot_2026-11-23.md), [2026-11-16](archive/new_plan_snapshot_2026-11-16.md), [2026-10-16](archive/new_plan_snapshot_2026-10-16.md),
  [2026-10-15b](archive/new_plan_snapshot_2026-10-15b.md), [2026-10-15](archive/new_plan_snapshot_2026-10-15.md), [maps/exactness log](archive/new_plan_log_2026-10-07.md).
