# Global sampler work order

Updated **2026-12-21**. Physical-coordinate NRPT in [spased/dev](../../spased/dev/nrpt_physical.py)
is the leading candidate. **Mock galaxy v2 (history 2026-12-18): reliability test 1 fails G4.** Four fresh runs (two
automatic starts × two seeds) disagree beyond Monte Carlo error (3 of 16 summaries resolved and R-hat ≥ 1.01, 13
unresolved, 0 agree; gaps up to ~1.9 sd). **[observed]** Stiffness varies ~340-fold and predicts numerical
runaways. Its contribution to G4 remains open. The completed screen stopped with two blocks unresolved at 5%.
The [five-way replay](../stiffness_remedy_design.md#33-paired-fixed-budget-replay-on-mock-v2) is done (history 2026-12-20).
**[observed, bounded funnel]** Capping eliminated observed cold failures. Step-size efficiency ranking unresolved.
See the [three-way mock-galaxy comparison](../12_17_plan.md#required-end-to-end-comparison-on-the-mock-galaxy),
[pipeline redesign](../pipeline_redesign.md), [cleanup review](../cleanup_review.md) and [pipeline rework](../pipeline_rework.md).
Labels: **[observed]** measured · **[reported]** user report, not yet recorded · **[hypothesis]** untested ·
**[proposed]** not authorized · **[authorized]** cleared to run.

## Goal

One general, adaptive global sampler for scene fits, under 10 h per source (~80 × 80, user 2026-11-18), across
images, models, filters and supported priors; no manual regional fits merged with unknown weights. Computed
configuration weights are acceptable when the procedure discovers the configurations itself. Adoption needs
evidence on both the AGN host and the TNG galaxy. Fixed hardware (12 GB GPU, planned at 11 GB for leeway; user 2026-12-17; a better GPU is out of the question).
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
- **NRPT with the shared physical kernel** ([design](../nrpt_shared_kernel.md)). The current driver
  uses frozen production, supports extensions and records warmup, lineages and snapshots. Version
  2026-11-25a defaults to filling batches and no pilot step limit. December additions include
  `rebuild_rung_kernel` and extendable fixed-temperature comparisons. Older results below used
  different versions. Check the recorded settings before comparing runs.
- **Standalone waste-free SMC** (`smc_mutation.py`): toy passed; **parked for scenes on this GPU [observed]:**
  ~104 stages on TNG, M 512 / P 20 projects to 13–21 h kernel time at 80 × 80 (history 2026-11-18 → 23).
- **[Pipeline redesign](../pipeline_redesign.md) implemented 2026-12-17 [code; server tests pending]:** the workflow
  runs a copy of the dev NRPT in `spased/inference`; the dev driver and metric stay unchanged for this experiment
  (copy, don't move). Port an adopted metric change afterwards; keep the experimental metric opt-in.

### Mock galaxy [observed 2026-12-17 → 20; history]

- **v2 A and B** (continuity 1.0 / 1.0 / 0.5, seed 0): B's readiness look passed, no rebuild; warmups diverge from
  round 2 (arms unpaired); cold acceptance 0.88 / 0.48; B − A ~3 MC errors, B drifting after its freeze.
- **Reliability test 1 [observed]: G4 FAILS** (s0 / s1 × seeds 1–4, `fitting_repeat/`). R-hat ≥ 1.01 resolved: log
  mass formed 1.09, dust2 inner−outer 1.07, dust2 DCT centre 1.08; 13 unresolved (R-hat to 1.28). s1 runs agree
  closely; s0 runs differ and keep start lineages (4, 3 of 29 rungs). Cold acceptance 0.67 / 0.47 / 0.20 / 0.48, cap
  8–61%, divergences 11–15%; 5 of 6 runs on this mock froze a degraded cold kernel (only A healthy).
- **Attribution + replay + stiffness [observed]:** capped drifts are runaways (energy error 1e7–1e9), not corner
  traps; the start state's ε√λ predicts them (B 21/23, s0/seed2 39/40). s0/seed2's states are 30–100× stiffer under
  every metric; the stiffest states have the smallest tau in every run. Same class as the toy (11-17), AGN (11-25).
- **Completed screen [observed]** 16 passed, 2 unresolved, 0 failed. Across 2,322 paired transitions, capping
  reduced runaways from 762 to 4, all beyond calibration coverage. The median capped/uncapped movement
  objective per leap was 0.243. In separate stress testing on s0/seed2 states, four of five other runs' settings
  gave 47–74% capped runaways versus 0% with s0/seed2's own settings. Keep stress results out of tuning.
- **v2 truth check [observed]:** emulator = exact = generator at the truth; stored V exact; χ²_ref 16,742 (poor stage-3
  start). Truth χ² 942 vs draws 922–964; draws' maps carry prior-typical roughness. Recovery shared: logzsol −1.15
  (−0.30), dust2 0.83 (0.36), dust gradient reversed; tage structure and clump barely informed (KS 0.08–0.29).
  The v1 continuity explanation does not hold on v2 (truth's continuity −22.8).
- **v1 (history 2026-12-17):** 18 × 18, z = 1, 974 parameters; arm A (M1) mixed (cold τ ≤ 15.8 sweeps) but missed
  the truth (tau 6.7 ± 2.2 vs 1; flat tage; dust2 rising outwards; clump absent). No ridge; the procedure's smooth
  start beat the truth by 115 nats (continuity prior ~158 vs data 42): **[reading]** the target's offset (continuity
  widths vs the mock's gradients), not a missed solution; not proven. The u / g misfit (~3–4σ) was the only
  truth-free hint of prior–data tension **[user concern: no diagnostic flagged the miss]**.

### Mock quasar [observed, 2026-12-10 → 17; history 2026-12-17]

- [Cold-chain investigation](../qso_mock_cold_slow_mode.md): 8 shared parameters, 2,304 pixel masses, 67 rungs,
  4,096 production sweeps. PC1 trades age and mass against dust, metallicity and AGN luminosity. The cold
  metric slot (rungs 64–66) was built mid-relaxation, 8.2 production sd from where production sat.
- **Fixed β = 1 (X1 frozen vs X2 rebuilt M1, 16 starts):** X2 moves tage 4.4× further per sweep (the metric's centre
  and scale). At 4,096 sweeps neither converged (R-hat 1.36 / 2.04; τ still rising, ≥ ~85 / ~110 sweeps): production
  was not stationary along PC1; slow mixing, no demonstrated bug. If X2's level is the posterior, the shared quantities
  sit ~1–2σ from the truth (tage ~1σ, log M and dust2 ~2σ).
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
- **Run 2 (young/dusty start, 5.60 h): β = 1 old/clear, matching run 1** (|d| ≤ 0.64 half-widths); front at β
  0.12–0.14 (**hysteresis**: intermediate β start-dependent, β = 1 not). The freeze caught rungs 59–60
  mid-conversion; cold ESS 19–65 vs run 1's 70–205.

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

## Lessons recorded (2026-11-19 → 12-17; details in history)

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
12. **Passing convergence diagnostics is not recovery** (mock galaxy arm A): τ, round trips and lineage describe
    the explored configuration only. On mocks compare the truth's terms (χ² per band, priors) with the draws', and
    compare like with like: smooth points carry a ~d/2 typical-set lead over draws (the posterior mean is no mode).

## Open uncertainties

- **[answered for two starts, TNG]** β = 1 the same from two starts (run 2); intermediate β start-dependent.
- **[open, AGN host]** Does the new model have fronts or several configurations at β = 1 with the current kernel?
- **[open, both]** A crossing / weighting mechanism if anything persists at β = 1: V-bias (REMUCA / replica-exchange
  Wang–Landau), a bias along a run-learned direction, computed weights between lineages. None prioritised.
- **[open]** NRPT per-run weight precision on the transition target (write-up deferred; parked table).
- **[open, mock galaxy v2]** The posterior (hence the recovery miss) is unknown until the cold kernel mixes reliably.

## Active decision

**Which step-size rule merits further testing at matched total time?** Compare the frozen pilot distribution,
a calibrated ceiling and one delayed retry. Keep kernel and ladder development separate (user 2026-12-21).
**[observed, toy]** Capped had 0/7,296 cold failures. Both remedies passed validation on seeds 1, 3 and 4.
Seed 2 was unresolved at the second-coldest rung. No remedy run resolved all collective τ estimates.
**[proposed]** Prefer capped for further comparison with baseline. No default change or efficiency ranking.

## Next steps [proposed]

The [warmup statistics](../nrpt_readiness.md) and [M3 derivation](../nrpt_m3.md) await numerical checks and independent review.

1. **Quasar fixed-β: closed [observed].** X7 round trip at float32 rounding; X6 chains keep their starts (0.89):
   slow mixing, no wrong kernel. Deferred: X9, the luminosity shear. [Readiness replay](../../scripts/cells/qso_mock_readiness_replay_cell.py): round 10 g 13.5, h 1.83 (history).
2. **Mock v2 replay [observed]** Retry moved 2–4× capped in easy states and ~0.5× in stiff ones. Counting
   final-trajectory failures gives both remedies 16 passes and 2 unresolved blocks. Adaptive dropped (stalls).
   **Step adaptation [proposed]** Set retry aside absent a demonstrated gain over capped. Assess capped
   against baseline on numerical stability, reference accuracy and ESS per total second including validation.
   Keep insufficient precision unresolved. No further transport diagnostics, slices or luminosity shear here.
   **[authorized]** Generate 3 × 3 at 0.6″ with binned bands. **[proposed]** Check the scene and dynesty reference.
   G4 awaits a pairwise criterion. Open in design § 7 are H1/H2 and the all-resolved Lanczos policy.
   Later work covers the reference posterior and SBC. Dust-floor, fixed-logzsol and cap changes remain deferred.
3. **Warmup readiness check (paused with development).** Implemented (diagnostic / active); on mock v2 4 of 5
   degraded kernels passed it (only s0/seed1 flagged, as drift); it tests drift and centre, not acceptance. Thresholds unconfirmed.
4. **Clean mock-quasar rerun with the check** (paused): vs the frozen-rule run at matched total wall time.
5. **Complete all three mock-galaxy fits** (paused). Compare A (current M1), B (M1 with improved warmup) and
   C (20-coordinate M3 with six DCT modes per map and the same improved warmup). Compare B and C
   at equal time and equal precision, including setup and adaptation. Track radial contrasts,
   memory, positive M3 weights, geometry-only slots and M1 fallbacks.
6. **Test a common default** if C wins reproducibly. Repeat B versus C on the mock quasar, corrected
   AGN host and TNG from independent starts, each with its own calibration. **Phases ([gates](../sampler_gates.md#5-phase-order)):** calibrated
   M1 on both mocks → M1 vs M3 → TNG and AGN host → gate outcomes across the suite → highest-priority failure.

**Sampling precision maps [proposed].** Show per-pixel effective sample size (ESS) for fitted and derived maps
(including SFR and sSFR). Mark unreliable estimates **unresolved**. Report the fraction below ~100 ESS and
suggest more sampling if those regions matter to the user. This warning alone should never extend a fit automatically.

### Separate question about global exploration

- A poorly matched frozen kernel can make a foreign state look persistent (TNG fixed-β checks). For both real scenes
  use [front and lineage diagnostics](../../scripts/cells/nrpt_front_cell.py); a front alone does not establish
  different β = 1 answers. If different answers persist with healthy local sampling (or the mock galaxy's tau ≈ 1
  configuration turns out missed), revisit the parked crossing and weighting options; never combine unresolved
  solutions with arbitrary weights. Pending: `ladder_split` should exclude bands holding a detected front.

## Adoption gates

Stopping rule, evidence standards and entry criteria: [sampler_gates.md](../sampler_gates.md). Same procedure on both
real images, mocks as controlled recovery tests; adopt M3 only if gains hold across scenes (M1 the fallback).
A fixed-temperature screen alone cannot justify changing defaults. Record inconclusive runs explicitly.

## To do (user 2026-11-25; remembered, not scheduled ahead of the queue)

- **WCS geometry per band** (offset and rotation inside the forward model; needs a general area-overlap matrix).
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

- [History](../history.md): every result, number, correction and failed attempt.
- Designs: [NRPT shared kernel](../nrpt_shared_kernel.md), [global weights review](../global_weights_review.md), [scaling plan](../scaling_plan.md), [physical kernel](../physical_kernel.md),
  [standalone SMC](../smc_standalone_design.md), [QSOGen AGN model](../qsogen_integration.md), [weight method](../hierarchical_weights_design.md).
- [Cell index](../../scripts/cells/README.md) covers inputs, outputs and run status of the active cells (e.g. `nrpt_front_cell.py`);
  finished development work (cells, scripts, tests) is in [scripts/archive](../../scripts/archive/README.md) (2026-12-20).
- Archived plans: [2026-11-23](new_plan_snapshot_2026-11-23.md), [2026-11-16](new_plan_snapshot_2026-11-16.md), [2026-10-16](new_plan_snapshot_2026-10-16.md),
  [2026-10-15b](new_plan_snapshot_2026-10-15b.md), [2026-10-15](new_plan_snapshot_2026-10-15.md), [maps/exactness log](new_plan_log_2026-10-07.md).
