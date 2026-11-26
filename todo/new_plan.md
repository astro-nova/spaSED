# Global sampler: current work order

Updated **2026-11-24**: TNG second-start NRPT: **the same β = 1 state from a young/dusty start** (the start's lineage
converted at cold β in warmup); the front moved (hysteresis). AGN host NRPT deferred (cap-bound reflections). Previous plan:
[archive/new_plan_snapshot_2026-11-23.md](archive/new_plan_snapshot_2026-11-23.md).
Details and numbers: [history.md](history.md); cells and how to run them: [cell index](../scripts/cells/README.md);
pipeline spec: [cleanup_review.md](cleanup_review.md), [pipeline_rework.md](pipeline_rework.md).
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
- **NRPT with the shared physical kernel** (`nrpt_physical.py`, [design](nrpt_shared_kernel.md)): toy passed;
  TNG finished in 6.74 h (N 98, Λ 48.1). Version 2026-11-23c: production from the last pilot half with ladder,
  metrics and steps frozen together (23b); lineage origins, warmup per-sweep records, snapshots (23c, recording
  only). After-run tools: `ladder_split`, `lineage_sides`, `run_fixed_beta`, `origin_profile`.
- **Standalone waste-free SMC** (`smc_mutation.py`): toy passed (dense metric, 1.1 h); TNG reached β 1.4e-3 in
  1.3 h. **Parked for scenes on this GPU [observed]:** ~104 stages on TNG (A1 from NRPT's per-rung V; √π Λ/√ln 2 =
  103); throughput 1.13 ms per chain-gradient at batch 64 (128 out of memory; ≤ 1.3× gain over 16); M 512 / P 20
  projects to 10–16 h kernel time at 69 × 69 (13–21 h at 80 × 80), M 2048 to 39–64 h. Revisit only with shallow
  configuration bottlenecks or other hardware.
- **Pipeline:** the six stages still run the production NRPT (`fitting/jax_pt.py`, several algorithms combined);
  streamlining waits for the sampler decision.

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
  **Next [user 2026-11-25]:** remake the native bands (shared phase per instrument, offsets applied), Calzetti +
  AGN screen, rerun stages 1–3, then a new run 1 (step-limit fix pending the user's choice).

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
7. **The freeze mismatch was a minor contributor**; production now starts at the last pilot (23b).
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
- **[open, parked]** The ridge window (toy β 0.1–0.35); the scalable metric's accuracy against the dense one.

## Active decision

**Does the current NRPT procedure need a crossing mechanism?** Decided by **start dependence of the whole
procedure** on each image: NRPT from a start in the other lineage. **TNG: same β = 1 from both starts** (run 2).
AGN host: open (its NRPT is blocked by cap-bound reflections). Same on both → pipeline = NRPT + front detection
(+ the origin line), no weights. Different on either → a step-3 mechanism (user's choice).

## Next steps

### 1. TNG option 2 [observed 2026-11-23; history] (`nrpt_front_cell.py` [F3]–[F4])
- Young/dusty states at β 0.019 / 0.14 / 1 under the frozen cold kernels: acceptance 0.30 / 0.06 / 0.01 (production
  0.94–0.96); at β 0.14 and 1 the chains barely move. **Uninformative about the posterior** (the kernels fit the
  resident state); β 0.019 impaired. V deficits (z down to −600) are not weights.
- Old/clear states at β 0.0063 (inside the band), healthy kernel (0.84 vs 0.82): 6 of 8 persist over 1,024 sweeps,
  1 converts, 1 partly: **slow decay; the front is a real bottleneck there.**
- Lesson for both images: a fixed-β test of a foreign state needs a kernel adapted to it; the frozen production
  kernel shows only why NRPT splits (a foreign state cannot relax at a rung tuned to the resident state).
  [F4]'s reference fixed to the resident lineage (the envelope was inflated by other-lineage states).

### 2. AGN host, new model: NRPT [authorized 2026-11-23 with the preliminary metric fix; tests first]
**Model change first (user 2026-11-24; [parametric_agn.md](parametric_agn.md)):** the per-pixel AGN map + radial
prior (≈4,096 sampled coordinates near a wall: the 2026-11-23 reflections) is replaced by a parametric AGN: analytic
profiles (point, Gaussian, Moffat, Sérsic) with a free centre, deposited on the model grid (quadrature points +
quadratic B-spline weights) as derived per-pixel maps; only log L_total, centre and shape are sampled. **Code written
2026-11-24 (point source; review fixes; tests passed; stage 1 rebuilt, stage 2 running on the emulator)**; next:
stage 3 (the refinement now includes the source's total and centre: no `refine_fields=["logmass"]`), the PSF check
[P0] (`psf_bspline_check_cell.py`), and the short [N1] below. Steps 1–5 below apply after it (the radial-prior metric fix unused).
**Blocker [observed, probe]:** the metric's prior part has no curvature for `log_lagn_5500` (RadialDecayPrior
is not in the metric parts; no continuity prior on that field): singular at β 0, near-singular at small β.
Fixed (preliminary, 2026-11-23): the radial prior's diagonal precision r²/r_scale² in the metric parts and the
scalable metric (`diag_prec`). Open: the probe must also perturb shared parameters (its populations hold them fixed).
**Before the night call (short, in order):**
1. Stages 1–3 on the new model (`initial`, `config`, WORKDIR); stage 3's single start is `init_theta`. Check the
   QSOGen emulator (`emu_agn_qsogen.pkl`) is loaded: without it the full spectral model runs (far slower).
2. [S0] `target` for the new model (`scene_target_cell.py`; split out of the parked SMC cell).
3. Memory settings for this image: `scalable_metric_tng_probe_cell.py` (tens of minutes; GB and κ per patch) or
   choose patch / `rungs_per_band` directly and let the driver's resident-memory check refuse what does not fit.
   Memory settings are measured per image, not copied from TNG.
4. `nrpt_physical_cell.py` [N0] with TNG's method settings (n_rounds 10, n_chains_initial 10, max_collisions 7,
   Buchholz rule, batch 16) plus `snapshot_every=128`, `record_warmup=True`; a fresh N_PATH in the AGN WORKDIR.
5. A short [N1] call (rounds 1–3, minutes) and its round lines; then resume with the night cap (~10–11 h).
**Recorded by the run (23c):** per sweep in warmup and production: V, replica indices, every rung's summaries,
lineage origin (start copy / initial reference draw / rung-0 draw) and founding sweep; production also swaps,
acceptance (realised, probability), squared jump, ε L, divergences, caps, collisions, cold states every 10; all-rung
snapshots at every round end, the freeze, every 128 production sweeps and the end; timing by phase; round records
(ladder, Λ, rejection, acceptance, steps).
**Analyses after the run (CPU first):**
1. `nrpt_report`: cost by phase, Λ, acceptance, τ (three estimators), the origin line (rungs still descending
   from the start).
2. `nrpt_front_cell.py` [F0]–[F2] unchanged: fronts against the run's own baseline, lineages, V separation,
   the option-2 design and cost. Warmup records: when each front formed; origins per round.
3. Benchmark evaluation only (no method inputs): per-rung quantiles of dust1 and of the AGN / logzsol level
   summaries, as [O1] did on TNG. The October configurations may not exist in the new model. **New candidate
   pair (integrated fit 2026-11-23):** AGN-bright + ~0.9 Gyr host vs AGN-faint + ~70 Myr starburst (SFR ~10^3);
   per rung: summed AGN luminosity and the age / SFR summaries; which mode stage 3's start is in.
4. If a front is found: [F3]–[F4] only for the healthy-kernel arms (inside the band); the decisive test is a
   second AGN run from a start in the other lineage (step 3). If none: the origin line says whether β = 1 still
   descends from the start (then start dependence is untested: a second start likewise).
**Caveat for the tandem comparison:** TNG ran driver version pre-23a (production after a final rebuild), AGN
runs 23c; the sampler differs only by the freeze fix. **The TNG run has none of the 23c records** (no lineage
origins, no warmup per-sweep records, no snapshots beyond its final states; also no timing records): on TNG,
lineages come from `ladder_split` / `lineage_sides` on production `rep`, start dependence from the first-round
ladder (`n_hot_initial`) and [O3b]. Compare the images only on records both runs have; origin-based answers exist
for the AGN host alone unless TNG is rerun (not planned).

### 3. Start dependence on both images [proposed; ~7 h GPU each, nights after step 2]
- **TNG [observed 2026-11-24, [N2] + [N2s]; history]: same β = 1 answer.** From run 1's rung-33 young/dusty
  state: 5.60 h, N 93, Λ 48.4, 0 round trips; front at β 0.12–0.14 (run 1: 0.004–0.019). [F0] ranks rungs 58–61
  first (p_rel 6e-4); second, rungs 72–92 (p_rel 0.009) with no state change across it ([N2s]): slow cold-side
  transport. **Front detection needs a state comparison across a flagged band** before the pipeline reads it as two
  configurations (design item for the pipeline). **TNG settled (user 2026-11-24):** the β = 1 answer does not depend
  on the start; no further TNG checks. Open there: start-dependent cold ESS (19–65 vs 70–205). A start-dependence diagnostic under the
  benchmark rule, not a method input. Reading: β = 1 old/clear again → the procedure recovers the cold state
  without the optimizer; young/dusty → the β = 1 answer rests on the start.
- **AGN host:** the same, from a state of its run's other lineage if it shows a front (else from a second,
  automatically chosen start: design after step 2).
- Same answer on both images → the sampler stage = NRPT dev driver + `ladder_split` + the origin line; then
  streamline the six stages to it (config classified: numerics / automatic / statistical threshold). Different on
  either → step-3 mechanism (user's choice; cost bounded first).
- `ladder_split`: compute the per-width baseline without bands containing an already-found front (at large widths
  the median is contaminated: 0.00 at width 35 on TNG).

## Adoption gates

Both images before adoption; matched wall time when comparing samplers; a screen never waives the gates. Gate
thresholds are the user's; restate them for the chosen sampler (the NRPT-era E1–E5 wording is in the archived plans).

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
| Multicanonical / Wang–Landau in V; bias along a learned direction | Step 3 gives different β = 1 answers from the two starts (either image) |
| Ridge-window fixed-β test (toy β 0.1–0.35) | A real-image run has ridge-limited stages |
| Old AGN set-up (modular) runs | The user wants an old-set-up comparison |
| Joint MBAR, restricted ladders, umbrella windows (October machinery) | A weight route needs them and the user agrees |
| Within-region kernel work (collective moves, NCMC, feature charts) | Local relaxation limits cost on a real image |
| Tempered transitions, structured / variational reference (V0b failed) | Crossings limit and the path is the cause |
| Per-band tempering path (each band's weight 0 → 1 along one frozen ladder; exact swap ratio Σ_b Δβ_b ΔV_b). Screen: per-band V (summing to the sampler's V) on both lineages and intermediate snapshots (TNG run 2 rungs 59–60; corrected AGN states); bands moving in proportion → park. Then a two-band toy, three fixed paths at matched wall time (bidirectional conversions, ±0.1 weights); a label-free rule only if one path helps. Λ alone is not the objective | The Calzetti AGN host still gives start-dependent β = 1 with healthy kernels |
| Scientific prior changes | Separate from sampler tests |

## Records

- [History](history.md): every result, number, correction and failed attempt.
- Designs: [NRPT shared kernel](nrpt_shared_kernel.md), [global weights review](global_weights_review.md),
  [scaling plan](scaling_plan.md), [physical kernel](physical_kernel.md), [standalone SMC](smc_standalone_design.md),
  [QSOGen AGN model](qsogen_integration.md), [weight method](hierarchical_weights_design.md).
- [Cell index](../scripts/cells/README.md): cells, inputs, outputs, run status (TNG front: `tng_origin_memory_cell.py`,
  `nrpt_front_cell.py`).
- Archived plans: [2026-11-23](archive/new_plan_snapshot_2026-11-23.md), [2026-11-16](archive/new_plan_snapshot_2026-11-16.md),
  [2026-10-16](archive/new_plan_snapshot_2026-10-16.md), [2026-10-15b](archive/new_plan_snapshot_2026-10-15b.md),
  [2026-10-15](archive/new_plan_snapshot_2026-10-15.md), [maps/exactness log](archive/new_plan_log_2026-10-07.md).
