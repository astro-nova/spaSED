# Scaling plan: SMC cost on the real scene, and weighting at larger dimension (for review, 2026-11-23)

Context: `global_weights_review.md` (§ Scaling runs). On the 13-d transition target, SMC M2048/P20 gave the best
per-run accuracy observed at matched elapsed time: RMS 0.087, 4 of 5 runs within ±0.1, no extinctions, 93 s. Five
runs do not establish dependable single-run performance, and scene cost is open.

**User constraint (2026-11-23):** a TNG run of ~100 h is not feasible. The budget is < 10 h per source at ~80 × 80
(plan goal). Tolerance ±0.1 per run; a single fit per image.

## Corrections adopted from the review (2026-11-23)

- **The 100–230 h figure is a conditional projection, not a measured exclusion.** It multiplies the measured M256/P10
  stage cost by ~16 and an extrapolated 160–360 stages. It assumes linear scaling in M and P, comparable trajectory
  lengths and throughput, and that the early path predicts the stage count. Wording from now on: "under the current
  extrapolation this setting substantially exceeds the budget; a bounded measurement is needed before committing".
- **NRPT's 6.74 h on TNG is a completion time,** not evidence of comparable global-weight accuracy there.
- **Failure rates.** About 60 runs give a one-sided 95% upper bound near 5% only if all 60 succeed, with a fixed method
  and independent runs, planned in advance. Runs with failures do not give that bound, and running until a streak of
  successes appears is not allowed (the rule of three concerns zero observed failures).
- **Dimensions.** The existing target has one field plus one scalar: a 30 × 30 version has 901 dimensions, not
  ~4,500, unless fields are added.
- **What a larger synthetic target can show.** With the real metric it tests high-dimensional sampling behaviour. It
  cannot reproduce the galaxy likelihood's cost, so it cannot decide whether an 80 × 80 galaxy fits in 10 h.

## Part A: bounded cost measurement on the actual TNG model

Purpose: test the assumptions behind the projection. **Decision (user's caveat): if the measured costs project an
SMC setting beyond 10 h on TNG, that setting is not feasible for scenes, whatever its toy accuracy.**

**A1. Stage count from existing data (CPU, minutes; no new run).**
- The finished TNG NRPT checkpoint stores V at every rung for 1,024 production sweeps on 98 βs spanning 0 to 1.
- With SMC's rule (ESS fraction 0.5 after reweighting), a Gaussian V gives Δβ ≈ √(ln 2) / sd(V(β)). So the stage count
  is ≈ ∫ sd(V(β)) dβ / 0.833, integrated over the rungs (trapezoid in β).
- Report the integral, its sensitivity to non-Gaussian V (the empirical ESS fraction of the reweighting at each rung
  spacing), and a cross-check against the 13 stages the TNG SMC-S run actually took to β 1.4e-3.
- Rough preview, not a result: Λ ≈ 48 and λ ≈ sd(V) / √π for Gaussian V give ∫ sd dβ ≈ 85, i.e. ~100 stages.
- Same target V and reference as SMC-S, so no tuning is transferred; it is a property of the path.

**A2. Per-stage cost versus M (GPU, ≤ 1 h).**
- Standalone SMC on TNG, the affine_scalable kernel, fixed P 20, M ∈ {256, 1024, 2048}, a few stages each from β = 0.
- Record per stage:
  - time split: metric build, pilot, sweeps, commit;
  - transitions per second;
  - mean L from SMC's own pilot;
  - kernel calls and batching;
  - peak device and host memory (the M2048 × P20 population is ~3.9 GB of states).
- Early stages only, so trajectory lengths at high β are not measured here.

**A3. Projection (CPU).**
- Total ≈ Σ over stages of M × P × E[L](β) × (time per leapfrog step at that M).
- Stage spacing from A1; throughput from A2.
- E[L](β) from SMC's own early stages, with the TNG NRPT run's frozen E[L] per rung as a sensitivity bound only. That
  is a measured property of the same target and kernel family, labelled as a proxy, not a transferred setting.
- Report the projection for M 512, 1024 and 2048 at P 20, with its assumptions listed.
- Outcome against the decision above: feasible, infeasible, or needing a lever. Levers include fewer stages (a
  reference closer to the posterior; the October V0 attempt failed) and cheaper transitions.

## Part B: a larger known-answer target, controlled

Purpose: weighting accuracy and transport as dimension grows. This is evidence about scaling, not certification of
scene performance.

**Construction (same family as `tests/dev/nrpt_targets.py`).** Two linear-Gaussian components, exact at β = 1, on an
n × n grid with F fields plus shared parameters.

- **Size scaling (bottleneck held fixed).** The narrow component is narrower (precision factor c) only along a FIXED
  k-dimensional subspace: the shared offset and k − 1 collective modes. Its relative volume, and hence its
  intermediate-temperature weight profile, then stays the same as n and F grow. (If it were narrower in every
  data-informed direction, as now, adding dimensions would deepen the bottleneck and mix size with difficulty.)
- **Difficulty scaling.** Deepen the bottleneck by raising c or k, specified before any run, independently of sampler
  results.
- **Sizes:** 13-d (the current target, reproduced), 30 × 30 × 1 + 1 = 901-d, and 30 × 30 × 5 + 1 = 4,501-d (five
  fields, as in the scenes).

**Validation before sampling:**
- the exact β = 1 occupancy and moments;
- box truncation (±5 sd of both components);
- intermediate-temperature weights only where truncation is negligible (the β range stated), otherwise labelled
  approximate.

**Measurement:**
- NRPT, and SMC at M 512 and 2048 with P 20, at matched elapsed time.
- Per run: within ±0.1, extinctions, RMS, every seed.
- Also SMC's stage count and smallest component weight along the path; NRPT's Λ and component-switch rate; time.
- 5 seeds per variant and size.
- Budget to be set before running (proposal: ≤ 2 h in all, CPU for 13-d and 901-d, GPU for 4,501-d).

## Amendments (review 2026-11-23, adopted)

**What existing profiling shows.** No identified remaining 10× speed-up.
- Already taken: resident metrics and L-sorted batches (TNG NRPT ~25 → ~9 s per sweep; different runs, not a
  controlled ratio). SMC shares one stage metric and already sorts by L, so it does not automatically inherit that.
- Smaller gains: a coarser patch was ~8% cheaper per step, with worse conditioning; metric builds ≤ 0.7 min per round,
  transfers 0 in NRPT.
- Earlier improvements (coordinates, removing the shear on TNG) are in the no-shear baseline and cannot be counted
  again.
- Candidate, unmeasured: SMC's movement routine runs batches in a Python loop and converts each batch's outputs to
  NumPy (transfers and synchronisation points). Removing a component that is 10% of runtime gives only 1.11×. From a
  100–230 h projection, 10 h needs **10–23×** overall, i.e. eliminating ~90–96% of the runtime or large gains across
  its dominant components.

**A1.** An estimate, not a determination. Compare the Gaussian step with the empirical reweighting step and with the
observed early SMC stages. Report variation across time blocks of the production run. Label the result **conditional
on the configurations the checkpoint represents** (NRPT's global coverage is unverified; missing configurations
distort the energy distribution and hence the count). A confirmed ~100 stages would revise the projection downward;
it is not a speed-up.

**A2.** Look explicitly for enough savings to meet the budget, under **one overall profiling budget** (all M values
included; a few stages at each of three M may not fit in 1 h under the existing projection, so the stage counts per M
are set from the first measured stage). Measure:
- time inside likelihood / gradient evaluation, metric operations and reflections;
- host–device transfers and synchronisation (JAX is asynchronous: block on results to separate device compute,
  transfers, waiting and compilation);
- useful work versus padding and waiting for the longest trajectory in a batch;
- throughput versus batch size, as well as versus M.

**A3.** Scenarios, including later-temperature uncertainty. Early-stage throughput plus NRPT's trajectory lengths is a
projection input; NRPT's lengths are **not an upper bound** on SMC's. Include pilot work, metric builds, recording and
transfers explicitly. If needed, add bounded fixed-temperature kernel timings across the path, labelled as timing
diagnostics, not SMC sampling results. **"Needs a lever" means a specific measured bottleneck with enough potential
savings to reach 10 h**, not open-ended optimisation. **Stop rule:** if unavoidable likelihood work alone already
exceeds the budget for an SMC configuration, that configuration is not advanced.

**Part B.** Restricting the narrowing to fixed directions is not enough by itself: scales, separation, coupling to the
added fields and truncation can still change with grid size. Construction: keep the same component-distinguishing
distribution and add **identical nuisance-field factors to both components**, so they cancel from the relative
weights. Verify that cancellation (component weights and the intermediate profile unchanged across sizes) before
reading results as size scaling.

## Order and what stays unchanged

1. A1 (no new run). A2 is designed in detail and implemented once A1's number is in: a stage count far above ~100
   would already exclude M2048 under any plausible per-stage cost. Then A2 → A3 under one profiling budget.
2. If A3 leaves an SMC setting feasible, or a lever worth testing, then Part B, then a planned reliability campaign
   on the candidate: n runs fixed in advance, every run counted.
3. If A3 excludes SMC at the needed M, record it. Part B then serves NRPT and the weighting question, not SMC's cost.

Pipeline unchanged; NRPT stays the runnable baseline (6.74 h on TNG, completion only).

## Questions for the reviewer

1. Is the stage-count estimate from NRPT's per-rung V (A1) sound, given SMC's empirical-ESS rule and non-Gaussian V?
   What cross-check would you require beyond SMC-S's 13 measured early stages?
2. A2 measures only early stages. Is SMC's own E[L] from those stages, with NRPT's E[L] profile as a sensitivity bound,
   acceptable for the projection?
3. For Part B: is "narrower only along a fixed k-dimensional subspace" a sound way to hold the bottleneck fixed while
   size grows? Which k and c?
