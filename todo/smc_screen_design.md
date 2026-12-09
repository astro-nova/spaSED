# SMC screen: modernized tempered SMC as a weighting comparator (design)

Written and reviewed **2026-10-22**, after the SMC reassessment in [history](history.md). A design, not a
work order: the [plan](new_plan.md) decides when it runs (after the next K3 checkpoint, if the hybrid estimate stays
start-dependent; before any regional reference bridge). Nothing here is built yet.

## Question and recommendation

Can tempered SMC built on today's production kernel deliver reproducible region weights for the AGN host, including
region 2, at a cost comparable to the hierarchy? **Worth a bounded screen; not yet justified as a replacement.**
A failure applies to the tested configuration. A promising screen justifies further validation, not scientific adoption.

The October 3 pilot used an older kernel and failed as independence proposals faded. K1 undermined the subsequent
claim that all relevant within-region relaxation takes hundreds of sweeps: sampled summaries often decorrelated in
~20–50 sweeps, with acceptance ~0.9. Those finite records do not establish mixing in every direction or region.
Global SMC avoids restricted ladders, anchor handoffs and cold boundaries imposed at hot temperatures. It still faces
poor overlap, transiently rare regions and inadequate mutation. Small CESS-chosen steps are substantially different
from large quenches; neither those quenches nor K1 determine the necessary sweeps per SMC step.

## Target and path

- Path: π_β ∝ q(θ) exp(β V(θ)), β: 0 → 1. q is the exact production reference, sampled by
  `draw_exact_prior`; q = the normalized joint prior on the AGN host, and V = ln L + ln p − ln q = ln L here.
  Preserve the production transforms, Jacobians and forward-model numerics. Host weight calculations use float64.
- Start with N independent exact draws of q and normalized weights W_i = 1/N. No lifted seeds or optimization.
- All mutations target the unrestricted π_β. Region labels only evaluate the output; they do not restrict sampling,
  choose temperatures, choose mutation lengths or reserve particle allocations.
- Record likelihood offsets and normalization conventions. The evidence estimate is ln Z(1) − ln Z(0); call it
  absolute log evidence only when all required constants are included and consistent across methods.

## Algorithm and weight bookkeeping

For each step, let W_i be the current normalized weights, a_i = δ V_i and β' = β + δ.

1. **Choose β'.** Use the largest δ ≤ 1 − β with fractional conditional ESS
   cCESS(δ) = (Σ_i W_i exp(a_i))² / (Σ_i W_i exp(2a_i)) ≥ 0.8.
   Take the endpoint if it meets the threshold; otherwise bisect. This is CESS/N, not the ordinary ESS of the
   accumulated weights. Evaluate sums in log space.
2. **Reweight before mutation.** Compute log R = logsumexp(log W_i + a_i), add log R to the running log evidence,
   and replace log W_i by log W_i + a_i − log R. A plain mean of incremental weights is correct only when incoming
   W_i are uniform.
3. **Resample if ESS = 1/Σ_i W_i² < 0.5 N.** Use systematic resampling and record the parent indices.
   After resampling set W_i = 1/N; otherwise keep the unequal weights. Resample particle states and ancestry,
   not temperature-specific kernel settings. Record ESS both before and after resampling.
4. **Mutate at β'.** Apply the production HMC/slice/independence mixture for a fixed number of full sweeps, as below.
   Carry the resulting weights with the particles. Recompute/cache V for the next step.
5. **Checkpoint.** Store β, states, normalized log weights, cumulative log evidence, ancestry, RNG states, settings
   provenance and completed mutation sweeps. Resume must not repeat a weight update or resampling operation.

**No absolute minimum β increment.** The proposed 1e-6 floor could skip the most difficult initial range.
Use float64 host arithmetic, and use the actual representable temperature passed to the target in the weight
increment too. Check that β advances and the selected step satisfies CESS within a declared numerical tolerance.
If no representable step does, stop with a numerical failure; do not force a larger step. Do not silently round
an unfinished path to β = 1.

The final output is the weighted β = 1 population and the sum of log R increments. Adaptive temperatures remain
part of this screen, but no finite-N unbiased-evidence claim is made for this adaptive algorithm.
The weighted CESS construction follows [Zhou, Johansen & Aston](https://arxiv.org/abs/1303.3123);
[Dai et al., §§2.3–2.4](https://arxiv.org/html/2007.11936v3) distinguish adaptive procedures from a subsequent run
with frozen pilot choices.

### Mutation length: a fixed baseline, diagnostics rather than trajectory-dependent stopping

**S0 baseline: K = 20 full sweeps at each temperature.** This is a cost/accuracy experiment, not an inference
that K1's autocorrelation time guarantees sufficient mixing. Record movement at sweeps 2, 5, 10 and 20 without
stopping early. Inspect every predeclared physical summary, including slow directions seen in K1.

The original rule stopped when median across-particle pre/post correlation fell below 0.5. Population statistics
are state-dependent: invariance of each constituent sweep does not establish invariance of that stopped kernel.
The median can also hide a slow summary, while between-region separation can keep correlation high despite
adequate within-region mutation. Keep correlations as diagnostics, alongside displacement and duplicate spread.

S0 may motivate a different constant K or a deterministic K(β) table, capped at 50 sweeps per step for this screen.
Freeze that choice, its rationale and cost projection **before both S1 runs**. Do not select K from the current
population's stopping statistics. Any change after S1 starts is a new configuration requiring fresh paired runs.
A valid invariant kernel need not fully equilibrate at every step, but too little movement can make the particle
approximation unusable.

### Production-driver integration: more than a temperature argument

Borrow frozen metric, step size, integration time and coordinate maps from an independent exploration pilot.
Use the same pilot for the independent S1 populations; reproducibility is then conditional on those settings.
Pilot geometry that represents only some regions remains a possible efficiency failure.

Required changes/audit in [jax_pt.py](../spased/fitting/jax_pt.py), particularly `fixed_temperature_start`:

- Add explicit target `betas=` while retaining a separate source-slot mapping for kernel settings. Choose a source
  in the target's coordinate band, nearest in log β among positive slots; define endpoint clamping. If no compatible
  source exists, require a documented coordinate/metric conversion or calibration, not an incompatible inherited
  metric. Preserve physical θ when changing bands; refresh coordinate-dependent caches.
- Use the requested β everywhere: HMC target, slices, independence acceptance and any cached tempered quantities.
  Disable swaps, warmup adaptation and inherited regional restrictions. Fixed settings preserve the intended
  invariant kernel only when its coordinates and Metropolis/Jacobian calculations are correct.
- The current helper sets `independence_mask` to false. Explicitly restore a frozen eligibility rule from the pilot
  if independence moves are part of the configuration; `exchange=False` alone does not configure this.
  Exact q proposals use log acceptance min(0, β [V(proposed) − V(current)]).
- The helper retains reference slot 0. It is an auxiliary driver slot, **not one of the N SMC particles**; exclude
  its refreshed q draws from weights, evidence and ancestry. Count its runtime overhead.
- The helper copies source `key` and `rng_state`. Initialize independent run streams and advance/checkpoint them
  across calls; never restart from the pilot's keys at each step. Resampled copies need independent subsequent
  mutation randomness. Resume must reproduce an uninterrupted run.
- Record the actual leapfrog counts and the `match_steps` choice. Confirm that batching at a common β uses the
  intended integration times rather than inheriting an unnoticed change in work per sweep.

Run N particle lanes together (plus any required reference slot), with `exchange=False`. Stable array shapes and
dynamic β inputs should permit compilation reuse, but verify this rather than assuming one compilation.
A budget interruption inside mutation checkpoints the unfinished step; it must not turn a partial trajectory into
a completed step selected by its observed state.

## Diagnostics (labels are evaluation only)

- **Mass and representation.** At each β, for each frozen P2 label report weighted mass, raw count, and regional
  weight ESS = (Σ_region W_i)² / Σ_region W_i² (zero if absent). Raw counts alone are misleading before resampling.
- **Ancestry.** Store every resampling parent, distinct recent parents and β = 0 roots, global and per-region family
  weight shares, largest family share and family ESS = 1/Σ_f a_f² for normalized family masses a_f.
  Record accepted independent q proposals separately. Root loss is expected under repeated resampling and is not,
  by itself, evidence of present particle collapse; mutation can restore physical diversity.
- **Physical movement.** Per-summary pre/post correlation and standardized squared displacement, spread of children
  sharing a parent, V quantiles, and acceptance/movement for each kernel component. Use a frozen pilot scale for
  displacement where available. Acceptance alone is insufficient. Report slow summaries, not only a median.
- **Front and cold end.** β increments, CESS, ESS, resampling frequency, movement and mass traces throughout the
  path, highlighting β 0.01–0.03 and the approach to β = 1. S0 does not test cold-end behavior.
- **Coverage.** Frozen cold-region labels at hot temperatures are a geometric partition, not necessarily distinct
  hot basins. Follow final-region descendants back through ancestry; do not equate a temporary zero count under
  a hot label with irreversible extinction. Mutation can re-enter a region, but local mixing cannot be relied on
  to rediscover a distant lost mode. A label-free clustering/summary check can flag additional structure, not
  certify exhaustive discovery.
- **Uncertainty.** Two independent populations provide a disagreement check, not a calibrated error bar or a
  completeness test. Shared failure can make them agree. Weight ESS and family ESS are diagnostics, not independent
  sample counts. A genealogy-based variance estimate needs a specified, tested estimator; defer it rather than
  substituting an inverse-founder heuristic. More independent populations are required for an adoption-level
  uncertainty assessment.

A known region absent at β = 1 is **unresolved**, not negligible. No zero-count binomial bound using N as independent
posterior draws is valid here. Scientific completion still requires a validated weight or a credible negligible-mass
bound for every known region, as required by the plan. This screen may diagnose failure and trigger escalation; it
does not authorize an unweighted scientific endpoint.

## Screen stages and cost caps

| Stage | Runs | Stops at | Incremental cap |
|---|---|---|---|
| S0 feasibility | 1 population, N = 128 | β = 0.06 | 1.5 GPU h |
| S1 reproducibility | 2 independent populations, N = 256 | β = 1 | 6 GPU h each |
| S2 particle-count sensitivity | 1 population, N = 512 | β = 1 | 12 GPU h |

The maximum scheduled population work is 25.5 GPU h; this is not authorization to spend it. Preserve the plan's
K3 checkpoint and cost-approval rules. Present S0's concrete projection and frozen S1 configuration before S1;
S2 follows only a promising S1. One GPU job at a time.

Measure actual per-β runtime, compile/setup time, leapfrog work, batching/padding, checkpoint overhead and memory.
N × K × 0.057 s is only a rough starting estimate from P2's mixed-temperature ladder, not a measured SMC rate.
Project the untested cold part separately using pilot trajectory costs and an explicit allowance for unknown
temperature-step counts; S0 cannot establish the full schedule length.

Report both (a) incremental screen cost using the cached exploration pilot, including stage setup/compilation,
and (b) end-to-end method cost including the pilot's adaptation/calibration. Charge shared setup once in the total
and disclose amortization per population. Compare against the hierarchy at comparable validation/precision, not a
single SMC run against the whole historical ladder development effort. Record all repeats and tuning costs.

## Pre-stated readings and decisions

**Hard stops:** stage budget exhausted; no representable admissible β advance; all incremental weights invalid
or zero; nonfinite states/target evaluations preventing a valid update; or a failed target/RNG/bookkeeping check.
An unfinished population gives no β = 1 weight estimate. Report the stage, β and reason.

**S0 → S1:** reach β = 0.06 within the cap, demonstrate correct bookkeeping and functioning mutation, and project
S1 within 6 GPU h per population. Report any family dominance together with physical movement and duplicate spread;
there is no standalone minimum-root gate. If mutation shows negligible movement in the weight-dominating families,
revise the fixed mutation configuration or stop this configuration before S1. Freeze any quantitative futility
threshold before using it to terminate a later run. S0 establishes feasibility only, not regional weight accuracy.

Remove the original count gates: at equal weights, a 1% region has only 1.28 expected particles for N = 128 and
2.56 for N = 256. Requiring 10 or 20 particles whenever mass exceeds 1% makes those stages fail by construction for
regions near that threshold. Sparse representation is a precision limitation to expose, not proof the kernel failed.

**S1 promising (candidate for S2, not validated weights):**

1. Both independent runs reach β = 1 within their caps using identical frozen settings.
2. For every region with mass ≥ 1% in either run, both estimates are positive and |Δ ln w| ≤ 1 nat.
   For every region, require |Δ w| ≤ 0.05. Report raw masses, counts, regional ESS and family shares beside these
   tolerances. These are deliberately coarse screen thresholds, not scientific accuracy specifications.
3. Every known region is represented in both runs, or has a separately validated negligible-mass bound.
   Zero/very sparse representation is reported explicitly; agreement of tiny estimates alone does not establish
   their precision or a negligible-mass bound. No pseudocounts to make log comparisons pass.
4. No unresolved indication that agreement is driven by nearly unchanged duplicate states; inspect the predeclared
   physical summaries as well as weights. Low root count alone does not fail this check.
5. Compare against the hierarchy only where its corresponding weights/ratios have passed its own start, window
   and uncertainty checks, using identical region definitions and target conventions. For a validated w0/w1
   comparison retain the exploratory tolerance 1 nat + 2 hierarchy se. For validated log evidence retain
   2 nats + 2 hierarchy se. These are discrepancy screens, not combined confidence intervals.
   An unsettled exploration stepping-stone estimate is a diagnostic comparator, not ground truth; a pending
   hierarchy result does not prevent S2 but leaves external validation pending.

**S2 promising:** N = 512 meets the same representation/movement checks and agrees with the mean S1 weights within
the same mass/log-mass tolerances (apply the 1% rule to either estimate). One larger population is a sensitivity
check, not replication at N = 512. Significant changes indicate population-size dependence.

**Outcomes:** promising; unresolved precision/coverage; observed reproducibility or mutation failure; or budget/
numerical stop. Report which. A failure stops this configuration; any second screen needs a pre-stated mechanism,
settings and budget. A passing S0–S2 justifies a separately costed validation phase with more independent populations,
adequate precision for every scientifically relevant region, and the second benchmark before pipeline adoption.
Do not declare SMC superior solely because two AGN populations agree.

## Build plan (when authorized)

1. Extend/audit fixed-temperature production calls as above, including explicit β, compatible coordinates,
   independence eligibility, RNG ownership and exclusion of the reference slot.
2. Implement `spased/dev/jax_smc2.py`: log-space host loop, weighted CESS/evidence, conditional resampling, fixed
   mutation schedule, genealogy, diagnostics and exact checkpoint/resume. Reuse `draw_exact_prior` and the
   production driver; leave the old `jax_smc.py` untouched.
3. Add `smc1_screen_cell.py` with S0–S2 caps and explicit outcome reporting. Record code/settings/pilot versions.
4. Verify before real-data GPU screening:
   - Analytic weight/CESS/evidence cases with unequal incoming weights and multiple steps without resampling;
     constant V; valid increments below 1e-6; terminal weights normalized and log evidence using the same β.
   - A tractable target at non-slot β whose moments distinguish the requested β from the borrowed slot's β;
     exercise coordinate-band changes, independence acceptance, and reference-slot exclusion.
   - Independent run/child RNG streams and deterministic interrupted-versus-uninterrupted replay, including an
     interruption after reweighting but before mutation finishes.
   - A bimodal toy with known normalizer and mode masses, including a mode rare on the path but important at β = 1.
     Use repeated seeds and predeclared statistical tolerances, not one lucky N = 256 draw. Controlled missing-mode
     cases must be reported as unresolved coverage, never as evidence of negligible mass.

Target the server's library version at build time and re-audit its helper semantics; current helper availability
does not establish that all these SMC requirements are already supported.

## Deferred choices

- CESS* = 0.8 is the baseline; 0.9 is a separately motivated sensitivity variant, not a response selected after
  inspecting the desired region weights.
- An adaptive mutation-length algorithm needs its own correctness argument and validation; this screen starts
  with a fixed K or independently chosen K(β).
- Properly weighted stratified/mixture SMC can be valid. Exclude label-protected resampling here to preserve the
  label-independent method and isolate the comparator, not because stratification is inherently invalid.
- If unbiased evidence is required, consider a fresh run with the temperature schedule and kernel choices frozen
  from an independent pilot. That is a separate experiment and does not solve missing-region discovery by itself.
