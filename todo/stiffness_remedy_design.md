# Comparing remedies for stiffness in the NRPT cold kernel

**Proposed 2026-12-18.** This note incorporates the design review. Implementation and GPU work remain unapproved.
The [work order](new_plan.md) sets the active decision. The [history](history.md) records the G4 test, cascade
replay, stiffness and τ checks. The [sampler gates](sampler_gates.md) govern interpretation and adoption.

## 1. What the evidence supports

- **Observed on mock galaxy v2.** Four fresh M1 runs failed G4. Three summaries disagreed beyond Monte Carlo
  error and 13 were unresolved. In a common metric, the medians of the leading curvature across six τ bins
  ranged from 277 to 94,000 (about 340-fold). The leading eigenvalues from the full and Gauss–Newton calculations
  tracked each other closely (Spearman 1.00, median ratio 1.00). This comparison covers one eigenvalue per state.
- **Observed in the replay.** Initial curvature predicted 21/23 runaways in B, 39/40 in s0/seed2 and 1/4 in A
  (61/67 overall, one false alarm). The median onset was step 0. Large energy errors and momentum growth
  preceded the capped drifts. Keep reflection and the collision cap unchanged.
- **Interpretation.** The SFH scans implicate both absolute age and age relative to τ. A τ-only rule would miss
  some stiff states. The toy (17 November) and AGN host (25 November) also showed state-dependent curvature.
  Stiffness explains the runaways. Its contribution to the disagreement between fits remains open.
- **Constraint.** The previous step limiter preserved integration time at any cost, reaching 25,177 leapfrog
  steps on the AGN host. Bound the work per proposal and measure the loss of movement from shorter trajectories.

## 2. Question and arms

Does one delayed retry improve reliable exploration per GPU second over applying the same calibrated step
ceiling to every proposal? Can either remedy restore reproducibility on mock v2?

Every arm uses the same model, priors, starts, seed schedule, M1 construction, swaps and collision policy.
Use the existing warmup and fit each arm independently. Apply the change after the last pilot. Freeze the ladder,
metric and tuning for production. Rung 0 continues to draw exactly from the reference.

| Arm | Production transition at each positive β |
|---|---|
| 0 — baseline | Draw (ε, L) from the frozen Buchholz distribution. Keep `fill=True`. |
| 1 — capped step distribution | Draw the same way. Keep pairs with ε ≤ ε_cap. Replace larger steps by (ε_cap, L′). Keep `fill=True`. |
| 2 — single-retry DR-HMC | Use the original pair first. After rejection with ε > ε_cap, retry once from the original phase point at (ε_cap, L′) using §4. Start with `fill=False` in production. |

For both remedies use **L′ = min(ceil(ε L / ε_cap), L_max)** on changed pairs. Here L_max is the rung's
upper bound used to draw the final pilot, saved before the driver updates it for the next round. Report the
fraction limited by L_max and the realised integration times. Arm 1 retains smaller steps and their weights.

**Filling control.** Measure ordinary HMC with filling disabled on the same frozen inputs in a short timing
and equivalence check. This is a control, outside the three independently fitted arms. Keep warmup filling
identical. A difference in end-to-end efficiency includes the filling policy. Use the control to estimate its
contribution before attributing a difference to delayed rejection.

## 3. Calibrate the shared step ceiling

### 3.1 Separate a stability diagnostic from a working step

For each positive β, let λ be the largest algebraic eigenvalue of the negative log density's Hessian in that
rung's frozen metric coordinates, including the prior and the β-scaled likelihood. For λ > 0 the local quadratic
stability condition is **ε√λ < 2** ([Neal, §4.2](https://arxiv.org/pdf/1206.1901#page=24)). Equality can give
unbounded growth. For a unit Gaussian started at (x, p) = (0, 1), ε = 2 gives ΔH = 2L².

Use **ε_limit = 2 / √(max λ)** over calibration states as an open upper bound for the search. Never assign
it directly to a proposal. This bound describes the sampled local quadratics. It cannot guarantee accuracy,
acceptance or stability elsewhere along a trajectory.

Estimate λ with fully reorthogonalised Lanczos as in [stiffness_check.py](../tests/mock_galaxy/stiffness_check.py).
Use a bounded iteration budget (§7). Report the Ritz residual estimate and check the returned vector directly
with an extra Hessian–vector product. An estimated zero residual alone cannot certify the largest eigenvalue.
Check small cases against dense eigenvalues. Flag non-finite results, unresolved eigenpairs or a sample with
no positive curvature. If the bound cannot be established within budget, report calibration unresolved.

### 3.2 Test the rule before building delayed rejection

1. **Retrospective screen.** Use recorded cold states and their own frozen metric and step distribution.
   Split by time into disjoint calibration and later validation blocks. Repeat over available blocks and runs,
   reporting coverage of stiff states in each. A separate stress check can evaluate the same rule on states
   from other runs under the calibration metric. Keep these checks out of tuning. Production records cannot
   reconstruct the historical pilot, and disjoint blocks may remain correlated.
2. **Prospective calibration.** During the final pilot collect full entering states per rung at the proposed
   cadence. Use these for choosing ε_cap with fresh momenta. The whole pilot already informs the Buchholz
   distribution. Reserve a separate subsequent warmup window for validation of the final transition, including
   the retry in arm 2. Save indices, metric sources, candidate steps, scores, costs and validation results.
3. **Search proposal.** Start below ε_limit and no higher than the largest positive-weight pilot step.
   A bounded candidate grid can halve the smaller of ε_limit and that largest step successively, starting
   with its first half. Include the largest pilot step itself if strictly below the limit. Deduplicate and
   recheck strict inequality in the kernel dtype. Use the same original pairs, starting states and momenta
   across candidates. Test the actual capped pairs including the L′ bound.
4. **Selection.** Screen for runaway and cap rates, acceptance and movement in both typical and stiff states.
   Among candidates meeting predeclared health criteria, maximise the minimum acceptance-weighted squared
   displacement per unit work across the prespecified collective summaries, scaled by their calibration variances.
   Use paired per-transition products and count the integration work of rejected proposals. Record local
   movement too. This is a warmup proxy. End-to-end efficiency is measured separately in §6.
5. **Validation.** Freeze tuning before the reserved window and discard its draws before production. Report
   failures by curvature and the fraction of original draws above the ceiling. In arm 2 also test the fallback
   on reserved states separately from actual retries, which may be rare. If no candidate qualifies, the window
   lacks information, or validation fails, stop as unresolved. Do not tune on the reserved window. Record
   rungs where no original draw has positive probability of exceeding the ceiling.

Agree the search budget, split and pass criteria in §7 before using this rule. If it repeatedly misses stiff
states in the retrospective screen, revisit calibration before spending GPU time comparing two arms that share it.

### 3.3 Paired fixed-budget replay on mock v2

Run `bash scripts/stiffness/overnight.sh screen_retry` after the screen saves its results, including on exit 1.
This compares uncapped, capped and delayed-rejection proposals with two more proposals on the same held-out
states, momentum draws and acceptance uniforms. Both new proposals use the checkpoint's next-round L_max as
the leap count for every lane. The fixed control keeps the capped step. The adaptive proposal chooses between
the original and capped steps at each leap. When those steps coincide the two proposals should agree.

The experimental rule in [adaptive_replay.py](../tests/mock_galaxy/adaptive_replay.py) uses the gradient and
its change over the preceding displacement. It needs one new gradient per leap. The acceptance test accounts
for the probability of selecting the reversed sequence from the other endpoint. Check the frequency of step
changes, acceptance before and after this correction, runaways and realised movement per scheduled leap.
The last measure charges the retry and reverse trajectories. Reflection work and GPU time can still differ.

The five-way replay replaces older three-way replay records in `calibration_retry.pkl` and resumes by block.
It leaves `calibration_screen.pkl`, the validation gate and the production arms unchanged. Single transitions
cannot establish chain mixing or efficiency per GPU second.

## 4. Delayed rejection and batching

Condition on the rung and the state-independent draw (ε₁, L₁). Write z = (q, p) in metric coordinates with
p drawn from a standard normal and π(z) proportional to exp(−H(z)). On completed admissible paths, Φₖ is
reflective leapfrog followed by momentum reversal. In exact arithmetic it is an involution with absolute
Jacobian determinant one. Apply the same reversal-invariant admissibility rules in every evaluation.

- Stage 1 accepts with α₁(z) = min(1, π(Φ₁z)/π(z)). A capped or boundary-invalid path has α₁ = 0.
- After rejection, retry only if ε₁ > ε_cap. Start from the original z, including its original momentum.
  An inadmissible retry rejects. For a completed retry y = Φ₂z, use
  **α₂(z) = min(1, π(y)[1 − α₁(y)] / (π(z)[1 − α₁(z)]))**.
- Evaluate α₁(y) with the original pair from the momentum-flipped retry endpoint. This reverse check is the
  ghost trajectory. A capped ghost has α₁(y) = 0. If α₁(y) = 1 the retry rejects. If α₁(z) = 1 it is never
  reached. Use log probabilities, stable evaluation of log(1 − α), and an independent retry uniform.
- Keep energy-divergence flags separate from the actual Metropolis decision, matching the existing kernel.
  The eligibility test is identical in both directions conditional on the original pair. Restricting retries
  to particular rejection causes would require a new balance argument. See
  [Modi, Barnett & Carpenter, §§3–3.2](https://arxiv.org/pdf/2110.00610).

A full retry costs up to L₁ + L′ + L₁ leapfrog steps. A lockstep batch can incur each stage's longest
trajectory even if only one lane retries. Filling remains valid when the number of complete transitions is
fixed from state-independent draws before seeing outcomes. Avoid scheduling extra transitions according to
acceptance or spare time. The first implementation disables production filling for simplicity.

**Tests before comparative runs**

1. Check both involutions on admissible paths with and without reflections. Check cap and boundary decisions
   for stage 1, retry and ghost, including α₁(y) = 0 and 1. Compare forward and reverse stage-2 probability flux.
2. With retries disabled, match ordinary HMC using identical keys, pairs, inputs and `fill=False` on both sides.
3. Check known moments on a two-dimensional Gaussian with an unstable stage-1 direction. Include cases with
   nontrivial reverse rejection probabilities and check the equality-boundary example in §3.1.
4. Check the toy reference and kernel below. Investigate any credible balance or numerical error immediately.

## 5. Targets and references

### 5.1 Bounded Gaussian funnel with independent reference draws

Use an n × n field x in a fixed box B, continuity precision Q (the four-neighbour graph Laplacian times the
continuity strength), and a shared s uniform on [0, 1] before truncation. Define

- w(s) = w₀ exp(κs), w₀ > 0, and P(s) = Q + w(s) I.
- Before truncation, x given s is Gaussian with mean zero and precision P(s).
- At β = 1 the desired joint density inside the box is proportional to
  **det(P(s))^(1/2) exp(−xᵀP(s)x / 2)**, with zero density outside.

The determinant compensates for the loss of volume as precision increases. Omitting it gives marginal
density proportional to det(P(s))^(−1/2) in the wide-box limit and can leave essentially no samples in
the stiff region. Evaluate log det P(s) by summing log(λᵢ(Q) + w(s)) over the precomputed spectrum.
(Review illustration of the unnormalised form, 8 × 8, continuity precision 4, w₀ = 1, κ = log 10³: precision
1–10 holds all but 6.4 × 10⁻¹⁰ of the posterior mass of s, and 100–1,000 holds 1.2 × 10⁻³².)

**NRPT decomposition.** Use the exact bounded continuity prior for x and an independent uniform s at β = 0.
Put **V = (log det P(s) − w(s) xᵀx) / 2** in the tempered part. Include Q exactly once. Keep the full
s-dependent normalisation in the target and gradients. Test the target decomposition at common states.
Use M1 and the driver's collective directions in [nrpt_targets.py](../tests/dev/nrpt_targets.py).

**Reference.** Draw s uniformly and x from the unbounded conditional Gaussian. Reject the entire pair if
x falls outside B, redrawing s as well. The accepted pairs are independent draws from the exact bounded
target. The bounded marginal of s is proportional to the conditional box probability. Report truncation,
reference Monte Carlo errors and the unbounded analytic cross-checks (uniform s, zero map means and
conditional covariance P(s)⁻¹). Use the bounded reference for scoring.

**Preflight.** Before timing arms, verify appreciable reference mass at both ends of the stiffness range.
Measure the distribution of λ in a common representative M1 metric, then report it under the fitted metrics.
A factor of 10³ in w alone guarantees neither a similar change in λ nor a difficult test. Check that the
baseline actually encounters stiff states and failures. If it does not, retain the correctness check and
label the efficiency comparison uninformative about the mock's failure mechanism.

### 5.2 Reduced mock with an independently checked reference

Use a 3 × 3 grid at 0.6″ per pixel (user, 2026-12-21). The generator has 27 map parameters.
Freeing τ and logzsol in the fit gives 29 parameters. Keep the spectral model, ten bands, 1.8″ footprint
and prior construction. Bin VIS 6 × 6, LSST 3 × 3 and NISP 2 × 2. For uniform surface brightness within
each model pixel, the effective PSF integrates the fine response over the emitting cell and the output
bin. Sum independent sky variances and draw Poisson counts at the summed flux with unchanged gain.
The fit applies the error floor to the binned measurements. Check signal, PSF coupling and stiffness on
this reduced scene before interpreting the baseline and capped comparison. Binning loses spatial information.

For dynesty, transform independent uniforms to the scalar box priors and include the continuity log density
once in the log-likelihood. This gives the desired posterior for these fixed priors. Compare log targets at
common points up to a constant. Validate the same reference workflow against §5.1, then repeat independently
on the reduced scene. Report within-run reference uncertainty and between-run scatter. If they disagree
materially or the reference is too noisy to discriminate, leave accuracy unresolved.

### 5.3 Full mock galaxy v2

Repeat [reliability test 1](../tests/mock_galaxy/reproducibility.py) with the selected candidate. Use two
dispersed starts, two fresh independent seeds per start, the same 16 summaries, and arm A's other settings.
Keep the original 4,096 production sweeps for this replication and report total cost separately. Require
max(rank-normalised, folded) split R-hat < 1.01, resolved autocorrelation-time profiles in every run and
consistent estimates. Report recovery of the generating truth separately from G4.

## 6. Scoring and decisions

Predeclare summaries and tolerances before running the comparison. Score each target, arm and seed separately.
Use a matched total time budget for §5.1–5.2 including setup, calibration, validation, batching and production.
Precommit production lengths from the timing screen. Report actual elapsed time and any budget mismatch.

- **Accuracy and precision.** Compare means and 16th, 50th and 84th percentiles of s (or τ and logzsol),
  map means and broad spatial contrasts with their reference values. Include occupancy of the toy's stiff
  region. Combine independent sampler and reference errors for each statistic, including quantile uncertainty.
  Inspect between-start agreement and batch-length profiles. A rising profile leaves precision unresolved.
- **Efficiency.** Report effective samples per total GPU second for prespecified pixels, shared parameters,
  map means and broad modes. Compare the slowest resolved collective summary across seeds with uncertainty.
  Keep unresolved summaries visible and withhold a ranking if they could change the decision.
- **Mechanism and cost.** Per rung and curvature range count attempted transitions, stage-1 caps, energy
  flags, other rejections, eligible rejections, retries, retry caps and energy flags, ghost caps and energy
  flags, and accepted retries. Separate losses from retry integration and the reverse correction by recording
  the ordinary retry acceptance probability alongside α₂. Record collisions, trajectory lengths, batch retry
  frequency, useful and padded steps, component times and peak memory. Distinguish per-transition rates from
  sweeps with any event when filling is enabled.

| Evidence | Decision |
|---|---|
| Credible balance, target or implementation error | Stop the affected arm and investigate immediately. |
| Reference disagreement or insufficient precision | Resolve the reference or precision issue within budget. Otherwise record unresolved. |
| Resolved discrepancy with a reliable reference | Stop the affected arm before advancing. Check exploration, implementation and reference assumptions. |
| One remedy passes and the other fails | Advance the passing candidate if it meets the cost and precision criteria. |
| Both pass and arm 1 wins or practical equivalence is established | Prefer arm 1. A noisy comparison alone cannot establish equivalence. |
| Both pass and arm 2 has a resolved material efficiency gain | Advance arm 2. Check that the gain survives batching costs and covers the slow summaries. |
| Baseline wins or no remedy demonstrates a useful gain in reliability or efficiency | Record the result and return to the gates. The original G4 failure remains open. |
| Full mock passes G4 | Evidence for reproducibility on this mock and for the proposed mechanism. Other causes and shared bias remain possible. Resume the [phase order](sampler_gates.md#5-phase-order). |
| Full mock fails G4 or remains unresolved | Check collective exploration, start dependence and ladder transport alongside kernel health. Return to the gates. |

**Follow-ups only if the diagnostics warrant them.** First separate inadequate pilot coverage, failed retry
integration and rejection from the reverse correction. If one validated scale cannot accommodate the states,
consider [AutoStep](https://proceedings.mlr.press/v267/liu25br.html). If routine rejections consume most of
the cost, consider [probabilistic delayed rejection, §3.2](https://arxiv.org/pdf/2110.00610#page=15).
If idle lanes dominate, assess a bounded [GIST](https://arxiv.org/abs/2404.15253) selector including its
reverse evaluation. None of these extensions is part of the initial comparison.

## 7. Numerical choices and open decisions

| Quantity | Basis and status |
|---|---|
| ε_limit and ε_cap | Strict local quadratic bound and empirical calibration per rung, §3. No transferred step or universal safety factor. |
| Lanczos work | Propose up to 40 iterations, limited by dimension, from the mock diagnostic. Check convergence explicitly. |
| Pilot cadence | Propose every 16th sweep, giving 32 calibration states per rung in a 512-sweep pilot. Measure cost and coverage. |
| Search | Halving is a proposed grid. Agree candidate budget, retrospective split, validation length, residual and health criteria before the screen. For context, Modi, Barnett & Carpenter use a constant reduction factor between stages and study 2, 5 and 10 (§4.1, from a summary of the HTML rendering, not checked verbatim). |
| L_max and retry count | Existing pilot rule (initially 100, ±5 per round). One retry by design. |
| Toy | Propose 8 × 8 and κ = log(10³) motivated by the scans. Specify w₀, Q strength, box, occupancy regions and required reference precision before comparing arms. |
| Reduced mock | 3 × 3 at 0.6″, with observations binned to that grid (user, 2026-12-21). |
| Replication | Propose four seeds per arm as in test 1, same schedule across arms. Use fresh seeds in §5.3. Shared seeds do not guarantee paired trajectories. |
| Collision cap | Propose 100 for comparability with mock v2, unchanged across arms. This is a test setting. |
| Decision thresholds | Agree the reference error budget, precision requirements, practical efficiency margin and seed uncertainty procedure before scoring. Keep test 1's G4 rule. |

### Implemented choices (driver 2026-12-20a, after the code review) and proposals awaiting confirmation

**Implemented (structural, no tunable number):** validation and the held-out evaluation use their own random streams
(disjoint from production; DEO parity continues; validation snapshots labelled as such); every final-pilot exit
calibrates once through one routine (the readiness-accept resume included); one capping rule in the kernel dtype for
calibration, the screen, capped production and the retry (unchanged pairs exactly preserved; masses by the same rule);
a per-rung calibration status with reasons; the paired objective of § 3.2 from a proposal output of the kernel (rejected
proposals' work included, flat coordinates reported, an all-zero objective unresolved); typical / stiff calibration
states reported separately (stiff = own stability limit below the largest positive-weight step); the retry's
log alpha_1 from the first stage's energy error; retry, ghost and reverse-correction outcomes recorded separately,
actual and padded retry work separately; the filling control branches from one frozen state (``production_fill``).

| Choice | Status | Basis |
|---|---|---|
| All calibration eigenpairs resolved, else the rung is unresolved | **proposed policy; reviewer approves provisionally (2026-12-20), user to confirm** | A Ritz value never exceeds the largest eigenvalue, so an unresolved state could hold the maximum; no fraction threshold |
| Lanczos ≤ 40 iterations (≤ dimension); direct residual ≤ 0.01 | draft | 40 resolved every mock state (2026-12-18); the tolerance is a draft |
| Candidates: eps_top (if strictly below the bound) + 6 halvings | draft | Halving grid as the design; Modi, Barnett & Carpenter study stage factors 2, 5, 10 (§ 4.1; from a summary, unchecked) |
| Health criteria for candidates | **open; two proposals** | H1: none beyond the objective (runaways move nothing and cost their steps; the current code). H2: also exclude candidates whose stiff-state runaway rate exceeds their typical-state rate by Fisher's exact test at the validation level. Reviewer (2026-12-20): prefers H2 as an additional diagnostic; neither establishes acceptable health without an absolute criterion |
| Candidate selection | implemented (2026-12-20b) | Only finite, positive objectives are eligible; a zero-acceptance proposal contributes no movement (``paired_scores``, shared by calibration, held-out evaluation and screen); none eligible → unresolved |
| Calibration cadence every 16th last-pilot sweep (32 states / rung) | draft | Cost (≈ 13% of the last pilot), from the design |
| Validation: one-sided exact (Clopper–Pearson) bounds on the held-out runaway rate, and for the retry arm on the final transitions' runaways, against a tolerable rate ``validation_max_runaway``; pass only if the upper bound is below it, fail if the lower bound is above it, otherwise unresolved; also required: resolved calibration, finite positive held-out movement, not every held-out eigenpair unresolved, an accepted final transition | implemented (2026-12-20b); **the tolerable rate is the user's decision (unset → every validation unresolved)** | Review 2026-12-20: Fisher's test passed 8/32 and 14/64 against 0/32, so failing to detect a difference is not stability. Fisher's p is kept as a diagnostic. With 0 runaways a pass needs n ≥ ln(Φ(−3)) / ln(1 − rate), e.g. 129 transitions for 5% at 3σ (32 held-out states per rung cannot pass below ≈ 19%). Dependent states make the nominal bounds optimistic; candidate selection is not corrected for |
| Validation window = the last pilot's length (512 sweeps) | draft | Design § 3.2 ("a separate subsequent window"); length a draft |
| Calibration failure: driver default "stop"; comparison scripts "warn" with the run marked not eligible | implemented | Review § 1.2 |
| Retrospective split 4 blocks; 32 calibration / 64 validation states | draft | Screen settings |
| Toy 8 × 8, q 0.25, w₀ 1, κ ln 10³, B 10 | draft, **not retuned** | Review preflight: λ spread only ×5.9 in a common M1 metric and no baseline failures in a short CPU run; the score reports whether the baseline meets failures and labels the efficiency comparison accordingly |
| Matched total time: T = W_none + 4,096 c_none, n_a = (T − W_a) / c_a from a 256-sweep timing run per arm | draft | Design § 6; exploratory (warmup varies by seed, shared compilation caches). W_a includes held-out evaluation and closing validation (clock fix 2026-12-20b); an arm with n_a < 256 is flagged infeasible, not forced |
| Reference uncertainty: funnel 32 disjoint batches; dynesty between-run scatter (≥ 2 runs) | implemented | Checked: estimated / empirical SE 0.90–1.07 on the funnel (was 0.72–3.22) |
| Chain uncertainty: batch-length profile of the mean, resolved by the tau rule; quantiles by indicator variance × Hall–Sheather sparsity | implemented (quantiles 2026-12-20b) | Estimated / empirical SE: means 1.07–1.15, quantiles 1.13–1.23 on exact funnel chains and AR(1) (batch quantiles had given 2.3–2.65) |
| Eligibility and ranking | implemented (2026-12-20b) | Remedy arms need an explicit validation pass; aggregates over eligible runs; ranking withheld if a prescribed run is missing, ineligible or unresolved; the mechanism counts as exercised only if baseline failures concentrate in stiff states (exact bounds at 3σ, the readiness level as a draft) |
| G4 verdict with a remedy | implemented (2026-12-20b) | No automatic PASS until the pairwise Monte Carlo criterion is agreed: "PENDING REVIEW" when R-hat < 1.01 everywhere; withheld unless all prescribed runs are present, eligible, full length, with every summary |
| Reduced scene: generator ``--grid-n`` / ``--pixel-scale``, separate output | binning implemented, server verification pending | n = 2 puts the galaxy centre at a pixel corner and gave a Sérsic integration warning; n = 3 gives the core its own pixel (29 parameters). Reviewer (2026-12-20) prefers 3 × 3 at 0.6″ |
| Four-run test with a remedy: seeds 5–8, the test-1 starts, one arm named explicitly | implemented | Design § 5.3; never both arms automatically |

## 8. Work order and budget

1. Check the toy marginal, truncation and independent reference on CPU. Run the retrospective calibration
   screen before building DR. Stop if the reference or the shared calibration rule cannot support the comparison.
2. In the dev copies only, add the calibration and retry modes, checkpoint fields and version bump. Test §4.
   Time the actual Hessian products, validation, retry and ghost stages, and filling control on a bounded batch.
3. Re-estimate GPU time from measured stage costs and retry frequencies before authorising full comparisons.
   Include the reduced-mock generator, reference validation, run and scoring scripts in the work estimate.
4. Run sequentially in §5 order. Stop when the question is answered, the agreed budget is spent, the gate
   does not move or an arm requires image-specific tuning. Port to the inference driver only after adoption.

The original planning estimate was **5–6 GPU hours over 2–3 days** for three arms on the toy and reduced mock,
repeated dynesty references and the four-run replication. It predates the calibration screen and filling
control. The measured budget, including setup and any retries, still needs agreement under
[the investigation rules](sampler_gates.md#3-before-starting-a-new-investigation).
