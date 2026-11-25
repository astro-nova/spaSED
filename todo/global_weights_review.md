# Global weighting: NRPT vs SMC (for review, 2026-11-23; reviewed the same day, § Review)

Context: `new_plan.md`; the NRPT design and its stage-1/2 work in `nrpt_shared_kernel.md`; evidence in `history.md`
(dates below). User's questions (2026-11-23):
1. Can NRPT give global sampling?
2. Did SMC not look promising for global mixing?
3. How much more efficient is NRPT than SMC as it stands?

The user prefers not to bring back complex weighting machinery (umbrella windows, restricted ladders, anchors) unless
it is necessary.

## 1. The new evidence

**Stage-2 CPU screen, NRPT with the shared kernel** (`scripts/cells/nrpt_step_rules_screen.py`; 5 seeds, R 8: 256
production sweeps; Buchholz and DA-0.90).

- **Linear Gaussian:** every run passes (max |z| ≈ 0.11). Λ 3.6, N 9, 5–12 round trips per run.
- **Transition target** (`tests/dev/nrpt_targets.py`):
  - A broad and a narrow likelihood component, 2.0 apart in the shared offset; the narrow one has 3× the data
    precision.
  - Exact β = 1 occupancy of the narrow component 0.3. Its tempered weight rises steeply toward β = 1.
  - The cold rungs start in the broad component.
  - Λ 3.9–4.3, N 9–10, **3–8 round trips per run**.
  - Cold occupancy: **Buchholz 0, 0, 0, 0, 0.69; DA 0.59, 0.62, 0.19, 0, 0.**

**Reading (as corrected by the review).** With this initialization, adaptation and 256 production sweeps, neither step
rule reliably estimates the narrow component's probability. Several round trips do not guarantee correct component
weights. Good acceptance, a smooth swap profile and round trips are therefore not evidence of global accuracy.

**This is the problem of October:**
- AGN host, 2026-10-05/06: a narrow low-dust1 and a broad high-dust1 basin. They switched only below β ≈ 0.1, and no
  replica crossed in 3,442 sweeps.
- Review2 (2026-10-09; history §7): tempering mixes slowly between a narrow and a broad basin, for any ladder
  (Woodard, Schmidler & Huber 2009).

It went unexercised after 2026-11-16 because the toy (one mode) and TNG (one region at β = 1) do not contain it.

## 2. What each sampler can offer for global weights

**NRPT.**
- Exact and ergodic. Configuration weights at the cold end arrive mainly by transport along β (local moves can also
  cross).
- When a configuration's weight is tiny at intermediate β and large at β = 1, that bottleneck can make mixing very
  slow (Woodard et al. 2009 prove torpid mixing for their target families and kernels; not proven for this target and
  kernel). Non-reversible swaps shorten trips, not the bottleneck.
- Remedies inside PT exist, but our earlier attempts failed in high dimension:
  - a reference closer to the posterior (variational PT, Surjanovic et al. 2022): V0b on the AGN host
    (2026-10-07), importance weights collapsed (ESS ≈ 2 below β = 1);
  - weight-preserving tempering (Tawn, Roberts & Rosenthal 2020): needs per-mode curvature / Laplace weights, which
    disagreed by thousands of nats on TNG (§3.2).
- So sharp weight shifts can make NRPT very inefficient (not categorically wrong; local moves can also cross). How
  slow it is here is measured by the longer-production control (§ Review).

**SMC.**
- Configuration weights follow by **reweighting** as β increases; no particle needs to move between configurations.
  Error bounds in multimodal settings depend on mixing within modes and on how fast relative weights change between
  consecutive temperatures, not on mixing between modes (Schweizer 2012; Paulin, Jasra & Thiery 2019).
- Its failure mode is **extinction**: a configuration can lose its particles (already possible above one expected
  particle, over repeated resampling); mutation may rediscover it.
- Observed on the AGN host:
  - S1 (2026-10-26): region 1 declined reproducibly by reweighting (A and B within ~0.3 nat in ln mass ratio) until
    β ≈ 0.3, then left at < 1 expected particle.
  - W1: WA lost the cold-dominant narrow low-dust1 basin.
- Extinction is visible only for configurations with a useful label; an undiscovered one is missed silently. For
  known configurations it can be seen in the per-configuration counts along β, and is pushed back by
  population size. The price is cost roughly ∝ 1 / (the smallest mass that must survive). S1 also gave log Z
  reproducible to 0.43 nat.

So SMC's mechanism targets the failure NRPT just showed. It can only weight components its population holds (§ Review
for the qualifications).
- **Not yet tested:** SMC on the transition target. That is a few minutes of CPU, with existing code
  (`spased.dev.smc_mutation.run_smc` takes the same targets).

## 3. Efficiency as it stands (descriptive; no matched-budget comparison exists)

| | NRPT, shared kernel | SMC-S, shared kernel |
|---|---|---|
| Toy (453-d) | 0.41 h in all (M1, no shear); cold ESS ~30–60 per summary (77–151 per total hour) | 1.1 h (dense metric + shear); population ESS ≈ 256 × 20 / (2τ) ≈ 740–1600 per quantity |
| TNG (23,805-d) | **6.74 h in all**; cold ESS 70–206 per summary (10–31 per total hour) | β 1.4e-3 after 1.3 h (13 stages); **projected 150–350 more stages, 5–70 h to β = 1** (2026-11-18) |

Caveats:
- The toy runs used different kernels (the shear gave SMC 6× ESS/s there) and different ESS estimators.
- TNG's SMC figure is a projection.

**Why NRPT is cheaper on TNG.** Both pay the same thermodynamic path: NRPT Λ ≈ 48; SMC's stage count is set by
sd(V)·Δβ ≈ const along the same path.
- NRPT pays about one transition per rung per sweep: ~98 rungs × ~3,000 sweeps ≈ 0.3 M transitions.
- SMC pays a population per stage: 256 chains × P (10–80, growing where within-mode mixing slows) × hundreds of
  stages ≈ several M transitions.

**Withdrawn (review):** "NRPT ~10× cheaper". The SMC range (5–70 h) includes SMC being faster than 6.74 h;
transition counts omit trajectory lengths, batching, adaptation and accuracy. Efficiency means cost to a sufficiently
accurate result; the projection is for planning, not for ranking the samplers.

## 4. Options (single algorithms preferred, per the user)

- **A. SMC as the global sampler** (the sampler already being explored).
  - Next test: SMC-S on the transition target, the same 5 seeds, two population sizes. It shows whether reweighting
    recovers the 0.3 occupancy and where extinction starts.
  - If it passes, it demonstrates reliable weighting on this benchmark at the tested population sizes and cost
    (review); its TNG cost is then the next feasibility question.
- **B. NRPT + computed weights for run-discovered configurations** (BAR / MBAR between configurations, restrained
  windows). This is the October route, which the user would rather avoid; its failures were mostly its machinery and
  slow relaxation, now much reduced.
- **C. NRPT with a learned reference.** Failed in high dimension in October (V0b); would need a reason it works now.

**Agreed (review 2026-11-23):** test A (SMC, M 256 and 512) alongside a longer NRPT control on the same target and
seeds; no pipeline switch, no B or C yet. The decision rule is in § Review, second note and § Interpretation (below).

## 5. Questions for the reviewer

1. Is the reading of the transition result right: torpid PT transport, not run length?
2. Is reweighting-without-transport a sound basis for preferring SMC for global weights, given extinction? How should
   the population size be set from the run itself, e.g. from per-configuration ESS along β, without an arbitrary
   floor?
3. Is there a single-algorithm way to make NRPT weight such configurations correctly that we have not considered
   (beyond C and weight-preserving tempering)?
4. Is the TNG SMC projection (150–350 stages, 5–70 h) sound, and are there established ways to cut SMC's cost on a
   long path (e.g. fewer particles with better rejuvenation, adaptive P) that keep its weighting property?
5. For the SMC transition-target test, pre-stated criteria: occupancy error relative to its Monte Carlo error from
   independent populations; per-configuration counts along β; log Z vs the exact value. Which population sizes?

## Review (2026-11-23; summarized, adopted)

**Verdict.** Global weighting takes priority, and SMC on the transition target is a useful next test. NRPT is not ruled
out, and an SMC pass would not leave only a cost problem. The kernel, metric and runtime work remain useful; what failed
is a short run's global accuracy. Decision: test SMC, keep a longer NRPT control, postpone any sampler switch; no
BAR / MBAR or NUTS yet.

**Corrections to this document (applied above):**
- "The step rule is irrelevant": neither rule solved it at this budget. That does not show local movement and
  calibration have no influence on discovery or transport.
- "Torpid transport, not run length": these are not exclusive. A bottleneck produces a long mixing time, which a short
  experiment cannot measure.
- Woodard et al. support the concern for their target families and kernels. They do not prove exponential scaling for
  this 13-d target and our nonreversible reflective HMC.
- "NRPT ~10× cheaper": withdrawn (§3).
- TNG showing one cold region does not establish that TNG lacks this failure mode: the TNG diagnostics have not tested
  it decisively.

**SMC qualifications:**
- SMC cannot weight a component absent from its population.
- Extinction is not necessarily permanent: mutation can rediscover (October: actual re-entries).
- Extinction is visible only with a useful component label; an undiscovered configuration can be missed silently
  (October: a labeler failed to separate the cold configurations).
- An expected count above 1 is no protection, especially over repeated resampling.
- Agreement between runs or evidence estimates can reflect shared omissions.
- Paulin, Jasra & Thiery's polynomial-cost example uses a constructed path (interpolation to independence). It does
  not show that ordinary likelihood-tempered SMC avoids the difficulty in general.
- Replace "if SMC passes, its open problem is cost, not weights" with: **if SMC passes, it demonstrates reliable
  weighting on this benchmark at the tested population sizes and cost.**

**Waste-free population size.** M seeds are selected, each extended into a chain of length P. The M·P states are not
M·P independent chances to keep a rare component: with multinomial selection, a component of weight p gets no seed
with probability (1 − p)^M. Longer chains help exploration and rediscovery; they do not replace distinct seeds (the
October W1 failure). First screen: **M = 256 and M = 512** (the existing baseline and a doubling; experimental sizes,
not a sufficiency claim or a default). Chain-length and resampling policies unchanged. No rule derives a sufficient M
from the current particles alone (they cannot reveal an unvisited region); per-component ESS assesses known
components only, and independent populations, M sensitivity and ancestry add evidence without certifying
completeness.

**About the benchmark:**
- The β = 1 mixture is analytic (negligible truncation): a correctness benchmark.
- `occupancy_at(β)` is an approximation (separated components, no truncation), not exact along the ladder.
- The metric's Gauss–Newton part uses the broad component only, so local movement in the narrow component may
  contribute. The test does not isolate transport from metric quality.
- The continuity term is tempered here, whereas the scene keeps its prior in the reference: a legitimate synthetic
  benchmark, not an exact miniature of the scene path.

**Agreed experiment (bounded; the October machinery not revived):**

| Experiment | Purpose |
|---|---|
| NRPT, Buchholz, the same five seeds and warmup (R 8), **4096 production sweeps** | How much longer production improves component weighting |
| Standalone SMC (the toy's affine_scalable settings), same target, **5 independent runs at M = 256 and at M = 512** | Whether reweighting keeps the narrow component reliably |
| Shared report | Occupancy error, posterior moments, wall time, computational work; every seed, not just averages (opposite failures can average to ~0.3) |

Records:
- **NRPT:** cold component history, crossings in both directions, occupancy by time block, component histories across
  temperatures.
- **SMC:** component weight before resampling, selected seeds per component, ancestry, losses and rediscoveries,
  log evidence vs the exact value.

Error from **independent-run variation**: a never-changing indicator gives no trustworthy within-run error bar. The
moment tolerances stay as basic checks; a hard occupancy-accuracy requirement needs an explicit scientific tolerance
(the user's). Component labels are evaluation tools only, never inputs to allocation or proposals.

Readings fixed beforehand:
- **NRPT:** better occupancy and repeated component changes means the original budget was insufficient. Persistent
  seed dependence and few changes means poor practical mixing at the larger budget. Neither establishes or disproves
  asymptotic failure.
- **SMC:** the per-seed occupancies across independent runs at each M, with the per-stage component records showing
  whether the narrow component was kept, lost or rediscovered.

## Review, second note (2026-11-23; adopted)

SMC is a serious candidate for the better overall option; the evidence does not yet establish it.

| Requirement | NRPT | SMC |
|---|---|---|
| Affordable TNG run | demonstrated: 6.74 h | not yet demonstrated with the current set-up |
| Fast exploration through swaps | demonstrated advantage | no equivalent continuing exchange |
| Correct weights on the transition target | failed at the short tested budget | untested |
| Robustness to rare configurations | can struggle with transport | can lose their particle representation |
| Toy posterior recovery | demonstrated | demonstrated |

- SMC's strongest argument: it adjusts the weights of configurations already in its population without moving
  chains between them. October showed the matching weakness (lost configurations).
- The toy's population-based ESS advantage is not evidence about uncertainty in global component weights.
- **Priority:** SMC in the next cheap global-weight test, longer NRPT as the comparison. Judged by the error in the
  known 0.3 occupancy **across independent runs, at comparable computational cost**. The screen reports NRPT's
  occupancy truncated to each SMC population size's mean leapfrog-step count; SMC's count is approximate.
- **Decision rule (fixed beforehand):**
  - SMC reliably right while NRPT stays strongly seed-dependent at similar cost: SMC becomes the preferred global
    sampler, and its TNG cost is the next feasibility question.
  - Both work: choose by cost to the required accuracy (the required accuracy is the user's tolerance).
  - A stronger case for testing SMC first; not yet a case for adopting it.

## Interpretation and decision rule (agreed 2026-11-23; supersedes earlier wording in this file and the plan)

- "NRPT is much faster" and "SMC solves the weights" were both stronger than the evidence. Neither is the working
  interpretation. Neither sampler is preferred until the transition test is read. The metric, physical kernel and
  profiling work stay useful whichever wins.
- Comparison: occupancy error across independent runs. Practical cost = **measured elapsed time including
  adaptation**. Approximately matched leapfrog counts are supplementary only (batching and overheads differ).
- Decision, kept stable:
  - **one works reliably:** advance it to scene feasibility testing;
  - **both work:** compare cost at the required accuracy (the user's tolerance);
  - **neither works:** record that neither meets the requirement at this budget. Do not switch allegiance again
    automatically.
- A bounded attempt to resolve this uncertainty, not another sampler redesign.

## Screen outcome (2026-11-23; interpretation agreed with the review)

| Variant | Occupancy per run (true 0.30) | RMS error | Within ±0.1 (illustrative) | Median wall |
|---|---|---:|---:|---:|
| NRPT, 4,096 production sweeps | .151, .110, .542, .284, .675 | .227 | 1/5 | 48 s |
| SMC M256, P20 | 0, 0, 0, 0, 0 | .300 | 0/5 | 14 s |
| SMC M256, P80 | 0, .172, 0, .227, .180 | .208 | 1/5 | 91 s |
| SMC M512, P20 | .285, .135, .439, .434, .047 | .161 | 1/5 | 35 s |
| SMC M512, P80 | .396, 0, .250, .301, .375 | .147 | 4/5 | 139 s |
| SMC M256, adaptive P | capped at 600 s (1), 0, .164; one interrupted | n/a | n/a | n/a (capped runs) |

- **NRPT:** every run enters and leaves the narrow component many times (28-246 crossings), in clusters. Poor global
  precision at this runtime, not inability to sample the target.
- **SMC:** small seed counts through the bottleneck (β ~0.13-0.22) are a demonstrated vulnerability: complete losses,
  survivors descending from 1-4 roots (a warning, not an ESS). Increasing M helped; increasing P also changed
  performance, at greater cost (M512/P80: 4 of 5 runs within ±0.1, one complete loss).
- NRPT and the M512 variants have ensemble means compatible with 0.3; five runs cannot separate systematic error from
  run-to-run variability. The M256 means are 0 and 0.116.
- log Z near log(0.7) in lost runs corroborates loss only because the truth is known.
- The adaptive P controller failed its budget in one run; its comparison must include the 600-s incomplete run.

**Verdict:** SMC shows promising improvement (M512/P80 accurate in 4 of 5 runs, still vulnerable to complete loss).
Neither method has demonstrated dependable performance. Pipeline unchanged.

**Next (bounded, after a timing check):** longer NRPT and SMC M 1024 / 2048 at P 20, at matched runtimes. It measures
improvement at the tested budgets only: 1/√cost is asymptotic, and extinction or trapping can keep runs out of that
regime. Report RMS error, every seed, extinction frequency, and fraction within tolerance. **Reliability needs an
error tolerance and an acceptable failure frequency, both the user's.**

## User requirements and scene viability (2026-11-23)

- **Tolerance ±0.1 on occupancy; a single fit per image**, so the requirement is per-run reliability. Failures: none
  preferred. An acceptable failure rate is still to be named. Verifying a rate p needs about 3/p consecutive successful
  runs on the known-answer target (rule of three: ~60 runs for 5%, ~300 for 1%).
- **M2048/P20 on TNG (projection, not measured):** ~16× the transitions per stage of the measured M256/P10 run
  (~120–140 s per stage at low β). That gives ~35–40 min per stage, ~100–230 h over the projected 160–360 stages.
  M512/P20 would take ~27–60 h, against NRPT's measured 6.74 h. Not viable within 10 h without about an order of
  magnitude fewer stages or a much cheaper stage. The needed M grows as 1 / (smallest weight along the path): 0.3–1% on
  the toy, ~0.1% where the AGN host lost region 1.

## Scaling runs (2026-11-23; tolerance ±0.1 per run, single-fit use case)

| Variant | Occupancy per run (true 0.30) | RMS | Within ±0.1 | Extinct | Median wall |
|---|---|---:|---:|---:|---:|
| SMC M1024, P20 | .147, .589, .298, .387, .481 | .172 | 2/5 | 0 | 59 s |
| **SMC M2048, P20** | .208, .289, .135, .264, .322 | **.087** | **4/5** | 0 | 93 s |
| NRPT, 14,000 sweeps | .128, .256, .388, .323, .595 | .159 | 3/5 | 0 | ~130 s |
| NRPT at 93 s (prefix, 9,463 sweeps) | .159, .197, .474, .307, .601 | .174 | 1/5 | 0 | 93 s |

On the toy at matched elapsed time, SMC M2048/P20 gives the best per-run accuracy observed. Five runs can neither
bound a failure rate nor separate bias from variability, and errors do not fall cleanly with cost for either method.
The leading SMC setting projects to ~100–230 h on TNG, so **cost at scene size is the binding open question.**
