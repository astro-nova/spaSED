# NRPT development driver with the shared physical kernel (design 2026-11-19; decisions D1–D5 by the user; reviewed; implemented 2026-11-19, toy passed; TNG baseline 6.74 h 2026-11-23; § Review 2026-11-23: freeze fix, diagnostics, dual averaging first,
MBAR pooling deferred)

Plan step 2.2. User, 2026-11-19: "let's try" NRPT with the shared kernel after SMC-S on TNG reached β 1.4e-3 in
1.3 h with P growing to 80 per stage (history). Kernel: `physical_kernel.make_affine_kernel(per_chain_metric=True,
per_chain_beta=True)` with the scalable M1 metric, **no shear** (it hurt on TNG in every form, history 2026-11-19).

## What earlier runs say (history §3.3 and §3.8, 2026-11-17 entries)

- **Toy, NRPT (old driver, sampler coordinates):** swaps were most of its speed *per transition*. Slot τ was 1.2–2.0
  at β 0.02 and 2.7–4.1 at β = 1. Its local kernel alone (discovery lanes, no swaps) had τ 21–96. This held with 0
  full round trips in 1000 sweeps (86 slots, Λ 25.9): each rung is refreshed with states from hotter rungs. SMC has
  no such refresh.
  - **τ per transition is not efficiency per hour (review 2026-11-19).** At β 0.0204, SMC-S's stage had more ESS per
    hour (5600–8500 / h from 256 chains) than NRPT's slot sequence (2200–3600 / h). NRPT's 0.11 h is stage-5
    production only, without its adaptation. SMC-S later recovered the toy posterior in 1.1–1.29 h in all. So NRPT's
    advantage in total cost is not established; this comparison is to measure it, with warmup included.
- **TNG, NRPT pilot P0 (old driver):** 172 replicas, 22 s per sweep (NUTS + slices), Λ 50.7, 0 round trips in 582
  production sweeps. Ideal swaps on the same ladder also gave 0 tours in 1228 sweeps. Λ is a property of the target
  and reference, not of the kernel, so it carries over.
- **Round trips (Syed et al. 2021, §§3.5, 5.3; corrected on review 2026-11-19):** under the paper's idealized
  assumptions a finite ladder with pair rejections r_i has a system round-trip rate of 1 / [2 + 2 Σ r_i / (1 − r_i)]
  per sweep. 1 / (2 + 2Λ) is its dense-ladder limit. Near N ≈ 2Λ (r ≈ ½) the rate is ≈ 1 / (2 + 4Λ), about 1/205
  per sweep on TNG, half the dense limit. A given replica needs ~N times that per trip. Restored round trips do not
  certify regional weights (review 2026-11-17).
- **Cost of the new kernel on TNG:** 35 ms per chain transition at β 1.5e-3 (mean L 23, [S8]), against the old
  driver's ~128 ms per replica-sweep. At N ~ 100 rungs: ~3.5 s per sweep at that β, more at β = 1 (longer L).

**The questions:** (1) with the physical kernel, does NRPT's refresh give the cold rung a usable ESS per *total*
hour on TNG (warmup and metric transfers included), compared with SMC-S at matched wall time? Round trips are
expected late, if at all, in 10 h. (2) Does tempering earn its cost at all: against independent untempered β = 1
chains with the same kernel and metric (D6)? A better metric reduces SMC's local-mixing cost, not the equilibrium
overlap that forces small temperature increments; that is why something other than sequential tempering is tested.

## Rules

- A new development module `spased/dev/nrpt_physical.py`. Not the production driver (`fitting/jax_pt.py`), and none
  of its tuned settings or ladders (`pt_pilot_tng.pkl`). Nothing from the SMC runs (no metrics, steps or βs).
- Shared low-level pieces only:
  - the target (`smc_mutation.scene_target`: V, exact prior draws, box, metric parts, collective directions);
  - `physical_kernel` (space, kernel) and `scalable_metric` (M1 builds);
  - NRPT's own ladder helpers from `jax_pt` (`_first_ladder`, `_respace_ladder`, `_pair_rejection`; the same
    algorithm, Syed et al.).
- Exact stop / resume, a time budget per call, checkpoints, tqdm on every phase.

## Algorithm

1. **Reference rung β₀ = 0:** a fresh exact prior draw every sweep, from `sample_reference`. This is an exact
   transition for π₀ = q.
2. **Sweep:** one transition per rung k ≥ 1 with the shared kernel (rung k's metric, ε_k, L_k), then DEO swaps
   (even pairs on even sweeps, odd on odd), accepted with min(1, exp((β_{k+1} − β_k)(V_k − V_{k+1}))).
3. **First ladder:** `_first_ladder` from `n_reference` exact prior draws (hot rungs at equal exact pair rejection
   while the importance ESS lasts), geometric above. Replicas at rungs the weights support start from resampled
   draws; colder ones from the stage-3 reference (`initial.starts[-1]`, an image-specific input like SMC's, from
   stage 3 of the same image).
4. **Warmup rounds** of doubling length (Syed et al.: 2^r sweeps, r = 1..R). After each round, from its second half:
   - respace the ladder to equal estimated rejection (`_respace_ladder`), with N from Λ (D3);
   - rebuild each rung's own metric from the states it held (D1);
   - update each rung's (ε, L) rule (D2).
   States carry over to the new rungs by nearest β.
5. **Production:** everything frozen. Store the cold rung every sweep (summaries) and every K-th full state; record
   per-sweep V, swap decisions, local acceptance, numerical rejections, collisions and replica indices (round trips,
   tours).

## Decisions (user, 2026-11-19)

- **D1, the metric per rung: one metric per rung**, kept on the host and moved to the device per batch (a batch of
  16 rungs is ~4.6 GB of M1 on TNG).
  - No sharing between rungs: the user expects sharp transitions of the potential at some temperatures, where a
    neighbour's metric would be wrong.
  - Condition: the transfer must not be too slow. Measure it in the first TNG warmup round (seconds per sweep spent
    moving metrics vs computing). If it dominates, return to the user; no grouping rule is to be invented here.
- **D2, step size and trajectory length: Buchholz et al.'s pilot rule per rung**, with its published defaults, as in
  SMC-S.
  - **Pilot transitions** (scored, then discarded with the warmup): the first half of each warmup round. Each
    draws ε ~ U(0, ε_max) and L ~ U{1..L_max} (round 1: the published ε_initial and L_max_initial).
  - **Tuned transitions:** the second half of each round, and production. Each draws (ε, L) from the rung's
    categorical distribution, set from the pilot scores (jump² · acceptance / L) as in SMC-S's `pretune_update`,
    which also gives ε_max and L_max for the next round's pilots. The ladder and metric statistics come from this
    half.
  - Randomized-length HMC with a Metropolis correction: no NUTS tree and no U-turn rule (unlike the pipeline's HMC,
    whose lengths are calibrated by NUTS during warmup). Production freezes the metric and the distribution; ε and L
    still vary between transitions.
  - The pilot-divergence step limit applies.
  - Nothing comes from SMC-S's runs.
- **D3, the number of rungs: N ≈ 2Λ**, i.e. N = ⌈2Λ⌉ + 1 with Λ (sum-of-rejections estimator) re-estimated each round:
  ~100 on TNG if Λ ≈ 50.
  - Source: Syed et al. (2021), as stated in the Pigeons.jl documentation (output reports; "roughly 2Λ", derived
    under simplifying assumptions). Not yet checked against the paper's own text.
  - The production yaml's `target_rejection` 0.3 (no recorded source) is not used.
- **D4, the collision cap: much smaller than "ndim"** (user: the capped transitions would likely be discarded
  anyway; a capped drift rejects that chain's proposal only).
  - Proposed value, for the user to confirm: bound one drift's reflection cost at about one gradient. Cap =
    ⌈1 / c⌉ with c the cost of a collision in gradients, measured on the TNG probe ([T3]: 0.143), giving **7 per
    drift**.
  - TNG has shown ≤ 5 per drift in SMC-S. The toy's tails were longer (M1 run: max 85, one drift 454), so expect
    more cap rejections there. Report them per rung.
- **D5, slice moves:** off, so the test isolates the kernel.
- **D6 (review 2026-11-19): an untempered control, run FIRST** (second review: a bounded no-tempering attempt
  before investing in the driver; a small cell on the existing kernel: `scripts/cells/cold_chains_cell.py`, written
  2026-11-19, not run). Independent β = 1 chains with the same physical
  kernel and per-chain M1 metric, their own adaptation (D2's rule, the metric from each chain's own warmup) and
  dispersed starts: stage 3's distinct optima (`initial.starts`, found by the procedure itself; starts, not
  weights).
  - Compare with NRPT's cold rung: posterior summaries, between-start agreement, drift between halves, and ESS per
    total hour.
  - A comparison, not a gate (CLAUDE.md: cold-chain convergence is not required before global exploration).
  - It measures whether tempering earns its cost. Fast within-chain ESS alone would not justify cold sampling: a
    metric cannot guarantee passage between separated regions (TNG had β = 1 in one region at R-hat 1.05, but 10
    distinct optima over 3,628 nats and two regions at β 0.01–0.1; history §3.3).
  - Implemented as a cell (no driver needed): per-chain M1, D2's pilot rule pooled over the chains, doubling warmup
    rounds, frozen production. NUTS is a possible later kernel comparison, not part of this question.
- **Initialization sensitivity (review 2026-11-19):** the colder rungs start from one stage-3 reference, so hot-rung
  agreement and cold ESS cannot establish the cold region weights. If the first TNG NRPT run is promising, run a
  second from different starts (another stage-3 optimum for the cold rungs, another seed), at the user's go (it
  doubles the cost), and compare the cold posteriors.

## Proposal (2026-11-22, for review): rung metrics from all rungs' states, reweighted

### What was observed

TNG, clean run (resident metrics, M1 per rung, D2's pilot rule), warmup round 8 (N 80, Λ 45.0; history
2026-11-22):
- Six rungs have collapsed steps: trajectory length ε × L of 0.04–0.28, against a median of 0.89. Mean ε is
  0.0008–0.006, local acceptance 1.00, and there are no energy divergences or cap rejections. They form two clusters:
  rungs 9–11 (β 0.96–1.12 × 10⁻³) and rungs 36, 38, 39 (β 0.030–0.044).
- The worst swap pairs sit beside those clusters. Pairs 12–13 and 37–38 reject 0.97; the ladder was respaced for
  equal rejection, and the median is 0.57 (binomial SE ~0.06 at 64 attempts). A rung that barely moves does not hold
  its β's distribution, so swaps with its neighbours fail.
- For comparison, SMC-S on the same image with the same M1 kernel ran at ε* ≈ 0.09 and acceptance 0.64–0.86 at
  β ~1e-3 (history 2026-11-18): steps ~100× larger at the same β. The geometry alone does not force these steps.
- Next round's ε_max recovered at four of the six rungs and stayed ~0.001 at the other two.

The image is not the subject here (user, 2026-11-22). The point is about the estimator, which is the same on every
image.

### The weakness, at the method level

Each rung's adaptation reads **one chain**. After every warmup round:
- the metric is rebuilt from the moments (c, C_a) of that rung's tuned-half states: 2^(r−1) autocorrelated states
  (1 in round 1, 128 in round 8, 512 in round 10);
- the (ε, L) distribution comes from that rung's 2^(r−1) pilot transitions.

SMC-S estimates the same quantities from a population at each stage. M1 uses the moments in three places
(physical_kernel.md § Factor chain):
1. the centre c, where the per-pixel Gauss–Newton blocks are evaluated;
2. the completion H0 + D_cᵀ C_a⁻¹ D_c;
3. the collective correction U_c, which gives the collective coordinates exactly the covariance C_a.

So an error in one chain's moments goes straight into the metric. For example, a drift during the round, or a swapped-in state
from another configuration, inflates C_a along it: the metric is then too wide there, the rung is stiff in z, and ε
must shrink by about the inflation of the sd. A mean c between two configurations evaluates the curvature at a point
in neither. And the estimate feeds back: a rung with a poor metric moves little in the next round, so its next
moments come from a near-frozen chain (C_a too small, or not positive definite, in which case the implementation
keeps the previous moments).

Which of these happened at the six TNG rungs is not established, and the proposal does not depend on it.

### Proposed estimator

Build each rung's moments from the tuned-half states of **every** rung (plus rung 0's exact prior draws in that
half), reweighted to the rung's β. This is the standard multiple-importance (deterministic-mixture / MBAR) estimator
for states pooled from known densities π_j ∝ q · exp(β_j V) (V as the driver uses it: the log-likelihood):

  w_k(x) ∝ exp(β_k V(x)) / Σ_j n_j exp(β_j V(x) − f_j),

with n_j the states from rung j and f_j = log(Z_j / Z_0) from the MBAR self-consistent equations on the same
states. These are the round's own V values, one scalar per state, already computed. Then c_k = Σ w_k(x) x, and C_a,k
is the weighted covariance of the collective coordinates (with the 1 − Σw² correction, as `_moments` does now).

- **No new numbers.** The weights decide how far each rung pools. The MBAR iteration runs to the float64 floor
  (numerics). The weights' ESS is reported per rung.
- **D1 (no sharing between rungs; reason: sharp transitions of the potential).** Across a sharp transition the
  overlap between rungs is small, so the weights put the mass back on the rung's own states, and the estimator
  becomes today's. Where neighbours overlap, it uses several chains' states instead of one. This revisits D1 only
  in that sense, and needs the user's decision. (Bands of adjacent rungs, `rungs_per_band`, were already allowed
  for memory on 2026-11-20. They share one metric built from one rung's states, which does not address this.)
- **Exactness is unaffected.** The metrics are adapted in warmup only and frozen for production. The estimator
  changes efficiency, not the target.
- **Unchanged:** the kernel, the M1 build (it takes (c, C_a) as now), the pilot rule, the ladder adaptation and the
  checkpoint contract (moments are still stored per slot).
- **Cost.** The weights need only V. The centre c needs the states themselves: either keep each round's tuned-half
  states on the host in float32 (N × 2^(r−1) × d: ~4.9 GB at N 100, round 10, d 23,805), or accumulate the
  collective sums online per rung and keep only a thinned set of full states for c. Open (Q3).

### What it does not address

- **The step distribution** still comes from each rung's own 2^(r−1) pilot transitions (1 in round 1). Pooling
  pilot scores across rungs is not straightforward, because ΔH and jump distances depend on the rung's β and
  metric. A ratchet in ε_max (if |ΔH| does not scale as ε², the regression cannot raise it) would remain. If the
  tests below show collapses with a good metric, this is the next item; it is not proposed here.
- **Non-equilibrium.** MBAR weights assume each rung's states come from π_j. A rung far from its distribution still
  enters with that assumption, diluted by its neighbours rather than removed.

### Tests (method level; nothing tuned on an image)

1. **Toy record (CPU, existing checkpoint):** the [N2b] listing on the toy NRPT run. Does a known-answer target show
   collapsed rungs with the single-chain estimator?
2. **Known answer with a transition (CPU, new test in `tests/dev/test_nrpt_physical.py`):** a target whose
   posterior moments change sharply with β (two components, one broad and one narrow with a higher likelihood),
   with exact per-β moments. Compare the single-chain and pooled C_a against the exact ones round by round, along
   with the resulting step sizes. Success: the pooled error is no larger anywhere, smaller where neighbours overlap,
   and no rung collapses; the cold rung's known answer still holds.
3. **Toy GPU rerun (~0.4 h, clean):** posterior equal to the references (§ Criteria), the per-rung ε profile, the
   estimator's cost per round.
4. **TNG:** a clean restart, only at the user's go.

### Update 2026-11-23: the run finished (history 2026-11-23)

- **Result.** 6.74 h in all at N 98 (3 rungs per metric slot), Λ 48.1. Production pair rejection is 0.40–0.61 on
  every pair but one (0.22), so the round-8 spikes resolved in rounds 9–10. Cold-rung τ is 2.5–7.3 sweeps: ESS
  ~70–205 per summary, 10–31 per total hour. There were 0 round trips, as expected at ~19,000 sweeps per replica
  trip.
- **For this proposal.** The single-chain weakness produced transients in the swap profile here, not a persistent
  failure. Two production rungs still have acceptance 1.00. The motivation stands (the estimator is fragile by
  construction) but is weaker than on 2026-11-22. Ranked below the item that follows.
- **A separate design flaw, found in the code (every image).** After the last warmup round, `_end_round` still
  respaces the ladder and rebuilds every metric slot. Production then runs each rung's (ε, L) distribution, which
  was tuned by round 10's pilot under round 10's metrics, on the rebuilt metrics. No pilot is run under the metrics
  production actually uses. Production acceptance was 0.13–0.61 at rungs 28–36, against 0.88–0.97 on most rungs.
  Cell [N2d] compares each rung's production acceptance with round 10's tuned-half acceptance at the nearest β.
  That is diagnostic evidence, not a causal test: the β values and state histories differ as well as the metric
  (review 2026-11-23).
  - **Proposed fix (Q5).** Freeze what was tuned together: after the last round, keep that round's ladder, metric
    slots and step distributions, and do not rebuild. This costs nothing extra, Λ is still reported, and exactness
    is unchanged. The alternative is to rebuild and then run a pilot half under the new metrics, which costs
    2^(R−1) more sweeps (~1 h on TNG).

### Questions for the reviewer

- Q1. Is the deterministic-mixture / MBAR weighting right for states from a ladder that changes between rounds?
  Only one round's states are pooled, all under that round's ladder.
- Q2. Is there a better-founded estimator for a per-temperature metric from a PT run? For example, pooling only
  over a rung's swap neighbourhood, or an established PT adaptation scheme.
- Q3. Store the tuned-half states, or pool only C_a and keep c from the rung's own chain? c sets where the per-pixel
  curvature is evaluated, so pooling only C_a may leave half the problem.
- Q4. Does the step rule's single-chain pilot need the same treatment before this is worth testing?
- Q5. Production freeze: keep the last round's ladder, metrics and steps unchanged (proposed), or rebuild and re-pilot?

## Review 2026-11-23 (three parts and a summary; summarized here, not archived verbatim)

**Verdict.** Keep the completed TNG run as the NRPT baseline. It shows computational feasibility (6.74 h, transfers
negligible, swap spikes gone, Λ ~48, numerical rejections tiny). Posterior accuracy and global exploration are not
established. Fix the adaptation handoff and the diagnostics first. MBAR pooling is **deferred**: a conditional later
experiment if metric estimates are still unstable after the calibration fixes.

### Corrections to our claims (adopt in all docs)

- **ESS is provisional.** `tau_geyer_ims` (Geyer's initial monotone sequence) is justified for reversible kernels;
  NRPT is nonreversible. Cross-check with a spectral or batch-means estimate (`tau_tukey_hanning` exists, its
  calibration not yet validated) and keep the Geyer value alongside. Fast cold-slot decorrelation can come from
  exchanges among configurations already present: it does not show correct global weights or independence from the
  initial cold configuration.
- **Round trips.** 98(2 + 4·48.1) ≈ 19,000 sweeps is one replica's timescale. The system rate is ~1 trip per ~194
  sweeps under the idealised assumptions, and resetting labels at production start adds a delay. So zero trips is
  neither a failure nor automatically expected. Coverage would also stay unproven with several trips.
- **The freeze mismatch is real; that it caused the low-acceptance block (rungs 28–36, 0.13–0.61) is a hypothesis.**
  [N2d] is diagnostic, not causal (see above).
- **Acceptance 1.00 does not establish collapsed steps.** It needs the step / trajectory distribution and movement
  diagnostics.
- **E[ε]·E[L] is not the mean integration time E[εL]** under the joint categorical distribution. The round records
  and [N2b] report the product of means.
- **The pilot-divergence limiter keeps each candidate's εL** (it raises L when it lowers ε), so a divergence-limited
  step does not by itself explain a short trajectory. (This withdraws my 2026-11-22 hypothesis for rung 9.)
- **"Not the geometry" and "frozen rungs explain the rejection spikes" were too strong.** SMC-S used other learned
  metrics and states, and its ε_max is not comparable with NRPT's mean selected step. Slow local motion can coexist
  with stationary marginals through swaps.
- **"One chain per rung" needs qualifying.** A temperature slot receives different replicas through swaps. Its
  observations are correlated, but not confined to one replica's trajectory.
- **The SMC comparison is descriptive, not matched-budget evidence** (a 1.3 h screen says nothing about SMC at
  6.74 h). "First global procedure to give β = 1 samples on TNG" is too broad. The defensible milestone: the
  standalone shared-kernel NRPT run completed inside the budget.
- **The 0.9 target in Buchholz's rule is not an acceptance target.** It enters only through the |ΔH| ~ ε² regression
  that sets the next pilot range. Selected small steps can give acceptance well above 0.9, and the paper does not
  recommend acceptance near 1. The score (jump² × acceptance / L) already penalises small steps, but it cannot pick a
  larger step the pilot range never offers. (This corrects my 2026-11-22 reading "acceptance ≥ 0.9 is the rule's
  design".)
- **A second run from "other stage-3 starts" needs such starts to exist.** `initial.starts` holds one state (cold
  control, 2026-11-19). Another seed from the same start tests reproducibility, which is a weaker initialization
  check.
- **The band report line was wrong** (it printed "a clear gap" unconditionally): fixed 2026-11-23. 0.884 vs 0.887 is
  no evidence that band edges do worse; acceptance alone is also an incomplete metric-quality comparison.

### Answers to Q1–Q5

- **Q1 (MBAR with changing ladders):** valid in principle; our sign convention for f_j is right once the weights
  are normalised. The denominator must use the source ladder and sample counts that produced that round's states. The
  numerator may target a β on the respaced ladder. The real difficulties are equilibration, overlap and correlated
  observations: MBAR does not repair missing configurations or transients, and the weight ESS does not measure
  temporal independence (Shirts & Chodera 2008). **Remove** the claim that a sharp transition makes the estimator
  fall back safely to today's: poor overlap makes the free energies ill-conditioned, and disconnection leaves them
  unidentified. The 1 − Σw² correction is not an unbiasedness correction for correlated, data-weighted samples.
- **Q2 (established PT adaptation):** Miasojedow, Moulines & Vihola (adaptive PT: temperatures plus random-walk
  covariance / scale) is a useful reference, not a justification for MBAR-pooled structured HMC metrics. Keep the
  current NRPT ladder adaptation; the run does not justify replacing the architecture.
- **Q3 (store states or pool C_a only):** pooled moments need each state's collective coordinates paired with its
  potential, so per-rung aggregates cannot be pooled afterwards. To evaluate the estimator exactly: keep the
  tuned-half states and potentials in a chunked host / disk store (4.9 GB float32 is right, before overhead), solve
  the weights from the potentials, then stream chunks into float64 sums. Mid-round resume then needs the stored
  samples, so "the checkpoint contract is unchanged" was incomplete.
- **Q4 (step rule first):** yes, the calibration handoff comes first. Do not pool pilot transitions across
  temperatures: their energy errors and jump scores belong to different targets and metrics.
- **Q5 (freeze):** adopt the minimal fix: keep the last round's ladder, metrics and tuned step distributions
  together for production. The trade-off is explicit: production uses the metric from before the last round. Rebuild
  plus a final step calibration is also sound (Stan's final step-size window after its metric updates); it costs
  sampling.

### Warmup cost (Part 2)

- The schedule fixes the split: warmup 2 + 4 + … + 1024 = 2046 sweeps (4.10 h, 7.2 s per sweep), production 1024
  (2.64 h, 9.3 s per sweep). Nothing in the run determined that adaptation needed 2046 sweeps or that 1024 production
  sweeps suffice. Rounds 9–10 are ~3/4 of warmup; round 10 alone ~2 h.
- **Batch boundary:** round 10 has 95 non-reference rungs (6 batches of 16), production 97 (7 batches, the last with
  one real rung plus padding): +17% kernel calls per sweep, a plausible large part of 7.1 → 9.3 s. Round 10 also mixes
  pilot and tuned transitions, so its average is not comparable. Optimise batching; never change the statistically
  chosen ladder to fit a hardware boundary.
- Levers in order: (1) the freeze fix (little warmup saving, possibly better production); (2) profiling; (3) shorter
  schedules as an experiment with `n_production` set explicitly (its default shrinks with `n_rounds`), compared on
  known-answer targets by posterior error and ESS per total time; (4) later, an explicit final calibration phase in
  place of a full adaptation round (its length or stopping rule needs validation; not chosen from TNG).

### Step-size control (Part 3; the user's proposal: an acceptance target of 0.85–0.9)

- Published precedent supports raising ε when acceptance is too high. **Dual averaging toward a target mean
  acceptance** (Hoffman & Gelman 2014 §3.2; it uses the Metropolis acceptance probability, not the 0/1 indicator)
  works for fixed-length HMC without a NUTS tree. Betancourt, Byrne & Girolami (2015) give ~0.6–0.9 as an efficient
  range, higher values more robust: 0.85–0.9 is its conservative end, precedent rather than a guarantee for the
  reflective structured-metric kernel.
- Recommended: first target **0.90** directly by dual averaging during warmup, under a fixed metric and β (this
  changes the controller, not the target); then compare **0.85** on the same known-answer tests (posterior accuracy,
  ESS per total time). One target, no per-rung acceptance band (finite-sample fluctuations).
- Make the trajectory-length policy explicit: raising ε at fixed L also lengthens the trajectory, while fixed
  integration time cuts the step count. Do not compare a new step controller and a new length policy at once.
- Changing the existing `target_acceptance` 0.9 → 0.85 would **not** implement this: it only loosens the |ΔH|
  regression threshold.
- Freeze the calibrated settings together before production (needs the handoff fix first).

### Adopted work order (the reviewer's four stages; each change separate so effects can be attributed)

1. **Correct and instrument the baseline (no long run).**
   - The freeze fix (Q5).
   - Report E[εL] alongside ε, L, acceptance probability and realised acceptance.
   - Cold ESS with a nonreversible-compatible spectral / batch-means estimate next to Geyer's.
   - Profile kernel execution, summaries, checkpoint writes, metric builds and transfers, with batch padding and
     L imbalance.
   - Pilot and tuned-half timings separately; explain the 6 → 7 batch jump.
   - Treat [N2d] as diagnostic.
2. **CPU known-answer tests**, including a target whose distribution changes sharply with β; repeated seeds;
   tolerances and budgets fixed before looking; exact stop / resume after any phase-boundary change.

   | Test | Comparison | Resolves |
   |---|---|---|
   | Final handoff | current rebuild vs freezing the calibrated combination | whether the handoff hurts acceptance / efficiency |
   | Step adaptation | Buchholz rule vs dual averaging at 0.90 | whether feedback prevents overconservative steps |
   | Acceptance target | dual averaging at 0.90 vs 0.85 | whether more integration error buys more movement per cost |
   | Warmup length | full vs shorter schedules, equal production length | whether warmup can shrink without posterior error |

   Read by posterior error, movement per computation, numerical rejections, ESS per total time. Replace the
   proposal's "pooled error no larger anywhere" by repeated-seed error comparisons with uncertainty.
3. **Toy GPU validation:** the corrected baseline, then the best-supported CPU variant; posterior vs the existing
   references; total / warmup / production cost; the profile decides batching / summary / checkpoint work; shorter
   warmup only after final calibration works; production length held fixed.
4. **TNG confirmation, at the user's go:** a clean run with a total budget set beforehand, compared with the
   6.74 h baseline on posterior summaries, drift, numerical reliability and the revised ESS (not acceptance alone).
   If promising: a repeat from another seed and a genuinely different start, once one exists. Report tours, but not
   as proof of region weights.

### Stage 1, code (2026-11-23; CPU tests written, not run)

- **Freeze fix (VERSION 2026-11-23a, superseded by b the same day):** production keeps the last round's ladder,
  metric slots and step distributions together; no rebuild or respacing after it. Older checkpoints are refused for
  resume (version) but still readable by the report.
- **Production from the last pilot (VERSION 2026-11-23b; user + review 2026-11-23):** the last round stops after its
  pilot half; ladder, metrics and the step distributions just calibrated under them are frozen there and production
  starts with the next sweep. Reason: the old tuned half adapted nothing more (its moments were unused after the
  freeze fix), so it was production in all but name. `n_production` (default 2^n_rounds = 1024) counts sweeps from
  the freeze: warmup is rounds 1..R−1 plus the last pilot half (TNG schedule: 1534 warmup sweeps instead of 2046,
  ~1 h less at the observed cost). The chain continues across the boundary: no replica relabelling, DEO parity keeps
  alternating (`parity0`). The last round's record is `pilot_only` (Λ comes from production). Caveat (review): freezing
  ends adaptation, not settling; equal retained sweeps need not mean equal ESS or bias, because the window starts
  earlier. Any further discard must be justified as settling time, by the check in stage 2 below, applied
  prospectively to every run (never chosen after seeing results). Does not apply retroactively to the old TNG run.
- **Records:** per rung, in each round's tuned half and in production: acceptance probability (besides realised
  acceptance), the expected squared jump in z (acc_prob × proposal jump², the pilot score's numerator: the movement
  diagnostic) and ε × L per transition; `mean_T` = E[εL] under the categorical distribution (next to E[ε], E[L]).
- **ESS:** the report gives τ by Geyer (reversible kernels only), Tukey–Hanning (spectral) and batch means
  (`tau_batch_means`, b = ⌊√P⌋, Flegal & Jones 2010), and ESS per total / production hour from the largest τ.
- **Timing:** per round (pilot and tuned half separately) and production: seconds per sweep in the kernel, the
  reference draw, swaps, records (summaries), tuning, checkpoints, plus kernel calls per sweep, padded slots and
  lockstep; the unattributed remainder; the warmup total from the time at production start (exact, also for the
  finished TNG checkpoint, whose rounds 1–8 recorded 0 min before the 2026-11-22 fix).
- **Tests:** the freeze (stop in the last round's tuned half, finish, compare ladder / sources / step
  distributions); the three τ estimators on AR(1) chains with known τ; the report's new fields and timing counts.
- **Tests (b):** production starts at the last pilot with everything frozen, stopping exactly at the freeze equals an
  uninterrupted run, round sweep counts [2, 4, 4] for 3 rounds, production length = n_production; DEO parity continues
  across the freeze (one-round run); the report fields.
### Stage 2 settings (user + review, 2026-11-23) and code

- **Seeds:** 5 per variant, the same seed ids for every variant; every result reported, then mean / sd over seeds
  (enough to show obvious instability, not small efficiency differences).
- **Tolerances:** the existing ones (|z| < 0.5 in true posterior sds, sd ratio 0.6–1.5) as **basic correctness
  checks**, not equivalence; actual errors and their seed spread reported. On the transition target also the
  component occupancy against its exact value (error and z with the indicator's own ESS; no threshold set).
- **Budget:** ≤ 30 min in all, including compilation. Matrix: 2 targets × {Buchholz, DA-0.90, DA-0.85} × 5 seeds =
  30 runs. Size the schedule from a timing probe BEFORE looking at statistics; if it does not fit, drop DA-0.85 first
  (priority Buchholz vs DA-0.90), never shorten runs until uninformative. Shorter-warmup tests deferred until this
  comparison is informative.
- **Trajectory length:** keep the pilot-learned distribution of L (as drawn from the pilot's categorical distribution),
  fixed during step calibration and production; no universal L or integration time. L counts steps, not distance:
  larger ε also lengthens εL, measured through movement and ESS per cost. DA gives feedback in both directions during
  calibration; it cannot guarantee production acceptance if the chain later meets different geometry.
- **Code:** `NRPTSettings(step_rule="dual_averaging", target_accept=...)` (no default target): Hoffman & Gelman
  (2014, §3.2) dual averaging of the acceptance probability per rung in every round's tuned half (γ 0.05, t0 10,
  κ 0.75, published; μ = log(10 ε0), ε0 the pilot distribution's mean selected step); the last round runs in full and
  freezes ε at the averaged iterate with L's pilot distribution, ladder and metrics. Kernel and V compiled once per
  target (cached on the target dict). Leapfrog steps counted per phase (work measure). Transition target
  `tests/dev/nrpt_targets.py` (exact β = 1 occupancy 0.3, steep rise toward β = 1, cold rungs started in the other
  component). Screen `scripts/cells/nrpt_step_rules_screen.py` (probe → run → report). Tests: DA settings, DA keeps
  L's distribution and freezes ε (production acceptance near target), DA exact resume, the transition target equals
  the analytic mixture.
- **Settling check for stage 2 (review):** on a known-answer target, one longer run per seed: compare the first 1024
  post-freeze sweeps with 1024 sweeps after discarding the first 512, by posterior error and drift, over repeated
  seeds. It decides whether the extra settling earns its cost.

**MBAR pooling, if revisited:** first test the estimator's accuracy on equilibrium samples with known moments, then on
correlated PT samples, then on a sharp-transition target.

**Numbers still to set (user):** the repeated-seed count, test tolerances and budgets (stage 2, before running); the
TNG total budget (stage 4). 0.90 and 0.85 are the user's proposed range, with published precedent (above).

## Criteria (user, 2026-11-19: as proposed; the threshold for "works" still to be set)

- **Toy first (CPU tests + toy GPU run):**
  - posterior equal to the existing toy references (SMC-S affine_dense_shear / affine_scalable_shear, SMC-T, old
    NRPT) within the same tolerances as those comparisons;
  - truth |z| as before;
  - round trips and tours reported;
  - cold-rung τ and ESS per hour against the toy SMC-S runs (M1: 1.29 h to β = 1).
- **TNG, bounded screen** (a cap the user sets after the warmup's projection), against SMC-S `affine_scalable` at
  matched wall time, all timings including warmup, metric builds and metric transfers:
  - cold-rung ESS per total hour of the galaxy-wide and regional summaries;
  - the untempered control (D6): agreement with the cold rung, between-start agreement, ESS per total hour;
  - numerical reliability (energy divergences, cap rejections);
  - Λ and the swap-rejection profile; round trips and tours (reported, not required);
  - agreement of the hot rungs with SMC-S at matching β, where SMC-S has populations (β ≤ 1.4e-3).
- **Threshold for "works":** the user's to set (e.g. cold ESS ≥ X per 10 h on the slowest summary).

## Tests (CPU, `tests/dev/test_nrpt_physical.py`)

- Swaps: exact DEO acceptance; a two-rung known answer.
- A known answer on the curved Gaussian / linear grid targets of the existing tests: cold-rung means and variances,
  and log Z by stepping-stone over the rungs as a check.
- Exact stop / resume, with an identical continuation.
- Per-rung metric transfer equals a resident metric (D1a).
- Round-trip / tour counting on a synthetic index sequence.
- The untempered mode (exchange off, β = 1 only) on the same known answers.
- Pilot vs tuned transitions: the first half of a round draws uniformly, the second from the categorical
  distribution (recorded per transition).

## Implementation (2026-11-19)

- `spased/dev/nrpt_physical.py`: `NRPTSettings`, `run_nrpt`, `nrpt_report`, `round_trips`.
- Rung metrics are always built from explicit float64 moments (c, C_a), accumulated online per rung in each
  round's tuned half. These are what the checkpoint stores, so a resume rebuilds identical metrics (no ~0.3 GB
  factors or state buffers pickled). The first ladder's hot rungs use weighted exact prior draws (weights at the
  rung's β); the colder ones use the start with (UᵀH0U)⁻¹. A rung with < 2 states or a non-positive-definite C_a
  keeps its previous moments.
- First ladder: `_first_ladder` at pair rejection ½ with the importance ESS ≥ k + 2 (k collective coordinates: the
  minimum for a non-singular weighted C_a).
- Defaults to confirm: n_rounds 10 and n_chains_initial 10 (Pigeons.jl), production 2^n_rounds sweeps, cap 7 (D4).
- Not done: the hot rungs' comparison with SMC-S populations at matching β (criteria): a cell step after the first
  run.
- Cell `scripts/cells/nrpt_physical_cell.py` ([N0]-[N2]); toy first, then TNG (criteria).
- Memory on TNG: ~0.3 GB per rung on the host (N ~ 100 → ~30 GB), one batch on the device. Every non-resident
  metric moves per sweep (~30 GB per sweep at N 100: to be measured; D1's condition). Patch 3 would cut the
  coarse factors ~5× (κ unmeasured).
