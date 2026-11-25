# N3: non-reversible simulated tempering (NRST) driver: design

Status: revision 3 (2026-10-09: BAR weight rounds, validation over tested
edges, batches of 8, all after N3a's first try); revision 2 (2026-10-08,
after review) implemented in `spased/fitting/jax_st.py`,
`tests/test_simulated_tempering.py`, `jax_pt.py` revision 2026-10-08b
(revision 3: 2026-10-09a; 2026-10-09b: effective-sample weights in the
BAR rounds after the slow-chain test failed). N3a's first try ran; the CPU
tests are being rerun.
Work order: `new_plan.md` N3.
Background: N1, N2 and S3a (`new_plan.md` Phase 3, `history.md` §3.9);
Biron-Lattes, Campbell & Bouchard-Côté 2023 (arXiv:2309.05578, "the NRST
paper"); Tan 2017 (SAMS, JCGS 26, 54).

## 1. Question and gate

- **Question:** M ≪ N chains walk the temperature levels with a persistent
  direction. At equal wall time, do they give more tours from the
  reference to β = 1 than NRPT, where every level is occupied every sweep,
  at an acceptable β = 1 ESS?
- **N3 is a screen, not the adoption decision.**
  - N3 decides whether NRST goes forward as the candidate driver.
  - Adoption is decided in E1, with contemporary arms matched in wall time
    and stated uncertainty.
- **One procedure:** NRST replaces NRPT production for both images or for
  neither; there is no per-image switch.
- **Expected:**
  - TNG galaxy: N1 with S3a's costs gives 10–19 ideal tours in 6 h
    (realistic 5–14), against 0–2 for NRPT.
  - AGN host: it depends on the weights and on local memory at the
    β ≈ 0.02 bottleneck. On the old pilot, accurate weights won and the
    time-half weights lost. N1/N2 are rerun on the new native-scale pilot
    before N3c.

## 2. Algorithm

**State.** For each chain j = 1..M: x_j (physical), a level i_j ∈ {0..K−1}
and a direction ε_j ∈ {−1, +1}. Levels 0 = β_0 < … < β_{K−1} = 1. Level
log-weights c_k ≈ log Z(β_k), with c_0 = 0. Each chain has a stable
identity and its own random streams.

**Extended target**, a product over chains:

    π(x, i, ε) ∝ q(x) exp(β_i V(x) − c_i) · ½

Here V = ln L + ln p − ln q, as in the NRPT driver. Conditional on level i,
x follows π_i exactly, for any fixed c.

**One sweep**, in the NRPT driver's order:
1. **Refresh:** every chain at level 0 gets a fresh exact draw from q.
2. **Independence proposals** at the hot levels the warmup marked (the
   NRPT mask, by level), accepted with min(1, exp(β_i (V′ − V))).
3. **Local moves:** fixed-length HMC (or MAMS) plus collective slices, in
   the level's band, metric, step size and integration time (§4.3). Chains
   at level 0 skip this step.
4. **Level move:** every chain proposes i → i + ε, accepted with

       min(1, exp((β_{i+ε} − β_i) V(x) − (c_{i+ε} − c_i))).

   On rejection ε flips. A proposal outside 0..K−1 is rejected, so ε also
   flips there.

**Exactness:**
- Steps 1–3 leave each π_{i_j}(x_j) invariant, with the levels held fixed.
- Leapfrog counts depend only on the chain's level and its own uniform
  jitter, never on x.
- Step 4 is the lifted Metropolis move on (i, ε) at fixed x.
- The composition preserves the product target.
- Fixed weight errors change level occupancy and mixing, never the
  conditional target at a level.
- The weights adapt only in warmup and are frozen for production.

**Chain independence.** With per-chain jitter and keys, the chains are
independent processes once the settings are frozen. They share a batch
only for execution. That independence is what lets their regeneration
cycles be pooled (§5).

**Not in the first version:**
- transport swaps and `extra_move`;
- preconditioner re-estimation;
- several level moves per sweep;
- occupancy biased toward β = 1.

## 3. Procedure: what adapts where

| stage | what | from |
|---|---|---|
| 1. NRPT warmup | ladder, Λ, step sizes, metric, integration times, independence mask (existing, unchanged) | NRPT rounds |
| 2. Conversion (CPU, seconds) | NRST level subset, initial weights (BAR), chain starts | stage 1's last phase and end state |
| 3a. NRST weight adaptation | weights only (§4.4) | NRST rounds |
| 3b. Frozen validation | occupancy, directional acceptance, summary memory with frozen weights | short frozen segment |
| 4. NRST production | everything frozen | — |

**Why the per-level settings come from NRPT:**
- NRPT gives every level one local transition per sweep; NRST gives it M/K.
  Refitting step sizes, metric and integration times from NRST's own visits
  would take K/M ≈ 4–10× as many sweeps. NRST sweeps are cheaper, so the
  wall-time factor is smaller.
- The NRPT warmup is the existing, tested adaptation, identical on both
  images.
- **Total cost of one source:**

      T_NRPT warmup + T_conversion/compile + T_NRST adaptation/validation + T_production

  NRST adaptation and validation come out of the same 10 h budget. Whether
  NRST can follow a shorter NRPT warmup is a follow-up (N4).

**Conversion inputs:** stage 1's last warmup phase (the step-size phase on
the final ladder: V for every slot and every sweep) and the warmup-end
state.
- Production records are not used, so the procedure is the one a
  production run would follow.
- The driver gains an explicit warmup-end snapshot (`warmup_end`: states,
  V, summaries), §6.
- Runs made before that change (the TNG pilot, the running AGN pilot) use
  `ladder_samples[0]`. That snapshot is taken after the first production
  sweep, so their NRPT benchmarks start at production sweep 1 as well
  (§7).

## 4. Rules (the same on both images)

### 4.1 Levels

- Use a subset of the final NRPT ladder. Each kept level then inherits its
  slot's band, metric, step size, integration time and independence flag
  exactly.
- Choose levels greedily from level 0 upward. Each next level is the
  furthest NRPT slot whose estimated edge rejection from the current level
  stays at or below r_ST = 0.5. β = 1 is always kept.
  - If even the adjacent slot exceeds r_ST, keep that edge and flag it
    (`edges_over_threshold`).
- **Edge estimates**, from the stage-1 V records at both slots with the BAR
  weights:
  - upward and downward acceptance, recorded separately;
  - the rejection used for the rule is 1 − ½(up + down).
  - Directional asymmetry is reported, because a weight error shows up as
    one-sided acceptance.
- **r_ST = 0.5 is an initial engineering choice.** In the idealized lifted
  walk, each level step costs one sweep, and a round trip takes ≈ 2Λ²/(r(1 − r))
  sweeps for large Λ, smallest at r = ½. N1's best rows (thinning 2–3) sit
  there. Unequal kernel costs, lockstep execution, imperfect weights and
  local memory can move the optimum.
- Expected: TNG ~171 → ~60–80 levels.

### 4.2 Chains and batches

- **M = 16 on both images** (initial engineering choice): one lockstep
  batch, which the TNG galaxy's GPU memory holds. In N1/S3a, M = 16 and
  M = 32 differ little, and M = 8 gives too few β = 1 samples.
- **Batches:** each sweep, chains are sorted by level into consecutive
  batches (execution only). The shared kernel is required, since a batch
  mixes bands; scene targets provide it.
  - **Revision 3:** the default is batches of 8. In N3a's first try (TNG),
    one batch of 16 spanned the whole ladder and ran at lockstep efficiency
    0.35: batch maximum 104 leapfrog steps against a per-chain median of
    26, at 3.5 s per sweep.
- **Dispersed start:**
  - chain j = 0..M−1 starts at level round(j(K − 1)/(M − 1)), so both
    endpoints are included;
  - its state is that slot's warmup-end state, and ε alternates ±1.
  - With M < K, not every level is occupied at the start. The weights adapt
    where chains are and spread from there.

### 4.3 Local move per level

- NRPT batches hold consecutive slots, so one leapfrog count per batch fits
  every lane. An NRST batch spans the whole ladder.
- **Rule:** each lane uses

      L_j = round(T_{i_j}/ε_{i_j} · (1 + jitter·(2u_j − 1))),

  with u_j uniform, **per chain**, from the chain's own stream.
- **Code:** the HMC/MAMS kernels gain a per-lane L option. In JAX, vmap
  makes the loop masked, running to the batch maximum. NRPT keeps the
  scalar form, so its compiled kernels are unchanged.
- **Cost:** the batch costs its maximum L_j. S3a measured the
  batch-quantile rule (0.75), which is not an upper bound for this one;
  N3a measures it.

### 4.4 Weights

**Initial weights:** BAR Δlog Z between adjacent NRPT slots, from stage 1's
last phase (the N2 estimator), summed over the slots between kept levels.

**Online adaptation (stage 3a), revision 3: BAR rounds (default).**
- At the end of each round, c is re-estimated by BAR between adjacent
  levels from every state visited at each level so far, pooled with the
  conversion's NRPT samples at those slots.
- **Why this is valid:** the conditional at a level does not depend on the
  weights, so the visits are draws from each level whatever the weights
  were when they were taken. The estimate needs no traversal of the ladder
  and no gain schedule; it is N2's estimator, validated on the TNG galaxy.
- **Why it replaced SA as the default:** on N3a's first try (TNG; 16 chains,
  89 levels), the SA below moved good conversion weights (per-edge
  |ln(up/down)| ≤ 0.26) by 0.84, then 1.33, then 2.46 nats per round.
  - The chains covered only 11–24 levels each in ~350 sweeps, and the
    occupancy update followed where they happened to be.
  - Validation then saw implied occupancy from 0.01× to 8.7× uniform.
  - Test: `test_bar_weights_survive_chains_slower_than_the_ladder`.
- **Effective-sample weights (2026-10-09b):** visits by chains slower than
  the ladder are draws from their level but strongly correlated (one chain
  carries nearly the same state across many visits). Pooled unweighted,
  they swamp the conversion samples. The slow-chain test missed by 0.75
  nat; in a numpy replica, more than 0.5 nat in 37% of seeds against 5%
  weighted.
  - Each source's draws at a level are weighted by ESS / n from the
    cluster-robust variance of their mean: chains are the clusters for
    the visits, ten blocks of consecutive sweeps for the conversion
    samples. Draws frozen within a chain count once per chain; a level
    visited by one chain only counts once.
  - Fast chains are unaffected (replica: median error 0.087 vs 0.082 nat).
- SA stays available (`weight_method="sa"`).

**Alternative (`weight_method="sa"`): Rao–Blackwellized stochastic
approximation (SAMS).**
- After each sweep's local moves, every chain gives
  p_j(k) = softmax_k(β_k V_j − c_k) over all levels; this costs nothing,
  since V_j is known. Then

      c_k ← c_k + γ_t · K · (p̄_k − 1/K),   p̄_k = (1/M) Σ_j p_j(k),   then c ← c − c_0.

  An over-occupied level gets a larger c_k, which lowers its probability.
- **Gain**, with t = sweeps since stage 3a began (stored in the
  checkpoint) and t_0 = K/M (one expected visit per level):
  - **stage 1** (every adaptation round but the last):

        γ_t = γ_0 (1 + t/t_0)^(−0.6),   γ_0 = 0.3 · M/K

    γ_0 is chosen so that a level holding one chain's probability moves
    ~0.3 nat per sweep at the start. The value comes from a numpy toy
    (Gaussian path, 23 levels, 16 chains with exact local draws, BAR
    perturbed by 1.5 nat per level; 448 adaptation sweeps):
    - 0.1 left 0.8–1.8 nat of error;
    - 0.3 left 0.3–0.8 nat, with occupancy ≥ 0.5;
    - 1–3 overshot.
  - **stage 2** (the last adaptation round, starting at sweep t_s):

        γ_t = 1 / (1/γ_{t_s} + (t − t_s)),

    which is continuous at t_s and decays as 1/t.
  - These defaults are checked on the toy tests (§6) and fixed for both
    images.
- **Rounds:** (64, 128, 256) sweeps.
- **Freeze:** the mean of c over the last round's second half (Polyak
  average).

**What online adaptation does not do** (either method):
- It does not remove origin memory. Both use the states the chains
  actually visit; SA equalizes occupancy under those dynamics.
- If the chains explore only part of a level's distribution (one region),
  the weights converge toward that part's normalizers. Occupancy can then
  be flat while physical exploration is inadequate.
- Adaptation can correct the initial BAR weights as exploration improves;
  it cannot replace exploration.

**Monitors, recorded per adaptation round:**
- the change of the relative weight profile, Δc_k after anchoring:
  max and RMS over levels, against the previous round;
- level occupancy;
- persistent physical-summary differences between chains whose last end
  was the reference and those whose last end was β = 1, at matching levels
  (L1's memory test, now by chain).

**Frozen validation (stage 3b).**
- 256 sweeps with the frozen weights. These sweeps are not production
  samples, and their time counts as warmup.
- **Directional identity (the gate's statistic).** With weights w = e^(−c):

      up_k / down_k = Z_{k+1} w_{k+1} / (Z_k w_k)

  exactly, where up_k and down_k are the mean level-move acceptances across
  edge k. So ln(up/down) is the edge's occupancy-weight error, and its
  cumulative sum gives each level's log occupancy relative to level 0.
  - It uses every level-move attempt, so it needs no traversal of the
    ladder.
  - Like everything else here, it assumes each level's states follow that
    level's distribution.
  - Directly measured occupancy from 16 slow chains in a short window
    mostly reflects where the chains started.
  - Toy check: a +3-nat error at one level gives implied occupancy 0.05
    there (e⁻³).
- **Pass (revision 3):**
  - at least half of the edges attempted both ways;
  - the implied occupancy over those edges within [0.5, 2] × uniform at
    every level, with deviations within 2 standard errors of the range
    counted as inside.
  - Untested edges and whether level moves reached both ends are reported,
    not gated.
  - Why the change: on the TNG galaxy, chains need hours to cross the
    ladder. N3a's 64-sweep validation could not cross every edge or reach
    both ends (22–30 of 88 edges untested), whatever the weights.
- The measured occupancy, in 8 level groups, is reported and flagged
  outside [0.5, 2] (`occupancy_uneven`), not gated.
- **On failure:**
  - one more stage-2 round of double length, then validation again (once);
  - if it still fails, `weights_unsettled` is added to the unresolved
    reasons and production runs as a diagnostic.
  - A `weights_unsettled` run cannot pass the N3 screen.
- The memory monitor is reported alongside the result. It does not gate
  validation (origin differences are what NRST is meant to remove over
  production), but large persistent differences are flagged.

## 5. Records, regeneration and estimators

**Per sweep:**
- each chain's level, direction, V, and level-move acceptance probability,
  with the proposed direction;
- local acceptance, leapfrog counts, batch groups and seconds;
- in stage 3, c.

**Accumulated every sweep** (cheap, for the ratio estimator):
- per block, the count of chain-sweeps at β = 1, and the sum and sum of
  squares of every summary over them;
- repeated states (a chain that stayed at β = 1 without moving) are
  included.

**Kept states (thinned):**
- β = 1 states every `keep_every` sweeps;
- all chains' summaries every `trace_every` sweeps;
- all chains' states and levels every `keep_ladder_every` sweeps.

**Regeneration (the lifted atom).**
- A chain regenerates in a sweep that starts at (i, ε) = (0, −1). Its x is
  refreshed from q, and the level move then bounces it to (0, +1).
- (0, +1) at the start of a sweep arises only from such a bounce (or the
  initial state), so the boundary is unambiguous.
- Visits to level 0 at other directions are not counted as regenerations.

**Recorded separately, per chain:**
- regeneration cycles, including those that never reach β = 1;
- the first β = 1 arrival since the last regeneration (a **tour**);
- completed reference → β = 1 → reference **round trips**.

**Rules:**
- The initial incomplete segment before a chain's first production
  regeneration is excluded from regenerative estimates.
- Unfinished final cycles are marked and excluded.
- Arrival eligibility resets at production start, so warmup history
  cannot count as production exploration. NRPT already resets its
  last-end records there.

**β = 1 ESS: ratio estimator**, the same for both drivers.
- For summary h, production is split into B wall-time blocks. In each block:

      S_b = Σ_{t,j ∈ b} 1{i_tj = K−1} h(x_tj),   N_b = Σ_{t,j ∈ b} 1{i_tj = K−1}

  For NRPT, N_b is the number of sweeps in the block.
- Then:

      μ̂ = Σ S_b / Σ N_b,   R_b = S_b − μ̂ N_b,
      Var(μ̂) ≈ B s_R² / (Σ N_b)²,   ESS = Var_π(h) / Var(μ̂)

  Empty blocks stay in, with their counts.
- **Block sensitivity:** report ESS at B = 10, 20 and 40. If the values
  differ by more than 2×, or fewer than 5 regeneration cycles reaching β = 1
  supply the β = 1 samples, the ESS is reported as **unresolved**.
- **Tour-rate uncertainty:**
  - NRST: from the regeneration cycles (ratio of tours to cycle time over
    i.i.d. cycles, pooled over chains);
  - NRPT: from the same block scheme on tour counts.
  - With too few events, the comparison is **inconclusive**.

**Cross-check.** The two drivers' β = 1 summary means are compared within
their uncertainties.
- This is a diagnostic, not a pass criterion.
- Agreement does not prove coverage. Disagreement can mean one driver found
  a region the other missed; neither driver is taken as the truth.

## 6. Code

- **New module `spased/fitting/jax_st.py`:**
  - `simulated_tempering(target, start, ...)`: the generic core, with the
    same target dict as `replica_exchange`;
  - `st_start_from_pt(pt_result, n_chains=16, edge_rejection=0.5)`: stage 2,
    returning a start dict (levels, inherited per-level settings, BAR
    weights, directional edge estimates, chain states, the NRPT run's band
    betas and reference);
  - `run_simulated_tempering(observations, model, sps, spatial_priors,
    start=...)`: the scene wrapper, reusing `_cached_scene_target` with the
    NRPT run's preconditioners;
  - `st_report`;
  - `compare_tempering(pt_result, st_result, hours=None)` (§5 estimators;
    prefixes at matched wall time; startup and sustained rates separately).
- **Changes in `jax_pt.py`** (revision 2026-10-08b):
  - per-lane L in `_make_hmc_kernel` / `_make_mams_kernel`, a new flag that
    defaults to off;
  - a `warmup_end` snapshot in NRPT results.
  - As built, NRPT's batch loop is **not** refactored: NRST batches
    differently (sorted by level, per-chain L) and has its own loop, so
    NRPT's code path is untouched.
  - NRPT needs no new accumulators: its per-sweep `top_summaries` already
    feed the ratio estimator.
  - None of this touches the running pilot: the user syncs, and the pilot's
    cell keeps the module it imported.
- **Checkpoint state** (exact stop/resume in every stage):
  - per chain: x, level, direction, stable identity, last end, regeneration
    and arrival bookkeeping;
  - c, the gain counter, the stage (3a round, 3b, production), t_s,
    γ_{t_s};
  - the Polyak accumulators, the validation accumulators, the monitor
    accumulators and the block accumulators;
  - rng and key.
  - Whole-call time budget and tqdm as in NRPT.
- **Tests** (`tests/test_simulated_tempering.py`, 10 tests, CPU,
  `JAX_PLATFORMS=cpu`), as built:
  1. Gaussian toy with analytic log Z(β): frozen exact weights give uniform
     occupancy and correct β = 1 moments, and the validation passes.
  2. Frozen wrong weights (+3 nats at a middle level): that level's
     occupancy falls below 0.3×. The validation fails, and with no
     extension allowed the run is `weights_unsettled`. The β = 1 moments
     are still correct.
  3. The online weights reach the analytic log Z within 0.5 nat from a
     1-nat perturbation (rounds 256/512/1024). The weights freeze at the
     Polyak mean.
  4. Flat V with exact weights: every level move is accepted.
     - Every regeneration cycle lasts 2K sweeps and reaches β = 1.
     - Tours are 2K apart, and round trips equal the cycles.
     - Regenerations happen only at sweeps that start at (0, −1); the open
       last cycle is excluded.
     - This replaces the scripted-path test 11 of revision 2.
  5. Bimodal toy, converted from an NRPT run: the conversion uses the
     `warmup_end` snapshot (it also checks that snapshot), mixes two bands
     in one batch, and recovers the β = 1 mode weights and means.
  6. `st_start_from_pt` on a Gaussian NRPT result: the BAR endpoint is
     within 1 nat of analytic, the kept edges are at or below r_ST, and an
     unreachable r_ST flags the edges and keeps every slot.
  7. Stop/resume is bitwise exact: a stop inside weight adaptation, a
     resume through validation into production from the pickled
     checkpoint, and two continuations from one in-memory result.
  8. The per-lane-L kernel equals the scalar kernel when all L are equal,
     and counts each lane's own L.
  9. BAR on a known ratio; the ratio estimator with variable and empty
     blocks against the replicate variance of the mean (within 0.6–1.4×).
  10. **Flat occupancy does not validate region occupancy:**
      - symmetric modes, all chains starting in one, a run too short for
        any reference → β = 1 passage;
      - the implied occupancy passes, every β = 1 draw is in one mode
        (truth: half), and only the tour count flags the run.
      - The memory monitor is not asserted, because it needs ≥ 5 chains
        per origin group.

## 7. Runs (GPU, one job at a time) and the screen

| step | what | GPU time |
|---|---|---|
| N3-T | tests 1–10 on CPU (server) | — |
| N3a | TNG smoke: conversion from `pt_pilot_tng.pkl`, one short adaptation round, validation, 50 production sweeps; measures s/sweep with per-lane L | ~20 min |
| N3b | TNG screen: 3 h in total (compile, adaptation, validation, production) | 3 h |
| N3c | AGN screen, after the new native pilot and the N1/N2 rerun: NRST from that pilot's `ladder_samples[0]`, 3 h, against the pilot's production from sweep 1 | 3 h |

**Benchmarks:**
- **N3b's benchmark is historical:** the TNG pilot's production records (0
  tours in 1228 sweeps at 22 s per sweep; revision 2026-10-07a is 1.13×
  faster on 20 sweeps, an uncertain correction). Prefixes are compared at
  matched wall time, with the timing correction applied and also without
  it. Startup (time to first tour) and sustained rates are reported
  separately.
- **N3c's benchmark is contemporary:** the same model, data and revision,
  from the same snapshot.
- In both, NRST's clock includes compilation, adaptation and validation.

**Screen outcomes**, per image: pass, fail or inconclusive.
- **TNG galaxy:**
  - **pass:** NRST completes ≥ 3 tours (a feasibility milestone, not a
    coverage claim), more than NRPT's prefix, and the validation passes;
  - **fail:** 0–1 tours, or `weights_unsettled`;
  - the ESS ratio is reported but does not decide the screen against a
    historical benchmark.
  - **Revised 2026-10-09 after the N3a diagnosis (plan Phase 3c):**
    - **pass:** ≥ 3 tours and more than NRPT's prefix; **fail:** 0–1
      tours.
    - The validation is reported but no longer gates, and there is no
      extension round: the directional statistic needs the lifted chain
      at stationarity, and chains covering ~10 levels per 114 sweeps
      carry their arrival side in V.
    - N3c (AGN host) runs only if N3b passes. Its validation clause is
      revisited then.
- **AGN host:**
  - **pass:** NRST's tour rate is not below NRPT's beyond their combined
    uncertainty, the slow-summary ESS-per-hour ratio meets the allowed
    trade (below) with its block-resolved interval, and the validation
    passes;
  - **fail:** a significantly lower tour rate, or an ESS ratio clearly
    below the allowed trade, or `weights_unsettled`;
  - **inconclusive** otherwise. "Both zero tours" is inconclusive, not a
    pass.
- **Allowed trade (the user's decision):** the screen permits NRST a lower
  slowest-summary ESS per hour, down to 0.7× NRPT's, in exchange for more
  tours. That is an explicit allowance of up to 30% ESS loss, not "no
  loss".
- **Decision:**
  - both images pass → NRST goes to E1 as the candidate driver;
  - either fails → NRPT for both;
  - inconclusive → a longer bounded run, if the user approves the GPU time,
    or NRPT.
- **Adoption (E1):** contemporary matched arms on both images, the §5
  estimators, and a stated ESS allowance. V1 is built on the adopted
  driver.

**Cost:** N3 adds ~6.5 GPU hours of experiments. If NRST is adopted, it
replaces NRPT production, but stages 2–3b take part of each source's 10 h
budget.

## 8. Risks and open points

- **AGN bottleneck:** the weights may learn restricted normalizers or
  oscillate. The monitors in §4.4 show this. N3c measures whether flat
  occupancy comes with physical flow through the bottleneck.
- **β = 1 throughput:** with uniform occupancy, β = 1 gets M/K ≈ 0.2–0.3
  chains per sweep. Occupancy biased toward β = 1 is the next arm if ESS
  binds; it changes directional acceptance and arrival rates.
- **Lockstep:** per-lane L costs the batch maximum. If N3a shows the cold
  levels dominate, two sorted batches of 8 may be cheaper. This is an
  execution-only choice, made from N3a's timings.
- **NRPT warmup cost:** stage 1 stays NRPT's full warmup, the largest fixed
  cost on the TNG galaxy (171 replicas in its later rounds). N4 (if NRST is
  adopted) asks whether a shorter NRPT warmup suffices.
