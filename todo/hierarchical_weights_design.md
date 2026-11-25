# Hierarchical basin weights: kinetic basins, tree of anchors, restricted free energies

Recorded **2026-10-15**. Sources: the user's proposal, two reviewer responses, and the
agent's notes. The [active plan](new_plan.md) owns the queue. Detailed numbers are in
[history](history.md).

**Status (2026-10-16): the method is now a library pipeline** (`spased.fitting.run_scene_pipeline`;
full spec in [cleanup_review.md](cleanup_review.md), C4–C6; run cells
[p2_pipeline_agn_stages_cell.py](../scripts/cells/p2_pipeline_agn_stages_cell.py); history entry
"2026-10-16: library cleanup and the pipeline"). Built and unit-tested, not yet run on an image. What changed
against the design below:
- **Discovery** (`spased.fitting.msm.kinetic_sets`): MS1/MS2's numpy MSM with the pre-stated rule made general —
  a split needs a spectral gap ≥ 10 or a disconnected component holding ≥ 5% of the frames, so **one region is a
  possible outcome** (FR1b's largest-gap rule always gave ≥ 2); smaller components are weak candidates, reported.
  Leaves = the β = 1 sets; the **tree from measured crossings** (committed, both ways, the coldest communicating
  rung = the node's anchor); no benchmark labels, starts or counts enter.
- **First pilot (2026-10-18): incomplete at discovery.** Two defects fixed: candidate labels and region constraints
  now use the summaries only (V, trained at β = 1, sent every hot frame to one class), and a heating stage starts
  lanes from each β = 1 candidate at every hotter rung (the MS2 design the first version lacked). History has the
  numbers.
- **Freezing** (`hierarchy.freeze_split`): FR1/FR1b's shrinkage LDA, else QDA, held-out by lane ≥ 0.98; a split that
  does not freeze collapses to one coarse leaf (its gates decide whether it mixes). Regions = intersections of the
  split constraints along the path: disjoint and covering by construction.
- **Estimation: one concurrent loop** (two reviewer answers, 2026-10-16). After freezing, the exploration ladder
  continues with frozen settings; each part (a split's anchor log-odds, a node's ladder sum) is estimated from the
  ladder's own in-region records where they pass its gate, and restricted runs (SR1-style anchors and two-ladder
  segments) start alongside only where the ladder falls short. This revives the HW1 v2 design consequence ("anchors
  are read from an equilibrated ladder, never from isolated fixed-β chains"), which SR1 had departed from.
- **Gates on the estimated quantity** (supersedes gate 2's round-trip requirement): independent starts or time halves
  agree (|d| + 2 se < 2 nats), minimum two-state MBAR overlap ≥ 0.03 between neighbouring rungs, committed crossings at
  anchors. **Round trips and tours are warnings** (neither necessary nor sufficient for the estimator). Fresh
  production windows (600 sweeps) after settling, as before.
- **Dominance stop** (supersedes correction 4's one-pair 1% bound): drop leaves while the combined upper bound of
  their β = 1 weight stays ≤ 0.003 (user: 3σ), w_up = 1/(1 + exp(D − z SE)), z from α = 0.00135 spread over the
  planned repeated checks; only once every needed part has a settled estimate over the full anchor-to-β = 1 path,
  never on intermediate-β ratios. Dropped leaves keep their bounds in the output.
- **Edge-wise BAR** along each path (incl. unequal per-rung samples from the ladder); joint MBAR not required for the
  pilot (reviewers). Uncertainty: bootstrap of the whole calculation with one shared time resample of the ladder.
- **Cold samples** kept per leaf (SR1 did not keep states); the output is the weighted sample set w_i / n_i, or an
  explicit incomplete result.
- **Correction:** the committed-crossing counter (SR1's `committed`) counted a flicker's return as a crossing; fixed.
  SR1's anchor counts were somewhat overstated (gate only; the SR1c ratio is unaffected).

**Status (2026-10-15):**
- **Milestone (reviewers):** one reliable sibling weight ratio, with its cost; "unresolved at
  the allotted cost" is an allowed outcome. Steps 0–5 are under "Milestone and corrections".
- **Tested:** the kinetic basin definer at a single β (MS1, β = 1, existing data). It
  recovered L, M (+M′) and H unsupervised. Integrated light cannot distinguish them
  (NS1/NS1b); lifting integrated draws as seeds is untested.
- **Step 0 done:** the isolated H lane is in the same basin as the other H lanes. Ordinary
  H lanes' fixed-b modes are separated by 20–40-nat straight-segment dips, so the fixed-b
  landscape is rugged everywhere.
- **Step 1 (HW1): rare case PASS at v5** (coverage 0.925 / 0.925, calibration 1.05 / 1.13, 0 unresolved, 40 reps).
  - Independent-draw check (review): no detectable bias in 40 reps (point estimates only; it does not validate the
    sampler or the bootstrap).
  - Anchors: consistent with the improved numerical reference within its uncertainty; v3's cold-anchor truth was wrong.
  - v1–v4's bias came from non-equilibrated restricted ladders, which the mean-ln L gate missed.
  - **v6 (written, the last toy run):** the final protocol (precision gate 2', separate settling and production, paired
    anchor agreement, round trips without half trips). v5 passed with a gate both reviews found too permissive, so v5
    validates the estimator with equilibrated ladders, not the final stopping rule.
  - Edge-wise BAR checks the hierarchical decomposition, not the (unimplemented) joint MBAR.
- **Step 2 done:** provisional tree root → H | {L, M} (0.015–0.025) → L | M (0.025–0.039).
- **Step 3:** the root (H vs {L, M}) is frozen with LDA on F_A (FR1b). L vs M is separable at 0.0389 (QDA) but agrees
  only 0.89 at 0.0612, so it is provisional. Step 4's gate 2' on the scene decides; no further cross-β subtests.
- **SC1 [observed]:** regions hold at β = 1 (V not driving; M′ and A3b M in one region); τ_eff at β = 1 ~70–320 sweeps
  (lane offsets); L|M anchors 0.0254 / 0.0612 (L almost empty at 0.015); path length 24 / 20.
- **HW1 v6 [observed]:** FAIL by its rule (18% unresolved at δ = 0.25; paired anchor agreement 0.88), with no bias where
  resolved (coverage 0.94 / 0.91). The tolerance must match the achievable se. Toy work stopped.
- **SR1 feasibility [observed]:** 3.56 s/sweep per 46-rung ladder, 4.67 s/sweep for the anchors; 8.3 GPU h at the
  minimum settling, 22.5 at the caps. Stage 1 (to the first gate checks, ~1.4 GPU h) measures the se first.
- **SR1 stage 1 [observed]:** L's ladder sums agree (d −0.15 ± 0.67); M's d +1.6 ± 1.1; anchors start-dependent (d
  +1.2 / +3.4 nats); 0 round trips at 300 sweeps (one-way ~600 expected). Stage 2 to 1200 sweeps. SR1's anchors are
  fixed-β lanes (not the toy-validated PT-ladder reads); their start-group gate guards this.
- **SR1b [observed]:** inside each region the ladder is slow, not blocked (worst pair rejection ≤ 0.42, none at the
  front; replicas span the ladder). The full ladder's missing round trips came from configuration switching at the
  front: first direct support for the hierarchy's premise.
- **SR1c [observed]: the first scene sibling ratio** (late window, a labelled deviation from the fresh-window
  protocol): ln(m_L/m_M) = +11.46 ± 0.46 at anchor 0.0254, +11.82 ± 0.47 at 0.0612. The anchors and the A/B repetitions
  agree at block lengths 50 and 200. Provisional dominance w_M ≤ 2.7e-5 within P (H not weighted). Internally consistent
  only: the anchor routes share most of the path and the repetitions share the anchors. The Q3/Q4 drift check passes
  (L's ladder sum +0.7 between quarters, below the flag). Cost 10.8 GPU h. **The step-4 milestone is met in its
  proof-of-concept form.**
- **Step 4 = SR1 (written):** P-restricted anchors and per-child restricted ladders (two start groups each), gate 2'
  precision form (2 nats, triage), fresh production windows; the first call is the feasibility screen.
- **Done before:** SC1 pre-checks (regions at β = 1 with and without V; τ_V at β = 1;
  frozen-label crossings in MS2; path-length table); HW1 v6; the driver tests (incl. the boundary-sensitive one); then
  the step-4 cost estimate with an explicit error budget, brought to the user before any GPU run.
- **User decision (2026-10-15):** a working proof of concept first (longer runtimes acceptable); precision and cost
  later. The question it answers for now (review 2): at W1's rates, 10 h buys triage ("A dominates, w_B < 1%", or unresolved), not
  comparable weights, unless the cold-end τ drops (the parked v1/v3 kernel work returns as the precision lever). Is
  triage scientifically enough?
- **Status caveats (review 2):** the tree is softer than it reads: only 0.039 passed the gap rule (12.0), and the 0.025
  H split (gap 4.2) came from H-start lanes on an unequilibrated rung, so H's split temperature is open. Discovery is
  not yet by the procedure: MS2's starts and the classifier training came from stored benchmark states, and the pilot
  never held H above β ≈ 0.04. Before "discovered automatically", the screen must start from the pilot's own rung
  states and quenches from them.
- **Implemented and tested (PASS 2026-10-15):** the driver's region restriction (`replica_exchange(region=...)`, `region_constraint`;
  restricted-ladder round trips between the ladder's own ends; no half trips).
- **Not implemented:** gate 2' in the scene, joint MBAR.

**Goal context (user decision, 2026-10-15):** computed configuration weights are acceptable
when the configurations are discovered by the procedure itself (hot ladder states quenched to
β = 1, then an automatic rule), not by multistart.

## Pipeline (user)

1. Start at the hot end and descend the ladder. Chains end in basins B1…BN.
2. At β = 1 the basins do not communicate (the benchmark), and each chain explores its own.
3. The basins are weighted. Their structure is a tree: one basin at β = 0, splitting as β
   rises, possibly several times.

## Weights: propagate free energies, not split probabilities (reviewer correction)

- **Split probabilities alone fail.** A probability measured at a split temperature is a
  weight at that temperature. Between the split and β = 1, each child's mass changes by a
  different factor (persistence). A bare product of conditional split probabilities gives
  hot-distribution weights, i.e. arrival fractions.
- **Each node C carries ln Z_C(β), with Z_C(β) = ∫_C prior · L^β:**
  - between splits, d ln Z_C/dβ = ⟨ln L⟩ restricted to C at β;
  - at a split, at an anchor β_a just hotter than the split, where the children still
    exchange freely: ln Z_child(β_a) = ln Z_parent(β_a) + ln p(child | parent, β_a).
- **Example** (the root splits at β₁ into A and B; A splits at β₂ into A1 and A2):
  - ln Z_B(1) = ln p(B | β₁) + ∫_{β₁}^1 ⟨ln L⟩_B dβ
  - ln Z_A1(1) = ln p(A | β₁) + ∫_{β₁}^{β₂} ⟨ln L⟩_A dβ + ln p(A1 | A, β₂)
    + ∫_{β₂}^1 ⟨ln L⟩_A1 dβ

  Both share the constant ln Z_root(β₁), which cancels in the relative weights. Segments
  shared above the lowest common ancestor cancel too, so nothing hotter than the hottest
  split is integrated.
- **Estimator:** one joint MBAR over all restricted ensembles plus the anchor ensembles gives
  every node's ln Z consistently; the tree only defines which ensembles exist. Use jax_st's
  cluster-ESS weighting.
- **The same mathematics as pairwise anchors at merge temperatures** (agent, same day),
  written top-down: the hottest split first, then each child's own splits.
- **Nesting is by construction; dynamics need not follow it.** A split region could
  reorganize at colder β. The per-node gates detect that.

## Basins defined kinetically (user principle; reviewer method; agent caveats)

- **Principle (user):** a basin is a set of states that exchange at a given temperature, so
  the exchange rate between candidate basins B_ij and B_ik (depth i, siblings j, k) at a
  colder front decides whether they are separate.
- **Method (Markov state models, standard in molecular simulation; implemented here in numpy
  + scipy, see MS1):**
  - **Features:** the summaries plus the energy decomposition: each prior term (GMRF per
    field, 1-D priors, radial AGN prior), the log-Jacobian sum, χ² per band. These are
    general (defined by the model on any image) and catch residual-structure differences
    that summaries miss. They are evaluated afterwards on thinned kept states.
  - **Slow coordinates:** TICA on fixed-β trajectories (time-lagged covariance).
  - **Microstates:** k-means in TICA space; transition counts at a fixed lag give the
    transition matrix.
  - **Number of basins:** the eigenvalues near 1; implied timescales t = −lag / ln λ; a
    pre-stated spectral-gap threshold (e.g. consecutive-timescale ratio ≥ 10); PCCA assigns
    states.
  - **Discovery only:** these per-β memberships find candidates. The weights use frozen
    regions (correction 1).
  - **Threshold [superseded by MS1's lesson: the spectral gap decides; T/100 alone splits continuous slow axes]:**
    two groups are one basin at β if their mutual implied timescale is ≤ T/100, with T the production sweeps per rung. Groups the sampler exchanges ≥ 100
    times per run need no weighting. Anchor candidates are judged by the **measured**
    count of independent visits to the rarest child, not by this cut. The earlier claim
    "~100 crossings by construction" is withdrawn (correction 2 below).
  - **Kernel-dependent by design:** a better kernel merges basins, and the hierarchy only
    splits what the sampler cannot mix.
- **Building the tree:** from cold to hot, map each metastable set at β_k to a set at the
  next hotter β_{k−1} by the memberships of its states; where two sets map into one, that
  is a merge.
- **Agent caveat, slow diffusion vs metastability:** at β = 1 there are within-basin slow
  axes with τ ≈ 100 sweeps and lane offsets persisting for ≥ 500 sweeps. A bare T/100 cut
  (≈ 16 sweeps for T ≈ 1600) would split those continuous axes. That is still correct for
  any nested partition whose gates pass, but it multiplies leaves. Require a spectral gap
  (discrete metastable sets) as well as the threshold; continuous slow axes stay inside a
  basin, at the cost of longer chains.

## Milestone and corrections (reviewers 1 and 2, 2026-10-15; adopted)

**Milestone:** one reliable sibling weight ratio, with its cost. "Unresolved at the allotted
cost" is an allowed outcome.

**Corrections to the design above:**
1. **Frozen regions.** Clustering at each temperature is discovery only. The weights use one
   frozen membership function per node, with children disjoint and covering their parent,
   at every rung and every anchor.
2. **Crossings are measured, not promised.** With occupancy p, the expected number of
   transitions in T sweeps is 2p(1−p)T/τ, so a 1% child gets ~2. An anchor qualifies by the
   measured count of independent visits to its rarest child, not by a timescale cut. (The earlier "100 crossings by
   construction" was wrong.) **Revised (review 2):** for a two-state switching indicator, n committed switches each way
   give ln(p/(1−p)) to ~√(2/n): 100 → 0.14 nats, 25 → 0.28, small against the 3–5-nat restricted integration error.
   The anchor needs to be unbiased (equilibrated), not ultra-precise: ~20–30 real crossings each way, enough for the
   time-half and start-group checks. GPU time goes to the ladders.
3. **Precision is a triage.** 4.6 nats is a factor of ~100 in weight: enough to establish
   overwhelming dominance, not comparable weights. Reaching 0.5 nats at the same efficiency
   costs ~85× more. **Qualified (review 2):** colder anchors are a weak lever on precision. The ladder-sum error is
   ~L √(τ / sweeps), with path length L = ∫ sd_β(V) dβ ≈ c ln(1/β_a) for sd(V) ≈ c/β, so 0.017 → 0.039 cuts the sd
   by only ~20% while the crossing rate falls by an order of magnitude. Colder anchors still help with bias (no
   integration through the front). More than half of L sits at β ≥ 0.1, where the within-basin τ ≈ 100 modes rule:
   the cold-end τ is the strong lever (τ 100 → 25 halves the error). SC1(D) gives the exact table.
4. **Dominance needs a calibrated bound.** With Δ = ln(Z_A/Z_B) and a calibrated lower
   confidence bound Δ_low, w_B^pair ≤ 1/(1 + exp(Δ_low)). Require that to fall below a
   tolerance (e.g. 1%). This is dominance within the tested pair only; other configurations
   and completeness stay open.
5. **Diagnostics by role.** Membership-indicator ESS at parent anchors (inside a restricted
   child the indicator is constant and says nothing). Energy and overlap diagnostics along
   the restricted paths. The final ratio's uncertainty is validated by resampling the whole
   calculation, plus independent repetitions; standard MBAR errors assume independent
   samples. jax_st's V-based ESS alone can overstate precision, because a basin indicator can
   mix far more slowly than V.
6. **Discovery data ≠ estimation data.** The merge screen starts from chosen populations, so
   its occupancies reflect the allocation. It identifies anchor candidates and trains the
   frozen classifier. The weights then come from fresh production data with the classifier
   and kernel settings frozen.
7. **Energy features are not proven sufficient.** Different residual maps can share χ² and
   prior penalties, so the fixed-b branch label stays an independent check. MS1's CK score
   says little when the transition matrices are nearly the identity.
8. **Wording, MS1:** "the current features and trajectories do not resolve M′ as a separate
   basin" (hidden metastability possible). Pre-state a spectral-gap threshold for the screen
   (e.g. consecutive-timescale ratio ≥ 10).
9. **Nested sampling** is less exposed to persistence than tempering, but with finite live
   points it can drop narrow modes: seeds only.

**Next steps:**
0. **[done: same basin; see findings] The isolated H lane (CPU/GPU minutes):** its CB3b-type energy terms against the other H
   lanes' spread, plus the fixed-b barrier diagnostic against the other H lanes' modes at
   its b, with H–H pairs as the control. It can flag a candidate; the fixed-b test is the
   stronger check.
1. **[mild PASS; rare PASS at v5; v6 = the final protocol, last toy run] Known-answer test of the whole estimator (CPU).** A tempered 2-basin mixture with
   different widths and known weights, including a child rare at the anchor but substantial
   at β = 1 (persistence). It uses frozen regions, restricted sampling, two anchors, joint
   MBAR, and error bars from block resampling and independent replicates. The true masses
   are those of the frozen regions. Pass: the truth inside 2σ in ≥ 90% of replicates, and
   the two anchors agree.
   - Mild case (rare case: D = 10, prior sd 4, centres 8 apart, 40 replicates from v5): D = 6, A narrow (σ 0.25) and B wide (0.5), weights 0.5/0.5, nearest-centre
     frozen regions, anchors β 0.02 / 0.1, 16 + 1 restricted rungs, random-walk Metropolis.
   - Edge-wise BAR along each child's ladder plus anchor occupancy. This is the hierarchy
     formula, equivalent to joint MBAR with nearest-neighbour overlap; MBAR comes in the
     scene version.
   - Chain bootstrap of the whole calculation, 20 replicates; membership ESS and counted
     entries into A at the anchors.
2. **[done: provisional tree root → H | {L, M} at 0.015–0.025 → L | M at 0.025–0.039] Merge-screen stage 1 (GPU, ~0.5 h).** 4 rungs × 16 lanes × 400 sweeps; β dense
   through 0.015–0.06; states every ~5 sweeps; starts from both benchmark basins, L/M′/H and
   the isolated H lane. Report per pair and rung: occupancy per child, crossings per child
   in each direction, crossings per GPU hour, and the spectral gap. Discovery only.
3. **[root frozen (FR1b, LDA on F_A); L vs M provisional (QDA; cross-β agreement 0.89)] Freeze the regions (CPU):** a classifier
   on summaries + V (energy features added nothing), validated on held-out lanes; the deciding test is gate 2' in step 4.
4. **[SR1 written; feasibility call next] One sibling ratio (GPU; cost estimate first):** fresh frozen production data, two
   anchors, restricted chains to β = 1, joint MBAR, two independent repetitions.
   - Pre-stated: the anchors agree within 2σ, and the repetitions agree within 2σ.
   - Triage: the dominance bound (correction 4) passes, or project the cost of 0.5 nats and
     decide, or unresolved at cost.
5. **Then** the full screen and the other pairs.

## Gates at every node

1. **The anchor (revised, review 2: ~20–30 committed crossings each way, counted with the frozen labels):** a
   measured count of independent visits to the rarest child, balanced in both
   directions; agreement across time halves and start groups (and the origin groups, where
   testable); membership-indicator ESS.
2. **Restricted mixing between anchors (gate 2', revised after HW1 v4):** the quantity being estimated, each child's
   ladder sum, computed separately from dispersed start groups, agreeing within 2 combined bootstrap se at two
   consecutive checks, with ≥ 3 round trips per restricted ladder. The ladders are extended in chunks (the first half
   discarded at each check) until it passes, or the child is unresolved. Start agreement on mean ln L is not enough:
   HW1 v4's prior-start ladders kept excess spill while passing it. Agreement still doesn't prove accuracy; HW1
   checks coverage against the truth.
   **Revised (reviews 1 and 2; HW1 v6):** a precision rule, not a no-difference test: settling stops when |Δ_groups| +
   2 SE < δ (δ from the final log-weight error budget; ≤ 1 nat for triage), after a minimum length, with ≥ 3 round
   trips per ladder counted between the ladder's own ends without half trips. Then a fresh predetermined production
   window with frozen settings gives the estimate (the stopping data are not reused). Start groups in the scene include
   the awkward states as their own groups: C2c M′ vs A3b M in the M ladder, A3b's H chain and lane 36. If the M ladder
   cannot reconcile M′ and M, the node splits.
3. **MSM validity** (discovery stage): implied timescales flat in the lag where they are
   comparable to the run; the Chapman–Kolmogorov test, which is weak when transition
   matrices are nearly the identity.
4. **Uncertainty:** energy and overlap diagnostics along restricted paths; block resampling
   of the whole calculation plus independent repetitions, including the covariance from
   anchors shared between nodes.

If the true structure is not tree-like at some level, gate 2 fails there: split the node
differently or extend the chains.

**Errors:** they add along the path from the hottest split to each leaf (one occupancy error
plus one integration error per level). Depth 2–4 is fine; deeper trees need longer anchors
at the top.

**Completeness:** unvisited basins are not found. Report the count of single-arrival basins.

## Findings so far

### Inputs from earlier tests (history)

- **The basins themselves:** β = 1 chains from L, M/M′ and H never cross (A3b, C2c, U4). The
  fold check (CB3a/CB3a-2, R1) found two **residual branches** that coexist at the same
  collective b along L → M → H. They are separated by a 43-nat straight-path barrier at H's
  b, and they stay separate at every resolution rung (R1). Qualified by HW0: ordinary H lanes'
  fixed-b modes are separated by 20–40-nat dips as well, so this barrier is not special.
- **Labels:** the summary-CV rule (U4's L/M/H) cannot tell the two residual branches apart
  at equal b (W1: same label for both fold-check modes, by construction). Stored L and H
  chains do carry different labels (H is +1.6 dex in logzsol level). So summary features
  suffice at the configuration level, and the residual level needs the energy
  decomposition.
- **The pilot ladder (W1; summary labels):**
  - the collective front sits at β 0.016–0.0185 (L 0.70 → 0.30, M 0.23 → 0.66);
  - H is unoccupied from β ≈ 0.04 up;
  - at β ≥ 0.4, occupancy disagrees between time halves;
  - zero tours, so hot rungs hold only reference-origin replicas.

  The merge screen's β grid should therefore be dense through 0.015–0.06.
- **Cost of restricted integration (W1, with β₀ = 0.0169):** ~26 rungs per region (∫ sd(V)
  dβ); the sd of ln(Z_A/Z_B) is ~4.6 nats at τ = 100 and 500 sweeps (~0.6 GPU h per pair),
  3.3 nats at 1000 sweeps. Cost is not the obstacle. Pairwise anchors colder than the front
  shorten this further.
- **Ruggedness at fixed b (W1b v1, inconclusive):** stored states' own fixed-b modes lie
  12–28 sd from both branch references. Distance cannot decide basin identity; W1b v2
  (barrier labels) is written but optional.

### HW0: the isolated H lane (`hw0_isolated_h_lane_cell.py`)

- **Reading (review 2):** 20–40-nat straight-segment dips between modes of one basin are what a curved valley gives.
  That fits K1b's failed straight slices, κ_e and hypothesis P, and it downgrades the CB3a fold evidence. If a real
  barrier number is ever needed, use a minimum-energy path (nudged elastic band or string method), not a straight
  segment.


- **Lane:** MS1's isolated component is C2c lane 36, one of 10 H lanes.
- **Energy terms against the other 9 H lanes (z-scores):** lnL −1.4; GMRF logzsol −3.3;
  χ² DECam i +4.3, VIS +2.7, Y −2.6; everything else |z| ≤ 1.3. A flag, not identity.
- **Fixed-b dips at its b:** 4.5–31.2 nats against the other H lanes' modes. Control (other
  vs other, 36 pairs): median 21.5, 90% 34.2, max 43.5. Pre-stated reading: **same basin**.
- **The control is the bigger finding.**
  - Ordinary H lanes' conditional modes at a common b are separated by 20–40-nat straight-
    segment dips. The fixed-b landscape is rugged everywhere, and each chain relaxes into
    its own conditional mode.
  - The fold check's 43-nat L/H branch barrier sits at the top of this distribution. So the
    dip test does not single out the L/H branch pair as special. Straight-segment dips
    measure accumulated non-concavity across 16k coordinates; they are not barriers chains
    must cross.
  - What stands: L/M/H chains do not exchange (MS1, A3b), so the configurations remain the
    benchmark. "Two residual branches" as a distinct object is weaker than presented.

### HW1 mild case (D = 6, 20 replicates): PASS (`hw1_known_answer_cell.py`)

- **Case run:** D = 6, A σ 0.25, B σ 0.5. Truth: frozen-region weights A 0.634 / B 0.366
  (ln ratio +0.551). A's occupancy is 0.54 at β 0.02 and 0.29 at β 0.1.
- **Results (20 replicates, 6.2 min):**

  | Anchor | Mean estimate | Replicate sd | Bootstrap sd | Calibration | 2σ coverage | Occupancy of A (truth) |
  |---|---|---|---|---|---|---|
  | β 0.02 | +0.544 | 0.119 | 0.104 | 1.15 | 0.90 | 0.5430 (0.5428) |
  | β 0.1 | +0.553 | 0.102 | 0.098 | 1.03 | 0.95 | 0.2887 (0.2871) |

  - The anchors agree within 2σ in 100% of replicates.
  - Entries into A: 3.6k–4.5k per run; membership ESS ≈ 13k.
- **Reading:** PASS. The hierarchy formula, frozen regions, restricted ladders, BAR and the
  chain bootstrap give calibrated, unbiased ratios.
- **Limit:** persistence was mild (A 0.29 at the colder anchor against 0.63 at β = 1, a
  factor of ~2), so the reviewer's "rare at the anchor" case is untested. A rare preset
  (higher D, narrower A) comes next.

### HW1 rare case v1: FAIL [diagnosis superseded by v4: start allocation was only part]

- **Setup:** D 10; truth ln ratio +2.027 (A 0.884); A's occupancy 0.43 at β 0.02 and **0.034
  at β 0.1** (rare).
- **Results:** coverage 0.80 / 0.80; calibration 1.20 / 1.31; bias ≈ +0.1–0.13; the colder
  anchor over-occupies A (0.0428 vs 0.0338); the anchors agree.
- **Causes:**
  - a 4-chain bootstrap underestimates the error;
  - anchor chains started half at A's centre kept that allocation (start allocation ≠
    equilibrium, inside the toy);
  - a residual ladder bias not yet localized.
- **v2:** prior-draw anchor starts, 12 restricted chains per ensemble, per-replicate
  anchor/ladder parts.
- **Lesson for the scene:** anchor ensembles must be equilibrated independently of their
  starts (reviewer correction 6), and error bars need enough independent chains per
  ensemble.

### HW1 v5: PASS (rare case, 40 replicates)

- **[observed]** Coverage 0.925 / 0.925, calibration 1.05 / 1.13, anchors agree 1.00 (by hypot; v6 pairs them), 0
  unresolved. Chunks median 2 (max 6). Anchor parts within 0.013 of the exact reference (its IS se ~0.006); ladder
  A − B within 0.01 of the implied truth.
- **Caveats (reviews):** gate 2' in v5 was a no-difference test (passes most easily early), the estimate reused the
  stopping data, and the trip count included half trips (min 18 reported; overstated). v6 fixes all three; v5 shows
  the estimator works once the ladders are equilibrated.
- **Toy region type (review 2):** nearest-centre regions with a wide sibling are close to the worst case (region A was
  97% B's tail at the hot anchor).

### HW1 v4 and the review's independent-draw check: no detectable estimator bias; the ladders were not equilibrated

- **Review check [observed]:** HW1's own `bar`/`estimate` on independent equilibrium draws (rejection from the
  tempered-component envelope) give +2.025 ± 0.010 / +2.021 ± 0.010 against +2.027 over 40 reps. The cold-anchor
  occupancy is 0.0420 ± 0.0004 (exact IS: 0.0414); v3's 0.0338 was wrong. The iid replicate sd is 0.06, against
  ~0.19 from MCMC.
- **v4 localize [observed]:** the anchors are consistent with the exact reference within uncertainty; so is child B. Child A is off by −0.25 ± 0.05 over the edges
  0.057 → 0.35, where B's tail against the cut drains out of A. The prior-start ladders keep excess spill; the
  centre-start ones match the exact share.
- **Consequence for the pipeline:** start agreement on ln L is not an equilibration test. The gate must compare the
  estimated quantity, and the ladders must be extended until it passes. Agreement still doesn't prove accuracy,
  which is why the toy checks coverage against the truth. v5 implements this; it is the last toy run.
- **FR1/FR1b [observed]:** the root (H vs {L, M}) is frozen with LDA. L vs M is separable at 0.0389 but agrees only
  0.89 at 0.0612. It is provisional; step 4's gate on restricted mixing is the deciding test, with no further
  cross-β subtests.

### HW1 v3: FAIL (coverage 0.80 / 0.85); a common −0.14 [localized by v4]

- **Observed:** both anchors give +1.88 / +1.89 against +2.027 (replicate sd ~0.19). The hot anchor matches its truth.
  Gate 2 is at the null level.
- **Hypothesis:** the cold anchor's "+0.20" is an artefact of the prior-IS anchor truth (ESS ~ a handful at β 0.1). The
  PT anchor and the hot anchor plus the restricted 0.02 → 0.1 segment agree with each other. So the −0.14 sits in the
  restricted ladders above β 0.1.
- **v4:** exact truths per rung (bounded-weight IS from the exactly tempered components) and a localize mode (BAR
  bias per edge and child, spill share per rung by start group, anchors against the exact occupancies).

### HW1 v2: FAIL [diagnosis superseded by v4: the cold-anchor 'bias' was a truth artefact; the real cause was the ladders]

- **v2 results:** coverage 0.70 / 0.75; calibration 1.38 / 1.54. The hot anchor is exact
  (bias −0.003); the cold anchor is biased +0.27 ± 0.06; the 0.02 → 0.1 ladder segment
  carries ~+0.23.
- **Cause:** at mid β the frozen region A holds A's own tempered component and B's tempered
  spill across the cut. Isolated fixed-β chains don't move between them, so each ensemble
  samples part of its region.
- **v3:** each child's restricted ensembles form one restricted PT ladder (swaps inside the
  region); the anchors come from an unrestricted PT ladder; gate 2 is reported
  (centre-start vs prior-start ladders); the bootstrap resamples whole ladders.
- **Design consequence:** each node's restricted integration needs an inner restricted
  ladder from its anchor to β = 1, and anchors are read from an equilibrated ladder (NRPT),
  never from isolated fixed-β chains.

### MS2: merge screen stage 1 (`ms2_merge_screen_cell.py`; discovery)

- **Rungs:** β 0.0148 / 0.0254 / 0.0389 / 0.0612; 16 lanes each; 400 sweeps; 28.6 GPU min.
- **L/M/H labels exchange at every rung, balanced both ways.** Entries per GPU hour (all
  label changes, an upper bound):

  | β | L↔M | L↔H | M↔H |
  |---|---|---|---|
  | 0.015 | ~620 | ~120 | ~55 |
  | 0.061 | ~50 | 10–15 | 6–10 |

- **No spectral gap ≥ 10 at any rung** (2.7–5.3); leading timescales 330–760 sweeps,
  comparable to the run.
- **First analysis flawed:** no burn-in (the starts are β = 1 states), and flicker counted.
  The reanalysis mode adds a 150-sweep burn-in, committed entries (held ≥ 5 sweeps), halves,
  and outcome by start group.
- **Reanalysis** (150 burn-in sweeps; committed entries held ≥ 5 sweeps):
  - **The first metastable split lies between β 0.025 and 0.039.** The MSM gap is 12.0 at
    0.0389 (timescales 1297 and 788, then 66); there is no gap at 0.015 or 0.025.
  - **The hot rungs have not equilibrated in 250 sweeps.** At 0.015, L 0.40 → 0.74 and H
    0.12 → 0.02 between the halves; at 0.025, the net flux runs into M. Anchor runs must be
    longer and start from each rung's own population.
  - **Committed rates (16 lanes):** L↔M ~200–260 per GPU h each way at 0.015, so an L–M
    anchor is feasible there (~0.5 h for 100 entries). **Correction (review 2):** at 0.0254 the committed rates are
    L→M 53 vs M→L 15 per GPU h, unbalanced (net flux into M); "~230 per GPU h at 0.025" was flicker-inclusive. With 16
    lanes, 100 entries into L at 0.025 is ~7 GPU h. Make 0.015 the main L|M anchor (L and M are one set there too), with
    0.025 second, or re-cost; count with the frozen labels (SC1(C)). Into H ~34 per GPU h at 0.015 (~3 h
    for 100, ~1 h with 64 lanes). H is the rare child at hot rungs, the HW1-rare case: HW1
    v2 must pass first.
  - **β = 1 labels are not hot-stable.** Lane 36 ends in L and A3b's H chain in M at every
    rung, while ordinary C2c H lanes stay partly H. Regions must be frozen per node from
    the kinetics.
- **PCCA mapping, a provisional tree** (discovery only; 16 lanes; the start allocation; hot
  rungs not equilibrated):

  | β | Sets |
  |---|---|
  | 0.015 | one basin (L, M, H together) |
  | 0.025 | {L + M}, and H separate |
  | 0.039 | L, M, H (gap 12) |
  | 0.061 | L, M; H disconnected |

  - So the root splits into H and {L, M} between 0.015 and 0.025, and {L, M} splits into L
    and M between 0.025 and 0.039.
  - **Anchors:** L/M at ~0.025 [re-cost: flicker-inclusive rate, see the correction above; 0.015 likely the main
    anchor], the first sibling ratio. H vs {L, M}
    at ~0.015, with H the rare child (~34 committed entries per GPU h with 16 lanes): after
    HW1 v2 passes, with more lanes.
  - **β = 1 labels are not kinetic sets.** A3b's H chain joins M from 0.039 up; lane 36
    ends in L and partly in disconnected components. Step 3 trains the frozen classifier on
    the kinetic sets (summaries + energy features from the kept states), validated on
    held-out lanes.

### MS1: the kinetic definer at β = 1 (`ms1_msm_recovery_cell.py`)

- **Data and method:** 88 trajectories (C2c 64 × 540 sweeps, A3b 24 × 890), with summaries
  + V as the 24 features. Per-sweep states were not kept, so no energy features.
  - The implementation is numpy + scipy only: TICA, k-means, strongly connected sets,
    reversible MLE, and PCCA by the inner-simplex algorithm. deeptime 0.4.5 crashed the
    kernel in the pinned python 3.10 / numpy 1.24.3 environment.
- **Reading:** PARTIAL by its pre-stated rule. Share, purity, distinctness and CK all
  passed; only the leading timescale's lag-flatness failed.
- **Configuration basins, recovered unsupervised:**

  | Population | Basin | Notes |
  |---|---|---|
  | L | P0 | 100% of frames, purity 1.00 |
  | M (A3b) and M′ (C2c) | P1, one basin | 100%, purity 1.00 |
  | H | C1, plus one lane alone in C2 | no transitions to L or M; C2 holds 7% of H frames |

  - Every chain keeps ≥ 90% of its frames in one basin.
  - CK deviation ≤ 0.004.
- **Rates:**
  - the L↔M implied timescale is ~30,000–46,000 sweeps, not flat in the lag (at lag 100, L
    and M disconnect). It is extrapolated from a handful of boundary transitions in
    540–890-sweep runs.
  - The rate is unreliable, but the decision (≫ T/100) is robust.
- **Sub-structure at β = 1:**
  - **Inside L and M: no sub-basins.** After the L↔M process the implied timescales fall
    smoothly (87, 74, 60, 53, 42 sweeps): the continuous within-basin slow modes (τ ≈ 100),
    with no second gap.
  - **M′ is not resolved as a separate basin** by the current features and trajectories,
    despite C2c's persistent ~15-nat likelihood deficit. Hidden metastability (e.g. visible
    only in residual texture) remains possible.
  - **Inside H: one candidate split.** A single H lane (540 frames) forms its own
    component, with zero transitions to the other H chains. It is either a real H
    sub-basin, possibly the fold check's second residual branch at H's b, or one lane that
    never revisited the others' region (G0b's lane-offset persistence in kinetic form).
    Step 0 checks it; the fixed-b diagnostic is the decisive one.
  - **The residual branches:** untestable without energy features.
- **What a single β cannot show:** the tree. Splits appear only when basins are followed
  across β.
- **Design lessons:**
  1. **The spectral gap is necessary.** The within-basin timescales (87 / 74 / 60) all exceed
     T/100 = 5 sweeps; the T/100 rule alone would have split them, while the gap (ratio
     341) kept two sets.
  2. **Decision rule for the merge screen (pre-state it there):** disconnected, or a
     timescale ≫ the run length → separate, with no flatness required. Flatness and CK are
     required only where the timescale is comparable to the run, i.e. at the anchors, where
     rates matter.
  3. **Keep per-sweep (or every few sweeps) states,** so the energy features can enter. The
     residual branches and M′ need them.

## Measurement plan (superseded in part by the milestone steps above)

- **One fixed-β screen serves everything:** crossings, MSM/TICA trajectories, the tree
  mapping across β, and the anchors.
  - `fixed_temperature_start` already accepts lanes at different pilot rungs, so no driver
    change is needed.
  - Summaries every sweep; states kept every ~5 sweeps for the energy features (afterwards).
  - **β grid:** dense through 0.015–0.06 (the collective front at 0.016–0.0185; H gone from
    the pilot above ~0.04), then sparser up to 1.
  - **Starts:** both benchmark branches and L/M′/H stored states, including the isolated H
    lane's state, so the H sub-split can be checked.
  - **Pre-stated:** MS1's decision rule (lesson 2), the spectral gap, and the per-node gates.
- **Full:** ~9 rungs, β ≈ 0.02–1 × 16 lanes (8 from each benchmark basin's stored states)
  = 144 lanes. ~10 s/sweep (from G2a's 44 lanes ≈ 3 s): ~1.7 h at 600 sweeps, ~2.8 h at
  1000. **Ask first** (cost rule).
- **Cheaper first stage = milestone step 2:** 4 rungs × 16 lanes × 400 sweeps, ~0.5 h,
  discovery only (anchor candidates, classifier training data).
- **Analysis:** CPU, numpy + scipy (MS1's implementation; deeptime crashed in the pinned
  environment).
- **Then:** restricted runs per node between anchors (a region-restriction option in the
  driver: lane density −inf outside the node; exact for the restricted target), and joint
  MBAR.
- **W1b v2 (barrier labels of stored states)** is optional: the MSM answers its ruggedness
  question kinetically once energy features are available. Its energy-feature code moves
  into the analysis cell.

## References (as given by the reviewer, cited from memory, not checked)

- Markov state models and PCCA+ (Deuflhard & Weber; Prinz et al., review); reversible MLE
  fixed point (Prinz et al. 2011), as implemented in MS1
- TICA (Pérez-Hernández et al.; Schwantes & Pande)
- deeptime (Python)
- Persistence and torpid mixing (Woodard, Schmidler & Huber)
- Per-mode evidences (MultiNest; Feroz & Hobson)

## Discovery probe: nested sampling on integrated photometry (user idea, 2026-10-15; reviewer + agent notes)

**Why (reviewer):**
- The ladder's blind spot is persistence: basins that are light at hot β get few descending
  chains.
- Nested sampling does not use temperature. It shrinks prior volume through likelihood
  contours, so it is less exposed to persistence than tempering. With finite live points it
  can still drop narrow modes (as dynesty's documentation notes): seeds only.
- In ~10–23 dimensions it is routine (it is how Prospector users treat SED degeneracies).
- R1 suggests the L/H split is already in the integrated SED: H's advantage sits in the
  binned (colour and total) information, 158 nats at 4×FWHM bins.
- Science bonus: if the integrated posterior is bimodal, the configurations are a property
  of the photometric degeneracy itself.

**Limits:**
- It finds only configurations that differ in SED parameters. The residual branches at
  equal b cannot appear; those still come from descent and quench.
- Its evidences belong to a different likelihood: seeds only, never weights.
- It may produce spurious AGN/host modes (more degenerate in integrated light). These are
  harmless: they relax away or get negligible weight.
- It qualifies under the rules: general, no branch inputs, discovery by the procedure (not
  multistart optimization).

**Sampler (user caveat: dynesty is only an example):**
- **dynesty**, with the JAX likelihood (the jitted 1×1 scene). It is the SED field's
  reference sampler (Prospector), and pure python, so there is no binary risk.
- **Environment check (user):** blackjax 1.2.5 has no nested sampler, and jaxns is not
  installed. A JAX nested sampler would need jaxns + TFP's JAX substrate or a newer
  BlackJAX against the pinned jax 0.4.30, the risk deeptime showed. Revisit only if the
  cell's timing line shows dynesty is slow.

**How to use the dynesty output (user and reviewer, 2026-10-15; supersedes the earlier "seeds"
note).**

**Correction:** NS1b shows that integrated light cannot *distinguish* the basins. It does not
show that integrated draws cannot *seed* them. Lifting is untested.

1. **Initialization: a candidate to replace MAP initialization, adopted only after a
   lift-and-settle comparison.**
   - **Draws:** allocate the K starts deliberately across the integrated posterior's main
     modes and sample by weight within each mode. The allocation need not match posterior
     proportions; this is initialization only.
   - **Lift each draw:**
     - shared parameters from the draw;
     - non-amplitude fields uniform at the draw's values, plus a scaled GMRF perturbation
       kept inside prior support (not an exact prior draw, which is fine for a start);
     - amplitudes (logmass, log_lagn_5500, …) from a bounded fit of the amplitude fields
       only, everything else fixed, through the full PSF-convolved, resampled likelihood.
       The amplitude map is a coordinate transformation, not an estimator.
   - **Settle:** a fixed initial budget per seed, tens of sweeps at fixed β. This is not
     equilibration; the slow timescales are ~100 sweeps.
   - **Rungs:** evaluate each settled seed's resolved ln L and put higher values on colder
     rungs (a heuristic). Hot rungs keep exact prior draws. Normal warmup follows.
   - **Validation, before it becomes the default** (bounded; against the current
     initialization at equal cost): the time for V and the slow summaries to settle; which
     resolved basins the starts reach (kinetic labels); the total warmup cost.
2. **Metric: an offline check, then a warmup heuristic if it passes.**
   - Take the samples within each integrated mode, mapped into the sampler's coordinates
     and restricted to the subspace the integrated fit represents (shared parameters + field
     levels).
   - Compare them with the held-out resolved within-chain covariance and local curvature,
     not variance alone. A one-zone posterior can be broad where the spatial data constrain
     the resolved posterior tightly.
   - If informative, use it as a warmup-only shrinkage target,
     Σ = (n Σ_warmup + n₀ Σ_int)/(n + n₀), with n₀ small so its influence fades.
   - Metrics stay fixed in production; no per-mode metric switching without a valid
     transition construction.
   - Expectation: it may improve mixing in the represented block, with little reason to
     expect a change along v1/v3, which lie outside the block (CB1).
3. **Discovery features (optional candidates):**
   - integrated degeneracy axes as extra features for TICA, the basin definer and the region
     classifier;
   - only kept if they improve held-out kinetic separation or stability. If they are linear
     combinations of summaries already supplied, they add nothing.
   - The residual-sensitive features and the independent fixed-b diagnostic stay:
     integration discards spatial information that no integrated axis can recover.
4. **Science:**
   - NS1b: the tested configurations fit similarly in integrated light under the tested
     aperture, masks and noise model. That supports the importance of spatial information,
     but does not isolate spatial colour structure as the sole cause: the spatial priors and
     the one-zone restriction also differ.
   - Once resolved weights exist, compare matched observable predictions and derived
     quantities, integrated against resolved.
   - The integrated one-zone mass is higher than the resolved one (11.0–11.5 against
     10.1–10.7), the reverse of the usual outshining expectation, plausibly AGN light mixed
     into a young, dusty one-zone population. For publication: a galaxy-matched aperture
     (DECam's S/N of 11–17 is mostly sky) and a two-zone (core + host) variant.
   - Model review: tage piles at its 0.05 Gyr floor in every configuration, and the common
     integrated g/VIS shortfall. A binned SFH is a candidate investigation, not an
     established fix.
5. **Not used for:**
   - resolved weights (a different likelihood);
   - one seed per basin;
   - the ladder's reference distribution: deferred to the structured-reference line (V2),
     with a coverage check first.
6. **Order (none of this delays the sibling-weight milestone):**
   1. the offline metric check (CPU);
   2. integrated axes as candidate classifier features, tested when the merge-screen data
      arrive;
   3. one bounded lift-and-settle comparison (GPU; cost estimate first; ask first);
   4. seeding becomes the production default only if step 3 passes;
   5. the science comparison after the first weights.

**Cheap test (proposed) [superseded: NS1/NS1b ran; integrated light cannot distinguish the configurations; seeding untested; see "How to use the dynesty output"]:**
- **NS1:**
  - integrated photometry (each band's total flux and noise over the footprint);
  - a one-zone model on a 1×1 scene with the same SpectralModel, emulator and 1-D priors
    (spatial priors drop out or reduce to the one-pixel form); optionally 3 radial annuli
    (~23 parameters);
  - nested sampling; cluster the posterior samples;
  - compare the modes with the known configurations' galaxy-wide levels (logzsol: L −1.71,
    H −0.12 / −0.06 dex; dust1, dust4, tage, AGN fraction).
- **Lift and relax (GPU, later):**
  - each mode → a resolved start: shared parameters and field levels from the mode,
    per-pixel amplitudes from each pixel's flux under that SED (the amplitude map does this
    naturally);
  - then quench and relax at β = 1. Do H-like seeds land in the resolved H basin?
- **NS1 result (2026-10-15):** the integrated posterior is bimodal. The two main modes are
  dust1 ≈ 0.8 with tau ≈ 2.2 (weight 0.51) and dust1 ≈ 3 with tau ≈ 9.4 at its bound
  (0.41); tage piles at its 0.05 Gyr floor; logzsol is −0.75 to −0.21. The pre-stated L/H
  comparison is discarded as flawed:
  - the L/H levels were unweighted pixel means;
  - 8–13% of every band is masked while the one-zone model predicts the whole footprint;
  - mixture components fitted bound pile-ups.

- **NS1b result (2026-10-15): the configurations are indistinguishable in integrated light.**
  - The stored L/M/M′/H states have integrated χ² medians of 8.5–12.7 over 8 bands, with
    overlapping ranges and the same residual pattern; their total L_AGN is identical.
  - They differ along a dust1 ↔ metallicity ↔ SFH/mass degeneracy (dust1: L ≈ 0.05, M ≈ 5,
    H ≈ 6.5; mass-weighted logzsol −1.71 / −1.65 / −0.1) that leaves the integrated SED
    unchanged.
  - NS1's modes lie along the same degeneracy family but in the one-zone model, not at the
    configurations.
  - **Integrated light cannot distinguish these basins.** Whether lifted integrated draws
    can seed them is untested (correction above): the lift-and-settle comparison decides.
  - The mask bias was small (0.5–4.8% of model flux per band).
  - Flagged for the user as science or model questions: tage at its 0.05 Gyr floor in every
    configuration; a common integrated g/VIS shortfall.
- **Cell:** `ns1_integrated_nested_cell.py` (uses `notebook_setup_cell.py`).
  - The first attempt failed on a footprint assertion: DECam covers 6.856″ (26 × 0.2637″)
    against the model's 6.40″ (64 × 0.1″), because the resolved fit uses partial overlap.
  - It now sums each band over the model footprint with area-overlap weights per observed
    pixel (F = Σ f d, σ² = Σ f² σ_i²), and reports the coverage and the flux outside the
    footprint.
  - A 2% error floor applies to the integrated fluxes, and the cell falls back to the exact
    model if the emulator refuses the 1×1 layout.
