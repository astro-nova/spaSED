# V0: stabilized variational reference for NRPT (design, revision 2)

Step V0 of `new_plan.md`.
- **Draft 1:** 2026-10-07.
- **Revision 2:** 2026-10-07, after Astra's review (summary at the end).

No driver code is written until the offline Λ_var screen (V0b) and this
revision's review are done.

## Why

- **The TNG galaxy's ladder is too long for the budget.** The prior path has
  Λ ≈ 51; even with perfect local mixing, 0 tours in 6 h at any replica
  count (`new_plan.md`, L2).
- **Λ is a property of the path, not of the local kernel.** Only a
  reference closer to the posterior shortens it.
- **The AGN host has the same lever** (Λ ≈ 24), alongside its local
  bottleneck (A1).

## Construction

**One joined ladder with one shared target slot** (Surjanovic et al. 2022,
Eq. 5):

```
prior end ── fixed leg (β: 0 → 1) ── target ── variational leg (β: 1 → 0) ── q end
```

- The ordinary global even/odd (DEO) swap schedule runs through the
  junction.
- Each end is refreshed with exact draws from its own reference.

**Density contract (revised).** Every replica stores three log densities in
θ:
- log r: the sampleable reference of the fixed leg. This is the prior, or
  the prior minus spatial-prior terms that block exact draws
  (`_scene_reference`). Omitted terms stay in the annealed potential.
- log q: the fitted reference.
- log π̃ = log p + log L: the unnormalised posterior.

Each slot s has coefficients (a_s, b_s):

  log f_s = (1 − a_s − b_s) · log r + a_s · log q + b_s · log π̃

| slot | a | b |
|---|---|---|
| fixed leg | 0 | β |
| target | 0 | 1 |
| variational leg | 1 − β | β |

- The fixed leg reproduces the current path r^(1−β) π̃^β, including the
  omitted-prior case.
- **Swaps:** log f_s(x_t) + log f_t(x_s) − log f_s(x_s) − log f_t(x_t),
  from the stored triples. Constant offsets in any of the three cancel.

**Coordinates.**
- q is defined in the frozen β = 1 band's coordinates u. The chain is
  θ → bijection → amplitude map → coarse correction / mass_chol → u.
- A globally invertible map with frozen coefficients is valid; the
  coefficients affect approximation quality, not correctness.
- With J(u) = log|det Dθ(u)|, taken from the transform itself (not as
  `log_ref − log_prior_phys`, which is wrong when r omits prior terms):
  - log q_θ(θ(u)) = log q_u(u) − J(u);
  - variational-leg density in u: (1 − β) log q_u(u) +
    β [log π̃(θ(u)) + J(u)].
- The coordinate definition is frozen before fitting. If it changes in
  warmup, every fitting state is remapped.

## The reference family

**First implementation:** a Gaussian in u with a **strongly shrunk
diagonal**.
- **Mean:** shrunk toward 0.
- **Variances:** shrunk toward 1 (N(0, I) is the GN-based starting
  approximation; not an established posterior approximation, nor an
  automatically safe fallback), with shrinkage strengths shared within
  parameter groups.
- **Low rank must earn its place.** With n ≈ 300 draws in d ≈ 24k
  dimensions, the sample covariance's nonzero eigenvalues average about
  d/(n − 1) ≈ 80 even for N(0, I) data. Leading principal components can be
  pure noise.
  - Rank 0 is always a candidate.
  - Directions are estimated on training blocks and kept only if their
    excess variance reproduces on independent temporal blocks (preferably
    another run as well).
  - Geometry-based candidate directions are preferred (preconditioner and
    metric directions).
  - The full covariance must stay positive definite.
- **Score control variates** (review 2026-10-08) are allowed for the
  mean: μ̂ = ū + C·mean(∇ log π_u), with C fitted on separate blocks and
  validated by held-out log q. Variances stay moment-matched: the metric
  estimator √(Var u / Var g) equals √(Σᵢᵢ/(Σ⁻¹)ᵢᵢ), which is too narrow
  under correlation (0.44 instead of 1 at ρ = 0.9). See step D1 in
  `new_plan.md`.
- **Selection:** rank and shrinkage are chosen on held-out temporal blocks.
- **ESS:** used to quantify uncertainty and set the regularization, never
  as per-state weights. States are weighted by ordinary occupation.
- **A multivariate t is not the default.** A single t introduces a common
  random scale across all 24k coordinates (radial mismatch), and its scale
  matrix is not its covariance (Cov = νS/(ν − 2)). It remains a measured
  alternative only.

**Not chosen:** a mixture reference on a single path (its prior-like
states still climb the whole likelihood; Λ unpredictable).

## Fitting (warmup only; frozen for production)

1. Warmup rounds on the fixed leg, as now.
2. **First fit:** from settled β = 1 blocks (kept states), with the rule
   above.
3. **Build the variational leg:** an initial ladder from reweighted q
   draws, as the first-ladder rule does now. Respace each leg to equal
   rejection within the leg.
4. **Refit after later rounds:**
   - Use settled target blocks retained across rounds, with **damped
     updates** of the first and second moments.
   - Validate against earlier blocks and, where available, independent
     runs.
   - States arriving through q are legitimate at stationarity. The risk is
     finite-run confinement while the prior leg communicates little.
   - Never rebalance regions or arrival origins by hand; that would invent
     posterior weights.
5. **On a failed validation,** keep the **last validated reference**, not
   N(0, I).
6. **Delay any prior-leg sparsification** until its communication has been
   measured during fitting.
7. **Frozen for production:** q's parameters, the coordinates, both
   ladders, the kernels' tuning.

## Allocation and the compute budget (corrected)

**Restart rates add per leg.** Under efficient local exploration, fresh
target arrivals ("restarts") come at

  τ_target = τ_fixed + τ_var,  τ_ℓ = [2 + 2 Σ_{e ∈ ℓ} r_e / (1 − r_e)]⁻¹ →
  [2 + 2Λ_ℓ]⁻¹

(Surjanovic et al., Theorem 3.6). **The other leg's barrier does not enter
a leg's rate per sweep.**
- Draft 1 wrongly argued from the full-path barrier and a "reflecting
  wall".
- The budget simulation itself agrees with the additive rate. TNG at
  Λ_var = 5 gives 0.052 arrivals per sweep from q with no prior leg
  (966 / 18,413) and also with a full prior leg (56 / 1067).
- **The prior leg's cost is elapsed time:** its replicas lengthen every
  sweep. Sparsifying it raises q arrivals per hour and lowers prior
  arrivals.

**Allocation rule:**
- Use **measured** finite-edge rejections and sweep costs; r ≈ Λ/N is
  unreliable for sparse edges.
- Choose the prior leg to maximize the **probability** of reaching the
  prior-arrival benchmark within budget, not the expectation.
- **Benchmark: 30 prior arrivals per run, explicitly provisional.** It is a
  budget target, not a coverage certificate. Missing a region with
  per-opportunity probability p* < 0.1 at δ = 0.05 would need ≥ 29
  independent opportunities. Neither the independence nor p* is
  established.
- Physical decorrelation is counted as well.
- **If no allocation gives useful prior communication,** exploration is
  reported as unresolved. The benchmark is not lowered.

**Counting:**
- A target arrival is the first visit to the target since an endpoint
  refresh, counted per endpoint, with eligibility cleared on arrival (as in
  `v0_budget_cell.py`).
- Full end-to-end tours are recorded separately.

## Budget results (2026-10-07, `v0_budget_cell.py`)

**Setup:** ideal swaps, 6 h of production, median of 8 seeds. Variational
leg at rejection 0.4; prior-leg rejection from r = Λ/N (unreliable at
0.7–0.85; to be redone with measured rejections). Columns are arrivals at
the target from q / from the prior.

| Λ_var | prior leg | TNG N | TNG arrivals | AGN N | AGN arrivals |
|---|---|---|---|---|---|
| — | prior only (now) | 170 | 0 / 0 | 80 | — / 46 |
| 5 | none | 13 | 966 / — | 13 | 1330 / — |
| 5 | rejection 0.3 | 182 | 56 / 0 | 92 | 185 / 38 |
| 5 | rejection 0.5 | 114 | 84 / 0 | 60 | 280 / 47 |
| 5 | rejection 0.7 | 85 | 118 / 0 | 47 | 367 / 40 |
| 10 | none | 26 | 246 / — | 26 | 341 / — |
| 10 | rejection 0.5 | 127 | 40 / 0 | 73 | 124 / 41 |
| 20 | none | 51 | 62 / — | 51 | 86 / — |
| 20 | rejection 0.5 | 152 | 13 / 0 | 98 | 42 / 26 |

**Reading:**
- **AGN host:** a prior leg at rejection ~0.5 keeps prior arrivals at
  about the prior-only level (~41–47, above the provisional 30), and q adds
  42–280 arrivals.
- **TNG galaxy:** the prior leg reaches 0 arrivals in 6 h at any
  allocation. By the rule above, exploration on the TNG galaxy would be
  reported as unresolved, unless the insurance leg itself becomes shorter
  (question 7).
- **Λ_var decides how much the fitted leg helps:** from 5 to 20, q
  arrivals fall 10–15×.

## Success criteria (separate)

**Sampling efficiency:**
- q arrivals per hour.
- β = 1 bulk ESS per hour for the reported summaries.
- R-hat across two independent runs.

**Exploration:**
- Prior arrivals: the probability of reaching the provisional 30 within
  budget, plus the physical change per arrival (`pt_report` excursions).
- The fixed leg's memory and passage profile.
- Agreement of cold distributions across production blocks and runs.
- **Arrival-origin comparison, softened.** Origin-conditioned first
  arrivals are selected by transport and acceptance, so a difference on
  arrival proves nothing.
  - Only differences that **persist after subsequent target evolution**
    indicate unresolved relaxation or exploration.
  - Missing reference mass is one possible explanation among several.

**Kept:** fast q arrivals do not show global coverage.

## V0b: offline Λ_var screen (before any driver code)

**Bidirectional reweighting** (`v0b_lambda_screen_cell.py`, GPU). With
W(u) = log π̃_u(u) − log q_u(u), where π̃_u includes J:

  Λ_var = ∫₀¹ ½ E_{π_β ⊗ π_β} |W(U) − W(U′)| dβ

**Steps:**
1. Fit candidates on early temporal blocks of the kept β = 1 states:
   N(0, I), and shrunk diagonals at several strengths. Select on held-out
   blocks by mean log q_u.
2. Draw fresh q samples and evaluate W.
3. Estimate the integrand at a β grid from two directions:
   - weight the q draws by exp(βW);
   - weight the held-out posterior states by exp(−(1 − β)W).
4. Report the pairwise integrand and the ESS of each pool. Integrate only
   where the ESS supports it.

**Reading:**
- Weight collapse makes the estimate **inconclusive**, even if Λ comes out
  small.
- Both pools can miss the same region, so this is a cross-check, not a
  guarantee.
- If reweighting fails, run short bridge-temperature pilots with the
  existing kernels, started from both directions.

**V0b result, AGN host (2026-10-07; the TNG galaxy not yet run): inconclusive, as feared.**
- **The β = 1 states are far from N(0, I) in band-1 u:** mean |u| 1.57,
  mean variance 7.1. The GN-based start is poor on this image. The held-out
  log q of a shrunk diagonal (n0 = 10) is higher by about 9.2e4 nats than
  N(0, I)'s, and by 1.8e4 than N(0, 2²I)'s.
- **The weights collapse:**
  - **Fitted diagonal:** sd(W) is 1425 under q and 246 under the
    posterior. The q pool keeps ESS ≥ 20 only up to β = 0.003, and the
    posterior pool has ESS ≈ 2 below β = 1.
  - **N(0, I) and the broad N(0, k²I):** the posterior pool collapses
    completely (sd(W) 3,000–13,500 under the posterior).
- **Endpoint integrands only:** for the fitted diagonal, λ(0) = 735 (under
  q) and λ(1) = 137 (under the posterior). They do not determine Λ. The
  prior path likewise has an enormous λ near β = 0, yet Λ = 23.6.
- **Next, the plan's fallback:** bridge pilots with the existing kernels,
  run as V0c below.

## V0c: the variational leg alone (bridge pilot with the existing driver)

**The construction needs no driver changes.**
- With R = log q − log p in the existing omitted-prior mechanism, the
  fixed-leg path r^(1−β) π̃^β becomes the q-leg path q^(1−β) π̃^β:
  - reference log p + R = log q;
  - V = log L − R = log p + log L − log q.
- **The option:** `run_replica_exchange(..., preconditioners=[β = 1 band],
  reference={"gaussian_u": (mu, var)})` (revision 2026-10-07c,
  experimental).
  - q draws are exact: u ~ N(μ, var), then θ = θ(u).
  - log q_θ includes the band's Jacobian through
    R = −½ Σ (u − μ)²/var − log_prior_u(u), constants dropped.
- **The adaptive warmup measures this path's Λ directly**, in a bounded run
  (60 min, `v0c_qleg_pilot_cell.py`).
- **Sanity check:** the run's β = 1 summaries against the plain-swap
  pilot's.
- **This is not the stabilized design** (no prior leg). It measures Λ_var
  only.
- **Gate:**
  - Λ_var clearly below the prior path's (TNG 50.7, AGN 23.6) on both
    images → V1 (the joined two-leg driver).
  - Comparable → stop #26.

## Implementation plan (after V0b/V0c and review)

1. **Driver:**
   - per-slot (a, b) and stored (log r, log q, log π̃) per replica;
   - the general swap ratio and two endpoint refreshes;
   - independence proposals per leg;
   - per-endpoint arrival counting and tours;
   - per-leg respacing;
   - q in checkpoints (exact resume).

   The kernels take (a, b); the variational leg uses the β = 1 band.
2. **Reference module:** the shrunk-diagonal Gaussian (and optional
   validated low rank) in u; fitting with held-out selection and damped
   refits; the last-validated fallback.
3. **Scene wrapper:** J(u) from the transform; log r through
   `_scene_reference`; log q in θ.
4. **Tests (toy targets):**
   - a bimodal target with q fitted to one mode: region probabilities stay
     correct;
   - a Gaussian target with an exact q: Λ_var ≈ 0;
   - the omitted-prior reference case;
   - the swap ratio across the junction;
   - exact resume;
   - per-end arrival counting.
5. **V1 prototype:** TNG galaxy, then the AGN host.

## Open questions (revision 2)

7. **The TNG insurance leg.** The prior leg cannot deliver arrivals within
   the budget at any allocation. Options:
   - (a) keep it as a route with no expected arrivals, and report
     exploration as unresolved;
   - (b) replace or extend it with a broader **fixed** reference, never
     refitted: an inflated GN Gaussian in u. Its Λ may be far below 51, but
     it insures only within its own support;
   - (c) chain three references: r, a broad fixed one, q.

   Which of these, if any, can count toward the exploration criteria?
8. **The V0b grid and thresholds:** the β grid, the minimum ESS per pool
   for an integrand point, and how many held-out blocks are needed.

## Astra's review of draft 1 (2026-10-07), adopted

- **Coordinates:** the β = 1 band's u is valid. J comes from the
  transform. The density contract (log r, log q, log π̃) preserves the
  omitted-prior reference case.
- **Covariance:** start from a strongly shrunk diagonal; low rank only if
  it reproduces on independent blocks. ESS for regularization, not as
  weights. Gaussian first; t only as a measured alternative.
- **Target slot:** one shared slot; DEO through the junction; first
  arrival since a refresh; tours separately.
- **Allocation:** restart rates add per leg, and the cost is elapsed time.
  Use measured rejections and costs; 30 prior arrivals as a provisional
  benchmark, met with high probability; otherwise unresolved.
- **Refitting:** damped, over retained settled blocks, validated; keep the
  last validated reference; delay sparsification.
- **Arrival-origin test:** softened.
- **Λ_var:** the bidirectional reweighting screen before any driver code.
