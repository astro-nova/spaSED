# Standalone waste-free SMC with adaptive HMC

Revision 3, 2026-11-17. **CPU implementation written 2026-11-17 (not yet run):** `spased/dev/smc_mutation.py`,
`tests/dev/test_smc_standalone.py`. Details resolved from the authors' code (`hsmc`): momentum ~ N(0, C⁻¹) with
C = diag(weighted particle covariance); median regression |dE| ~ b ε² without intercept and
ε\* = max(regression value, largest pilot ε with |dE| < |log 0.9|); L_max ± 5 when the selected mass at L_max is
above 0.1 / below 0.05; their `ESStarget` is ESS/N of the incremental weights (0.99 in their runs). **The default is a pure published baseline** (user, 2026-11-17: stay as close as possible
to published methods; the paper does not set out to show that a new sampler is the most efficient). The framework
has switches for our extensions (structured metric, collective slices), so later tests on the new pipeline can turn
them on. They are off by default and never part of a baseline result. Documentation only: this revision authorizes
no implementation and no run.

Goal: one scene sampler that uses only pipeline stages 1–3 and the shared target. No replica-exchange driver, no
ladder warmup, no borrowed ladder settings. The scientific target and the CLAUDE.md design rules are preserved.

## 1. The baseline: published components only

| Part | Published source | What we use |
|---|---|---|
| Population | Dau & Chopin (2022), waste-free SMC, Algorithm 2 | M seeds by multinomial selection; P retained states per chain **including the seed** (P − 1 sweeps); equal weights after each move |
| Chain length | Dau & Chopin §4.4 | set P to an initial value, double it until P > κ τ, with τ = v∞ / (2 Var) estimated from the current stage's M chains; φ = log G_t (= Δβ V, so V gives the same correlations) |
| Variance and τ estimator | Dau & Chopin §4.3 | M-chain autocovariances with Geyer's initial monotone sequence estimator (valid for reversible kernels; the baseline kernel is reversible, see below) |
| Temperatures | adaptive tempering (Jasra et al. 2011, as in the `particles` library) | next β solves ESS of the incremental weights = α N. Every step resamples, so incoming weights are equal and CESS (Zhou, Johansen & Aston 2016) gives the same β |
| Mutation kernel | HMC with Buchholz, Chopin & Jacob (2021) PR tuning, Algorithm 6 | momentum ~ N(0, M_t); ε ~ U[0, ε\*], L ~ U{1, …, L_max} per particle in a discarded pilot step; ε\* from a median regression of \|ΔE\| on ε² at \|ΔE\| = \|log 0.9\|; score = ‖proposal − start‖²_M / L × min(1, e^{ΔE}) (proposed, not accepted, jump); next (ε, L) drawn by categorical resampling ∝ score, no jitter; L_max adjusted by ±5 when draws pile up at the bounds |
| Mass matrix | Buchholz et al. Eq. 4 | diagonal: inverse mass = weighted particle variance per coordinate (the paper's notation is ambiguous; this is the usual reading, to be checked against the authors' code before implementation) |
| Initial population | exact draws from the prior reference q (β = 0) | `draw_exact_prior`; N₀ = M P₀ as in Algorithm 2 |

**Why the baseline kernel is reversible.** HMC with fresh momentum and a Metropolis correction is reversible
with respect to π_β in position space. Drawing (ε, L) independently of the current state gives a mixture of
reversible kernels, which is again reversible. So D&C's default Geyer estimator and their P rule apply as
published. This is the reason the slices are not in the baseline (§4).

**Integration choices the papers don't spell out:**
- (ε, L) are drawn per chain **per sweep** from the frozen stage distribution, i.e. a fixed mixture kernel within the
  stage. Buchholz et al. use standard SMC rather than waste-free chains.
- The batched GPU kernel needs per-chain L, by masked execution or by grouping equal L. It must not share one L
  across a batch. RNG keys follow chain/sweep IDs.
- The pilot trajectories are discarded; the retained chains restart from the selected seeds.
- The mass matrix is estimated from the **weighted population before selection**, which has no duplicate seeds.

Both choices are recorded in the run manifest and described in the paper.

## 2. Target and coordinates

Tempered target π_β(θ) ∝ q(θ) exp(β V(θ)) with the exact prior reference (q = full prior). The initializer and the
target must use the same q. A model whose prior isn't exactly sampleable is refused with an explicit reason; no
silent fallback.

**Fixed reparameterization (disclosed, not a sampler component):** HMC runs in the coordinates z of a preconditioner
band (amplitude map, Gauss–Newton blocks, shared block, coarse correction), built once at the stage-3 reference.
For θ = T(z):

    log π_β(z) = log q(T(z)) + β V(T(z)) + log |det J_T(z)| + const    (the Jacobian is not tempered)

The band nearest the current β in ln β is used, with the end bands outside their range. Switching bands remaps
physical states; physical SMC weights don't change. The Buchholz diagonal mass is estimated in the band's
coordinates, on top of the band. Band temperatures (now 1, 0.1, 0.01, 0.001) are the user's decision; a single
band is a valid setting.

Shared code: `_cached_scene_target` (target), `build_tempered_preconditioners` (bands), `_metric_maps`,
`draw_exact_prior`, and the reweighting / temperature / ancestry / checkpoint code of `spased/dev/jax_smc2.py`.
New: `spased/dev/smc_mutation.py` with an HMC kernel that returns per-chain proposals, energy errors and acceptance
probabilities (needed for the PR score; the existing kernel returns only accepted end states after slice moves).

## 3. One tempering stage (baseline)

1. **Temperature and selection:** next β from the ESS rule; incremental weights exp(Δβ V); M seeds by multinomial
   selection. Store the pending evidence increment and the parents.
2. **Mass matrix:** weighted per-coordinate variance of the pre-selection population in the band's coordinates.
   Record the variance range. A non-finite or zero variance in a coordinate is an explicit failure, not a silent
   fallback.
3. **PR calibration (Algorithm 6):** one discarded HMC step per seed with its own (ε, L) draw; median regression
   for ε\*; scores; categorical (ε, L) distribution for the stage; L_max update. If every score is zero or the
   regression is non-finite, the stage is recorded as an incomplete calibration and the run stops for inspection.
   No arbitrary winner is picked.
4. **Retained chains:** the frozen kernel in extendable blocks; D&C doubling of P until P > κ τ (τ estimated on V
   from the current stage's chains). An undefined or non-finite τ, or a budget stop, leaves the stage incomplete.
   A shorter population is never accepted as complete.
5. **Commit** the M × P population, log Z increment and records exactly once.

This is adaptive SMC: each kernel is π_β-invariant given its settings, but the settings are learned from the same
particles. The justification is asymptotic (Beskos, Jasra, Kantas & Thiery 2016, under their assumptions), not
finite-population exactness. Tests cover the whole adaptive sampler.

## 3b. Observed limitation of the baseline P rule (toy, 2026-11-17; history)

On the nbs/09 toy the D&C rule on φ = V stopped at P = 10 at β = 1 while the galaxy-wide quantities had τ ≥ 7–9
(P/τ ≈ 1.2): V is flat along the age–dust–metallicity degeneracy, so it decorrelates long before the position
along the ridge does. The final population was underdispersed there (16–84% widths 0.8–0.9 × NRPT's). Options for
the user: (1) the D&C criterion with φ over every coordinate plus V, P > κ max τ_φ (declared extension of the
published rule; automatic; recommended); (2) Buchholz et al. Algorithm 3 (published, replaces the D&C rule;
heuristic thresholds); (3) slices; (4) larger M (fewer lost families, no better mixing). **Decision (user,
2026-11-17): test the slices extension** (`slices=True`, Tukey–Hanning τ), which helped collective directions in the
earlier NUTS and NRPT tests; option (1) judged too complicated for now. The P rule still monitors V only, so the
mixing check ([S4] of the SMC-S cell) decides whether the slices are enough.
**Result:** the slices run did not test slices: the Tukey–Hanning bandwidth ⌊√P⌋ caps τ at ~1.5 at P = 10, so P
never grew (history). Slice patterns (radial hats around the logmass-weighted centre, 3 rings) are a modelling
assumption that is hard to justify generally (user, 2026-11-17); slices are parked behind their switch.
**Decision (user, 2026-11-17): options 1 + 2, with regions.** Implemented (`ALGORITHM_VERSION` 2026-11-17b):
- `chain_length_monitor`: `"V"` (D&C as published), `"V+collective"` (plus every galaxy-wide coordinate: the shared
  values and each spatial parameter's grid mean, `collective_directions(model)`), `"V+collective+regions"` (plus the
  regional summaries of `summary_matrix`: shared values and core / mid / outer means). P > κ max τ over the set;
  a function constant over the population is skipped; a non-finite τ other than V's does not limit P. Monitoring
  more functions can only lengthen chains, never bias them, so the annulus definition costs time at worst.
- `metric="collective"`: Buchholz's diagonal plus a low-rank correction on the galaxy-wide subspace: the model's
  collective directions mapped to the band's coordinates by Jacobian-vector products at the population's weighted
  mean, shape and scale from the weighted population covariance on that k-dimensional subspace (k = 5 on the toy).
  The integrated fit's shape was tested as the source and does not transfer (history); the population supplies it.
- Toy run: `VARIANT = "collective"` in the SMC-S cell (clean run, own checkpoint).
- **Independence proposals from the exact prior** (`independence`: `"off"` / `"always"` / `"until_zero"`; written
  2026-11-17 after the collective run's near-prior stages needed P 320–640, limited by the grid mean of dust2). Each
  sweep: independence MH from q (acceptance min(1, e^{β(V′−V)})) before or after HMC with probability ½ each,
  independent of the state, so the sweep kernel (IH + HI)/2 stays reversible and Geyer's estimator applies.
  `"until_zero"` switches it off after a stage with no accepted proposal (a rule without a tunable number, the
  user's choice). Old checkpoints still resume (`SMCSettings.matches`: missing keys match their defaults).
  Cost on a scene: one exact prior draw (~5 ms per state on the AGN host) and one V evaluation per chain per sweep.
  Toy variant: `VARIANT = "collective_indep"`.
- **Collective run result (stages 1–12, stopped 2026-11-17):** the dust2 level (grid mean or core / mid / outer
  mean) limited P at every stage with τ 30–45 from β 1e-6 to 1.8e-3 (P 160–640, ~5 min per stage; projected 3–4 h
  for the toy). Trajectories were not short (ε L ≈ 2–4 population sds); the collective metric stretched one
  direction ~70× in variance. Check: the galaxy-wide directions mapped into the sampler's coordinates bend from
  particle to particle (|cos| to the direction at the mean: dust2 / logmass median 0.93–0.94, shared 0.82–0.87,
  logzsol 10th percentile 0.49), which with that anisotropy plausibly limits HMC; not proven the main cause.
- **Collective slices** (`collective_slices`, `collective_slice_max_steps` 8): per stage, the principal axes of the
  weighted population's covariance of the collective coordinates, as physical displacements D^T pinv(A D^T) v,
  scaled by the population sd along each axis (slice width 1 in those units: run-derived); Neal's stepping-out and
  shrinkage in physical coordinates (straight lines there), all axes per sweep in random order; HMC, slices and
  independence in a uniformly random order per sweep (state-independent: the kernel is the average over orders of
  reversible compositions, hence reversible; Geyer applies). Directions from the model and the run, no geometric
  pattern. Toy variant: `VARIANT = "collective_cslices"`.
- **Reflective HMC in physical θ** (`coordinates="physical_reflective"`, 2026-11-17): the energy limit comes from the
  sampler's coordinate transform (sd(U) 59.3 vs 15.0 in physical θ at β 0.014; couplings 0.5–0.7 vs ≤ 0.06; combined transform, not the sigmoids alone; sampled population only; a small sd(U) does not establish easy geometry). HMC
  in z = (θ − c)/σ with Buchholz's diagonal σ from the weighted population (c its mean), density log q(θ) + βV(θ)
  with no Jacobian terms, exact elastic reflections at the prior box (the move box, 10⁻⁶ of each range inside the
  bounds; Neal 2011 §5.1). The walls are axis-aligned in z, so each drift folds per coordinate in closed form
  (`reflect_drift`): volume-preserving, reversible, energy-preserving. Restricted to the diagonal metric (oblique
  walls otherwise); collective slices and independence proposals combine with it. Drops the amplitude map
  (logmass in plain log units): to be re-examined on the AGN host, where the amplitude map mattered.

## 4. Extensions behind switches (off by default)

| Switch | Default (baseline) | Extension | Requirements when on |
|---|---|---|---|
| `metric` | `"diagonal"` (Buchholz Eq. 4) | `"structured"`: `_fit_metric` diagonal + low rank from positions and gradients | its numbers (rank, cutoff, stretch, shrinkage) confirmed by the user; duplicate-seed and conditioning checks with a defined fallback to the diagonal |
| `slices` | `False` | collective slice sweep after each HMC transition | the sweep stays π_β-invariant (πH = π, πS = π ⇒ π(HS) = π), but the composition is **nonreversible**, so the variance / τ estimator must be switched to a spectral (Tukey–Hanning) estimator with a published bandwidth rule (Flegal & Jones 2010); its calibration validated before it controls P; slice settings confirmed by the user |
| `variance` | `"geyer_ims"` | `"tukey_hanning"` | required with `slices=True`; refused otherwise unless explicitly requested |
| `pretuning` | `"buchholz_pr"` | `"fixed"` (given ε, L) | for tests only |
| `chain_length` | `"dau_chopin"` | a fixed P | for tests and reference-implementation comparisons |
| `seed_selection` | `"multinomial"` (D&C Algorithm 2) | `"systematic"` | unbiased; between-chain variance estimates lose their multinomial reading |
| `bands` | the user's band temperatures | a single band | — |

Rules: an incompatible combination is refused (e.g. `slices=True` with `variance="geyer_ims"`). Every run stores
its full switch set in the manifest and checkpoint. A resumed run with different switches is refused. Results with
any non-default switch are reported as extensions, never as the baseline.

## 5. State, resume and diagnostics

The SMC loop gets an explicit calibration/mutation state instead of the stateless `move` contract. Stored per
stage:
- fingerprints of model, observations, prior/reference and bands; algorithm version; switches and resolved
  settings;
- β, pending weights and evidence increment, parents, roots, chain/sweep ordering;
- the mass matrix, PR draws, scores, ε\*, L_max and the frozen (ε, L) distribution;
- P₀, each doubling decision with its τ estimate, completed blocks;
- all RNG state, and the phase (calibration / chains / committed).

Resume in a fresh process (a newly constructed sampler, not the same closure) reproduces an uninterrupted run in
the same numerical environment. Nothing is drawn, added to log Z or adapted twice. Setup, calibration,
replayed work and I/O count toward the budget.

Reported with the result: the final population is a correlated approximation to π₁, not independent draws.
Seed-loss risk: a configuration with current weighted mass r gets no seed with probability (1 − r)^M (M, not M × P,
controls this); mutation may rediscover it, which is not assumed. Recorded per stage: ESS before selection,
distinct seeds, families, mass-matrix range, PR summary, P and τ, acceptance, energy errors, time.

## 6. Config settings, defaults and provenance

These are entries of the SMC section of the sampling config (user, 2026-11-17: user-facing choices such as the ESS
target and M live in the config with reasonable defaults). Each default carries its source in the yaml comment. A
run records the resolved values in its manifest. Until the pipeline streamlining (plan step 4) adds the section to
`sampling.default.yaml`, the dev module takes the same keys as a settings object with the same defaults.

| Config key | Default | Source of the default |
|---|---|---|
| `smc.ess_target` (α) | 0.5 | `particles` `AdaptiveTempering(ESSrmin=0.5)` (Chopin's library, waste-free default path) |
| `smc.n_seeds` (M) | 256 | this project: SMC-T toy (passed, 0.93 h) and the AGN screens; a cost/diversity choice, change per budget |
| `smc.initial_chain_length` (P₀) | 10 | `particles` default `len_chain`; D&C don't state their initial value |
| `smc.kappa` (κ) | 5 | D&C §4.4 (2–10 discussed, 5 used) |
| `smc.initial_draws` (N₀) | M × P₀ | D&C Algorithm 2 |
| `smc.pretuning.epsilon_initial` | 0.1 | Buchholz et al. paper (ε ~ U[0, 0.1]) and code (`epsilon_hmc = .1`); in band coordinates scaled by the diagonal mass |
| `smc.pretuning.target_acceptance` | 0.9 (\|ΔE\| = \|log 0.9\|) | Buchholz et al. paper and code (`target_probability: 0.9`) |
| `smc.pretuning.L_max` | 100, adjusted by ±5 | Buchholz et al. paper |
| `preconditioners.betas` (bands) | 1, 0.1, 0.01, 0.001 | this project's existing config value |
| switches (§4) | baseline values | this design |
| divergence flag | energy error > 1000 | BlackJAX convention; recorded only |

The toy pass criterion is the user's reading ("truth reasonably within the posterior"), not a config entry.
Extensions' numbers (metric rank / regularization, slice settings, spectral bandwidth) get config entries with
sourced defaults only when their switch is implemented.

## 7. Validation and work order

1. **CPU unit checks** [passed 2026-11-17]: the HMC kernel's proposal / energy / acceptance outputs; PR regression
   and scores; masked per-chain L; batch grouping; switch refusals; fresh-target resume at many work units.
2. **Known-answer whole-sampler tests (CPU)** [passed 2026-11-17, single runs]: Gaussian log Z and moments,
   two-mode weights. Not done: independent repetitions for error-bar calibration (no single-run error bars are
   reported yet).
3. ~~Reference-implementation cross-check~~: dropped (user, 2026-11-17).
4. **Bounded GPU feasibility on nbs/09** [cell written: `scripts/cells/smc_standalone_toy_cell.py`]: stages 1–3, then SMC to a small β; cost of every phase and a projection
   with stated assumptions, brought to the user before the full run.
5. **Clean toy run to β = 1** (baseline switches): the user's reading. SMC-T and NRPT results as supporting
   comparisons. Then the TNG galaxy unchanged, then pipeline/config streamlining, then the AGN host with its new
   model (new_plan.md).

## 8. References

- Dau & Chopin, [Waste-free Sequential Monte Carlo](https://arxiv.org/abs/2011.02328), JRSS-B 84 (2022);
  [code](https://github.com/hai-dang-dau/waste-free-smc); implemented in [`particles`](https://github.com/nchopin/particles).
- Buchholz, Chopin & Jacob, [Adaptive tuning of HMC within SMC](https://arxiv.org/abs/1808.07730), Bayesian Anal.
  16 (2021); [code](https://github.com/alexanderbuchholz/hsmc).
- Jasra, Stephens, Doucet & Tsagaris (2011), adaptive tempering; Zhou, Johansen & Aston (2016), CESS.
- Geyer (1992), initial monotone sequence; Flegal & Jones (2010), spectral (Tukey–Hanning) estimators.
- Beskos, Jasra, Kantas & Thiery (2016), [adaptive SMC convergence](https://arxiv.org/abs/1306.6462).
- BlackJAX `blackjax/smc/` (`waste_free.py`, `pretuning.py`, `adaptive_tempered.py`): reference implementation for
  the cross-check; version to be pinned.

Deferred: independence proposals, configuration-preservation mechanisms, learned transport, rebuilding bands
from current states.

## 9. Option 3: an affine preconditioner in physical θ with reflections (proposal, 2026-11-17; not implemented)

Context (history 2026-11-17): reflective HMC in physical θ with a **diagonal** metric removes the coordinate
transform's Jacobian terms, but at stage 1 the grid mean of logmass had τ ≈ 226 sweeps: under the continuity prior the
pixels move together, so in diagonally scaled coordinates the constant mode is ~√n_pix wider than a unit and the
neighbour contrasts are much narrower (consistent with, not proof of, the cause; τ alone does not exclude tuning or
implementation problems). Review (adopted): build the preconditioner this model needs, validate it on bounded test
targets, then a clean toy run; options 1 (independence) and 2 (collective slices) remain kernels, not prerequisites.

**Kernel.** Keep physical θ and its axis-aligned prior box; use a non-diagonal metric through a linear map
θ = c + A z (identity mass in z). Drift: velocity θ̇ = A p; the earliest crossing among the box's walls (per
coordinate, t_i = (wall_i − θ_i)/(A p)_i in the direction of motion); move to it, reflect the momentum about the
wall's normal in z, n = Aᵀe_i: p ← p − 2 (n·p / n·n) n (an isometry in z: energy- and volume-preserving); continue
the remaining drift; repeat (sequential collisions in a `while_loop`). This is equivalent to tilted walls in the
whitened coordinates without constructing them. Leapfrog with half-step momentum updates and a Metropolis
correction (the nonlinear likelihood needs both; Pakman & Paninski 2014 give exact trajectories only for quadratic
targets). A trajectory exceeding a collision cap is rejected (divergent); the cap is symmetric under time reversal,
so exactness is kept. The diagonal case of §4 is A = diag(σ).

**Metric: a precision approximation per stage, H = Q + β G + R, with A = H^{-1/2} (any square root).**
1. Q: the continuity prior's exact curvature (ContinuityPrior.precision × the 4-neighbour Laplacian per parameter
   and component; spatial contrasts). Singular in each spatial parameter's constant mode.
2. β G: the Gauss–Newton data curvature Jᵀ W J at the population's weighted mean θ̄ (fixed during the stage),
   through PSF and resampling, with its pixel–pixel and parameter–parameter couplings. Near β = 0 it does not lift
   the constant modes or the shared parameters.
3. R: a finite curvature for the directions Q + βG leaves (nearly) singular — each spatial parameter's constant
   mode and the shared parameters. **User decision: its source.**
   - (a) **population**: on the k-dimensional collective subspace (constant modes + shared parameters), the metric
     takes the weighted population's covariance there (well determined, k ≪ M), combined with H on the complement
     (a two-level metric, like the bands' coarse correction); run-derived, tracks β.
   - (b) **bounded prior**: the uniform box's variance as a Gaussian-equivalent curvature along those directions
     (for a level that moves all n pixels together on [lo, hi]: 12 / (n w²) along the normalized constant mode;
     12 / w² for a shared parameter); prior-derived, fixed. It does not scale with the data and double-counts once
     βG constrains the levels.
   Recommendation: (a). The bounds contribute no interior Hessian, so (b) is a Gaussian surrogate, not curvature.
   The DCT diagonalizes Q alone, not Q + βG + R.

**Scale.** Dense H (and its Cholesky) is fine for the toy (ndim 453; J is 1200 × 453). It is not for TNG (69 × 69 × 5
≈ 24k dimensions). **User decision: dense first (toy and validation only), with a scalable form designed before TNG**
(the bands' structure rebuilt in θ: per-pixel blocks of βG plus the prior diagonal, a coarse patch space, Q applied
exactly, the population block on the collective subspace) — or scalable from the start.

**Numerics to confirm.** The collision cap per drift (a rejection beyond it; reported per stage), the Cholesky
jitter policy (only if H is not positive definite numerically; reported).

**Validation (CPU, before any GPU run).** (1) Reflections with a general A: the box is respected, reversibility
(drift then reverse returns the start), |p|_z preserved, the collision count symmetric. (2) Bounded correlated
Gaussians with known answers: a 2-D tilted Gaussian in a box (quadrature for log Z and moments) and a small
GMRF field in a box with a likelihood that does not constrain the level (moments against exact rejection draws).
(3) The toy's prior at β = 0 (exact draws exist): chain draws vs exact draws on the grid means, a few contrasts
and the regional means. Then (4) a clean SMC toy run judged by ESS per wall time (collisions included) of the
regional dust2 means and the ridge, 16–84% widths vs NRPT / SMC-T, reproducibility.

**Decisions on §9 (2026-11-17; user + reviews, adopted; implemented, CPU tests pending):**
- R from **the population (a)**, as a **block replacement**, not added curvature: in the orthonormal basis
  [S | C] (collective a, contrasts b) with Q + βG = [[B, E], [Eᵀ, D]] and C_a the weighted pre-selection population
  covariance of a, the metric precision is [[C_a⁻¹ + E D⁻¹ Eᵀ, E], [Eᵀ, D]]: the collective marginal covariance is
  exactly C_a, b | a keeps the curvature-based conditional (precision D, mean −D⁻¹Eᵀa). R = this minus (Q + βG) need
  not be positive semidefinite (`affine_dense_covariance`). Couplings E are kept (not two independent blocks).
- No jitter, float64 construction: a C_a or D that is not numerically positive definite (an eigenvalue ≤ 10⁻¹² ×
  the largest) or a failed Cholesky **stops the run for investigation**; C_a's eigenvalues / condition and D's are
  reported. k ≪ M does not guarantee a reliable C_a (ancestry, duplicates).
- Collision cap **off by default** (counts reported per stage); an optional cap = collisions allowed per drift
  (0 included), the whole proposal rejected beyond it (reversal-invariant admissible set); cap cases are tested.
- The kernel uses only operations of the metric (apply A, row Aᵀeᵢ, solve), so a structured metric replaces the
  dense one without touching the collision logic (Neal 2011: affine whitening ≡ a full mass matrix).
- **Dense is validation only (user):** `metric="affine_dense"`, refused above `dense_max_ndim`, never a pipeline
  option. If the dense toy run works, the **scalable form follows immediately** and is tested on the toy.
- References: Neal (2011) and Pakman & Paninski (2014) for the reflective kernel; Bui-Thanh & Girolami (2014) for a
  frozen prior-plus-Gauss–Newton metric for spatial fields; Beskos et al. (2011) for prior-structured HMC;
  Buchholz et al. (2021) for population-adapted metrics. The combination is ours (assembled from these).
- Known gap: a spatial parameter without a continuity prior has, near β = 0, only βG on its contrasts (far wider
  than the box); the construction stops on it rather than repairing. Not the case on the toy.

**After the dense toy runs (2026-11-17; history).** Corner cascades are genuine (float64 replay: 2272 collisions,
exactly reversible) but float32 diverges along long ones, so the cap (`max_collisions="ndim"`, a provisional cost
limit) also protects correctness; reported separately from energy divergences, with the largest per-drift count and
repeated rejections per chain. Energy divergences (13.5% by β 1.75e-3) track position-dependent stiffness along the
shared tage / tau and dust2, not logmass specifically. A fixed-β test at equal integration time showed that limiting
steps to the pilot's largest stable step improves ESS/s 1.3–2.1× on every monitored function. Added as
`step_limit="pilot_divergence"` (extension, off by default; per stage from its own pilot of one transition per seed,
energy divergences only; integration time kept with L′ = ⌈T / min(ε, ε_s)⌉, ε′ = T / L′; inert without pilot
divergences; stops when the smallest pilot step diverged; the published ε* / L_max updates unchanged). Delayed
rejection deferred until a test shows a measured case. Streamlined by default (user): an extension ends as default,
self-activating behaviour or is removed, decided on both images.
