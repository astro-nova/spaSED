# NUTS geometry in the spaSED 2D fit: summary

**Historical investigation.** For the active development objective and next step,
see **Current development decision** in [mcmc_investigation_new.md](mcmc_investigation_new.md).
Older regional-sampling recipes and cold-chain decision gates here do not override
that brief. Measurements below remain part of the investigation record.

Status 2026-10-03: SMC test implemented and toy-validated; exact prior draws
working on the server; tempering pilot (attempt 3: fixed-basis metric +
prior-proposal moves) stopped at T15 after lineage collapse; attempt 4
(movement diagnostics, conservative step size, 4 moves, 10 prior-proposal
rounds) also collapsed once the prior moves faded: HMC barely moves the
physical summaries (r 0.99–1.00). Conclusion: SMC not competitive here. All recorded runs on the GPU server (GTX 1080 Ti), float32. The
chronological record, with every intermediate number, review round and the
previous longer version of this summary, is in
`nuts_geometry_investigation_full.md` (§10 holds the archived summary:
restrained-sampling feasibility test, population-method screens, gradient
audit, overnight run tables).

Standing rule: tests continue only where they change a general pipeline
decision. Best-fit or region-weight questions about this one galaxy are out of
scope.

> **2026-10-03:** the global-sampling work that followed (photometry
> emulator, fixed-ridge transport moves, batching) is tracked in
> `mcmc_investigation_new.md`: fixed-ridge transport failed on posterior
> draws; the emulator makes batched population methods ~6× cheaper per chain.

## Setup

- **Model:** 69×69 grid, 10 bands (CASTOR uv/u/g, Roman F087–F213), 5 spatial
  parameters per pixel (logmass, tage, tau, logzsol, dust2; delayed-tau SFH),
  so ndim = 23,805. TopHat priors through a sigmoid; θ-space GMRF (λ = 100 for
  logmass/logzsol/dust2, 95 tage, 46 tau).
- **Constraints:** float32 only; every stellar-population parameter stays
  spatial and free (fixing or sharing is never the sampler fix).

## Findings

### 1. Geometry: solved

- **Cause of the saturated trees.** The per-pixel `mass_chol` blocks miss
  curvature that adds up over many pixels: smooth GMRF-held modes in the faint
  outskirts (soft) and PSF/rebin coupling (both ends). Lanczos gave
  cond ≳ 4850; the old power-iteration estimate (~58) was wrong by ~80×.
- **Fix: coarse-grid correction T** in front of `mass_chol`:
  `T = I + V(S^{-1/2} − I)Vᵀ`, with V piecewise constant on 5×5 patches per
  parameter slot (~980 dofs) and `S = VᵀAV` from exact HVPs (~30 s at 69×69).
  cond ~4850 → ~120.
- **Reference point:** the physical MAP puts many parameters on their bounds,
  which spoils the geometry there. Build `mass_chol` and T at the
  **Jacobian-adjusted mode** (maximum of log p_θ + log|J| in u):
  cond ≥ 121, no negative eigenvalues.
- **Overnight confirmation (8 chains, both posterior regions):** 0% tree-depth
  saturation, ~127 leapfrog steps, acceptance 0.80–0.87, 0 divergences,
  ε 0.12–0.15. The preconditioner built in region A works in region B too.
- **Gradient cost:** 21.9 → 15.9 ms after splitting the SSP basis by age
  (exact). The SSP basis matmuls are compute-bound near the card's peak;
  nebular lines and continuum are ≤ 2 ms each. A further ~2× needs
  approximations (low-rank basis, far-IR trimming).
- **Wavelength trimming (2026-10-03, default `trim_wavelengths=True`):** the
  fit evaluates the spectral model only on the rest-frame range the filters
  see (±10%). Current fit: 871–17,397 Å, 598 of 1,932 points; photometry
  changes ≤ 7×10⁻⁴ σ at the reference and three prior draws (no dust
  emission in this model, so the range is filter-only). Indirect timing from
  SMC: ≈ 4.8 ms per gradient (50 s per temperature at 10,368 gradients,
  including 10 prior-proposal rounds) vs 9.9 ms in attempt 3 (untrimmed,
  same batch size), i.e. ~2× faster; a direct gradient timing is pending.

### 2. MAP: multi-start with staging finds the better optimum

- The pipeline's original single-start MAP was a local optimum. Staged
  multi-start (logmass first, then everything; dispersed starts) finds one
  **1,764 lnP better** (3 of 5 starts, including the unchanged initial point,
  so staging alone already helps).
- The MAP is not in any typical set: in the prior-dominated outskirts it sits on
  the parameter bounds. It is a start point, not a summary of the posterior.

### 3. The posterior has two regions

| | region A | region B |
|---|---|---|
| tage (core/mid/outer) | 1.64 / 1.45 / 1.33 Gyr | 7.75 / 7.85 / 7.86 Gyr |
| dust2 (core/mid/outer) | 1.77 / 2.01 / 1.96 | 0.61 / 0.34 / 0.28 |
| logmass | | +0.34–0.40 dex |
| logzsol | −1.79 | −1.74 to −1.77 |
| physical lnP at typical draws | | ≈ +1,500 vs A (better fit, Δχ² ≈ 2,700) |
| log-Jacobian | | ≈ −8,000 vs A |

- **Which chains go where:** every chain started from the reference or from
  the other optima went to A; all 3 chains started from the best MAP went to B.
  B was only found because a chain started there.
- **Crossings:** A → B twice (plain NUTS once, an early slice chain once);
  B → A never in ~3,500 iterations over 4 chains. Suggestive, not a
  measurement.
- **Region weights cannot be computed cheaply.** Fitted maps A → B in u
  (shift, and shift + per-coordinate scale) give per-draw log-ratio spreads
  of 800–3,600; ln(Z_B/Z_A) is only bracketed to [−4,076, 5,928], and the
  EXP and BAR estimates disagree by thousands. Population-method screens
  found little batching gain and projected excessive cost; a complete SMC
  run versus the full multiregion workflow has not been benchmarked (see the
  new test below). Restrained integration along tage[outer] passed a feasibility test
  but needs a coordinate chosen per object, so it stays a manual tool.
- **Pipeline decision:** detect regions and report each one separately; don't
  weight them automatically.

### 4. Sampling within a region

- **Region A, 3 chains × 1000 draws (with slice moves):** R-hat 1.005–1.022 and
  bulk ESS 98–166 for all regional summaries except tau[mid/outer] (R-hat
  1.05/1.08, ESS ~80, tau[outer] still creeping 1.39 → 1.50). The maps from
  these chains are a region-A posterior, with tau in the outskirts provisional.
- **Slow summaries:** regional means of tage, logzsol, logmass mix at
  0.03–0.05 effective samples per draw, so ~3,000 draws per region give
  ESS ~100.
- **Settling takes long from the reference.** In the outskirts the reference
  sits at the middle of the bounds (tage 4.3, tau 5.1; same for real and mock
  data), far from the posterior there (tage ~1.3, tau ~1.4). Chains needed
  more than 750 iterations to settle. Decision: warmup ≥ 1000 iterations.

### 5. Collective slice moves: about 2× ESS per hour

Exact slice updates of the physical posterior along fixed smooth patterns
(constant shift and radial rings per parameter), interleaved with NUTS
(`run_jax_nuts(slice_moves=True)`).

| matched comparison | median ESS/h slice ÷ plain | slowest summary, ESS/h | extra cost |
|---|---|---|---|
| region B, both chains stationary, last 600 draws | 2.1 (1.0–4.2) | 39 vs 18 | +7% |
| region A, draws 0–372 (before the plain chain crossed) | 2.7 (0.7–4.1) | 39 vs 19 | +18% |

- Weak spots: tage in B 1.2–1.4×, tau in A 0.7–0.9×. Single chains, so each
  ESS carries ~±25% error.
- Slice moves do not cross regions (mean move ≈ 0.02 prior widths per
  update).
- An earlier "10×" estimate was invalid: the plain chain in that comparison
  crossed from A to B mid-run.

### 6. Mock (truth = a region-A draw, real noise)

- logmass recovered and calibrated (per-pixel z = (mean − truth)/sd:
  0 ± 1).
- tage, tau and logzsol were offset by +0.5 to +1.4 sd and dust2 by −0.7 to −0.9 sd,
  all along the same age–dust–metallicity direction, with scatter ≤ 1. The
  traces were still moving toward the truth (tage[outer] 1.84 → 1.65, truth
  1.31). So the under-coverage (tage[outer] 0.32/0.75) came from chains that
  hadn't settled (150 warmup + 600 draws), not from posteriors that are too
  narrow.
- One mock is a recovery check, not a formal calibration (it would need
  repeated simulations).

## What didn't work

- Global GMRF whitening (cond ~10⁵); a low-rank Lanczos correction alone
  (the soft spectrum is dense); a sparse block + GMRF metric (stiff end 4.5×
  worse); a dense metric (doesn't fit in memory).
- Diagonal mass adaptation on top of T: worse spectrum, mixed ESS; kept as an
  option, identity by default.
- PCA-based corrections: mostly high-dimensional sampling artifacts.
- Mode-jump/translation estimates of region weights (see §3).
- `compare_chains` as first written: it put a chain that crossed regions
  mid-run in the same group as a B chain, because the crossing inflated its
  own spread. Fixed with a drift check (below).

## Production recipe (current)

1. Staged multi-start MAP (`run_multistart_optimize`, 3–5 starts).
2. Jacobian-adjusted reference (`run_jax_optimize(..., jacobian=True)` from
   the best optimum), then `mass_chol` (`estimate_gn_block_diag_imm_fast`) and
   T (`estimate_coarse_correction`) at that point; check with
   `assess_inverse_mass_matrix` (expect cond ~100, no negative values).
3. **Discovery chains:** the reference with jitter plus one chain from each
   distinct optimum, a few hundred iterations each, to see which regions
   exist.
4. **Long chains per region found:** slice moves on, warmup ≥ 1000, ~3,000
   draws per region.
5. `compare_chains` (groups, drift, R-hat); maps reported per region.

**Budget:** at 69×69, 2.7 s per iteration (about 13,000 iterations in 10 h).
At 100×100, an estimated ~5.5 s (about 6,000–7,000 iterations), not yet
measured. Chains run one after another on one GPU (one chain already keeps
it busy). At 100×100 this relies on continuing warmed-up chains rather than starting
new ones (`continue_from`).

## Next steps

**Code: done 2026-10-02 (syntax-checked, not yet run).** The default
pipeline is now four calls: `run_multistart_optimize` (per-start
termination messages and projected gradients) → `prepare_sampling(…,
map_result)` (reference, `mass_chol`, T, assess, chain starts) →
`run_jax_nuts(warmup_only=True)` per start (picklable result with a warmup
`trace`) → `run_jax_nuts(warmup_result=…)`, extended with
`continue_from=result["continue_from"]`. Defaults: `num_warmup=1000`,
`slice_moves="auto"`. README, EXAMPLES.md, the tutorial, the API reference and
CLAUDE.md follow this recipe.

**Verified on the server:** the `compare_chains` drift check flags ctrl_ref1
(83 within-window sd; window means 1.30 → 1.55 → 5.96 → 7.78). Still pending:
the pytest files
`tests/test_ssp.py`, `tests/test_coarse_correction.py`,
`tests/test_slice_moves.py` on the server.

**Server tests:**
1. **T4: a second, different source at 100×100** (the main general test):
   measures the cost per gradient, the S build time, cond with T, the number of
   distinct optima, and whether the recipe fits 10 h.
2. **Mock recovery with the full recipe** (warmup ≥ 1000, ~3,000 draws) as a
   correctness check of the code, when the GPU is otherwise idle; not a tuning
   run.
3. **Tempered SMC versus the full multiregion workflow** (planned 2026-10-03):
   test whether sequential particle updates can deliver regional probabilities
   and posterior summaries within the total NUTS workflow budget; protocol below.

**Deferred (only if a test calls for it):** cheaper gradients (low-rank SSP
basis, far-IR trimming, nebular-continuum merge); coloured probing so the S
build stays cheap at 100×100; S rebuilt away from the reference; probit or
reflective handling of bound-seeking parameters; restrained integration as a
manual region-weighting tool.

**Model side (not a sampler question):** logzsol sits near its lower bound
(−1.79 of [−1.98, 0.19]) in both regions, and F129–F184 are under-predicted
at the best fit.

## New test: tempered SMC versus regional NUTS (planned 2026-10-03)

**Status (2026-10-03): implemented, toy tests pass (11/11); exact prior draws
work (0.4 s); tempering attempts 1–2 stopped (diagonal / learned low-rank
metrics); attempt 3 (fixed-basis metric + prior-proposal moves) stopped at
T15 after lineage collapse (found = 8); attempt 4 collapsed the same way
after the prior moves faded (HMC moves leave the regional means correlated at
0.99–1.00 per temperature). Conclusion: not competitive with regional NUTS
here; see the end of this section.**
The user's current run has three persistent mass-trace regions after warmup.
These are candidate posterior regions, not yet measured regional probabilities;
they are separate from the historical two-region experiment above. Record the
current model, grid, priors, hardware and timings before transferring any old
cost estimate to this fit.

**Question.** Can tempered SMC replace the combined cost of multistart,
regional warmup, regional sampling and a separate region-weight calculation?
The earlier screen established little GPU batching speedup, not that complete
SMC is slower at comparable inferential precision. This test reopens that
pipeline decision; measuring one object's odds alone is not its objective.

SMC could avoid repeated long settling from isolated starts by gradually
transporting a population toward the posterior, tuning from population
information, and allocating particles according to posterior weight. It still
needs MCMC movement at intermediate temperatures; avoiding separate warmups
does not remove that cost. Possible outcomes are SMC alone, SMC weights plus
additional regional NUTS, or retaining the present regional workflow.

**Execution and initialization.**

- Start the feasibility pilot with **128 particles, batch size 1**, adaptive
  temperatures targeting weight ESS around 0.8N, and Metropolis-corrected HMC
  rejuvenation. Two moves of 20 leapfrog steps per temperature are an initial
  workload to measure, not an assertion of sufficient mixing. Tune step size
  and assess movement in slow summaries; increase trajectory length or moves
  when needed. Reuse `mass_chol` and T as candidates, but validate their geometry
  along the tempering path rather than assuming the posterior metric works
  everywhere. Keep all spatial parameters free and retain the float32 setup.
- Batch both likelihood evaluations and particle updates. Normalize weights
  and resample across the **whole population**, never independently by batch
  or region. Keep current states and compact diagnostics on device, with
  histories/checkpoints on the host. Current BlackJAX documents `batch_size`
  for adaptive tempered SMC; verify the GPU server's installed version before
  relying on that API. Batching changes memory use, not the statistical target.
- Establish a valid starting distribution **before the production pilot**.
  For likelihood tempering, `pi_beta(theta) ∝ p(theta) L(theta)^beta`, the
  starting population must represent the full joint prior, including spatial
  priors. Independent draws from the scalar parameter priors do not meet that
  requirement when GMRF terms are present. Alternatively use a sampleable,
  evaluable normalized reference q and bridge via
  `pi_beta ∝ q^(1-beta) [p(theta)L(theta)]^beta`, with adequate support.
  Include initialization/reference construction in the cost. The earlier
  simple Gaussian references failed coverage checks; this remains a real risk.
- Do not initialize with equally pooled regional posterior draws and treat
  them as prior/reference samples with known weights. Existing chains can
  inform a reference and validate conditional summaries, but do not supply
  the missing regional normalizations. Use consistent density coordinates,
  Jacobians and centering constants throughout the tempering path.

**Illustrative budget, using the earlier 69×69 measurements only.**

| Workload | Approximate compute time |
|---|---|
| 3 regions × (1,000 warmup + 3,000 sampling) × 2.7 s | 9 h |
| 128 particles × 100 temperatures × 2 HMC moves × 0.42 s | 3 h |
| 128 particles × 300 temperatures × 5 HMC moves × 0.42 s | 22.4 h |

The HMC benchmark used 20 leapfrog steps per move. SMC rows are hypothetical
workloads, not predicted runtimes or equal-precision results. They exclude
compilation, initialization, weighting/resampling and validation; the NUTS row
also excludes multistart, preconditioning, discovery and any weight calculation.
Measure these costs separately and report the complete totals. At 23,805
dimensions, 128 float32 particle positions occupy only ~12.2 MB; simultaneous
forward/gradient workspaces are the main batching-memory concern. Sequential
execution should reduce peak memory, but actual memory must be profiled.

**Implementation (2026-10-03, syntax-checked, not yet run).**
`spased/fitting/jax_smc.py`, own loop rather than BlackJAX (whose SMC vmaps
all particles at once; batch 16 is out of memory on this card):
`sample_joint_prior` (prior-only NUTS, 128 vmapped chains; check
`max_rhat`), then
`run_tempered_smc(init="prior")`: likelihood tempering in the NUTS chains'
coordinates (`u_ref`, `mass_chol`, T from a warmup result), resampling every
temperature over the whole population, HMC moves with a per-temperature
population metric (low-rank + diagonal, see below) and step size adapted
from acceptance. Per-particle random numbers make the batch size irrelevant.
`build_log_posterior_fn` now exposes `log_prior` / `log_likelihood` in
sampler coordinates (they sum to `log_posterior`). Regions are assigned by
`make_region_classifier` (regional means vs each region's chain; distance
> 5 sd = unclassified). Toy check: `tests/test_smc.py` (three modes of
unequal mass and width, exact probabilities and log Z; batch-size check).
No slice moves inside SMC.

**Server runs so far (2026-10-03).**

*Setup.* A new fit, not the historical one: 69×69, five spatial TopHat
parameters (logzsol [−1.98, 0.19], logmass [4, 11], tage [0.1, 8.66],
tau [0.1, 10], dust2 [0, 4]), ndim 23,805; GMRF λ = 30 for logmass,
logzsol and dust2, 136.7 for tage and 182.7 for tau. No warmups or chains
exist for it yet. The reference and preconditioner come from a single
`run_jax_optimize` (tol 1e-4) followed by `prepare_sampling`; SMC needs no
multistart, since its starting population is the prior. Split check at a
point 0.5σ from the reference: `log_posterior` −3088.3645 vs
`log_prior + log_likelihood` −3088.3631 (float32 rounding).
`tests/test_smc.py` passes on the server (10/10: toy SMC mode masses, log Z,
batch-size invariance, checkpoint/resume; exact box-GMRF and radial draws
against importance sampling).

*Starting population: prior-only NUTS failed.*
- Attempt 1 (GMRF-whitened u, max tree depth 10): 8.4 s/iteration
  (projected 6.9 h for 3000) at a mean of only 37 leapfrog steps. Vmapped
  chains run in lockstep, so each iteration costs the longest tree; a mean
  of 37 fits ~127 chains at ~29 steps plus one at the 1023-step cap.
- Attempt 2 (same coordinates, depth 6): 52 min for 3000 iterations, step
  0.11, mean 38 leapfrog, every iteration with some chain at the cap,
  0 divergences, but **split R-hat 5.06** (tau 5.0–5.1, tage[mid] 4.3).

| summary | corr(start, late mean) | between/within sd |
|---|---|---|
| tau[core/mid/outer] | +0.75 | 4.2 |
| tage[mid] | +0.54 | 3.2 |
| logmass[mid] | +0.41 | 2.3 |
| dust2[mid] | −0.04 | 1.5 |

| param | map means across chains | within-map sd (chain-to-chain sd) | pixels within 2% of a bound |
|---|---|---|---|
| tage | 1.02–7.70 (sd 1.57) | 0.243 (0.025) | 0 |
| tau | 1.19–8.86 (sd 1.86) | 0.243 (0.025) | 0 |
| logmass | 5.52–9.64 (sd 1.05) | 0.424 (0.046) | 0 |
| dust2 | 0.71–3.14 (sd 0.64) | 0.238 (0.024) | 0 |
| logzsol | −1.56 to −0.28 (sd 0.34) | 0.131 (0.013) | 0 |

  Reading: not a bounds problem. Each chain's texture equilibrated, but the
  map-wide level random-walked (tau's three annulus traces are identical;
  slowness follows λ). Under a GMRF the level is held only by the bounds,
  ~sqrt(n_pix) ≈ 70× wider than the texture, and in pixel or whitened
  coordinates it is a combination of all pixels that a diagonal metric
  cannot scale (the whitening also fixes the zero-mode coefficient's scale
  at 1, i.e. the map mean's at 1/sqrt(n_pix)).

*Starting population: exact independent draws (adopted).* For independent
TopHat maps with pixel-constant bounds and GMRF smoothing, each map is
`p(x) ∝ exp(−α/2 xᵀLx) 1{a ≤ x ≤ b}`, α = λ/s², L the grid Laplacian with
each edge once (the `GMRFPrior` convention; its eigenvalues are the DCT
ones). Write x = m·1 + r with mean(r) = 0: L·1 = 0, so the energy depends
on r only, and r is a proper Gaussian on the zero-mean subspace, diagonal in
the orthonormal DCT. Proposing m ~ U(a, b) gives a density ∝ the target on
the slab a ≤ mean(x) ≤ b, which contains the box, so rejection to the box is
exact. With m integrated out: accept r with probability
max(0, (b−a) − (max r − min r))/(b−a), then draw m uniformly on
[a − min r, b − max r] (drawing a feasible m for every r without that
acceptance would be wrong). Each map is accepted separately; acceptance
depends on λ only. **Server: 128 draws in 0.4 s** (vs 52 min of unmixed
chains); acceptance logzsol 0.55, logmass 0.57, dust2 0.54 (λ 30), tage
0.80 (λ 137), tau 0.82 (λ 183), consistent with an external CPU estimate
(64% at λ 46, 76% at λ 100). Suggested by a GPT consultation.
- *RadialAGNPrior* is also exact when the radial parameters have TopHat
  priors and no GMRF of their own: given the centre, each pixel is
  N(off, r_scale²/r²) truncated to its prior range, independently; with a
  free centre the prior's per-pixel normalisation makes the centre's
  marginal its own TopHat. Order: shared parameters (incl. the centre), GMRF
  maps, radial maps.
- `_exact_prior_plan` decides; anything else (non-TopHat priors, a GMRF and a
  radial prior on the same map, other spatial priors) falls back to
  prior-only NUTS in per-parameter DCT coordinates with per-mode variances
  from the cross-chain spread (unvalidated; if the chains are still near
  their starts, those variances mostly measure the initialization).
  Planned instead: exact draws for every independent group (shared or
  unsmoothed parameters with any 1D prior) and an SMC bridge from
  independent per-pixel prior draws to the full joint prior (prior terms
  only, ~0.13 ms per particle-gradient; estimated 10–25 min).
- Modeling caution (not a sampler issue): the GMRF leaves the map level
  unpenalized, so the level is constrained only by the product of the
  per-pixel priors. Along constant maps that product is f(m)^n_pix; the
  marginal of the map mean also integrates over the texture. For identical
  Normal(μ, σ) pixel priors the mean is exactly N(μ, σ²/n_pix) (σ/69 here);
  StudentT and LogUniform-on-linear-values are similarly concentrated but
  need that integration; the TopHat mean is near-flat but not exactly
  uniform (less room for texture near a bound). Non-flat per-pixel priors on
  smoothed maps can be far stronger than they look. (Corrected after review.)
- Notebook pitfall: after a module reload (e.g. `%autoreload`), priors built
  earlier are instances of a stale class and failed `isinstance`, silently
  sending the run to the NUTS fallback; the checks now match by class name
  and module.

*Tempering pilot, attempt 1 (diagonal MAD metric): stopped after 2
temperatures.*

| T | beta | ESS | uniq | found | acc | div | eps | jump | s |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.04e-10 | 0.80 | 103 | 103 | 0.00 | 256 | 0.1 | 0 | 73 |
| 2 | 2.89e-9 | 0.80 | 102 | 81 | 0.02 | 6 | 0.05 | 0 | 59 |

Every move diverged at the first temperature. Likely cause: the diagonal
metric is the marginal particle spread, dominated by the map levels, while
the texture directions are ~30–70× narrower, so a step sized to the
marginal spread is unstable along them. Not yet isolated: a small beta
does not make the target the prior (beta·log L still varies by ~0.2 nats
across particles, C = 0.04, and beta·∇log L may be large); a beta = 0
(prior-only) move test would separate the two. Halving the step cut the
divergences to 6 but nothing moved (`jump` 0) and resampling eroded the
founders (103 → 81). Time per temperature: 59–73 s (the estimate was
80–90 s).

*Attempt 2: learned low-rank + diagonal metric (top 32 principal
components of the particles).*

| T | beta | found | acc (min) | div | eps | jump | s |
|---|---|---|---|---|---|---|---|
| 1 | 1.04e-10 | 103 | 0.00 (0.00) | 256 | 0.1 | 0 | 73 |
| 2 | 2.89e-9 | 81 | 0.80 (0.00) | 31 | 0.025 | 2.6 | 60 |
| 3 | 3.65e-7 | 69 | 0.87 (0.00) | 22 | 0.031 | 2.2 | 60 |

Particles move after the step-size cut, but 10–12% of moves diverge and
some particles accept nothing. Review point (reproduced numerically by the
reviewer): with N = 128 and D = 23,805, sample principal components are
mostly noise, with eigenvalues ~D/N ≈ 190 even for an identity covariance,
so the learned metric inflates ~32 near-random directions ~200×. `found`
counts surviving initial lineages and only decreases under resampling; it
measures genealogy, not whether moves decorrelate particles, and a
population that has lost diversity can underestimate Var(log L) and make
`proj` optimistic.

*Attempt 3.*
- **Fixed-basis metric** (`mass="basis"`, the scene default): the collective
  directions are fixed a priori, the 3×3 lowest 2D DCT modes of every map
  (incl. its level) plus the shared parameters, mapped into the sampler
  coordinates (45 directions here). The population sets only the 45×45
  covariance within that span (eigenvalues shrunk for sampling noise by the
  Baik–Silverstein spike formula, floored at 1) and the per-coordinate
  variance outside it. One-dimensional projections are well estimated from
  128 particles.
- **Independence Metropolis from the exact prior** (reviewer's
  suggestion): per temperature, two rounds of proposing a fresh exact prior
  draw for every particle, accepted with min(1, exp(β ΔlogL)) (prior
  factors cancel). One likelihood evaluation per proposal, no gradients;
  accepted particles start new lineages. Near-certain acceptance early,
  where HMC is weakest; switches itself off once a temperature's acceptance
  drops below 1%.
- Toy test added (three modes: masses and log Z with both features).
- Gentler step-size rule: ×exp(acc − target), at most 1.3× up per
  temperature, at most 0.7× when > 5% of moves diverged (was up to 2× up):
  attempt 2 oscillated across a sharp stability edge (T6–7 accept-all at
  ε 0.03–0.055, doubled to 0.1, T8 half divergent).

*Attempt 3, first 10 temperatures* (fixed-basis metric with 45 directions,
two prior-proposal rounds per temperature, `batch_size=4`, step size starting
at 0.1):

| T | beta | found | acc (min) | div | eps | jump | C | imh | s |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.04e-10 | 128 | 0.00 (0.00) | 256 | 0.1 | 0 | 0.07 | 0.79 | 72 |
| 2 | 2.95e-9 | 126 | 0.10 (0.00) | 210 | 0.050 | 0 | 0.21 | 0.55 | 52 |
| 3 | 2.36e-8 | 126 | 0.61 (0.00) | 52 | 0.027 | 0.66 | 0.04 | 0.48 | 52 |
| 4 | 3.81e-7 | 118 | 0.90 (0.36) | 0 | 0.019 | 0.57 | 0.12 | 0.27 | 52 |
| 5 | 3.42e-6 | 115 | 0.80 (0.04) | 4 | 0.023 | 0.64 | 0.08 | 0.27 | 52 |
| 6 | 1.63e-5 | 106 | 0.70 (0.00) | 24 | 0.026 | 0.66 | 0.13 | 0.18 | 52 |
| 7 | 3.95e-5 | 93 | 0.92 (0.38) | 0 | 0.018 | 0.53 | 0.73 | 0.09 | 52 |
| 8 | 6.42e-5 | 81 | 0.82 (0.00) | 2 | 0.022 | 0.61 | 1.37 | 0.08 | 52 |
| 9 | 9.28e-5 | 62 | 0.72 (0.00) | 24 | 0.025 | 0.65 | 2.83 | 0.03 | 52 |
| 10 | 1.22e-4 | 48 | 0.92 (0.37) | 0 | 0.018 | 0.52 | 3.31 | 0.03 | 52 |

Reading:
- The prior-proposal moves work as intended early: acceptance 0.79 → 0.27
  over T1–5 kept `found` at 115–128 (attempt 2: 52 by T5). Their acceptance
  is 0.03 by T9–10; below 0.01 they switch off, after which `found` declines
  under HMC alone (93 → 48 over T7–10).
- The basis metric did not remove the first-temperature divergences at
  ε = 0.1 and 0.05: the stable step is ~0.02 (an initial `step_size=0.02`
  would save two temperatures). From T4, acceptance is 0.70–0.92 with 0–24
  divergences, as ε sits at the stability edge (0.018–0.026); some particles
  still accept nothing in a temperature (min 0.00).
- `jump` 0.5–0.66 per temperature, in units of the per-coordinate scale
  outside the basis span (not comparable with attempt 2's units).
- 52 s per temperature (60 s in attempt 2): `batch_size=4` plus the two
  prior-proposal rounds (~2 s each).
- β 1.2e-4 after 10 temperatures at Δln β = 0.27 per temperature and
  shrinking; C has grown 0.1 → 3.3, still far below D_eff/2 ~ 10⁴. `proj`
  (35 temperatures) is a provisional extrapolation, likely optimistic while
  C keeps growing; not a forecast or a bound. About 9 e-folds of β remain.
- **Lineage collapse:** `found` = 8 at T15 (from 48 at T10, ~20–25% lost
  per temperature once the prior-proposal moves faded), while C is still
  of order 1–10, i.e. long before the posterior regions can have separated.
  The final population descends from a few prior draws; this run cannot
  inform region probabilities (it still measures cost and C growth).
  Causes: selection (the data start pinning the map levels and the prior
  draws with the right levels win) faster than the moves can follow; and
  the step size kept being pushed back into divergent territory (9% of
  moves at T6 and T9). `jump` is a global displacement and does not show
  that particles decorrelate in the slow scientific summaries. Run stopped
  for attempt 4.

*Attempt 4 changes.*
- Movement diagnostics in physical summaries: before and after each
  temperature's HMC moves, the regional means (core/mid/outer) of every
  parameter; logged per summary as the correlation across particles
  between before and after (near 1 = the moves barely change it) and the
  median change in units of the population sd. The log shows the slowest
  summary and its correlation.
- Persistent failures: `stuck` counts particles with acceptance < 0.05 in
  this and their ancestor's previous temperature; per-particle acceptance
  and ancestor indices are stored in the history.
- Conservative step size: > 2% divergent moves → step 0.7× and a ceiling at
  0.9× the diverging step; otherwise ×exp(acc − target) within [0.5, 1.1],
  never above the ceiling, which relaxes 5% per temperature. Initial step
  0.02 (the stable value measured in attempt 3).
- Suggested settings against the selection pressure: more prior-proposal
  rounds while they still accept (`num_imh=10`), more HMC moves per
  temperature (`num_moves=4`, 2× cost), higher ESS target
  (`target_ess=0.9`, smaller β steps).

*Attempt 4 (wavelength-trimmed model, `num_moves=4`, `num_imh=10`,
`target_ess=0.9`, step 0.02, `batch_size=4`), first 19 temperatures:*

| T | beta | found | acc (min) | div | eps | C | imh | slowest summary, r | s |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.33e-11 | 128 | 0.85 (0.34) | 1 | 0.020 | 0.03 | 0.85 | tau[core] 0.99 | 86 |
| 5 | 2.89e-8 | 128 | 0.89 (0.48) | 0 | 0.019 | 0.03 | 0.44 | tau[outer] 1.00 | 67 |
| 10 | 2.14e-5 | 128 | 0.85 (0.48) | 0 | 0.019 | 0.43 | 0.15 | tage[outer] 1.00 | 66 |
| 13 | 6.81e-5 | 117 | 0.94 (0.70) | 0 | 0.016 | 1.47 | 0.08 | tage[outer] 0.99 | 67 |
| 15 | 1.07e-4 | 95 | 0.86 (0.28) | 2 | 0.020 | 2.78 | 0.02 | tage[outer] 0.99 | 67 |
| 17 | 1.53e-4 | 70 | 0.93 (0.64) | 0 | 0.015 | 5.0 | 0.00 (off) | tage[outer] 0.99 | 67 |
| 19 | 2.07e-4 | 43 | 0.83 (0.25) | 7 | 0.018 | 5.6 | — | tage[core] 1.00 | 57 |

(Every temperature: `stuck` 0; divergences 0 except 45, 20, 24, 21, 7 at
T2, 6, 11, 16, 19; slowest-summary r 0.99–1.00 throughout.)

Reading:
- The conservative step size works: ε settles at 0.015–0.02, mostly no
  divergences, no persistently failing particles.
- The prior-proposal moves keep `found` at 128 through T10 and > 100 to T14.
  Once their acceptance falls below 1% (T17), `found` drops 95 → 83 → 70 →
  52 → 43 (15–25% per temperature), as in attempt 3, despite twice the HMC
  moves and the higher ESS target.
- The movement diagnostic shows why: the HMC moves barely change the
  physical regional means (correlation before/after 0.99–1.00 every
  temperature, i.e. ~0.14 population sd of movement per temperature in the
  slowest summary, ~50 temperatures to decorrelate), while reweighting
  removes ~10% of the population per temperature. Without the prior
  moves, selection alone acts on those directions.
- This happens at β ≈ 2e-4, C ≈ 5: ~8.5 e-folds of β, most of the
  constrained directions, still ahead.
- Cost: ~67 s per temperature with 10 prior-proposal rounds, 57 s after
  they switch off (10,368 gradients per temperature; ≈ 4.8–5.5 ms per
  gradient with the trimmed grid).

**Conclusion of the pilot (2026-10-03).** Keeping the population diverse
would need per-temperature movement in the slow summaries comparable to the
per-temperature selection, i.e. trajectories several to ~50× longer, at
~1 min per temperature and likely hundreds of temperatures to go; together
with the large run-to-run scatter of SMC region weights seen in the toy
(×4 with 128 particles), tempered SMC is not competitive with the regional
NUTS workflow on this problem and GPU. Production keeps separately reported
regions (restrained integration as the manual weighting tool). The prior-
dominated collapse is the binding constraint, not the per-gradient cost; a
cheaper gradient alone would not change the conclusion.

*Toy check of the new moves, and run-to-run scatter of SMC weights*
(`scripts/smc_toy_variants.py`; 4-D prior N(0, 4²I), 3-mode likelihood,
exact masses 0.610/0.296/0.094, log Z −9.752; N = 2000, 9–10 temperatures,
5 seeds per variant):

| variant | mean mass a (sd over runs) | mean log Z (sd) |
|---|---|---|
| base (learned low-rank) | 0.639 (0.044) | −9.669 (0.120) |
| prior moves | 0.632 (0.054) | −9.681 (0.168) |
| basis metric | 0.600 (0.096) | −9.778 (0.210) |
| both | 0.596 (0.062) | −9.773 (0.132) |

No variant is biased (all means within 1.5 standard errors of exact). But a
single run's mode masses scatter by 0.04–0.10, versus ~0.01 for 2000
independent draws: once modes separate, nothing moves particles between
them and their counts random-walk under resampling. The single-run tests
had passed by luck; they now check the mean of 5 runs. **Implication for
the pilot:** the scatter grows with the number of temperatures after the
regions separate and falls only as 1/sqrt(N). With 128 particles (×4 the
scatter) and likely hundreds of temperatures after separation, one run's
region weights may be nearly uninformative; region probabilities need
several independent runs, and their spread is the uncertainty. The pilot
can still measure cost and move quality.

*Attempt 2, temperatures 4–8* (same run): β 3.0e-6 → 1.6e-4 at Δln β
2.1 → 0.64 per temperature; `found` 56 → 38; acc 0.69, 0.53, 1.00, 1.00,
0.52 with 59, 84, 1, 0, 123 divergences; C 0.5–2.3 (≪ D_eff/2 ~ 10⁴: still
prior-dominated, so `proj` 16–45 is not yet meaningful); 60 s/temperature.

*Superseded: learned low-rank metric (as written before attempt 2)*
(`mass="lowrank"`, the default for attempt 2; now only for D ≤ N/2). Inverse mass
D^½ (I + V(Λ − 1)Vᵀ) D^½, re-estimated every temperature from the
reweighted particles: V, Λ are the top `mass_rank` (default min(32, N/4))
principal components in D-scaled units, D the per-coordinate variance left
after removing them. Collective wide directions (map levels, smooth modes,
gaps between regions) get the population scale, texture its own. Momentum
draws, kinetic energy and M⁻¹p are exact in O(D·k); two SVDs of the
128 × 23,805 population per temperature. The step-size cut after a
collapsed acceptance is now up to 4× per temperature (was 2×). Progress
bars: one over the particles of each temperature, one for the time budget
with the projected hours still needed. Pilot restarted with a 2 h budget
first; continue (resume) only if `proj` × s/temperature fits the remaining
budget.

**Expected temperature count (Gaussian heuristic; to be measured).** With
ESS target f, each temperature advances ln beta by sqrt(-ln f)/sqrt(C), with
heat capacity C = beta² Var(log L) ≈ D_eff/2 once the likelihood dominates.
For D_eff ~ 10⁴ that is ~200 temperatures per e-fold of beta (f = 0.8), and
prior-to-posterior contraction of 10–100× per direction needs ~5–9 e-folds:
~1,000–2,000 temperatures, i.e. 1–2 days at 128 particles × 41 gradients ×
16 ms, against the 100–300 in the illustrative table. The log prints C and
the projected remaining count (`proj`) at every temperature; that column,
not the early beta progression, decides go/stop.

**Protocol and recorded outputs.**

1. Verify the SMC weighting/tempering implementation on a tractable distribution
   with unequal known mode masses. Check that batch size changes do not alter
   the inferred probabilities beyond Monte Carlo uncertainty.
2. Preserve current warmups and samples. On the same scientific target, compare
   regional NUTS and SMC under the existing ~10 h per-run budget. Count setup
   and any final NUTS refinement. Report both a from-scratch comparison and the
   remaining-cost comparison for the current fit; completed warmup is already
   paid for. If SMC cannot reach beta=1 within budget, checkpoint it and report
   incomplete tempering, not posterior samples. Early temperature progression
   need not predict the cost of later stages.
3. Log temperature, incremental and accumulated log normalizer estimates,
   pre-resampling weight ESS, resampling events/ancestry, region occupancy,
   acceptance/divergences, step size, leapfrog and gradient counts, peak GPU
   memory, and wall time. Save final particles, weights, random state, target
   configuration and transforms so the run can be reproduced or resumed.
4. Define regions using physical summaries, not chain identities; include
   unclassified/new regions rather than forcing every draw into the three
   known groups. Estimate each regional probability by summing final normalized
   particle weights in its region. Compare conditional mass, age, dust,
   metallicity and any AGN summaries, maps and predictions against equilibrated
   regional chains. NUTS supplies conditional checks, not ground-truth odds.
5. If the pilot is feasible, validate with at least three independent SMC runs
   and a larger population (initial comparison: 128 versus 256 particles).
   Check regional-weight and summary stability, ancestry loss and sensitivity
   to rejuvenation effort. Charge these validation runs explicitly. An absent
   region is not evidence of negligible probability without these checks;
   neither high acceptance nor reset weight ESS after resampling demonstrates
   independent, well-explored particles.

**Decision criterion.** Compare uncertainty in regional probabilities and in
the same scientific summaries per total GPU hour. Set the required precision
before the comparison; use the regional NUTS results to benchmark conditional
precision (the earlier slow-summary target was ESS ~100), not raw draw counts.
Reaching beta=1 with 128 descendants is not equivalent to 128 independent
posterior draws. Adopt SMC alone only if both global weights and required
summaries are stable at the available budget; use SMC plus regional NUTS if
weights stabilize but conditional summaries need refinement. If weights remain
unstable or compute exceeds budget, retain separately reported regions and
targeted restrained integration as the manual weighting option. Production
defaults remain unchanged until this test provides evidence.

References: [BlackJAX adaptive tempered SMC](https://blackjax-devs.github.io/blackjax/_modules/blackjax/smc/adaptive_tempered.html);
the earlier population-method screens and failed references are in
`nuts_geometry_investigation_full.md`, §10, “Population-method screens”.

## Saved files (server)

| file | contents |
|---|---|
| `overnight/real_prep.npz`, `overnight/mock_prep.npz` | MAP results, reference, `mass_chol`, S, Lanczos spectrum |
| `overnight/prod_*.npz`, `ctrl_*.npz`, `mock_*.npz` | chains (samples, steps, acceptance, slice statistics) |
| `overnight/mock_data.npz`, `overnight/log.txt` | mock fluxes and truth; run log |
| `theta_best.npy`, `theta_ref.npy`, `mass_chol_ref.npy`, `S_coarse_ref.npy` | notebook-era optimum, reference and preconditioner |
| `pilot4_*.npz`, `restrained_*.npz` | four-chain pilot; restrained feasibility test |
