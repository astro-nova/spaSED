# Global posterior sampling for the 2D fit: full record (archived 2026-10-03; current summary in mcmc_investigation_new.md)

## Current development decision (2026-10-03; supersedes older work orders)

**Build and test one adaptive global posterior sampler. Do not first require a
demonstration that cold NUTS cannot mix.** The current candidate is non-reversible
replica exchange with the existing local kernels. This is a development decision,
not a claim that replica exchange has already been demonstrated to be efficient.
The user does not want image-specific region labels, hand-chosen connecting
coordinates, separate regional runs, or subsequent manual weighting of regions.

Multistart, emulator validation, preconditioner construction, and dispersed-start
cold chains can supply initial states, geometry, and diagnostics. A cold-chain
check is optional validation, not a gate that decides whether to implement the
global sampler. Agreement in monitored summaries does not establish unimodality
or complete exploration. Persistent disagreement may reflect slow relaxation,
poor geometry, or distinct modes; it does not identify which by itself.

**Next deliverable:** the replica-exchange driver (`spased/fitting/jax_pt.py`,
not yet implemented at this decision), with reference refresh, tempered local
updates, alternating even/odd exchanges, warmup adaptation, frozen production
settings, checkpoints, and diagnostics. Exchanges must use consistent density
and coordinate conventions and rebuild temperature-dependent cached states;
different temperature-specific transforms cannot exchange raw coordinates
without accounting for their meaning.

1. Verify correctness on tractable targets, including a multimodal target with
   known region probabilities. These are checks of implementation, not evidence
   that the galaxy problem will be easy.
2. Run a bounded full-ladder pilot on both galaxy images using the same adaptation
   rules. Temperature-specific kernel benchmarks and emulator/reference support
   checks are part of this work, not a new sequence of cold-chain decision gates.
   Reuse completed validation unless configuration changes or an unresolved
   failure gives a concrete reason to repeat it.
3. Assess exchange communication, local relaxation, and posterior exploration
   and precision across independent runs. Round trips alone are insufficient.
   If the budget cannot meet these criteria, report the unresolved bottleneck;
   do not silently replace the goal with separate regional NUTS runs.

The reference must cover the target's support. Unsupported priors/components
require explicit implementation or another valid reference, not silent changes
to the scientific prior. Automatic adaptation may differ between images; its
rules and validation criteria should be shared rather than manually tuned per
image. No finite run can certify that all posterior regions have been found.

Older statements below recommending "cold chains first", deciding whether global
sampling is needed from a beta=1 check, or accepting unweighted regional sampling
as the final workflow are historical and superseded by this decision. Their
measurements remain useful.

Status 2026-10-03. Consolidates the main results of
`archive/nuts_geometry_investigation.md` (full record in
`archive/nuts_geometry_investigation_full.md`), two independent method reviews
("Astra" and "Fable"), Astra's critique of the first version of this plan
(§4), and a proposed way forward. All runs: GTX 1080 Ti, float32, every
stellar-population parameter spatial and free.

## 1. What we know

### Problem

- 69×69 model grid, 10 bands (CASTOR uv/u/g, Roman F087–F213), 5 spatial
  parameters per pixel (logmass, tage, tau, logzsol, dust2; delayed-tau SFH):
  ndim = 23,805. TopHat priors through a sigmoid bijection, θ-space GMRF.
- Two fits appear below. The **historical fit** (λ ≈ 100/95/46) produced
  the two-region and restrained-sampling results. The **current fit** (λ = 30
  for logmass/logzsol/dust2, 137 tage, 183 tau; no dust emission) produced
  the SMC results, and earlier showed three persistent regions after warmup
  (no chains saved).

### Within a region: geometry solved, slow tails remain

- Saturated NUTS trees came from curvature that adds up over many pixels
  (smooth GMRF-held modes, PSF coupling), invisible to per-pixel blocks
  (Lanczos cond ≳ 4850). Fix: coarse-grid correction T on 5×5 patches in
  front of `mass_chol`, built at the Jacobian-adjusted mode: cond ~120, 0%
  saturation, ~127 leapfrog steps, acceptance 0.80–0.87, valid in both
  regions (historical fit).
- Collective slice moves (constant shift and radial rings per parameter)
  give ~2× ESS/h on the slowest regional summaries.
- Still slow: regional means of tage, logzsol, logmass mix at 0.03–0.05
  effective samples per draw; outskirts need ≥ 1000 warmup iterations to
  settle from the reference. Long-run convergence of these summaries is not
  established, and the historical results have not been re-checked on the
  current fit.
- Gradient cost (log posterior without sampler transforms): 21.9 → 15.9 ms
  (exact SSP split by age), 8.0 ms with the fit grid trimmed to the
  filters' rest-frame range (598 of 1932 wavelengths; photometry changes
  ≤ 7×10⁻⁴ σ; direct timing 2026-10-03), 3.0 ms with the photometry
  emulator. The remaining ~3 ms is PSF convolution, resampling, prior and
  transforms.

### Between regions: unsolved

- Historical fit, two regions:

  | | region A | region B |
  |---|---|---|
  | tage (core/mid/outer) | 1.64 / 1.45 / 1.33 Gyr | 7.75 / 7.85 / 7.86 Gyr |
  | dust2 (core/mid/outer) | 1.77 / 2.01 / 1.96 | 0.61 / 0.34 / 0.28 |
  | physical lnP at the mode | | ≈ +1,500 vs A |
  | log-Jacobian at the mode | | ≈ −8,000 vs A |

  B was found only because a chain started at the best MAP. A → B
  crossings occurred twice, B → A never. The lnP and Jacobian rows are
  pointwise values at the modes; they say nothing definite about the
  integrated regional odds (density and volume terms can cancel).
- **Discovery is limited by the starts:** a region is found only if some
  optimum or chain start lies in its basin, and nothing says how many starts
  are enough. Current fit, 2026-10-03: `run_multistart_optimize` with 10
  starts gave **10 distinct optima, each hit once** (f₁/n = 1: no
  saturation at all), spanning 3,628 nats. The best two are 24 nats apart
  and differ mainly along the delayed-τ ridge (tage[mid] 5.1 vs 8.2 Gyr,
  tau[mid] 2.8 vs 1.4); others differ in dust2[outer] (0.09–2.9) and
  logzsol. How many of these are separate posterior regions is untested.
- **Weights:** fitted maps between regions (EXP/BAR) disagreed by
  thousands of nats; Laplace estimates likewise. ln(Z_B/Z_A) was only
  bracketed to [−4,076, 5,928].
- **Restrained sampling** along s = tage[outer] passed a feasibility test:
  one window at the midpoint (κ = 3.5×10³, 150 draws, ~15 min before
  trimming) was localized; chains started from A and from B reached the
  same conditional distribution in every other summary (so one collective
  variable sufficed at that point); the mean force was stable (−292 ± 5
  nats/Gyr); the endpoint correction was feasible. The mid-age states fit as
  well as B once the other parameters relaxed. This establishes local
  feasibility at one point, not equilibration along the whole path or in
  the current fit. The full grid was not run.
- Pipeline decision so far: detect regions and report them separately.

### Tempered SMC pilot: negative (current fit)

- Exact independent prior draws now exist: each TopHat × GMRF map is drawn
  by rejection on the zero-mean DCT Gaussian plus a uniform level (128 draws
  in 0.4 s; RadialAGNPrior maps by truncated normals given the centre).
  Prior-only NUTS had failed (split R-hat 5: map levels random-walk).
- Four tempering attempts. The step-size/metric problems were fixed (a
  fixed 45-direction smooth-mode basis plus a conservative step rule; a
  metric learned from 128 particles in 24k dimensions was mostly noise).
  Independence-Metropolis moves from the exact prior kept the population
  diverse while they still accepted (β ≲ 10⁻⁴).
- The binding failure: HMC moves leave the regional means correlated at
  r = 0.99–1.00 per temperature (~0.14 population sd of movement), while
  reweighting removes ~10% per temperature. Once the prior moves stop,
  lineages collapse (128 → 43 within 5 temperatures) at β ≈ 2×10⁻⁴, C ≈ 5,
  with ~8.5 e-folds of β still ahead. Doubling the moves did not change r.
- Toy check: single-run SMC mode weights scatter 0.04–0.10 even with 2000
  particles (no bias detected over runs), because separated modes
  random-walk under resampling.
- Kept from the pilot: exact prior draws, wavelength trimming, the
  `log_prior`/`log_likelihood` split, physical-summary movement diagnostics.

## 2. The two reviews

### Where they agree

- The observed region differences suggest a useful **low-dimensional
  description** in collective variables (CVs): regional levels of age,
  dust, metallicity and mass, coupled to thousands of small spatial
  adjustments. Annular means are a hypothesis for those CVs; they can miss
  non-annular spatial branches.
- SMC failed for lack of movement in those summaries, not for gradient cost.
- CV-based free-energy methods (restrained sampling along a path between
  regions) are the strongest near-term route to **weights** of known
  regions; their weakness is **discovery** along unmonitored directions.
- A profile density (optimize the rest at fixed CVs) misses the volume
  term; Laplace/INLA weights cannot be trusted here.
- A cheaper surrogate forward model with delayed acceptance is a cost
  reducer, not a solution to multimodality.
- Exact reweighting/acceptance must always be against the original
  posterior; no fixing or sharing parameters.

### Where they differ

| question | Astra | Fable | assessment |
|---|---|---|---|
| Global sampler | Replica exchange with collective moves is the first choice; redesigned SMC (collective updates, transport) second | Temperature ladders pay per dimension, like SMC; use CV methods instead | Neighbouring temperatures overlap for Δβ ~ β/√C (Δ ln β ~ 1/√C, C = β² Var_β log L), so the ladder length is ~∫√C d ln β. C(β) is measured only to β ≈ 2×10⁻⁴ (C ≈ 5); if C reaches 10³–10⁴ near β = 1, a temperature ladder likely needs hundreds of replicas (estimate). Collective moves improve mixing within a temperature but do not reduce the overlap requirement; a ladder in a CV bias or other auxiliary path changes it. Open question, tested in step 3 |
| Umbrella windows | Replica-exchange umbrella sampling with MBAR | Mean-force integration (TI) needs far fewer windows | TI centres need not overlap, a real advantage. With the measured force (~300 nats/Gyr) and κ ~ 10³, an overlapping umbrella grid would be dense (window width ~0.02 Gyr), but that depends on the restraint chosen and on how the force varies. ~10–20 TI centres is an initial grid to refine where the force changes quickly, not a validated requirement. Exchanges between narrow, barely overlapping TI windows contribute little |
| INLA idea | Conditional Laplace for (c, r) as proposals, MH-corrected against the posterior | Per-pixel branch catalog + profile scan over CVs for discovery only | Complementary: the scan finds basins and CVs; conditional-Gaussian proposals are a later accuracy project |
| Surrogate | #9, cost reducer | #1, enabler: a per-pixel 4-D photometry table makes gradients ≪ 1 ms (estimate) and batching real | Both are hypotheses until speed and accuracy are measured; the emulator is now built (§3) |
| Flows | Structured flow over CVs + conditional residuals as MH proposals | Not at 24k dimensions | Structured variant plausible later; needs a discovery mechanism first |
| Nested sampling | Over CVs after marginalizing the field | Not in full dimension | Agree on full dimension; the CV version needs an accurate marginal, which we lack |
| Crossing kernel | Nonequilibrium candidate MC; tempered transitions | Tempered transitions along the CV path | Same family. Not required for comparable masses if reliable weights exist (weighted combination of converged regional samples); useful for discovery and as an independent check |

### Fable points that need correction or qualification

- **Reparameterization onto observables:** with Υ = M/L(φ), log L = log M −
  log Υ(φ) is triangular with unit Jacobian, so sampling in log L can be a
  pure reparameterization that keeps the original prior on logmass (the box
  becomes φ-dependent bounds on log L, still an exact bijection). Moving the
  prior onto log L would be a separate modeling decision and is not needed.
  Mass-weighted age as a replacement for tage needs the Jacobian
  ∂t_mw/∂tage. "Regions A and B have the same log L maps" should read
  "nearly the same".
- **Domain walls:** an abrupt age jump costs ~290 nats per edge (tage,
  λ = 137, Δ = 6 Gyr), but a smooth transition over w pixels costs ~290/w
  per edge along it. Mixed regions (e.g. core in one branch, outskirts in
  another) are therefore possible; "regions switch only galaxy-wide" is
  too strong. The current fit's three regions may be of this kind.
- The emulator speed (≪ 1 ms per gradient) is an estimate.

### Dominance is a hypothesis, not a result

The scales in the historical fit are large (Δ lnP ~ 1,500 and Δ log-Jacobian
~ 8,000 at the modes, mean force ~300 nats/Gyr at one point). One region may
well dominate by hundreds of nats, but none of these numbers is the
integrated odds: pointwise density and volume terms can cancel, and a large
force at the midpoint does not fix the integral along the path. Even strong
dominance over the known regions says nothing about undiscovered ones. So
the plan does not make global exploration conditional on dominance, and the
rule for neglecting a region is stated in terms of a measured ΔG with its
error and a tolerated omitted probability (step 2). Which region wins may be
decided by prior volume in thousands of prior-dominated outskirt pixels
rather than by the fit in the core; that is a property of the prior worth
examining before trusting the winner.

## 3. Earlier proposed way forward (historical; see current decision above)

Two routes stay open in parallel: restrained integration to **weigh** the
regions found, and a bounded test of collective movement for **global
exploration**. Discovery diagnostics feed both.

**Step 0. Measurements (≤ 1 h).** Direct gradient timing with and without
trimming, and with the emulator. Confirm the current fit's regions exist
(short chains from distinct optima, `compare_chains`).

**Step 1. Expanded discovery and saturation diagnostics (hours).**
- Multistart from many exact prior draws (e.g. 32–64), staged L-BFGS on the
  Jacobian-adjusted density (the density chains sample). Cluster optima by
  regional summaries. Plot the number of distinct regions against the number
  of starts n, with the Good–Turing missing-mass estimate f₁/n (f₁ = regions
  hit exactly once): the probability that **another start of the same
  procedure** reaches an unseen basin. This measures the discovery
  procedure's coverage, not the posterior mass outside the known regions; a
  region with substantial mass can have a small optimizer basin.
- CV choice, automatic: the directions in regional-summary space (annular
  means of all parameters) that separate the optima found (e.g. LDA or the
  leading difference directions). Summaries derived from known regions can
  miss regions that differ along other directions.
- Conditional scan on a coarse 2-D grid of those CVs (restrained L-BFGS,
  warm-started from neighbours, Jacobian-adjusted): a map of basins in CV
  space, catching mixed or intermediate regions the starts missed. For
  discovery and path-finding only; its values are not weights.

**Step 2. Weights between the regions found (hours per pair).**
- Restrained thermodynamic integration along the CV path between basins:
  an initial grid of ~10–20 centres, refined where the mean force changes
  quickly or windows disagree; dragged from both ends (hysteresis check),
  mean force from each window with batch-means errors, endpoint
  corrections; all parameters free. Output: ΔG ± error.
- Optional "release" test: drop the restraint from mid-path windows and see
  which basin unrestrained chains fall into (cheap consistency check).
- Use: with ΔG and its error, either combine the converged regional samples
  with those weights, or neglect a region when its weight is below an
  explicitly tolerated omitted probability (chosen per analysis, not a
  universal ΔG threshold). Report alternatives and their ΔG either way.

**Step 3. Bounded collective-movement test (in parallel with 1–2).** Not
conditional on dominance. At one or two fixed intermediate temperatures (or
fixed CV bias), from dispersed starts at equal compute, measure
physical-summary decorrelation per unit time for NUTS + collective moves
(map levels, low modes, coupled age–dust–mass directions, exact-prior
independence proposals). This is Astra's validation protocol; it decides
whether replica exchange / redesigned SMC is worth building, and should be
time-boxed. Tempered transitions / NCMC along the CV path as a single-chain
crossing kernel are the follow-up if movement is the limit.

First kernel (2026-10-03, built in `spased/fitting/jax_transport.py`, not yet run on the fit): **ridge-transport moves.**
Per pixel, tabulate with the emulator the curve along which tau, logzsol,
dust2 and logmass compensate a tage change at fixed pre-PSF photometry
(the young-dusty ↔ old-clear and delayed-τ degeneracies). With a smooth
spatial pattern φ, s = φ-weighted tage offset and g(s) the map with every
pixel moved along its ridge, the move x′ = x + g(s+δ) − g(s) keeps the
current texture deviation, has s(x′) = s + δ and Jacobian determinant
exactly 1 (matrix determinant lemma), so MH or slice sampling in δ is exact
for any ridge quality; a poor ridge costs acceptance, not bias. One move
traverses the ridge in ~5–10 forward evaluations. Test: chains from the
distinct optima at β = 1, then fixed β = 0.1, 0.01, 0.001 if needed; count
region crossings both ways. Crossings at β = 1 → occupancy gives weights
directly; only below β* → PT/SMC with ridge moves on a ladder β* → 1; none
→ the ridge is not the transition path (fall back to TI / NCMC with
relaxation). Risk: pixels that must switch branch individually.

Implementation as built: directions are found automatically
(`find_degeneracies`: per-pixel photometric Fisher soft directions per
annulus, plus a per-pixel multistart branch catalog), for whatever free
per-pixel parameters the model has; ridges by predictor-corrector
continuation on pre-PSF photometry with data-information weights
(`build_ridges`); moves = ridge × pattern (whole map, radial hats). The 1-D
update along the orbit is a Gibbs step on a random lattice (spacing
log-uniform, window of 17 points with the current one at a random position,
draw ∝ density), not slice sampling: stepping-out stops at a barrier, the
lattice can jump across one. Two degeneracies give two ridge families;
coupled ones can be added as a combined direction. `run_jax_nuts` gained
`transport_moves`, `beta` (fixed-temperature runs) and
`record_log_likelihood` (C(β) via `heat_capacity`); `region_occupancy`
labels draws by nearest known optimum. Tests: `tests/test_transport.py`
(map exactness, invariance on a curved bimodal toy with a deliberately
wrong ridge, scene smoke test).

**Result (2026-10-03, current fit): fixed-ridge transport fails on posterior
draws.** Ridges (5 directions found automatically, all tage–tau(–logzsol,
dust2) combinations, plus a per-pixel branch along +tau −tage +logzsol with
100% support) preserve each pixel's pre-PSF photometry to ~10⁻⁶ χ² per pixel
at the reference. A first chain with transport moves moved < 0.5% of 1,000
attempts. `transport_move_costs` per posterior term:
- At the reference: likelihood and GMRF changes small and antisymmetric (the
  slope; the reference is the Jacobian-adjusted mode), nothing outside the
  box — the move itself is correct.
- At NUTS draws 200 iterations from the reference: likelihood −14 to −40
  nats at δ = ±0.01 prior scales, hundreds at ±0.05, quadratic on both
  sides (a well ~0.002 prior scales wide along the ridge); 1–13 pixels pushed
  outside the box at δ = 0.01 (draws sit at bounds). GMRF terms ≤ a few nats.
- Reason: a draw differs from the reference by ordinary posterior texture in
  every pixel; the ridge compensation is exact only on the ridge, and the
  small per-pixel mismatches add up over 4,761 pixels. My first hypothesis
  (GMRF roughness) was wrong.
- Consequence: collective moves must follow the degeneracy from the current
  state (state-dependent maps with exact per-pixel Jacobians and a
  reversibility check, or NCMC with field relaxation). Fixed-ridge transport
  is not pursued further. The degeneracy finder (`find_degeneracies`) stays
  useful as a diagnostic.

**Batching with the emulator (2026-10-03):** vmapped gradients of the full
log posterior (GMRF included), 69×69: 3.20 ms per chain at B = 1, 1.11 at
B = 4, 0.62 at B = 16, 0.52 at B = 64 (6.2× throughput). With the exact
model it was 7.8 → 6.3 ms (B = 4, OOM at 16). Population methods (replica
exchange, SMC with many particles, many dispersed chains) are therefore
several times cheaper than at the SMC pilot, before lockstep losses in
batched NUTS.

**Step 4. Speed: photometry emulator** (`spased/models/photometry_emulator.py`;
first version built and validated on the current fit 2026-10-03, redesigned
the same day, see §5).
- **Accuracy (first version, current fit):** random points |Δ ln flux|
  median ~10⁻⁵, p99 0.1–0.8%, max 4% (castor_uv); at all 10 multistart
  optima (spanning 3,628 nats) ΔlnL between −0.42 and +0.09 and max |Δ|/σ
  ≤ 0.065. The ε variation across regions is < 1 nat.
- **Speed:** gradient of the log posterior 8.0 ms exact → 3.0–3.2 ms with the
  emulator (the rest is PSF/resampling/prior). Batched (vmapped) gradients:
  3.20 ms per chain at B = 1, 1.11 at B = 4, 0.62 at B = 16, 0.52 at B = 64
  (6.2× throughput); the exact model gives only 7.8 → 6.3 ms (B = 4) and
  runs out of memory at B = 16. So the emulator's main gain is batching:
  many chains / replicas / particles per GPU.
- **Proposal vs target:** with the emulator attached the sampler targets the
  emulator posterior. Exact results: importance weights exp(lnL_exact −
  lnL_emu) per draw (`emulator_log_weights`; one exact forward evaluation per
  kept draw; sd(log w) on the actual draws is the check). Delayed acceptance
  only matters if that sd turns out large.
- **Validation** (`validate_photometry_emulator`): random points with every
  free parameter drawn over its prior box, plus ΔlnL and max |Δ|/σ at given
  θ; check ΔlnL at θ from every region (its variation is what matters).
- Observable reparameterization (log L, keeping the logmass prior) remains a
  further option.

**What each step decides for the pipeline:** step 1 whether random-start
discovery saturates for the procedure used and which CVs are generic; step
2 whether integrated region weights are lopsided, and how to combine or
neglect regions given their errors; step 3 whether a global sampler with
collective moves can move between regions at affordable cost; step 4
whether cost limits 100×100 fits.

**Not pursued:** full-dimension nested sampling, temperature-only
tempering/PT without collective moves or an auxiliary path, full-space
mode-jump maps, ensemble (stretch) samplers, unstructured flows,
Laplace/INLA weights.

## 4. Astra's critique of the first plan version (2026-10-03), adopted

- Good–Turing measures optimizer coverage, with denominator = number of
  starts (corrected in step 1).
- Dominance by hundreds of nats was asserted from pointwise values; now a
  hypothesis (§2), and global exploration is no longer conditional on it.
- PT spacing is Δβ ~ β/√C, not 1/√C; collective moves don't remove the
  overlap requirement (table corrected).
- TI centre count is an initial grid, not a requirement (table, step 2).
- The emulator changes the target unless used inside delayed acceptance;
  validate the ΔlnL variation across regions and paths (step 4).
- Smaller: "few CVs" softened; "within a region: solved" qualified; toy SMC
  "no bias detected"; log L reparameterization keeps the original prior;
  comparable masses need reliable weights, not necessarily a crossing kernel.

## 5. Photometry emulator redesign (done 2026-10-03)

Audit of the spectral components found the first version (one dense table
over all non-mass free parameters, mass the only amplitude) could not handle:
absolute AGN normalizations (`log_lagn_5500`, `log_ltorus`,
`log_lhbeta_agn`, `log_lhbeta_broad`: a second amplitude); continuity /
Dirichlet SFHs (9 axes for prospector-alpha); and it put cubic splines across
the kinks of every table-interpolated parameter other than the stellar
metallicity (DL07 `qpah`/`umin`, `agn_tau`, torus and NDTemplate axes,
nebular gas parameters). AGN stays absolute (spatial amplitude +
RadialAGNPrior); no switch to stellar-relative normalization.

Implemented: flux = Σ_terms Σ_j a_j(θ) T_j(axes), each term an exact
amplitude times interpolated tables.
- `stellar="auto"` (default): if the stellar light depends on ≤ 4 parameters
  besides mass (delayed-τ: tage, tau, logzsol, dust2), one table with the SFH
  parameters as axes (fast, 3 ms). Otherwise (or `stellar="basis"`): exact
  SFH weights per SSP age or bin (`SSPStars.basis_amplitudes`) × tables over
  metallicity nodes (the stellar model's own rule) and dust etc., grouped by
  which parameters each age's light depends on, plus a young-window SFR term
  for nebular and young-star emission. Any SFH works; costs an SFH integral
  and ~n_age lookups per pixel (about the exact model's speed on this fit).
- One term per absolute amplitude parameter (AGN), with its own axes.
- Each term's axes are measured (5% steps of the prior box at random
  points), linearity in each amplitude is checked (e.g. Baldwin broad lines
  are refused), linear-in-flux breakpoints come from every component's
  `interpolation_nodes()`.
- Still refused: free zred, spectral parameters declared shared, Baldwin
  broad lines, fixed spatial parameters varying across pixels.
- Tests: `tests/test_photometry_emulator.py` (both stellar modes, an absolute
  AGN disk as a separate term). Not yet run on an AGN fit.

## 6. Earlier plan assessment (2026-10-03; historical)

- Fixed-ridge transport (step 3's first kernel) fails on real draws; a
  collective move would have to follow the degeneracy from the current state
  (state-dependent map + exact per-pixel Jacobians + reversibility check, or
  NCMC with field relaxation). Not pursued for now.
- Batching changed the cost picture: with the emulator, 16–64 chains cost
  0.5–0.6 ms per chain per gradient. Population methods that were too
  expensive at the SMC pilot are worth reconsidering: replica exchange (a
  ladder of β, or of a bias), SMC with many particles and many more moves per
  temperature (the pilot's binding constraint), and many dispersed chains for
  discovery and convergence checks.
- Needed next: (a) C(β) at β = 1 (Var lnL over posterior draws) and at a few
  intermediate β, to size a temperature ladder; (b) batched NUTS (vmapped
  chains with the existing transforms; measure the lockstep loss); (c) then a
  bounded replica-exchange or SMC test on the current fit, and the AGN host
  (whose chains never mixed) as the discriminating case.
- Discovery (step 1) and restrained integration (step 2) are unchanged.

**C(1) measured (2026-10-03):** Var lnL over the last 100 warmup draws of a
chain at the reference: C(1) ≈ 635 (sd lnL 25), i.e. √C ≈ 25 replicas per
e-fold of β near β = 1. With the pilot's C ≈ 5 at β ≈ 2×10⁻⁴ and a power law
in between (C ∝ β^0.57, a guess), ∫√C d ln β ≈ 80 replicas from 2×10⁻⁴ to 1,
plus ~10 hotter: **~90 replicas** (more where C peaks at region switches; an
adaptive ladder places them). At 0.5 ms per chain per gradient (B = 64) and
~275 leapfrog steps, ~12 s per sweep (~25 s with lockstep losses).

**Proposed global sampler: non-reversible replica exchange with the prior as
reference** (Syed et al. 2021). β = 0 replica = a fresh exact prior draw every
sweep (`draw_exact_prior`), so the hot end mixes perfectly and prior draws
travel down the ladder by swaps: discovery does not depend on optimizer
starts, and the β = 1 replica's region occupancy gives the weights. Batched
NUTS per replica (same transforms as the regional chains), deterministic
even/odd swaps, ladder adapted from swap rejection rates. Unlike SMC there is
no selection, so slow within-temperature mixing of regional means costs time
but does not collapse diversity. Build order: batched NUTS (measure the
lockstep loss), then the replica-exchange driver; test on the current fit
(round trips, occupancy reproducible across seeds), then the AGN host.

**Astra's refinement, adopted (2026-10-03):** before any ladder, a batched
fixed-temperature exploration test. Four dispersed starts (the most
different multistart optima) at each of β = 1, 0.1, 0.01, 0.001 (exploration
probes, not a ladder), existing preconditioned NUTS + slice moves, the full
spatial prior, adaptation per chain, a 1–2 GPU-hour cap. Question: at which
temperature, if any, do chains from different starts explore the same
distribution of the regional summaries (`compare_starts`: split R-hat across
starts per β, per-chain means)? Record wall time, leapfrog counts, lockstep
efficiency and divergences; if lockstep losses are large, compare
randomized-length HMC with lengths from the NUTS runs. Then: if some β mixes,
connect it to β = 1 with temperatures chosen from measured overlap (adapted in
warmup, frozen for production); success = configurations travel the ladder,
change physical state and return, with region occupancy agreeing across
independent runs (swap rates or round trips alone are not enough). If even
warm chains stay separated, the obstacle is movement (coordinates, auxiliary
path or NCMC). Corrections: Var lnL within a trapped region is not the global
heat capacity (report per branch, check actual exchange overlap); emulator
importance weights correct the approximation only on adequately explored
draws (check weight concentration and Monte Carlo error, not only sd log w),
and cannot repair missing regions. Built: `run_batched_nuts` /
`compare_starts` (`spased/fitting/jax_batched.py`); `beta=` for
`estimate_gn_block_diag_imm_fast` and `estimate_coarse_correction`
(per-temperature preconditioners).

**Result of the exploration test (2026-10-03, current fit, emulator):** 16
chains (the 4 most different multistart optima × β = 1, 0.1, 0.01, 0.001),
shared β = 1 preconditioner + slice moves, 300 warmup + 700 iterations,
97 min (5.84 s per iteration; leapfrog mean 169, max per iteration 513,
lockstep efficiency 0.38; 59 divergences, all in warmup). `compare_starts`:

| β | max R-hat (lnL) | what the chains do | per-chain mean lnL; β × range |
|---|---|---|---|
| 1 | 1.05 (1.00) | all four in one region (tage ≈ 5.3 Gyr) | 1860–1862; 2.6 |
| 0.1 | 2.08 (1.83) | two groups: old/clear (tage 5.8, dust2 0.6) vs young/dusty (tage 1.1, dust2 2.0) | −639/−640 vs −1922/−1927; 129 |
| 0.01 | 2.02 (1.28) | same split (tage 6.3–7.1 vs 1.3–1.5; dust2 0.75 vs 2.0) | −8628/−8682 vs −9726/−9826; 12 |
| 0.001 | 1.61 (1.09) | no clean split, levels drift (logmass, tau, tage) | range 5 |

Branch-specific C(β) = β² Var lnL: ≈ 28, 57, 205, 525 at β = 0.001, 0.01,
0.1, 1 (≈ 80 replicas from 10⁻³ to 1 by ∫√C d ln β).

Reading: the young/dusty vs old/clear bimodality is real but lives at
intermediate temperatures, where prior volume keeps the young/dusty branch
alive; at β = 1 it fits ~1,280 nats worse and chains started there left it
during warmup. For this fit the β = 1 posterior is one region among these
starts (the dominance hypothesis, now with direct evidence), so regional
NUTS from dispersed starts suffices; the other multistart optima are local
optima, not regions with weight. At β = 0.001 the remaining non-mixing is
prior-level drift (β·ΔlnL ≈ 5), as expected of NUTS on the box + GMRF
prior. For a ladder, the bimodal band β ≈ 0.01–0.1 needs dense
temperatures (the between-branch lnL gap of ~1,280 enters Var lnL there):
more replicas, not a blocker, since configurations change branch by
travelling to hot temperatures and back, not by crossing at fixed β.
Emulator check on the β = 1 draws (70 per chain, 4 chains): sd(log w) =
0.051–0.060, importance-weight ESS 100% — the emulator posterior is
practically exact in this region. Next: (1) β = 1 chains from exact prior draws (wider than
optimizer optima) as the discovery check for this fit; (2) the same
exploration on the AGN host, whose chains never mixed — the discriminating
case (the redesigned emulator supports its absolute AGN amplitude).

## 7. Earlier status for review (2026-10-03; historical)

**Done and measured today (current delayed-τ fit, 69×69, 10 bands):**

1. **Photometry emulator** (per-run tables, exact amplitudes): accurate on the
   fit's own posterior draws (sd of exact − emulator lnL 0.05–0.06 over 280
   β = 1 draws; importance-weight ESS 100%), so emulator-based runs need no
   delayed acceptance in this region. Gradient 8.0 → 3.2 ms; with batching
   0.62 ms per chain at B = 16, 0.52 at B = 64 (memory 3.6 GB at B = 16).
   Redesigned to be general (stellar basis with exact SFH weights when an SFH
   has many parameters, separate terms for absolute AGN amplitudes); the fast
   single table is chosen automatically for this fit.
2. **Fixed-ridge transport moves: negative.** Correct at the reference, but on
   posterior draws the likelihood well along a ridge is ~0.002 prior scales
   wide (draws differ from the reference by texture in every pixel), and
   draws sit at prior bounds. Not pursued; the degeneracy finder remains a
   diagnostic (all directions found are tage–tau(–logzsol, dust2)).
3. **Batched fixed-temperature exploration** (16 chains: 4 most different
   multistart optima × β = 1, 0.1, 0.01, 0.001; 97 min):
   - β = 1: all four starts converge to **one region** (R-hat ≤ 1.05,
     tage ≈ 5.3 Gyr); young/dusty starts walk out of their basin during
     warmup (it fits ~1,280 lnL worse).
   - β = 0.1 and 0.01: two coexisting branches, old/clear and young/dusty,
     kept apart (R-hat ≈ 2); prior volume sustains the young/dusty one.
   - β = 0.001: no branches, slow drift of map levels (prior-dominated,
     β·ΔlnL ≈ 5).
   - Branch-specific C(β) ≈ 28, 57, 205, 525 at β = 0.001, 0.01, 0.1, 1.
   - Lockstep efficiency 0.38 (mixed temperatures in one batch).

**What this means:**
- For this galaxy the β = 1 posterior appears to be one region; the other
  multistart optima are local optima, not regions with weight. Open check:
  β = 1 chains from exact prior draws (wider than optimizer starts).
- Tempering does not remove prior-driven structure (the prior is not
  tempered); multimodality appears in a band of intermediate β where a
  worse-fitting branch with more prior volume coexists with the best one.
- The AGN host, whose chains never mixed at β = 1, is the discriminating
  case and has not been run with the new tools.

**Proposed next step: non-reversible replica exchange with the prior as
reference** (global exploration; the user's stated goal):
- β = 0 replica = fresh exact prior draw every sweep; batched NUTS (shared
  β = 1 preconditioner, per-replica step sizes) for the others; even/odd
  swaps; ladder initialized from measured C(β), adapted during warmup to
  equalize swap rejection, then frozen.
- Configurations change branch by travelling to hot temperatures and back,
  so no crossing at fixed β is required; the coexistence band only needs
  dense temperatures.
- Size estimate: ~80 replicas for β = 10⁻³ … 1 from within-branch C, +30–60
  in the band β ≈ 0.01–0.1 (between-branch lnL gap enters Var lnL),
  +15–20 from the prior to β ≈ 2×10⁻⁴: **~130–160 replicas.**
- Cost estimate: 30–50 s per sweep (2–3 batches of ~64, lockstep included);
  a round trip ~2× the number of replicas in sweeps → 1.5–2 h; ≥ 10 round
  trips → **overnight per galaxy** (checkpointed). Round-trip rate also
  depends on how fast a state relaxes after a swap — unmeasured.
- Success criteria (Astra): configurations travel the ladder, change
  physical state and return; β = 1 region occupancy agrees across
  independent runs with uncertainties; on this galaxy it must reproduce the
  single β = 1 region while carrying configurations through the band.
- Alternative kept in reserve: region-restricted thermodynamic integration
  over β (weights of regions found at β = 1 without crossing:
  ln Z_k = ln Π(R_k) + ∫ ⟨ln L⟩_{β,k} dβ, prior masses from exact draws).

**Questions for review:**
1. Is ~130–160 replicas a credible ladder size, given that C(β) was measured
   per branch at four temperatures only? Would a short pilot ladder (e.g.
   32 replicas over the band only) be the better first measurement?
2. Within-replica relaxation: is one NUTS transition per sweep enough, or
   should the local kernel run several (or fixed-length HMC for lockstep)?
3. The β = 1 preconditioner for all replicas, or per-temperature
   preconditioners (`beta=` in the GN and coarse estimators) for the hot
   end?
4. Should the AGN host's β = 1 dispersed-start check come first, since this
   galaxy may not need global sampling at all?

## 8. Development brief (agreed 2026-10-03, after Astra's review of §7)

**Goal:** one automatically adapting global inference procedure that runs
unchanged on every image. Regional sampling and restrained / region-restricted
integration are diagnostics and validation, never required manual steps.
Different images get different numerical settings *from the same rules* (as
NUTS adapts its step size); any fix that is specific to one image counts
against the method.

Corrections to §7 adopted from the review: max R-hat 1.05 is incomplete
convergence (extend chains, check bulk/tail ESS of the slow summaries);
"the other optima are not regions with weight" → "the tested cold starts
reached one common region; additional regions and their masses remain
unresolved"; 130–160 replicas is an engineering starting estimate, not a
prediction (branch-specific C at four β cannot characterize the between-branch
communication barrier); "the band only needs dense temperatures" is too
optimistic (NRPT has an intrinsic communication barrier Λ that extra replicas
do not remove); the round-trip forecast was idealized (2N sweeps assumes no
rejections; measure the round-trip rate instead of promising overnight);
importance-weight ESS ≈ 100% says nothing about the sampling ESS of the
correlated draws.

**Design: adaptive non-reversible replica exchange (`jax_pt.py`, to build).**
1. *Reference distribution* (β = 0): exactly sampleable, refreshed every sweep.
   Exact prior draws when the prior is TopHat × GMRF (+ RadialAGNPrior given
   the centre, free centre included). Otherwise a box-GMRF reference with the
   prior's support and smoothing, with the true prior/reference ratio
   tempered together with the likelihood (the path reference → posterior does
   not have to start at the prior). The unmixed prior-NUTS fallback is never
   used silently; the procedure reports which reference it took.
2. *Local geometry:* preconditioners per temperature band (`mass_chol` +
   coarse correction at a few β via `beta=` in the estimators, e.g. 1, 0.1,
   0.01), each replica assigned the nearest band's; batches grouped by band
   to limit lockstep losses.
3. *Ladder:* geometric initialization; during warmup, adapted to equalize
   neighbour rejection rates (Syed et al. 2021), with the replica count set
   from the measured communication barrier Λ by one rule for all images;
   frozen for production.
4. *Local kernel:* batched NUTS, one transition per sweep to start; compare
   k transitions and randomized-length HMC at equal wall time once, then fix
   the rule.
5. *Swaps:* deterministic even/odd (non-reversible).
6. *Output and criteria:* β = 1 draws (+ emulator weights), per-pair
   rejection rates, Λ, round trips, regional-summary traces per temperature,
   β = 1 occupancy; the same stopping rule everywhere (minimum round trips;
   occupancy agreement across two independent runs) and an explicit
   "exploration unresolved" flag when it is not met.

**Order of work (clarified; see current decision at the top):**
1. Implement the exchange driver and verify it on tractable targets with known
   probabilities. Existing cold-chain runs are validation data; extending them
   or running an AGN cold-chain check is optional, not a prerequisite.
2. Run a bounded full-ladder pilot on **both** images using the same adaptation
   rules. Include reference/emulator support checks and temperature-specific
   kernel benchmarks as needed, reusing completed work.
3. Assess swaps, relaxation after exchanges, round trips, and posterior precision
   and exploration across independent runs. Proceed to production only if these
   support the budget; round-trip rate alone does not establish adequate sampling.
   Otherwise use the measured bottleneck to guide the next implementation change.

## 9. Decision log (2026-10-03)

**Decision:** adopt the §8 brief. The target is one self-adapting global
procedure (adaptive non-reversible replica exchange on the existing local
sampler, with an exactly sampleable reference). It must run unchanged on every
image and prior configuration. Regional sampling and restrained / region-
restricted integration stay as diagnostics and validation only. Any change is
judged by whether the unchanged procedure works on both the ordinary galaxy
and the AGN host.

**Work-order clarification:** the earlier "AGN cold-chain check first" order
is superseded by the current decision at the top. Next comes the exchange driver
and correctness tests, followed by a bounded full-ladder pilot on both images
with the same adaptation rules. A cold-chain check does not decide whether to
build the global sampler. Production requires evidence of posterior exploration
and precision as well as temperature communication.

**First step is a uniform preflight, not a per-image fix:**
`global_sampler_preflight(obs, model, sm, spatial_priors=...)` reports, with
the same rules for every image, (1) whether exact independent prior draws
apply (and which prior structure blocks them), (2) whether the photometry
emulator builds, its terms and accuracy over the prior box, (3) the free
parameter families. A failed item is a generality gap to close in the tools,
not a reason to tune for that image.

**Generality gap closed (2026-10-03): shared parameters in the emulator.**
`global_sampler_preflight` on the AGN host (13 free parameters: tage, tau,
dust_index, dust_bump, dust1, dust4, two line ratios and `agn_blr_fwhm`
shared; logzsol, logmass, dust2, log_lagn_5500 per pixel) found two gaps:
exact prior draws blocked by a GMRF and a RadialAGNPrior on the same map (the
user removed the GMRF on the AGN map), and the emulator refusing spectral-model
shared parameters. Fix, general for any number of shared parameters: rows are
evaluated in groups of equal spectral-shared values; a term that depends on
more parameters than a table can hold, some of them galaxy-wide, becomes
*conditional* — its table spans only its per-pixel parameters (≤ 3; here
logzsol × dust2 for the stars, dust2 for the AGN) and is recomputed from the
exact model at the current shared values in every evaluation (exact and
differentiable in the shared parameters; the exact model runs on a few hundred
grid points instead of every pixel). Validation draws galaxy-wide parameters
once per chunk of pixels, as a fit does. Test:
`test_shared_parameters_and_conditional_terms`.

**Emulator on the AGN host (2026-10-03, z = 2.22, 8 bands, 13 free
parameters, 11 of them galaxy-wide):** two conditional terms (stars over
logzsol × dust2, AGN over dust2), exact in all galaxy-wide parameters. With
24 dust2 nodes the rest-UV bands were poor (DECam g p99 4.3%, VIS 2.5%:
band-integrated attenuation makes ln flux curved in dust2 where k(λ) varies
across the band). Automatic grid refinement (halve the spacing of the axis that
helps most until p99 |Δ ln flux| ≤ 2×10⁻³ at random points, cap 2,048 points)
took dust2 to 93 nodes (stars grid 1,767 points, AGN 93): every band now has
max |Δ ln flux| < 10⁻³ at random points over the prior box (g p99 6.5×10⁻⁴).
Points where a band carries < 10⁻⁶ of the pixel's brightest band are excluded
from the metric (66–83% for the rest-UV bands over the prior box: extreme dust
or age; their absolute errors are negligible). Gradient before refinement:
exact 8.98 ms, emulator 3.22 ms; batched 0.90 ms per chain at B = 64–128.
Follow-up: the refinement rule now first tries a stretched coordinate for each
cubic axis (nodes uniform in ln(x − lo + x₀), x₀ = 1/3/10% of the range, kept
only if the measured error drops ≥ 10%). On the AGN host the stretched dust2
axis met the target with the original 24 nodes: stars grid 456 points, AGN
24; every band max |Δ ln flux| ≤ 1.3×10⁻³ (p99 ≤ 1.0×10⁻³) over the prior
box. Speed restored: gradient exact 9.00 ms → emulator 3.25 ms; batched 1.07
ms per chain at B = 16, 0.91 at B = 64 (3.5× throughput over B = 1).

**Replica-exchange driver implemented (2026-10-03; not yet run on the
server).** Following Astra's workplan (smallest complete implementation,
correctness on known targets, then a bounded pilot on both images with the
same rules): `spased/fitting/jax_pt.py`.
- *Path and reference:* `pi_beta ∝ q^(1-beta) (p L)^beta = q exp(beta V)`,
  `V = ln L + ln p - ln q`. `q` = exact joint prior when its draws apply;
  otherwise `q` = the prior without the spatial priors that block exact draws
  (e.g. a radial prior on a map that also has a GMRF, or a prior type with no
  sampler), whose log density then moves into `V` and is tempered with the
  likelihood. Anything else (e.g. a non-uniform 1D prior) raises
  `NotImplementedError`: an implementation requirement, never a silent change
  of the prior or prior-only NUTS. The run reports which reference it used.
- *Sweep:* fresh `q` draw at `beta = 0`; every other replica takes NUTS
  transition(s) in the coordinates of the preconditioner band nearest its
  temperature (bands from `build_tempered_preconditioners`, default beta =
  1, 0.1, 0.01, 0.001, all at `model.theta`), plus the collective slice moves;
  then deterministic even/odd swaps. Swaps exchange physical states and use
  only `V`, so replicas in different coordinates exchange correctly. Replicas
  are batched in groups of one band (`batch_size`, padded to a multiple of
  `batch_size/4` to bound compilations).
- *Adaptation (same rules on every image):* first ladder geometric from
  `beta_1 = 1/sd(V)` over reference draws; warmup rounds of doubling length
  (16, 32, 64, 128 sweeps), after each the ladder is respaced to equal
  estimated rejection per pair (Syed et al. 2021) and the replica count set to
  `ceil(Lambda / 0.3) + 1` (capped at `max_replicas`, flagged when the cap
  binds); per-replica dual-averaging step sizes; a final step-size phase on
  the frozen ladder; production frozen.
- *Output:* `beta = 1` stream (states every `keep_every`, summaries every
  sweep), every replica's `V` and identity per sweep (round trips, tours =
  arrivals at `beta = 1` from the reference), per-pair rejection and
  `Lambda`, all replicas' summaries every `trace_every`, optional ladder
  snapshots for the emulator check; exact checkpoint continuation.
  `pt_report`: communication, local mixing, bulk ESS at `beta = 1`, and the
  physical size of tour arrivals vs ordinary sweeps (round trips without
  physical change count as no exploration). `compare_pt_runs`: R-hat across
  independent runs at `beta = 1`. `pt_emulator_check`: `sd(beta ΔlnL)` on
  ladder snapshots + importance weights at `beta = 1`.
  `exploration_unresolved` is set when production round trips < 10 or the
  replica count was capped; cross-run agreement is required on top.
- *Tests* (`tests/test_replica_exchange.py`): unequal-weight bimodal target
  (weights 1/3 : 2/3, modes far beyond NUTS crossing) with different
  preconditioners in the hot and cold bands; correlated Gaussian moments;
  spatially coupled GMRF field with a bimodal likelihood on its mean (region
  probability); ladder respacing; checkpoint continuation bit-identical to an
  uninterrupted run; scene smoke test with tempered preconditioners and
  continuation; scene reference with a spatial prior that has no sampler.

Next: run the tests; then the bounded pilot, identical call on both images
(time-boxed production, two independent seeds), measuring communication,
relaxation after exchanges, ESS per hour, cross-run agreement and emulator
error along the ladder.

**Astra follow-up (2026-10-03): SMC reopened as a comparator.** The speedup
makes stronger rejuvenation affordable. The earlier SMC failure had two parts:
cost, and too little movement before resampling (slow-summary correlation
0.99–1.00 after rejuvenation, with short HMC, a restricted metric and no slice
moves). Plan: the local update in `jax_pt.py` (`_make_local_kernel`: NUTS in
per-temperature-band coordinates plus collective slice moves, acting on
physical states) becomes the shared kernel for both methods. A bounded SMC
pilot through the previously failing temperature range spends the speedup on
rejuvenation and measures physical movement, weight concentration and
diversity together. It is then compared with the replica-exchange pilot at the
same likelihood, kernel and total budget. Waste-free SMC is the extension if
long rejuvenation is needed. Timing caveat: the ~1 ms per chain measured at
B = 64 is per gradient evaluation; one NUTS transition costs ~100+ gradients.
Later candidates, if physical movement is still the bottleneck: gradual
collective proposals with relaxation (nonequilibrium candidate MC) and coarse
proposals with a full-resolution correction. The luminosity reparameterization
(a shear of logmass, which would keep the mass prior) is parked by user
preference.

**Feasibility before long runs (user preference, 2026-10-03).** Every
algorithm first gets a short feasibility test with a cost projection; a long
run is proposed only once that projection is affordable. For replica exchange:
`pt_feasibility` runs only the ladder rounds (default 8 + 16 + 32 sweeps,
replicas capped at 64), then `project_pt_cost` reports Lambda per round (and
whether it has settled or is a lower bound because a pair saturates), the
replica count the rule asks for, seconds per replica-sweep, the ideal
non-reversible round-trip rate `1/(2 + 2(N-1) r/(1-r))`, and the projected
hours for warmup, per round trip, and in total for 10 round trips. Real
round trips are slower than the ideal rate (local relaxation is not
complete between swaps). The production pilot measures that ratio.

**Shared parameters in the tempered preconditioners (2026-10-03).** Each band
of `build_tempered_preconditioners` now includes, whenever the model has free
shared parameters (one rule for every image), the dense shared block of
`estimate_shared_block`: exact Hessian over the shared parameters at that
beta (`beta=` added), eigenvalues floored at 1. The coarse correction is built
on top of it (per-pixel blocks -> shared block -> coarse correction).
Background: in the earlier AGN fit the stiffest posterior direction lay on the
shared parameters, which the per-pixel blocks do not cover (memory: shared
coupling notes). The AGN host has 9 free shared parameters. Test:
`test_scene_tempered_preconditioners_with_shared_block`.

**AGN host, first preconditioner build (2026-10-03):** `estimate_shared_block`
at beta = 1 failed in `eigh` ("Eigenvalues did not converge"): some exact
second derivatives with respect to shared parameters are not finite at the
reference. The GN blocks (first derivatives) built fine. Fix, general: the
shared block and the coarse correction detect non-finite exact
Hessian-vector products, name them, and replace them with central differences
of the gradient (on the posterior centred at the reference). NUTS uses only
first derivatives, so a non-finite second derivative does not block sampling.
The warning identifies which parameter's second-order path is non-finite;
that is a forward-model detail to inspect separately.

## 10. Detailed record 2026-10-04 (archived from mcmc_investigation_new.md on 2026-10-05)

Sections 3-6 of the summary as they stood before compaction (headings demoted one level).

### 3. Current state (AGN host, 2026-10-04)

**Where we are (end of 2026-10-04).** On the AGN host the cold-end
bottleneck (amplitude cliffs: plateau below the noise, curvature ∝ A²
above) is addressed by the amplitude map: at β = 1, 0.3 and 0.01 NUTS no
longer saturates and the physical summaries travel 1.4–50× further per
minute than without it (short runs: not yet ESS or exploration evidence),
for +21% per gradient. Remaining β = 1 limiter: a state-dependent
stars-vs-AGN degeneracy in the central pixel. Current galaxy (rerun at a
proper reference): the map is neutral per gradient and +40% per gradient in
cost. The replica-exchange driver has still not run end to end; its fixes
(§4, §5) are designed, not written. Summary, open tests and the path to
production: §5.

**Setup.** Reference: multistart best optimum → Jacobian-adjusted optimum
(`run_jax_optimize(..., jacobian=True)`, emulator attached; tage sits at
0.0506 Gyr, just inside its 0.05 Gyr lower bound). Persistent compilation cache
on (`jax_compilation_cache_dir`).

**Ladder-scale checks (exact prior draws, no new sampling).**
- All densities and gradients finite at prior draws in every band. V at prior
  draws: median −3×10⁸, heavy tail (1% below −6.6×10¹³), so β₁ = 1/sd(V) ≈
  5×10⁻¹⁴ is a poor rule for this tail.
- Hot end by reweighting 20,480 prior draws (exact local barrier λ(β) =
  ½ E|ΔV|, 4 independent subsets agree within a few %): Λ = 0.4 by β = 10⁻¹⁰,
  1.7 by 10⁻⁵, 2.3 by 10⁻⁴ (the Gaussian √(C/π) overstates it ~2×); unreliable
  above ~3×10⁻⁴. Independence proposals from the prior accept 0.65 at 10⁻¹⁰,
  0.22 at 10⁻⁶, 0.14 at 10⁻⁵, 0.06 at 10⁻⁴, ~0 at 10⁻³: the hottest ~6 replicas
  could move by one forward evaluation each.
- Gaussian part from curvature at the reference: only ~52 of 16,393
  directions data-dominated at β = 1 (mostly sky pixels), C(1) ≈ 16, Λ ≈ 10
  from 3×10⁻⁴ to 1.
- Planning estimate: Λ ≈ 15 → ~50 replicas at 0.3 rejection per pair, before
  any multimodality in the intermediate band (not covered by either estimate).

**Local moves without swaps (20 NUTS + slice transitions from the reference;
preconditioner bands 10⁻³, 10⁻³, 10⁻², 0.1, 0.1, 1).**

| β | step | leapfrog mean/max | saturated | acc | div | V mid → end |
|---|---|---|---|---|---|---|
| 10⁻⁴ | 0.13 | 82/255 | 0% | 0.78 | 0 | −2.9e4 → −1.3e4 |
| 10⁻³ | 0.18 | 79/255 | 0% | 0.82 | 0 | −1.2e4 → −1.1e4 |
| 10⁻² | 0.065 | 421/1023 | 20% | 0.86 | 1 | −3.5e3 → −2.8e3 |
| 0.1 | 0.019 | 702/1023 | 50% | 0.84 | 3 | −135 → −56 |
| 0.3 | 0.001 | 830/1023 | 70% | 0.71 | 2 | −67 → +72 |
| 1 | 0.0038 | 603/1023 | 50% | 0.71 | 6 | +210 → +259 |

Hot replicas healthy and cheap; from β ≈ 10⁻² up small steps, saturated trees
and divergences (current galaxy at β = 1 with T: no saturation, ~127 steps).
β = 0.3 on the 0.1 band is worse still (bands too sparse at the cold end).
The cold end had not relaxed in 20 transitions. An engineering check, not a
mixing result: it says the kernel is numerically healthy but expensive at the
cold end.

**Cost.**
- Compilation: ~150 s per band kernel (tracing ~50 s, MLIR ~25 s, XLA ~72 s);
  4 bands ≈ 10 min before the first sweep (explains the stalled
  `pt_feasibility`). The driver can compile up to 4 batch sizes per band.
- Gradients (current emulator, 893-point stars grid): exact 8.55 ms, emulator
  3.81 ms, batched ~1.55–1.6 ms per chain from B = 16 to 96 (no gain beyond
  ~16; out of memory at 128 next to the notebook's state). Each chain rebuilds
  its own conditional table (exact model on 893 points ≈ 22% of the image's
  pixels), which dominates. Before the redesign (456 points): 3.25 ms, 0.91 ms
  per chain at B = 64.

**Emulator numerical redesign (after Astra's review, 2026-10-04).** Confirmed
problems: cubic interpolation in ln F overshoots next to a node at the ln floor
(node fluxes 1, 1, 1, 0, 0 gave ~150 between two nodes of 1), so a band dropping
to zero could gain false flux; an interim fix suppressed derivatives of faint
entries, making autodiff disagree with the function; validation excluded bands
below 10⁻⁶ of the pixel's brightest band and `nan*` statistics could hide
non-finite predictions; `n_random=0` divided by zero. Now:
- Tables hold y = asinh(F/s_b): zero is exactly zero, absolute errors below
  s_b, relative above. s_b = 5 × the band's smallest pixel σ / the term's
  largest amplitude in the prior box (within 10⁻¹² … 10⁻² of the band's
  brightest table flux), i.e. absolute tolerance ~0.01σ at the top amplitude.
  (0.1σ was tried first: grids grew to 1,767 points chasing 2×10⁻⁴σ.)
- Slope-limited Hermite cubic on cubic axes: equals Catmull-Rom on smooth
  monotone data, never leaves the range of its two nodes, no divisions.
- Refinement and validation over every band; validation reports |ΔF|/σ where
  F < 10σ and |Δ ln F| where F ≥ σ, and raises on any non-finite prediction.
- AGN host: stars 893 points (logzsol 19 × stretched dust2 47; p99 1.8×10⁻³),
  AGN 93. Faint fluxes |ΔF|/σ p99 ≤ 1.2×10⁻³ (max 0.02); measurable fluxes
  |Δ ln F| p99 1–3×10⁻³ in DECam/VIS, 2–3×10⁻⁴ in Euclid YJH (max 6×10⁻³).
- Tests: dark band stays zero, step without overshoot, Catmull-Rom agreement,
  non-finite predictions rejected, autodiff vs finite differences of the
  emulator and vs the exact gradient, finite HVPs. Old pickles refused.
- Not yet addressed: explicit component dependencies (instead of 4 random
  probes); "off" amplitudes are 40 dex down, not structural zeros.

**Non-finite Hessian-vector products: found and fixed (2026-10-04).** With
the emulator, the old ln tables gave 9 non-finite entries per shared direction
(log of tiny grid fluxes; fixed by the asinh tables). The remaining 2 (tage,
tau rows) came from the spectral model itself: `NebularContinuum` used
log(sfr_young). The AGN term's conditional table is built with the stars "off"
(logmass 40 dex down), so its nebular continuum sees SFR ~10⁻³⁶ Msun/yr and
−1/sfr² overflows float32 (tage and tau enter only through that SFR). The same
line also gives NaN *gradients* (0 × ∞) whenever an SFH's recent SFR underflows
to exactly 0 (old, fast-declining SFHs), not reached by this fit's prior draws
(tage ≤ 3 Gyr) but by others. Fix: ln SFR is held at SFR_FLOOR = 10⁻¹⁰ Msun/yr
below it (value and derivative constant there; no measurable nebular emission);
regression test `test_nebular_continuum_vanishing_sfr_has_finite_derivatives`.
Located by: forward-mode Hessians of the stars table (finite), reverse mode with
sparse weights (finite), then `jax_debug_nans` on the full HVP. Emulators need no
rebuild (conditional tables call the spectral model at run time). The same
pattern in bin SFHs is fixed too: `sfh.weights` (bin SFHs on the SSP basis)
and `SSPStars.basis_amplitudes(basis="bins")` took log(max(sfr, 10⁻³⁰)) only for
`window_sfrs` to exponentiate it again; they now use `window_sfrs_linear` (empty
bins give exactly 0, no 1/sfr² in second derivatives; test
`test_bin_sfr_young_is_linear_and_keeps_empty_bins_at_zero`). The other
floored logs now use `spectral.base.safe_log(x, floor=1e-15)` (masked branch
evaluated at the floor, value and derivative constant below it, 1/x² finite):
nebular ln SFR (floor 10⁻¹⁰ Msun/yr), NDTemplateDust ln shape (relative to the
template peak), linear `fagn_bbb`, stellar L5500 (absolute Lsun/Hz; ~10 Msun of
stars), Q_H, dust mass. Tests `test_safe_log_*`. Confirmed on the AGN host:
no non-finite HVPs after the nebular fix. The
finite-difference fallback in the shared block and coarse correction stays as a
safety net.

**Lanczos at β = 1 with the rebuilt preconditioner (2026-10-04).** At the
reference the β = 1 band is well conditioned on the stiff side: λ_max 5.7
(central log_lagn_5500 pixels + dust2 + logmass), diag(A) 1.2 ± 0.3, so
leapfrog is stable to ε ~ 0.8 and the reference curvature does **not** explain
the measured step 0.0038 (measured with the old, FD-patched preconditioners).
Soft end: λ = 0.0046, 27 Ritz values below 0.3 (~80–150 leapfrog steps at
ε ~ 0.3), one exact zero (unidentified). One negative direction (−0.96): a
single AGN pixel next to the centre (log_lagn_5500[33,32]); in log amplitude
the likelihood is convex where a pixel's AGN flux is below half the flux it
could explain, so the reference is a saddle there.

**What actually limits the step: AGN amplitude cliffs (2026-10-04).** Leapfrog
from the reference in the rebuilt β = 1 coordinates: |ΔH| ≤ 0.05 at ε = 0.004,
≤ 0.3 at 0.01, fails after 18 steps at 0.03, at step 2 at 0.1, explodes
(10⁴–10¹²) at ≥ 0.3 — the usable step is ~80× below the Lanczos (quadratic)
prediction. Profiles of central log_lagn_5500 pixels: flat plateau below the
reference (switching one pixel's AGN off costs ~2 nats; neighbours supply the
point source through the PSF), a cliff within ~0.7 dex above it (flux ∝ 10^x,
χ² ∝ e^{2x}; −2×10⁷ at the top of the range). The preconditioner scales these
coordinates to ~1 prior width (3.4 dex) per unit, so a step of 0.3 lifts
several AGN pixels ~4 dex up the cliff. With ε ~ 0.01 the softest direction
(λ = 0.0046) needs ~2,300 leapfrog steps: the saturated trees. Hot replicas
are fine because β softens the cliff. Reference stationary enough (|grad_z|
0.3). Candidate fix (awaiting user decision): per-pixel sampling coordinate
y = ln a + a, a = A/A₀ for amplitude parameters (log below the noise level,
linear above, A₀ automatic from the 1σ flux level and β; exact Jacobian,
prior unchanged). Confirmed: β = 1 NUTS with the rebuilt band adapts to
ε = 0.0032, 100% saturated (1023 leapfrog), lnp still relaxing (−1.2×10⁴ from
the reference after 56 transitions). Lanczos at its end state, same
transforms: λ_max 1.2×10⁵ (5.7 at the reference), 88% log_lagn_5500 (pixel
[33,32] alone 78%, the plateau pixel at the reference, now on its cliff) +
dust4 + broad-Hβ ratio (both scale the same AGN flux); diag(A) −517 … 87,770;
negative curvature −72/−20/−11 in outer AGN pixels at the foot of their
cliffs. A fixed linear preconditioner cannot cover curvature that varies by
>10⁴ with the state; this is the cold-end bottleneck, not a preconditioner
bug and not specific to replica exchange.

**Is the curvature separable? (1D Gauss–Newton Fisher I(x) along each
parameter's own axis, at the reference and at the NUTS end state.)**
- log_lagn_5500 (3 pixels): identical curves (≤ 0.08 dex), I ∝ 10^{2x}; the
  pixels moved ~3 dex up, so their curvature in log coordinates changed ~10⁶;
  each axis spans 5,000–13,000 unit-curvature widths. A fixed amplitude map
  (y = ln a + a) is exact here.
- logmass: same slope-2 shape, shifted 1.5–2 dex with the state (M/L depends
  on dust2 and the shared stellar parameters) → A₀ must follow the state.
- log_lhbeta_broad_to_l5500 5.6 dex, dust4 2.5 dex, dust2 2 dex, tage 0.7 dex:
  the shared AGN parameters' curvature scales with the AGN flux they act on
  (ratio: ∝ L_AGN²).
- Physical change between the two states: the nucleus switched from
  stars-dominated (AGN pixels on the plateau, dust4 4.6, central logmass 11.0)
  to AGN-dominated (L_AGN +3 dex, dust4 0.9, logmass 8.5, broad ratio +0.9) in
  56 β = 1 transitions; lnp −1.2×10⁴ consistent with typical-set entropy of
  ~16k mostly prior-dominated sigmoid coordinates (~0.6 nats each).

**Amplitude map implemented (2026-10-04, not yet run on the server).**
`spased/models/amplitude_map.py`; user-approved rule: components declare
their absolute normalizations (`Parameter(..., amplitude="log10")`:
`logmass`, `log_lagn_5500`, `log_ltorus`, `log_lhbeta_agn`,
`log_lhbeta_broad`; `mass` as linear), `SpectralModel.amplitude_parameters()`
collects them; ratios to another amplitude (`log_lhbeta_broad_to_l5500`,
`log_hbeta_to_l5500`, `fagn`, ...) are not amplitudes.
- Coordinate per free single-component spatial amplitude entry:
  `y = v + a`, `v` the usual bijection coordinate, `a = sqrt(β I_ln(x))` the
  component's flux in noise units (Gauss–Newton Fisher in ln A, PSF and
  resampling included via the exact per-pixel spatial response). Below the
  noise `y ≈ v` (prior coordinate), above it `y ≈ a` (linear in A, unit
  likelihood curvature at temperature β). Smooth, monotone, exact
  log-Jacobian `ln b'(v) − ln(1 + a ln10 b'(v))`.
- `a` is evaluated from the photometry derivative at a fixed amplitude
  `x_d` (prior-box midpoint) with the pixel's other parameters and the
  galaxy-wide parameters at their current values (`shared="current"`,
  default since 2026-10-04; the first implementation froze the galaxy-wide
  values at the reference, still available as `shared="reference"`):
  triangular, so the Jacobian is the product of the diagonal terms; any such
  scale gives an exact change of variables (the scale only affects
  efficiency). With an emulator, the conditional tables are evaluated once
  per density evaluation and shared with the likelihood.
- Inverse: safeguarded Newton in a guaranteed bracket `[y − a(y), y]`,
  `jax.custom_jvp` with the implicit-function derivative (exact higher
  derivatives for HVPs/Lanczos).
- Integration: `build_log_posterior_fn(..., amplitude_map=amap)` replaces the
  bare bijection of those entries, so `mass_chol`, shared block, coarse
  correction and `u_ref` sit on top unchanged; the four estimators
  (`estimate_gn_block_diag_imm_fast`, `estimate_shared_block`,
  `estimate_coarse_correction`, `assess_inverse_mass_matrix`) take
  `amplitude_map=`; GN prior blocks now come from one HVP per block slot
  (exact within-pixel coupling); `build_tempered_preconditioners(...,
  amplitude="auto")` builds one map per band (`beta` scaled) and stores it
  as `pc["amplitude_map"]`; `_scene_target` uses it. Samples, priors and
  configs stay in physical parameters; old preconditioner pickles still load
  (no map).
- Not mapped: galaxy-wide amplitudes, linear `mass`, ratios, attenuation and
  shape parameters (measure first whether they limit after the map).
- Tests (`tests/test_amplitude_map.py`): declared amplitudes; round trips
  both ways and log-Jacobian = log|det ∂θ/∂u| of the full map; finite
  gradients at extreme coordinates; `y − v` equals √(β·n_band)·SNR at the
  data and the tempered likelihood curvature along `y` is −1 (bare
  coordinate 10²–10⁵× stiffer); AGN + conditional emulator: frozen-table
  flux level matches the exact model, tempered preconditioners with maps
  give a finite centred density.
- Cost to measure: each density evaluation adds one photometry JVP per
  amplitude parameter (table lookups with the emulator).

**First results with the map (AGN host, β = 1, galaxy-wide parameters frozen
in the scale; 2026-10-04).**
- Flux level at the reference: logmass a > 1 in 1.6% of pixels (median 0.03,
  max 67); log_lagn_5500 only in the few central pixels (max 76). Nearly the
  whole field sits below the noise, where y ≈ v.
- Gradient 3.80 → 4.27 ms (+12%); compile 19 → 22 s.
- Leapfrog from the reference (2 momenta): ε = 0.01 max |ΔH| 0.2; 0.03: 1.8
  over 167 steps (without the map: failed at step 18); 0.1: 20 (without: step
  2); 0.3: ~190 (without: 10⁴–10¹²); 0.6: 10⁴. About 3× larger usable step,
  not the target ε ≳ 0.1. The largest θ movers are plateau AGN pixels (±1
  prior scale) and tau; movers do not identify what is stiff.
- NUTS (60 transitions): ε 0.0106 (without: 0.0032), still 100% saturated,
  lnp still relaxing (−1.4×10⁴).
- Lanczos at its end state, same fixed transforms: λ_max 6.8×10³ (next 1.1×10³,
  160; without the map 1.2×10⁵ at that run's end state; 5.7 at the
  reference); negative −4.4/−4.4/−2.7 (without: −72) in faint outer AGN
  pixels. Stiffest direction: log_lhbeta_broad_to_l5500 0.68, central
  log_lagn_5500[33,31] 0.13, dust4 0.10, logmass[33,31] 0.09 (the values
  `assess_inverse_mass_matrix` printed next to them were `model.theta`, i.e.
  the reference, not the assessed state; fixed 2026-10-04). Amplitude curvature reduced, as predicted; the next limiter is a
  shared AGN parameter whose curvature scales with the AGN flux. Caveat: the
  two end states differ, so 1.2×10⁵ vs 6.8×10³ is not a same-state
  comparison.
- Server test failure was the test's expectation: at y = −40 the bare
  sigmoid saturates in float32 (θ = bound), so no round trip; fixed (round
  trip only where float32 resolves θ from the bound).

**Astra's review of the map (2026-10-04).** Agrees with the map as the next
local-kernel change; Jacobian correct. Main reservation: freezing the
galaxy-wide parameters in the scale is a cost trade-off, not a requirement of
triangularity (no galaxy-wide parameter is mapped), and leaves state
dependence untreated. "Unit curvature" is the bright-limit, diagonal
Gauss–Newton statement only (PSF, degeneracies, prior and residual terms
remain). Ratios need an explicit dependency order before being mapped. Test
the same fixed map and preconditioner at the reference and at a displaced
state, A/B against no map, and judge by physical movement per second, not
step size.

Added in response: `build_amplitude_map(..., shared="current")` (also
`build_tempered_preconditioners(..., amplitude_kwargs=dict(shared="current"))`):
the scale uses the current galaxy-wide values (the emulator's conditional
tables are then evaluated once more per density evaluation). At fixed y,
a change of the broad-line ratio then only redistributes a fixed AGN flux
between continuum and broad lines, so the ratio's own cliff disappears; what
remains is curvature ∝ (AGN flux)² of shape-type parameters, bounded but
state-dependent. Default stays `"reference"` until the A/B decides.
**Same-state A/B (AGN host, β = 1, 2026-10-04).** Each preconditioner built
at the reference and kept fixed; "end" = the state after 60 NUTS transitions
with the frozen-scale map; trajectory time before |ΔH| > 1 (3 momenta, 200
steps):

| config | gradient | ref: λ_max / ε=0.03 / ε=0.1 | end: λ_max | end: ε=0.01 / 0.03 / 0.1 | end: stiffest |
|---|---|---|---|---|---|
| no map | 3.8 ms | 5.7 / 0.55 / 0.2 | 1.5×10⁵ | 0 / 0 / 0 | AGN pixel [33,32] 0.89 |
| map, frozen | 4.3 ms | 5.3 / 0.57 / 0.2 | 5.7×10³ | 2 (full) / 0 / 0 | broad ratio 0.63, AGN, logmass, dust4 |
| map, current | 6.6 ms | 4.7 / 0.57 / 0.2 | 2.0×10³ | 2 / 4.7–6 (≈ full) / 0 | AGN [33,31] 0.54 + logmass [33,31] 0.45 |

- At the displaced state the map does what it was built for: λ_max
  1.5×10⁵ → 5.7×10³ → 2.0×10³ and usable step < 0.01 → 0.01 → ~0.03; with
  the current galaxy-wide values the broad-line ratio drops out of the
  stiffest direction. The remaining stiff direction is the stars-vs-AGN
  split in one central pixel: in flux-level coordinates its curvature is
  O(1) per unit y, so λ = 2×10³ means the reference preconditioner scaled it
  for a near-degenerate configuration (at the reference that split is part
  of the *softest* direction, λ ≈ 0.009). A state-dependent degeneracy, not
  an amplitude cliff.
- At the reference all three configurations fail identically (ε = 0.1 at
  step 2, ε = 0.03 after 0.55 time units, the same for every momentum)
  although λ_max ≈ 5 there: something non-quadratic close to the reference,
  unaffected by the map and invisible to Lanczos at the reference. Not yet
  identified (next check: gradient nonlinearity and Lanczos at the failure
  point).
- Negative curvature at the end state: −16 (no map), −2.2, −7.7 (current:
  dust4).
- Cost: `"current"` re-evaluated the emulator's conditional (stellar)
  table in the map → 6.6 ms. Now the map evaluates the tables once and the
  likelihood reuses them (`PhotometryEmulator.conditional_tables`,
  `photometry(..., tables=)`), expected ≈ the frozen cost; to be measured.

**Short NUTS from the displaced state (30 adapt + 30 frozen transitions,
same fixed preconditioners; `"current"` still at the unshared 6.6 ms
cost).** All three 100% saturated, no divergences. Step 0.0021 (no map),
0.0081 (frozen), 0.0122 (current). Path length per minute of physical
summaries, no map → frozen → current: central AGN 0.09 → 0.17 → 0.56 dex;
central stellar mass 0.35 → 1.37 → 0.69 dex; dust4 0.54 → 1.2 → 1.4;
narrow Hβ ratio 0.06 → 0.18 → 1.2; broad ratio 1.0 → 1.0 → 5.0 (−1.83 →
−2.94); dust_bump 0.02 → 0.10 → 1.5. Prior-dominated tau and dust1 move fast
in every configuration. So the map, with current galaxy-wide values, moves
the AGN-related quantities 5–20× faster per minute even at the unshared
cost; nothing is mixing yet (saturated, 60 transitions cannot separate
relaxation from mixing). The end state has dust4 ≈ 0.1–0.6 (AGN nearly
unattenuated; 4.64 is the reference value).

**Shared tables and the reference "failure" (2026-10-04).**
- `"current"` with tables shared between map and likelihood: 4.61 ms per
  gradient (no map 3.8, frozen 4.3, unshared 6.6).
- Rerun of the short NUTS from the displaced state with shared tables:
  no map ε 0.0023, 100% saturated, 3.6 s/transition; **map (current) ε
  0.0172, 511 leapfrog (depth 9), 0% saturated, acc 0.93, 2.2 s/transition**.
  Path per minute vs no map: central AGN 1.14 (12×), central stellar mass
  2.4 (6.6×), total stellar mass 0.79 (3.8×), dust4 2.4 (3.9×), broad ratio
  13.9 (17×), narrow Hβ ratio 3.3 (50×), dust_bump 7 (260×), dust_index 0.48
  (4×), tage 0.25 (3.4×). First β = 1 run on this image without saturated
  trees. `shared="current"` is now the default.
- What limits leapfrog from the reference: without the map, the cliff of one
  AGN pixel ([32,29] climbing to 9.5; λ_max 73 at the failure point, the
  Hessian-unexplained gradient change concentrated there). With the map, the
  unexplained part stays small (0.1–0.25) and Lanczos at the failure point is
  benign (λ_max 7.5, cond ~900): no cliff. Likely explanation: starting at the
  reference with z = 0 puts all ~16k preconditioned directions in phase, so
  leapfrog's energy error (∝ ε² λ per direction) adds coherently with the
  dimension; from a typical state it adds incoherently (the same ε = 0.03
  survived the whole 200-step test from the displaced state). Hence the
  identical failure times for all three configurations (same curvature
  scale ~1.2 at the reference). Confirmed: leapfrog on the quadratic model
  at the reference gives the same energy error (ε = 0.03, 19 steps: 0.89 vs
  0.98 actual; ε = 0.1, 3 steps: 3.1 vs 1.6). Leapfrog scans started at a
  mode are not a stability test in this dimension; use typical states.
- β = 0.3 from the reference (30 + 30 transitions; old band 0.1 vs new
  band 0.3 with the map): no map ε 0.0045, 100% saturated, 3.6 s/transition;
  map ε 0.0115, 511 leapfrog, 0% saturated, acc 0.96, 2.2 s/transition. Path
  per minute map vs no map: central AGN 4×, central stellar mass 1.7×, total
  stellar mass 2.3×, dust4 2.1×, narrow and broad Hβ ratios 9×, tage 4×,
  dust_bump 1.9× (both runs mostly relaxing from the reference in the
  first half). Earlier (no map, driver kernel): β = 0.3 step 0.001, 70%
  saturated.
- β = 0.01 from the reference (old band 0.01 vs new band 0.01): no map ε
  0.016, 255 leapfrog, 0% saturated, 1.94 s/transition; map ε 0.033, 127
  leapfrog, 0% saturated, 1.21 s/transition. Path per minute map vs no map:
  central AGN 2.9×, central stellar mass 1.7×, total stellar mass 1.4×,
  dust4 2.7×, narrow Hβ ratio 5×, tage 1.4×, dust_bump 1.6×, broad ratio
  1.1×. Smaller gain at the hot end (fainter AGN), still a net gain after the
  +21% gradient cost. The map helps at every temperature tested (1, 0.3,
  0.01; 0.1 lies between).
- **Current galaxy, β = 1, from `model.theta` (no map vs map): invalid
  test.** The coarse correction had 690 (no map) / 698 (map) of 980
  eigenvalues non-positive (−25 … 2.5 and −78 … 2.7); these are raised to
  `eig_floor` = 10⁻⁶, i.e. coarse modes scaled ×10³, so both runs adapted
  ε < 5×10⁻⁵ (no map 20% saturated and 24 divergences, map 100%
  saturated) and nothing moved. The exact coarse curvature is PSD only at a
  mode; earlier on this image (T at the Jacobian-adjusted mode) cond ~120 and
  ~127 leapfrog steps. Most likely `model.theta` was not the
  Jacobian-adjusted reference in this session (check |∇z ln p| at it). Map
  vs no map on this image is still open.
- **Current galaxy, β = 1, rerun at a proper reference (|∇| ≈ 2; same
  protocol, 30 + 30 transitions from the reference).** No map: ε 0.061, 255
  leapfrog, 0% saturated, acc 0.97, 3.14 ms/gradient, 0.80 s/transition.
  Map: ε 0.062, 255 leapfrog, 0% saturated, acc 0.97, 4.41 ms/gradient,
  1.12 s/transition. Movement per 1000 gradients about equal (tage core 0.57
  vs 0.48, logzsol mid 0.08 vs 0.06, logmass slightly lower with the map);
  per minute the map is ~30% slower. Here logmass is above the noise in
  every pixel and moves little, so the reference preconditioner already fits
  and the map adds only cost (+40% per gradient: an extra emulator JVP per
  pixel; no conditional tables to share on this image). Fix without giving
  up the rule: compute the flux per unit amplitude once and use it in both
  the map and the likelihood (the flux is linear in each declared amplitude).
- Why hundreds of leapfrog steps now vs ~127 at ε 0.12–0.15 in the
  overnight runs (§1): these short tests adapt the step over only 30
  transitions from ε₀ = 0.01, and dual averaging returns its running average,
  biased toward the early small steps; the frozen phases then accept 0.93–0.97
  instead of the 0.8 target. Check with 150 adaptation transitions (no
  map): ε 0.137 at acceptance 0.81, as in the overnight runs, but 315
  leapfrog (trajectory ≈ 43 vs ≈ 16): the short adaptation explains the
  step, not the tree length. Candidate causes of the longer trajectories:
  weaker GMRF on logmass/logzsol/dust2 than in the overnight configuration
  (λ = 30 vs 100) and continued relaxation from the reference. The A/B
  comparisons are fair (same protocol), but their absolute leapfrog counts
  are not production costs. The driver adapts over many sweeps.
- **First `pt_feasibility` with the new driver (AGN host, 2026-10-04;
  bands 1/0.1/0.01/0.001 with Gauss–Newton curvature and the amplitude map,
  ~13 min to build; 60-min budget).** First ladder: 16 replicas, 7 hot
  rungs from reweighted reference draws (β 2.9×10⁻¹¹ … 1.0×10⁻⁴), 7
  replicas started from weighted draws. Round 0 (8 sweeps, 24 min, of which
  most compilation): Λ = 10.2 from the second half (only ≥ 2 attempts per
  pair; one pair rejected every attempt, so Λ is a lower bound), β = 1
  acceptance 0.72, leapfrog 248 (79–507 per replica, max 1023), median
  local movement 1 reference sd per sweep, frozen 0%, independence proposals
  accepted in the 7 hottest → 36 replicas. Round 1 stopped by the budget at
  13/16 sweeps (134 s per sweep, β = 1 acceptance 1.00, leapfrog max 1023).
  Timing: setup 1 min, compilation 20 min, warmup sweeps 40 min. Lockstep
  efficiency 0.14–0.21. Projection: 36 replicas, 160 s per sweep, idealized
  aggregate round trip every 31 sweeps → 1.4 h; warmup 13.6 h; warmup + 10
  round trips 27 h. 36 replicas × ~250 leapfrog × ~1.9 ms ≈ 17 s of useful
  gradients per sweep vs 134–160 s measured: the batches wait for their
  longest (often capped) trajectory, ~6–8× waste, the dominant cost.
  Current galaxy (bands 0.6 min each; 60-min budget): first ladder 16
  replicas, 6 hot rungs (β 1.8×10⁻¹⁰ … 3.7×10⁻⁵). Round 0 (8 sweeps, 8.6
  min): Λ = 9.8 (≥ 2 attempts, one pair at rejection 1.00), β = 1
  acceptance 0.71, leapfrog 230, local movement 0.13 reference sd per
  sweep, independence in 3 hottest → 34 replicas. Round 1 (16 sweeps, 10.1
  min, 43 s per sweep): Λ = 25.4 (≥ 4 attempts, a pair still at 1.00),
  acceptance 0.77, leapfrog 178, local movement 0.068, independence in the
  hottest only → 86 wanted, capped at 64. Round 2 stopped at 21/32 sweeps
  (139 s per sweep with 64 replicas). Lockstep efficiency 0.18–0.24.
  Projection: 86 replicas, 102 s per sweep, aggregate round trip every 75
  sweeps → 2.1 h; warmup + 10 round trips 30 h. Λ is still a lower bound
  and rising (non-stationary cold replicas inflate it; a real barrier, e.g.
  the old/young branch change seen at β 0.01–0.1, would too): the rejection
  profile per pair decides.
- Current galaxy, rejection profile: every pair at rejection 1.00 is in the
  cold half (round 1: β 0.13 → 1, Δβ 0.05–0.3), with neighbouring V means
  400–600 apart and still drifting by up to ~1,200 within the round (β = 1
  slot 380 → 1,566): both a too-sparse cold end and unfinished relaxation.
  The sparse cold end is expected: with C(β) = β² Var V ≈ 28, 57, 205, 525
  at β = 10⁻³ … 1 (§1), the Gaussian barrier ∫ √(C/π) d ln β ≈ 47 from 10⁻³
  to 1 (overstated up to ~2×), plus ~2–3 at the hot end: **Λ ≈ 25–50 on
  this image → N ≈ 85–170 replicas, an aggregate round trip every ~75–145
  sweeps.** The AGN host (C(1) ≈ 16) needs far fewer. Even with an efficient
  kernel (~18 s per sweep at N = 170) that is ~45 min per round trip on the
  current galaxy. If Λ itself is the cost, the known remedy keeps the path
  exact but moves the reference closer to the posterior: a variational
  reference fitted to the cold replicas, run alongside the prior-referenced
  ladder so global exploration is kept (stabilized variational NRPT,
  Surjanovic et al. 2022).
- AGN host, rejection profile: round 0 (16 replicas, 2 attempts per pair)
  rejects everywhere from β 3×10⁻⁴ to 1 with V still drifting; round 1 (36
  replicas, Λ = 16.0) concentrates the worst pairs at **β ≈ 0.018–0.07**
  (rejection 0.92–1.00; V means −2,631 → −964 between β 0.018 and 0.025 with
  sd 105–351, drift small there): V changes steeply with β in that window, a
  localized barrier (large heat capacity, plausibly the stars-vs-AGN nucleus
  change) rather than relaxation; the next respacing puts more replicas
  there. Smaller rejections (0.83–0.92) near β 10⁻³.
- Common to both images: the sweep cost is dominated by lockstep waste
  (efficiency ~0.15–0.25). With fixed-length jittered HMC in the replicas
  (efficiency ~0.9) the rough projections drop to ~10–20 s per sweep,
  i.e. ~15 min per aggregate round trip on both images, if Λ settles near
  the current values (unmeasured).
- General lesson: preconditioners built away from a mode (hot bands at the
  β = 1 reference; re-estimation at warmup states, planned) need PSD
  curvature: Gauss–Newton for the likelihood in the coarse and shared
  blocks (prior terms PSD-clipped), not the exact Hessian.

Mechanism for the λ_max 6.8×10³ to be separated by the A/B: (1) the
frozen-scale mismatch (fixed by `"current"`) vs (2) the intrinsic
brightness dependence of shared AGN parameters (would need either per-band
re-estimation of the preconditioner from the band's own states in warmup,
or mapping shape parameters of bright components).

Original proposal for reference: amplitude parameters declared by the
components (user: rule-based, not automatic detection) — absolute amplitudes
and ratios to another amplitude — sampled in y = ln a + a, a = A/A₀(state),
A₀ the β-weighted 1σ flux level from the component's flux per unit amplitude
at the current state (triangular map, exact Jacobian; Fable's luminosity
shear in effect, applied to the flux level). Not covered: attenuation and
shape parameters (their variation here follows the amplitudes). Scope: a
local-kernel change inside the replica-exchange plan. It cannot reduce the
number of replicas (Λ and swap acceptance depend only on V, not on
coordinates) or the need for global exploration (old/young branches on the
current galaxy, stars/AGN nucleus here); it targets the cost and relaxation of
the cold replicas between swaps, the measured bottleneck. Success criterion:
the A–C checks at all tempered bands, then the budgeted pilot (round trips and
physical movement between swaps), not agreement of β = 1 chains. Driver fixes
(§4) proceed in parallel.

**Driver changes suggested by these checks** (in addition to §4): (a) set the
initial ladder's hot end from the reweighting of reference draws instead of
β₁ = 1/sd(V); (b) one compiled kernel for all bands with each replica's
preconditioner passed as data (one compile instead of four, one large batch);
(c) the persistent compilation cache; (d) denser preconditioner bands at the
cold end; (e) independence proposals from the reference in the hottest
replicas where their measured acceptance is high.

### 4. Open issues in the driver (Astra's code review, 2026-10-03)

1. **Budget and resume:** `time_budget` only limits production; setup,
   compilation and warmup are unbounded; warmup checkpoints cannot be resumed;
   `max_replicas` is not applied to the initial population.
2. **Projection mixes compilation with sampling cost** and extrapolates the
   last round's time per replica, ignoring band occupancy, padding and the
   trajectory lengths of the proposed ladder. Record setup, compilation and
   execution separately; project the actual groups.
3. **Early exchange statistics are optimistic:** all positive-temperature
   replicas start at `model.theta` (identical states swap easily), and the
   short rounds give only 4–16 attempts per pair while states and steps still
   adapt; a stable-looking Λ is not settled.
4. **Warmup keeps too little:** divergences, summary traces and per-sweep
   timing are discarded, and physical movement from local updates is not
   separated from movement by swaps (frozen configurations swapping look
   active — the SMC failure mode).
5. **Bridge-preconditioner mismatch:** when the reference omits a spatial
   prior, the target is `ln q + β (ln p − ln q + ln L)` but the preconditioners
   are built for `ln p + β ln L`, so an omitted (e.g. radial) term gets full
   strength in the hot bands' geometry. Sampling stays correct; scaling may be
   poor. Not relevant to the AGN host as configured now (exact prior draws).

Done so far: `max_replicas` caps the initial population. **Implemented
2026-10-04 (untested on the server):** issues 1–4 and §3 (a), (c), (e) as
planned below, plus experimental per-band re-estimation (§5 step 3a):
- `time_budget` = whole call from `call_start` (`run_replica_exchange`
  passes its entry time, so preconditioner builds count); checked before
  every sweep; stopping saves a resumable checkpoint in warmup (mid-round:
  round, sweep, dual-averaging state, round records, snapshots; at round
  ends: a "fresh" marker) or production; `continue_from` resumes either
  exactly; `stop_after_sweeps` for controlled stops; overrun of the last
  single operation reported (`budget_overrun`).
- `timing` = setup / compile / warmup / production / reestimation; every
  group call recorded `(band, padded size, replicas, max leapfrog, seconds,
  compiled)`.
- `project_pt_cost` projects from the recorded groups (respaced ladder →
  bands → padded groups → measured cost per padded replica × leapfrog, 90th
  percentile leapfrog per slot in ln β, overhead, compilation of new
  shapes); prints the aggregate round-trip spacing as idealized.
- First ladder from 1024 reference draws (hot rungs at the exact weighted
  pair rejection while ESS ≥ 64, geometric fill); supported replicas start
  from resampled weighted draws, colder ones from `init_theta`.
- Rejection per round from its second half; per-pair attempt counts.
- Every warmup sweep kept in `rounds[i]["trace"]` (V, swap probabilities,
  acceptance, leapfrog, divergences, seconds, β = 1 summaries, movement
  `move_local` / `move_swap` in reference-sd units, independence
  acceptance, group records); per-round medians, frozen fraction; the same
  per production sweep; `pt_report` prints them.
- Independence proposals from q before the local moves (all replicas in
  round 0, then the hottest contiguous ones with acceptance ≥ 0.02; frozen
  for production).
- Persistent compilation cache (`~/.cache/spased/jax`) unless configured.
- `run_replica_exchange(..., reestimate={"after_rounds": (1, 2),
  "n_states": 3, "max_stretch": 30})`: `reestimate_preconditioners`
  averages Gauss–Newton per-pixel blocks, shared block and coarse curvature
  over states the band's replicas visited (second half of the round), with
  the blocks regularized relative to the current ones and the coarse S as
  before; kernels recompiled, physical states kept, step sizes readapt in
  the following rounds; at least one ladder round must follow; not with an
  omitted-prior reference (issue 5).

**Implementation plan for issues 1–4 and §3 (a), (c), (e)** (designed
2026-10-04, not yet written; `replica_exchange` in `jax_pt.py`):
- *Budget/resume:* `time_budget` = wall time of the whole call (setup,
  compilation, warmup, production), checked before every sweep; stopping in
  warmup saves a resumable checkpoint (`state["phase"] = "warmup"` with round
  index, sweep in round, dual-averaging state, round accumulators, RNG
  states); `continue_from` accepts it and finishes warmup bit-identically.
- *Timing:* `timing = {setup, compile, warmup, production}`; a group call
  with a new `(band, padded size)` shape counts as compilation; per-sweep
  group records `(band, P, n, L_max, seconds, compiled)`.
- *Projection:* respaced ladder for the projected N → band assignment →
  actual groups and padded sizes; cost per band from measured seconds per
  (padded replica × max leapfrog) of non-compiling calls; leapfrog per slot
  interpolated in ln β (90th percentile); overhead = sweep − group time;
  compile hours = new shapes × measured compile per shape. Fallback to the
  old rule for old results.
- *Starts and first ladder (issue 3, §3a):* 1024 reference draws with V;
  hot rungs placed greedily so the exact pair rejection from the weighted
  draws (`1 − E min(1, exp(Δβ (V_X − V_Y)))`) equals the target, while the
  importance ESS ≥ 64; geometric fill to 1; slots whose β has ESS ≥ 64 start
  from resampled weighted draws, colder ones from `init_theta`. Rejection per
  round from its second half only; per-pair attempt counts recorded.
- *Warmup records (issue 4):* every sweep of every phase keeps V, swap
  probabilities, acceptance, leapfrog, divergences, seconds, β = 1 summaries
  and per-slot movement split into local (`move_local`: RMS change of the
  summaries over the local update, in prior-sd units from the reference
  draws) and swap (`move_swap`); per-round medians and the fraction of
  "frozen" slots (local movement ≈ 0 while swaps are accepted); `pt_report`
  prints them.
- *Independence proposals (§3e):* θ′ ~ q, accept min(1, exp(β(V′ − V))),
  before the local moves; all slots in round 0, then the hottest contiguous
  slots whose mean acceptance ≥ 0.02, frozen for production.
- *Compilation cache (§3c):* set `jax_compilation_cache_dir` to
  `~/.cache/spased/jax` when unset.
- Deferred: (b) one kernel for all bands with the preconditioner as data
  (needs transforms as arguments of the log posterior), (d) denser cold-end
  bands (revisit after the amplitude map).

Astra's priority: budget/resume, the bridge-preconditioner check, a short
actual-kernel benchmark (separating compilation from execution, physical
movement at representative temperatures, emulator likelihood error on the same
states and its effect on exchange ratios). Per the working rules, the checks
run as snippets (§3), not as a library preflight.

**Astra's review of the quick checks (2026-10-03).**
- The ~10 min stall is compilation, not evidence that sampling is
  unaffordable. Fixed batch shapes must weigh compile time against padding
  cost at run time; separately compiled NUTS and slice kernels are an option
  if their combination dominates compilation (not yet measured).
- "~50 replicas" is a planning estimate joining two approximations (prior
  reweighting early, Gaussian curvature at one reference late); neither covers
  intermediate branches, and an importance ESS of ~1,400 does not guarantee an
  accurate variance or rare component (check over independent subsets). The
  exact local barrier is λ(β) = ½ E|V(X) − V(Y)| (Syed et al. §4.1),
  computable from the weighted draws without the Gaussian approximation.
- New option for the hot end: **independence Metropolis from the reference**
  (θ′ ~ q, accept min{1, exp[β(V′ − V)]}): one forward evaluation instead of a
  NUTS trajectory, moving the whole field. Its acceptance per β follows from
  the existing draws; where it is high it can supplement or replace NUTS in
  the hottest replicas by one automatic rule (fresh q draws in production;
  the old SMC pilot showed where such proposals stop helping).
- The 20-transition kernel test answers an engineering question (numerically
  healthy, affordable moves at these temperatures), not whether local
  relaxation between exchanges suffices; small movement in prior-sd units can
  be correct where the tempered distribution is narrow. Weighted prior draws
  can serve as extra starts at temperatures the reweighting supports.
- Order: finish the kernel test; hot-end barrier and reference-proposal
  acceptance from existing draws; fix budget/resume, compile shapes and
  diagnostics; bounded ladder pilot with the replica estimate as an initial
  budget; redesigned SMC as comparator with the same kernels. User: small
  tests remain welcome before committing to the pilot.

### 5. Summary, next steps, open tests, path to production (2026-10-04)

**Main findings (2026-10-03/04).**
1. *Cold-end bottleneck on the AGN host = amplitude cliffs.* An amplitude in
   log coordinates is flat below the noise and has curvature ∝ A² above it;
   one short β = 1 run took λ_max from 5.7 to 1.2×10⁵. No fixed linear
   preconditioner covers that.
2. *The amplitude map fixes it.* Components declare their amplitudes;
   sampled coordinate y = v + a, a = the component's flux in noise units,
   computed with the current galaxy-wide values; exact, triangular, emulator
   tables shared with the likelihood; on by default in
   `build_tempered_preconditioners`. It addresses the observed cliffs; it
   has not established efficient posterior exploration (path per minute
   can reward relaxation or back-and-forth movement; production decisions
   need summary-specific ESS, Monte Carlo error and independent-run
   agreement). AGN host, map vs no map (at β = 0.3 the band also changed,
   0.1 → 0.3, so that gain is not the map's alone):

   | β | step | leapfrog / transition | saturated | physical movement per minute |
   |---|---|---|---|---|
   | 1 (displaced state) | 0.0023 → 0.0172 | 1023 → 511 | 100% → 0% | 4–50× (AGN-related), 3.8× total mass |
   | 0.3 | 0.0045 → 0.0115 | 1023 → 511 | 100% → 0% | 1.7–9× |
   | 0.01 | 0.016 → 0.033 | 255 → 127 | 0% → 0% | 1.1–5× |

   Cost +21% per gradient (3.8 → 4.6 ms). 60-transition runs cannot separate
   relaxation from mixing; these are kernel-efficiency results, not
   convergence. Current galaxy (logmass bright everywhere): neutral per
   gradient, +40% per gradient, so ~30% slower per minute until the unit
   flux is shared between map and likelihood. Absolute step sizes in these
   short tests are too small (30-transition adaptation, acceptance
   0.93–0.97): checked on the current galaxy, 150 adaptation transitions
   give ε 0.137 at acceptance 0.81 (overnight runs: 0.12–0.15). The
   comparisons are fair; the leapfrog counts are not production costs.
3. *Next β = 1 limiter: a state-dependent degeneracy.* Stars vs AGN in the
   central pixel: λ ≈ 0.009 at the reference, ≈ 2×10³ at a displaced state
   with the same preconditioner. A fixed metric built at one state fails
   here; whether better coordinates or a metric adapted from several states
   helps is open.
4. *Leapfrog scans started at a mode are not a stability test* at ~16k
   dimensions: the energy error adds coherently (a quadratic model reproduces
   it). Judge kernels on typical states and physical movement per second.
5. *Preconditioners built away from a mode need PSD curvature.* With exact
   Hessians, 70% of the coarse eigenvalues were non-positive on the current
   galaxy and the step collapsed to ~0.
6. *Hot end is cheap* (Λ ≈ 2.3 up to β = 10⁻⁴ from reweighted prior draws;
   independence proposals accept in the hottest ~6 replicas). Planning
   estimate ~50 replicas, unverified for intermediate branches.
7. *Compilation is a real cost* (~150 s per band kernel): persistent cache
   and bounded batch shapes are driver requirements.

**Next steps (in order).**
1. Done: current-galaxy A/B at a proper reference (map neutral per
   gradient, +40% cost).
2. *Implemented 2026-10-04, untested on the server:* `curvature=
   "gauss-newton"` in `estimate_coarse_correction` / `estimate_shared_block`
   (`log_posterior.weighted_predictions` gives J; likelihood βJᵀWJ, prior +
   log-Jacobian Hessian PSD-projected on the small projected matrix), default
   in `build_tempered_preconditioners`; coarse S regularized in every mode
   (non-positive eigenvalues → 1 = per-pixel metric, positive floored at
   1/max_stretch², max_stretch 30; raw matrix kept as `S_raw`); shared block
   keeps its floor at 1 (no stretch beyond identity). Tests: GN product =
   JᵀWJ, GN + prior = exact Hessian at zero residual, regularization.
   Server tests pass. Check at a mode (current galaxy, β = 1, no map):
   coarse eigenvalues GN 0.0017 … 17.79 vs exact 0.0019 … 17.80; NUTS (150
   adaptation transitions) ε 0.138, 323 leapfrog, acc 0.79 vs exact 0.137,
   315, 0.81: the new default costs nothing where exact curvature worked.
   Original spec: Regularized PSD curvature for the preconditioners (Astra): Gauss–Newton
   likelihood in `estimate_coarse_correction` and `estimate_shared_block`,
   plus the transformed prior **and** Jacobian terms (PSD-projected), used
   whenever the build point is not a mode of that band. Positive is not
   enough: replace the absolute 10⁻⁶ eigenvalue floor (which turned
   uncertain curvature into ×10³ stretches) by a scale-aware floor /
   shrinkage toward the existing metric, so no direction is stretched far
   beyond what the per-pixel blocks give. Affects preconditioning only; the
   sampled density stays exact.
3. *Implemented 2026-10-04, untested (details in §4):* Driver: the §4 plan (budget/resume with budget checks around builds and
   compilation, and unavoidable single-operation overruns reported; timing
   split; projection from actual groups; starts and hot rungs from
   reweighted reference draws; warmup records with local-vs-swap movement;
   independence proposals; compilation cache). Single-pass tempered target
   already in the local kernel.
3a. *Implemented as an option, untested:* Per-band preconditioner re-estimation **as an experiment** (Astra), for
   the state-dependent degeneracy of finding 3: build each band's metric
   from a small collection of that band's warmup states (not one state, not
   after the first round only), with the regularization of step 2; when
   coordinates change, keep the physical states, recompute densities and
   gradients, and readapt step sizes; freeze everything before production.
   Judge it against the fixed reference metric on states the band visits.
3b. Map cost: compute each declared amplitude's flux per unit amplitude
   once per evaluation and use it in both the map and the likelihood,
   validated against the current implementation (fluxes, gradients,
   transformed densities). A performance target, not a prerequisite: if it
   turns into a major refactor, run the pilot with the measured overhead.
4. Done: driver correctness tests on the server (resume, records, first
   ladder, re-estimation smoke test) pass. First `pt_feasibility` on both
   images (§3): local moves healthy, sweep cost dominated by lockstep waste
   (efficiency 0.14–0.24), Λ not settled (≥ 10 AGN host, ≥ 25 and rising on
   the current galaxy; estimated 25–50 there from C(β)).
4a. **Next (decided 2026-10-04): fixed-length jittered HMC as the replicas'
   local move** (NUTS still selectable). NUTS in the first warmup round
   measures each replica's trajectory length; afterwards every batch runs a
   common number of leapfrog steps set from those lengths and jittered per
   sweep, with step sizes still adapted per replica. Exact (only the local
   kernel changes); removes the lockstep waste (expected efficiency ~0.9,
   sweep cost ~5× lower). Test on the toy targets (moments, bimodal weights,
   resume).
   *Implemented 2026-10-04 after Astra's review, untested:*
   `replica_exchange(..., local_kernel="hmc")` (also through
   `run_replica_exchange` / `pt_feasibility`). Astra's points and how they
   are handled: (1) lengths are not taken from round 0 alone: every warmup
   phase (ladder rounds and the step-size phase) starts with NUTS sweeps
   (`hmc_calibration_fraction` 0.25 of the phase, ≥ 2), recalibrating after
   each respacing or re-estimation; the calibrated quantity is the
   integration time T = ε × NUTS leapfrog (median per replica), not a step
   count; (2) a batch's leapfrog count is the 0.75 quantile of
   `hmc_length_scale` × T_k / ε_k over its replicas (protects the stiffest
   replicas), so `hmc_length_scale` tests multiples (0.5, 1, 2) of the
   NUTS-derived scale, since NUTS work counts are not optimal HMC lengths;
   (3) exactness: momentum refreshed every transition, Metropolis-corrected
   endpoint, jitter `1 ± 0.5 u` drawn independently of the state from the
   numpy RNG (saved in checkpoints with T); step sizes restart their
   adaptation when HMC starts and when a checkpoint is resumed with another
   kernel (warmup only; production is frozen and refuses a kernel switch);
   (4) lockstep efficiency becomes ~1 by construction and is **not** the
   success measure: compare NUTS and HMC from the saved warmup states at
   equal execution time (sweep time, acceptance, divergences, local
   movement per minute especially at the cold end, lag-1 correlation of V,
   swap acceptance), then temperature communication. The ~5× is a
   hypothesis; the larger-ladder continuation depends on that comparison.
   Tests: moments and region probability under both kernels, exact
   stop/resume with HMC, switching a NUTS warmup checkpoint to HMC.
   First comparison attempt (AGN host, from the round-2 start checkpoint,
   55 replicas, 25 min per kernel): uninformative. Compilation took most of
   each budget (NUTS kernels recompiled per call, ~3 min per band and
   shape; the HMC run also compiled NUTS for its calibration sweeps), NUTS
   ran 8 sweeps at 91–107 s, HMC 4 calibration sweeps only. Cumulative
   compilation over the feasibility runs 50 min. Changes: integration times
   can come from the previous round's NUTS sweeps
   (`hmc_calibration_fraction=0`, no NUTS compile in the HMC run); the
   comparison runs a fixed number of sweeps per kernel; the persistent
   compilation cache must be set at the top of the notebook (set later in
   a session that already compiled, it does not take effect; tracing and
   lowering, ~half of a compile, are never cached). One kernel for all bands
   (preconditioner as data, deferred item (b)) would cut compilation 4×.
4b. After the comparison, resume both feasibility runs: current galaxy with
   `max_replicas=256` and longer rounds until Λ settles; then the AGN host.
   Decide the pilot from the settled Λ and the measured sweep cost: Λ ≈ 25
   on the current galaxy fits ~3.5–5 h for 10 round trips; Λ ≈ 50 (~8 h)
   → consider a variational reference (Surjanovic et al. 2022: a Gaussian
   reference fitted to the cold replicas, run alongside the prior-referenced
   ladder; exact, reduces Λ) before the pilot.
5. Budgeted, resumable ladder pilot on both images with the same rules.
   Outcome is one of: implementation/numerical failure; unaffordable
   measured cost; unresolved overlap or local relaxation; enough evidence for
   a longer exploration run.
6. Comparator: redesigned tempered SMC with the same local kernel
   (`_make_local_kernel`), at equal likelihood, kernel and budget.
7. Only if physical movement remains the bottleneck: gradual collective
   proposals with relaxation (nonequilibrium candidate MC, automatically
   constructed smooth directions), then multilevel delayed acceptance. The
   luminosity reparameterization stays parked (user preference).

**Tests still to do.**
- Server, after the latest edits: `test_amplitude_map.py` (table sharing,
  `log_prior_and_likelihood`), `test_replica_exchange.py` (single-pass
  tempered target), `test_photometry_emulator.py` (`tables=`),
  `test_spectral_model.py`, `test_ssp.py`, and any batched-NUTS tests.
- Done: short-adaptation check (current galaxy, no map, 150 adaptation
  transitions): ε 0.137, acc 0.81, but 315 leapfrog (trajectory ≈ 43 vs ≈ 16
  in the overnight runs). The step matches; the trajectories are ~2.7×
  longer. Candidate causes: weaker GMRF on logmass/logzsol/dust2 in this
  configuration (λ = 30 vs 100 in the overnight runs: softer smooth modes;
  √(100/30) ≈ 1.8×) and continued relaxation from the reference (directed
  drift delays U-turns). Not evidence of further optima (those show up as
  jumps in the summaries, not as longer trees).
- After the unit-flux sharing: map cost on the current galaxy (target ≲ +10%
  per gradient).
- After re-estimation exists: β = 1 from the displaced AGN state with the
  re-estimated band (does the stars/AGN split stop limiting the step?).
- Emulator vs exact likelihood on replica states and its effect on swap
  ratios (`pt_emulator_check`; Astra's list).
- Bridge preconditioner (§4 issue 5) before any run that omits a prior from
  the reference.
- Not needed now: mapping ratios or shape parameters (the broad-line ratio
  dropped out of the stiff direction with current galaxy-wide values); β =
  0.1 (bracketed by 0.3 and 0.01).

**Path to a general pipeline and a clean production run.** One procedure
for every image; only the rules are fixed, settings come from adaptation.
1. *Setup (exists).* Data and model; emulator build and validation;
   multistart → Jacobian-adjusted reference.
2. *Preconditioners (exists, one fix pending).* Tempered bands at the
   reference with the amplitude map (automatic from the components'
   declarations), shared block and coarse correction; PSD curvature when not
   at the band's mode.
3. *Adaptive warmup (driver work).* Exact reference draws → hot rungs from
   reweighting → geometric fill → rounds that respace the ladder (equal
   rejection, N = ⌈Λ/0.3⌉ + 1), adapt step sizes, re-estimate each band's
   preconditioner from its own states, switch on independence proposals
   where they accept; resumable under a total time budget; all diagnostics
   kept.
4. *Bounded pilot on both images* with identical rules; continue only if
   cost and replica overlap are acceptable.
5. *Production.* Frozen ladder and kernels; at least two independent runs
   (different seeds and reference draws), checkpointed and resumable.
   Acceptance criteria per run, fixed in advance: round trips with physical
   change at tour arrivals; local movement (not only swaps) at every
   temperature; Λ stable between runs; β = 1 regional summaries agree across
   runs within Monte Carlo error (R-hat, ESS); emulator importance weights on
   β = 1 draws close to uniform (else reweight or use the exact model).
6. *Output.* β = 1 samples in physical parameters, region occupancy over
   the stream, and an explicit report of any criterion not met (unresolved
   bottleneck), never a fallback to separate regional runs.

**Later: speed-up toward 3–5 h per image (recorded 2026-10-04; aspirational;
only after the pilot shows the ladder approach is viable).** Rough budget for
the AGN host: 2(1 + Λ) is the reciprocal of the idealized asymptotic
*aggregate* round-trip rate, not one replica's travel time; the finite-ladder
formula in the code gives ~45 sweeps per aggregate round trip at Λ ≈ 15 and
rejection 0.3 (Astra; Syed et al. 2022), before imperfect local exploration.
10–15 round trips ≈ 450–700 production sweeps, and round trips alone do not
imply adequate posterior precision. Measure the actual round-trip rate and
batching efficiency in the pilot before multiplying projected speed-ups. As designed (~40 NUTS replicas × 300–500
leapfrog × ~1.9 ms per chain-gradient, lockstep efficiency ~0.38): ~1
min/sweep → ~10–15 h with warmup. Levers (estimates, unmeasured):

| lever | expected gain | effort |
|---|---|---|
| Fixed-length jittered HMC in the replicas (trajectory length per band learned from NUTS in warmup): no lockstep waste | ~2× | moderate |
| One compiled kernel for all bands, preconditioner as data (§3 (b)): one large batch, one compile instead of four | ~1.5× + compile time | moderate |
| Independence proposals in the hottest ~6 replicas (§3 (e)) | ~1.15× | small |
| Per-band preconditioner re-estimation from warmup states (fewer leapfrog at the cold end) | ~1.5–2× (uncertain) | moderate |
| Cheaper AGN-host emulator: the per-chain conditional stellar table (893 points ≈ 22% of the pixels) dominates; coarser grid where accuracy allows or shared work | ~1.5× (uncertain) | moderate |
| Production length from fixed targets (round trips, ESS of regional summaries) | sets the budget | small |

Combined ~4–8× on the GTX 1080 Ti → ~3–5 h target per image. Hardware:
a newer GPU (A100/H100, likely 4–7× for this bandwidth-bound workload) or
several GPUs (bands per device, ~3.5× on 4) would make the target
comfortable. Risks to the estimate: cold replicas needing several
transitions between swaps, Λ > 15 (intermediate multimodality), the
current galaxy's slow regional means. Not for this: coarse-resolution
ladders with full-resolution correction, analytic amplitude
marginalization (complexity; prior).

**Not pursued:** full-dimension nested sampling, fixed-ridge transport,
full-space mode-jump maps, ensemble (stretch) samplers, unstructured flows,
Laplace/INLA weights; regional sampling and restrained / region-restricted
integration only as validation.

### 6. Decision log

- 2026-10-03: §8 brief of the full record adopted — one self-adapting global
  procedure; regional sampling and restrained integration only validate; any
  image-specific fix counts against the method.
- 2026-10-03: emulator generalized (absolute AGN amplitudes, SSP-age basis,
  grouped evaluation and conditional terms for galaxy-wide spectral
  parameters, adaptive refinement, stretched axes); validated on both images.
- 2026-10-03: dispersed-start β = 1 check on the AGN host withdrawn as a
  prerequisite (user objection: it is the per-image "first find regions, then
  troubleshoot" workflow).
- 2026-10-03: replica-exchange driver built (§2); SMC reopened as comparator;
  shared block added to tempered preconditioners; finite-difference fallback
  for non-finite Hessian-vector products.
- 2026-10-03: feasibility first — quick snippet checks before the ladder
  pilot; Astra's driver review recorded as open issues (§4).
- 2026-10-04: NebularContinuum holds ln SFR at 10⁻¹⁰ Msun/yr below it (NaN
  gradients at underflowing SFR, NaN Hessians in the emulator's AGN table).
- 2026-10-04: emulator tables moved to asinh(F/s) with noise-based scales and
  slope-limited cubic interpolation; validation keeps every band and fails
  on non-finite predictions (Astra's emulator review).
- 2026-10-04: cold-end bottleneck identified as amplitude cliffs (log
  amplitude: plateau below the noise, curvature ∝ A² above); a fixed linear
  preconditioner cannot cover it. Fable's luminosity shear does not address
  it (log L has the same cliff); stays parked.
- 2026-10-04: amplitude map adopted as a local-kernel change inside the
  replica-exchange plan (cannot reduce Λ or replace tempering); rule-based
  (components declare amplitudes, user choice), state-dependent scale
  (triangular), invisible to the user's configuration and outputs.
- 2026-10-04: first map results (3× step, λ_max at a displaced state
  6.8×10³ vs 1.2×10⁵, still saturated; limiter moves to the broad-line
  ratio). Astra: freezing galaxy-wide values is optional → `shared="current"`
  added; decision by same-state A/B and movement per second.
- 2026-10-04: same-state A/B: map (current galaxy-wide values) cuts λ_max
  at a displaced state 75× and raises the usable step ~10× vs no map; at the
  reference an unidentified non-quadratic feature limits all three
  configurations equally (ε ≲ 0.03). Conditional tables now shared between
  map and likelihood.
- 2026-10-04: amplitude map with current galaxy-wide values and shared
  emulator tables adopted as default (+21% per gradient vs no map; first
  unsaturated β = 1 NUTS on the AGN host, AGN-related movement 6–50× per
  minute). Next: tempered bands, then the driver.
- 2026-10-04: map helps at β = 0.3 and 0.01 too (no saturation at 0.3;
  1.1–9× movement per minute). Current-galaxy A/B invalid (coarse
  curvature indefinite away from a mode) → PSD curvature for preconditioners
  and per-band re-estimation from warmup states join the driver plan.
- 2026-10-04: current galaxy at a proper reference: map neutral per
  gradient, +40% cost → share the per-unit-amplitude flux between map and
  likelihood before the pilot. Short-test step sizes are ~2× too small
  (30-transition adaptation); trajectory lengths match the overnight runs.
- 2026-10-04: Astra's plan review adopted: proceed (preconditioning, driver,
  bounded pilot), no new cold-chain gate; re-estimation is an experiment
  (several states, regularized, readapt, freeze before production); PSD
  curvature needs a scale-aware floor/shrinkage; map-cost sharing is a
  target, not a prerequisite; narrower evidence claims; 3–5 h aspirational
  (~45 sweeps per aggregate round trip at Λ ≈ 15).
- 2026-10-04: Gauss–Newton curvature default for tempered bands (matches
  exact at a mode on the current galaxy); driver plan (§4 issues 1–4, §3
  a/c/e) and experimental re-estimation implemented, untested.
- 2026-10-04: first feasibility runs with the new driver: lockstep waste
  (efficiency ~0.15–0.25) dominates the sweep cost; current-galaxy Λ ≥ 25
  and rising (cold end too sparse + unfinished relaxation; 25–50 expected
  from C(β)). Decision: fixed-length jittered HMC in the replicas next, then
  resume feasibility with `max_replicas=256`; variational reference only if
  Λ ≈ 50 makes the pilot too costly.
- 2026-10-04: Astra's review of the HMC plan adopted: calibrate integration
  time (not step count) from NUTS sweeps at the start of every warmup phase,
  batch length from a quantile, explicit exactness conditions, and an
  equal-time NUTS-vs-HMC comparison on movement (not lockstep efficiency)
  before any larger run. Implemented, untested.
- 2026-10-03: AGN host quick checks: hot end cheap (Λ ≈ 5 to β ≈ 3×10⁻⁴ by
  reweighting prior draws), Gaussian-part estimate ~10 more, ~50 replicas
  before multimodality; one band compiles in ~150 s (bounded compile shapes
  and the persistent cache become driver requirements).
