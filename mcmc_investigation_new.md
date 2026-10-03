# Global posterior sampling for the 2D fit: state, options, plan

Status 2026-10-03. Consolidates the main results of
`nuts_geometry_investigation.md` (full record in
`nuts_geometry_investigation_full.md`), two independent method reviews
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

## 3. Proposed way forward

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

## 6. Where this leaves the plan (2026-10-03)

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
