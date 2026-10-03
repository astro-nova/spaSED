# Global posterior sampling for the 2D fit: state, options, plan

Status 2026-10-03. Consolidates the main results of
`nuts_geometry_investigation.md` (full record in
`nuts_geometry_investigation_full.md`), two independent method reviews
("Astra" and "Fable"), and a proposed way forward. All runs: GTX 1080 Ti,
float32, every stellar-population parameter spatial and free.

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

### Within a region: solved

- Saturated NUTS trees came from curvature that adds up over many pixels
  (smooth GMRF-held modes, PSF coupling), invisible to per-pixel blocks
  (Lanczos cond ≳ 4850). Fix: coarse-grid correction T on 5×5 patches in
  front of `mass_chol`, built at the Jacobian-adjusted mode: cond ~120, 0%
  saturation, ~127 leapfrog steps, acceptance 0.80–0.87, valid in both
  regions.
- Collective slice moves (constant shift and radial rings per parameter)
  give ~2× ESS/h on the slowest regional summaries.
- Slowest summaries (regional means of tage, logzsol, logmass) mix at
  0.03–0.05 effective samples per draw; outskirts need ≥ 1000 warmup
  iterations to settle from the reference.
- Gradient cost: 21.9 → 15.9 ms (exact SSP split by age), then ≈ 5 ms with
  the fit grid trimmed to the filters' rest-frame range (598 of 1932
  wavelengths; photometry changes ≤ 7×10⁻⁴ σ; indirect timing, direct
  measurement pending).

### Between regions: unsolved

- Historical fit, two regions:

  | | region A | region B |
  |---|---|---|
  | tage (core/mid/outer) | 1.64 / 1.45 / 1.33 Gyr | 7.75 / 7.85 / 7.86 Gyr |
  | dust2 (core/mid/outer) | 1.77 / 2.01 / 1.96 | 0.61 / 0.34 / 0.28 |
  | physical lnP | | ≈ +1,500 vs A |
  | log-Jacobian | | ≈ −8,000 vs A |

  B was found only because a chain started at the best MAP. A → B
  crossings occurred twice, B → A never.
- **Discovery is limited by the starts:** a region is found only if some
  optimum or chain start lies in its basin, and nothing says how many starts
  are enough.
- **Weights:** fitted maps between regions (EXP/BAR) disagreed by
  thousands of nats; Laplace estimates likewise. ln(Z_B/Z_A) was only
  bracketed to [−4,076, 5,928].
- **Restrained sampling** along s = tage[outer] passed a feasibility test:
  one window at the midpoint (κ = 3.5×10³, 150 draws, ~15 min before
  trimming) was localized; chains started from A and from B reached the
  same conditional distribution in every other summary (so one collective
  variable sufficed there); the mean force was stable (−292 ± 5 nats/Gyr);
  the endpoint correction was feasible. The mid-age states fit as well as B
  once the other parameters relaxed. The full grid was not run.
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
  particles (unbiased over runs), because separated modes random-walk under
  resampling.
- Kept from the pilot: exact prior draws, wavelength trimming, the
  `log_prior`/`log_likelihood` split, physical-summary movement diagnostics.

## 2. The two reviews

### Where they agree

- The multimodality lives in a few **collective variables** (CVs): regional
  levels of age, dust, metallicity and mass, coupled to thousands of small
  spatial adjustments. Methods should put their effort there.
- SMC failed for lack of movement in those CVs, not for gradient cost.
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
| Global sampler | Replica exchange with collective moves is the first choice; redesigned SMC (collective updates, transport) second | Temperature ladders pay per dimension, like SMC; use CV methods instead | Temperature PT needs Δβ ~ 1/sqrt(C) with C up to ~10⁴: hundreds of replicas. A ladder in a CV bias, or collective moves inside PT, avoids that; Astra's version is the CV-aware one |
| Umbrella windows | Replica-exchange umbrella sampling with MBAR | Mean-force integration (TI); overlapping windows would number in the hundreds | Quantitatively Fable: with a mean force ~300 nats/Gyr, a restraint must be stiff (κ ~ 10³), so window width δ ~ 0.02 Gyr and overlap over 6 Gyr needs ~300 windows. TI needs ~10–20. Exchanges between TI windows can still help equilibration |
| INLA idea | Conditional Laplace for (c, r) as proposals, MH-corrected against the posterior | Per-pixel branch catalog + profile scan over CVs for discovery only | Complementary: the scan finds basins and CVs; conditional-Gaussian proposals are a later accuracy project |
| Surrogate | #9, cost reducer | #1, enabler: a per-pixel 4-D photometry table makes gradients ≪ 1 ms (estimate) and batching real | Both right; priority depends on whether cost or method is binding after discovery |
| Flows | Structured flow over CVs + conditional residuals as MH proposals | Not at 24k dimensions | Structured variant plausible later; needs a discovery mechanism first |
| Nested sampling | Over CVs after marginalizing the field | Not in full dimension | Agree on full dimension; the CV version needs an accurate marginal, which we lack |
| Crossing kernel | Nonequilibrium candidate MC; tempered transitions | Tempered transitions along the CV path | Same family: only worth it if regions have comparable mass |

### Fable points that need correction or qualification

- **Reparameterization onto observables:** logL = logmass + log M/L(φ) is
  triangular with unit Jacobian. Mass-weighted age as a replacement for tage
  is not: its Jacobian ∂t_mw/∂tage must be included. Moving the box prior
  onto logL (or t_mw) is a modeling decision, not just a sampler change.
  "Regions A and B have the same logL maps" should read "nearly the same".
- **Domain walls:** an abrupt age jump costs ~290 nats per edge (tage,
  λ = 137, Δ = 6 Gyr), but a smooth transition over w pixels costs ~290/w
  per edge along it. Mixed regions (e.g. core in one branch, outskirts in
  another) are therefore possible; "regions switch only galaxy-wide" is
  too strong. The current fit's three regions may be of this kind. Annular
  CVs (core/mid/outer) can resolve them.
- The emulator speed (≪ 1 ms per gradient) is an estimate.

### A reframing both reviews support

The relevant scales are large: Δ lnP ~ 1,500, Δ log-Jacobian ~ 8,000, mean
force ~300 nats/Gyr in the historical fit. |ΔG| between regions is likely
hundreds to thousands of nats. If so, the posterior is effectively the
winning region; the others are alternative solutions with negligible mass,
and the weight only needs to be known well enough to establish which wins.
Only if |ΔG| ≲ 10 must samples from several regions be mixed, and then a
crossing kernel or reweighting is needed. Which region wins can be decided
by prior volume in thousands of prior-dominated outskirt pixels rather than
by the fit in the core; that is a property of the prior worth examining
before trusting the winner.

## 3. Proposed way forward

Order chosen so that each step answers a pipeline question cheaply before
anything expensive is built.

**Step 0. Measurements (≤ 1 h).** Direct gradient timing with and without
trimming. Confirm the current fit's regions exist (short chains from
distinct optima, `compare_chains`).

**Step 1. Discovery with evidence of completeness (hours).**
- Multistart from many exact prior draws (e.g. 32–64), staged L-BFGS on the
  Jacobian-adjusted density (the density chains sample). Cluster optima by
  regional summaries. Plot the number of distinct regions against the number
  of starts and apply an unseen-species estimate (Good–Turing: the fraction
  of regions seen only once estimates the probability that the next start
  finds a new one). This replaces "how many starts?" with a measured
  saturation curve. Cost at ~5 ms per gradient: roughly 0.5–1 min per start.
- CV choice, automatic: the directions in regional-summary space (annular
  means of all parameters) that separate the optima found (e.g. LDA or the
  leading difference directions).
- Conditional scan on a coarse 2-D grid of those CVs (restrained L-BFGS,
  warm-started from neighbours, Jacobian-adjusted): a map of basins in CV
  space, catching mixed or intermediate regions the starts missed. For
  discovery and path-finding only; its values are not weights.

**Step 2. Weights between the regions found (hours per pair).**
- Restrained thermodynamic integration along the CV path between basins:
  ~10–20 centres, dragged from both ends, mean force from each window with
  batch-means errors, endpoint corrections; all parameters free. The
  feasibility test already validated the ingredients. Output: ΔG ± error.
- Optional "release" test: drop the restraint from mid-path windows and see
  which basin unrestrained chains fall into (cheap consistency check).
- Decision: if |ΔG| ≫ 10, report the winning region's chains as the
  posterior, with the alternatives and their ΔG. If |ΔG| ≲ 10, go to
  step 4 for a crossing kernel or reweighting.

**Step 3. Speed, only if steps 1–2 are cost-limited.**
- Per-pixel photometry emulator (4-D table in tage, tau, logzsol, dust2 at
  fixed z and filters; flux linear in mass) with delayed acceptance. First
  measure its accuracy in σ units along the known degeneracies; if it is
  within ~0.01 σ, it can replace the spectral model for proposals and make
  batching of 16–64 chains effective.
- Observable reparameterization (logL), once the prior placement is
  decided.

**Step 4. Global sampler, only if needed** (|ΔG| small, or TI too manual
across objects): replica exchange or redesigned SMC with explicit
collective moves (map levels, low modes, coupled age–dust–mass directions,
plus exact-prior independence proposals), validated first at fixed
intermediate temperatures by physical-summary decorrelation from dispersed
starts at equal compute, as Astra proposes. Tempered transitions / NCMC
along the CV path as a single-chain crossing kernel.

**What each step decides for the pipeline:** step 1 whether random-start
discovery saturates and which CVs are generic (annular means); step 2
whether region weights are lopsided enough that "report the winner" is the
general rule; step 3 whether cost or method limits 100×100 fits; step 4
whether a global sampler is necessary at all.

**Not pursued:** full-dimension nested sampling, temperature-only
tempering/PT, full-space mode-jump maps, ensemble (stretch) samplers,
unstructured flows, Laplace/INLA weights.
