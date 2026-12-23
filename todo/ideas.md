# Ideas and future work

Things that deserve a second look. None is on the active path in [new_plan.md](new_plan.md). Background is in the
[history](history.md) (`python scripts/history.py`). Four more ideas, from another agent: [ideas_nov26.md](ideas_nov26.md).
The sections marked 2026-12-22 are current. Everything below them was written in October 2026 and is kept for reference; its
"E1–E4", "#3" and similar labels belong to old versions of the plan.

## New: look shared parameters up once (2026-12-23) [works on the Mac, in `spased/dev/fast_emulator.py`; GPU pending]

**Idea.** Shared parameters have one value for the whole galaxy, yet the emulator interpolates over them again in every pixel. Interpolate over
them once per step, then let each pixel interpolate only over its own maps. The same function, so the posterior does not change.

- **Where.** Mock quasar: the stars depend on shared values only, so one lookup times the mass map. Mock galaxy: 32 table values per pixel
  and band instead of 128 (16 would need metallicity interpolated first, which changes the numbers). All maps (TNG): no gain.
- **Care.** The order of the axes must stay as it is: the limited cubic is not linear, so swapping axes changes the numbers slightly.
- **Result** (history, 2026-12-23): same fluxes and gradients; next, `scripts/bench_fast_emulator.py` on the server.

## Let the emulator make the ruler (2026-12-22) [tested 2026-12-22 on 3 × 3: 13.5× against log's 15.8×, dropped by its own rule]

**Idea.** A sampler step should change the colours by about the same amount wherever it starts. In Gyr it does not; in log
time it nearly does. Instead of declaring "log" by hand, measure how fast the band fluxes change along each parameter
and stretch its axis so that equal steps mean equal change:

    u(x) = integral of sqrt( I_data(x) + I_prior(x) ) dx

`I_data` is the squared change of the fluxes per unit x in units of their errors, with the brightness refitted, averaged
over the prior of the other parameters. `I_prior` keeps the axis well defined where the data say nothing (its form is open).

- **For.** One rule for age, tau, dust, metallicity and any user-written module, computed before the run. Priors stay exact
  through the Jacobian. Each axis is stretched alone, so prior boxes stay boxes and the reflections are unchanged. The
  `coordinate="log"` code in `spased/dev/physical_kernel.py` is most of what it needs.
- **Against.** It cannot fix curvature that comes from combinations of parameters. Log times already cut the curvature
  spread on the 3 × 3 mock from 173× to 14×, so the gain may be small.
- **Tried before?** Not found in the history. Nearest: the luminosity shear (mass follows M/L; parked for TNG, 2026-11-19)
  and log times declared by the SFH (2026-11-18, built 2026-12-22).
- **First test** (local, minutes, no sampling; needs the user's go-ahead): plot each parameter's ruler against log, and
  compare the curvature spread on the saved 3 × 3 draws. Not clearly below 14×: drop it and keep log.

## New: `ContinuityFromImage`, a width map from one image (2026-12-22) [user likes it; later step in the plan; first look 2026-12-22: too faint to help on the mock galaxy]

**Idea (user).** Today each map has one continuity width everywhere, so real gradients are penalised like noise. Let the width
vary over the galaxy: larger where one observed band has a strong gradient, the base width elsewhere. Assumption: age, dust
and the other maps change in the same places as the light.

1. Measure the gradient of log light in one sharp band, per model pixel, and subtract what noise alone would give.
2. Width map = base width x sqrt(1 + (gradient / this galaxy's typical gradient)^2). One pattern for all maps; each map keeps
   its own base width in its own units. The form and "typical" are open.
3. Fix it before the run. The prior stays Gaussian.

**Design.** A spatial prior named `ContinuityFromImage` (user), given one image and a base width per map. It shows its width
map before the fit. `ContinuityPrior` stays as it is.

**Warning to the user (user).** Creating it warns, and the docs say, that it is not a true prior: it is built from data, so if
the same band is also fitted that image is used twice and the error bars can be too small. Leave the band out of the fit,
or check the error bars on mocks (each mock needs its own width map).

- **For.** Simple, visible (plot the width map before fitting), and faint outskirts stay smooth.
- **Against.** Where the width is large, noise is allowed as well as real gradients. In log light an exponential disc has a
  constant gradient, so there the map is nearly uniform: the gain is in bulges, clumps, edges and outskirts. Changes that
  the light does not show get no help. An AGN or a star must be subtracted or masked first.
- **Code.** `log_prior` is a small change. Prior draws need a sparse factorization instead of cosines and stay exact
  (or, with a clipped Gaussian or Student t prior, coupling from the past, built 2026-12-22, extended to varying widths). The
  metric (M1) and the prior curvature in `jax_sampling.py` assume one width per map: the main work.
- **Silent-bug risk.** `prior_draws.py` accepts any subclass of `ContinuityPrior` and reads one width per map from it. A
  subclass would therefore be drawn with the wrong prior and no error. Update the draws and M1 first, or do not subclass.
- **Tried before?** Not found in the history.
- **First test,** once the sampler works: the mock galaxy with one width and with the width map, plus a mock whose age gradient
  does not follow the light. Changes the prior, so it needs the user's agreement.

**Alternatives discussed**
- *Edges only:* remove the smooth trend first and loosen only at clumps and arms. Leaves smooth gradients penalised.
- *Follow the light:* penalise departures from level + slope x log light, the slope set by the data. Allows gradients
  without allowing noise, but one slope cannot fit both an old bulge and a young clump.
- *Follow the model's own mass map:* the same with log mass instead of the image. Ties the maps together and is the most
  complicated; not pursued. The relation alone is not a prior: it also needs one on the mass map (user). Today's is uniform
  within bounds plus continuity. It uses no data, but it does not look like real galaxies and still penalises mass gradients.

## Other ideas from the same discussion (2026-12-22) [nothing run]

- **Maps of what drives a result (user: add to the plan).** Which pixels and bands pull a quantity q up or down. If datum i were
  1σ brighter, the mean of q would move by about Cov(q, model flux i) / σ_i, from the posterior draws alone. The same sum
  gives the effect of a band-wide flux error or of the continuity width. First order, noisy for single pixels, and needs a
  converged run. First check: predicted against refitted shifts on the one-zone mock.
- **Model uncertainty shared by a whole band.** The error floor is independent in every pixel, so it averages away over a
  galaxy, while a wrong stellar library or dust curve shifts many pixels together. One factor per band can be integrated out
  exactly with two extra sums. The user prefers one assumed number, such as 5%, to a detailed estimate. Changes the
  likelihood. The maps above can first show whether it matters.
- **Star formation in three age bins** (young, intermediate, old): two maps, as many as separate age and tau maps. For
  the science, since delayed-tau is rigid, not as a sampler fix. Seven bins would take the mock galaxy from 974 to about
  2,600 parameters. `ContinuityBins` exists.
- **Every observation as a linear operator** on the cube of spectra: IFU, slit, grism, lens. The user plans this for the
  future. The emulator, which stores bands, is the hard part.
- **Rejected (user):** using a mock's truth as a posterior draw to test the sampler.

## Review of the older ideas (2026-12-22, agent's reading; nothing deleted)

**Worth keeping**

| Idea | Why now |
|---|---|
| Where the swap barrier lives (split the swap ratio by pixel or region) | Cheap, and shows which pixels or bands hold up the ladder |
| Exact brightness updates (ideas_nov26 #1) | A uniform shift in log mass leaves the continuity prior unchanged, so host against AGN light becomes a 2-parameter problem without new spectra or PSFs |
| Dragging the maps along with a shared parameter (ideas_nov26 #3) | Aimed at galaxy-wide values that move slowly because the maps must follow; reuses the emulator's conditional tables |
| Several frozen metrics per temperature (ideas_nov26 #2) | An exact answer to state-dependent stiffness. Only if better coordinates are not enough |
| Randomized initialization | Gives the cold rungs different starts without a new search |
| The tau lower bound; the uniform 0–8 dust1 prior | Science questions, still open. The stiffest states of the mock galaxy are those with the smallest tau |

**Done or overtaken**

| Idea | What happened |
|---|---|
| Reflective HMC; probit bijection | The sampler now works in physical coordinates with exact reflections at the prior bounds |
| Luminosity shear | Built and tested in November, parked for TNG. The entry below predates that |
| Mock validation; the logmass trap hypothesis | Replaced by the mock galaxy, the mock quasar and the plan's test ladder |
| Low-rank metric, `reestimate=`, `hmc_length="adapt"`, identity or diagonal mass, `project_pt_cost` | Belong to the October driver, now frozen in `spased/dev/jax_pt_dev.py` |
| Tempered SMC; region-stratified extension | SMC is parked. "Explore, then sample" in the plan covers the useful part |

**Suggest closing**

| Idea | Why |
|---|---|
| Everything gated behind the compensated moves | That line was parked in October and its evaluation is no longer planned |
| Restrained integration along a chosen coordinate | Needs a coordinate per object, which the design rules exclude |
| Multi-resolution parameterization (coarse age, dust, metallicity) | The user finds it less elegant than the continuity prior (2026-12-22) |
| Taking the PSF out of the inner sampler (ideas_nov26 #4) | Its own check gave a lag-one correlation of 0.99 for fine structure |

## Gated behind the compensated-moves evaluation (`new_plan.md`)

- **NCMC wrapper around the compensated move.** Drive along the compensated map and
  let HMC absorb only the residual; the perturbation Jacobians must enter the path
  acceptance. Out of scope until E1–E4 pass; worth it if gains are on short
  displacements only with no change in basin switching.
- **Tempered transitions** as another global mechanism. Deferred, not failed.
- **Changes to the ladder or the reference** (target rejection 0.4/0.5, fewer
  replicas, shorter warmup, replica batch size, variational reference: items
  #21–23 and #26 in `new_plan.md`). They change finite-run behaviour, so they need
  their own E4 arms.
- **Spatially coupled prior-aware B features** (#25): damping with the GMRF
  precision across pixels for a true conditional-mode compensation. It changes the
  map and determinant, so it needs its own exactness review. Motivated by the
  finding that B's remaining cost is mostly GMRF prior.
- **The border for B.** Dropped from the menu because it failed (rank, divergence,
  bound) nearly everywhere it ran. Revisit if the TNG galaxy or a model with many
  shared parameters shows rotated drivers are not enough; the failure mode (border
  rank, damping) was not fully diagnosed.
- **The ± asymmetry of B's cost** (towards versus away from bounds, e.g. dust4
  −18 vs −4 at ±1 sd). A property of the map, not of the damping; a nonlinear
  damping or a driver-dependent step could address it.
- **Non-photometric data** (spectra, IFU): the feature construction covers only
  photometry.
- **A tilted ladder reference** (Fable's first suggestion): replace the prior
  reference by prior × f(s) for a few collective coordinates s, with f from a fit
  to the integrated photometry (nested sampling, broadened, floored at e⁻⁴).
  Exact; a bad f costs efficiency only. Dropped because the example was keyed to
  dust1, but a generic form (shared parameters plus map levels) may still help
  the cold-end minority-fraction problem; an offline reweighting of stored (V, s)
  pairs would test it in ~20 lines.

## Global moves and references (designed or proposed, not built)

Background: `history.md` sections 3.5–3.6. The compensated moves in `new_plan.md` are
the current attempt at the same problem.

- **Variational reference with level-coupled field scales** (after #26's stop,
  2026-10-08). The diagonal q leg was as long as the prior path on the TNG galaxy
  (V0c). D0d showed why a diagonal q cannot follow the posterior: each bounded field's
  spread over pixels follows its own level and its pile-up at a prior bound. A q with
  one latent level per field and pixel spreads that depend on it (or a q built in θ,
  where the bound is natural) would address that. Screen offline first (held-out log q
  against the diagonal q) before any bridge pilot.
- **NCMC design details** (Nilmeier et al. 2011). A palindromic protocol of small
  translations along a direction in the identity-metric coordinates, with constrained
  HMC relaxation between them (momentum and force projected off the direction),
  sign chosen with probability ½ independent of the state, and the work computed from
  the full tempered density. Direction from cluster means of stored states, with
  split-half regularization (a raw 16k-dimensional mean difference carries noise).
  Staged test: a toy two-basin target, then one coexistence temperature (AGN host
  β ≈ 0.45), T = 10 and 30 against a direct translation. It only accelerates;
  directions come from states the ladder already visited, so it cannot discover
  unseen regions. The compensated map would replace the cluster direction.
- **Tempered transitions (Neal), the screen that was put on hold.** Excursions from
  held-out β = 1 states to β ≈ 0.1 and 0.01 along the existing ladder and kernels,
  fresh random numbers per kernel application, slices off for reversibility,
  control: the same number of β = 1 updates. Question: do they return substantially
  changed, accepted states at affordable cost? `tempered_transition_log_ratio` and a
  toy test exist.
- **A reference that covers both dust1 basins** (mixture over the collective
  coordinates in unconstrained coordinates × prior for the rest; exact density and
  draws required), or a stabilized variational reference with a second leg on the
  prior reference (Surjanovic et al. 2022). Risk: a Gaussian fitted to the cold chain
  may refresh only the low basin; whether a full-state reference works is not
  established. Criterion before any driver rewrite: effective communication between
  the alternatives, not more round trips from a cold-chain-fitted reference.
- **Transport redesign, if revisited.** The failures were the estimator, the
  regularization and the map family, not data-driven transport in general. Untried:
  maps built at representative states per temperature rather than at one reference;
  collective (GMRF, PSF, coarse) couplings in the curvature surrogate; common-base vs
  pairwise maps; a small nonlinear stage (splines, coupling layers) when affine
  results show a reproducible nonlinear mismatch; neural-transport PT. Curvature maps
  from one reference are wrong exactly where the geometry is state-dependent (the
  bright core).
- **Where the swap barrier lives.** Decompose the swap log ratio by pixel or region
  to see whether it is the core parameters. Also measure local energy relaxation
  directly (V just before and after the local update at one β), because `trace["V"]`
  is recorded after swaps and cannot separate relaxation from exchange.
- **Coarse-resolution explorer** (review 2026-10-08, `archive/reviews_2026-10-08.md`):
  NRPT on binned images and a matching coarse grid, as a label-free source of
  candidate starts from several basins. Binning changes the likelihood and the
  effective prior, so the Λ reduction is not guaranteed. As an exact component of q
  it needs an evaluable full-support density on the fine grid (e.g. a mixture of
  full-support kernels around lifted coarse samples), not interpolation.
- **Data-driven cluster patterns** (Swendsen–Wang cuts, Barbu & Zhu 2005): slice or
  compensated moves on a cluster grown from bonds that weaken with the neighbour
  difference in the driver field. Needs its own bond/selection ratio for this
  continuous-state move; the existing acceptance cannot simply be reused.
- **Partial compensated swaps** (REST analogue): swap only collective coordinates
  between neighbouring replicas, followers compensated by one map-B link.
  Speculative: couplings to the moved followers remain in the ratio.
- **A marginal transformation under q** (pooled, regularized monotone maps per
  parameter and S/N class, Gaussian copula): only if D1 shows reproducible
  marginal non-Gaussianity dominates. Not thousands of independent splines.
- **A ladder-side fix for the minority fraction:** the low dust1 basin is a 2–4%
  minority over β 0.03–0.25 and its replicas must travel ~40 slots. Anything that
  keeps both basins populated through the switching range (a tilted or covering
  reference, tempered transitions) attacks this directly.

## Sampler geometry (TNG galaxy, historical fit)

- **Probit bijection** θ = lo + w·Φ(v) for doubly bounded parameters, with
  erfc-based tails for float32. Deprioritized when the tau[outer] coupling was
  found to be similar under probit, reconsidered for bound-piled parameters at the
  physical optimum. Never implemented.
- **Reflective HMC/NUTS in θ-space** for bounded parameters: preserves the prior,
  no Jacobian, avoids the funnel-like coupling. Needs a reflective leapfrog against
  ~48k oblique constraints in preconditioned coordinates; prototype fixed-length
  reflective HMC first.
- **Frozen sample-learned low-rank correction on top of T** (rank 12 from one chain,
  covariance from another, shrunk 30% to the typical variance). Screening gave
  ESS/s ×1.4–3.2 on several slow summaries; confirm with matched starts.
- **Identity vs diagonal mass**: A/B on ESS/s with matched starts (undecided).
- **Randomized initialization** y = y_MAP + ξ in the T-whitened coordinates, to
  skip the long transit from the maximally smooth reference. Compare initial
  energies and settling time first.
- **Cheaper coarse correction:** coloured probing for S (S couples only patches
  within ~2–3 patches; ~16 colours × slots HVPs instead of one per dof), a bilinear
  basis for intermediate-scale modes, GN curvature averaged over several warmup
  positions, S rebuilt away from the reference. Matters at 87×87 and larger, where
  S is ~2,900 dofs (10–20 min estimated, not measured).
- **A second source at 100×100** (planned "T4"): cost per gradient, S build time,
  cond with T, number of distinct optima, fit within 10 h. Never run.

## Region weights and exploration

- **Equilibrated region weights.** The F0(b) thermodynamic-integration check
  needs an anchor (β < 0.1, where basins switch freely) and equilibrated
  within-basin ⟨V⟩ up to β = 1. Any weight so far is exploratory.
- **Restrained integration along a chosen coordinate** as a manual weighting tool.
  Passed feasibility; not used because the coordinate must be chosen per object.
- **Lineage-flux profile as a standard `pt_report` output** and feedback-optimized
  ladder placement (Katzgraber et al. 2006, cited from memory): the fraction of
  replicas at each slot whose last endpoint was the reference locates bottlenecks
  without labels. Used in E4; not yet a standard report. The placement itself is
  now step P1 in `new_plan.md`.
- **Tempered SMC as a comparator.** Reopened 2026-10-22 as the SMC screen
  (`spased.dev.jax_smc2`, cell SMC1; status in `new_plan.md`): S0 passed on
  2026-10-25. The earlier failure (immobile slow summaries, ×4 weight scatter at
  128 particles) was the SMC pilot's configuration, not this one.
- **Region-stratified β = 1 extension (user, 2026-10-25: record, review before
  adopting).** In an SMC-based pipeline, within-region samples from fixed-β = 1
  chains started from the final particles, with more chains for sparse regions:
  region masses m_r = Σ_{i∈r} w_i from SMC; in region r, n_r chains started from
  particles of r drawn ∝ w within r; estimate E[f] ≈ Σ_r m_r · (region r's chain
  average). Plain extension (every particle keeps its weight, a few hundred sweeps)
  is the special case n_r ∝ count. Questions for the review:
  - Validity: the region average must target π_1 restricted to r. Chains that
    leave r bias it (their start allocation fixed r's share); options are the
    frozen-region constraint (target π_1 · 1_r, exact MH) or treating leavers as
    evidence the partition is not metastable. Starts drawn within r are only
    approximately π_1|r: burn-in / drift test needed.
  - Regions: discovered by the procedure itself (kinetic sets / frozen regions),
    the same on every image; never the L/M/H benchmark labels.
  - Error budget: stratification improves within-region estimates only; the
    between-region error stays that of the SMC masses (founders, front crossing)
    and should be reported separately.
  - Allocation rule for n_r (equal per region, by mass × within-region variance,
    or a floor for sparse regions) and its cost against plain extension.

## Compute (not-yet-built items)

All in the table in `new_plan.md` (#3, #6, #10–13, #16, #18, #19); build one only
when the profile shows its share f satisfies f·(1 − 1/s) ≥ 0.05. Beyond that:
- **Longer trajectories at the hot end on the TNG galaxy** (mean L 66 against 28 at
  the cold end): a kernel setting, not execution-only.
- **The AGN host's 1.05 h compile time:** check whether hourly calls recompile
  despite the persistent cache.
- **Cheaper gradients by approximation:** a low-rank SSP basis, far-IR trimming and a
  nebular-continuum merge (~2× would need approximations; the SSP matmuls are
  already compute-bound).
- **Hardware:** a newer GPU (A100/H100, likely 4–7×) or several GPUs would make 3–5 h
  per image comfortable.

## Replica-exchange kernel and driver (loose ends)

- **Rework the adaptive HMC length** (`hmc_length="adapt"`): objective of movement per
  *second* with a cost model fitted from the recorded batch timings (overhead +
  per-step), a smaller update rate and a longer window. It failed on the TNG galaxy
  because the slope from ~10 points drove large steps and the objective assumed cost
  ∝ length. Removes NUTS from the pipeline if it works.
- **Cheaper slice moves on the TNG galaxy** (a third of a sweep): fewer patterns per
  sweep, or weight patterns toward the slowest summaries. They were kept because tage
  movement collapsed without them on both images.
- **Low-rank metric with more states or a higher cutoff.** The AGN host's low-rank
  directions from 12 states per slot looked like noise; the rank rule may behave
  differently with the longer ladder rounds.
- **Preconditioner re-estimation at visited states** (`reestimate=`, never run on a
  real fit). The stars/AGN curvature in the central pixel goes from 0.009 at the
  reference to ~2×10³ at displaced β = 1 states; does re-estimation stop that from
  limiting the step? **Now the plan's G2 arm 3 (2026-10-15)**; see `new_plan.md`.
- **Map cost on the TNG galaxy:** share each declared amplitude's flux per unit
  amplitude between the amplitude map and the likelihood (target ≤ +10% per gradient;
  currently +40%).
- **`project_pt_cost`** omits the start-up delay before the first round trips (a
  replica must first cross the ladder), so "warmup + 10 round trips" is optimistic.
- **Validation still owed:** emulator against the exact likelihood on replica states
  and swap ratios (`pt_emulator_check`); the bridge preconditioner before any run that
  omits a prior from the reference; production criteria across two independent runs.
- **Luminosity reparameterization (luminosity shear)**, parked by user preference; the
  compensated maps are its state-dependent successor.
- **Multilevel delayed acceptance**, only if physical movement remains the bottleneck.

## Model and data questions (the user's call, not sampler fixes)

- **The tau lower bound:** at the physical optimum 75% of tau pixels sit within 2% of
  it (6% exactly on it). Is that bound scientifically appropriate?
- **A multi-resolution parameterization:** logmass at full resolution,
  tage/logzsol/dust2 on a coarse grid matched to where the data carry information
  (at pixel scale the GMRF outweighs the data for 4 of 5 parameters).
- **The uniform 0–8 dust1 prior** on a galaxy-wide parameter puts ~5/8 of its mass
  where young stars are fully hidden and the data cannot tell 4 from 8; that plateau
  is part of the high basin's entropy.
- **Systematic misfit:** F129–F184 under-predicted at the best fit; CASTOR bands at
  chi²/pix 0.07–0.11 (over-fitting, inflated noise or masks?).
- **The trap hypothesis:** a logmass initialization inconsistent with the initial
  stellar populations may have sent the optimizer into the 1,750-lnP-worse optimum;
  the optimizer history and the initial state's lnP would test it.
- **Mock validation:** a mock recovery with the full recipe run to convergence
  (warmup ≥ 1000, ~3,000 draws) was never completed; the one mock was unfinished
  relaxation.

## Considered and closed (for reasons other than effort)

Standalone flow or diffusion samplers (a learned map does not guarantee finding missed
regions), Riemannian-manifold HMC (no affordable metric and integrator demonstrated),
ChEES/SNAPER (assume chains on one common target, which temperature slots are not),
full-dimension nested sampling, ensemble samplers, Laplace/INLA region weights, a denser
ladder as the first fix (worst pair acceptance already 0.58). From the 2026-10-08
review: persistent momentum across sweeps (longer trajectories gave no extra movement
on the slow summaries), infinite-swap moves (a state spreads only 1–2 slots per
sweep at these rejections), equi-energy jumps (no energy overlap between distant
levels at this dimension). They stay closed unless the premise changes.
