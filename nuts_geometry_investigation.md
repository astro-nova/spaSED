# NUTS geometry in the spaSED 2D fit: condensed findings

Status as of 2026-10-01. The full chronological record, with every
intermediate number and the review exchanges, is in
`nuts_geometry_investigation_full.md`. All runs use the GPU server in float32.

## Bottom line (2026-10-01): planned changes and expected effect on posteriors

The investigation is finished as far as pipeline decisions go. From here on,
tests are run only if they change a general pipeline decision; answers
specific to this galaxy (such as the A/B weight) are out of scope.

**Planned changes** (numbers refer to the backlog below):

| # | Change | What it fixes | Evidence |
|---|---|---|---|
| 1 | Coarse-grid correction T next to `mass_chol` | Trajectories that never U-turned: smooth, extended directions in the faint outskirts that the per-pixel blocks miss | Condition number 3.8×10³ → about 120; the pilot U-turned 100% of the time, with no divergences |
| 2 | Build the preconditioner at the Jacobian-adjusted mode, not the physical MAP | At the MAP many parameters sit on their bounds, which spoils the geometry there | At this mode: condition number 120, no negative eigenvalues |
| 3 | Multi-start, staged MAP | Starting in a trap: the original MAP was a local optimum 1,750 lnP below the best | All 5 starts reached the same best optimum |
| 4 | Identity vs diagonal inverse mass as an option | The diagonal mass worsened the spectrum, yet gave better median ESS in one test | Undecided; A/B it once implemented |
| 5 | `assess_inverse_mass_matrix`: Lanczos with residuals, both ends of the spectrum, step size and trajectory length from the actual metric | Power iteration underestimated the condition number by about 80× | Lanczos vs power iteration on this fit |
| 8 | Multimodality detection: chains from dispersed starts and from each distinct optimum, per-chain summaries, a warning when they disagree | Chains silently settling in different regions | Regions A and B (§3) |
| 9 | SSP basis column split | Half of the basis matmul work is wasted | About 1.35× faster (exact, §6) |
| 6 | Experimental, off by default: slice moves, randomized init, probit, reflective HMC, restrained integration | Not needed for the main path | Varies; restrained integration passed its feasibility test (§4) |
| 7 | Checks: transform round-trip, physical target unchanged, gradients, resume | Bugs | n/a |

**Expected effect on the posteriors:** clearly better within a region; only
partly better globally.

What improves:
- **The chains start in the right basin.** Previously the whole fit could sit
  in a local optimum that was 1,750 lnP worse, and nothing flagged it.
- **NUTS stops running out of tree depth.** The saturation was geometric, and
  T fixes it at almost no cost.
- **Each sample costs about 1.35× less.**
- **The diagnostics report the geometry honestly.**

What these changes don't fix:
1. **Distinct posterior regions.** Plain NUTS doesn't cross between region A
   (young, dusty) and region B (old, dust-free outskirts). The pipeline will
   notice that chains disagree and warn, but it won't weight the regions, so
   the posterior reflects where the chains started. Weighting stays a manual
   step (restrained integration). Population methods don't fit the budget on
   this GPU (§5, §6).
2. **Slow mixing of the outskirt parameters.** tau and tage in the faint
   outskirts are mostly set by the prior. They mixed slowly even with T:
   R-hat 1.03–1.11 in the earlier two-chain run, and region A's outskirts were
   still slow in the later pilot. This has not been re-measured with the full
   new setup at a long run length. The budget of about 800k gradients per 10 h
   is about 6,000–8,000 NUTS iterations at 100×100. That's fine for the
   well-constrained parameters, but the outskirt summaries may stay borderline.
3. **Model mismatch.** F129–F184 are still under-predicted at the best fit.
   That's a model or data question, not a sampler one.

**How to verify after implementation:**
- Fit a mock galaxy generated from the model itself, so there's no mismatch,
  with the full pipeline and 4 dispersed chains.
- Check recovery of the true parameters, R-hat and bulk/tail ESS for the
  outskirt summaries, and whether the multimodality warning fires.
- This separates sampler problems from model problems, which this galaxy
  can't do. If the outskirts still mix too slowly, the next candidates are
  slice moves or randomized initialization, tested on that mock.

## Setup

- **Model:** a 69×69 model grid, 10 filters (CASTOR uv/u/g and Roman F087,
  F106, F129, F146, F158, F184, F213), and 5 spatial parameters per pixel
  (logmass, tage, tau, logzsol, dust2) with a delayed-tau SFH. No free shared
  parameters, so ndim = 23,805.
- **Priors:** TopHat priors through a sigmoid bijection. A θ-space GMRF with
  dimensionless λ: logmass, logzsol and dust2 100, tage 95, tau 46.
- **Sampler:** BlackJAX NUTS. Sampling coordinates are `mass_chol` (a per-pixel
  5×5 Gauss-Newton block transform) plus centering on a reference point.
- **Constraints:** float32 only. Every stellar-population parameter must be able
  to stay spatial (fixing or sharing parameters is a separate scientific choice,
  not a sampler fix). logsfr_ratios stay bounded when used.

## Main findings

### 1. Why NUTS never U-turned, and the fix

- **The ill-conditioning was already present at the MAP.**
  `assess_inverse_mass_matrix` reported cond ≈ 58 ("depth ~4") because its
  λ_min comes from unconverged power iteration. Lanczos with full
  reorthogonalization gives cond ≳ 4850.
  - **Soft end:** smooth GMRF modes in faint regions. The per-pixel blocks
    over-count the GMRF diagonal, giving λ ≈ 1/(4·lam).
  - **Both ends:** PSF/rebin coupling. Smooth patterns are stiffer, and sub-PSF
    core patterns softer, than the per-pixel blocks assume. A directional
    curvature decomposition confirmed this.
- **Fix: a coarse-grid Galerkin correction on top of `mass_chol`.**
  - The transform is `T = I + V(S^{-1/2} − I)Vᵀ`.
  - V is piecewise constant over 5×5 patches per z-slot, normalized by the
    actual pixel count (~980 dofs).
  - S = VᵀAV, from exact HVPs (~1 min; ~0.1 s per HVP).
  - The result: cond went from ~4850 to ~120. Trajectories U-turn, with 0
    divergences, at ~127–208 leapfrog steps and ~22 ms per gradient.
- **Trajectory-length expectations** should use the measured step size and the
  actual metric. π√cond assumes a step at the stability limit, which in these
  runs was far from the case (e.g. ε = 0.075–0.11 against 1/√λ_max ≈ 0.44).
  Spectral timescales are heuristics, not predictions of tree depth.

### 2. The original MAP was a local optimum

**How it was found.** A NUTS chain with interleaved physical-space slice moves
jumped from the usual region to an "old, dust-free" one (energy +5000 in
sampler coordinates, tage +5–6 Gyr, dust2[outer] much lower). An optimizer
started from an old, dust-free point (tage + 5 Gyr, dust2 = 0.05) then found a
better optimum.

**Multi-start check.** All starts reach the same optimum (medians over pixels):

| start | physical lnP | tage | dust2 | tau | logzsol | logmass |
|---|---|---|---|---|---|---|
| young, dust-free | −45,072.5 | 2.53 | 0.19 | 0.20 | −0.98 | 6.27 |
| old, dust-free (+5 Gyr) | −45,072.6 | 2.56 | 0.18 | 0.20 | −0.97 | 6.28 |
| mid age, some dust | −45,072.7 | 2.56 | 0.18 | 0.20 | −0.97 | 6.28 |
| very old, dust-free, short tau | −45,072.7 | 2.52 | 0.19 | 0.20 | −0.98 | 6.28 |
| old but dusty | −45,073.0 | 2.52 | 0.19 | 0.20 | −0.99 | 6.27 |
| **old single-start MAP** | **−46,825.4** | 1.51 | 2.03 | 5.39 | −1.78 | 6.20 |

- **This is the best physical-density optimum found, and it is reproducible.**
  The old MAP was reached from the pipeline's initialization. *Hypothesis, not
  established:* a logmass initialization inconsistent with the initial stellar
  populations sent the optimizer down the age–dust degeneracy. The optimizer
  history (L-BFGS-B accepted iterates are normally non-increasing in the
  objective, but this depends on the implementation and the centred
  multi-stage termination) and the initial state's lnP would test it.
- **Its posterior mass relative to other regions is a separate question** (see
  §3). In ~24k dimensions, peak density does not determine mass.

**Fit at the best optimum** (chi²/pix, mean chi): castor_uv 0.07 (−0.03),
castor_u 0.11 (−0.10), castor_g 0.11 (+0.04), f087 0.31 (+0.16), f106 0.87
(+0.22), f129 1.22 (+0.56), f158 1.67 (+0.90), f184 0.96 (+0.67), f213 0.76
(−0.07), f146 0.62 (−0.15).
- At the old MAP, castor_uv, f087 and f129 had chi²/pix 2.4–4.0.
- f129–f184 are still systematically under-predicted.
- Low CASTOR chi² does not distinguish over-fitting from inflated
  uncertainties or masks.

**Bounds at the best optimum:** tau is within 2% of its lower bound in 75.3% of
pixels (*exactly* on it in 6.2%; median position 0.010 of the range). dust2 is
within 2% of zero in 24.4% (exactly 0 in 0.7%). tage, logzsol and logmass are
not near bounds.

**Finite, Jacobian-adjusted reference.** A physical optimum on a bound has no
finite logit coordinate. The code maps exact endpoints to 10⁻⁴ of the range, a
numerical choice, not a transformed-density mode. With T built there, the
spectrum had one negative eigenvalue (−0.016, core tau/tage) and near-zero ones
(scattered bound-pinned tau pixels). So the reference was moved:
- **Method:** maximize log p_u = log p_θ + log|J| in bare sigmoid coordinates
  (L-BFGS, 592 iterations, 33 s, starting from the best optimum).
- **Result:** log p_u +26,609 (physical −2406, Jacobian ≈ +29,000). Physical
  lnP −45,073 → **−47,479**. Positions in range (5/50/95%): tau
  0.497/0.502/0.507, dust2 0.32/0.39/0.42, tage 0.46/0.48/0.49, logzsol
  0.40/0.43/0.44.
- **Reading (narrow):** boundary pile-up at the physical MAP does not
  establish boundary-concentrated posterior mass. The move of a
  coordinate-dependent mode says nothing directly about the marginals. The
  −2406 physical-density change involves all parameters and the prior terms,
  not just the data's preference for tau.
- **Geometry here:** `mass_chol` and T rebuilt (S eigenvalues 0.0025 … 11.1,
  none negative). With T: λ = 0.044 … 5.27, no negative eigenvalues,
  cond ≥ 120, converged Ritz pairs (residuals ≤ 0.007). Extremes: logmass in the
  core (soft, sub-PSF), tage/logzsol in the core, and stiff logmass near the
  core.
- **This is the best demonstrated reference for these experiments** (it has
  good measured geometry), not a universal prescription. It is not necessarily
  typical of the posterior; none of the three special points is.

### 3. The posterior has two regions that plain NUTS doesn't connect

**Four-chain pilot.** T built at the finite reference, identity mass, step size
tuned per chain (60 iterations of dual averaging, target 0.8; ε ≈ 0.10–0.11
after tuning), max tree depth 10, 20 min per chain.

| start | physical lnP | Jacobian term | tau[outer] |
|---|---|---|---|
| ref + ξ1 | −59,818 | −57 | 5.07 |
| ref + ξ2 | −59,801 | −68 | 5.19 |
| physical optimum ("physbest") | −45,073 | −29,015 | 0.20 |
| old trap | −46,825 | −7,773 | 5.38 |

Sampler behaviour: 127–208 leapfrog steps, acceptance 0.88–0.91, no divergences
after tuning.

Second-half means (92 draws per chain):

| summary | ref+ξ1 | ref+ξ2 | old trap | **physbest** |
|---|---|---|---|---|
| tage[core] | 2.11 | 2.17 | 2.12 | **7.69** |
| tage[outer] | 1.41 | 1.52 | 1.45 | **7.87** |
| dust2[core] | 1.57 | 1.54 | 1.55 | 1.19 |
| dust2[outer] | 1.97 | 1.92 | 1.94 | **0.33** |
| tau[core] | 0.45 | 0.44 | 0.44 | 1.60 |
| tau[outer] | 1.32 | 1.23 | 1.26 | 0.87 |
| logzsol[mid] | −1.79 | −1.79 | −1.78 | −1.71 |
| logmass[core] | 8.32 | 8.33 | 8.32 | 8.56 |

Energy terms, first third → last third:

| chain | physical lnP | Jacobian term |
|---|---|---|
| ref+ξ1 | −58,522 → −58,433 | −7,831 → −13,358 |
| ref+ξ2 | −58,486 → −58,358 | −8,374 → −13,505 |
| old trap | −58,482 → −58,402 | −9,505 → −13,487 |
| physbest | −56,710 → −56,841 | −17,851 → −21,293 |

- **Region A** (three chains from very different starts, within ~100
  iterations): ~2 Gyr, dusty, metal-poor. It coincides with where all the
  earlier long chains sat.
  - Within A, core summaries mix better than the outskirts (R-hat 1.06–1.09,
    ESS 24–44), but this short pilot has not established convergence.
  - The outskirts don't: tau/tage/dust2[outer] and logzsol[mid] have R-hat
    1.37–1.77, ESS 4–7, from ~100 draws per chain.
- **Region B** (the physbest chain): ~8 Gyr, nearly dust-free outskirts, core
  logmass +0.24 dex. The chain started at the physical optimum (tage ~2.6) and
  drifted there.
- **B is stable.** A 30-minute continuation (540 iterations, fixed ε) kept
  physical lnP at −56.7k … −57.1k, the Jacobian term at −20.9k … −21.9k,
  tau[outer] at 0.85–0.89 and dust2[core] at 1.14–1.27. No drift toward A.
- **Data fit at each chain's last position (total chi², per band):**

  | chain | total | castor_uv | castor_u | castor_g | f087 | f106 | f129 | f158 | f184 | f213 | f146 |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | ref+ξ1 (A) | 11,693 | 663 | 328 | 148 | 751 | 456 | 992 | 465 | 165 | 4350 | 3376 |
  | ref+ξ2 (A) | 11,819 | 710 | 344 | 156 | 736 | 486 | 930 | 457 | 161 | 4423 | 3416 |
  | old trap (A) | 11,752 | 671 | 299 | 153 | 748 | 480 | 949 | 464 | 161 | 4438 | 3391 |
  | **physbest (B)** | **9,069** | 142 | 73 | 79 | 155 | 309 | 361 | 458 | 265 | 3850 | 3378 |

  **B fits better by Δchi² ≈ 2700**, mostly in the CASTOR bands, f087, f106
  and f129. Much of B's ~1600 physical-lnP advantage is the fit.
- **Sampler-coordinate density:** B is ~6400 *lower* (the Jacobian; many
  near-bound pixels). The Jacobian is correct bookkeeping for the change of
  coordinates, not a penalty to be removed.
- **Crossings:** plain NUTS never crossed, in either direction. The only crossing
  seen was A → B, by a slice-augmented chain, once.

**Slice-move validation.** The 1-D slice update in physical space (randomized
stepping-out, interval clipped to the bounds, shrinkage) was tested on a 2-D
bounded, correlated, near-bound target, with 4 fixed directions (including
negative components) and 38k iterations:
- mean θ₀ 0.1893 ± 0.0010 vs 0.1901 exact; θ₁ 0.7734 ± 0.0009 vs 0.7719.
- variances 0.01672 vs 0.01691 and 0.01948 vs 0.01965.

It passed a known-target validation. That isn't proof that the full-model
integration (the θ ↔ y conversions) is bug-free. The round trip
y → θ → y has Euclidean norm error 6×10⁻⁴ over all 23,805 coordinates in
whitened y units (float32), i.e. ~4×10⁻⁶ RMS per coordinate. Its effect on the
physical parameters and log density was not measured separately.

**Mass-ratio attempts so far (inconclusive):**
1. **Translation importance check** in y (Δy = mean_B − mean_A, last ~150
   iterations of each chain). Shifted A draws land on B's summaries
   (tage[outer] 7.84 vs 7.85, dust2[outer] 0.34 vs 0.35).
   - **A → B:** per-draw log ratio median −6179 (physical part **+1751**,
     Jacobian part ≈ −7900).
   - **B → A:** median −36,659 (physical part **−43,355**).
   - **Both directions negative:** failed overlap diagnostics, not bounds. The
     identity only gives Z(B ∩ (A + Δ))/Z(A), and finite samples miss the rare
     large weights.
2. **Density along straight segments between valid states,** relative to a = 0
   (a = 0, 0.1, …, 1):

   | segment | physical lnP profile | sampler-density profile |
   |---|---|---|
   | A draw → B draw (4 pairs) | +400–650 at 0.1; shallow dip ≥ −500 at 0.2–0.4; +2500–2800 at 0.9; +1260–1630 at 1 | +2000–2900 through the middle; −6500 to −7600 at 1 |
   | mean_A → mean_B | 0, −2035, −4185, −5733, −6558, **−6632**, −5965, −4592, −2701, −679, +911 | 0, −648, −2059, −3291, −4137, −4546, −4542, −4218, −3889, −4217, −6521 |

   - **The draw-to-draw profiles are dominated by roughness averaging.**
     Averaging two independent rough GMRF fields halves the roughness penalty,
     a gain of ~5700 at a = 0.5.
   - **The mean-to-mean line shows a density valley of ~6600** along that
     interpolation. It is not a measured free-energy barrier: dust, mass,
     metallicity and spatial structure can adjust along other paths.

**The central open question is the relative posterior mass of A and B.** The maps
differ completely between the two (2 vs 8 Gyr; dust2[outer] 1.9 vs 0.3).

### 4. Restrained sampling along s = tage[outer] (stopped after the feasibility test)

**Scope decision (2026-10-01):** the A/B weight for this particular galaxy is
out of scope. Tests continue only where they change a general pipeline
decision. The full restrained grid was therefore **not run**. What carries
over to the pipeline is the method and its feasibility result: restrained
integration is a working, but manual, way to weight regions once they are
detected. It needs a collective variable that separates them, which has to be
chosen per object.

**Method.**
- **Collective variable:** s(y) = mean tage over the outer region (r ≥ 15 px
  from the core), in physical units. It is differentiable through T and the
  sigmoid. s_A ≈ 1.45, s_B ≈ 7.85 Gyr.
- **Restrained target:** π_c(y) ∝ π(y)·exp[−κ(s(y) − c)²/2], i.e.
  `logdens(y) − κ(s − c)²/2`, keeping the original Jacobian and priors. Every
  spatial parameter stays free.
- **Exact mean force:** for G_κ(c) = −log ∫ π·exp[−κ(s − c)²/2],
  G_κ'(c) = κ(c − ⟨s⟩_c). Integrate over the **centres c**, not the observed
  ⟨s⟩, which is only the approximate umbrella-integration route. **No
  stiff-restraint approximation is needed in this formulation.** The remaining
  errors come from sampling, numerical integration, endpoint isolation and the
  estimation of h_A and h_B. Different fixed κ give different mean-force curves
  but should give consistent *corrected* regional odds, which makes a useful
  check.
- **Regional odds with explicit endpoints:**
  log P(B)/P(A) ≈ −[G_κ(c_B) − G_κ(c_A)] + log h_A − log h_B, with
  h_R = E_{π|R}[exp(−κ(s − c_R)²/2)] from unrestrained regional samples.
  This requires each endpoint restraint to isolate its region.
- **Regions as explicit sets in physical-summary space,** not chain labels:
  A = {tage[outer] < 3 Gyr}, B = {tage[outer] > 6 Gyr}, to be refined with
  dust2[outer] if needed once the s-profile is known.
- **Uncertainty:** at a fixed centre, MCSE(Ĝ'_κ) = κ·MCSE(s̄), with MCSE(s̄)
  from autocorrelation-aware batch means or a spectral estimate, not bulk ESS.
  Propagate it through the quadrature, then check grid refinement and agreement
  between passes separately. **Acceptance criterion for a window:** extending
  it no longer changes its force estimate by more than its MCSE.
- **The endpoint correction may be the bottleneck.** With restraint width
  δ = 1/√κ much smaller than the regional spread σ_R (~0.07 Gyr), only a
  fraction ~δ/σ_R of the unrestrained draws contribute much to h_R. So inspect
  the weights and their effective number, computed in log space for float32.
  If too few contribute: use a softer common κ, or release each endpoint
  restraint in stages within its defined region. Don't fall back silently on a
  Gaussian-width approximation.
- **Why not overlapping windows with MBAR (yet):** feasibility depends on the
  actual F(s) profile, which isn't known. The ~6600 path valley does not imply
  a free-energy barrier that large. Mean-force integration avoids the overlap
  requirement but needs equilibration within each window, enough grid
  resolution, and control of the restraint approximation.

**Implementation details.**
- κ = 2/|∇_y s|², evaluated at an A state, so that the restraint adds a
  stiffness of ~2 in sampler coordinates, comparable to λ_max with T. This
  controls only the local sampler stiffness; it doesn't guarantee confinement
  elsewhere.
- **Per run:** the centre is dragged linearly from the starting s to c over 40
  iterations, held for 20 iterations while the step size adapts (dual
  averaging, target 0.8), then 150 draws at the fixed centre. The NUTS state is
  re-initialized whenever c changes.
- **Recorded:** s, the regional summaries, physical lnP every 10 draws, and
  leapfrog counts and divergences.

**Feasibility test:** one central window at
c = (s_A + s_B)/2 ≈ 4.65 Gyr:
- run A_k: started from an A state, κ;
- run B_k: started from the B state, κ;
- run A_k4: started from an A state, κ/4.

Checks:
- **Localization:** ⟨s⟩ close to c, small sd(s).
- **Agreement between A_k and B_k** on dust2, tau, logmass and physical lnP at
  the same restrained age, as distributions and traces, not just final means.
  If they disagree, first tell continued relaxation apart from persistent
  branches. Persistent branches would make a second restrained coordinate (dust)
  a plausible remedy, not an automatic requirement.
- **Stability:** mean force in the first half vs the second half, against its
  batch-means MCSE.
- **Softer κ:** whether the window stays localized. The exact mean force is a
  different quantity for each κ, so the values aren't directly comparable.

If the test succeeds, the plan is a 9-centre grid in two passes (dragged from
A and from B), refined where F' changes quickly. Then a sensitivity test in κ,
the endpoint correction, and uncertainties including grid error and
autocorrelation.

**Feasibility result** (2026-10-01; runs A_k and B_k; A_k4 skipped):
- **Setup:** s_A = 1.438 ± 0.080, s_B = 7.838 ± 0.027 Gyr; κ = 3.49×10³
  (restraint width δ = 0.0169 Gyr); centre c = 4.638 Gyr. Each run: 150 draws at
  the fixed centre, ε 0.113–0.118, 255 leapfrog steps, 0 divergences, ~5.8 s
  per draw.
- **Localization:** ⟨s⟩ = 4.722 in both runs (sd 0.015–0.017), offset 4.9
  restraint widths: localized.
- **Mean force, G_κ'(c) ± batch-means MCSE:** A_k −291.8 ± 4.8 (halves
  −295.9 / −287.6); B_k −291.1 ± 8.7 (halves −298.8 / −283.4). The two
  starts agree, and it is stable within ~1–1.5σ between halves.
- **Conditional distribution at c, second halves (A-start vs B-start):**

  | summary | A-start | B-start | diff/err |
  |---|---|---|---|
  | tage[core] | 4.672 | 4.697 | −0.7 |
  | dust2[core] | 1.251 | 1.242 | +1.2 |
  | dust2[mid] | 0.909 | 0.897 | +1.5 |
  | dust2[outer] | 0.635 | 0.626 | +1.3 |
  | tau[core] | 0.842 | 0.870 | −1.3 |
  | tau[outer] | 0.610 | 0.605 | +1.2 |
  | logzsol[mid] | −1.755 | −1.727 | −1.5 |
  | logmass[core] | 8.473 | 8.468 | +2.5 (Δ = 0.005 dex) |
  | physical lnP | −56,748 ± 114 | −56,734 ± 98 | |

  Trends between halves are small. **The two starts reach the same
  conditional distribution, so a single coordinate s is adequate at this
  window;** no hidden branch in dust or tau.
- **Endpoint correction is feasible at this κ:** h_A has an effective 23.8 of
  90 draws carrying weight, log h_A ≈ −1.73; h_B has 42.2 of 60, log h_B ≈
  −0.69. So log h_A − log h_B ≈ −1.0, negligible next to the ΔG scale.
- **Reading:**
  - **The mean force at mid-age is strongly negative** (G decreases toward B).
    For A to be a basin, G' must change sign somewhere between s_A and c,
    i.e. there is a barrier on the A side of the midpoint.
  - **The physical density at the window (−56.7k) matches region B's
    (−56.8k) and exceeds A's (−58.4k).** Once the other parameters relax,
    mid-age states fit as well as B. The ~6600 "valley" along the straight
    mean-to-mean line was an artifact of that interpolation.
  - **The magnitude of log P(B)/P(A) is not established** from one window.
    The full grid is needed: at least 8 more centres in one pass, ~20 min each
    at the current settings, ~2.5–3 h. Optionally a "release" test: drop the
    restraint from the window's final states and see which region unrestrained
    chains fall into.

**Alternatives kept in reserve:**
- Replica exchange between adjacent windows.
- Validated physical-space collective slice moves, including fixed, coupled
  age–dust–mass directions, run from both regions while recording occupancy.
  Occupancy estimates mass; transition counts don't.
- Reflective θ-space HMC: a structural pipeline project, prototyped as
  fixed-length HMC first. Its crossing benefit is untested.
- General tempering.
- Separate per-region evidence calculations. These need a common
  normalization: region-restricted priors require their prior-mass ratio.

**Open questions for review:**
1. Is s = tage[outer] an adequate restraint coordinate, or should dust (or a
   combined age–dust–mass direction) be restrained from the start?
2. Is the restraint stiffness and the window length (150 draws, slow outskirt
   mixing) adequate for mean-force estimation, and how should its uncertainty
   be quantified?
3. Is the endpoint correction via h_A and h_B practical when the regional s
   spreads (~0.07 Gyr) are much wider than the restraint width?

### 5. Population-method screens (SMC / parallel tempering feasibility)

**GPU throughput of a fixed-length HMC move** (20 leapfrog steps, ε = 0.1,
vmapped over particles):

| batch B | s per move | ms per particle-gradient | accept |
|---|---|---|---|
| 1 | 0.42 | 20.9 | 1.00 |
| 4 | 1.48 | 18.6 | 1.00 |
| 8 | 3.08 | 19.2 | 0.86 |
| 16 | out of memory (7.6 GB allocation) | — | — |

**One particle already saturates the GPU.** Batching gives no throughput
gain, so any population method (SMC particles, PT replicas) costs about
N × the single-chain gradient cost. Rematerialization could fit larger
batches in memory, but wouldn't make them faster. **The total budget is
therefore set by the number of gradient evaluations:**
- at 69×69, ~19 ms per gradient;
- at 100×100, roughly ~45 ms;
- so a 10-hour run is ~800k gradients, i.e. ~4000 NUTS iterations of ~200
  leapfrog steps in total, across all chains, particles or replicas.

**Reference quality** (spread of log π − log q):

| reference | q-draw sd per component | sd within A draws | sd within B draws | mean(B) − mean(A) |
|---|---|---|---|---|
| single N(y_ref, I) | 54 | 8478 | 11,093 | +171,581 |
| N(μ_A, I) + N(μ_B, I) | 130 / 248 | 7419 | 9613 | +86,768 |
| N(μ, 0.5I) mixture | 129 / 228 | 15,035 | 19,481 | +179,966 |
| diagonal A/B fit (shrunk) | 1262 / 6737 | 252 | 218 | +2032 |

(An earlier version pooled the A and B draws, mixing the between-region gap
into the "spread"; this per-region version supersedes it.)

Reading:
- **Unit Gaussians in y are good locally** (their own draws vary by only
  ~50–250 in log π), but they don't cover the regions' posterior draws (spreads
  of thousands).
- **The diagonal fits cover the draws** (spreads ~250) but their own samples are
  implausible (they ignore correlations).
- **No simple Gaussian reference works in both directions.** A usable reference
  would need its own preconditioner per region (T_A, T_B). Caveat: the A
  chains' Jacobian term was still drifting, so the "posterior draws" may not be
  stationary.

**Conclusion:**
- **On this GPU, general population methods are unlikely to fit ~10 h at
  100×100.** With no batching gain, N particles cost N chains. A useful SMC
  (tens of particles × hundreds of tempering steps × rejuvenation moves) needs
  far more than ~800k gradients.
- **The biggest lever for every method is the cost per gradient.** Profiling and
  optimizing the forward-model gradient is a general priority.
- **Pragmatic pipeline:** baseline chains → detect multiple regions → targeted
  weighting only when needed. The restrained integration along a coordinate
  validated by two-sided agreement passed its feasibility test. SMC stays an
  option if the gradient cost drops substantially.

### 6. Gradient cost audit (GTX 1080 Ti, 69×69, 10 bands)

The sampler gradient takes 21.9 ms. Cumulative value-and-gradient timings:

| stage | v+g (ms) |
|---|---|
| spectral model (`SSPStars` ssp basis + delayed tau, nebular lines/continuum, Calzetti, DL07) | 18.7 |
| + filter projection | 19.5 |
| + PSF + rebin | 21.1 |
| + likelihood + priors | 22.0 |
| + bijection, `mass_chol`, coarse T | 21.9 (no measurable cost) |

- **The backward pass costs about 2.2× the forward pass.** Temporary memory is
  about 0.4 GB per gradient.
- **The SSP basis matmuls dominate.** The basis is (13 Z × 107 ages = 1391) ×
  1936 wavelengths. One (4761 × 1391) @ (1391 × 1936) product takes 3.0 ms
  forward, about 8 TFLOP/s, close to the card's peak, so it is compute-bound
  and already efficient. The code does two such products (young and old), and
  each needs an equal-sized product in the backward pass, so about 11–12 ms of
  the 18.7 ms.
- **The SFH integration** on the 3002-point time grid takes 2.5 ms (v+g).
- **The rest** (about 4–5 ms) is nebular, dust, dust emission and the elementwise
  work.
- **Nebular components** (θ → photometry v+g, by removing each component in
  turn):
  - **Lines, 166 of them:** 1.4 ms (7%). A shorter line list (only lines
    strong in the bands) would save about 1 ms at most.
  - **Nebular continuum:** 2.25 ms (11%), plus 140 MB of temporary memory. The
    cost is the two extra full (pixel × wavelength) channels, not the
    12-component SVD. Since nebc_young/old get the same attenuation as
    stellar_young/old, adding them into the stellar channels before dust would
    be exact and recover most of it (optional backlog item).
  - **Neither is a major lever.**
- **The wavelength grid is already binned to R = 500,** with 1936 points. About
  460 of them lie at 100 µm – 1 cm rest.
- **Achievable speed-up:** about 1.35× from the exact young/old column split
  (backlog 9). Up to about 2× with an approximate low-rank basis plus far-IR
  trimming. This is below the 3× threshold set beforehand, so population
  methods stay out, and the compute limit (about 800k gradients per 10 h at
  100×100) stands.

## What was tested and didn't work (or was withdrawn)

- **Global GMRF whitening** (`whiten_gmrf`, all 5 parameters): cond worsened to
  ~1.2×10⁵. It over-stretches data-dominated core modes, and the bounded
  transform breaks its isotropy.
- **A low-rank Lanczos correction alone:** the soft spectrum is dense
  (hundreds of directions); rank 45 only halved cond.
- **A sparse block + GMRF-coupling metric:** it fixed the soft end but made the
  stiff end 4.5× worse (missing PSF coupling); cond ~1180.
- **The partial-GMRF α sweep:** no gain.
- **A dense metric:** it doesn't fit in GPU memory, even at 69×69.
- **Diagonal mass adaptation (`window_adaptation`):** it worsened the MAP
  spectrum (cond 117 → 1773) yet gave a higher median ESS in one short test.
  Undecided; keep identity vs diagonal as an option.
- **PCA of the draws as a guide to a correction:** mostly a high-dimensional
  sampling artifact. A reproducible tau/logzsol subspace was 3–5× broader than
  typical directions.
- **A frozen rank-12 PCA correction P:** 1.4–3× ESS/s gains on some slow
  summaries, none on tau[outer]. Screened at the old reference only;
  unconfirmed.
- **Marginal logit-stretching diagnostic:** modest, and not explanatory.
- **The conditional contrast check** (u-contrast scale tracking tau[outer]):
  an association only. The "energy-limited mixing" argument was never tested
  by intervention.
- **The probit transform:** not implemented. Deprioritized for the old-mode
  coupling; possibly relevant to bound-seeking parameters.
- **Translation-based mode-jump importance estimates of P(B)/P(A):** failed
  overlap diagnostics (both directions strongly negative). Not bounds.
- **A straight translated θ-path from A draws:** it leaves the bounds. The
  correct test uses segments between valid states.
- **Withdrawn claims:**
  - "cond ~42–58 means the geometry is fine";
  - "the bound pile-up means the mass is at the bounds";
  - "a single dominant mode, sample it only";
  - "the barrier is an artifact of the coordinates" (the Jacobian is correct
    bookkeeping; reflection may change the dynamics, not the mass);
  - "MBAR would need thousands of windows" (inferred from a density valley,
    not a free-energy barrier).

## Pipeline lessons and implementation backlog

**Lessons:**
1. **Find the right basin deliberately:** an integrated-SED global fit
   (5 parameters), a logmass initialization consistent with those stellar
   populations, staged optimization (logmass first), and a cheap multi-start
   check (3–5 starts).
2. **Build the preconditioner and centre at the Jacobian-adjusted (u-space)
   optimum,** not at the physical MAP, when parameters sit on bounds.
3. **Validate sampling** with ≥4 dispersed chains (including starts from every
   known region), rank-normalized split R-hat, bulk/tail ESS and occupancy.
4. **Test on mock data** generated from known parameters, to separate sampler
   issues from model mismatch.

**Backlog** (implement once the investigation is finished):
1. A coarse-grid correction T as a library option next to `mass_chol`, stored
   and validated in `warmup_result`. Coloured probing for S is optional,
   validated against the directly built S.
2. Finite, Jacobian-adjusted reference optimization for centering and building
   the preconditioner.
3. Multi-start / staged MAP.
4. Identity vs diagonal inverse mass as an explicit option.
5. `assess_inverse_mass_matrix`:
   - Lanczos with residuals instead of power iteration;
   - parameter/pixel breakdowns for both ends of the spectrum;
   - trajectory estimates from the actual step size and metric, labelled as
     heuristic.
6. Experimental:
   - physical-space collective slice moves interleaved with NUTS;
   - randomized initialization (y_ref + ξ);
   - probit bijection;
   - reflective θ-space HMC (prototype as fixed-length HMC first);
   - restrained sampling / thermodynamic integration for multimodal posteriors.
7. Implementation checks: transform/inverse consistency, unchanged physical
   target, gradients, resume behaviour.
8. Multimodality detection as a pipeline step: dispersed chains (including
   one from each distinct optimum of the multi-start MAP), per-chain summaries
   of physical lnP, the Jacobian term and regional parameter means, and a
   warning when the chains settle in different regions. Weighting the regions
   stays a manual, expert step (restrained integration) for now.
9. Gradient cost (profiled 2026-10-01, see §6): split the `SSPStars(basis="ssp")`
   basis by age columns (young product over the 40 young ages, old product over
   the 67 old ones), so the two products together cost one full product.
   This is exact and saves about 6 ms of 21.9. Optional and exact: merge the
   nebular continuum into the stellar young/old channels before dust (same
   attenuation; about 1.5–2 ms). Optional and approximate: a low-rank
   factorization of the SSP basis, validated against photometry errors, and
   trimming the far-IR end of the wavelength grid where no band or dust model
   needs it.

## Saved files (server)

| file | contents |
|---|---|
| `theta_map.npy` | old-trap MAP |
| `theta_best.npy` | best physical optimum |
| `theta_ref.npy` | Jacobian-adjusted reference |
| `mass_chol_ref.npy`, `S_coarse_ref.npy` | preconditioner at the reference |
| `pilot4_*.npz`, `pilot4_physbest_cont.npz` | four-chain pilot and B continuation (summaries, energies, positions every 5 draws) |
| `chain_A/B.npz`, `screen_*.npz` | older runs at the trap reference |
| `restrained_*.npz` | feasibility test (in progress) |
