# Compensated collective moves: full design and log to 2026-10-07 (archived)

Archived verbatim from `todo/new_plan.md` on 2026-10-07, when the plan was
rewritten as a short work order. Contains the full design of maps A and B,
Astra's exactness notes, every stage result, and the ladder-profile review request.


Started 2026-10-06 (plan by Fable, reviewed by Astra; maintained as the stages run).
This file is the active work order for the sampler. Related documents:
- `history.md`: what was tried before this plan, what worked and what did not
  (NUTS geometry, SMC, transport, the original proposal and its reviews).
- `ideas.md`: things that deserve a second look and have not been revisited.
- `mcmc_investigation_new.md`: background and all earlier measurements
  (§3 finding 13, §5 step 5).

**Status (2026-10-07):**
- **Map A** (AGN host, F1/F2): plain A for smoothing priors, pinning weights
  for prior-pinned followers. Works for flux-scale drivers (tage, dust1).
- **Map B** (feature-preserving, draft 3, damped features + stability screen):
  the numerical error contract passes on the AGN host (unbordered full image,
  24-pixel bordered check). B beats A by ~4–25× in Δlog-weight on the colour
  drivers A cannot move (dust4, dust_index), but reach is still ≤ 0.5 slot sd.
  The border failed nearly everywhere and is proposed for removal from the menu.
- **Execution-only speedups** (section below) are implemented, tests written,
  none run or timed on the GPU.
- **P0** (TNG plain-swap pilot) was interrupted by a power cut after 582
  production sweeps; it resumes to ~1300, then TNG F1/F2.

**Next actions, in order:**
1. Run the CPU tests listed in the compute section; validate and time the
   speedup package against the baseline revision.
2. Resume P0 to ~1300 production sweeps.
3. TNG F1 and the B test cell on the TNG galaxy.
4. Choose B's damping, schedule and window per image (#24), then decide go/stop
   for the build.

## Question

Do collective moves with **state-dependent compensation** move the slow
galaxy-wide modes faster, per wall time, than HMC plus the current slice moves,
on both images?

**Why this question.** In the AGN host pilot (80 replicas, pair acceptance 0.7)
no replica crossed the ladder in 3,442 sweeps, against ~35 expected under
independent swaps. Every diagnostic since points to one general failure, of
which the dust1 basins are only this image's instance:
- **The failure:** galaxy-wide modes barely move at cold β. These are a shared
  parameter, or a field's overall level, with thousands of pixels having to follow.
- **What has not helped:**
  - more or longer HMC;
  - more slice patterns;
  - a fixed linear compensation (`shared_coupling`, K ≠ 0);
  - one-shot learned subspace proposals.
- **Why the last two failed:** both were fixed at one reference, or held the rest of
  the state fixed. The likelihood pins the collective coordinates to the
  remaining pixel fields, so a one-shot jump loses 10²–10⁴ nats even within a
  basin.

**What stays fixed:** the tempering ladder as the global mechanism (insurance
against real gaps, and discovery), the local kernel (HMC, amplitude map,
low-rank metric), the emulator and the priors.

**Out of scope until the evaluation passes:** an NCMC wrapper, changes to the
ladder or the reference.

## The move

- **Driver:** a shared parameter, or a spatial parameter times an existing
  slice pattern (constant, radial hats). Amplitude fields are drivers only
  under B and C, where non-amplitude followers carry the compensation; under A
  they are followers only. The menu comes from the model structure, never
  from the image.
- **Followers:** each pixel's other parameters shift to cancel the driver's change in
  that pixel's model fluxes, evaluated at the current state.
- **Exactness:** the orbit must be the iterates (or a continuous family) of one
  invertible map with known Jacobian. A least-squares response re-solved at the
  endpoint is **not** its own inverse.

**Coordinates and target density** (proposed; part of the exactness review).
A unit Jacobian holds only in a stated coordinate system, so all maps act in
one system and the density along the orbit is the tempered target
π_β ∝ q·exp(βV) expressed in it:
- **Drivers** move in the sampler's bijection coordinate u (unbounded):
  u → u + s for a shared driver, u_p → u_p + s·pattern_p for a spatial one.
  Density factor |dθ/du| at each driver value.
- **Followers** move in edge-damped coordinates z = H(x) of their physical
  value x (log10 for amplitudes): H(x) = x farther than ε from both bounds,
  H(x) = lo + ε + ε ln((x − lo)/ε) within ε of the lower bound, and the
  mirror image at the upper. H is C¹, maps the prior box onto ℝ, has a
  closed-form inverse, and gives the density factor
  h(x) = dx/dz = min(1, (x − lo)/ε, (hi − x)/ε). A shift in z is a bijection
  of the box: in the interior it is the flux-compensating shift; toward a
  bound it shrinks geometrically, so bound-adjacent pixels (13% of the AGN
  host's log_lagn_5500 pixels lie within 0.1 dex of its floor) cannot leave
  the box. ε is a fixed fraction of each prior range (start at 2%).
- **Logarithms:** g is a flux per unit amplitude, so an amplitude follower
  shifts by Δz = [ln g(φ) − ln g(φ′)] / ln 10 dex. g is floored with
  `safe_log`; the shift stays a difference of one function of the driver, so
  composition and the unit Jacobian survive, and the compensation simply
  stops where g sits at the floor.
- A constant shift in physical log-amplitude is **not** constant after the
  sigmoid or the amplitude map, so the moves never act in the sampler's own
  coordinates. After a move, those (bijection, amplitude map, preconditioner,
  metric) are recomputed from the physical state, as after a swap.

Three maps, tried in this order:

| map | followers | exact because | sampler along it |
|---|---|---|---|
| **A. Amplitude-only family** | each component's log-amplitude per pixel (logmass, log_lagn_5500, ...) | in the coordinates above, the shift [ln g_p(φ) − ln g_p(φ′)]/ln 10 does not depend on the follower; with **fixed** per-pixel band weights in g, shifts compose (φ→φ′→φ″ = φ→φ″): a one-parameter group with unit Jacobian | slice sampling along s with density π_β × driver \|dθ/du\| × Π h(x) (existing machinery, curved path) |
| **B. Feature-preserving map** (draft 3 below) | a data-chosen subspace of each pixel's follower coordinates (amplitudes and others); with shared parameters, the stiff shared directions too (bordered) | a per-pixel (bordered) solve keeps fixed feature combinations constant; for exact roots in the stated chart, log-Jacobian = start − end of the feature-Jacobian log-determinant; numerical exactness subject to the error contract | orbit sampler on stored iterates of F = T_h (window rule from Astra's review); weights ρ_β/\|det M\| |
| ~~C. Implicit midpoint~~ | superseded by B | same cost class, first-order cancellation only | — |

Map A relies on two things: the emulator's terms are linear in their
amplitudes (the build refuses others), and the amplitudes are log-scale. A
linear amplitude would add a per-pixel Jacobian factor.

**Flux norm.** Fixed per-pixel band weights (e.g. the data's squared S/N per
band), pre-PSF (keeps per-pixel blocks).

**Spatial-prior cost of the shift fields (after F1 and Astra's review,
2026-10-06).** F1's breakdown shows that per-pixel compensation can cancel
most of the likelihood change, but the follower shifts change the GMRF prior
by tens to hundreds of nats, in either direction. For a GMRF with precision Q
and mean m, a shift δ changes the negative log-prior by δᵀQ(x − m) + ½δᵀQδ.
The first term depends on the current field x, and including it would make a
field's shift depend on its own values, which breaks the shear structure.
- **Fixed-S A (candidate, a surrogate regularization):** shift field
  Δ̃ = S·[ln g(φ) − ln g(φ′)]/ln 10, with S = (βW + qL)⁻¹βW fixed per
  temperature. Here W is each pixel's Fisher information for its own
  log-amplitude at a reference state, and qL is the follower field's own GMRF
  precision. It penalizes the roughness of the increment only; the
  state-dependent term and the edge-damped coordinates are not in it. It stays
  exact (S fixed and linear: composition, unit Jacobian, independence from the
  follower). Whether it helps is measured by the actual prior along its path,
  next to plain A.
- **B/C with a coupled solve:** coupling the pixels of a follower field makes
  each pixel's shift depend on that field elsewhere, so it breaks the shear
  restriction too. That would need its own construction (open).
- **Weights and penalties** come from the data and the model's priors, never
  from a named degeneracy.
- **Pinning weights (adopted for A after F2, 2026-10-06):** each follower
  pixel's shift is multiplied by a fixed weight βW_p / (βW_p + q_p). Here W_p
  is its data weight for that amplitude, and q_p is the curvature its prior
  puts on the level, i.e. the row sum of the prior Hessian (parameter and
  spatial priors). Smoothing priors (GMRF) have q_p = 0 and keep the plain
  per-pixel shift. Pinning priors (e.g. a radial prior holding far AGN pixels
  at the "off" value) leave pinned, data-poor pixels in place. Fixed and
  diagonal, so A stays exact. Still a surrogate: the state-dependent prior
  term is left out, and every move is judged by the full target.

**Map B: the feature-preserving map (draft 3, after Astra's exactness
review, 2026-10-06; the proofs are summarised in "Exactness notes" at the end).**
It replaces the split shears and the implicit midpoint (C).
- **The construction is valid** for exact roots, in a stated nonsingular
  chart and with the window rule below.
- **The numerical claims are not yet approved.** Prototyping goes ahead.
  Online and production use depend on the numerical error contract (below)
  being met.

*Why not split shears.* A shear may not use a follower's own value, so its
response needs an anchor value for that follower. Both options are weak
exactly where B is needed:
- **Fixed anchor:** freezes the compensation at a reference point.
- **Moving auxiliary anchor:** weight noise that grows like √(follower
  dimensions). A rough estimate.

*Chart and density (per menu entry).*
- **Coordinates:** q = (d, c, a), with d one scalar driver, c all active
  follower coefficients (pixel and shared), a the unchanged complement. The
  move is (d, c, a) → (d + h, c′, a).
- **Shared parameters** all live in their bijection coordinate u, with a fixed
  invertible linear basis [driver, shared followers, complement] per menu
  entry. The shared followers are built with the driver's component removed,
  so a driver never lies in the span of its followers.
- **Spatial followers** live in z.
- **Density:** ρ_β(q) = π_β(Θ(q)) · |det DΘ(q)|. Θ is the full conversion to
  physical parameters.
  - **The coordinate determinant is not tempered.**
  - **What it includes:** every shared bijection derivative that changes
    (several for a rotated or bordered move, not one "driver" factor) and
    h(x) for every z coordinate.
  - **What drops out:** constant basis determinants cancel.
  - **Not included:** HMC preconditioner or amplitude-map Jacobians.

*The map.*
- **Pixel followers:** y_p = y_p⁰ + U_p c_p in z, with the complement fixed.
- **Pixel features:** w_p = P_p ℓ_p, where ℓ_p is the pre-PSF model log-flux
  per band.
- **Shared followers and global features:** shared followers c_s along U_s,
  and global features G = Σ_p V_p f̂_p in **linear** flux (log-flux sums do
  not preserve total light).
- **All preserved features together:** C(d, c, a), with dim C = dim c and
  M = ∂C/∂c.
- **One step F = T_h:** solve C(d + h, c′, a) = C(d, c, a) for c′.
- **Iterates, not a group:** the sampler uses iterates of this one F and does
  not need a group law. Exact feature preservation would give a group law only
  if every T_s picked the same solution branch, which nothing guarantees.
- **Jacobian (exact roots, nonsingular M, locally differentiable branch):**
  log|det DT_h| = log|det M(q)| − log|det M(q′)|. It telescopes along
  iterates, so the orbit weights are w_k ∝ ρ_β(q_k) / |det M(q_k)|, with
  absolute values (a negative determinant is fine).
- **Bordered factorization:** M = [[A, B], [C_b, D]], with A = blockdiag(A_p)
  and S = D − C_b A⁻¹ B, so log|det M| = Σ_p log|det A_p| + log|det S|.
  - **This is the Schur complement of the feature Jacobian,** not the
    posterior-Hessian one CLAUDE.md warns against.
  - **How S is computed:** by compensated jvps (one per shared direction),
    but only with the pixel tangent from the **current exact** A_p.
  - **Not allowed in endpoint determinants:** stale chord matrices, damped
    Newton matrices or the reference least-squares tangent. They may help find
    the root; they are not M.
- **Cancellation:** exact for the preserved combinations. The other
  n_band − k_p per pixel drift, reach the images through the PSF, and are
  paid by the target.
- **A is not B's k = 1 case (withdrawn).**
  - A linear P on log fluxes is not ln Σ w_b f_b.
  - Near the edge damping, ∂ln f/∂z = ln 10 · h(x). So B's flux-preserving
    amplitude map has Jacobian h(x)/h(x′), while A's additive shift in z has
    Jacobian 1 and gives up exact cancellation there.
  - A stays a separate explicit map.

*Shared parameters.* The AGN host has 9 shared parameters (tage, tau,
dust_index, dust_bump, dust1, dust4, two line ratios, agn_blr_fwhm) and 4 per
pixel (logzsol, logmass, dust2, log_lagn_5500). The TNG galaxy has none, so
m_s = 0 there.
- **Curvature split:** a generalized eigenproblem of the compensated shared
  curvature (Gauss–Newton + full prior, pixel priors included, after
  per-pixel elimination) against the shared prior curvature.
  - Soft directions → **rotated drivers.**
  - Stiff directions (λ > 1) → **candidate shared followers.**
- **Rank condition (separate from stiffness).** A stiff direction can be
  invisible to every global flux feature. Example: the pixels already
  preserve every band flux, so S = 0. A candidate becomes a follower only if
  the singular values of its compensated global-feature response clear a
  threshold at every fitting state.
  - **Threshold:** in noise units per prior scale.
  - **Candidates that fail:** they stay drivers or the fixed complement for
    that entry.
  - **At each link endpoint:** a conditioning check of S. Failure closes the
    link. No jitter: it would not repair a singular feature map.
- **Rotated drivers (cheap arm):**
  - **Direction:** a fixed direction in u.
  - **Followers:** per-pixel B, no border.
  - **Cost:** one table rebuild per orbit point.
  - **Limit:** the shared-to-shared relation is linear and frozen per slot.
  - **Not the failed K ≠ 0:** the pixel response stays state-dependent.
- **Cost of the border:** each Newton iteration rebuilds the conditional
  stellar table and needs m_s jvps through it.
  - **Estimate:** ~0.1–0.3 s extra per orbit point, from A's 6 ms per point,
    which includes one rebuild. Review 2 warned of up to 10×; F2 measures it.
  - **Chord iterations** may be used to find the root. The determinant uses
    the exact M at the converged point.

*Fixed settings.* They are fitted per temperature from warmup and frozen in
production; the solves always run at the current state.
- **Fitting states:** several warmup states per slot. Union the subspaces,
  then compress and rank-check, because the union can exceed the number of
  independent features. Basin labels are used only in F2's diagnostics.
- **Per pixel:** generalized eigenproblem βJᵀWJ v = λ Q̃_p v, where
  Q̃_p = (prior curvature in z, PSD-projected) + diag(1/s²) in prior-scale
  units. This stays defined for TopHat (zero-curvature) and indefinite
  priors.
  - **Directions:** U_p = the eigenvectors with λ > 1. P_p = U_pᵀ J_pᵀ W_p.
  - **Padding:** inactive slots get identity rows.
- **Freezing:** the rank is frozen per menu entry. Changing it per state would
  need another construction.
- **Menu probabilities:** fixed. State-dependent menu selection would need
  its own balance argument.
- **What this replaces:** the regularization variants (i)–(iii) and A's
  pinning weights. A binary frozen cutoff is compatible with exactness.
- **Settings depending on the unchanged complement a** are allowed in
  principle but stay fixed in the first implementation.

*Sampler along it (window rule, proved in the review).*
1. **Fixed L and h** per slot, independent of the state. Draw r uniformly
   from {0, …, L−1}.
2. **Attempt** at most r backward and L−1−r forward links. Stop each side at
   its first failed link and keep every point reached, including the current
   one. Do not redistribute unused steps or redraw r.
3. **Build successive iterates** (F forward, F⁻¹ backward) and store them.
   The chosen endpoint is the stored state, never a fresh long solve from the
   start. The existing `transport_lattice_update` evaluates T_{kh} directly,
   which is not valid for B.
4. **Pick** a point with probability ∝ w_k.

*Which links exist.*
- **Required for a link x → y:**
  - the forward raw solve converges;
  - the backward raw solve from y converges and returns x within the
    round-trip tolerance;
  - the rank and conditioning checks pass at both ends.
- **Depends only on the pair (x, y):** not on the window, its history or a
  compute budget.
- **Numerical, not physical:** a failure, including float32 underflow at the
  edge damping, is an algorithmic boundary, not proof that the feature level
  is unreachable.

*Numerical error contract (the main open exactness point).*
- **The problem with finite solves:** a finite Newton solve is not exactly
  invertible. Its Jacobian differs from the endpoint formula by the
  residual-derivative term: M(q̂′) ∂ĉ′/∂c = M(q) + ∂r/∂c.
- **Astra's one-step example** passes residual and round-trip checks at 1e-5,
  with a determinant error of 5e-7 per coordinate. That is in exact
  arithmetic; over ~16k follower coordinates it could add up.
- **Contract:** use the **smallest fixed iteration count** (Newton, then
  chord polish) whose measured whole-move error meets the threshold below.
  - **The float32 floor is sufficient, not required.** Newton converges
    quadratically, so solving to the floor makes the map exact to rounding,
    the same status as float32 leapfrog in HMC and A's 5e-7 inverse error.
  - **The count is a frozen setting,** chosen in F2 from the curve of
    iterations vs error vs seconds.
  - **Reason (user, 2026-10-06):** each extra iteration costs every link,
    so the cost has to be justified by the error budget, not by the floor.
- **Cost rule (user, 2026-10-06):** some per-move cost is acceptable, since
  B does not run every sweep. Before building anything that could roughly
  double total sampling time, estimate its share of the sweep (frequency ×
  per-move cost) and ask the user.
- **Measured in F2 on scene states,** as the iteration count and tolerance
  vary:
  - root residuals and round-trip errors;
  - window reconstruction from other window members;
  - the **whole-move** log-determinant error. The endpoint formula is compared
    with autodiff through the **actual finite solver**: per-pixel blocks with
    k_max forward tangents vmapped over pixels (the whole image in one
    pass), plus m_s jvps and m_s vjps for the border.
  - Implicit differentiation of the root equation would only reproduce the
    formula under test.
- **Pass:** whole-move log-weight errors (determinant and round-trip) well
  below the float32 energy noise of an HMC step, ≲ 0.01 nat per move.
- **Fallbacks if it fails:**
  - **Determinant error:** use the autodiff-through-solver determinant as the
    weight, at (k_max + 2 m_s)× the solve cost.
  - **Inverse error:** B is not exact as built and needs a different
    invertible construction. A generic MH acceptance with the same inexact
    inverse is not a correction. Only the explicit maps remain: A and rotated
    drivers under A.

*Cost estimate (per-pixel map).*
- **Per Newton iteration:** one forward evaluation plus k_max jvps.
- **Per link:** solving to the floor and checking the round trip takes
  roughly 6–10 iterations each way, plus one likelihood: ~0.15–0.25 s.
- **Per move:** 2–4 s with 10–20 points. F2 measures it.

*Generality: every input comes from the model, the data or the priors.*
- **Drivers:** every free shared parameter, the rotated shared directions,
  and every free spatial parameter (each component) times the slice patterns.
- **Followers:**
  - per pixel: all other free per-pixel coordinates, multi-component
    parameters per component;
  - shared: the stiff, rank-passing shared directions.
  - Tied and fixed parameters are excluded.
- **z coordinates:** from each parameter's prior bounds, with ε a fixed
  fraction of the range. Unbounded parameters use z = x.
- **Features:** the pre-PSF model fluxes in the observed filters, lines
  included. Per pixel in log flux; the global ones in linear flux.
- **Band weights:** W_pb = Σ_i R_b[i,p]² / σ_i² through each band's PSF,
  resampling and mask.
- **k_p and m_s:** set by the eigenproblems and the rank check. With no stiff
  rank-passing shared direction, the border vanishes.
- **Numerical settings:** λ > 1, the rank threshold, ε, the polish count and
  h in slot sd are dimensionless and the same for every image.
- **Generality test (build stage):** random small scenes with different
  filter sets, SFH families, with and without AGN or shared parameters, and
  multi-component parameters.
- **Not covered:** non-photometric data (spectra, IFU).

*Astra's answers (2026-10-06).*
1. **Window:** exact with the rule above, for exact mutually inverse links
   with symmetric validity. Checked exactly on 432 finite-orbit cases.
2. **Jacobian:** correct for exact roots in the stated chart, with the actual
   M at the endpoints. The bordered factorization was checked against a
   dense finite difference (0.00950811649 vs 0.00950811642).
3. **Complement-dependent settings:** allowed in the stated chart; kept fixed
   for now.
4. **The frozen λ > 1 cutoff:** compatible with exactness. It needs a
   definition for singular priors (Q̃ above) and a separate rank check.
5. **Bordered map:** exact under the same conditions, plus the border-rank
   condition.

**Open: the numerical error contract**, measured in F2. Regularization
variants (i)–(iii) from F1 are superseded by the λ > 1 rule.

## Stages

Each stage can stop the plan. Times are estimates until benchmarked.

| stage | what | new code | est. time | result |
|---|---|---|---|---|
| **F0** existing data | (a) the 1 h fixed-β extension: do the high-basin β = 1 chains settle or drift down; V gap in nats. (b) **Exploratory** consistency check: per slot, the log-odds slope of basin occupancy vs the mean-V gap between basins (thermodynamic integration). Agreement does not validate the occupancies (a constant offset passes). A β = 1 weight would need an anchor (β < 0.1, where the basins switch freely) and equilibrated within-basin ⟨V⟩ up to β = 1, which the screen-2 chains do not provide; any extrapolated weight is labelled exploratory. (c) Bin the stuck logmass offsets of the screen chains' final states by amplitude-map flux level (a < 1 vs ≥ 1). | snippets | < 1 h | **done:** (a) high basin metastable at β = 1 for ≥ 80 min, ~35 nats below; (b) occupancies not at equilibrium (log-odds change 5.0 vs 13.4 predicted over β 0.31–0.73); (c) the logmass offset is a uniform +0.65–0.71 dex shift at every flux level |
| **F1** local cost along the move | ~8 stored states per image, each driver: the compensated direction (A; B with each regularization) and the frozen one (current slice pattern). Per direction, the first and second derivatives of the log target along the map at s = 0 (forward mode; GMRF, bounds and coordinate factors included) give the cost in nats of a driver step of one slot sd and of one prior-scale unit, and a predicted reach. Also the residual flux per pixel in noise units, the follower motion in prior scales, and the conditioning of the follower Jacobians. A local diagnostic for the chosen followers at that state, not a bound on what any map can do. | snippet on the emulator Jacobian | ~1 h | **AGN host done (go):** compensated directions cost far less than frozen ones for every driver in the low basin; amplitude compensation (A) helps flux-scale drivers, non-amplitude compensation is promising for colour drivers (B tested along its tangent only); the tested blur of the shifts failed. TNG pending |
| **F2** orbit profiles | Iterate map A, then B, both directions from the same states; compare with frozen followers (current slice pattern). Benchmark one driver on one state first. | notebook prototype | ½ day | A done (AGN host); B after Astra's review and P0 |
| ~~F3~~ midpoint | superseded by the feature-preserving B | — | — | — |
| **P0** TNG baseline pilot | plain-swap pilot on the TNG galaxy with the AGN pilot's rules (`batch_size=16`): the baseline for E4 on TNG, and the stored TNG states F2 needs. Independent of F0–F3 | none | ~1 night | — |
| **Build** | modules below | library + tests | 2–3 days | — |
| **E1–E5** | evaluation below | — | see table | — |

**F1 stop rule:** stop if, for most slow drivers on both images, the
compensated predicted reach is not clearly larger than the frozen one. A large
uncancelled flux fraction in faint pixels is not by itself a reason to stop;
the cost in nats decides.

**F2 states:**
- **AGN host:** β = 1 (pilot), the displaced high-basin states (screen 2), and β ≈ 0.45 from both basins.
- **TNG galaxy:** β = 1, and β ≈ 0.1 from both branches (from P0).

**F2 first-pass drivers:**
- **AGN host:** dust1, dust4, dust_index, tage (A, then B); the logmass level (B only).
- **TNG galaxy:** the tage, tau and dust2 levels (A: logmass follows; B: the other non-amplitude parameters too).

**F2 arms for B on the AGN host** (shared parameters exist only there):
- (a) single-parameter drivers, per-pixel B;
- (b) rotated drivers, per-pixel B;
- (c) bordered B (shared followers), with single and with rotated drivers;
- a spatial driver (the logmass level) with shared followers.

Orbits run from each basin toward the other.

**Reading the arms (review 2):**
- **(b) ≈ (c)** on the leftover cases (dust1 at β 0.445, tage in the high
  basin, dust4): skip the border.
- **(c) wins:** the shared relation curves along the path, and we keep the
  border.

The full menu comes after the benchmark.

**Recorded per step:**
- β·Δ ln L and Δ ln prior, with bounds and GMRF separate;
- post-PSF residual images (spatial residuals, not just the preserved
  features);
- the coordinate factors (driver |dθ/du|, Π h) and the cumulative
  log-Jacobian (zero for A; B's start − end log-determinant, checked against
  autodiff on a small scene);
- displacement of the driver and the followers, in slot sd and in prior-scale units;
- forward-backward error, Newton failures (where, relative to where the
  target drops), followers inside the ε zone of a bound;
- for B, the numerical error contract: root residuals, round-trip errors,
  window reconstruction, and the whole-move log-determinant (endpoint formula
  vs autodiff through the actual solver), as the iteration count and
  tolerance vary;
- seconds, including the table rebuilds per orbit point.

**Reading F2.** *Reach* is the driver range over which the log target, with
the orbit's own weights (the coordinate factors; for B also the
log-determinant), stays within ~3 nats of the start. Report it in slot sd and in prior-scale units
(slot sd from the pilot can be underestimated, e.g. dust1 at β = 1), and per
second.
- **Go:** compensated reach several times the frozen reach, for most slow
  drivers, from many starts, on both images. This justifies the build and a
  short online test, not a claim that one move decorrelates the mode.
- **Restrictive:** reach close to frozen. Stop, or revise B's features.
- **A wall on a TNG branch-to-branch path:** that path is obstructed. The cause
  may be the driver, the prior or the compensation, not necessarily a
  physical fold.

## Build (only after F2 says go)

1. **Compensation settings.** These come from the model, the data and the
   priors:
   - the eigenproblems over several warmup states per slot (U_p, P_p, U_s,
     V_p, rotated drivers);
   - the band weights through each band's observation operator;
   - the driver menu.
   
   Conditional emulator tables are shared with the likelihood.
2. **Step maps** behind one interface (new state, log-determinant, success
   flag): the edge-damped coordinate H, A, and B. B is a per-pixel Newton
   solve with an optional border: Schur complement by compensated jvps,
   chord iterations allowed, and the reversibility check.
3. **Sampler along the orbit.**
   - **A:** the slice step along s with the coordinate factors.
   - **B:** a new window step, not `transport_lattice_update`:
     - stored successive iterates, with weights ρ_β(q_k)/|det M(q_k)|;
     - the window rule (r uniform, at most r backward and L−1−r forward
       links, stop at the first failed link, no redistribution);
     - the chosen endpoint taken from storage.
   - **Coordinates:** per menu entry, the chart (shared parameters in u with
     a fixed basis, followers in z) and its full coordinate density.
4. **Driver integration** in `jax_pt.py`: `collective_moves="compensated"` next
   to the slice moves. Batched over replicas, each at its own β; exact resume.
   Frozen before production: the driver menu, band weights, the follower
   and feature subspaces, ε, slice/lattice widths and move probabilities. **The compensation itself
   is recomputed at the current state in every move, production included**;
   a compensation frozen at a reference would rebuild the failed
   fixed-reference methods. Per-sweep records per driver (acceptance,
   displacement, seconds) and a cost term in `project_pt_cost`.

**Unit tests:**
- F⁻¹(F(x)) = x on scene states, for A and B (with and without the border);
- the composition property for A;
- the log-determinant against dense autodiff on a small scene: A (zero) and B (start − end, with and without the border), and B's formula against autodiff **through the actual finite solver**;
- the window rule: exact transition matrices by enumeration on finite orbits (as in Astra's check), and stationarity on a toy target with deliberately induced link failures;
- border rank: a singular border (e.g. pixels already preserving every flux) is rejected at setup and at endpoints;
- generality: random small scenes (filter sets, SFH families, with and without AGN or shared parameters, multi-component parameters);
- H: round trip, density factor against autodiff, bijection of the box;
- zero compensation reproduces the existing slice move;
- a toy curved ridge with a deliberately wrong compensation (moments and region probability correct);
- the lattice on a non-volume-preserving toy map;
- bit-identical resume;
- scene smoke tests for both model types.

## Evaluation (after the build)

All arms at matched wall time. For E1–E3, the arms are HMC + slices
(baseline), HMC + compensated moves, and HMC + both.

| test | protocol | baseline | metric | time |
|---|---|---|---|---|
| E1 fixed-β relaxation | screens 1–2 protocol, displaced starts, no swaps; AGN host β 0.02 and 1, TNG galaxy β 0.1 and 1 | AGN host β = 1, 16 slots hotter: slow offset 2.3 → 1.6 slot sd in 64 updates; β 0.02: 2.4 → 2.2. TNG: new arm | slow-summary and V offsets against wall time | 45 min per image |
| E2 ESS per hour, β = 1 | 8–16 fixed-β chains from pilot β = 1 states | same chains, HMC + slices | bulk ESS/h of shared parameters and regional means; R-hat. Measures mixing within the cold population supplied, not global coverage | 1–2 h per image |
| E3 basin switching | fixed-β chains in the coexistence range: AGN host β 0.32–0.73, TNG galaxy β 0.01–0.1 | AGN host: 0 switches above β 0.3 in 2,745 pilot sweeps. TNG galaxy: R-hat ≈ 2 between branches | switches per chain-hour, both directions | 1 h per image |
| E4 ladder segment | frozen ladders, ~700 production sweeps each: AGN host (80 replicas) and TNG galaxy (from P0) | AGN host pilot: slot MSD at lag 100 of 44–65 vs 183 null; 9.0 s per sweep. TNG: P0 | slot MSD, **lineage-flux profile**, endpoint fronts, sweep cost | 2–3 h per image |
| E5 production | two independent runs per image within 10 h, with the production criteria fixed beforehand | — | round trips with physical change, R-hat across runs, ESS | 2 × 10 h per image |

**Decision after E1–E4:**
- **Adopt** as the default collective kernel if E1–E3 show a clear gain per wall time on both images and E4 moves the replica walks toward the independent-swap rate on both images.
- **Keep as an option and consider NCMC** if the gains are on short displacements only, with no change in basin switching.
- **Drop** if no arm beats the baseline.

## Open questions and risks

- **B's features are fixed per slot.** Union over several fitting states. On
  the way to another basin they may turn ill-conditioned, so Newton fails
  where the target does not; F2 compares the two.
- **The unpreserved combinations** (n_band − k_p per pixel) reach the images
  through the PSF; F2 records the post-PSF residuals.
- **Prior-pinned followers:** measured in F2 for A (hundreds of nats). Handled
  by the pinning weights (A) and by the λ > 1 rule (B).
- **Newton on emulator tables:** they are C¹, with second derivatives that
  jump between cells, so convergence can stall short of the float32 floor.
  Such links fail; their effect is measured under the numerical error
  contract. A reversibility check alone does not make the map exact.
- **Bordered cost:** a table rebuild plus m_s jvps per Newton iteration;
  measured in F2 against the rotated-driver arm.
- **Cost:** menu size × slice/lattice evaluations per sweep must fit beside the
  HMC time. On the TNG galaxy the current slice moves already take a third
  of a sweep.
- **Exactness of the whole move:** window construction, failed steps, the
  coordinate factors and Jacobian bookkeeping need Astra's review before any
  online run.

## Execution-only speedups

Changes that keep the model, likelihood, priors, float32 precision, ladder,
kernels, proposals, tolerances, HMC length schedule (batch membership and RNG
streams) and exact resume. Outputs may differ only at float32 rounding. Gains
are the review's rough engineering guesses, not measurements, and they do not
multiply. "Link" and "window" are relative to the generic B path; "slice" is the
slice work only.

**Revisions** (no switches; run each from its own checkout):

| revision | commit | `DRIVER_REVISION` |
|---|---|---|
| baseline | `72dd05b` | `2026-10-06c` |
| implemented package ("speedup rework") | `80f835f` | `2026-10-07a` |

Use `git worktree add ../prospector2D_base 72dd05b`, a separate notebook kernel
with `sys.path.insert(0, ".../prospector2D_base")`, and never both revisions in
one kernel. Run `clear_kernel_cache()` before a new call in a session that ran the
other revision.

| # | item | gain | status |
|---|---|---|---|
| 1 | B: single-loop window (one loop of ≤ L−1 rounds per lane: backward to r, reset, forward) | 1.5–1.9× batched window (1.94× fewer rounds at B = 16, L = 13) | implemented; `test_window_matches_oracle` (20,160 cases), stationarity test |
| 2 | B: separate builds with and without the border (unbordered: M = 0, AGN host 13 → 4 tangents) | 1.3–2.0× link (AGN host), 1.0–1.15× (TNG) | implemented; `test_unbordered_build_matches_padded_spec` |
| 3 | B: compact active pixel/rank groups (solve only k_p > 0; scalar solves for k_p = 1) | 1.1–1.5× beyond #2 | not built: needs a subset-photometry path; after the profile and B integration |
| 4 | B: emulator tables once per solve (unbordered only; never cache when shared followers move) | 1.2–1.8× link (AGN host), ~1× (TNG) | implemented; error contract on the server |
| 5 | B: Newton residual from the fresh factors' flux | ≤ 1.1× link | implemented |
| 6 | B: endpoint likelihood from the endpoint flux (one shared flux→likelihood path) | 1.0–1.2× link | deferred: #4 removes table rebuilds but not interpolation, amplitude or PSF work |
| 7 | B: carried endpoint conditioning; shared LU | 1.02–1.10× link | conditioning done; LU not (benchmark against batched `inv` first) |
| 8 | Slice density carried between lines | 1.05–1.2× slice; 1.01–1.06× sweep | implemented; `test_slice_sweep_carried_density` |
| 9 | Slice tables once per slice sweep (when no pattern moves a shared parameter) | 1.2–2.0× slice (AGN host); 1.0–1.15× sweep | implemented; scene tests on the server |
| 10 | GMRF closed form along slice lines | within #8 | not built: forward model dominates each trial; needs a `SpatialPrior` interface |
| 11 | Amplitude-only slice lines (χ² quadratic in the scale) | within #9 | not built: subset of lines; build only if the profile shows they matter |
| 12 | Cache unchanged emulator terms along a slice line | 1.2–2× slice photometry; 1.02–1.15× sweep | not built: field-specific dependency tracking |
| 13 | Slice lane-waiting (phase scheduling) | 1.1–1.5× slice; 1.03–1.12× sweep (TNG) | not built: needs trial-count measurements |
| 14 | V and summaries from the local kernels (only slot 0 observed separately) | 1.01–1.08× sweep | implemented; `test_slice_moves_with_fused_observation` |
| 15 | Fast-length PSF FFT, precomputed spectra, bands batched by PSF shape | 1.2–2× projection; 1.03–1.20× sweep | implemented; `test_fft_convolution.py` |
| 16 | Sparse area-overlap resampling | 1.00–1.08× sweep | not built: small dense matmuls may win |
| 17 | Interpolation chunk/checkpoint tuning (`chunk_elements`, `jax.checkpoint` in `_term_flux`; avoids the TNG batch-32 out-of-memory) | 1.02–1.15× sweep | **next**, with #20, on both revisions |
| 18 | Fused interpolation value + derivative | 1.03–1.20× sweep | not built: multi-day; only if interpolation dominates the gradient |
| 19 | Append-only checkpoint history | 1.00–1.05× wall time | not built: only if I/O shows; risk to exact resume |
| 20 | Phase profile of the sweep | decides the rest | 0a done (log 2026-10-07); **0b next** (GPU, after P0) |

Items that **change finite-run behaviour** (gated by this plan's evaluation):

| # | item | gain | note |
|---|---|---|---|
| 21 | Replica batch size (8/16/20/24) | 1.0–1.2× sweep | changes the per-batch HMC length quantile; a tuning experiment |
| 22 | Target rejection 0.4 / 0.5 (fewer replicas) | 1.3× / 1.4–1.7× sweeps per hour; 1.0–1.4× ESS per hour | TNG Λ ≈ 51: 172 → ~129 / ~103 replicas; rebuild the ladder from P0's rejection profile; a separate E4 arm |
| 23 | Shorter warmup (measured stopping rule) | saves 0.5–1.5 h per run | separate one-off feasibility and compile time from warmup that repeats; stop on per-pair information, rejection-profile stability and kernel tuning, not total Λ alone |
| 24 | B settings: cheapest whole-window schedule (later links, both signs), windows of ±0.5–1 sd, fixed frozen/A/B mix per driver class chosen in warmup by expected squared driver displacement per second | 1.2–2.0× useful B movement per second | **required before B integration** |
| 25 | Spatially coupled prior-aware B features (damping with the GMRF precision across pixels) | 1.5–3× useful movement per second (could be slower) | changes the map and determinant; needs its own review |
| 26 | Stabilized variational reference (structured covariance plus a fixed-prior leg; Surjanovic et al. 2022) | 2–5× useful cold samples per hour if it works | only if communication still limits after #22–23 |

**Validation and timing (next):**
1. **CPU tests** (all written, **not yet run**; record results here):
   ```bash
   JAX_PLATFORMS=cpu python -m pytest tests/test_compensated.py tests/test_slice_moves.py \
       tests/test_fft_convolution.py tests/test_replica_exchange.py -q
   ```
   The scene tests run on the server.
2. **Fixed-key equivalence (GPU, per image).** Each revision continues a copy of
   the same production checkpoint for 20 sweeps (`continue_from=`, no checkpoint
   writes). Compare swap decisions, `identity`, V and final states. Expect
   identical decisions and states and V equal to float32 rounding until the first
   decision whose log ratio is within rounding of its threshold; report any such
   flip with its log ratio.
3. **Timing (GPU, per image, per revision).** One warm-up call, then 20 timed
   sweeps. Report median seconds per sweep, per-batch `dt` and time outside the
   batch calls from the sweep records, compile time separately.
4. **Profile (#20) and chunk/checkpoint tuning (#17), both revisions.** On 16
   frozen states at a cold, a middle and a hot slot: HMC against slices; the
   observation; inside one gradient (emulator terms with the table build
   separately, PSF/rebin, priors, amplitude-map transform); slice trials per line
   and lane waiting; checkpoint save time. Then `chunk_elements` and
   `jax.checkpoint` against peak memory at batch 16.
5. **Pick one remaining item** from the measured bottleneck, only if its saving
   f·(1 − 1/s) (f its share of the sweep, s its plausible speedup) is ≥ 0.05 on
   at least one image. Then repeat steps 2–3. Results go into the log: per image,
   sweep seconds and phase shares for both revisions, the equivalence outcome and
   added compilation.

**Cost rules:**
- **Whole sweep:** speeding up a fraction f by s leaves (1−f) + f/s of the time.
  Reject a 2× claim if the removable work is less than half the sweep.
- **Adding B:** added s/sweep = Σ over structural batches of (frequency × measured
  seconds per full batched window), including tables, failures and padding. Not
  per link against a sweep. If it could approach 2× total time, ask the user first.
- **Targets:** execution-only (#1–19) 1.3–1.8× sweep throughput; with #22 and #23,
  if quality holds, about 2× the production sweeps in 10 h.

## Findings and decisions

Newest last. One entry per stage result or decision.

- **2026-10-06 — reframe.** The AGN host's transport failure is one instance of
  a general one: slow galaxy-wide modes at cold β. The user's priorities are
  efficiency (< 10 h per source), global exploration, and generality across
  galaxies, models, filter sets and degeneracy types.
  - **Dropped:** fixes keyed to a known degeneracy or to basins already seen —
    the dust1 reference tilt, cluster-direction NCMC, learned subspace proposals.
  - **Deferred:** tempered transitions, while this kernel is evaluated (not a
    tested failure).
  - **Adopted:** the tempering ladder stays responsible for exploration and as
    insurance against gaps, and compensated collective moves are tested as the
    collective kernel within it.
- **2026-10-06 — Astra's review, adopted.**
  - A state-dependent least-squares map needs a concrete inverse, and orbit samplers need its Jacobian.
  - Regularization and a meaningful flux norm stay.
  - The "wrong engine", "approach the null rate" and cost claims were withdrawn.
  - Test results are read conservatively.
- **2026-10-06 — first map.** The amplitude-only family (A) comes first.
  - **Why:** it is exact as a continuous one-parameter group with unit Jacobian, so plain slice sampling along it is valid, and it is general (every component declares its amplitude).
  - **Limit:** it cannot follow colour changes, so B (split shears) is next.
  - Fable's hypothesis that per-pixel damping switched off the K ≠ 0 compensation is untested. The K fit already excluded the GMRF and still cancelled 85–93% of the shared flux change, so F1 compares the regularizations.
- **2026-10-06 — Astra's plan review, adopted.**
  - Coordinates stated before claiming unit Jacobians: drivers in their
    bijection coordinate, followers in edge-damped coordinates z = H(x), the
    density factors in every orbit weight; Jacobian tests for A and B as well
    as C.
  - F0(b) is exploratory. The slope check misses a constant offset, and a
    β = 1 weight needs an anchor and equilibrated within-basin energies. The
    earlier claim that it answers the weight question is withdrawn.
  - F1 measures the cost in nats along the move (GMRF and bounds included),
    not the cancelled fraction, and is a local diagnostic, not an upper bound.
  - Prior-informed regularization is not excluded: the GMRF argument only
    shows that the per-pixel diagonal overstates coherent shifts. A
    roughness-penalty variant joins F1.
  - Production freezes settings, never the compensation.
  - Amplitude drivers only under B and C; reach in slot sd and prior scales;
    E4 extended to the TNG galaxy (P0 first); tempered transitions deferred,
    not failed.
- **2026-10-06 — F0 results (AGN host; existing data and the 1 h extension).**
  - **(a) The high basin is a metastable region at β = 1.** 11 chains started
    high at β = 1 (screen 2, extended to 80 min, 3.5 s per update, 0
    divergences) stay there: dust1 6.1–6.8, logmass[core] ≈ 7.25. Their mean V
    settles 33–39 nats below the pilot's β = 1 mean (−75 at the start, ~−35
    from 26 min on; V sd 10.1). The 5 chains started low relax to the pilot
    level (−28 → about 0). The local kernel does not leave the high basin at
    β = 1 within 80 min.
  - **(b) Exploratory: the occupancies are not at equilibrium.** In the
    coexistence range (β 0.31–0.77) the mean-V gap between the basins is
    nearly constant, 22–34 nats (~3 V sd). So the basins' energy
    distributions are well separated, which corrects the "almost no latent
    heat" premise. Over β 0.305–0.73 the basin log-odds rise by 5.0, against
    13.4 from integrating the gap. The high basin is over-represented on the
    cold side, or its energies there are unrelaxed; both are transport
    artefacts. Below β ≈ 0.1 the V gap is dominated by V's huge spread at tiny
    β and is uninformative. The exception is β 0.017–0.025: there the gap is
    −65 to −170 and the log-odds drop from −1.6 to −2.8, consistent in sign
    and size. No β = 1 weight is derived (no anchor, unequilibrated energies).
  - **(c) The stuck mode is a coherent galaxy-wide mass shift.** In the high
    chains, logmass sits +0.65–0.71 dex above the pilot's β = 1 mean in every
    flux-level bin, from a < 0.3 (97% of pixels) to a ≥ 3 (+3.2 to +4.1 pixel
    sd). It is not concentrated in the faint pixels; they hold 97% of the
    total only because they are 97% of the pixels. A move must shift all
    pixels together.
  - **Decision.**
    - Go to F1.
    - The S/N-gated regularization (ii) would remove the compensation from the
      pixels that carry most of the offset, so it is expected to fail. It stays
      in F1 only as a check.
    - Map A's per-pixel shift is close to uniform wherever pixels have similar
      SEDs, which is the shape F0(c) shows.
- **2026-10-06 — F1 on the AGN host (shared drivers dust1, dust4,
  dust_index, tage; 12 states: β = 1 low basin, β = 1 displaced high basin,
  β 0.445 both basins; 0.2 s per state and driver after a 158 s compile).**
  Log target at ±¼…4 driver slot sd along frozen, A, B(i) (scales only),
  B(ii) (S/N-gated), B(iii) (smoothed shifts); B along its local tangent.
  ΔL at +1 slot sd (nats):

  | driver, state | frozen | A | best B |
  |---|---|---|---|
  | dust1, β = 1 low | −104 | −12 | −20 (ii) |
  | dust1, β 0.445 low (1 sd = 3.1 dust1, toward the high basin) | −1015 | −53 (logmass +0.54 dex) | −inf (bounds) |
  | dust1, high basin | ~0 | ~0 | ~0 (dust1 unconstrained there) |
  | dust4, all groups | −960 to −1740 | −310 to −350 | −9 to −14 (i) |
  | dust_index, all groups | −70 to −210 | −40 to −75 | +49 to +80 (i) |
  | tage, β = 1 / 0.445 low | −1707 / −164 | −41 / −1.2 | −inf (bounds) |
  | tage, β 0.445 high | −1018 | −598 | −inf |

  - **A** works for drivers that mainly scale the flux. Flux residuals fall
    by 30–3,700×.
  - **B (per-pixel all followers)** is needed for colour drivers: dust4
    improves ~140×.
  - **Smoothing (iii)** throws the gain away (dust4 −12 → −1,223), so
    compensation must stay per pixel.
  - **S/N gating (ii)** is not better than (i) except where (i)'s straight
    tangent leaves the bounds. The −inf rows are bound violations of the
    linear test; F2's edge-damped maps avoid them.
  - **Reach** is mostly < 1 slot sd, several times frozen, so not a full
    decorrelating step.
  - **Decision.**
    - Go (AGN host; the TNG galaxy after P0).
    - Drop (iii); keep (ii) only as a fallback.
    - Both A and B are needed: the menu should choose per driver, or use B
      throughout.
  - **Open:** the log target **rises** by 50–80 nats along B for dust_index in
    every group. This is either stored states off-equilibrium along that
    compensated direction (a slow mode HMC never relaxed) or an artefact of
    the test (prior term, edges). The breakdown check comes before F2.
- **2026-10-06 — F1 breakdown follow-up (AGN host, first state per group):
  the likelihood cost is solved; the spatial prior of the shift fields is
  the remaining term.**
  - **Likelihood:** per-pixel compensation nearly removes it. At +1 slot sd,
    β·ΔlnL is −2.7 (dust_index, B(i)) and −4.8 (tage, B(i)) against −172
    and −1,707 frozen; tage under A gives −2.2.
  - **Spatial prior:** the GMRF cost or gain of the per-pixel follower shifts
    is the remaining term — +33 to +120 nats for dust_index under A and B,
    −112 for tage under B(i), ~0 for tage under A.
  - **Withdrawn:** "off-equilibrium along a compensated direction". The rise
    is in the prior and along a state-dependent direction, which can rise
    even from an equilibrium sample.
  - **Artefacts:** dust1 B(i) at β 0.445 leaves the bounds (dust2, logmass;
    743 entries), a straight-line artefact that edge damping removes.
  - **A saturates:** A's dust1 profile at β 0.445 is flat beyond ½ sd (the
    flux stops changing), leaving ~35 nats that amplitudes cannot remove.
  - **Decision (general, not keyed to any degeneracy):** the spatial prior of
    the shift fields is a cost every compensated move must face. Fixed-S A
    is tested as a surrogate regularization next to plain A (see "Spatial-prior
    cost of the shift fields"); the regularization variants (i)–(iii) are not
    pursued further.
- **2026-10-06 — Astra's review of F0–F1, adopted.**
  - **Prior-aware compensation corrected:** S = (βW + qL)⁻¹βW penalizes the
    roughness of the increment, not the prior change of the resulting field.
    The state-dependent term δᵀQ(x − m), which produced F1's prior gains, is
    left out, and edge damping makes the prior non-quadratic near bounds.
    Fixed-S A is a surrogate regularization: still exact, but judged only by
    the actual prior along its path.
  - **Correction:** a coupled solve for B does break the shear restriction.
  - **Softened:**
    - "B is needed" → non-amplitude compensation is promising (tangent only);
    - "compensation must stay per pixel" → the tested blur failed;
    - edge damping keeps moves in bounds, but does not guarantee they still cancel;
    - "the likelihood cost is solved" → excellent cancellation for the tested
      states and directions, with dust1's remaining cost and the high-region
      tage result still open;
    - F0: "a move must shift all pixels together" and "S/N gating must fail"
      go beyond the evidence (they describe the sampled populations, not the
      only connecting path);
    - F0(b): high-basin over-representation is one of several explanations
      (start occupancy, conditional energy estimates).
  - **Next:** a small F2 benchmark of A (plain vs fixed-S) on the AGN host,
    then an actual B map. P0 independent.
- **2026-10-06 — F2, map A on the AGN host: plain vs fixed-S (12 states,
  4 shared drivers).**
  - **Fixed-S A ≈ plain A.** It moves cost from the GMRF to the likelihood
    (tage at β = 1: prior −2.2 → −0.6, likelihood −42.6 → −46.0; tage in the
    β 0.445 high basin: prior −55 → −5, likelihood −535 → −754); reach is
    unchanged. Only 0.6–0.9% of pixels have a data weight above the logmass
    GMRF precision (13.4), so S smooths almost every shift toward the
    neighbours and loses per-pixel cancellation. **Decision:** plain A for
    GMRF fields; drop the GMRF-only fixed S.
  - **Exactness:** inverse error 5e-7 – 1e-6 for both maps (float32
    rounding).
  - **Cost:** 0.07 s per 11-point profile (~6 ms per orbit point).
  - **New (general): followers pinned by their prior.** For dust4 and
    dust_index, A moves no logmass but `log_lagn_5500` in every pixel. At
    +1 sd, dust4 gives likelihood −175, spatial prior −608 and coordinate
    factors +443; dust_index gives prior +31 to +40 and coordinate factors
    −32 to −41. These come from the far AGN pixels the radial prior holds
    at the floor (the plan's "followers at a bound by prior design" risk,
    now measured), and B moves the same followers.
  - **Follow-up:** S from each follower field's full spatial-prior Hessian
    (autodiff over the model's priors: GMRF and radial alike; constant for
    quadratic priors with a fixed centre, so A stays exact). Compensation
    then switches off where the prior's curvature dominates the data. If it
    does not help, the fallback is fixed per-pixel weights stated in terms of
    the prior.
- **2026-10-06 — F2 map A follow-up: S from each follower field's full
  prior Hessian.** logmass: the GMRF only (diagonal 53.6 = 4 × 13.4); 0.2–0.5%
  of pixels follow their own flux, so the result is the same as the earlier
  fixed S. log_lagn_5500: the radial prior, purely diagonal (median 2.9, max
  9.4); 0.1% of pixels (the nucleus) follow.
  - **dust4:** ΔL at +1 sd −311…−355 → **−86…−165**. The prior term goes from
    −580…−714 to 0, the coordinate factors from +412…+489 to 0, and the
    likelihood improves slightly.
  - **dust_index:** −39…−75 → −33…−75. The prior term (+31…+38) and the
    coordinate factors (−32…−41) go to 0; the likelihood improves slightly.
  - **dust1, tage:** as with the GMRF-only S. Smoothing the logmass shift
    brings no net gain, and in the tage β 0.445 high group it is worse
    (−767 vs −598).
  - **Decision (general rule):** pinning weights (see "Pinning weights"). For
    smoothing priors the shift stays per pixel; pinned, data-poor followers
    stay in place. On this image the two runs already evaluate exactly this
    rule (the logmass rows of plain A, the log_lagn_5500 rows of the
    prior-Hessian S).
  - **Still open:** the colour drivers still cost −33 to −165 nats at +1 sd
    under A (B's tangent reached −9 to −14 for dust4 in F1), and tage in the
    β 0.445 high basin costs −598. These are B's job. Next: the B map's
    anchor construction, checked for exactness with Astra, then its
    benchmark.
- **2026-10-06 — B design draft (no GPU; written while P0 runs).**
  - **Split shears not pursued.** Their anchor is either fixed (the
    compensation is frozen at a reference and degrades on the way to another
    basin) or a moving auxiliary copy (weight noise growing like √dimensions;
    a rough estimate).
  - **Proposed instead:** a feature-preserving map. Per pixel, fixed follower
    directions U_p and fixed feature combinations P_p of the pre-PSF log band
    fluxes are kept exactly constant by a per-pixel Newton solve at the
    current state. It is a one-parameter group with a deterministic per-pixel
    log-determinant, and A is its k = 1 special case.
  - **The sampler:** an orbit sampler on iterates, with link-wise
    reversibility checks.
  - **One rule for the settings:** U_p and P_p come from the per-pixel
    data-vs-prior generalized eigenproblem (λ > 1). This replaces the
    regularization variants and the pinning weights.
  - **Superseded if accepted:** the implicit midpoint (C, F3), which has the
    same cost class and only first-order cancellation.
  - **Added after the user's point that shared parameters are often the
    problem:** a bordered extension for shared followers (global features,
    Schur complement).
  - **Open:** Astra's five review questions (in the section). The prototype
    cell is written next; it runs on the GPU only after P0.
- **2026-10-06 — two reviews of the B draft, adopted (draft 2).**
  - **Soft shared directions are drivers.** The cut decides which shared
    directions follow (stiff) and which become rotated drivers (soft). The
    curvature includes the pixel priors, so absorbing pixel shifts pay their
    prior cost.
  - **Global features in linear flux.** Log-flux sums do not preserve total
    light.
  - **Withdrawn:** "preserved pre-PSF log-flux combinations survive the PSF".
  - **Log-Jacobian:** the start − end difference of the constraint
    log-determinant.
  - **Exactness:** Zappa et al. is precedent, not a proof, for the truncated
    orbit sampler. A toy test with induced link failures was added.
  - **Settings:** fitted on several warmup states per slot. Basin labels are
    used only in diagnostics.
  - **S:** computed by compensated jvps, not D − Σ CA⁻¹B, in float32. Review
    2's float64 suggestion is not taken (project constraint).
  - **New F2 arms:** rotated drivers (cheap, per-pixel B), bordered B, and a
    spatial driver with shared followers. The reading rule is in "F2 arms".
  - **Cost risk:** a table rebuild per Newton iteration for the bordered map.
    My estimate is 0.1–0.3 s extra per point, from A's measured 6 ms
    including a rebuild; review 2 says possibly 10×. Measured in F2. Chord
    iterations are allowed.
  - **Stale parts cleaned:** the maps table, F3, build steps 1–3, unit tests,
    and the risks (C superseded; regularization (i)–(iii) superseded by
    λ > 1).
- **2026-10-06 — Astra's exactness review of draft 2
  (summarised in "Exactness notes"), adopted as draft 3.**
  - **Approved conditionally:** the endpoint Jacobian for exact roots in a
    stated chart, and the bordered factorization (checked against a dense
    finite difference). The truncated random-offset window is exact with a
    precise rule, checked exactly on 432 finite-orbit cases.
  - **Main gap: finite Newton solves.** A one-step example passes 1e-5
    residual and round-trip checks with the wrong determinant.
    - **Our answer:** solve to the float32 floor with polish iterations, and
      treat the result like float32 leapfrog.
    - **To be measured:** whole-move errors against autodiff through the
      actual solver, with a pass threshold of ≲ 0.01 nat per move and
      fallbacks.
  - **Added:**
    - a per-menu-entry chart: shared parameters in u with a fixed basis, the
      driver outside the follower span, and every changing bijection factor
      in the density (untempered);
    - a border-rank condition separate from stiffness, at setup and at
      endpoints, with no jitter;
    - Q̃_p, defined for singular priors;
    - union compression with a rank check;
    - stored successive iterates (`transport_lattice_update`'s direct T_{kh}
      is not valid for B).
  - **Withdrawn:**
    - "A is B's k = 1 case" (edge damping makes B's amplitude Jacobian
      h(x)/h(x′));
    - the group-law claim (iterates suffice);
    - "honest wall" (now: an algorithmic boundary);
    - "chord iterations keep exactness" (they may find the root; the
      determinant uses the exact M).
  - **Decision:** prototype B in F2 with the error contract as a gate. Online
    and production use only if it passes.

- **2026-10-06 — F2 prototype for B implemented (not yet run).**
  - **Module:** `spased/fitting/jax_compensated.py`, experimental, not used by
    the samplers. It contains:
    - the feature-preserving map, with optional bordered shared followers;
    - explicit map A and frozen arms in the same chart;
    - settings from the per-pixel and shared data-vs-prior eigenproblems over
      6 states per slot (first half of production; tests on the second
      half);
    - the error contract: autodiff through the actual solver, all pixels
      without the border, a 24-pixel dense check with it;
    - the window rule.
  - **Toy tests:** `tests/test_compensated.py` (CPU): round trips, preserved
    features, log-determinant against the solver, and window stationarity
    with planted link failures.
  - **Test cell, per image:**
    - the Newton/chord sweep, choosing the cheapest schedule within 1e-3 nat
      log-determinant error per link;
    - profiles of ±6 links (h = ½ slot sd) for frozen, A, B and B with the
      border;
    - reported per arm: reach, Δlog-weight split, post-PSF residual
      concentration, seconds per link and failure reasons.
  - **Drivers:**
    - **AGN host:** dust1, dust4, dust_index, tage, the 2 softest rotated
      directions, and the logmass level.
    - **TNG galaxy:** the tage, tau and dust2 levels.

- **2026-10-07 — P0 interrupted by a power cut; state of the checkpoint.**
  - **Checkpoint** `pt_pilot_tng.pkl`, last written 03:13 (the cell started
    at 20:34): 172 replicas, 1189 sweeps in total, of which 582 are
    production. That gives 117 β = 1 samples and 12 ladder snapshots
    (production sweeps 0–550). Warmup wall time is 4.1 h, including the
    earlier feasibility rounds.
  - **Round trips and tours: 0 so far.** Not yet informative: with 172
    replicas, one round trip takes at least 344 sweeps even with every swap
    accepted. The AGN host pilot (80 replicas) also had 0 tours. E4 reads
    this properly.
  - **Sweep cost:** about 16 s or more per sweep, a rough figure from the
    file times. This is about 1.8× the AGN host pilot's 9.0 s per sweep, with
    about 2× its replicas.
    **Corrected after the resume: 22 s per sweep, measured.** That matches
    simple scaling from the AGN host: replicas 172/80 × pixels 4761/4096 ×
    bands 10/8 ≈ 3.1 × 9 s ≈ 28 s. At this rate 10 h holds only ~1600
    sweeps, so the per-source budget is tight on the TNG galaxy, and E4 has
    to count this cost.
  - **Decision:**
    - Run the B test cell on the AGN host first; it does not need P0.
    - Then resume P0 to about 1300 production sweeps. That gives about 20
      snapshots after the cell's 20% burn-in; 582 sweeps leave only 9, too
      few for 6 settings states plus 6 test states. It also covers E4's
      ~700 production sweeps.
    - Then run the TNG galaxy B cell.
    - The cell now stops with a message when there are fewer than 6 settings
      or test snapshots.

- **2026-10-07 — F2 for B, first run on the AGN host: the error contract
  failed. Under diagnosis.**
  - **Cost was far below the estimate:** settings 57 s, compile 111 s,
    0.12 s per link (Newton 4, chord 2, with the reverse check), error
    contract 3 min.
  - **Settings, β = 1:** mean k_p 0.42 (2547 of 4096 pixels have no
    follower). Shared split: 8 of 9 directions stiff, 5 pass the rank test.
    The rotated drivers came out axis-aligned: agn_blr_fwhm, and at β = 0.445
    also tau.
  - **Error contract (dust1, β = 1, no border, h = 0.022 in u):** no
    schedule converged.
    - The last update did not shrink with more iterations: 0.6 (1 step),
      0.27–0.41 (2–4 steps), 0.88 (6 steps), 890 (3 + 2 chord).
    - Round trip 0.14–2.7 prior scales.
    - The start-minus-end log-determinant formula swung between −0.4 and
      +162, against log-det errors of 0.4 to 130.
  - **Cell bug found:** the contract's link rows used the bordered spec's
    factors with the spec without the border. That affects only the first
    step of those rows (ok, last update, round trip). The log-det columns
    were computed consistently, and they are erratic too, so the
    non-convergence is real.
  - **Leading hypothesis:** a few pixels with an ill-conditioned block
    A_p = P_p J_p. A link needs every pixel to converge, so a handful of
    pixels fail the whole move. The per-pixel diagnostic is next.
  - **Candidate fix if confirmed: damped features,
    φ_p = P_p ℓ_p + Λ_p z_p.**
    - φ is a smooth function of q with M = PJ + Λ invertible, so the chart
      proof is unchanged.
    - With Λ from the prior-level curvature, the followers compensate
      partially where the prior is as stiff as the data. This is the
      analogue of map A's pinning weights.
    - Not implemented until the diagnostic confirms the hypothesis.
  - **Profiles, AGN host, same run (B with Newton 6 + chord 2, diagnostic
    only):**
    - **The implementation is consistent where the problem is well-posed.**
      The 24-pixel dense check with the border gave a log-det error of
      8e-5 at Newton 4 + chord 2 (formula +0.926) and 3e-2 at Newton 2.
      The full-image failures therefore come from a subset of the pixels,
      not from the algebra.
    - **Most B links fail at the first link,** with bound, pixel cond,
      Newton and NaN together. This fits followers being pushed into their
      bound regions in some pixels, where the compensation is infeasible and
      A_p goes singular in the edge coordinates.
    - **Rotated drivers fail narrowly** (last update or round trip 2e-3 to
      6e-3 against 1e-3). The 1e-3 max-norm tolerance over 4096 pixels may be
      too strict for float32: revisit it once B is well-posed.
    - **Where B converged, the likelihood was preserved**, but the cost moved
      into the prior, coordinate and log-det terms:
      - tage, β = 1, at +1 sd: β·ΔlnL +0.9 (A −3.0, frozen −158). Total
        Δlog-weight −19.7, of which the coordinate factor is −17.5, a sign of
        followers being pushed toward bounds. With the border: −3.1
        (prior +8.8, −log-det −10.4).
      - dust4, β = 0.445 PC high, at +1 sd: −9.5, against −92 for A and −1201
        frozen.
    - **Map A against frozen, Δlog-weight at +1 sd, β = 1:** dust4 −185
      against −2232, dust_index −67 against −172, tage −1.8 against −157,
      dust1 −10 against −88. The colour drivers stay immobile under A, and
      that is the gap B is meant to close.
  - **Next:** a per-pixel diagnostic (near-bound share, conditioning, and
    convergence with those pixels frozen). If bounds or conditioning are
    confirmed, implement damped features while P0 resumes.
  - **Per-pixel diagnostic (dust1, β = 1, no border): the cause is
    conditioning in about 1% of the pixels.**
    - **The pixels:** 1549 pixels have followers. cond(A_p) has median 1,
      99th percentile 880 and maximum 1.6e6. The worst pixels are all in the
      AGN core (rows 25–35, columns 25–32). They have k_p = 2–3, with
      followers dust2(−logmass) and log_lagn_5500 (plus logmass), and dust2
      sits at 2–6% of its prior range, near the lower bound.
    - **Freezing the 14–16 pixels with cond > ~1e3:** Newton 4 + chord 2
      converges (last update 2e-5, round trip 2e-5), with a log-det error of
      −1.7e-4 to −2.5e-4, inside the contract. Newton 2 alone is not enough
      (6e-3).
    - **Freezing only the 3 most displaced pixels is not enough:** a pixel
      with cond 4e5 remains and the solve still diverges.
    - **Mechanism:** the feature rows P are fixed, averaged over the fit
      states. The data response of a weak direction (dust2 near its bound)
      changes by O(1) between states, so at a test state P_p J_p loses the
      weak direction and the block goes singular.
  - **Change (implemented, not yet run): damped features and a stability
    screen.**
    - **Damped features:** φ_p = P_p ℓ_p + Λ_p c_p with Λ_p = damping/β.
      The follower coordinates c are prior-whitened, so this is the
      prior-level curvature on the scale of P J. The block is
      M_p = P_p J_p + Λ_p, which is about (βJᵀWJ + Q̃)/β at the fit states:
      followers make the linearized conditional-mode shift (full
      compensation along data-dominated directions, the fraction λ/(λ+1)
      along weak ones). φ is a fixed smooth function of the state, so the
      chart, the Jacobian formula and the window rule are unchanged.
      `damping = 0` recovers draft 3.
    - **Stability screen (fixed settings):** while a pixel's damped block,
      after Jacobi scaling, has a condition number above `screen_cond = 100`
      at any fit state, its weakest direction is dropped. The number of
      directions dropped is reported.
    - **Link conditioning check:** now uses the Jacobi-scaled condition
      number, so a wide spread of curvature between directions no longer
      counts as ill-conditioning.
    - **Unit tests:** a damped variant in the toy tests (round trip,
      log-det formula against the solver, damped features preserved).

- **2026-10-07 — F2 for B on the AGN host, rerun with damped features and the
  screen: the error contract passes; real gains on the drivers A cannot move;
  the remaining cost is mostly prior.**
  - **Settings:**
    - The screen dropped 16 of ~1700 follower directions (12 and 9 for the
      logmass level), so k_p is barely changed.
    - Shared split at β = 1: 7 stiff directions, 4 rank-passing followers.
    - The rotated drivers are axis-aligned again (agn_blr_fwhm, tau).
  - **Error contract (dust1, β = 1, h = 0.022): passed.**
    - Newton 2 + chord 2: last update 7.5e-6, round trip 3.8e-6, log-det
      error −2.3e-4 per link, 0.05 s per link. Newton 3–6 gave the same
      error (−2.5e-4 to −2.8e-4) at 0.07–0.16 s.
    - Newton 1 is not enough (−0.21). Newton 2 without chord steps is just
      outside the contract (error −4.2e-4, update 2.4e-2).
    - With the border (24 active pixels, dense): −2.5e-5 to −3.6e-5.
    - The numerical contract of draft 3 is met at about 1/200 of a sweep
      per link.
  - **Profiles, Δlog-weight at +1 slot sd (−1 sd in brackets), B without
    the border:**
    - **dust4, β = 1:** frozen −2232, A −185, B −11.8 (−21.0).
    - **dust4, β = 0.445:** A −110 (PC low) and −92 (PC high); B −9.0 and
      −3.7.
    - **dust_index, β = 1:** A −67; B −23.4 (−20.3).
    - **dust_index, β = 0.445:** A −35 and −28; B −16 and −7.
    - **dust1, β = 1:** A −10; B −6.4. At β = 0.445 PC high: A −27 (−16);
      B −19 (−2.5).
    - **tage:** A already reaches 1.5–3 sd. B is no better (−9.4 at β = 1);
      with the border it was +1.4/−1.4, but it fails at the next link.
    - **Rotated drivers:** frozen, A and B are equal (the drivers are nearly
      free). The border adds nothing.
    - **logmass level:** frozen −282; B −54; B with the border −25. The
      driver's own prior and coordinate terms (−104/+78) dominate, as for
      frozen.
  - **Where the remaining cost sits:** for B the likelihood term is now small
    (β·ΔlnL −0.6 to −10). Most of the loss is prior: −14 for dust4 and −57
    for dust_index at β = 1, where the log-det offsets part (+40). The
    post-PSF Δχ² for dust4 is 5–9, 80% of it in the top 1% of pixel-bands.
  - **Reach:** still at most 0.5 sd for the colour drivers. The first
    failures are bound (a follower rounding onto its bound) or Newton
    divergence at link 2 with the cheapest schedule. The border still fails
    often (border rank, divergence).
  - **Reading:**
    - The exactness and numerics risk of B is retired.
    - B improves on A by about 4–25× in Δlog-weight on exactly the drivers
      A leaves immobile (dust4, dust_index, and dust1 in the 0.445 basin).
    - It is not yet enough for multi-sd moves.
  - **Next levers, in order:**
    1. Find which prior term costs (per-field attribution of dprior).
    2. Make the compensation prior-aware where the cost is spatial (the
       damping uses level curvature, which ignores GMRF roughness).
    3. Damp the border the same way.
    4. Use a schedule with margin (Newton 3–4 + chord 2) for the profiles.
    5. Then the TNG galaxy after P0.
  - **Implemented for the next test (not yet run):**
    - **Border damping:** G + (damping/β)·c_s in whitened shared
      coordinates, the same principle as the pixels.
    - **`damping_curvature="pixel"`:** the damping uses each pixel's own
      prior curvature with its neighbours fixed (`prior_diag`: exact
      Hessian diagonal from a 9-colouring, so it includes the GMRF
      roughness). The follower selection still uses level curvature.
    - **Toy test:** damped border, dense log-det against the solver.
    - **CPU cell:** runs next to P0. Colour drivers (dust4, dust_index,
      dust1) at β = 1 and β = 0.445; damping "level" against "pixel"; B and
      B with the border at ±0.5 and ±1 sd, with Newton 3 + chord 2.
      dprior is split by field and by prior (1D against each spatial prior).

- **2026-10-07 — compute review and the execution-only speedup plan.**
  - A review of the cost of map B and the sampler produced the items in
    "Execution-only speedups" (#1–26).
  - Its execution-only items (#1–19) leave the transition law untouched and
    target 1.3–1.8× production throughput, plus 2–3× on B's link and window
    cost.
    - **Phase 0:** profile. 0a offline from the per-sweep records now; 0b
      on the GPU after P0.
    - **Phase 1:** exact reuse inside the sweep (fused observation, carried
      slice density, prepared slice tables, GMRF closed form along lines).
    - **Phase 2:** fast-length PSF FFT.
    - **Phase 3:** interpolation chunking and checkpointing.
    - **Phase 4:** B structural variants, prepared photometry and the
      single-loop window, at the build stage after F2 passes on both images.
  - **Kept separate (they change finite-run behaviour, behind this plan's
    gates):** batch size, target rejection 0.4/0.5, shorter warmup, and the
    variational reference.
  - **Corrections from the review, adopted:**
    - "Exactness and numerics risk retired" is narrowed to the unbordered
      full-image check (dust1, β = 1) plus the 24-pixel bordered check. A
      full-scene bordered check and window reconstruction are still needed
      before production.
    - The B cost is judged with the replica-aware formula (measured batched
      windows × frequency), not per link against a sweep.
    - Damped B preserves P log f + Λc, not the raw flux features.

- **2026-10-07 — B CPU test on the AGN host: damping variants, prior
  attribution, border.**
  - **Setup:** dust4, dust_index and dust1; β = 1 and β = 0.445; 2 states
    per group; Newton 3 + chord 2.
  - **Error contract (dust4, β = 1):** both damping variants pass.
    - level: log-det error +1.6e-4, round trip 6e-6;
    - pixel: −6.4e-4.
    - On the CPU, compiling the through-solver check takes ~7 min and the
      first call 22 min. That is a one-off.
  - **Damping values:**
    - level: 1/β (1 at β = 1, 2.25 at β = 0.445);
    - pixel: 401 and 901, the same in every pixel (the GMRF diagonal
      dominates).
    - Pixel damping makes the followers compensate only λ/(λ + 400) of the
      way, except in high-S/N directions.
  - **Where the prior cost sits (+0.5 sd):** almost entirely GMRFPrior.
    RadialAGNPrior and the 1D priors contribute ≤ 0.5.
    - **dust_index:** level −25 at β = 1 (dust2 −21, logmass −4), largely
      refunded by −log-det +21, so the net is about −4.6.
    - **dust4:** level −4.3 (logmass −3.1, dust2 −1.2).
    - **Pixel damping:** removes it (|dprior| ≤ 1.2), but the log-det refund
      goes with it.
  - **Δlog-weight at −1/−0.5/+0.5/+1 sd (medians of 2 states), level against
    pixel:**
    - **dust4, β = 1:** level −17.7/−5.0/−3.9/−18.3; pixel
      −21.3/−3.0/−0.9/−5.0.
    - **dust4, high basin:** level ·/−10.8/−0.2/−9.6; pixel
      −14.8/−4.1/−0.7/−5.5.
    - **dust4, β = 0.445:**
      - PC low: level −4.3/−1.2/−2.8/−9.0; pixel −11.9/−2.0/−4.1/−13.0.
      - PC high: level −15.4/−3.9/−0.4/−3.7; pixel −8.3/−2.7/−0.2/−2.8.
    - **dust_index, β = 1:** level −19.6/−4.1/−6.6/−34.1; pixel
      −35.7/−11.6/−0.1/−16.8.
    - **dust_index, β = 0.445:**
      - PC low: level −17.8/−4.1/−3.2/−11.5; pixel −27.0/−9.7/−0.5/−15.2.
      - PC high: level −13.6/−4.1/−0.9/−6.9; pixel −17.4/−6.1/−1.0/−11.4.
    - **dust1, β = 1:** level −0.2/+0.1/−1.2/−6.4; pixel ·/+2.4/−6.0/−22.2.
      Elsewhere dust1 is nearly free under both.
  - **Reading:**
    - Neither damping variant dominates. Pixel damping wins in the "+"
      direction of the colour drivers and often loses in the "−" direction
      and for dust1.
    - The cost is strongly asymmetric between directions under both, a sign
      of nonlinearity (towards and away from bounds) that a fixed damping
      does not address.
    - Useful moves are about 0.5 slot sd (Δlog-weight −0.1 to −5); 1 sd
      costs −3 to −35.
  - **The border:** it failed in nearly every case under both variants
    (bound, Newton updates 1e4–1e9, round trip ~3), damped or not. Where it
    ran (dust1, β = 1) it matched B without the border.
  - **Proposed decisions (pending the TNG galaxy):**
    1. Drop the border from the menu for now. The shared stiff directions
       are covered by the rotated drivers, and the border has added
       nothing anywhere it ran.
    2. Make the damping strength a fixed setting, chosen in warmup by the
       same measured rule on both images (expected squared driver
       displacement per second; see the compute review, item #24). Candidates:
       level, pixel × {0.05, 0.25, 1}.
    3. The ± asymmetry is a property of the map, not of the damping. Note
       it for the window choice: short windows, about ±0.5–1 sd.
- **2026-10-07 — execution-only speedups implemented** (item list and tests in
  "Execution-only speedups"; `DRIVER_REVISION` 2026-10-07a):
  - V and the summaries from the local kernels;
  - the slice density carried between lines;
  - emulator tables once per slice sweep;
  - fast-length batched PSF FFT;
  - B builds with and without the border, with tables reused per solve;
  - the single-loop window schedule.

  Not yet timed on the GPU.

- **2026-10-07 — second compute review, adopted.**
  - Endpoint-flux reuse (#6) stays deferred pending timing: table reuse
    does not remove interpolation, amplitude or PSF work, and one shared
    flux→likelihood path would avoid duplication.
  - Next work: validate and time the implemented package against the
    baseline revision (`72dd05b` against `80f835f`), then profile (#20)
    and tune chunking and checkpointing (#17) on both revisions.
  - Then build one remaining item, chosen from the measured bottleneck,
    with the gate f·(1 − 1/s) ≥ 0.05.
  - B's schedule, window and arm selection (#24) is required before
    integration.
  - The speedup section compares code revisions (no switches) and marks the
    tests as written but not run.

- **2026-10-07 — Phase 0a profile (baseline revision, from the stored
  sweep records).** Each batch is fitted as dt = c0 + c1·L.
  - **AGN host pilot:** 3442 sweeps, median 9.0 s, 3 batches per sweep.
    - Per batch: 1.73 s fixed plus 47 ms per leapfrog step.
    - Shares of the sweep: trajectories ~40%, fixed per batch ~58% (slices,
      setup and transfers), outside the batch calls ~2%.
    - Timing: compile 1.05 h, warmup 2.55 h, production 8.60 h.
  - **TNG galaxy P0:** 742 sweeps, median 22.1 s, 11 batches per sweep.
    - Per batch: 0.71 s fixed plus 30.5 ms per leapfrog step.
    - Shares of the sweep: trajectories ~63%, fixed ~36%, outside ~1%.
    - The hot third of the batches costs 2.73 s per batch (mean L 66); the
      cold third costs 1.59 s (L 28).
    - Timing so far: compile 0.25 h, warmup 3.86 h, production 4.56 h.
  - **Reading:**
    - On the AGN host the fixed per-batch work, mostly slices, dominates.
      Items #8, #9 and #11–13 are the high-value ones there. #9 (tables once
      per slice sweep) targets the per-trial stellar-table rebuild that
      dominated batched AGN gradients.
    - On the TNG galaxy the trajectories dominate. #15, #17 and #18 matter
      most, then the slice items.
    - Outside the batch calls is ≤ 2%, so #14 is worth ≤ 2% (as expected).
    - Gate: the AGN fixed share f = 0.58 at s = 2 would save 0.29 of the
      sweep.
  - **Open:**
    - How much of c0 is slices and how much per-batch setup: Phase 0b,
      on both revisions.
    - The AGN host's 1.05 h of compile time: check whether the hourly
      calls recompile despite the persistent cache.
    - Longer trajectories at the hot end on the TNG galaxy (L 66 against
      28): a kernel setting, not execution-only, so a candidate for the
      gated track.

## Exactness notes (Astra's review of draft 2, 2026-10-06)

Reference for the claims in "Map B". Checked by exact enumeration and a dense
finite difference; no sampler code was changed by the review.

- **Chart.** Coordinates q = (d, c, a) must form a genuine full-dimensional chart:
  a shared driver must not lie in the span of its shared followers (remove the
  driven component, or build a driver-specific basis). Simplest convention: all
  shared parameters in u with a fixed linear basis [driver, followers,
  complement]; spatial followers in z. Density ρ_β(q) = π_β(Θ(q))·|det DΘ(q)|, not
  tempered, including every shared bijection derivative that changes and h(x) for
  every z coordinate; no HMC preconditioner or amplitude-map Jacobian.
- **Jacobian.** With features C(d, c, a), M = ∂C/∂c nonsingular and an exact root
  on a locally differentiable branch, M(q′)·∂c′/∂c = M(q), so
  log|det DT_h(q)| = log|det M(q)| − log|det M(q′)|. It telescopes along iterates;
  orbit weights w_k ∝ ρ_β(q_k)/|det M(q_k)| (absolute values). Bordered:
  log|det M| = Σ_p log|det A_p| + log|det S|, S = D − C_b A⁻¹ B, the Schur
  complement of the actual feature Jacobian. A compensated jvp reproduces S only
  with the pixel tangent from the current exact A_p. Checked against a dense
  finite difference (0.0095081164921 against 0.0095081164207).
- **Border rank is separate from stiffness.** Example: f_p = exp(y_p + s) with each
  local feature preserving log f_p gives S = 0 though the prior makes the direction
  stiff. Choose shared followers by the rank of their compensated feature response;
  check rank at endpoints; failure closes the link; no jitter. Unioned subspaces
  need compression and a rank check.
- **Window rule (proved).** Assumptions: F a partial piecewise-differentiable
  bijection with known determinant; a link x → y exists exactly when both raw
  solves succeed and any endpoint checks hold symmetrically; L and h fixed and
  state-independent; r uniform on {0…L−1}. Attempt at most r backward and L−1−r
  forward links, stop each side at its first failure, keep every point reached,
  never redistribute or redraw r. For j in the window W(i, r), r′ = r + j − i
  gives W(j, r′) = W(i, r), so paired transitions have equal mass
  (1/L)·w_i·w_j/Σ_W w_k: detailed balance. Checked exactly on 432 finite-orbit
  cases. Iterates of one F suffice; a group law is not needed and holds only if
  every T_s picks the same branch. Zappa, Holmes-Cerfon and Goodman (2018) is
  precedent, not a proof.
- **Finite solves are the open exactness point.** With implemented residual
  r(q) = C(d + h, ĉ′(q), a) − C(d, c, a), M(q̂′)·∂ĉ′/∂c = M(q) + ∂r/∂c, so the
  endpoint determinant omits the residual-derivative term. Example: C = d + e^c, one
  Newton step from c = 0, h = 0.001: residual 5.0e-7 and reverse error 1.0e-6 pass a
  1e-5 gate while the actual log-determinant is log(1.001) = 0.0009995 against the
  endpoint formula's 0.001. Hence the error contract above: measure whole-move
  errors against autodiff through the actual solver. A generic MH acceptance with
  the same inexact inverse is not a correction.
- **Other answers.** Settings depending on an unchanged complement a are allowed
  in the stated chart (kept fixed for now); the frozen λ > 1 cutoff is compatible
  with exactness (define Q̃_p for singular priors, check feature rank separately,
  freeze the rank); fixed menu probabilities are valid, state-dependent selection
  needs its own argument; A is not B's k = 1 case (edge damping gives B's amplitude
  map Jacobian h(x)/h(x′)); a failed solve, including float32 underflow at the edge
  damping, is an algorithmic boundary, not proof that the level is unreachable.
- **2026-10-07 — CPU tests of the speedup package passed:**
  `test_compensated.py`, `test_slice_moves.py`, `test_fft_convolution.py`,
  `test_replica_exchange.py`.
  - Open checks, server only: the scene tests and the B error contract with
    tables.
  - Then the GPU comparison between revisions, after P0.

- **2026-10-07 — B damping-strength screen on the CPU (AGN host), run on the
  speedup revision `80f835f`.**
  - **The refactor is verified on the real scene.** The `level x1` rows
    reproduce the previous run, made with the pre-speedup code, to the
    printed digit (e.g. dust4 β = 1: −17.7/−5.0/−3.9/−18.3). The unbordered
    build, the table reuse per solve, the residual reuse and the carried
    conditioning therefore give the same map.
  - **Link cost on the CPU: 1.9 s → 0.1 s for the same link and state
    (about 19×).** Profiles took 1.2 min instead of ~10.
    - Likely sources: the tables no longer rebuilt per flux evaluation, and
      4 tangents instead of 13.
    - GPU timing is still to be measured.
  - **Damping values:** pixel ×0.05 gives 20 (β = 1) and 45 (β = 0.445);
    ×0.25 gives 100 and 225. The screen dropped 8–20 directions.
  - **Results (Δlog-weight at ±0.5/±1/±1.5 sd):**
    - **dust4:** pixel ×0.05 and ×0.25 beat level on the + side (+1 sd:
      β = 1 −6.7/−5.5 against −18.3; high basin −4.0 against −9.6; PC high
      −2.0/−3.4 against −3.7). They fail links more often on the − side
      (Newton/round trip at link 1–2).
    - **dust_index:** no clear winner. The pixel variants often fail the
      first link on one side. Level is the most reliable but carries the
      GMRF cost (refunded by the log-det).
    - **dust1:** level is equal or better.
    - **Reach:** ±0.5 sd is cheap; ±1 sd costs −2 to −20; ±1.5 sd costs −6
      to −75. Useful windows are about ±0.5–1 sd.
  - **Next:** choose damping and window length by the #24 rule (expected
    squared driver displacement per window and per link attempted,
    failures included), computed offline from `f2_B_cpu_agn_damping.pkl`.
    If it is a tie, keep level (most reliable links).
  - **#24 screen** (E[d²] of one window move from each start state, in
    slot sd², failures included; 2 states per group, so rough):
    - **dust4:** pixel ×0.05, L = 3 is best: 0.107 at β = 1 and 0.064 at
      β = 0.445, against level 0.066 and 0.046 (1.4–1.6×).
    - **dust1:** level is best: 0.226 (L = 3) to 0.57 (L = 7) at β = 1;
      the pixel variants are 15–25% lower.
    - **dust_index at β = 1:** tiny under every variant (≤ 0.009); B does
      not move it yet.
    - **dust_index at β = 0.445, pixel ×0.05:** the row is identical to
      dust4's to three digits for every L. Suspected bug or key collision;
      checking.
    - **Window length:** L = 3 (≤ 2 links, ≤ 1 sd) is best per link
      attempted, except dust1 (L = 5 slightly better at β = 1).
    - **Implication:** per-driver selection of damping and window length
      by the measured rule. That is general as long as it is the same
      automatic warmup rule on every image.
    - **Next:** compare with HMC + slice movement per sweep in the same
      units (from `local_change` in the pilot) to see whether
      0.05–0.1 sd² per move is worth B's cost.
  - **Follow-up:**
    - **The duplicated row is a coincidence:** recomputing from the printed
      values gives 0.0639 against 0.0642 (L = 3) and 0.0774 against 0.0771
      (L = 5).
    - **HMC + slice movement per sweep** (lag-1 local change before swaps,
      AGN pilot, production after sweep 700, in slot sd²):
      - dust4: 0.056 (β = 1), 0.069 (β = 0.445);
      - dust_index: 0.072, 0.082;
      - dust1: 0.38, 0.093.
    - These match or exceed one B window (0.01–0.11; dust1 0.13–0.23). In
      a basin a B move is worth about one extra sweep of local movement,
      sometimes less. That agrees with the pilot's healthy β = 1 ESS (median
      607 over 3055 sweeps).
    - **Reading, stated generally** (the user's rule: no design keyed to a
      named mode):
      - A compensated move earns its place only if its E[d²] per unit cost
        exceeds the local kernel's movement in the same direction. That
        comparison is automatic and the same on every image.
      - On the AGN host, B's useful reach (about 1 slot sd per move) roughly
        equals one sweep of HMC + slices in every driver direction tested.
    - **Next:**
      1. A general diagnostic: rank all summaries per temperature by sweeps
         to half-decorrelate. It shows whether the slow directions are
         within local reach or are separations much larger than any local
         move.
      2. The same move-against-local comparison on the TNG galaxy (with its
         B cell after P0).
      3. If B again equals about one local sweep on both images, pause B
         tuning (#24). Slow modes far beyond local reach point to the
         general tempering-path remedies (#22–23, #26), not to a move
         designed for a particular mode.
  - **Decorrelation ranking (AGN pilot, production after 700; summaries
    every 5 sweeps):**
    - **β = 1:** every summary half-decorrelates in ≤ 5 sweeps. This covers
      only the region the cold chain visits (0 tours).
    - **β = 0.445:** two slow directions, about 100× slower than everything
      else (≤ 5 sweeps):
      - the coherent amplitude level (logmass in core, mid and outer, 560
        sweeps; 0.70–0.72 at lag 685);
      - one shared parameter (455 sweeps; 0.74 at lag 685).
  - **Correction of the previous reading:** the lag-1 comparison was the
    wrong yardstick in slow directions.
    - The local kernel jiggles (0.093 sd² per sweep) but its long-run rate
      is about 1 sd² per ~500 sweeps (≈ 0.002 sd² per sweep).
    - B's 0.13–0.21 sd² per move in that subspace may therefore be a large
      gain, if its moves accumulate.
    - **General rule:** compare a move's E[d²] per cost with the local
      kernel's long-run rate in the directions the decorrelation ranking
      marks as slow (automatic, both images). The pause of #24 is
      withdrawn.
  - **Next (CPU, ~20 min):** chains of B moves alone (window L = 5, 150
    moves) at β ≈ 0.45, for every menu driver, from the PC-low and PC-high
    states. Measure the normalized squared displacement of the
    automatically selected slow summaries, against HMC + slices after the
    same number of sweeps. E1 (with HMC interleaved) remains the real test.
  - **B-only chains at β = 0.445** (level damping, L = 5, 150 moves, all
    three menu drivers, 2 PC-low and 2 PC-high states):
    - **Slow summaries, selected automatically** (normalized MSD < 0.5 at
      lag 50): dust1 and logmass core/mid/outer. HMC + slices reach
      0.31–0.35 normalized MSD after 150 sweeps.
    - **B chains:** 0.000 for every slow summary with the dust4 and
      dust_index drivers. With the dust1 driver: dust1 0.146 at the end
      from one start, ~0 from the others; logmass 0.000 everywhere.
    - **Acceptance:** moves accepted 0–51% of the time. One start state
      cannot move under any driver (every link fails).
    - **Cost:** about 0.6 s per move on the CPU (after compiling).
  - **Reading (general):**
    - B makes no progress along the automatically found slow directions:
      accepted driver steps in bounded coordinates change bound-pinned
      states little, and the amplitude compensation is negligible on the
      slot's scale.
    - In fast directions B matches one local sweep.
    - **F2 gate for B on the AGN host: fail.**
  - **Next, pending the user's decision:**
    - The same automatic battery on the TNG galaxy after P0: decorrelation
      ranking, then B-only chains along whatever slow summaries it finds,
      then the B profile cell.
    - If B fails there too, shelve B. Move the work on slow modes to the
      tempering path (#22–23, then #26), alongside the execution-only
      speedups.
    - Optionally, judge map A by the same chain test.
  - **Correction (user challenge): the gate verdict is withdrawn.**
    - The chains covered only the CPU screen's three colour drivers, not
      the full menu. Missing: the logmass-level spatial driver, which
      aligns with the main slow direction, and the rotated drivers.
    - B on the logmass level is exactly "slice move plus compensation", the
      move B was built for, and it has not been tested with damping.
    - The earlier B gains (move cost against frozen and A) stand. They were
      along fast directions.
    - **Possible design flaw to check:** at β = 0.445, one slot sd of the
      dust1 driver moves dust1 only ~0.07 prior scales. The step is set in
      bijection u, which compresses near bounds.
    - **Next:** B against frozen chains for the full menu at β = 0.445
      (100 moves, 1 PC-low and 1 PC-high start), printing the physical size
      of one driver step. The frozen control separates a harness or B bug
      from a genuine lack of movement.
  - **Astra's review of the chain result, adopted:**
    - The tested three-driver configuration did poorly; the cause is not yet
      diagnosed. This is not proof that compensation cannot help.
    - Zero dust1 movement under the dust4 and dust_index drivers is expected
      by construction: unbordered B leaves the other shared parameters
      fixed.
    - B-only chains follow a restricted curve. Only HMC + B (E1) measures
      the contribution.
    - Negligible logmass follower movement is meaningful negative evidence.
      The compensation response need not lie along the slow direction.
    - "Every link fails" needs a numerical diagnosis before an
      interpretation.
  - **Plan:**
    1. The running full-menu B-against-frozen chains.
    2. A diagnostic pass:
       - the immobile start: the failing check, the worst pixel, and
         whether ½h, ¼h or Newton 6 + chord 4 pass;
       - one link from a mobile start: the coordinate step against the
         physical dust1 and logmass changes, at full precision.
    3. Only if these show useful movement along the slow summaries: build
       B into the sampler and run a short matched-wall-time HMC+B
       comparison (GPU, after P0). No further broad tuning before that.
  - **Full-menu chains at β = 0.445, B against frozen** (100 moves, L = 5,
    one PC-low and one PC-high start). HMC + slices after 100 sweeps:
    0.33–0.35 normalized on the slow summaries.
    - **The harness works:** frozen dust1 reaches 0.994 at the end (PC
      low), and the rotated drivers move other summaries up to 3.9.
    - **Rotated drivers and tage:** B ≈ frozen (no compensation needed).
    - **dust4 and dust_index:** B moves 7–35%, frozen 0%. Compensation
      works, but in fast directions.
    - **dust1, PC low:** B ≈ frozen (mean 0.100 against 0.128; the end
      values are single random-walk endpoints).
    - **dust1, PC high:** both 0.000. One driver step is 0.0125 prior
      scales there, against 0.0326 at PC low, so the bijection-u step is
      compressed near the bound.
    - **logmass level (aligned with the slow summaries): B and frozen both
      0% from both starts.** For frozen that is expected (hundreds of nats
      per step). B's compensated level move, the move B was built for,
      makes no accepted step.
    - **Next:** the diagnostic pass (failing check, worst pixel, step size
      and iteration budget per entry, logmass level included).
    - **General candidate fix, if bound compression is confirmed:** driver
      steps in edge-damped z (as for the followers) instead of bijection u,
      for every bounded parameter on every image. It is still an exact
      chart.
  - **Diagnostic pass, β = 0.445:**
    - **The immobile start:** the failures of every driver except the free
      rotated one sit in the same AGN-core pixel (row 32, col 27) or its
      neighbours (32,28), (34,28), (38,33).
      - A follower is driven into its bound (bound + Newton divergence;
        the pixel moves 1.5–2.7 prior scales).
      - ½h and ¼h do not help. Newton 6 + chord 4 rescues some + steps
        (dust4, tage), never the − side.
      - One infeasible pixel invalidates the whole collective move.
    - **logmass level:** fails at both starts (bound + Newton 1e2–2e3,
      several core pixels); 1 of 12 passes (¼h −, Newton 6 + chord 4).
      The step itself is meaningful: one link changes logmass by 0.17 dex
      (0.58 slot sd). The compensation is infeasible in core pixels.
    - **dust1, bound compression confirmed:** one accepted link (h = 0.851
      in bijection u) changes dust1 by 0.089, which is 0.03 of its slot sd
      (3.11). h comes from the sd of u, which bound-pinned states inflate.
    - **logmass as a follower:** changes ≤ 4e-3 under every driver, against
      a slot sd of 0.29.
  - **General fixes (every bounded parameter, every image, exact chart):**
    - **(a) Driver steps in edge-damped z** (linear in the interior, as for
      the followers), with h from the slot sd in z. Small; addresses the
      dust1 compression.
    - **(b) Bound-aware features**, e.g. φ = Pℓ + Λc + g(z) with g growing
      near a bound (such as the gradient of the edge coordinate's
      log-density). Followers then compensate less as they approach a
      bound, instead of diverging. Changes the map, so it needs a design
      review (Astra). This is what the logmass-level move needs.
  - **Decision pending (user):** implement (a) and rerun the chains; send
    (b) for review; shelve B if the logmass-level move cannot be made
    feasible after (b), or decide after the TNG battery.

- **2026-10-07 — P0 (TNG plain-swap pilot) finished:** 1228 production
  sweeps at 22 s, 172 replicas, **0 round trips, 0 tours** (as on the AGN
  host).
  - Next on the GPU, one job at a time:
    1. The general F2 cell on the TNG galaxy. Drivers come from the model:
       every field level (no shared parameters). It runs the error contract,
       damping variants (level, pixel ×0.05, ×0.25), profiles and prior
       attribution.
    2. The TNG battery: slow-summary ranking, B against frozen chains for
       every driver, and diagnosis of immobile starts.
    3. Revision comparison, timing and the 0b profile.

- **2026-10-07 — Astra's review of the diagnostic pass, adopted.**
  - **"Infeasible" withdrawn.** Edge coordinates keep followers strictly
    inside the bounds, so a bound failure after Newton updates of 1e2–1e3
    can be the unrestricted solver driving a coordinate until float32
    rounds it onto the bound.
  - **(a) is not guaranteed to help.** Near a bound dx/dz = (x − lo)/ε
    still tends to 0. If the calibration states sit near the same bound,
    edge coordinates are about an affine rescaling of logit (Astra checked
    numerically: displacement ratio 0.999994). Implementing (a) needs
    consistent coordinate Jacobians, shared whitening and step calibration.
  - **(b) as I proposed it was wrong.** The score of the edge coordinate's
    density is constant (±1/ε) in the edge region, not growing. Corrected
    candidate (Astra):
    - C = Pℓ + Λc + η Uᵀ∇R(z), with R a fixed convex penalty growing
      quartically outside the interior, and ηUᵀ∇²R U included in M.
    - Less compensation means more flux change, so judge by full orbit
      weight, not by whether the solve succeeds.
  - **Order:**
    1. Diagnose the failing pixels with a safeguarded solver.
    2. Estimate (a)'s physical steps for both signs before building it.
    3. Prototype the corrected (b) only if needed.
    4. Judge by physical displacement and full orbit weight, then HMC+B at
       matched wall time.
  - **Implemented:** `kern.solve_safeguarded` (diagnostic only, unbordered:
    continuation over the driver step plus per-pixel backtracking Newton),
    with the toy test `test_safeguarded_solve_finds_the_link_root`.
  - **Cells written** (CPU, AGN kernel): safeguarded re-solve of the
    failing links, and logit-against-edge one-step physical displacement
    for every shared parameter and field level.

- **2026-10-07 — TNG galaxy: general F2 cell and battery (GPU, revision
  80f835f + safeguarded solver).**
  - **Drivers from the model:** the five field levels (no shared
    parameters). Middle temperature β = 0.102.
  - **Error contract (logzsol level, β = 1, Newton 3 + chord 2):**
    - log-det error: level +1.0e-3, pixel ×0.25 −7.7e-4, pixel ×0.05
      −1.9e-3 (above the 1e-3 per-link budget);
    - the solves are converged (last update ~1e-6), so this is likely
      float32 accumulation over 4761 pixels. Revisit before adopting a
      variant.
    - 0.02 s per link on the GPU.
  - **Profiles:** no link failed anywhere (±1.5 sd, both temperatures,
    every variant).
    - Costs: ±0.5 sd −1 to −16; ±1 sd −4 to −56.
    - The GMRF change (−50 to −240) is almost cancelled by the coordinate
      factor (+50 to +228).
    - Level damping is best or tied except the logmass level at β = 1
      (pixel ×0.05: −2.0 against −5.1 at +0.5 sd).
  - **Decorrelation ranking:** at β = 1 and 0.102 every summary
    half-decorrelates within ≤ 5 sweeps (≈ 1 at lag 245). No slow
    summaries, so the B and frozen chains have nothing to speed up. Moves
    are small (narrow per-temperature spread).
  - **Reading across both images:**
    - Within-temperature mixing of the summaries is fine on the TNG galaxy
      (at the two slots tested), and on the AGN host except one coherent
      direction at β ≈ 0.45.
    - Both pilots have 0 round trips. The common bottleneck is ladder
      communication, which points to the tempering path (#22–23, then
      #26). B can at most help the AGN host's one slow direction.
    - Caveat: only two slots per image were ranked. Next is a general
      slowness profile (slowest decorrelation at every slot, both images,
      numpy).
  - **Astra checks 1–2 on the AGN host:** a header cell was written for a
    fresh CPU kernel; general menu, about 15 entries.

- **2026-10-07 — Astra's checks 1–2 (AGN host on the GPU; check 2 also on
  the TNG galaxy).**
  - **Check 2 (edge-coordinate drivers, fix (a)):**
    - Edge steps are a uniform ~0.5 slot sd physically; logit steps vary
      from 0.25 to 2.
    - dust1 at β = 0.445: some starts improve (−0.128 → −0.503,
      0.012 → 0.404), but the deeply bound-pinned ones stay tiny
      (0.031 → 0.040, −0.003 → −0.003), as Astra predicted.
    - TNG galaxy: logit ≈ edge.
    - (a) is a modest general cleanup, not a fix. Low priority.
  - **Check 1 (safeguarded re-solve of failed links), two failure modes:**
    1. **Pixel (32,27) blocks most drivers at the immobile start.**
       - Everywhere else the safeguarded solve converges (median residual
         ~1e-8, round trip ~1e-5).
       - At (32,27) it cannot reduce the residual (smallest step fraction
         0, residual 0.05–29, round trip 0.05–0.26).
       - Its followers are not near their bounds (logzsol 6.8, dust2 3.7,
         AGN 21 edge widths). No usable nearby root; cause unknown (data or
         emulator edge, or a fold).
    2. **Level drivers (logmass, dust2): the roots exist but sit at other
       followers' bounds.**
       - The AGN amplitude ends 0 to 5e-4 edge widths from its lower bound
         under the logmass level; logmass ends 0 to 0.14 under the dust2
         level.
       - Round trips fail (0.24–1.5): roots within float32 resolution of a
         bound. Corrected (b) is the relevant remedy.
  - **Recommendation to the user:**
    - A quick inspection of pixel (32,27) (S/N, fluxes, Jacobian, finer
      continuation).
    - Corrected (b) only if B is kept on the table.
    - Main line: the slowness profile at every slot, then the tempering
      path (#22–23), the timing comparison between revisions and the 0b
      profile.
  - **Pixel (32,27) inspection (AGN centre):** a single active follower;
    pre-PSF S/N-like flux·√w of 0–0.2 in every band. The residual stays at
    3.02 for every continuation (4, 16 or 64 substeps): no reachable root.
    The settings should not have given this pixel a follower. Corner case;
    not pursued.
  - **Summary for the user ("did any of it pan out"):**
    - **Works:** coherent compensated moves are far cheaper than frozen
      ones (A and B), and B passes its numerics.
    - **Not yet useful:**
      - most driver directions are not slow per temperature;
      - B's move along the one slow direction found (AGN, β ≈ 0.45)
        fails on bounds and one pixel;
      - edge-coordinate drivers are only a cleanup.
    - **Untested:** none of A or B is in the sampler. The 0 round trips
      (both pilots) come from plain PT and say nothing about these moves.
  - **Next (proposed):** locate where replicas stall along the ladder on
    both images (lineage and identity records: E4's lineage-flux profile,
    plus the slowness profile at every slot).
    - If they stall where a slow local direction exists that A or B can
      move: integrate the moves and run E1.
    - If they stall where local mixing is fast: the ladder or reference
      (#22–23, #26).

- **2026-10-07 — Decision (user + Astra): profiling first.**
  - Approved: the full-ladder stall diagnostic on both images. Deferred:
    edge-coordinate drivers (a), corrected boundary penalty (b), and pixel
    (32,27). The TNG pixel ×0.05 log-det discrepancy stays an adoption
    check.
  - Astra's requirement: measure relaxation along each replica's own path
    (local-update or identity records, or short fixed-temperature
    continuations), never as a slot series, which mixes through swaps.
    Include the swap energy V.
  - Cell `ladder_profile_cell.py` (numpy, CPU), reading both pilots:
    - rejection and Λ per slot;
    - lineage flow f_up (last end = reference);
    - windowed passages per boundary (±5 slots) against the
      independent-swap value T/(1+Λ);
    - lineage NMSD of V (lag 1 = 1 − ρ₁ of the local update; lags 10, 50,
      200) and of the slowest summary;
    - median slot drift.
    - Slot 0 redraws end a lineage.
  - Runs in parallel on the GPU, one job at a time: the revision timing
    comparison 72dd05b vs 80f835f and the Phase 0b profile (independent of
    the branch).
  - Branch after the profile:
    - stall coincides with slow V or summaries → HMC + A/B at those slots
      (A where it suffices), then E1;
    - stall with fast local relaxation → ladder/reference (#22–23, then
      #26).

- **2026-10-07 — Ladder profile, part 1 (both pilots).**
  - **AGN host (80 replicas, 3442 sweeps, Λ 23.6):**
    - **A real bottleneck at β ≈ 0.018–0.024 (slots 30–34).** Windowed
      passages drop to 44, against 170–600 elsewhere. f_up falls from 0.9
      to 0.2 across slots 30–38: below, replicas came from the reference;
      above, from β = 1.
    - Rejection there is ordinary, so swaps are accepted and then undone.
    - **The cold quarter (β ≥ 0.32) is nearly frozen:** slowest summary
      NMSD ≈ 0.05 at lag 200 (logmass[core], dust1). This is the earlier
      β = 0.445 finding, now seen over the whole cold quarter. It is not a
      passage dip.
  - **TNG galaxy (172 replicas, 1228 sweeps, Λ 50.7):**
    - No dip: passages are 90–230 everywhere, a mild minimum at
      β ≈ 1.4e-4.
    - Reference-side labels reach slot ~72 and β = 1 labels reach down to
      ~95.
    - Slow summaries mid-ladder: tage, β 0.0007–0.065, NMSD 0.2–0.45 at
      lag 200.
  - **Two flaws in part 1's yardsticks:**
    1. V's NMSD is temperature-confounded: E[V] shifts by ~1 sd per slot,
       so a replica that moved 3–6 slots shows NMSD 10–1e9. The summaries
       are less affected.
    2. T/(1+Λ) is not the right comparison for windowed passages or for a
       counter reset at production start.
       - Stationary NRPT gives τ = 1/(2 + 2Σ r/(1−r)) round trips per
         sweep: ~8 for TNG in 1228 sweeps, ~50 for the AGN host in 3442.
       - But one replica's round trip takes N(2 + 2Σ r/(1−r)) ≈ 25k sweeps
         on TNG and ≈ 5.5k on the AGN host.
       - So 0 round trips in TNG P0 may be the expected transient, not a
         pathology. My earlier "~8 expected" used the stationary rate for
         a counter that starts at zero.
  - **Part 2** (`ladder_profile2_cell.py`):
    - simulated independent-swap yardstick: same rejection per pair, same
      start and length, same statistics;
    - per-slot standardized lineage NMSD of V and the summaries;
    - memory test: at each slot, mean of reference-last minus
      β = 1-last replicas, in slot sd, for V and every summary. This
      automatically identifies which quantities replicas carry across a
      bottleneck.
- **2026-10-07 — Ladder profile, part 2: the two images fail for different
  general reasons.**
  - **AGN host: transport far below what its ladder allows.**
    - **Against ideal swaps** (same ladder, start and length): the ideal
      gives 34 round trips and 36.5 tours, the first at sweep 521. The
      pilot had 0 of each.
    - **Passages** run at 0.3–0.7 of ideal everywhere, and 7–14× below
      ideal at slots 20–34 (β 0.006–0.024).
    - **V is not what's slow (standardized per slot):** it decorrelates
      within 10 sweeps over the hot and middle ladder, including the
      bottleneck (zV@10 ≈ 0.98), and is slow only in the cold quarter
      (zV@200 0.69–0.88).
    - **The summaries are slow everywhere relative to replica motion:**
      zS@10 ≈ 0.15–0.25 while replicas move about a slot per sweep.
    - **Memory test at the bottleneck (slots 30–34):** replicas from the
      reference sit 1.0 sd lower in V than those from β = 1 at the same
      slot. Largest summary differences: dust4 −1.46, log_hbeta_to_l5500
      +1.11, logzsol[outer] +0.79 (slots 35–39: dust4 −0.73, hbeta
      +0.69).
    - **Reading:** galaxy-wide coordinates whose tempered distribution
      shifts quickly near β ≈ 0.02 relax over 10–100s of sweeps. Arriving
      replicas carry their origin's values, and that biases V and so the
      swap direction. A relaxation-limited transition, not a rejection
      problem.
    - **Branch per the plan rule:** collective moves for galaxy-wide
      coordinates (driver menu from the model, at every slot) → targeted
      check, then integration and E1.
  - **TNG galaxy: close to what its ladder allows, and that is not
    enough.**
    - The ideal swaps also give 0 round trips and 0 tours in 1228 sweeps:
      0 is the expected transient.
    - The pilot runs at 0.5–0.75 of ideal passages, uniformly. Median
      |dslot|@50 is 5 against 7; reach 50 against 68.5.
    - V relaxes within 10 sweeps everywhere. tage is slow at short lags in
      the middle ladder (zS@10 0.04–0.1).
    - Memory test impossible: no slot holds both labels yet.
    - One replica's round trip takes ~25.6k sweeps (157 h). Even perfect
      local moves leave TNG at 0 tours within the budget.
    - **Remedy is the path length Λ** (reference #26; #22 fewer replicas
      as the cheaper part). Round trips per wall-hour scale ~1/Λ².
  - **Next (CPU, numpy):** ideal-swap budget calculator: tours and first
    tour within a production budget, for N options (#22) and for Λ cut by
    a better reference (#26). It sets whether #22 suffices or #26's gate
    should open now.

- **2026-10-07 — GPU: revision comparison started** (the archived compute
  impl's steps 2–3).
  - `rev_cmp_cell.py`: each revision in a fresh kernel. The baseline is the
    worktree `../prospector2D_base` at 72dd05b; HEAD's sampler code equals
    80f835f.
  - The cell continues a fresh copy of the pilot checkpoint for 20 sweeps,
    twice: the first call compiles, the second gives the timing and tests
    repeatability. Settings come from the checkpoint.
  - `rev_cmp_compare_cell.py` reports swap decisions, V and state
    differences, then s/sweep, batch dt, time outside the batches and
    build+compile.
  - Order: TNG galaxy, then AGN host.
  - The Phase 0b profile (step 4) follows.
  - **AGN host, first attempt:**
    - The baseline kernel loaded HEAD. The server checkout is
      `/home/jovyan/work/liza/prospector2D`, so the local worktree path
      did not exist and `sys.path.insert` was a silent no-op.
    - The run still counts as the current revision's
      (`rev_cmp_agn_2026-10-07a.pkl`): 5.25 s/sweep, against 9.0 s/sweep
      in the pilot (older code, same checkpoint). The baseline still has to
      be measured under the same conditions.
    - acc1 differed between the two repeat calls (0.78 vs 0.88): a
      repeatability check is pending.
    - Both calls rebuilt the target, since preconditioners are unpickled
      afresh and the cache keys on object identity. Compile per call was
      only minutes: the persistent compilation cache.
  - **AGN host result (baseline from the server worktree
    `/home/jovyan/work/liza/prospector2D_base`):**
    - **Speed:** 9.24 → 5.23 s/sweep, **1.77×**. Batch dt 3.02 → 1.79 s
      (3 batches of 27); time outside the batches 0.18 → 0.10 s.
    - **Equivalence:** the two revisions' first calls make identical swap
      decisions for all 20 sweeps (final max |dθ| 1.6). The speedups did
      not change the sampling.
    - **Repeatability problem, in both revisions:** the second call in the
      same session differs from the first from sweep 0. Max |dV| is 11
      (2.4% relative) on sweep 0, swaps first differ at sweep 1, and the
      final max |dθ| is 2.5e3.
      - The pattern is identical in both revisions (pair 73: 0.431
        vs 0.874), so it is deterministic and depends on the call number,
        not random GPU noise.
      - Hidden session state may change V or the kernels between calls.
        Diagnostic: V of the checkpoint states under freshly built targets
        (before and after a call that runs sweeps), plus a repeated
        observation on one target.
  - **Ideal-swap budget (6 h production):**
    - **AGN host:** 20 tours at N 80 and 34 at N 48 (rejection 0.5). Its
      shortfall is local relaxation, and #22 gives about 1.7×.
    - **TNG galaxy:** 0 tours at Λ 50.7 for every N. Halving Λ gives
      12–22 tours; Λ/3 gives 48–66.
    - **#22 cannot rescue the TNG galaxy:** Λ must fall at least 2×, which
      is #26's job. Recommendation to the user: open #26's gate for the
      TNG galaxy now.


## Review request for Astra: ladder profile and next direction (2026-10-07)

The full-ladder diagnostic you approved has run on both pilots (cells
`ladder_profile_cell.py`, `ladder_profile2_cell.py`,
`ladder_budget_cell.py`; log entries above). We would like your review of
the evidence, the yardsticks and the proposed change of direction before
anything is built.

### Evidence

**Method.**
- Relaxation is measured along each replica's own path (identity records),
  never as a slot series. Swaps do not change a state, so a lineage's
  changes are its local moves.
- V and the summaries are standardized per slot (slot mean and sd), so
  moving along the ladder does not count as change. NMSD@k = E[(Δz)²]/2
  along lineages, by start slot.
- **Memory test:** at each slot, the mean of the replicas whose last end
  was the reference minus the mean of those whose last end was β = 1, in
  slot sd, for V and every summary.
- **Yardstick:** the same ladder with independent swaps, simulated with the
  measured rejection per pair and the same DEO schedule, start and length.
  This is perfect local mixing: every replica re-equilibrates between swap
  attempts.

**AGN host** (80 replicas, 3442 sweeps, Λ 23.6):
- **Pilot against ideal:** 0 vs 34 round trips; 0 vs 36.5 tours, the ideal's
  first at sweep 521. Median reach 43 vs 79 slots.
- **Passages** run at 0.3–0.7 of ideal everywhere, and 7–14× below ideal at
  slots 20–34 (β 0.006–0.024). f_up steps from 0.9 to 0.2 across slots
  30–38.
- **V relaxes fast there:** zV@10 ≈ 0.94–0.98 over the hot and middle
  ladder, the bottleneck included. It is slow only for β ≥ 0.32 (zV@200
  0.69–0.88).
- **The summaries are slow relative to replica motion:** zS@10 ≈ 0.15–0.25
  while replicas move about one slot per sweep. The cold quarter is
  slowest: zS@200 0.34–0.46, logmass[core] and dust1.
- **Memory at the bottleneck (slots 30–34):** V −1.03 sd; dust4 −1.46,
  log_hbeta_to_l5500 +1.11, logzsol[outer] +0.79. At slots 35–39: V −0.44,
  dust4 −0.73, hbeta +0.69.

**TNG galaxy** (172 replicas, 1228 sweeps, Λ 50.7):
- **Ideal swaps also give 0 round trips and 0 tours in 1228 sweeps.** One
  replica's round trip takes about N(2 + 2Σr/(1−r)) ≈ 25.6k sweeps
  (157 h).
- **Pilot against ideal:** 0.5–0.75 of ideal passages, uniformly; median
  |Δslot|@50 is 5 vs 7; reach 50 vs 68.5.
- **Relaxation:** V relaxes within 10 sweeps everywhere. tage is slow at
  short lags mid-ladder (zS@10 0.04–0.1, zS@200 0.4–0.6).
- **Memory test impossible:** no slot holds both labels yet.

**Ideal-swap budget** (6 h production; uniform rejection Λ/(N−1); sweep
cost ∝ N; labels reset at production start):

| Image | Λ | Tours (N at rejection 0.3 → 0.67) | First tour |
|---|---|---|---|
| AGN | 23.6 | 20, 29, 34, 29 | 0.8–1.7 h |
| AGN | 11.8 | 132–156 | — |
| TNG | 50.7 | 0 for every N | none completed |
| TNG | 25.4 | 12–22 | 1.1–2.1 h |
| TNG | 16.7 | 48–66 | — |

**Revision comparison (AGN):**
- 9.24 → 5.23 s/sweep (1.77×).
- The two revisions' first calls make identical swap decisions for 20
  sweeps.
- But a second call in the same session differs from the first from
  sweep 0, in both revisions, with the same pattern (V up to 11; pair 73
  acceptance 0.431 vs 0.874). Diagnostic pending (`repeat_diag_cell.py`:
  V of the checkpoint states under four freshly built targets, with sweeps
  run between them).

### Our reading

1. **AGN host: a relaxation-limited transition near β ≈ 0.02.**
   - Galaxy-wide coordinates (dust4, the AGN line ratio, outer logzsol)
     change their tempered distribution quickly there, but relax over
     10–100s of sweeps.
   - Replicas arrive carrying their origin's values. Those shift V by
     ~1 sd, which biases their swaps back the way they came.
   - Perfect local mixing would give ~20 tours in 6 h, so the local kernel
     is the binding constraint → collective moves for galaxy-wide
     coordinates.
2. **TNG galaxy: the path itself is too long for the budget.**
   - With independent swaps the round-trip rate is bounded by
     τ = 1/(2 + 2Λ) per sweep (Syed et al.). Λ = Σ rejection is a property
     of the sequence of tempered distributions, not of the local kernel.
   - Better local moves (including collective moves) can at most bring the
     pilot up to the ideal column, and that column is 0 tours in 6 h for
     every N.
   - Only a shorter path can change this: #26, a reference closer to the
     posterior. #22 gives at most ~1.2–1.7× and cannot reach the first
     tour.
3. **Proposal:** two parallel lines, each a general mechanism evaluated on
   both images:
   - (a) collective moves for galaxy-wide coordinates, integrated into the
     local update;
   - (b) open #26's gate now, ahead of #22–23.
   - Add #22 (target rejection 0.4–0.5) as a cheap ladder change.

### Questions

1. **Yardstick and Λ.**
   - Is the independent-swap simulation the right upper bound for what
     better local moves can achieve?
   - Can the measured Λ depend on the local kernel?
     - With poor mixing, states at a slot do not represent π_β. Memory as
       at the AGN bottleneck could inflate rejection, so the equilibrium Λ
       would be lower.
     - An undiscovered region would make the true Λ higher.
   - On TNG, V relaxes within 10 sweeps and Λ is spread evenly. Is it fair
     to treat Λ ≈ 51 as close to its equilibrium value? If not, what check
     would settle it cheaply?
2. **AGN memory test.**
   - Does a reference-last minus top-last difference of 1–1.5 sd at the
     bottleneck establish that those coordinates carry the barrier? Or is
     some difference expected under finite relaxation anyway?
   - What would confirm it? Our candidate: fixed-temperature continuations
     at slots 30–34 from stored states (exchange off), HMC alone vs HMC
     with compensated moves. Measure the relaxation time of the
     memory-carrying summaries and of V per second.
3. **Collective moves for galaxy-wide coordinates.**
   - Earlier at β = 0.445, B beat frozen moves only for dust4 and
     dust_index, and its level drivers failed on bounds.
   - Which arm should drive galaxy-wide coordinates near β ≈ 0.02:
     - A (explicit amplitude compensation);
     - B with the border (shared drivers with pixel followers);
     - or a cheaper per-shared-parameter move with compensating pixels?
   - Does #24 (schedule, window, arm choice in warmup) need to be complete
     before the targeted check in question 2, or only before integration?
4. **#26 for the TNG galaxy: open the gate now?**
   - **Reference family:** a Gaussian in the sampler's unconstrained
     coordinates, with the existing preconditioner structure as its
     covariance (per-pixel blocks, coarse correction, low-rank shared
     part). Is this a sensible family for ~24k dimensions with bounded
     parameters and a GMRF prior?
   - **Stabilization:** keep a fixed-prior leg (prior → posterior ←
     variational) so a reference fitted to one region cannot hide others.
     Which construction, and how should replicas be split between the legs?
   - **Fitting:** moment matching from the cold replicas during warmup
     (Surjanovic et al. 2022). Is it safe with the current few-hour warmup,
     and how should the fit be frozen for production?
   - **Exactness:** the reference must be exactly sampleable (independence
     refreshes at slot 0) with a tractable density. Are there pitfalls with
     the GMRF and bounded coordinates?
5. **Exploration criterion under the budget.** If even after #26 the TNG
   galaxy gets only a handful of tours in 10 h, what evidence should count
   as adequate global exploration for a source? Tours, the memory test,
   agreement of the cold chain with arrivals? Any of these would replace
   the "≥ 10 round trips" flag.
6. **Repeatability.** If the diagnostic shows that the likelihood is
   stable and only the trajectories differ between calls, is that
   acceptable? GPU reduction order differs, chaotic amplification follows,
   and no resume can be bit-exact. Or should exact resume within a session
   remain a hard requirement?
7. **Order of GPU work** (one job at a time):
   1. repeatability diagnostic;
   2. TNG revision comparison;
   3. targeted AGN relaxation check (question 2);
   4. #26 prototype on TNG;
   5. Phase 0b profile.

   Anything to drop or reorder?
