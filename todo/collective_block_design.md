# Collective-block updates with a non-centred residual map (design handover)

Recorded **2026-10-15** at the user's request: the handover as received, followed by a review
and the status as of recording. The [active plan](new_plan.md) owns the queue. This document
is a design, not a work order. Tests are named CB1–CB4 in the plan.

**Status (2026-10-15): stopped at the fold check (CB3a/CB3a-2).** Two conditional residual
basins coexist at the same b along L → M → H for the tested state pair (43-nat straight-path
barrier at H's b). A single smooth m(b) cannot cross, so per the design: stop and report.
After the fold the user set a benchmark rule: the branches are a benchmark, and methods take
no inputs from them. Not to be built: the fixed-b branch swap along Δ(b), and one m per
branch. General candidates: population DE jumps in the block (DE1), and ladders in
spatial-prior strength and data resolution (see [history](history.md) and the plan). The block may return inside such a ladder. Earlier: CB1 completed. The block spans the configuration axis (c 0.95)
and s (0.82), but not the within-chain slow axes v1/v3 (0.01 / 0.06). CB's target is
therefore start dependence. The CB3a timing cell is written. Earlier status:
G1a v2 is complete:
- the emulator is not the source;
- the metallicity-node kinks are small;
- the conditional along a pure galaxy-wide logzsol level has sd ≈ 0.04–0.05 dex, so the
  level moves only with coordinated motion. This supports the design.

---

## Handover (as received)

### Where things stand

- G2a failed. A pooled, chain-centred metric (44 chains × 64 draws, held-out rank 68) did not
  capture the two ~100-sweep slow modes v1/v3 (within-chain R stayed 42/51).
- G2a′ found κ ≈ 18–45 along v1/v3: locally stiff but extended over 5–7 sd. That points
  either to curved geometry (hypothesis A) or to noise in the fitted directions (hypothesis
  C′). G2a″ (cross-fitted κ) separates the two. It is cheap and may still run, but it no
  longer gates the work below.
- FC1a (feature charts): beyond the certification problem, per-pixel feature compensation
  does not help the drivers that carry the slow modes and the configuration axis, at any
  damping tested (median usefulness over base states, best damping tested: dust1 −0.10,
  tau +0.10, tage +0.34, logzsol level 0.00).
  - Its "usefulness falls with damping" assumption (A6) fails for these drivers, so a
    sharper certificate would not rescue them.
  - Record FC1a as "rejected for the bottleneck drivers at every damping tested;
    guaranteed-inverse cost prohibitive". The scope is per-pixel feature charts with these
    followers on this model, instead of "unresolved".
  - It does help the data-informed drivers (AGN line ratios, dust4, dust_index: 0.85–0.99).
- Finish the exact-versus-emulator audit already in progress before any new GPU comparison.

### Why this direction

Everything tried so far did one of three things:
- acted on all ~16k coordinates at once (HMC, metrics, NCMC, umbrella windows);
- used straight-line or fixed directions (K1b, C1, fixed coupling, transport);
- compensated pixel by pixel (maps A/B, feature charts).

The slow structure is collective:
- v1 is the core AGN amplitude with the logzsol/logmass levels;
- v3 is those levels with dust1/dust4/dust_bump;
- the L/M/H configurations differ mainly by the galaxy-wide logzsol level (between-chain
  variance ~1100–1900 against ~40 within).

A linear metric does not capture v1/v3 (G2a), and per-pixel compensation cannot reach dust1
or the logzsol level (FC1a). The untried combination: sample the collective block jointly,
and let the residual fields follow it through a nonlinear map, so that moving the block does
not leave the residuals stranded. That trap is the y = x² problem: updating x with y held
fixed cannot follow the valley y = x².

This is the non-centred parameterization from hierarchical modelling, generalized.
Structurally the model is a latent Gaussian-field model with about a dozen hyperparameters.
Taking the residual map from conditional modes borrows the central idea of INLA (Rue, Martino
& Chopin 2009).

### The construction

1. **Collective block b:** all free shared parameters (11 on the AGN host), plus each spatial
   field's levels on the existing slice patterns (constant, radial hats), including the AGN
   amplitude field. Roughly 25–30 dimensions, built from `ParameterLayout` and the slice
   patterns, with no named parameters.
2. **Fixed, nonredundant decomposition.** In the existing sampler coordinates (band bijection
   plus amplitude map), write each field as levels × patterns plus a residual r orthogonal to
   the patterns, through one fixed projection. Then (levels, r) ↔ field is a linear bijection
   with constant Jacobian. Write down the full chain of Jacobians from (b, ε) to θ, and test
   it.
3. **Residual map:** r = m(b) + ε, with m smooth and frozen.
   - (b, ε) → (b, r) is triangular with unit Jacobian.
   - The target in (b, ε) is the existing target evaluated at (b, m(b) + ε).
   - A poor m costs efficiency, never correctness.
4. **Block update.**
   - NUTS on b with ε held fixed, using a dense block metric fitted from chain-centred
     dispersed states and frozen before measurement.
   - Alternate it with the existing sweep, which stays as is in its own coordinates. Both
     kernels preserve the same target.
   - Each block gradient needs a full-scene evaluation, so report full gradients per block
     update and seconds.
5. **How to get m.** Not from regression on MCMC draws: in ~16k dimensions that noise turns
   into stiffness along b (K1b run 2's failure), and it would need chains that have already
   travelled the path. Instead:
   - pick design points in b covering the dispersed quenched states (A3b, C2c, U4 windows),
     including the L → M → H route;
   - at each point, compute r*(b), the conditional mode of the residuals given b, with the
     existing Gauss–Newton machinery, continuing along the route from the previous point;
   - fit m as a low-rank spatial basis times smooth nonlinear functions of b, regularized
     and cross-validated on held-out design points.

   A linear m adds nothing beyond a dense metric, which G2a already tested, so the functions
   of b must allow curvature. Modes differ from conditional means, especially at bounds
   where pixels pile up; that costs efficiency only.

### Steps and gates

**Step 1: coverage (CPU, minutes).** What fraction of v1/v3 lies in the span of the block's
tangent directions at stored states, measured in the frozen kernel's coordinates z? This is
information, not a gate: high overlap does not rule out the y = x² trap.

**Step 2: block screen with m = 0 (GPU, bounded).**
- Baseline against baseline + block, at equal wall time.
- Held-out L/M/M′/H starts, split by chain; adaptation frozen before measurement.
- Measure displacement along v1, v3, s and the logzsol level; start dependence
  (between-chain offsets); acceptance and cost. Estimate τ only if the run length supports
  it. Acceptance alone is not success.
- Expected: limited, because of the trap. It shares code with step 4, so it is cheap.

**Step 3a: conditional-mode continuation (cost estimate first).** Profile r*(b) and the
conditional log posterior along the route and over the design.
- Smooth: a connected curved ridge, which is what m is built for.
- Jumps or folds in r*(b): the configurations are genuinely separated. m cannot cross a
  fold, and that is a result in its own right.

**Step 3b: fit m. Gate:** on held-out design points, the prediction error of m along the
range the block should travel must be ≲ 1 over the central range. The unit is the
conditional spread of r given b (the within-chain spread per direction). Where it is larger,
the trap returns. Also report m's gradient magnitude along b.

**Step 3c: unit tests.**
- A banana-shaped two-block toy: with the right m, the block follows the curve.
- Stationarity (moments and region probabilities) with a deliberately wrong m.
- Round trip and Jacobian of the decomposition.
- Exact resume.
- The existing posterior-preservation tests.

**Step 4: three-arm comparison (GPU).** Baseline / + block with m = 0 / + block with m from
modes. Equal wall time, the same held-out starts and frozen settings. Judged on displacement
along v1, v3, s and the logzsol level, and on reduction of start dependence.

**Readings after step 4:**
- Displacement improves and start dependence falls: an in-ladder segment (E4-type; m and the
  block metric per band, since conditional modes depend on β), then the same procedure on
  the TNG galaxy (both-images rule).
- Movement within configurations improves but start dependence stays: keep the block;
  global exploration stays open. Unpark configuration jumps in the block at warm β.
- A fold in step 3a: separated configurations; move to ladder- or jump-based crossing.
- No gain despite a good m: a position-dependent metric inside the block (block Riemannian
  HMC).

### Rules that still apply

- Exact moves with full density and Jacobian accounting.
- Settings frozen in production; state-dependent parts recomputed.
- One automatic procedure on every image; learned directions allowed, no named modes.
- One GPU job at a time, bounded screens first. Ask before anything that could roughly
  double cost.
- Scope every verdict to what was tested.

### Parked

- Mixture jumps and flows on the block: only after step 4.
- Full-scene Riemannian HMC: PSF and GMRF couple pixels, so a cheap block inverse is
  unproven.
- Feature charts: see FC1a above.
- Resolution ladder.
- Explore-then-weight: excluded by the goal; the fallback deliverable only if time runs out.

---

## Review (2026-10-15, before implementation)

The construction is sound and exact. The (b, ε) change of variables is triangular with unit
Jacobian. A NUTS update of b given ε is a valid conditional kernel. Alternating it with the
unchanged sweep preserves the target whatever m is. The direction also fits the newest
evidence. The points below are refinements, with the most consequential first.

### 1. Status has moved since the handover

- **G2a″ ran.**
  - Cross-fitted κ_e on v1/v3 is 31–76 (90% lower bounds 16–40), with a denoised extent of
    λ ≈ 50–100 against a curvature-implied 1.2–1.7.
  - That reads A, under the eigenaxis and equilibrium assumptions the later review
    qualified. The A3b slow-axis Stein cross-check is poor.
  - Locally stiff yet globally extended is exactly the y = x² picture the block targets, so
    the result supports this design rather than gating it.
- **G1a v1/v2: the emulator is not the source.**
  - κ_e emulator/exact = 1.00; Δ ln p within-chain sd 0.02 nat; cross-fitted gradient
    share f = 0.000.
  - The logzsol profiles have since run (G1a v2). The kinks are shared by both models and
    small: ≤ 0.9% of the derivative range, so a smooth m is not compromised.
  - With everything else fixed, the level's conditional sd is ≈ 0.04–0.05 dex. CB1 should
    report the population level differences in dex against it.
- **FC1a figures.**
  - The record ([history](history.md)) has tage +0.34 at the default damping (−0.10 at the
    observed requirement), dust1 −9.7 / −6.7 / −0.25, and logzsol level −0.00 at every
    damping at or above the prior level.
  - "dust1 −0.10" and "tau +0.10" are not in the record; perhaps they come from the raw
    output.
  - tage's +0.34 is a modest gain, not none. I recorded the user's relabelling with that
    qualifier: rejected for the configuration axis and dust1 at every damping tested, tage
    modest, guaranteed-inverse cost prohibitive.

### 2. Step 1 must be cross-fitted

Most of v1/v3's norm is direction noise (vA·vB = 0.19 and 0.41; BBP a² ≈ 0.3). A raw overlap
‖P_b v‖² would therefore understate coverage by about that factor.
- Use the cross-fit estimate (vA·P_b vB)/(vA·vB): the noise parts are independent, so they
  drop out.
- Map the block's directions into z through the fixed linear chain: bare u → mass_chol /
  coarse T → frozen metric.
- Report alongside it the same quantity for the configuration axis and for s.

### 3. Step 2 overlaps earlier evidence; fold it into step 4

With m = 0, the block is a joint version of moves already screened:
- the collective slices move each field's level on these same patterns (1D, the rest fixed);
- shared-parameter slices were screened out;
- fixed coupling K ≠ 0 (shared_coupling) is a linear m for the shared parameters, and it
  was neutral.

So a separate m = 0 GPU screen is expected to say little. Run its code path only as a short
smoke and cost run (acceptance, gradients per update, seconds). Keep m = 0 as an arm of step
4, which saves one bounded GPU comparison.

### 4. Cost: the ask-first rule probably applies

- A NUTS block update costs 2^depth full-scene gradients: ~8–32 at depth 3–5, against
  ~27–39 leapfrog steps per current HMC sweep.
- One block update per sweep could therefore roughly double cost. The smoke run should
  measure this.
- Then choose a schedule before step 4 (every k sweeps, or fixed-length block HMC with
  jitter). The matched wall time of step 4 accounts for whichever is chosen.

### 5. The residual map m

- **Compute modes in the sampler coordinates, Jacobian-adjusted** (as `prepare_sampling`'s
  reference does), so bounded parameters do not pile up at bounds.
- **Only the b-dependence of (conditional mode − conditional mean) matters;** a constant
  offset is absorbed into ε. In ~16k dimensions the entropy shift between mode and mean can
  be large and can vary with b. Step 3b's gate compares m with held-out modes, which cannot
  see this.
  - Add a check on held-out stored states (validation, not fitting): with ε = r − m(b), the
    cross-fitted covariance between ε and b along the slow axes should fall well below that
    between r and b.
  - Without this, a mode-based m that fits its design points could leave the trap in
    place.
- **The dimension of b against the design size.** Smooth nonlinear functions of ~30
  variables from ~50–200 design points will overfit.
  - Prefer structure: linear in b plus curvature along one to three learned directions
    (the route coordinate, the leading block directions of the slow axes), or an additive
    low-order expansion.
  - Select it by the held-out gate.
- **The cost of r*(b).** Each conditional mode is a ~16k-dimensional L-BFGS or Gauss–Newton
  solve, with hundreds to thousands of gradients at tol 1e−4 from a distant start; fewer
  with continuation. Time one design point before fixing the design size (step 3a's cost
  estimate).

### 6. Smaller points

- **The block metric is chain-centred,** so the logzsol-level configuration axis is sized
  by its within-chain spread (~40 against ~1500 between chains). The block will not by
  itself carry chains between configurations. That matches the reading "movement within
  configurations improves but start dependence stays"; jumps stay parked.
- **The amplitude map is triangular** in each pixel's other parameters. A level of an
  amplitude field in u is therefore not a level in θ. That is fine for exactness, but
  attribution must be done in θ.
- **Design points from the U4 route** use run-discovered clusters, which the learned-modes
  rule allows. Their selection must stay automatic: dispersed quenched states, not
  hand-named configurations.
- **Step 3a's fold reading:** a fold in r*(b) along the route is informative on its own,
  and cheap once the mode solver exists. Run it before fitting m.

### Suggested order (plan names)

1. G1a v2 rerun: finish the audit, including the logzsol profiles.
2. **CB1** coverage, cross-fitted (CPU).
3. **CB3a** one conditional-mode solve timed, then the route profile and fold check.
4. **CB3c** unit tests and the block kernel, with a short smoke/cost run (the step-2 code
   path; ask before a schedule that could double cost).
5. **CB3b** fit m with the held-out gate plus the ε–b decorrelation check.
6. **CB4** three-arm comparison.

---

## Responses to the review (user, 2026-10-15)

1. **CB1 coverage:** cross-fitted (vA·P_b vB)/(vA·vB), with the block directions mapped into z
   through mass_chol, the coarse correction and the metric. **CB1 authorized (CPU only).**
2. **Step 2:** a short smoke/cost run only; m = 0 stays an arm of step 4. It is not quite a
   duplicate:
   - the slices are 1D;
   - +S held pixel values fixed;
   - K ≠ 0 was a fixed linear m inside the preconditioner.

   A joint block with a dense metric moves levels and shared parameters together. It still
   needs no GPU comparison of its own.
3. **Cost:**
   - The smoke run measures seconds per full-scene gradient.
   - Step 4 uses fixed-length short-trajectory HMC in the block, applied every k sweeps, with
     k chosen to keep the overhead near 30–50% (paid for in the equal-wall-time
     comparison).
   - If that is not possible, ask before running.
4. **Conditional modes:**
   - Modes of the density in sampler coordinates, log-Jacobian included.
   - The cross-fitted check that Cov(ε, b) ≪ Cov(r, b) on held-out stored states.
   - Read that check as local within configurations: the stored states do not sample the
     b-range in equilibrium.
5. **Form of m:**
   - Linear in b plus curvature along 1–3 learned directions, starting with the route
     coordinate; the held-out gate chooses.
   - A purely linear m is close to a dense metric over (b, r), which G2a tested, so any gain
     must come from the curvature terms. Report the gate with and without them.
   - Time one conditional-mode solve before sizing the design: the whole m line depends on
     that cost.
6. **Smaller points:**
   - Crossing must come from m along the route (if connected) or from the ladder or jumps;
     a chain-centred block metric will not do it.
   - Attribute results in θ.
   - The fold check comes before fitting m.

**Metallicity nodes (user):** L/M/H differ mainly along the logzsol level, so kinks at
SSP-library metallicities could create part of the configuration structure.
- Report where the pixel logzsol values of L/M/H sit relative to the nodes.
- Report whether the profiles along the level show kinks or local maxima at nodes.
- A smoother interpolation across nodes would be a numerical model change, not a
  scientific-prior change, and possibly a bigger lever than m(b). **It is the user's
  decision: bring it to the user, never change it unasked.**
- G1a v2 found the profiles smooth, with kinks ≤ 0.9% of the derivative range. The
  per-pixel node positions are reported by CB1.

**FC1a numbers (user):** dust1 −0.10 and tau +0.10 are in the recorded output, from chart (i)'s
B2 (probe-sup) row. "Best tested" means the best over all damping rows. For these drivers that
is the most heavily damped row, the one closest to no compensation, which supports the
verdict. The tage +0.34 qualifier stays.

**Order (user):** G1a v2 (done), CB1, timing of one conditional-mode solve, the fold check.

---

## Addendum: nested sampling on the collapsed target (user-approved direction; after step 3b)

**Status (2026-10-15): never run; its premise is gone.**
- The fold check found two residual basins at the same b, so no single m(b) exists. A
  collapsed π(b, m(b)) would see only one branch.
- One m per branch is excluded as a method (benchmark rule). Per-call r*(b) solves (~0.5 s)
  make 1e5–1e6 calls 14–140 h.
- For the weight question, mode-based evidences are too coordinate-sensitive: CB3b's
  log-Jacobian moves the L/H mode heights by 41–59 nats, against ~14 nats for a 1e−6
  weight.

As received, after review.

**3d. Nested sampling on the collapsed target π(b, m(b)).**
- Run it in b only (~25 dims), with a simple frozen reference g(b) covering the dispersed
  states' range.
- Store log L_data and the prior part separately for every dead point, so the run can be
  reweighted to any ladder β.
- Report modes (clusters of the posterior samples), approximate evidences per mode, and
  whether they match L/M/H. Label these collapsed-model evidences, not posterior weights.
- Time a batch of calls before choosing the number of live points.

**3e. Residual-volume correction at each mode.** Compute ½ log det of the residual conditional
Hessian at r*(b) by stochastic Lanczos, with a few probes, at the modes only. Report how much
it changes the relative evidences.

**Step 4, extra arm: independence jumps for the block.**
- Fit a mixture q(b) to the resampled nested-sampling posterior and freeze it.
- Propose b′ ~ q with ε fixed, accepted with π(b′, m(b′)+ε) q(b) / [π(b, m(b)+ε) q(b′)].
- Measure the acceptance of jumps between configurations, and start dependence at equal wall
  time against the other arms.

**Dependencies:**
- It needs m to pass its gate. With m = 0 the collapsed target is a profile at frozen
  residuals, badly biased, and computing r*(b) per call is too expensive.
- If the fold check (3a) finds folds, stop and report. One m per branch and (configuration,
  b) proposals would need their own design.

**Caveats (user):** the evidences can be badly wrong where residual volumes differ, even with
the Laplace correction. They generate hypotheses; the jump arm, judged on start dependence, is
the test.

**Review notes (2026-10-15):**
- **Sign of 3e.** The Laplace marginal is π(b, r*) · |H_r|^(−1/2), so the correction is
  **−½ log det H_r** (equivalently +½ log det of the conditional covariance). More residual
  room should raise a configuration's evidence.
- **The reference g(b) enters the nested-sampling likelihood.**
  - Sampling from g as the nested-sampling prior makes the likelihood
    π(b, m(b)) / g(b), so the evidence is relative to g.
  - The β-reweighting tempers only the data part. Keep log L_data, the scene prior and
    log g separate per dead point.
- **A cheap pre-check before the jump arm (after m, CPU-scale).** Its acceptance depends on
  whether ε from one configuration fits another (ε is the deviation about m).
  - Transplant ε from held-out states of one configuration onto the b of another, and look
    at the distribution of log π(b′, m(b′)+ε) − log π(b, m(b)+ε).
  - If those ratios are hopeless, the arm is predicted to fail before any GPU run.
- **Cost.** G1a timed value + gradient at ~0.01–0.02 s per state (batched). Value-only
  calls may be a few ms. So 1e5–1e6 calls is ~5 min to ~1–2 h: time it as the addendum
  says.
- **Implementation.** The batched JAX likelihood needs a JAX-side or batched nested
  sampler; dynesty is a CPU legacy extra. Choose at 3d.
