# Pending feature-coordinate tests and agent handoff

Recorded 2026-10-15. **FC1a ran (2026-10-15, before G2b at the user's choice):**
[fc1a_feature_chart_screen_cell.py](../scripts/cells/fc1a_feature_chart_screen_cell.py). Its pre-stated
reading was "B1/B2 route insufficient: UNRESOLVED". **Relabelled by the user (2026-10-15):**
rejected for the bottleneck drivers at every damping tested, with a prohibitive
guaranteed-inverse cost.
- The configuration axis (logzsol level) gets −0.00, dust1 ≤ −0.25 and tage +0.34 at the
  default damping (modest). Assumption A6 fails, so a sharper certificate would not rescue
  them.
- Scope: per-pixel feature charts with these followers on this model. They help the
  data-informed drivers (0.85–0.99).
- See [history](history.md). The collective-block design
  ([collective_block_design.md](collective_block_design.md)) targets these drivers instead. **Parked by the user (2026-10-15).** FC1b is not authorized; no solver, chart density or
certificate exists.
The [active plan](new_plan.md) owns the queue. This document specifies a conditional
follow-up, not a second work order. Recheck newer results before developing it.

## Trigger and scope

First finish G2a/G2b: verify and compare the pooled within-chain metric. Revisit
this candidate if configuration/start dependence survives that intervention.
If G2 fails its own checks, resolve its interpretation before selecting a new build.
The present authorization is to record the tests and handoff, not to run them.

**Hypothesis:** nonlinear photometric-feature coordinates let HMC move shared and
pixel parameters jointly more efficiently than the current coordinates or isolated
map-B moves. This changes geometry, not the target, and need not resolve genuine
posterior barriers. Priors and the final HMC acceptance still matter.

## Context for an agent without the conversation

- AGN L/M/H are diagnostic labels, not an exhaustive basin catalogue. M′ denotes
  M-labelled arrivals retaining differences from A3b M; its posterior mass is unknown.
- C2 forced heating/cooling changed labels but did not demonstrate exact global mixing.
  C2c and later diagnostics show persistent start dependence, including within L.
- K1b's regression-based line slices failed in physical and unconstrained coordinates.
- G1′b found metric-scale errors and two slow within-chain modes; G2 tests that simpler
  explanation first. See [history](history.md) for current numbers and qualifications.
- Map B already compensates parameter changes through state-dependent feature solves.
  It reduced photometric cost but encountered bounds, missing roots, poor conditioning
  and spatial-prior costs. It is not a globally established coordinate system.
- The new idea is to evolve feature coordinates AND physical-decomposition coordinates
  together in HMC. It does not constrain all trajectories to fixed flux or colour.
- The amplitude map scales amplitude sensitivity; it does not preserve every band flux.
  Use a simple analytic dust family to validate generic machinery, not a named-parameter
  production branch or a requirement to reproduce a literal pivot basis.

## Candidate chart

In fixed, complete coordinates q = (sigma, a, c), sigma denotes shared parameters,
a the retained complement, and c the per-pixel follower coefficients. Propose

    y = (sigma, a, phi(c; sigma, a))
    phi = P log f_surrogate(sigma, a, c) + Lambda c

Choose one consistent joint chart; map B's different driver menus do not automatically
combine into one. Freeze feature rows P, follower bases U, active dimensions and
damping Lambda after training. State-dependent choices need additional derivatives
and an explicit globally defined construction. Keep the likelihood emulator and the
scientific target unchanged; a separate smooth surrogate defines only the chart.

For every allowed shared/complement value and every c in R^k, seek certified bounds

    sym(D_c phi) >= mu I,       ||D_c phi||_2 <= L,       0 < mu <= L.

With appropriate continuity on all R^k, strong monotonicity gives a unique global
inverse onto R^k. Edge-damped coordinates give an unbounded follower domain; they do
not themselves prove these bounds. Identity coordinates for a troublesome pixel can
be selected and frozen during construction; no state-dependent dropping of roots or
unrepresented target states is allowed.

## Gate FC1 — feasibility screen, then a certificate

**FC1a: bounded CPU feasibility screen before solver/density implementation.**

- Inspect existing map-B feature selection, damping and failed-pixel records first.
- On stored L/M/M′/H states and a documented grid/probe design over shared parameters,
  measure the smallest symmetric-Jacobian eigenvalue and largest singular value.
  A high-dimensional grid is only a probe, not exhaustive coverage. Separate design
  and held-out chains; report ancestry limitations and all sampled domains.
- Derive at least one candidate uniform bound, covering the whole composed map;
  compare the damping it requires with the observed requirements. Measurements alone
  do not establish conservatism of a bound that has not been computed.
- Possible bounds: certified derivative enclosures for a smooth explicit surrogate,
  or a uniform bound on deviation from a reference Jacobian. Include fixed P/U,
  coordinate transforms, all shared/complement ranges, and table boundary behavior.
- Require positive surrogate flux and control derivatives of log flux. A bounded
  derivative of flux is insufficient near zero flux; h(x) -> 0 alone does not prove
  bounded transformed log-flux derivatives. Include extrapolation/clamping and tails.
- Quantify retained compensation under the required damping, e.g. the induced response
  D_sigma c = -(D_c phi)^(-1) D_sigma phi and remaining noise-weighted measured-flux
  sensitivity. Include spatial-prior cost and the problematic core pixels; local
  data/prior eigenvalue selection does not bound full GMRF costs.
- Output observed vs certified bounds, required Lambda, mu/L, retained response,
  affected pixels, unresolved assumptions and projected inverse iterations.
  State quantitative usefulness/cost thresholds before the held-out reading.

**As implemented (cell header has the details).** Map B's construction (`_pixel_settings`,
default damping and stability screen) on design states from the training chains, two
charts (no complement; complement = the field leading G1′b's configuration direction).
Observed per-pixel extremes on held-out states plus shared grids, joint shared draws and
follower tails. Damping levels: the observed requirement (a lower bound for any guarantee
of this form) and two candidate bounds, B1 (deviation from the mean design Jacobian) and
B2 (sup ||J U||), using probe maxima, so they are not certified. Usefulness counts the
full prior curvature along the induced change, not only data curvature. Projected
fixed-point iterations. Thresholds are fixed in the cell before the held-out reading.

**Reading:** if the candidate bound forces negligible useful compensation, or no
valid whole-domain bound is available within scope, do not build its solver/density.
Reject or mark unresolved this construction, not all feature reparameterizations.

**FC1b: mathematical chart and solver specification, only after FC1a is promising.**

- Supply a genuine certificate over the full domain, with justified numerical
  enclosures if computed. Spline coefficients permit bounds; neither ordinary
  floating-point coefficient inspection nor a grid is automatically a certificate.
- For target feature value b, the iteration c <- c - alpha(phi(c)-b),
  alpha = mu/L^2, contracts in exact arithmetic by q = sqrt(1-mu^2/L^2).
  From initial residual r0, ||c_n-c_*|| <= q^n ||r0||/mu, and residual is bounded
  by L times that error. Specify initialization, tolerances and an iteration budget.
- There is no uniform absolute tolerance from a fixed count on an unbounded domain
  without a uniform initial-error bound. Derive such a bound or use a documented
  residual-dependent count. Include roundoff accumulation and attainable fp32 accuracy.
- Newton may accelerate the solve only with specified safeguards and a fallback
  covered by the convergence argument. A solver failure cannot silently remove support.

## Gate FC2 — complete density and numerical validity

- If rho(q) already includes the transformation from physical parameters, use
  log pi_y = log rho(q(y)) - log|det D_c phi(q(y))|. Include all other coordinate
  factors exactly once; the chart determinant is not tempered.
- Check the numerical inverse, density determinant and gradients as one construction.
  Autodiff through finite iterations does not automatically justify an exact-root
  determinant. Bound approximation errors or account for the actual numerical map.
- Ensure smoothness of the complete transformed density, including mixed derivatives
  with shared parameters, limiter switches and domain extensions. C2 along follower
  axes alone is insufficient. Do not replace the target emulator to obtain smoothness.
- Validate against an analytic dust example and a small coupled spatial-prior example:
  inverse round trips, determinant, transformed density and gradients, then short
  trajectory reversibility/energy checks. Use higher precision on small examples as
  a reference and check accumulated scene-wide fp32 error, not only pixel residuals.
  Literal recovery of the analytic pivot or reduced sample correlation is not a gate.

## Gate FC3 — measured complete-gradient cost

Time inverse solving, conditional-table work, log determinants and their gradients,
and the unchanged target evaluation together. Report compilation/setup separately,
iteration distributions and worst cases across held-out populations and tails.
Compare with the post-G2 baseline; multiplying a forward-solve time is not a gradient
benchmark. Establish a cost ceiling before a sampling comparison. No runtime is promised.

## Gate FC4 — bounded sampling comparison

Only after FC1–FC3 pass: compare with the selected post-G2 baseline, identical held-out
physical starts from L/M/M′ (H where available), matched measurement time, adaptation
frozen, all setup costs reported. Track configuration/start dependence, K1a's observable,
logzsol level and withheld summaries, likelihood/prior parts, ESS/error where assessable,
divergences and cost. Fast local motion or high acceptance alone is not success.
Preserve the plan's temperature, ladder and both-image adoption gates. Stop on validity
failure or no useful gain; do not extend runs or generalize automatically.

## Implementation references and deliverables

- [Map B](../spased/fitting/jax_compensated.py): `_pixel_settings`, `make_kernels`,
  feature solves, stability screens and derivative accounting.
- [Original design](archive/new_plan_log_2026-10-07.md): local chart, determinant,
  branch limitations and F2 outcomes; historical, not a run queue.
- [Amplitude map](../spased/models/amplitude_map.py) and
  [emulator](../spased/models/photometry_emulator.py): coordinate factors, conditional
  tables, limited-Hermite interpolation and smoothness constraints.
- [Cell index](../scripts/cells/README.md): current artifacts and notebook setup.
  Data may exist only in the notebook environment; do not recreate upstream runs.

The developing agent should deliver FC1's reproducible measurement/bound report first,
with assumptions, costs, thresholds and pass/fail/unresolved status. Later code and
sampling depend on the preceding gates. Add cell links only when those cells exist.
Keep detailed output in history or artifacts and only current status/next action in
the active plan. Do not change the target or introduce dust-specific production logic.
