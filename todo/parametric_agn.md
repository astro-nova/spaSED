# Parametric AGN component (design, 2026-11-24)

**Decision (user, 2026-11-24):** the AGN host's AGN is parametric. A spatial profile with a few shared parameters
(total luminosity, centre, optional shape) generates **discretized intrinsic per-pixel AGN maps** (e.g.
`log_lagn_5500`), which then feed the existing pipeline unchanged: per-pixel spectral model / emulator (each pixel's
dust and energy balance), PSF, resampling, likelihood. The maps are derived, never sampled. The free per-pixel map
(`RadialDecayPrior`) is deferred as a later "non-parametric" step (e.g. a residual map on a compact support).

**Why:** the per-pixel map kept ~4,096 sampled AGN coordinates, most prior-dominated near a wall (1 dex below the
off value; 1σ at r = 15 px, 2σ at r = 30 px): hundreds to thousands of reflections per transition, cap rejections,
38–40 s kernel calls (history 2026-11-23). The parametric form removes those coordinates by construction.

## Interface

- A **profile** maps shared parameters to per-pixel fractions `w_i(φ)` on the model grid (intrinsic, before the
  PSF; Σ w_i = 1 over the grid). Field `log_lagn_5500_i = log10 L_total + log10 w_i`; pixels with w_i = 0 carry no
  AGN (exact zero at the amplitude interface, not log 0).
- Hooked after unpacking (`_unpack_scene_params`, jax_scene_model.py) and used by **every** consumer: fit, exact
  spectral evaluation, plots, SED extraction, initialization, report quantities.
- **Analytic profile library (user 2026-11-24):** point source, Gaussian, Moffat, Sérsic, each with a free
  sub-pixel centre and its shape parameters (width, axis ratio, position angle, index). Standalone JAX module in
  `spased/models/` (astropy.modeling is NumPy and evaluates at pixel centres; GalSim integrates pixels but is C++
  without autodiff); astropy / GalSim as CPU test references only.
- **One discretization for every profile (user: "all parametric models through the same approach"):** quadrature
  points in the profile's own frame (centred on (xc, yc), scaled by the width, rotated by the position angle; a
  point source = one point, Gaussian = Gauss–Hermite, Moffat / Sérsic = radial points in log r, which resolves the
  Sérsic cusp), each deposited on the model grid with **quadratic B-spline (TSC) weights over 3 × 3 pixels**.
  Properties: weights ≥ 0 and summing to 1 (flux conserved; light deposited off the grid is lost, not
  renormalized); exact centroid; position-independent spread (variance 1/4 px² per axis, so no pull towards pixel
  centres; bilinear's f(1 − f) varies from 0 to 1/4); continuous gradients in every parameter; width → 0 collapses
  smoothly onto the point source (no wall). Number of quadrature points derived from the prior range (point spacing
  ≲ one pixel at the widest allowed profile), not a fixed oversampling factor.
- **Cost of the approximation:** a constant extra spread σ = 0.5 model px. Check first (CPU): the prepared PSFs'
  width in model pixels per band; negligible if well above 0.5 px. If not, a finer model grid, not another method.
- **Decided (user 2026-11-24):** free centre; every profile through the map (no PSF-stage special case). Each
  pixel's AGN light passes that pixel's screens as now (dust2 diffuse + dust4), so the point source's sightline is
  the B-spline-weighted mix of its 3 × 3 pixels (continuous in the centre); energy balance per pixel unchanged.
- Requirement kept: the AGN spectrum does not depend on the per-pixel luminosity (splitting is exact only then).

## Parameters and priors

- Shared: `log_L_total` (TopHat, needed by exact prior draws), centre (fixed, or TopHat around the measured peak),
  shape parameters (TopHat). The per-pixel AGN bounds and the radial prior go; the radial term added to the metric
  on 2026-11-23 then has no user.
- Centre: measured from the data (H-band peak → model pixels, automatic). Yesterday's residuals suggest the current
  `agn_xc_init / agn_yc_init` is off by a few pixels.
- Stage 2 → 3: the one-zone AGN luminosity is `log_L_total` directly; stage 3 still chooses the AGN-bright or
  AGN-faint integrated mode (the other is the natural second start).

## Code changes (CPU tests for each)

1. Profile library + derived-field layer (layout: derived fields not in theta; the generator's inputs free).
2. Amplitude interface: exact zeros for w_i = 0 (emulator and exact path; finite gradients).
3. Emulator coverage check: the derived field is covered through the generator's shared inputs.
4. Prior draws, stage fingerprints, initialization (`custom_init_map` / lift), report and plots.
5. Scalable metric / scene structure: no AGN slot; the new shared parameters in the collective block.
6. Tests: flux conservation (Σ w = 1), gradients (finite differences incl. the `cic` centre), forward model equals
   the old per-pixel map path for the same generated map, metric builds at β = 0.

## Open (user)

- Open: the PSF-width check above; priors (ranges) for log L_total, the centre and the shape parameters (TopHat for
  exact prior draws).
- Not addressed here: the shared-parameter walls on the cold rungs (tau, dust_index, dust_bump, dust4) and the
  lockstep cost of the collision loop; measured by the short [N1] after the change.

## Implementation (2026-11-24; syntax-checked only, tests not yet run)

- `spased/models/source_profiles.py`: `bspline2_weights`, `ProfileSource` (base: parameters `total`, `yc`, `xc`
  (+ shape in subclasses), quadrature points → B-spline deposition; `field_values` = log10 L_total + log10 max(w,
  1e-30), the floor a float32 guard), `PointSource`, `parametric_configs` (the params section). Exported from
  `spased.models`. Tests passed (user 2026-11-24, before the params-format change).
- PSF-width check: `scripts/cells/psf_bspline_check_cell.py` [P0] (CPU): per band FWHM in model pixels,
  0.25 / σ², peak drop, χ² of B-spline vs exact point at the data's peak flux (upper bound).
- `ParameterLayout(..., derived=)`: validation (field fixed, single-component spatial; inputs shared scalars; one
  source per field), `unpack` / `initial_params` generate the field, `derived_names`, `derived_bounds`.
- **Model params (user 2026-11-24):** `params = {"shared": {...}, "spatial": {...}, "parametric": {field:
  {"model": "point" | class | instance, "model_params": {"total", "yc", "xc": {free, init, prior}}}}}`; the
  source's parameters become shared `<field>_<parameter>` (e.g. `log_lagn_5500_total`, `log_lagn_5500_yc`,
  `log_lagn_5500_xc`); the field is added as a fixed spatial entry. The former flat form still works.
  `Model.from_configs(..., derived_fields=)` for prepared configs; `set_parameters` refreshes the map; fingerprints
  (model and stage-1 parts) include the sources.
- Emulator: a derived log10 amplitude takes its reference / largest amplitude from the luminosity prior; the new
  shared parameters are probed like any free parameter (no effect on the tables → covered). Rebuild needed.
- Stage 2 → 3: `one_zone_model` makes the field the one-zone parameter with the luminosity prior (exact) and leaves
  the source's own parameters out; `lift` sets the total from it and keeps the centre.
- Report quantities (`batch_fields`) and `plot_maps` generate the map per state; a spatial prior on the field is
  refused with a message.
- Tests: `tests/test_source_profiles.py` (B-spline moments and C¹, layout NumPy / JAX, centre gradients, validation,
  forward model vs the same map per pixel, one-zone model and lift).
- Review 2026-11-24 (history): emulator validation exercises the generated field over the total's box; the field is
  `covered` (stage 2 reuses the emulator); probe populations vary shared parameters; the PSF check tests sub-pixel
  offsets; stage-3 refinement includes the source's free parameters; one-zone report quantities alias the total.

