# Prospector 2D

Spatially-resolved spectral energy distribution (SED) fitting.

Prospector 2D extends the [Prospector](https://github.com/bd-j/prospector) SED fitting framework (Johnson et al., 2021) to fit all pixels in a multi-wavelength image simultaneously, recovering spatially-resolved maps of stellar population properties (stellar mass, star formation history, dust, metallicity, AGN) across a galaxy.

## Motivation

Multi-wavelength surveys now cover the full UV-to-IR spectrum (GALEX, SDSS, Pan-STARRS, UNIONS, WISE, Rubin LSST), and high-resolution imaging makes spatially-resolved analysis possible. But current pixel-by-pixel SED fitting tools treat each pixel independently, which:

1. **Requires degrading all images to the worst resolution** -- losing information from well-resolved bands
2. **Ignores spatial information** -- adjacent pixels cannot inform each other, leading to noisy or unphysical maps

Prospector 2D solves both problems by fitting a single forward model of the galaxy: a model image is generated at fine resolution, convolved with each filter's PSF, and compared to each observation at its native pixel scale.

## How It Works

```
For each likelihood evaluation:

1. Define a model pixel grid (finer than all observations)
2. Evaluate an SED at every model pixel using speculator (neural emulator)
3. For each filter:
   a. Project pixel spectra through the filter transmission curve
   b. Convolve the resulting model image with the filter's PSF
   c. Rebin to the observation's pixel scale
4. Compare to observed images via chi-squared likelihood
5. Sample the posterior with BlackJAX NUTS (gradient-based, via JAX autodiff)
```

This means a single fit naturally handles multi-resolution data (e.g., HST at 0.1"/pix alongside Spitzer at 0.6"/pix) without degrading any image.

## Architecture

Prospector 2D is built as a layer on top of the existing Prospector parameter and observation infrastructure. Its differentiable scene likelihood and JAX samplers are specific to the 2D path.

### New Components

| Module | Class | Purpose |
|--------|-------|---------|
| `prospect.models.pixel_grid` | `PixelGrid` | Defines the model spatial grid (size, pixel scale) |
| `prospect.observation.image_observation` | `ImageObservation` | 2D image data container (one per filter) |
| `prospect.models.jax_scene_model` | `JaxSceneModel` | Forward model: parameters -> model images (JAX, differentiable) |
| `prospect.models.initialization` | `initialize_logmass_from_image`, `fit_sersic_2d` | Sersic-based mass initialization from a reference image |
| `prospect.models.spatial_priors` | `GMRFPrior`, `RadialAGNPrior`, `SpatialPriorSet`, `lambda_from_pixel_sigma` | Spatial priors + smoothing-strength helper |
| `prospect.sources.jax_speculator_basis` | `JaxSpeculatorBasis` | Neural emulator for fast SED evaluation (JAX, differentiable) |
| `prospect.fitting.jax_sampling` | `run_jax_nuts`, `run_jax_optimize`, `estimate_*_inverse_mass_matrix` | NUTS sampler, MAP optimizer, mass-matrix estimators |
| `prospect.fitting.jax_chees` | `run_jax_chees` | Multi-chain ChEES adaptive HMC (no treedepth, on-the-fly trajectory tuning) |

### Key Design Decisions

- **JaxSceneModel inherits ProspectorParams**, so it reuses parameter indexing and bookkeeping. Its JAX posterior has explicit implementations for `Uniform`/`TopHat`, `Normal`, `StudentT`, `ClippedNormal`, `LogUniform`, `LogNormal`, and `Beta`; other prior types are rejected rather than treated as flat.

- **2D arrays + 2D boolean masks** naturally flatten to 1D via numpy advanced indexing, so the existing `NoiseModel.lnlike` works without modification.

- **Batched speculator evaluation**: all pixels are evaluated in a single matrix multiplication through the neural network. For a 20x20 grid, this takes ~1ms.

- **Parameters are split into shared (global) and spatial (per-pixel)**: e.g., redshift is shared across the galaxy, while stellar mass varies per pixel.

- **Mass is sampled in log space (`logmass`)**: The forward model accepts `logmass` (log10 Msun) directly, avoiding the exp-then-log round-trip and producing well-scaled gradients for HMC. This also equalizes gradient magnitudes across parameters, reducing the condition number by orders of magnitude. A Sersic-based initialization utility (`initialize_logmass_from_image`) provides spatially varying starting values from a reference-band image.

## Quick Start

The 2D scene model is **JAX-only**. (The old numpy `SceneModel` + `SpeculatorBasis`
emcee/dynesty backend was removed — it duplicated the forward model and was never
used in practice. emcee/dynesty remain available for upstream 1D Prospector models.)

Gradient-based sampling (BlackJAX NUTS) differentiates through the full forward
model, so it scales to the high-dimensional posteriors of large grids (ndim ~900
for 10×10).

> **Enable double precision for real fits.** Put this at the very top of your
> script, before importing the model. float64 is recommended for demanding
> high-dimensional fits because float32 can lose precision in long trajectories:
>
> ```python
> import jax
> jax.config.update("jax_enable_x64", True)
> ```

```python
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)   # do this first — see note above

from prospect.models import JaxSceneModel, PixelGrid
from prospect.models import priors
from prospect.models.spatial_priors import GMRFPrior, RadialAGNPrior, SpatialPriorSet
from prospect.observation import ImageObservation
from prospect.sources import JaxSpeculatorBasis
from prospect.fitting import run_jax_nuts

# 1. Define model pixel grid
grid = PixelGrid(n_x=20, n_y=20, pixel_scale=0.05)

# 2. Configure parameters
shared_params = {
    'zred': {
        'N': 1, 'isfree': True, 'init': 0.5,
        'prior': priors.Uniform(mini=0.0, maxi=2.0),
    },
}

spatial_params = {
    'logmass': {
        'N': 1, 'isfree': True, 'init': 8.0,
        'prior': priors.Uniform(mini=5.0, maxi=12.0),
    },
    'logzsol': {
        'N': 1, 'isfree': True, 'init': -0.5,
        'prior': priors.Uniform(mini=-2.0, maxi=0.2),
    },
    'logsfr_ratios': {
        'N': 6, 'isfree': True, 'init': 0.0,
        'prior': priors.Normal(mean=0.0, sigma=0.3),
    },
    'dust2': {
        'N': 1, 'isfree': True, 'init': 0.3,
        'prior': priors.Uniform(mini=0.0, maxi=4.0),
    },
}

# 3. Build the JAX model
model = JaxSceneModel(shared_params, spatial_params, grid)

# 4. Load observations (one ImageObservation per filter)
obs_list = [
    ImageObservation(
        flux=hst_f160w_image,
        uncertainty=hst_f160w_unc,
        mask=hst_f160w_mask,
        filter_name='wfc3_ir_f160w',
        psf=hst_psf,
        pixel_scale=0.13,
        model_pixel_scale=0.05,
        zeropoint=25.0,
    ),
    ImageObservation(
        flux=irac_ch1_image,
        uncertainty=irac_ch1_unc,
        mask=irac_ch1_mask,
        filter_name='spitzer_irac_ch1',
        psf=irac_psf,
        pixel_scale=0.6,
        model_pixel_scale=0.05,
    ),
]
[obs.rectify() for obs in obs_list]

# 5. Initialize the JAX spectral source
sps = JaxSpeculatorBasis(
    model_dir='path/to/speculator/trained_models/prospector_alpha'
)

# 6. Configure spatial priors
#    - GMRF smoothing on mass, metallicity, SFH (not dust -- dust is patchy)
#    - Radial AGN prior to confine AGN emission to the center (optional)
#
#    lambda is a *precision* on neighbour differences: a single adjacent-pixel
#    step has scale ~1/sqrt(lambda) in the parameter's own units. For dex-valued
#    params, smooth maps (~0.05-0.1 dex steps) need lambda ~ 100-400 -- NOT ~1.
#    Use spatial_priors.lambda_from_pixel_sigma(sigma) to convert.
gmrf = GMRFPrior(smoothing={
    'logmass': 100.0,        # ~0.1 dex steps between neighbours
    'logzsol': 400.0,        # ~0.05 dex -- metallicity maps are smoother
    'logsfr_ratios': 50.0,   # ~0.14 dex -- lighter smoothing for SFH
    # dust2 omitted: no spatial smoothing (dust is irregular)
})
agn_prior = RadialAGNPrior(r_scale=2.0)  # penalize AGN away from center
spatial_priors = SpatialPriorSet([gmrf, agn_prior])

# 7. Stage 1: warmup-only (adapt step size + mass matrix)
warmup, t_warm = run_jax_nuts(
    obs_list, model, sps,
    spatial_priors=spatial_priors,
    num_warmup=500,
    warmup_only=True,
    target_acceptance=0.80,
)
print(f"Tuned step size: {float(warmup['step_size']):.3e}")
print(f"Mass matrix shape: {warmup['inverse_mass_matrix'].shape}")

# 8. Stage 2: production sampling (reuse tuned warmup state)
result, t_prod = run_jax_nuts(
    obs_list, model, sps,
    spatial_priors=spatial_priors,
    num_samples=2000,
    warmup_result=warmup,
)
samples = result['samples']           # (2000, ndim) array
log_post = result['log_posterior']    # (2000,) array
print(f"Divergences: {result['divergences'].sum()}")
print(f"Mean acceptance: {result['acceptance_rate'].mean():.3f}")
```

#### Reparameterizations for high-dimensional fits

For problems where a strong GMRF prior couples many pixels, or where intra-pixel parameter degeneracies (mass-age, dust-metallicity) dominate the posterior shape, `run_jax_nuts` accepts two optional **reparameterizations** that reshape the geometry without changing the posterior:

- `whiten_gmrf={param: lambda, ...}` absorbs the GMRF spatial correlation operator into a 2D-DCT-based change of variables. Bounds and ordinary parameter-prior curvature remain, so the complete prior is generally not isotropic in these coordinates.
- `mass_chol` applies a per-pixel block-diagonal Cholesky stretch to capture intra-pixel parameter correlations. Estimated cheaply at the MAP via `estimate_block_diag_inverse_mass_matrix`.

```python
from prospect.fitting import run_jax_optimize, run_jax_nuts
from prospect.fitting.jax_sampling import estimate_block_diag_inverse_mass_matrix

# 1. Find the MAP first.
map_result, _ = run_jax_optimize(obs_list, model, sps, spatial_priors=spatial_priors)
model.set_parameters(map_result['theta_map'])

# 2. Estimate per-pixel block-diagonal mass matrix at the MAP.
mass_chol, inv_blocks, info = estimate_block_diag_inverse_mass_matrix(
    obs_list, model, sps,
    u_map=map_result['u_map'],
    spatial_priors=spatial_priors,
    n_samples=64,
)

# 3. Sample with both reparameterizations on. whiten_gmrf strengths must
#    match those configured in your GMRFPrior.
result, t = run_jax_nuts(
    obs_list, model, sps,
    spatial_priors=spatial_priors,
    whiten_gmrf={'logmass': 1.0, 'logzsol': 2.0},
    mass_chol=mass_chol,
    num_warmup=300, num_samples=2000,
)
```

These transforms are coordinate changes only — `result['samples']` is still in physical units. They affect how efficiently the sampler explores, not what it explores. See [docs/algorithm/reparameterization.rst](docs/algorithm/reparameterization.rst) for an undergrad-level explanation of *why* this helps and when it can hurt.

### Initializing Mass from a Reference Image

Instead of starting every pixel at the same mass, you can initialize the `logmass` map from a reference-band image. This fits a 2D Sersic profile and converts flux to mass using a mass-to-light ratio:

```python
from prospect.models import initialize_logmass_from_image

# Pick a rest-frame band that traces stellar mass
ref_obs = obs_list[0]  # e.g., observed r-band for a low-z galaxy

logmass_map, logmass_flat, sersic_params = initialize_logmass_from_image(
    ref_obs, grid,
    band='r',        # rest-frame band -> selects M/L ~ 1.5 Msun/Lsun
    zred=0.05,       # galaxy redshift (for flux -> luminosity conversion)
    # ml_ratio=1.5,  # or supply your own M/L directly
)

# Use as initial values in the spatial config
spatial_params['logmass']['init'] = logmass_flat
```

Default M/L ratios (Chabrier IMF, from Bell et al. 2003) are provided for common rest-frame bands: `u` (2.0), `g` (1.8), `r` (1.5), `i` (1.2), `z` (1.0), `J` (0.8), `H` (0.6), `K` (0.5). Supply `ml_ratio` directly for other bands or if you have a better estimate from rest-frame colors.

### Extracting Parameter Maps

After fitting, extract 2D maps of any spatial parameter (works with both backends):

```python
logmass_map = model.get_pixel_map('logmass')      # (20, 20) array
dust_map    = model.get_pixel_map('dust2')         # (20, 20) array
sfr_map     = model.get_pixel_map('logsfr_ratios') # (20, 20, 6) array
```

## Speculator: Fast SED Emulation

Prospector 2D uses [speculator](https://arxiv.org/abs/1911.11778) (Alsing et al., 2020), a neural network emulator trained on the Prospector-alpha model. This replaces FSPS for SED generation, providing:

- Orders-of-magnitude speedup over FSPS
- Batched evaluation (all pixels simultaneously via matrix multiplication)
- Full UV-to-IR coverage (1000 A - 30 um) via three stitched sub-models

The emulated spectrum includes dust attenuation, nebular emission, and AGN emission. Pre-trained models are included in the `speculator/trained_models/` directory.

The bundled `speculator` package also provides **Photulator** -- a direct photometry emulator that predicts magnitudes without generating a full spectrum. This requires user-trained models for specific filter sets and is not wired into the 2D forward model, which works from full emulated spectra.

## Multi-Resolution Image Handling

The model pixel grid should sample the narrowest PSF adequately (a common choice is at most half its FWHM). Pixel-scale ratios may be non-integer: exact physical pixel-edge overlaps map the model grid to each observation.

```
Model grid:     0.05"/pix  (20x20 = 400 pixels)
                    |
                    v
HST F160W:      rebin 2x  -> 0.10"/pix  (10x10)
HST F814W:      rebin 2x  -> 0.10"/pix  (10x10)
Spitzer IRAC:   rebin 12x -> 0.60"/pix  (1x1 or 2x2)
```

For each filter, the model image is convolved with that filter's PSF, then integrated over the observation pixels. `PixelGrid.center` locates the model footprint; `ImageObservation.spatial_offset` locates an observation relative to it. Geometry must fully cover the requested footprint unless `allow_partial_overlap=True`, which is intended for explicit model halos or deliberate crops. PSFs are sampled on a centered odd grid at the model pixel scale, avoiding the half-pixel ambiguity of even convolution kernels.

## Parameter Space

For a 10x10 grid with a typical parameter set:

| Parameter | Type | Count |
|-----------|------|-------|
| `zred` | shared | 1 |
| `logmass` | spatial | 100 |
| `logzsol` | spatial | 100 |
| `logsfr_ratios` | spatial | 600 |
| `dust2` | spatial | 100 |
| **Total** | | **~901** |

This is a high-dimensional problem, so the 2D scene model is fit exclusively with the JAX backend and BlackJAX NUTS (see below), which uses automatic differentiation through the full forward model to sample efficiently. (emcee/dynesty remain available for upstream 1D Prospector models, but not for the 2D scene model.)

## JAX Backend and Gradient-Based Sampling

The 2D scene model is JAX-only: the number of free parameters (hundreds to thousands) makes ensemble and nested samplers impractical, so it uses Hamiltonian Monte Carlo (HMC/NUTS) with automatic differentiation. Run in float64 (`jax.config.update("jax_enable_x64", True)`) — see the precision note in the Quick Start.

### JAX Speculator

`JaxSpeculatorBasis` implements the speculator neural network forward pass in pure JAX, loading the same pre-trained pickle files but supporting `jax.jit` and `jax.grad`. All three wavelength sub-models (UV 100--400 nm, optical 400--1100 nm, IR 1.1--30 um) are loaded and stitched.

### JAX Scene Model

`JaxSceneModel` uses JAX operations throughout: `jax.scipy.signal.fftconvolve` for PSF convolution, separable physical area-overlap matrices for resampling, and matrix projection through the filters. Fixed-redshift fits precompute a stacked filter matrix and evaluate only the spectral wavelength subset that contributes to those filters. Free-redshift fits recompute differentiable projection weights as redshift moves. Observation caches include their geometry, PSF, filter, SPS wavelength grid, and redshift mode, and are rebuilt when those inputs change.

`build_log_posterior_fn()` evaluates the declared parameter densities as well as spatial priors and the image likelihood. Sampling includes the unconstrained-to-physical Jacobian. `run_jax_optimize` omits that coordinate Jacobian, so `theta_map` is a MAP estimate for the density in physical parameter space. The JAX likelihood currently supports only the base independent-Gaussian `NoiseModel`; custom noise subclasses and parameter configurations using `depends_on` are rejected explicitly.

### Spatial Priors

Spatial priors regularize the high-dimensional parameter space by encoding physical expectations about how parameters vary across the galaxy:

| Prior | Class | Description |
|-------|-------|-------------|
| GMRF | `GMRFPrior` | Penalizes differences between adjacent pixels (4-connected). Configurable smoothing strength per parameter. |
| Radial AGN | `RadialAGNPrior` | Penalizes AGN parameters away from the grid center. Optional. |

**Recommended smoothing configuration.** `lambda` is a precision on neighbour
differences; a single adjacent-pixel step has scale `~1/sqrt(lambda)` in the
parameter's own units. The values below assume dex-valued parameters — use
`spatial_priors.lambda_from_pixel_sigma(sigma)` to convert a target step size.

| Parameter | `lambda` | ~neighbour step | Rationale |
|-----------|----------|-----------------|-----------|
| `logmass` (stellar mass) | ~100 | 0.1 dex | Smooth mass distributions, but allow structure |
| `logzsol` (metallicity) | ~400 | 0.05 dex | Metallicity gradients are generally smooth |
| `logsfr_ratios` (SFH) | ~50 | 0.14 dex | Spatially coherent, but localized enhancements possible |
| `dust2` (dust) | 0 (none) | — | Dust is patchy and irregular |
| `fagn`, `agn_tau` | radial decay | — | AGN is a nuclear point source (`RadialAGNPrior`) |

> Note: `lambda ~ 1` (a previously circulated "default") corresponds to ~1 dex
> neighbour steps — i.e. essentially no smoothing. Values of order 100 are what
> produce visibly smooth maps.

### BlackJAX NUTS Sampling

The No-U-Turn Sampler (NUTS) from BlackJAX efficiently explores the high-dimensional posterior using gradients computed via JAX autodiff. Window adaptation tunes the step size and diagonal mass matrix during warmup. See the [Quick Start](#quick-start) for a complete worked example, and the recipe below for correlated posteriors.

### Recommended recipe for correlated posteriors: MAP + block IMM + whitening

When neighboring pixels are strongly correlated, plain NUTS window adaptation with a diagonal mass matrix can produce a poorly conditioned metric. Three tools can help:

1. **float64.** `jax.config.update("jax_enable_x64", True)` at the top of the script improves numerical headroom. Returned samples retain the configured sampling precision.
2. **Start at the MAP** via `run_jax_optimize` (L-BFGS on exact JAX gradients).
3. **Reparameterize**: `whiten_gmrf` reduces correlations induced by the GMRF operator, and `mass_chol` (a per-pixel block-diagonal Cholesky, estimated at the MAP) targets intra-pixel degeneracies. They may be combined, but their linear transforms need not commute when multi-component blocks are present.

```python
import jax
jax.config.update("jax_enable_x64", True)   # before importing the model

from prospect.fitting import run_jax_optimize, run_jax_nuts
from prospect.fitting.jax_sampling import estimate_gn_block_diag_imm

# whiten_gmrf strengths MUST match the GMRFPrior smoothing you configured.
whiten = {'logmass': 100.0, 'logzsol': 400.0, 'logsfr_ratios': 50.0}

# Stage 1: MAP (good init + the point we linearize the metric around)
map_result, _ = run_jax_optimize(obs_list, model, sps,
                                  spatial_priors=spatial_priors)
model.set_parameters(map_result['theta_map'])

# Stage 2: deterministic Gauss-Newton per-pixel block IMM at the MAP.
# (estimate_block_diag_inverse_mass_matrix is a stochastic Hutchinson
#  alternative if you don't want the GN Jacobian cost.)
mass_chol, inv_blocks, info = estimate_gn_block_diag_imm(
    obs_list, model, sps, u_map=map_result['u_map'],
    spatial_priors=spatial_priors)

# Stage 3: NUTS with both reparameterizations. With mass_chol active the
# sampler IMM defaults to identity + step-size-only adaptation.
result, t_nuts = run_jax_nuts(
    obs_list, model, sps,
    spatial_priors=spatial_priors,
    whiten_gmrf=whiten,
    mass_chol=mass_chol,
    num_warmup=500,
    num_samples=2000,
    target_acceptance=0.80,
)
print(f"Tree-depth saturation: {100 * result['tree_depth_saturation']:.1f}%")
print(f"Divergences: {result['divergences'].sum()}")
print(f"Mean acceptance: {result['acceptance_rate'].mean():.3f}")
```

`run_jax_nuts` prints (and returns in `result['tree_depth_saturation']`) the fraction of samples that hit `max_tree_depth`. If it stays high (>~20%) after the above, the posterior still has an un-decorrelated near-degenerate direction — whiten/condition the offending parameter rather than running longer.

### ChEES adaptive HMC (alternative to NUTS)

[ChEES-HMC](https://proceedings.mlr.press/v130/hoffman21a.html) adapts dynamic-HMC step size and trajectory length across a population of parallel chains, without NUTS's tree-doubling ceiling — useful when even a well-conditioned NUTS still wants very long trajectories. It does **not** learn the mass matrix, so pass a precomputed one (`mass_chol` or `initial_inverse_mass_matrix`) and the same `whiten_gmrf`:

```python
from prospect.fitting import run_jax_chees

result, t = run_jax_chees(
    obs_list, model, sps,
    spatial_priors=spatial_priors,
    whiten_gmrf=whiten,
    mass_chol=mass_chol,
    num_chains=8,
    num_warmup=500,
    num_samples=1000,
    target_acceptance=0.65,
)
samples = result['samples']            # (num_chains, num_samples, ndim)
```

ChEES holds `num_chains` states in parallel — memory scales linearly with chain count. Drop to 4 if memory-pressured (ChEES needs >= 4 chains to estimate its criterion).

### Diagnostics

Two diagnostic tools help identify performance bottlenecks and problematic posteriors. Call these **after building the model and observations, but before (or instead of) launching the full fit**.

#### 1. Profile the forward model

Use `profile_forward_model` to find out which part of a single model evaluation is slowest (speculator neural net, PSF convolution, rebinning, etc.):

```python
from prospect.fitting import profile_forward_model

timings = profile_forward_model(model, obs_list, sps)
```

Output:
```
=== Forward Model Profile ===
  Grid: 20x20 = 400 pixels, 3 observations
  Averaged over 3 calls (after 1 warmup call)

  speculator_build_theta              0.42 ms
  speculator_nn_forward               3.81 ms
  flux_normalization                  0.15 ms
  obs0_filter_project                 1.22 ms
  obs0_psf_convolve                  12.50 ms   <-- bottleneck
  obs0_rebin                          0.08 ms
  ...
  full_forward_model                 45.30 ms
```

Each NUTS sample requires many gradient evaluations of the full forward model, so even small per-call costs add up.

#### 2. Diagnose step size and posterior issues

Use `diagnose_posterior` to inspect the log posterior and its gradient at the initial point. This is the single most useful thing to run when warmup produces a tiny step size:

```python
from prospect.fitting import diagnose_posterior

info = diagnose_posterior(model, obs_list, sps, spatial_priors=spatial_priors)
```

Output:
```
=== Posterior Diagnostics ===
  theta shape: (901,)
  ndim: 901

  Log posterior components:
    prior:          +0.0000e+00
    likelihood:     -3.4521e+05
    spatial prior:  -1.2300e+02
    TOTAL:          -3.4533e+05

  Gradient summary:
    total |grad|:   4.2310e+08
    non-finite:     0 / 901
    max |grad|:     2.1000e+06
    min |grad|>0:   3.5000e-02
    condition ~ratio: 6.0e+07  (large values -> poorly scaled)

  Per-parameter group:
    name                      n       |grad|   |grad_like|   |grad_spat|                theta range
    logmass                 400    3.200e+02    3.100e+02    1.200e+01 [+5.000e+00, +8.000e+00]
    logzsol                 400    3.200e+02    2.100e+02    1.100e+02 [-5.000e-01, -5.000e-01]
    ...

  Per-observation chi2:
    obs 0: chi2=2.34e+05, n_pix=100, reduced_chi2=2340.00
    obs 1: chi2=1.11e+05, n_pix=4, reduced_chi2=27750.00
```

**Common problems this identifies:**

| Symptom | Diagnosis | Fix |
|---------|-----------|-----|
| `prior: -inf` | Theta out of bounds | Check `init` values vs prior bounds |
| `non-finite > 0` | NaN/Inf in gradients | Check for zero uncertainties or extreme parameter values |
| `condition ~ratio > 1e6` | Poorly scaled parameters | Reparameterize (use `logmass` instead of `mass`) |
| `reduced_chi2 >> 1` at init | Model far from data | Improve initial values or check flux units |
| One parameter dominates `|grad|` | That parameter controls step size | Tighten its prior, rescale, or fix it |

#### Recommended workflow

```python
import jax
jax.config.update("jax_enable_x64", True)   # before importing the model

from prospect.fitting import (run_jax_nuts, run_jax_optimize,
                              profile_forward_model, diagnose_posterior)
from prospect.fitting.jax_sampling import estimate_gn_block_diag_imm

# Step 1: Check how long one forward model call takes
timings = profile_forward_model(model, obs_list, sps)

# Step 2: Check posterior health at the starting point
info = diagnose_posterior(model, obs_list, sps, spatial_priors=spatial_priors)

# Step 3: MAP, then a per-pixel block IMM at the MAP
map_result, _ = run_jax_optimize(obs_list, model, sps,
                                 spatial_priors=spatial_priors)
model.set_parameters(map_result['theta_map'])
mass_chol, _, _ = estimate_gn_block_diag_imm(
    obs_list, model, sps, u_map=map_result['u_map'],
    spatial_priors=spatial_priors)

# Step 4: NUTS with whitening + block IMM (see the recipe section above)
result, t_prod = run_jax_nuts(
    obs_list, model, sps,
    spatial_priors=spatial_priors,
    whiten_gmrf={'logmass': 100.0, 'logzsol': 400.0, 'logsfr_ratios': 50.0},
    mass_chol=mass_chol,
    num_warmup=500,
    num_samples=2000,
)
# Watch result['tree_depth_saturation']; if it stays high, an un-decorrelated
# near-degenerate direction remains — reparameterize rather than run longer.
```

The two-stage warmup workflow (`warmup_only=True` then `warmup_result=...`) is also available — see the [Quick Start example](#quick-start).

## Dependencies

All Prospector dependencies, plus:
- `speculator` (included in this repository) -- pre-trained emulator weights
- `scikit-image` (Sersic initialization)
- `astro-sedpy` (imported as `sedpy`, for filter transmission curves)
- `scipy`

The JAX backend is **required** for 2D fitting (the numpy backend was removed):
- `jax` >= 0.4.30 (installs a compatible CPU `jaxlib`; use JAX's accelerator-specific installation instructions for GPU/TPU)
- `blackjax` >= 1.2

Run in double precision for sampling: `jax.config.update("jax_enable_x64", True)`.

From the repository root, install with: `pip install -e "./prospector2D[jax]"`.
TensorFlow is needed only to train speculator models and is available through
the separate `training` extra.

## Repository Structure

```
prospector2D/
  prospect/
    models/
      jax_scene_model.py    # JaxSceneModel - 2D forward model (JAX)
      spatial_priors.py     # GMRFPrior, RadialAGNPrior, SpatialPriorSet, whitening
      pixel_grid.py         # PixelGrid - model spatial grid
      initialization.py     # Sersic fitting and logmass initialization
      sedmodel.py           # SpecModel - existing 1D model
      parameters.py         # ProspectorParams base class
      priors.py             # Prior distributions
    observation/
      image_observation.py  # ImageObservation - 2D image data
      observation.py        # Existing 1D observation classes
    sources/
      jax_speculator_basis.py # JaxSpeculatorBasis - neural emulator (JAX)
      galaxy_basis.py       # FSPS-based sources (1D)
    fitting/
      fitting.py            # lnprobfn, fit_model (jax_hmc -> run_jax_nuts; emcee/dynesty for 1D)
      jax_sampling.py       # run_jax_nuts, run_jax_optimize, IMM estimators
      jax_chees.py          # run_jax_chees - adaptive HMC (multi-chain)
    likelihood/             # Unchanged - NoiseModel, chi-squared

speculator/                 # Neural network emulator package
  speculator/
    speculator.py           # Speculator, Photulator classes
  trained_models/
    prospector_alpha/       # Pre-trained models (UV, optical, IR)
```

## Future Work

- **Hierarchical smoothing**: sample GMRF smoothing strengths as hyperparameters, letting the data determine optimal regularization per parameter
- **Gaussian process spatial priors**: GP-based priors as an alternative to GMRF for non-stationary smoothing
- **IFU support**: extend to spectroscopic data cubes (e.g., MaNGA, SAMI, GIRMOS)
- **Parametric morphology**: Sersic or multi-component spatial models to reduce the number of free parameters

## References

- Johnson, B. D., Leja, J., Conroy, C., & Speagle, J. S. (2021). Stellar Population Inference with Prospector. *ApJS*, 254, 22. [arXiv:2012.01426](https://arxiv.org/abs/2012.01426)
- Alsing, J., Wandelt, B., & Feeney, S. (2020). Speculator: Fast spectral energy distribution emulation. *ApJS*, 249, 5. [arXiv:1911.11778](https://arxiv.org/abs/1911.11778)
