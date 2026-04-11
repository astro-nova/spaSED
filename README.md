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
5. Sample the posterior with dynesty or emcee
```

This means a single fit naturally handles multi-resolution data (e.g., HST at 0.1"/pix alongside Spitzer at 0.6"/pix) without degrading any image.

## Architecture

Prospector 2D is built as a layer on top of the existing Prospector infrastructure. The existing fitting loop, likelihood code, samplers, and prior system all work unchanged.

### New Components

| Module | Class | Purpose |
|--------|-------|---------|
| `prospect.models.pixel_grid` | `PixelGrid` | Defines the model spatial grid (size, pixel scale) |
| `prospect.observation.image_observation` | `ImageObservation` | 2D image data container (one per filter) |
| `prospect.models.scene_model` | `SceneModel` | Forward model: parameters -> model images (numpy) |
| `prospect.models.jax_scene_model` | `JaxSceneModel` | Forward model: parameters -> model images (JAX, differentiable) |
| `prospect.models.spatial_priors` | `GMRFPrior`, `RadialAGNPrior`, `SpatialPriorSet` | Spatial priors for regularization |
| `prospect.sources.speculator_basis` | `SpeculatorBasis` | Neural emulator for fast SED evaluation (numpy) |
| `prospect.sources.jax_speculator_basis` | `JaxSpeculatorBasis` | Neural emulator for fast SED evaluation (JAX, differentiable) |
| `prospect.fitting.jax_sampling` | `run_jax_nuts` | BlackJAX NUTS sampler for gradient-based posterior sampling |

### Key Design Decisions

- **SceneModel inherits ProspectorParams**, so it plugs directly into `lnprobfn`, dynesty, and emcee with zero modifications to the fitting code.

- **2D arrays + 2D boolean masks** naturally flatten to 1D via numpy advanced indexing, so the existing `NoiseModel.lnlike` works without modification.

- **Batched speculator evaluation**: all pixels are evaluated in a single matrix multiplication through the neural network. For a 20x20 grid, this takes ~1ms.

- **Parameters are split into shared (global) and spatial (per-pixel)**: e.g., redshift is shared across the galaxy, while stellar mass varies per pixel.

## Quick Start

### Numpy backend (emcee / dynesty)

Best for small grids (< 10x10 pixels) where the parameter count is manageable for ensemble or nested samplers.

```python
import numpy as np
from prospect.models import SceneModel, PixelGrid
from prospect.models import priors
from prospect.observation import ImageObservation
from prospect.sources import SpeculatorBasis
from prospect.fitting import fit_model

# 1. Define model pixel grid
grid = PixelGrid(n_x=20, n_y=20, pixel_scale=0.05)  # 0.05"/pix

# 2. Configure parameters
shared_params = {
    'zred': {
        'N': 1, 'isfree': True, 'init': 0.5,
        'prior': priors.Uniform(mini=0.0, maxi=2.0),
    },
}

spatial_params = {
    'mass': {
        'N': 1, 'isfree': True, 'init': 1e8,
        'prior': priors.LogUniform(mini=1e5, maxi=1e12),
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

# 3. Build the model
model = SceneModel(shared_params, spatial_params, grid)

# 4. Load observations (one ImageObservation per filter)
obs_list = [
    ImageObservation(
        flux=hst_f160w_image,         # (ny, nx) array in counts
        uncertainty=hst_f160w_unc,     # (ny, nx) array in counts
        mask=hst_f160w_mask,           # (ny, nx) boolean
        filter_name='wfc3_ir_f160w',
        psf=hst_psf,                   # PSF on the observation pixel scale
        pixel_scale=0.13,              # HST WFC3/IR pixel scale
        model_pixel_scale=0.05,        # model grid pixel scale
        zeropoint=25.0,                # AB magnitude zeropoint (converts counts -> maggies)
    ),
    ImageObservation(
        flux=irac_ch1_image,           # (ny, nx) array in maggies (no zeropoint needed)
        uncertainty=irac_ch1_unc,
        mask=irac_ch1_mask,
        filter_name='spitzer_irac_ch1',
        psf=irac_psf,                  # PSF on the observation pixel scale
        pixel_scale=0.6,
        model_pixel_scale=0.05,
    ),
]
[obs.rectify() for obs in obs_list]

# 5. Initialize the spectral source (neural emulator)
sps = SpeculatorBasis(
    model_dir='path/to/speculator/trained_models/prospector_alpha'
)

# 6. Fit
output = fit_model(obs_list, model, sps, optimize=True, emcee=True,
                   nwalkers=256, niter=500)
```

### JAX backend (HMC / NUTS) with spatial priors

Recommended for larger grids (>= 10x10) where gradient-based sampling is needed. Uses automatic differentiation through the full forward model for efficient exploration of high-dimensional parameter spaces.

```python
import numpy as np
from prospect.models import JaxSceneModel, PixelGrid
from prospect.models import priors
from prospect.models.spatial_priors import GMRFPrior, RadialAGNPrior, SpatialPriorSet
from prospect.observation import ImageObservation
from prospect.sources import JaxSpeculatorBasis
from prospect.fitting import run_jax_nuts

# 1. Define model pixel grid
grid = PixelGrid(n_x=20, n_y=20, pixel_scale=0.05)

# 2. Configure parameters (same format as numpy backend)
shared_params = {
    'zred': {
        'N': 1, 'isfree': True, 'init': 0.5,
        'prior': priors.Uniform(mini=0.0, maxi=2.0),
    },
}

spatial_params = {
    'mass': {
        'N': 1, 'isfree': True, 'init': 1e8,
        'prior': priors.LogUniform(mini=1e5, maxi=1e12),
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

# 3. Build the JAX model (drop-in replacement for SceneModel)
model = JaxSceneModel(shared_params, spatial_params, grid)

# 4. Load observations (identical to numpy backend)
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
gmrf = GMRFPrior(smoothing={
    'mass': 1.0,           # moderate smoothing
    'logzsol': 2.0,        # stronger smoothing for metallicity
    'logsfr_ratios': 0.5,  # light smoothing for SFH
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

### Extracting Parameter Maps

After fitting, extract 2D maps of any spatial parameter (works with both backends):

```python
mass_map = model.get_pixel_map('mass')       # (20, 20) array
dust_map = model.get_pixel_map('dust2')      # (20, 20) array
sfr_map  = model.get_pixel_map('logsfr_ratios')  # (20, 20, 6) array
```

## Speculator: Fast SED Emulation

Prospector 2D uses [speculator](https://arxiv.org/abs/1911.11778) (Alsing et al., 2020), a neural network emulator trained on the Prospector-alpha model. This replaces FSPS for SED generation, providing:

- Orders-of-magnitude speedup over FSPS
- Batched evaluation (all pixels simultaneously via matrix multiplication)
- Full UV-to-IR coverage (1000 A - 30 um) via three stitched sub-models

The emulated spectrum includes dust attenuation, nebular emission, and AGN emission. Pre-trained models are included in the `speculator/trained_models/` directory.

The `SpeculatorBasis` class also supports **Photulator** -- a direct photometry emulator that predicts magnitudes without generating a full spectrum. This requires user-trained models for specific filter sets.

## Multi-Resolution Image Handling

The model pixel grid must be finer than all observation pixel scales (recommended: half the finest PSF FWHM). Observation pixel scales must be integer multiples of the model pixel scale.

```
Model grid:     0.05"/pix  (20x20 = 400 pixels)
                    |
                    v
HST F160W:      rebin 2x  -> 0.10"/pix  (10x10)
HST F814W:      rebin 2x  -> 0.10"/pix  (10x10)
Spitzer IRAC:   rebin 12x -> 0.60"/pix  (1x1 or 2x2)
```

For each filter, the model image is first convolved with that filter's PSF, then rebinned by summing pixels. The PSF is provided on the observation pixel scale (optionally supersampled by a factor N via `psf_supersampling`) and is automatically rescaled to the model grid internally.

## Parameter Space

For a 10x10 grid with a typical parameter set:

| Parameter | Type | Count |
|-----------|------|-------|
| `zred` | shared | 1 |
| `mass` | spatial | 100 |
| `logzsol` | spatial | 100 |
| `logsfr_ratios` | spatial | 600 |
| `dust2` | spatial | 100 |
| **Total** | | **~901** |

This is a high-dimensional problem. For small grids (< 10x10), emcee and dynesty work well. For larger grids, the JAX backend with BlackJAX NUTS (see below) enables efficient gradient-based sampling via automatic differentiation.

## JAX Backend and Gradient-Based Sampling

For grids larger than ~5x5, the number of free parameters (hundreds to thousands) makes ensemble and nested samplers inefficient. Prospector 2D provides a JAX backend that enables Hamiltonian Monte Carlo (HMC) sampling with automatic differentiation.

### JAX Speculator

`JaxSpeculatorBasis` is a drop-in replacement for `SpeculatorBasis` that reimplements the speculator neural network forward pass in pure JAX. It loads the same pre-trained pickle files and produces identical output, but supports `jax.jit` and `jax.grad`. All three wavelength sub-models (UV 100--400 nm, optical 400--1100 nm, IR 1.1--30 um) are loaded and stitched.

### JAX Scene Model

`JaxSceneModel` mirrors `SceneModel` but uses JAX operations throughout: `jax.scipy.signal.fftconvolve` for PSF convolution, flux-conserving block-sum rebinning, and `jnp.dot` for filter projection. It provides `build_log_posterior_fn()` which returns a pure JAX function suitable for differentiation.

### Spatial Priors

Spatial priors regularize the high-dimensional parameter space by encoding physical expectations about how parameters vary across the galaxy:

| Prior | Class | Description |
|-------|-------|-------------|
| GMRF | `GMRFPrior` | Penalizes differences between adjacent pixels (4-connected). Configurable smoothing strength per parameter. |
| Radial AGN | `RadialAGNPrior` | Penalizes AGN parameters away from the grid center. Optional. |

**Recommended smoothing configuration:**

| Parameter | Smoothing | Rationale |
|-----------|-----------|-----------|
| `mass` (stellar mass) | Moderate | Smooth mass distributions, but allow structure |
| `logzsol` (metallicity) | Moderate--strong | Metallicity gradients are generally smooth |
| `logsfr_ratios` (SFH) | Moderate | Spatially coherent, but localized enhancements possible |
| `dust2` (dust) | Weak or none | Dust is patchy and irregular |
| `fagn`, `agn_tau` | Radial decay | AGN is a nuclear point source |

### BlackJAX NUTS Sampling

The No-U-Turn Sampler (NUTS) from BlackJAX efficiently explores the high-dimensional posterior using gradients computed via JAX autodiff. Window adaptation tunes the step size and diagonal mass matrix during warmup. See the [Quick Start (JAX backend)](#jax-backend-hmc--nuts-with-spatial-priors) for a complete worked example.

## Dependencies

All Prospector dependencies, plus:
- `speculator` (included in this repository) -- requires TensorFlow >= 2.3.0
- `scipy` (for `fftconvolve`)
- `sedpy` (for filter transmission curves)

For the JAX backend (optional):
- `jax` >= 0.4.20
- `jaxlib` >= 0.4.20
- `blackjax` >= 1.0

Install with: `pip install -e ".[jax]"`

## Repository Structure

```
prospector2D/
  prospect/
    models/
      scene_model.py        # SceneModel - 2D forward model (numpy)
      jax_scene_model.py    # JaxSceneModel - 2D forward model (JAX)
      spatial_priors.py     # GMRFPrior, RadialAGNPrior, SpatialPriorSet
      pixel_grid.py         # PixelGrid - model spatial grid
      sedmodel.py           # SpecModel - existing 1D model
      parameters.py         # ProspectorParams base class
      priors.py             # Prior distributions
    observation/
      image_observation.py  # ImageObservation - 2D image data
      observation.py        # Existing 1D observation classes
    sources/
      speculator_basis.py   # SpeculatorBasis - neural emulator (numpy)
      jax_speculator_basis.py # JaxSpeculatorBasis - neural emulator (JAX)
      galaxy_basis.py       # FSPS-based sources
    fitting/
      fitting.py            # lnprobfn, fit_model (emcee, dynesty, JAX HMC)
      jax_sampling.py       # run_jax_nuts - BlackJAX NUTS sampler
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
