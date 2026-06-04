# Prospector 2D

Spatially-resolved SED fitting: fit all pixels of multi-wavelength galaxy images simultaneously, recovering maps of stellar population properties.

## What This Project Does

Extends the [Prospector](https://github.com/bd-j/prospector) framework to 2D. Instead of fitting one SED per galaxy, it fits an SED at every pixel on a model grid, then for each photometric band: projects through the filter, convolves with that filter's PSF, and resamples to the observation's pixel scale. This handles multi-resolution data natively (e.g., HST at 0.1"/pix + Spitzer at 0.6"/pix) without degrading any image.

## Architecture

Built as a layer on top of existing Prospector, reusing its prior system, parameter handling (`ProspectorParams`), noise model, and the 1D `SpecModel`. The 2D forward model and fitting are **JAX-only**:

- **JAX** (`JaxSceneModel` + `JaxSpeculatorBasis`): forward model is `jit`/`grad` compatible; sampling is BlackJAX NUTS via `run_jax_nuts`.

The old numpy 2D backend (`SceneModel` + numpy `SpeculatorBasis`, for emcee/dynesty) was **removed** — it duplicated the forward model, only worked on small grids, and was never used in practice. emcee/dynesty remain available for upstream 1D Prospector models, just not for the 2D scene model.

### Precision (important for NUTS)

The JAX path runs in **float32 by default** (fast on GPU). float32 starves the NUTS leapfrog and U-turn checks of precision: trajectories saturate `max_tree_depth` (the "never U-turns" symptom) and chains crawl instead of mixing. For real fits, enable double precision at the top of your script **before importing the model**:

```python
import jax; jax.config.update("jax_enable_x64", True)
```

All dtype-sensitive arrays go through `_float_dtype()` (in `jax_scene_model.py`, `jax_speculator_basis.py`, `spatial_priors.py`, `jax_sampling.py`), which returns float64 when x64 is enabled and float32 otherwise. `run_jax_nuts` reports tree-depth saturation; if it's high, enable x64 and add whitening + `mass_chol`.

### Forward Model Pipeline (per likelihood call)

1. Evaluate SED at every model pixel via speculator (neural emulator, batched)
2. For each filter/observation:
   a. Project pixel spectra through filter transmission → model flux image
   b. Convolve with PSF on the fine model grid
   c. Resample to observation pixel scale (flux-conserving `resize`)
3. Compare to observed images via chi-squared likelihood

### Key Modules

The package root is `prospector2D/prospect/` (note the doubled name).

```
prospector2D/prospect/
  models/
    jax_scene_model.py      # JaxSceneModel (JAX forward model, jit/grad; build_log_posterior_fn)
    pixel_grid.py           # PixelGrid (model spatial grid definition)
    spatial_priors.py       # GMRFPrior, RadialAGNPrior, SpatialPriorSet, whitening helpers (JAX)
    initialization.py       # Sersic fitting and logmass initialization from images
    parameters.py           # ProspectorParams base class (theta <-> params, priors)
    sedmodel.py             # SpecModel (original 1D model)
    priors.py               # Prior distributions
  observation/
    image_observation.py    # ImageObservation (2D image data, one per filter)
    observation.py          # Base Observation, Photometry, Spectrum, Lines (1D)
  sources/
    jax_speculator_basis.py # JaxSpeculatorBasis (neural SED emulator, JAX)
    galaxy_basis.py         # FSPS-based sources (original 1D)
  likelihood/
    likelihood.py           # compute_lnlike, compute_chi (thin wrappers on noise model)
    noise_model.py          # NoiseModel, NoiseModelCov, NoiseModelKDE
  fitting/
    fitting.py              # lnprobfn, fit_model (dispatch; jax_hmc -> run_jax_nuts)
    jax_sampling.py         # run_jax_nuts, MAP optimize, IMM estimators (diag/block/GN)
    jax_chees.py            # ChEES adaptive HMC (alternative to NUTS window adaptation)
```

### Parameter System

Parameters split into **shared** (global, e.g., redshift) and **spatial** (per-pixel, e.g., logmass, dust). `JaxSceneModel.__init__` expands spatial params to `n_pix * N` and replicates priors. The theta vector is: `[shared_params..., spatial_params...]`.

**`logmass` vs `mass`**: The model accepts `logmass` (log10 Msun) as a spatial parameter. When present, the forward model uses it directly (`logmass * ln10` instead of `log(10**logmass)`), producing exact gradients and equalizing parameter scales. Use `initialize_logmass_from_image()` to set spatially varying initial values from a reference-band Sersic fit.

For a 10x10 grid, typical ndim ~900. JAX+NUTS is recommended for grids >= 10x10.

### Reparameterizations for HMC (optional)

`JaxSceneModel.build_log_posterior_fn` accepts two opt-in reparameterizations that reshape the posterior geometry seen by NUTS (the posterior itself is unchanged; samples are still returned in physical units):

- **`whiten_gmrf={name: lam, ...}`**: 2D-DCT-based non-centered reparameterization for spatial parameters with a GMRF prior. Diagonalizes the Neumann Laplacian of the GMRF, absorbing the prior's spatial correlation structure into a change of variables. Supports `n_per_pixel >= 1` (multi-component params like `logsfr_ratios` are whitened per component, broadcasting the DCT over the component axis). Decorrelation is exact for unbounded bijections; for bounded bijections it's approximate (warning emitted; change of variables remains exact, posterior unbiased). Helpers: `gmrf_dct_eigenvalues`, `gmrf_whiten_inverse`, `gmrf_whiten_forward` in `spatial_priors.py`.
- **`mass_chol`**: per-pixel block-diagonal stretch `u = L^{-T} w` on the spatial parameter axis. Captures intra-pixel parameter correlations (mass-age-dust degeneracies). Estimate via `estimate_block_diag_inverse_mass_matrix` in `jax_sampling.py` (Hutchinson with structured Rademacher: `E[(Hv)_i v_i^T] = H_ii`, then per-pixel Cholesky). When `mass_chol` is supplied without an explicit IMM, `run_jax_nuts` defaults to identity IMM with step-size-only adaptation.

Both transforms commute (act on perpendicular axes of the spatial-param array: spatial vs parameter) and may be combined. See `docs/algorithm/reparameterization.rst` for the algorithmic discussion.

### GMRF smoothing strength (`lambda`)

`GMRFPrior` penalizes neighbour differences with **precision** `lambda`: `ln p = -0.5 * lambda * Σ (x_i − x_j)²`. A single adjacent-pixel difference therefore has scale `≈ 1/sqrt(lambda)` *in the parameter's own units*. Pick `lambda` from the pixel-to-pixel smoothness you want, **not** from a "default ~1":

- `lambda = 1 / σ_smooth²` where `σ_smooth` is the acceptable RMS step between neighbours.
- For dex-valued params (`logmass`, `logzsol`, `logsfr_ratios`) wanting ~0.05–0.1 dex steps → `lambda ≈ 100–400`.
- `lambda ≈ 1` means neighbours may differ by ~1 dex — essentially **no** smoothing. This is why values of ~100 are needed for visibly smooth maps; the old "~1" guidance was wrong.

Use `spatial_priors.lambda_from_pixel_sigma(sigma)` to convert. When `whiten_gmrf` is used, its `lam` per parameter **must match** the `GMRFPrior` smoothing for that parameter.

## Conventions

- **Mask convention in `ImageObservation`**: User passes `True` = bad pixel. Stored internally as inverted (`True` = good) for consistency with the rest of Prospector (noise model indexes with `obs.mask`).
- **Flux units**: maggies throughout. `ImageObservation` accepts an optional `zeropoint` to convert from counts.
- **PSF**: Provided on observation pixel scale (optionally supersampled). Rescaled to model grid internally by `ImageObservation.__init__`.
- **Resampling**: `jax.image.resize` (bilinear, not integer block-sum) with flux conservation via `n_in / n_out` scaling.
- **Speculator input**: Parameters are transformed from Prospector conventions to speculator's native space (see `DEFAULT_PARAM_MAP` in `jax_speculator_basis.py`).

## Testing

```bash
cd prospector2D && python -m pytest tests/
```

Many tests don't require JAX (they exercise upstream 1D Prospector). 2D/JAX-specific tests `pytest.importorskip` JAX/blackjax/speculator and are skipped if those are unavailable.

## Dependencies

Core: numpy, scipy, sedpy, speculator (bundled), scikit-image (used by `ImageObservation` PSF rescaling and `initialization`)
JAX backend (required for 2D fitting): jax, jaxlib, blackjax >= 1.0
