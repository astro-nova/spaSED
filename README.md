# Prospector 2D

Spatially-resolved spectral energy distribution (SED) fitting.

Prospector 2D extends the [Prospector](https://github.com/bd-j/prospector) SED fitting framework (Johnson et al., 2021) to fit all pixels in a multi-wavelength image simultaneously, recovering spatially-resolved maps of stellar population properties (stellar mass, star formation history, dust, metallicity, AGN) across a galaxy.

For step-by-step set-ups of common cases, see [EXAMPLES.md](EXAMPLES.md). For the details of the per-pixel spectral model (components, unit conventions, validation against FSPS), see [MODULAR_SPECTRAL_MODEL.md](MODULAR_SPECTRAL_MODEL.md).

## Motivation

Multi-wavelength surveys now cover the full UV-to-IR spectrum (GALEX, SDSS, Pan-STARRS, UNIONS, WISE, Rubin LSST), and high-resolution imaging makes spatially-resolved analysis possible. But current pixel-by-pixel SED fitting tools treat each pixel independently, which:

1. **Requires degrading all images to the worst resolution** -- losing information from well-resolved bands
2. **Ignores spatial information** -- adjacent pixels cannot inform each other, leading to noisy or unphysical maps

Prospector 2D addresses both by fitting a single forward model of the galaxy: a model image is generated at fine resolution, convolved with each filter's PSF, and compared to each observation at its native pixel scale.

## How It Works

```
For each likelihood evaluation:

1. Evaluate a spectrum at every pixel of a fine model grid with the per-pixel
   spectral model: emulated stellar templates plus nebular, dust and AGN modules
2. For each filter:
   a. Project the pixel spectra (continuum and emission lines) through the filter
   b. Convolve the model image with the filter's PSF
   c. Resample to the observation's pixel grid, conserving flux
3. Compare to the observed images through a chi-squared likelihood
4. Sample the posterior with NUTS (BlackJAX), using gradients from JAX
```

A single fit therefore handles multi-resolution data (e.g. HST at 0.1"/pix alongside Spitzer at 0.6"/pix) without degrading any image.

## Architecture

Prospector 2D is built as a layer on top of Prospector: it reuses Prospector's parameter and prior system, while the forward model and log-posterior are written in JAX so that the whole posterior is differentiable. That is what makes gradient-based sampling of thousands of parameters practical.

### Main components

| Module | Class / function | Purpose |
|--------|-------|---------|
| `prospect.models.pixel_grid` | `PixelGrid` | The model's spatial grid (size, pixel scale) |
| `prospect.observation.image_observation` | `ImageObservation` | One image (flux, uncertainty, mask, PSF, filter) per band |
| `prospect.spectral` | `SpectralModel` and its components | The per-pixel spectrum: stellar emulator, nebular emission, dust, AGN |
| `prospect.models.jax_scene_model` | `JaxSceneModel` | Parameters → model images, and the log-posterior |
| `prospect.models.initialization` | `initialize_logmass_from_image`, `fit_sersic_2d` | Starting `logmass` maps from a reference image |
| `prospect.models.spatial_priors` | `GMRFPrior`, `RadialAGNPrior`, `SpatialPriorSet` | Priors that couple neighbouring pixels |
| `prospect.fitting.jax_sampling` | `run_jax_nuts` | BlackJAX NUTS sampling |
| `prospect.fitting.diagnostics` | `profile_forward_model`, `diagnose_posterior` | Timing and posterior checks before a long run |

`SceneModel` is a numpy version of the same forward model. The tests use it as a reference, but it is too slow for fitting realistic grids on a CPU, so this README only describes the JAX path.

### Design notes

- **Shared and spatial parameters.** Every parameter is either shared (one value for the galaxy, e.g. redshift) or spatial (one value per model pixel, e.g. stellar mass). The parameter vector is `[shared..., spatial...]`, with each spatial parameter stored pixel by pixel.
- **All pixels at once.** The spectral model evaluates every pixel in one batched pass through the emulator and the modules.
- **A modular spectrum.** The emulator provides only the dust-free stellar spectrum; dust attenuation and emission, nebular lines and AGN emission are separate modules that share parameters and physical quantities (for example, the nebular lines follow the emulator's recent SFR). See [The spectral model](#the-spectral-model).
- **Mass in log space.** `logmass` (log10 M⊙ formed per pixel) enters the model directly, which keeps gradients well scaled.
- **Priors act as bounds.** In the JAX posterior, each parameter's Prospector prior contributes only its bounds, as a soft barrier. See [Priors](#priors).

## Quick Start

A minimal fit of optical to near-IR images. [EXAMPLES.md](EXAMPLES.md) walks through this in more detail and covers mid-IR data, AGN, and working with the results.

```python
import numpy as np
from prospect.models import JaxSceneModel, PixelGrid, priors, initialize_logmass_from_image
from prospect.models.spatial_priors import GMRFPrior
from prospect.observation import ImageObservation
from prospect.spectral import SpectralModel, SpeculatorContinuum, NebularLines, DustAttenuation
from prospect.fitting import run_jax_nuts

# 1. The model grid: 40 x 40 pixels of 0.05", a 2" x 2" field
grid = PixelGrid(n_x=40, n_y=40, pixel_scale=0.05)

# 2. One ImageObservation per band, each a cutout of the same 2" x 2" field
obs_list = [
    ImageObservation(
        flux=f160w_image, uncertainty=f160w_unc,
        mask=f160w_bad,                 # True = bad pixel
        filter_name="wfc3_ir_f160w",    # a sedpy filter name, or a sedpy Filter
        psf=f160w_psf,                  # on the observation's pixel scale
        pixel_scale=0.1, model_pixel_scale=grid.pixel_scale,
        zeropoint=25.95),               # images in counts; leave out if already in maggies
    # ... one per band
]
[obs.rectify() for obs in obs_list]

# 3. The per-pixel spectral model
sm = SpectralModel(
    [SpeculatorContinuum("speculator/trained_models/prospector_alpha",
                         intrinsic=True, max_resolution=500),
     NebularLines(), DustAttenuation("kc13")],
    param_ties={"gas_logz": "logzsol"})

# 4. Which parameters vary per pixel, which are fitted, and where they start
zred = 1.0
_, logmass_init, _ = initialize_logmass_from_image(obs_list[0], grid, band="i", zred=zred)
T = lambda lo, hi: priors.TopHat(mini=lo, maxi=hi)
shared, spatial = sm.scene_configs(
    spatial=["logmass", "logzsol", "logsfr_ratios", "dust2"],
    free={"logmass": T(4, 12), "logzsol": T(-1.98, 0.19),
          "logsfr_ratios": T(-5, 5), "dust2": T(0, 4)},
    init={"logmass": logmass_init, "zred": zred, "logzsol": -0.5, "dust2": 0.3})
model = JaxSceneModel(shared, spatial, grid)

# 5. Smoothness priors, then warmup and sampling
spatial_priors = [GMRFPrior(smoothing={"logmass": 25, "logzsol": 100, "logsfr_ratios": 10})]
warmup, _ = run_jax_nuts(obs_list, model, sm, spatial_priors=spatial_priors,
                         num_warmup=500, warmup_only=True)
result, _ = run_jax_nuts(obs_list, model, sm, spatial_priors=spatial_priors,
                         num_samples=1000, warmup_result=warmup)

# 6. Posterior maps
idx = model.theta_index
logmass = result["samples"][:, idx["logmass"]].reshape(-1, grid.n_y, grid.n_x)
print(np.median(logmass, axis=0))
```

### Initializing mass from a reference image

`initialize_logmass_from_image` fits a 2D Sersic profile to a reference image, converts its total flux to a total mass with a mass-to-light ratio, and spreads that mass over the model grid following the Sersic profile. It returns `(logmass_map, logmass_flat, sersic_params)`; `logmass_flat` is ready to use as the `init` of `logmass`. The `band` argument names the *rest-frame* band the image traces, which selects a default M/L (Chabrier IMF, from Bell et al. 2003): `u` (2.0), `g` (1.8), `r` (1.5), `i` (1.2), `z` (1.0), `J` (0.8), `H` (0.6), `K` (0.5). Pass `ml_ratio=` directly for other bands, or if you have a better estimate from rest-frame colours. The image must be in maggies (give the `ImageObservation` a `zeropoint` if it is in counts).

### Extracting parameter maps

`result["samples"]` has shape `(n_samples, ndim)`, and `model.theta_index` gives the slice of each parameter. A spatial parameter reshapes to `(n_samples, n_y, n_x)`, or `(n_samples, n_y, n_x, N)` when it has `N` values per pixel, such as `logsfr_ratios`. `model.get_pixel_map(name)` returns the map of the model's *current* parameters, e.g. after `model.set_parameters(np.median(result["samples"], axis=0))`. [EXAMPLES.md](EXAMPLES.md) shows how to turn samples into SFR maps and model images.

## The Spectral Model

The spectrum at each model pixel comes from a `SpectralModel` (`prospect.spectral`), built from components:

- **The stellar emulator**, `SpeculatorContinuum`: the [speculator](https://arxiv.org/abs/1911.11778) networks (Alsing et al., 2020) trained on the Prospector-α model, covering 1000 Å to 30 µm in three stitched sub-networks. The networks are read from their pickles without TensorFlow, and the forward pass runs in JAX. With `intrinsic=True` (recommended) they provide only the dust-free stars, split into stars younger and older than 10 Myr so that birth-cloud dust can be applied to the young ones, as in FSPS.
- **Nebular emission**, `NebularLines` (and `NebularContinuum` for emulators without it): FSPS/Cloudy line luminosities per unit SFR, scaled by the emulator's SFR over the last 20 Myr.
- **Dust**, `DustAttenuation` (birth cloud plus diffuse dust, KC13, Calzetti and other curves) and `DustEmission` (Draine & Li 2007 templates with energy balance).
- **AGN**, `AGNTorus` (Nenkova et al. 2008 clumpy torus), `AGNDisk` and `AGNLines`.
- **IGM absorption**, `IGMAbsorption` (Madau 1995).

The stock networks were trained on FSPS spectra that include dust attenuation, dust emission, the AGN torus and the nebular *continuum*, but not nebular emission lines. `SpeculatorContinuum(model_dir)` without `intrinsic` uses the network as trained (dust, dust emission and torus included), in which case `NebularLines` and `DustAttenuation` only add the attenuated lines. A legacy `JaxSpeculatorBasis` passed as `sps` is still accepted and behaves like that set-up without the lines.

`print(sm.describe())` shows how the components are linked and lists every parameter with its default. [MODULAR_SPECTRAL_MODEL.md](MODULAR_SPECTRAL_MODEL.md) covers the design, the unit conventions and their verification against python-fsps, the validation of each module, and how to add new components.

## Model Parameters

These are all the parameters the spectral modules in `prospect.spectral` can take. A parameter is only fitted if you give it a prior (`free=` in `scene_configs`, or `isfree=True` in a hand-written config); everything else stays fixed at its default, so a longer list here does not mean more free parameters. `print(sm.describe())` lists the parameters of the model you actually built, with the defaults it will use.

The *range* column means one of three things:

- **training**: the range the stock `prospector_alpha` emulator was trained on. Outside it the network extrapolates, so treat these as hard limits for the prior. They are read from the networks' input normalisation (midpoint ± 3σ of each input), and they match the Prospector-α priors. The exception is `logzsol`, which was drawn from a mass–metallicity prior: its normalisation is centred at −0.37 with σ = 0.36, so most of its training spectra lie near there, and the range given is the Prospector-α bound.
- **grid**: the range of a shipped data table. Interpolation is clamped at the edges, so the model stops changing (and the gradient is zero) outside it.
- **prior**: a reasonable prior when neither of the above applies.

Since the JAX posterior uses only the bounds of each prior (see [Priors](#priors)), every range below translates into a `TopHat`. In the suggestion column, *spatial* means one value per pixel, *shared* means one value for the whole galaxy, and *fixed* means leave it at its default.

### Stars (`SpeculatorContinuum`)

| Parameter | Units | Default | Range | Suggestion |
|---|---|---|---|---|
| `logmass` (or `mass`) | log10 M⊙ formed | required | no limit (a pure scale factor) | free, spatial. Initialise with `initialize_logmass_from_image` |
| `logzsol` | log10 Z*/Z⊙ | required | training −1.98 to 0.19 | free, spatial; smooth it with the GMRF prior |
| `logsfr_ratios` (6 values) | log10 SFR_j/SFR_j+1, youngest first | 0 (constant SFH) | training −5 to 5 | free, spatial, with GMRF smoothing; narrow the bounds (e.g. −3 to 3) if the SFH wanders |
| `gas_logz` | log10 Zgas/Z⊙ | 0 | training −2 to 0.5; nebular grid −1.98 to 0.2 | tie to `logzsol` (see [Tying parameters](#tying-parameters)) |
| `gas_logu` | log10 U | −2 | nebular grid −4 to −1 | fixed. Used by the young/old split and by the nebular modules |
| `zred` | | 0 | training 0.5 to 2.5 | fixed, shared (always shared). See the note below |

In the recommended `intrinsic=True` mode the network's dust and torus inputs are pinned (`dust2 = 0`, torus at its floor), and the parameters below come from the other modules. Without `intrinsic`, the stock network reads `dust2`, `dust_index`, `dust_ratio`, `fagn` and `agn_tau` itself, and then their training ranges are hard limits: `dust2` 0 to 4, `dust_index` −1 to 0.4, `dust_ratio` 0 to 2, `fagn` 1e-5 to 3, `agn_tau` 5 to 150.

A note on `zred`: in these networks redshift only sets the SFH age bins (the age of the universe), and the training normalisation puts the training set at 0.5 < z < 2.5. An earlier comparison with FSPS at z = 0.05 looked fine, but below z = 0.5 the oldest bin reaches ages the network never saw, so low-redshift fits deserve a check. `JaxSceneModel` computes the continuum filter matrix at the initial `zred`, so keep `zred` fixed.

### Dust attenuation (`DustAttenuation`)

| Parameter | Units | Default | Range | Suggestion |
|---|---|---|---|---|
| `dust2` | τ_V, diffuse dust | 0 | prior 0 to 4 | free, spatial; little or no smoothing (dust is patchy). Start it above 0 |
| `dust_index` | slope of the KC13 / power-law curve | 0 | prior −1 to 0.4 | free and shared, or fixed at 0 |
| `dust_ratio` | τ_birth / τ_diffuse (`birth="ratio"`) | 1 | prior 0 to 2 | fixed at 1, or free and shared |
| `dust1` | τ_V of the birth cloud (only with `birth="dust1"`) | 0 | prior 0 to 4 | use instead of `dust_ratio` |
| `dust1_index` | birth-cloud power-law slope | −1 (FSPS) | | fixed |
| `dust4`, `dust4_index` | extra AGN-disk reddening | 0, −0.8 | | fixed, unless you use `AGNDisk` |

### Nebular emission (`NebularLines`, `NebularContinuum`)

| Parameter | Units | Default | Range | Suggestion |
|---|---|---|---|---|
| `gas_logz` | log10 Zgas/Z⊙ | 0 | grid −1.98 to 0.2 | tie to `logzsol` |
| `gas_logu` | log10 U | −2 | grid −4 to −1 | fixed, unless you have strong-line images |

The line luminosities also follow the stellar `logzsol` (through the ionising photon rate) and the SFR in the last 20 Myr from the stellar SFH, so they add no free parameters of their own.

### Dust emission (`DustEmission`)

| Parameter | Units | Default | Range | Suggestion |
|---|---|---|---|---|
| `duste_umin` | minimum radiation field (DL07) | 1 | grid 0.1 to 25 | fixed |
| `duste_qpah` | PAH mass fraction, % | 4 | grid 0.47 to 4.58 | fixed |
| `duste_gamma` | fraction of dust heated by the power-law U component | 1e-3 | 0 to 1 (clipped) | fixed |

The total IR luminosity is set by energy balance (whatever the dust absorbs), so these three only change the *shape* of the spectrum redward of about 1 µm. They leave UV to near-IR photometry untouched. Fix them at the Prospector defaults unless you have at least two bands in the rest-frame mid/far-IR (for example WISE W3 and W4 or MIPS 24 µm); even then, fit them as shared parameters, with `duste_qpah` the first to free, since the PAH features fall in W3.

### AGN (`AGNTorus`, `AGNDisk`, `AGNLines`)

| Parameter | Module | Units | Default | Range | Suggestion |
|---|---|---|---|---|---|
| `fagn` | `AGNTorus("fagn")` | L_torus / L_bol of the stars | 1e-5 (off) | prior 1e-5 to 3 | free, spatial, with `RadialAGNPrior`; or fixed at 1e-5 for no AGN |
| `log_ltorus` | `AGNTorus("absolute")` | log10 L⊙ | 0 | | alternative to `fagn` |
| `agn_tau` | `AGNTorus` | torus optical depth | 20 | grid 5 to 150 | fixed, or free and shared with mid-IR data |
| `fagn_bbb` | `AGNDisk("galaxy_5500")` | L_AGN / L_galaxy at 5500 Å | 0 | prior 0 to a few | free, spatial, with `RadialAGNPrior`, if a nuclear point source is expected |
| `log_fagn_bbb` | `AGNDisk("galaxy_5500", amplitude="log")` | log10 of the above | −5 | | log alternative to `fagn_bbb` |
| `log_lagn_5500` | `AGNDisk("absolute")` | log10 λL_λ(5500 Å) / L⊙ | −10 (off) | | the default normalisation of `AGNDisk` |
| `agn_alpha_nu` | `AGNDisk(template="powerlaw")` | L_ν ∝ ν^α | −0.44 | | fixed |
| `log_lhbeta_agn` | `AGNLines("absolute")` | log10 L(Hβ) / L⊙ | 0 (negligible) | | |
| `agn_elum` | `AGNLines("mass")` | L⊙(Hβ) per M⊙ formed | 0 | | Prospector's normalisation |
| `log_hbeta_to_l5500` | `AGNLines("disk")` | log10 L(Hβ) / λL_λ(5500) | −2.5 | | ties the lines to the disk |

### Other

| Parameter | Module | Default | Suggestion |
|---|---|---|---|
| `igm_factor` | `IGMAbsorption` | 1 | fixed |
| `log_sfr_young` (any name you choose) | `param_quantity("sfr_young", ...)` | | only if you want the nebular SFR decoupled from the stellar SFH |

### A typical set of free parameters

For optical to near-IR imaging, a sensible starting point is `logmass`, `logzsol`, `logsfr_ratios` and `dust2` free per pixel, `dust_index` free and shared or fixed, `gas_logz` tied to `logzsol`, and everything else fixed. That is 9 parameters per pixel. Add `fagn` per pixel (with the radial AGN prior) if a nucleus is expected, and the `duste_*` parameters only with mid/far-IR coverage. The [Quick Start](#quick-start) uses this set, and [EXAMPLES.md](EXAMPLES.md) shows the variations.

### Tying parameters

A parameter can follow another one instead of being set. The common case is the gas-phase metallicity, which broadband images barely constrain:

```python
sm = SpectralModel([...], param_ties={"gas_logz": "logzsol"})                        # equal, pixel by pixel
sm = SpectralModel([...], param_ties={"gas_logz": lambda p, xp: p["logzsol"] - 0.2})  # any function
```

A tied parameter stops being a parameter of the model. It disappears from `scene_configs`, `describe()` lists it under "Tied parameters", every module that reads it (here the emulator, the young/old split and the nebular lines) sees the tied value, and putting it in a config raises an error. Prospector's own `depends_on` config entry is not supported by `JaxSceneModel`, which refuses it, because its compiled forward model would silently ignore it.

## Priors

### Parameter priors

Priors are given in the usual Prospector form (`priors.TopHat(mini=..., maxi=...)` and so on), but the JAX log-posterior uses only their **bounds**. Each bounded side adds a soft log-barrier, `-softplus(-k (θ - bound))` with `k = barrier_k` (default 200), which is close to zero inside the bounds and falls steeply outside them. So every prior behaves like a `TopHat` with slightly soft edges, whatever its shape:

- `TopHat` / `Uniform` work as expected, and are the ones to use.
- `Normal` and `StudentT` have no bounds, so they add nothing at all; a parameter with such a prior is unconstrained.
- `LogUniform(mini, maxi)` becomes flat in the linear parameter between `mini` and `maxi`.
- `ClippedNormal` keeps only its clipping range.

The barrier is felt within about `1/k` of an edge, so start parameters a little inside their bounds (for example `dust2` at 0.3 rather than 0).

### Spatial priors

Spatial priors couple the pixels and are the main regularisation of a fit. Pass them to `run_jax_nuts` as a list or a `SpatialPriorSet`.

| Prior | Class | Description |
|-------|-------|-------------|
| GMRF | `GMRFPrior(smoothing={name: λ})` | Penalises differences between 4-connected neighbouring pixels: `ln p = -λ/2 Σ (x_i - x_j)²`. For a parameter with several values per pixel (`logsfr_ratios`) each component is smoothed with the same λ. |
| Radial AGN | `RadialAGNPrior(r_scale, param_names)` | Penalises a parameter away from the grid centre: `ln p = -½ Σ (r_i / r_scale)² x_i²`, with `r_i` in model pixels. Default `param_names=["fagn", "agn_tau"]`; only spatial parameters are affected. |

A convenient way to choose λ is through the neighbour-to-neighbour scatter you expect: the GMRF makes the difference between adjacent pixels roughly Gaussian with σ = 1/√λ, so λ = 100 allows about 0.1 (in the parameter's own units) from one pixel to the next. Finer model grids have more similar neighbours and call for larger λ. Some starting points for a grid that samples the PSF:

| Parameter | Neighbour scatter | λ | Rationale |
|-----------|-----------|---|-----------|
| `logmass` | 0.1–0.2 dex | 25–100 | Smooth mass distributions, but allow structure |
| `logzsol` | 0.05–0.1 dex | 100–400 | Metallicity gradients are generally smooth |
| `logsfr_ratios` | 0.2–0.3 | 10–25 | Spatially coherent, but localised star formation is possible |
| `dust2` | | 0–10 | Dust is patchy and irregular |

The radial AGN prior is a Gaussian on the parameter's value whose width shrinks as `r_scale / r` with radius, so it suits linear amplitudes where 0 means "no AGN", such as `fagn` or `fagn_bbb`, and not log quantities. Leave `agn_tau` shared or fixed, or pass `param_names` explicitly.

## Multi-Resolution Images

The model grid should be finer than every observation, ideally about half the FWHM of the sharpest PSF, and it defines the field being fitted. Each `ImageObservation` must be a cutout of **the same field**, centred the same way: `n_x × model_pixel_scale` of the grid should equal `n_x × pixel_scale` of every image (and likewise in y). For each band, the model image is convolved with that band's PSF on the fine grid, then resampled to the image's own shape with bilinear interpolation, scaled by `n_in / n_out` so that total flux is conserved. The pixel scales therefore don't have to be integer multiples of each other.

```
Model grid:     0.05"/pix, 40 x 40  (2" x 2")
                    |  PSF convolution per band, then resampling
                    v
HST F160W:      0.10"/pix, 20 x 20
HST F814W:      0.05"/pix, 40 x 40
Spitzer IRAC:   0.60"/pix,  3 x 3   (a 1.8" cutout would not match; pad to 2" or adjust the grid)
```

PSFs are given on the observation's pixel scale, or supersampled by `psf_supersampling`. `ImageObservation` rescales each PSF to the model grid and normalises it to unit sum. Masks follow the convention `True` = bad pixel, and `obs.rectify()` additionally masks non-finite pixels and pixels with non-positive uncertainty. Fluxes are in maggies; give a `zeropoint` to convert images in counts.

## Parameter Space

For a 10x10 grid with a typical parameter set:

| Parameter | Type | Count |
|-----------|------|-------|
| `logmass` | spatial | 100 |
| `logzsol` | spatial | 100 |
| `logsfr_ratios` | spatial | 600 |
| `dust2` | spatial | 100 |
| `dust_index` | shared | 1 |
| **Total** | | **901** |

This is a high-dimensional problem, which is why the fitting is done with gradient-based sampling (NUTS) and spatial priors. The count grows with the number of model pixels, so the grid should be no finer than the data need.

## Sampling with NUTS

`run_jax_nuts(observations, model, sps, spatial_priors=None, ...)` builds the log-posterior with `model.build_log_posterior_fn`, then runs BlackJAX NUTS. Warmup uses window adaptation (step size and a diagonal inverse mass matrix); production sampling then keeps both fixed. The chain starts from `model.theta`, i.e. the `init` values, so good starting maps (especially `logmass`) shorten the warmup considerably.

A run is usually split in two, so the warmup can be inspected before committing to production:

```python
warmup, t_warm = run_jax_nuts(obs_list, model, sm, spatial_priors=spatial_priors,
                              num_warmup=500, warmup_only=True, target_acceptance=0.8)
print(f"Tuned step size: {float(warmup['step_size']):.3e}")

result, t_prod = run_jax_nuts(obs_list, model, sm, spatial_priors=spatial_priors,
                              num_samples=2000, warmup_result=warmup)
print(f"Divergences: {result['divergences'].sum()}")
print(f"Mean acceptance: {result['acceptance_rate'].mean():.3f}")
```

Other arguments are `initial_step_size` (0.01), `max_tree_depth` (10), `barrier_k` (200) and `rng_seed`. The result holds `samples` `(num_samples, ndim)`, `log_posterior`, `step_size`, `inverse_mass_matrix`, `acceptance_rate`, `num_steps` and `divergences`. The forward model runs in float32, JAX's default.

### Diagnostics

Two tools help find performance bottlenecks and problems with the posterior. Run them after building the model and observations, before a long fit.

`profile_forward_model(model, obs_list, sm)` times each stage of one model evaluation:

```
=== Forward Model Profile ===
  Grid: 40x40 = 1600 pixels, 8 observations
  Averaged over 3 calls (after 1 warmup call)

  spectral_model_evaluate (jit)     ...
  flux_normalization                ...
  filter_project_all                ...
  obs0_psf_convolve                 ...
  obs0_rebin                        ...
  ...
  full_forward_model                ...
```

Each NUTS sample needs many gradient evaluations of the full model, so even small per-call costs add up. The spectral model is usually cheapest with `max_resolution=500` on the emulator (see [MODULAR_SPECTRAL_MODEL.md](MODULAR_SPECTRAL_MODEL.md#speed)).

`diagnose_posterior(model, obs_list, sm, spatial_priors=spatial_priors)` evaluates the log-posterior and its gradient at the starting point (or at `theta=`), and prints the prior, likelihood and spatial-prior terms, gradient norms per parameter, and the χ² of each image:

```
=== Posterior Diagnostics ===
  Log posterior components:
    prior:          -0.0000e+00
    likelihood:     -3.4521e+05
    spatial prior:  -1.2300e+02
  Gradient summary:
    non-finite:     0 / 901
    condition ~ratio: 6.0e+07  (large values -> poorly scaled)
  Per-parameter group:  ...
  Per-observation chi2: ...
```

| Symptom | Diagnosis | Fix |
|---------|-----------|-----|
| large negative `prior` | Parameters at or outside their bounds | Move `init` values inside the prior bounds |
| `non-finite > 0` | NaN/Inf in gradients | Check for zero uncertainties or extreme parameter values |
| `condition ~ratio > 1e6` | Poorly scaled parameters | Use `logmass`, narrow very wide bounds, fix unconstrained parameters |
| `reduced_chi2 >> 1` at init | Model far from data | Improve initial values, check flux units and zeropoints |
| One parameter dominates `\|grad\|` | That parameter sets the step size | Tighten its bounds, rescale it, or fix it |

## Installation and Dependencies

From the `prospector2D/` directory: `pip install -e ".[jax]"`. The JAX path needs:

- `numpy`, `scipy`, `astropy`, `scikit-image`
- `astro-sedpy` for the filter curves (the package called `sedpy` on PyPI is a different one)
- `jax`, `jaxlib` and `blackjax` >= 1.0 (the `jax` extra pins jax 0.4.30 and blackjax 1.2)

The stock emulator networks live in `speculator/trained_models/prospector_alpha/` and are read without TensorFlow. `pyproject.toml` still lists `tensorflow` as a dependency; only the legacy numpy `SpeculatorBasis` (and its Photulator option) needs it. The spectral data tables ship with the package in `prospect/spectral/data/`; rebuilding them (for another IMF or isochrone set) needs python-fsps and `$SPS_HOME`, through `scripts/build_spectral_tables.py`.

## Testing

```bash
cd prospector2D && python -m pytest tests/
```

`tests/test_spectral_model.py` covers the spectral model and the scene models and needs neither FSPS nor the emulator; the JAX tests are skipped if JAX is missing. `tests/test_spectral_fsps.py` compares the modules with python-fsps and is skipped without it; set `SPECULATOR_MODEL_DIR` to include the emulator checks. The original Prospector tests need `$SPS_HOME`.

## Repository Structure

```
prospector2D/
  prospect/
    models/
      jax_scene_model.py    # JaxSceneModel - forward model and log-posterior (JAX)
      scene_model.py        # SceneModel - numpy reference implementation
      pixel_grid.py         # PixelGrid - model spatial grid
      spatial_priors.py     # GMRFPrior, RadialAGNPrior, SpatialPriorSet
      initialization.py     # Sersic fitting and logmass initialization
      parameters.py         # ProspectorParams base class
      priors.py             # Prior distributions
    observation/
      image_observation.py  # ImageObservation - one image per band
    spectral/               # per-pixel spectral model (numpy and JAX, one code path)
      base.py               # SpectralModel, components, links, ties, scene_configs
      speculator.py         # SpeculatorContinuum (stock networks, intrinsic mode)
      young.py              # YoungStars (< 10 Myr stars, FSPS table)
      nebular.py            # NebularLines, NebularContinuum
      attenuation.py        # DustAttenuation
      dust_emission.py      # DustEmission (DL07, energy balance)
      agn.py                # AGNTorus, AGNDisk, AGNLines
      igm.py, sfh.py, cosmology.py
      data/                 # shipped tables (nebular, young stars, DL07, torus)
    sources/
      jax_speculator_basis.py # legacy emulator wrapper (still accepted as sps)
    fitting/
      jax_sampling.py       # run_jax_nuts - BlackJAX NUTS sampler
      diagnostics.py        # profile_forward_model, diagnose_posterior
    likelihood/             # NoiseModel (numpy path)
  scripts/
    build_spectral_tables.py
  tests/

speculator/
  trained_models/
    prospector_alpha/       # Pre-trained networks (UV, optical, IR)

EXAMPLES.md                 # worked examples of model set-ups
MODULAR_SPECTRAL_MODEL.md   # the spectral model in detail
```

## Future Work

- **Prior densities in the JAX posterior**: evaluate the full prior (e.g. the Student-t SFH prior of Prospector-α), not only its bounds
- **Hierarchical smoothing**: sample GMRF smoothing strengths as hyperparameters, letting the data determine the regularisation per parameter
- **Gaussian process spatial priors**: GP-based priors as an alternative to GMRF for non-stationary smoothing
- **Free redshift in JAX**: recompute the continuum filter matrix inside the trace
- **IFU support**: extend to spectroscopic data cubes (e.g., MaNGA, SAMI, GIRMOS)
- **Parametric morphology**: Sersic or multi-component spatial models to reduce the number of free parameters

## References

- Johnson, B. D., Leja, J., Conroy, C., & Speagle, J. S. (2021). Stellar Population Inference with Prospector. *ApJS*, 254, 22. [arXiv:2012.01426](https://arxiv.org/abs/2012.01426)
- Alsing, J., Peiris, H., Leja, J., et al. (2020). SPECULATOR: Emulating Stellar Population Synthesis for Fast and Accurate Galaxy Spectra and Photometry. *ApJS*, 249, 5. [arXiv:1911.11778](https://arxiv.org/abs/1911.11778)
- Leja, J., Johnson, B. D., Conroy, C., van Dokkum, P. G., & Byler, N. (2017). Deriving Physical Properties from Broadband Photometry with Prospector. *ApJ*, 837, 170.
- Leja, J., Carnall, A. C., Johnson, B. D., Conroy, C., & Speagle, J. S. (2019). How to Measure Galaxy Star Formation Histories. II. Nonparametric Models. *ApJ*, 876, 3.
- Kriek, M., & Conroy, C. (2013). The Dust Attenuation Law in Distant Galaxies. *ApJL*, 775, L16.
- Draine, B. T., & Li, A. (2007). Infrared Emission from Interstellar Dust. IV. *ApJ*, 657, 810.
- Nenkova, M., Sirocky, M. M., Nikutta, R., Ivezić, Ž., & Elitzur, M. (2008). AGN Dusty Tori. II. *ApJ*, 685, 160.
