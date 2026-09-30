# spaSED

Spatially-resolved spectral energy distribution (SED) fitting.

spaSED extends the [Prospector](https://github.com/bd-j/prospector) SED fitting framework (Johnson et al., 2021) to fit all pixels in a multi-wavelength image simultaneously, recovering spatially-resolved maps of stellar population properties (stellar mass, star formation history, dust, metallicity, AGN) across a galaxy.

For step-by-step set-ups of common cases, see [EXAMPLES.md](EXAMPLES.md). The per-pixel spectral model (components, unit conventions, validation against FSPS) is described in [MODULAR_SPECTRAL_MODEL.md](MODULAR_SPECTRAL_MODEL.md), and everything is covered in the Sphinx documentation under [docs/](docs/index.rst), which has three parts: a step-by-step [user's tutorial](docs/tutorial/index.rst), a [technical review](docs/review/index.rst) of how each part works, and an [API summary](docs/api/index.rst).

## Motivation

Multi-wavelength surveys now cover the full UV-to-IR spectrum (GALEX, SDSS, Pan-STARRS, UNIONS, WISE, Rubin LSST), and high-resolution imaging makes spatially-resolved analysis possible. But current pixel-by-pixel SED fitting tools treat each pixel independently, which:

1. **Requires degrading all images to the worst resolution** -- losing information from well-resolved bands
2. **Ignores spatial information** -- adjacent pixels cannot inform each other, leading to noisy or unphysical maps

spaSED addresses both by fitting a single forward model of the galaxy: a model image is generated at fine resolution, convolved with each filter's PSF, and compared to each observation at its native pixel scale.

## How It Works

```
For each likelihood evaluation:

1. Evaluate a spectrum at every pixel of a fine model grid with the per-pixel
   spectral model: emulated stellar templates plus nebular, dust and AGN modules
2. For each filter:
   a. Project the pixel spectra (continuum and emission lines) through the filter
   b. Convolve the model image with the filter's PSF
   c. Integrate over the observation's pixels (exact, flux-conserving area overlap)
3. Compare to the observed images through a chi-squared likelihood
4. Find the MAP, estimate a per-pixel mass matrix there, and sample the
   posterior with NUTS (BlackJAX), using gradients from JAX
```

A single fit therefore handles multi-resolution data (e.g. HST at 0.1"/pix alongside Spitzer at 0.6"/pix) without degrading any image.

## Architecture

spaSED is built as a layer on top of Prospector: it reuses Prospector's parameter handling, prior distributions (now in their own `prospect.priors` package, next to the spatial priors) and noise model, while the forward model and log-posterior are written in JAX so that the whole posterior is differentiable. The stellar spectrum comes either from the speculator emulator of Prospector-α or from exact FSPS tables with any star formation history. That is what makes gradient-based optimisation and sampling of thousands of parameters practical. The 2D model is JAX-only; the old numpy scene model was removed.

### Main components

| Module | Class / function | Purpose |
|--------|-------|---------|
| `prospect.models.pixel_grid` | `PixelGrid` | The model's spatial grid (size, pixel scale, centre) |
| `prospect.observation.image_observation` | `ImageObservation` | One image (flux, uncertainty, mask, PSF, filter) per band |
| `prospect.spectral` | `SpectralModel` and its components | The per-pixel spectrum: stars (emulator or FSPS tables with a chosen SFH), nebular emission, dust, AGN |
| `prospect.spectral.data`, `.builders`, `.presets` | `load_table`, `resolve_*`, `prospector_alpha` | The `$SPASED_DATA` table index and its builders; named model configurations |
| `prospect.models.jax_scene_model` | `JaxSceneModel` | Parameters → model images, the log-posterior, SED extraction |
| `prospect.models.initialization` | `initialize_logmass_from_image`, `fit_sersic_2d` | Starting `logmass` maps from a reference image |
| `prospect.priors` | `TopHat`, `Normal`, ...; `SpatialPrior`, `GMRFPrior`, `RadialAGNPrior`, `SpatialPriorSet` | All priors: the per-parameter distributions and the spatial priors (one module each: `gmrf_prior`, `agn_prior`), GMRF whitening |
| `prospect.priors.parameter_prior` | `build_parameter_log_prior` | JAX log-densities of the parameter priors |
| `prospect.models.image_geometry` | overlap matrices, `resample_flux`, `resample_psf` | Exact pixel geometry for resampling images and PSFs |
| `prospect.fitting.jax_sampling` | `run_jax_optimize`, `estimate_gn_block_diag_imm_fast`, `run_jax_nuts`, ... | MAP, mass-matrix estimation and NUTS |
| `prospect.fitting.diagnostics` | `profile_forward_model`, `diagnose_posterior` | Timing and posterior checks before a long run |

### Design notes

- **Shared and spatial parameters.** Every parameter is either shared (one value for the galaxy, e.g. redshift) or spatial (one value per model pixel, e.g. stellar mass). The parameter vector is `[shared..., spatial...]`, with each spatial parameter stored pixel by pixel.
- **All pixels at once.** The spectral model evaluates every pixel in one batched pass through the emulator and the modules.
- **A modular spectrum.** The stellar component (the emulator, or FSPS tables) provides only the dust-free stellar spectrum; dust attenuation and emission, nebular lines and AGN emission are separate modules that share parameters and physical quantities (for example, the nebular lines follow the stars' recent SFR). See [The spectral model](#the-spectral-model).
- **Mass in log space.** `logmass` (log10 M⊙ formed per pixel) enters the model directly, which keeps gradients well scaled.
- **Unconstrained sampling.** The sampler and optimiser work in an unconstrained space: bounded parameters go through smooth bijections, and the full prior densities are evaluated in JAX (see [Priors](#priors)).
- **float32 by default.** The fit runs in single precision, which is what fits on a GPU; the log-posterior is centred on a reference point to keep float32 arithmetic accurate (see [Precision](#precision)).

## Quick Start

A fit of optical to near-IR images: MAP, a per-pixel mass matrix at the MAP, then NUTS. [EXAMPLES.md](EXAMPLES.md) walks through this in more detail and covers mid-IR data, AGN, and working with the results.

```python
import numpy as np
from prospect import priors
from prospect.models import JaxSceneModel, PixelGrid, initialize_logmass_from_image
from prospect.priors import GMRFPrior
from prospect.observation import ImageObservation
from prospect.spectral import SpectralModel, SpeculatorContinuum, NebularLines, DustAttenuation
from prospect.fitting import run_jax_optimize, run_jax_nuts
from prospect.fitting.jax_sampling import estimate_gn_block_diag_imm_fast

# 1. The model grid: 40 x 40 pixels of 0.05", a 2" x 2" field
grid = PixelGrid(n_x=40, n_y=40, pixel_scale=0.05)

# 2. One ImageObservation per band, each covering the same 2" x 2" field
obs_list = [
    ImageObservation(
        flux=f160w_image, uncertainty=f160w_unc,
        mask=f160w_bad,                 # True = bad pixel
        filter_name="wfc3_ir_f160w",    # a sedpy filter name, or a sedpy Filter
        psf=f160w_psf,                  # on the observation's pixel scale
        pixel_scale=0.1, model_pixel_scale=grid.pixel_scale,
        zeropoint=25.95,                # images in counts; leave out if already in maggies
        error_floor=0.02),              # 2% systematic floor (emulator accuracy)
    # ... one per band
]

# 3. The per-pixel spectral model (or exact FSPS stars: SSPStars(basis="bins", zred=zred);
#    or the whole Prospector-alpha set-up: presets.prospector_alpha(zred))
sm = SpectralModel(
    [SpeculatorContinuum("/path/to/speculator/trained_models/prospector_alpha",
                         intrinsic=True, max_resolution=500),
     NebularLines(), DustAttenuation("kc13")],
    param_ties={"gas_logz": "logzsol"})

# 4. Which parameters vary per pixel, which are fitted, their priors and starting values
zred = 1.0
_, logmass_init, _ = initialize_logmass_from_image(obs_list[0], grid, band="i", zred=zred)
T = lambda lo, hi: priors.TopHat(mini=lo, maxi=hi)
shared, spatial = sm.scene_configs(
    spatial=["logmass", "logzsol", "logsfr_ratios", "dust2"],
    free={"logmass": T(4, 12), "logzsol": T(-1.98, 0.19),
          "logsfr_ratios": T(-5, 5), "dust2": T(0, 4)},
    init={"logmass": logmass_init, "zred": zred, "logzsol": -0.5, "dust2": 0.3})
model = JaxSceneModel(shared, spatial, grid)

# 5. Smoothness priors (lambda = (s / step)^2, s = the prior's 68% half-width)
spatial_priors = [GMRFPrior(smoothing={"logmass": 750, "logzsol": 200, "logsfr_ratios": 600})]

# 6. MAP, then a per-pixel Gauss-Newton mass matrix at the MAP
map_result, _ = run_jax_optimize(obs_list, model, sm, spatial_priors=spatial_priors)
model.set_parameters(map_result["theta_map"])
mass_chol, _, _ = estimate_gn_block_diag_imm_fast(
    obs_list, model, sm, u_map=map_result["u_map"], spatial_priors=spatial_priors)

# 7. NUTS, preconditioned with the block mass matrix
result, _ = run_jax_nuts(obs_list, model, sm, spatial_priors=spatial_priors,
                         mass_chol=mass_chol, num_warmup=500, num_samples=1000)

# 8. Posterior maps
idx = model.theta_index
logmass = result["samples"][:, idx["logmass"]].reshape(-1, grid.n_y, grid.n_x)
print(np.median(logmass, axis=0))
```

### Initializing mass from a reference image

`initialize_logmass_from_image` fits a 2D Sersic profile to a reference image, converts its total flux to a total mass with a mass-to-light ratio, and spreads that mass over the model grid following the Sersic profile. It returns `(logmass_map, logmass_flat, sersic_params)`; `logmass_flat` is ready to use as the `init` of `logmass`. The `band` argument names the *rest-frame* band the image traces, which selects a default M/L (Chabrier IMF, from Bell et al. 2003): `u` (2.0), `g` (1.8), `r` (1.5), `i` (1.2), `z` (1.0), `J` (0.8), `H` (0.6), `K` (0.5). Pass `ml_ratio=` directly for other bands, or if you have a better estimate from rest-frame colours. The image must be in maggies (give the `ImageObservation` a `zeropoint` if it is in counts).

### Extracting parameter maps

`result["samples"]` has shape `(n_samples, ndim)` in physical units, and `model.theta_index` gives the slice of each parameter. A spatial parameter reshapes to `(n_samples, n_y, n_x)`, or `(n_samples, n_y, n_x, N)` when it has `N` values per pixel, such as `logsfr_ratios`. `model.get_pixel_map(name)` returns the map of the model's *current* parameters, e.g. after `model.set_parameters(np.median(result["samples"], axis=0))`. [EXAMPLES.md](EXAMPLES.md) shows how to turn samples into SFR maps, model images and SEDs.

## The Spectral Model

The spectrum at each model pixel comes from a `SpectralModel` (`prospect.spectral`), built from components:

- **The stellar emulator**, `SpeculatorContinuum`: the [speculator](https://arxiv.org/abs/1911.11778) networks (Alsing et al., 2020) trained on the Prospector-α model, covering 1000 Å to 30 µm in three stitched sub-networks. The networks are read from their pickles without TensorFlow, and the forward pass runs in JAX. With `intrinsic=True` (recommended) they provide only the dust-free stars, split into stars younger and older than 10 Myr so that birth-cloud dust can be applied to the young ones, as in FSPS.
- **Exact FSPS stars**, `SSPStars`: a weighted sum of precomputed FSPS spectra, with no emulator error and a star formation history of your choice: continuity or Dirichlet bins (reproducing Prospector's `FastStepBasis` exactly), `BinnedSFH` in any age bins, or delayed-τ, exponential, constant, burst, double-power-law and log-normal SFHs. The tables live in `$SPASED_DATA` (default `~/.spased`), each with a readable `.json` record of how it was built and an entry in `index.json`; components find them by their build parameters and build missing ones when python-fsps is available (`scripts/build_spased_data.py` builds them explicitly).
- **Presets**, `presets.prospector_alpha(zred)`: the spectral model and scene configuration of Prospector-α, on either stellar source.
- **Nebular emission**, `NebularLines` (and `NebularContinuum` for stellar components without it): FSPS/Cloudy line luminosities per unit SFR, scaled by the stars' SFR over the last 20 Myr.
- **Dust**, `DustAttenuation` (birth cloud plus diffuse dust; KC13, Calzetti, Salim+18/Noll+09 with a free UV bump, CCM89, F99, G03 SMC/LMC; partly unobscured screens; the absorbed energy split into birth-cloud, diffuse and AGN parts) and dust emission with energy balance: `DustEmission` (Draine & Li 2007), `Casey12`, `ModifiedBlackbody`, `TwoComponentDust` (MAGPHYS-like warm + cold) or any template grid.
- **AGN**, `AGNDisk` (Temple+21, power law or broken power law), `AGNLines` (narrow), `AGNBroadLines` (Vanden Berk+01, with a common width, obscured with the disk), `AGNBalmerContinuum`, `AGNFeII`, and a torus (`AGNTorus`, Nenkova et al. 2008, or `AGNTorusTable`, e.g. SKIRTOR) normalised to the stars or to the disk.
- **IGM absorption**, `IGMAbsorption` (Madau 1995).

The stock networks were trained on FSPS spectra that include dust attenuation, dust emission, the AGN torus and the nebular *continuum*, but not nebular emission lines. `SpeculatorContinuum(model_dir)` without `intrinsic` uses the network as trained (dust, dust emission and torus included), in which case `NebularLines` and `DustAttenuation` only add the attenuated lines. A legacy `JaxSpeculatorBasis` passed as `sps` still works, through the original emulator-only path (no emission lines).

`print(sm.describe())` shows how the components are linked and lists every parameter with its default. [MODULAR_SPECTRAL_MODEL.md](MODULAR_SPECTRAL_MODEL.md) covers the design, the unit conventions and their verification against python-fsps, the validation of each module, and how to add new components.

## Model Parameters

These are all the parameters the spectral modules in `prospect.spectral` can take. A parameter is only fitted if you give it a prior (`free=` in `scene_configs`, or `isfree=True` in a hand-written config); everything else stays fixed at its default, so a longer list here does not mean more free parameters. `print(sm.describe())` lists the parameters of the model you actually built, with the defaults it will use.

The *range* column means one of three things:

- **training**: the range the stock `prospector_alpha` emulator was trained on. Outside it the network extrapolates, so keep the prior inside it. These ranges are read from the networks' input normalisation (midpoint ± 3σ of each input), and they match the Prospector-α priors. The exception is `logzsol`, which was drawn from a mass–metallicity prior: its normalisation is centred at −0.37 with σ = 0.36, so most of its training spectra lie near there, and the range given is the Prospector-α bound.
- **grid**: the range of a shipped data table. Interpolation is clamped at the edges, so the model stops changing (and the gradient is zero) outside it.
- **prior**: a reasonable prior when neither of the above applies.

In the suggestion column, *spatial* means one value per pixel, *shared* means one value for the whole galaxy, and *fixed* means leave it at its default.

### Stars (`SpeculatorContinuum`)

| Parameter | Units | Default | Range | Suggestion |
|---|---|---|---|---|
| `logmass` (or `mass`) | log10 M⊙ formed | required | no limit (a pure scale factor) | free, spatial. Initialise with `initialize_logmass_from_image` |
| `logzsol` | log10 Z*/Z⊙ | required | training −1.98 to 0.19 | free, spatial; smooth it with the GMRF prior |
| `logsfr_ratios` (6 values) | log10 SFR_j/SFR_j+1, youngest first | 0 (constant SFH) | training −5 to 5 | free, spatial, with GMRF smoothing and a bounded prior, `TopHat(-5, 5)` (the training range) |
| `gas_logz` | log10 Zgas/Z⊙ | 0 | training −2 to 0.5; nebular grid −1.98 to 0.2 | tie to `logzsol` (see [Tying parameters](#tying-parameters)) |
| `gas_logu` | log10 U | −2 | nebular grid −4 to −1 | fixed. Used by the young/old split and by the nebular modules |
| `zred` | | 0 | training 0.5 to 2.5 | fixed, shared (always shared). See the note below |

In the recommended `intrinsic=True` mode the network's dust and torus inputs are pinned (`dust2 = 0`, torus at its floor), and the parameters below come from the other modules. Without `intrinsic`, the stock network reads `dust2`, `dust_index`, `dust_ratio`, `fagn` and `agn_tau` itself, and then their training ranges are hard limits: `dust2` 0 to 4, `dust_index` −1 to 0.4, `dust_ratio` 0 to 2, `fagn` 1e-5 to 3, `agn_tau` 5 to 150.

A note on `zred`: in these networks redshift only sets the SFH age bins (the age of the universe), and the training normalisation puts the training set at 0.5 < z < 2.5. An earlier comparison with FSPS at z = 0.05 looked fine, but below z = 0.5 the oldest bin reaches ages the network never saw, so low-redshift fits deserve a check. `zred` can be free: the filter weights are then recomputed inside the model as it moves.

### Stars from FSPS tables (`SSPStars`)

The same `logmass`, `logzsol` and `zred`, with `logzsol` limited by the FSPS metallicity grid (about −2.5 to +0.5 for MIST) instead of a training range, plus the parameters of the chosen SFH: `logsfr_ratios` (`ContinuityBins`, `BinnedSFH`), `z_fraction` (`DirichletBins`), `tage` and `tau` in Gyr (exponential, delayed-τ; `tage` alone for constant), `burst_logage`, `dpl_tau`/`dpl_alpha`/`dpl_beta`, `lognorm_t0`/`lognorm_tau`. With `basis="bins"` the redshift must be fixed at the table's value; with `basis="ssp"` it can be free.

### Dust attenuation (`DustAttenuation`)

| Parameter | Units | Default | Range | Suggestion |
|---|---|---|---|---|
| `dust2` | τ_V, diffuse dust | 0 | prior 0 to 4 | free, spatial; little or no smoothing (dust is patchy). Start it above 0 |
| `dust_index` | slope of the KC13 / power-law curve | 0 | prior −1 to 0.4 | free and shared, or fixed at 0 |
| `dust_ratio` | τ_birth / τ_diffuse (`birth="ratio"`) | 1 | prior 0 to 2; Prospector-α uses `ClippedNormal(mean=1, sigma=0.3, mini=0, maxi=2)` | fixed at 1, or free and shared |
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
| `fagn` | `AGNTorus("fagn")` | L_torus / L_bol of the stars | 1e-5 (off) | prior 0 to 3 | free, spatial, with `RadialAGNPrior`; or fixed at 1e-5 for no AGN |
| `log_ltorus` | `AGNTorus("absolute")` | log10 L⊙ | 0 | | alternative to `fagn` |
| `agn_tau` | `AGNTorus` | torus optical depth | 20 | grid 5 to 150 | fixed, or free and shared with mid-IR data |
| `fagn_bbb` | `AGNDisk("galaxy_5500")` | L_AGN / L_galaxy at 5500 Å | 0 | prior 0 to a few | free, spatial, with `RadialAGNPrior`, if a nuclear point source is expected |
| `log_fagn_bbb` | `AGNDisk("galaxy_5500", amplitude="log")` | log10 of the above | −5 | | log alternative to `fagn_bbb` |
| `log_lagn_5500` | `AGNDisk("absolute")` | log10 λL_λ(5500 Å) / L⊙ | −10 (off) | | the default normalisation of `AGNDisk` |
| `agn_alpha_nu` | `AGNDisk(template="powerlaw")` | L_ν ∝ ν^α | −0.44 | | fixed |
| `log_lhbeta_agn` | `AGNLines("absolute")` | log10 L(Hβ) / L⊙ | 0 (negligible) | | |
| `agn_elum` | `AGNLines("mass")` | L⊙(Hβ) per M⊙ formed | 0 | | Prospector's normalisation |
| `log_hbeta_to_l5500` | `AGNLines("disk")` | log10 L(Hβ) / λL_λ(5500) | −2.5 | | ties the lines to the disk |

### More dust and AGN parameters

The other attenuation curves add their shape parameters as `dust_bump` and `dust_R_V`; partly unobscured screens add a covering fraction; `Casey12` and `ModifiedBlackbody` use `dust_temp`, `dust_beta` (and `alpha_mir`); `TwoComponentDust` uses `bc_temp_warm`, `ism_temp_cold` and three fractions; the broad-line region uses `log_lhbeta_broad_to_l5500` (or the broad-to-narrow ratio `log_bl_nl`), `agn_blr_fwhm`, `log_balmer_to_l5500` and `log_lfeii_to_l5500`; the disk-normalised torus uses `agn_cf`. The full tables are in [docs/tutorial/parameter_reference.rst](docs/tutorial/parameter_reference.rst).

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

A tied parameter stops being a parameter of the model. It disappears from `scene_configs`, `describe()` lists it under "Tied parameters", every module that reads it (here the emulator, the young/old split and the nebular lines) sees the tied value, and putting it in a config raises an error. Prospector's own `depends_on` config entry is not supported by `JaxSceneModel`, which refuses it, because its compiled forward model would ignore it.

## Priors

### Parameter priors

Priors are given in the usual Prospector form (`from prospect import priors`, then `priors.TopHat(...)`), and the log-posterior evaluates their full densities in JAX. The supported classes are `Uniform`, `TopHat`, `Normal`, `StudentT`, `ClippedNormal`, `LogUniform`, `LogNormal` and `Beta`; any other prior raises an error rather than being silently treated as flat. Every free parameter needs a prior.

The optimiser and the sampler work in an unconstrained space. A parameter with two finite bounds is mapped through a sigmoid, one with a single bound through an exponential, and an unbounded one is left as it is; the Jacobian of the transform is included when sampling. Samples and the MAP are returned in physical units.

Bounded priors are the natural choice for parameters with physical or training limits (the emulator inputs, `dust2`, the table-grid parameters). For spatial parameters that are whitened (see [Fitting](#fitting)), unbounded priors such as `Normal` or `StudentT` let the whitening decorrelate the posterior exactly; with bounded priors it is approximate, and a warning says so.

### Spatial priors

Spatial priors couple the pixels and are the main regularisation of a fit. Pass them as a list or a `SpatialPriorSet`. They live in `prospect.priors`, one module per prior (`gmrf_prior.py`, `agn_prior.py`), all subclasses of `SpatialPrior`.

| Prior | Class | Description |
|-------|-------|-------------|
| GMRF | `GMRFPrior(smoothing={name: λ})` | Penalises differences between 4-connected neighbouring pixels, in units of the parameter's prior scale `s`: `ln p = -λ/2 Σ ((x_i - x_j) / s)²`. For a parameter with several values per pixel (`logsfr_ratios`) each component is smoothed with the same λ and its own `s`. |
| Radial AGN | `RadialAGNPrior(r_scale, param_names, center, off_values)` | Pulls an AGN amplitude to its "no AGN" value away from the AGN centre: `ln p = -½ Σ (r_i / r_scale)² (x_i - x_off)²`, with `r_i` in model pixels. `x_off` defaults to the lower bound of the parameter's prior; the centre defaults to the grid midpoint. Default `param_names=["fagn", "fagn_bbb", "log_fagn_bbb"]`; only spatial parameters are affected. |

λ is dimensionless: it is a precision on neighbour differences measured in units of `s`, the half-width of the parameter's prior's central 68% interval (σ for a `Normal`, 0.34 × the width of a `TopHat`; `prospect.priors.gmrf_prior_scale`). The same λ therefore means the same smoothness relative to the prior for every parameter. Each penalty term has width `s/√λ`, so λ = 100 allows steps of up to about 0.1 prior widths from one pixel to the next (under the prior alone the typical interior step is `s/√(2λ)`, since every pixel has four neighbours), and λ ≈ 1 means almost no smoothing. `prospect.priors.lambda_from_pixel_sigma(sigma, prior)` converts a step in the parameter's own units into λ, `(s/sigma)²`. Every pixel must have the same prior. Finer model grids have more similar neighbours and call for larger λ. Some starting points, for the priors in the example above (`s` = 2.73 dex for `logmass`, 0.74 dex for `logzsol`, 3.41 for `logsfr_ratios`, 1.37 for `dust2`):

| Parameter | λ | Neighbour step | Rationale |
|-----------|---|-----------|-----------|
| `logmass` | ~750 | 0.1 dex | Smooth mass distributions, but allow structure |
| `logzsol` | ~200 | 0.05 dex | Metallicity gradients are generally smooth |
| `logsfr_ratios` | ~600 | 0.14 | Spatially coherent, but localised star formation is possible |
| `dust2` | 0–20 | | Dust is patchy and irregular |

The radial AGN prior is a Gaussian on the amplitude whose width shrinks as `r_scale / r` with radius, centred on the "no AGN" value: the lower bound of the parameter's prior (0 for `fagn`/`fagn_bbb` with a `TopHat(0, ...)` prior, the floor for `log_fagn_bbb`), or `off_values={name: value}`. For the absolute disk normalisation use `param_names=["log_lagn_5500"]` with an `off_values` entry at a negligible luminosity. Leave `agn_tau` and the broad-line and torus shape parameters shared or fixed.

The AGN centre is `center=(y, x)` in model-grid pixels (0-based, pixel centres at integers). It can also name shared model parameters, `center=("agn_yc", "agn_xc")`: `agn_center_config((y, x))` builds their shared-config entries (fixed), and `agn_center_config((y, x), half_width=2)` makes them free with a `TopHat` of ±2 pixels. `image_geometry.observation_to_model_pixel((y, x), obs, grid)` converts a peak measured on an observed image. A free centre is informed only through where the fit puts the AGN light, so a peak measured on a sharp image is usually better; with a free centre the penalised parameters need `TopHat`/`Uniform` priors (the prior is then normalised per pixel, which a free centre requires).

A new spatial prior is a subclass of `SpatialPrior` with one JAX method, `log_prior(theta, theta_index, spatial_param_names, spatial_n_per_pixel, n_y, n_x, config_dict=None)`; `self.field(theta, theta_index, name, n, n_y, n_x)` returns a parameter's map. Put it in its own module `prospect/priors/<name>_prior.py` and export it from `prospect/priors/__init__.py`. The old import paths (`prospect.models.priors`, `.spatial_priors`, `.jax_priors`, `.priors_beta`) still work. See [docs/tutorial/spatial_priors.rst](docs/tutorial/spatial_priors.rst) for an example.

## Multi-Resolution Images

The model grid should sample the sharpest PSF adequately, with pixels of at most about half its FWHM. For each band, the model image is convolved with that band's PSF on the fine grid and then integrated over the observation's pixels using exact area-overlap weights, which conserve flux; for integer ratios this is a plain block sum. The pixel scales don't have to be integer multiples of each other.

```
Model grid:     0.05"/pix, 40 x 40  (2" x 2")
                    |  PSF convolution per band, then exact pixel integration
                    v
HST F160W:      0.10"/pix, 20 x 20
HST F814W:      0.05"/pix, 40 x 40
Spitzer IRAC:   0.60"/pix,  3 x 3 would cover 1.8", so it needs allow_partial_overlap=True
```

By default each image must cover exactly the model's footprint, centred on the same point, and `JaxSceneModel` checks this. `PixelGrid(center=...)` places the model footprint and `ImageObservation(spatial_offset=(dy, dx))` places an image relative to it. `allow_partial_overlap=True` permits a deliberate mismatch, such as a model halo around the data or a cropped image; there is no emission outside the model footprint. `rebin_to_pixel_scale` (in `jax_scene_model`) rebins an image and its PSF together to a new pixel scale, if you want to prepare cutouts that way.

PSFs are given on the observation's pixel scale, or supersampled by `psf_supersampling`. `ImageObservation` resamples each PSF to the model grid on a centred, odd-sized grid (so the convolution introduces no half-pixel shift) and normalises it. Masks follow the convention `True` = bad pixel, and pixels with non-finite values or non-positive uncertainty are masked automatically. Fluxes are in maggies; give a `zeropoint` to convert images in counts, and an `error_floor` (fractional, e.g. 0.02) to add a systematic floor to the uncertainties.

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

This is a high-dimensional problem, which is why the fitting relies on gradients, spatial priors and a good mass matrix. The count grows with the number of model pixels, so the grid should be no finer than the data need.

## Fitting

The recommended workflow has three stages: find the MAP, estimate a per-pixel mass matrix there, and run NUTS preconditioned with it.

1. **MAP.** `run_jax_optimize(observations, model, sps, spatial_priors=...)` runs L-BFGS on exact JAX gradients. It returns a dict with `theta_map` (physical units), `u_map` (the unconstrained optimum, which the mass-matrix estimators take), the absolute `log_posterior` and the optimiser history. It maximises the density in physical parameter space (without the transform's Jacobian). Useful options are `maxiter`, `tol` and `n_recenter`.
2. **Mass matrix.** Neighbouring parameters in one pixel (mass, age, dust, metallicity) are strongly correlated, which a diagonal mass matrix cannot capture. `estimate_gn_block_diag_imm_fast(observations, model, sps, u_map=..., spatial_priors=...)` builds a Gauss-Newton estimate of the posterior curvature for each pixel's block of parameters and returns `(mass_chol, inverse_mass_blocks, info)`, where `mass_chol` holds the per-pixel Cholesky factors. It is exact for the data term and much cheaper than the reference implementation `estimate_gn_block_diag_imm`, which is worth comparing against once on a small grid. `info["n_jittered"]` should be close to 0; a large value means many blocks are nearly singular.
3. **NUTS.** `run_jax_nuts(observations, model, sps, spatial_priors=..., mass_chol=mass_chol)` samples in coordinates stretched by `mass_chol`, with step-size adaptation during warmup (`adapt_imm_with_mass_chol=True` also adapts a diagonal mass matrix on top). Without `mass_chol` it uses ordinary window adaptation of a diagonal mass matrix. Set `model.theta` to the MAP before sampling: the sampling coordinates are centred there (`center_at_init=True`).

```python
map_result, _ = run_jax_optimize(obs_list, model, sm, spatial_priors=spatial_priors,
                                 maxiter=10000, tol=1e-4)
model.set_parameters(map_result["theta_map"])

mass_chol, _, gn_info = estimate_gn_block_diag_imm_fast(
    obs_list, model, sm, u_map=map_result["u_map"], spatial_priors=spatial_priors)

warmup, _ = run_jax_nuts(obs_list, model, sm, spatial_priors=spatial_priors,
                         mass_chol=mass_chol, initial_step_size=0.1,
                         num_warmup=500, max_tree_depth=8, warmup_only=True)
result, _ = run_jax_nuts(obs_list, model, sm, spatial_priors=spatial_priors,
                         mass_chol=mass_chol, warmup_result=warmup,
                         num_samples=2000, max_tree_depth=8)
print(f"divergences {result['divergences'].sum()}, "
      f"mean acceptance {result['acceptance_rate'].mean():.2f}")
```

Warming up and sampling in two calls lets you check the adapted step size before a long run; a single call without `warmup_only` does both. The result holds `samples` `(num_samples, ndim)` in physical units, `log_posterior` (relative to the centring point; add `result["lnp_offset"]` for absolute values), `step_size`, `inverse_mass_matrix`, `acceptance_rate`, `num_steps` and `divergences`.

### Whitening the GMRF

With strong smoothing, the GMRF couples each parameter across the whole grid. `whiten_gmrf={name: λ}` (accepted by `run_jax_nuts` and `build_log_posterior_fn`) samples those parameters in a 2D-DCT basis in which the GMRF is diagonal. The λ values must match the `GMRFPrior`. It combines with `mass_chol`; in that case estimate the mass matrix with `add_gmrf_diag=False` (the whitening already accounts for the GMRF) and keep `add_bijection_diag=True`:

```python
whiten = {"logmass": 750, "logzsol": 200, "logsfr_ratios": 600}    # same as the GMRFPrior
mass_chol, _, _ = estimate_gn_block_diag_imm_fast(
    obs_list, model, sm, u_map=map_result["u_map"], spatial_priors=spatial_priors,
    add_prior_diag=False, add_bijection_diag=True)
result, _ = run_jax_nuts(obs_list, model, sm, spatial_priors=spatial_priors,
                         mass_chol=mass_chol, whiten_gmrf=whiten, num_samples=2000)
```

These are changes of coordinates only: they affect how efficiently the sampler explores, not the posterior. `assess_inverse_mass_matrix` measures how well a given mass matrix (with or without `mass_chol` and whitening) conditions the posterior at the MAP, which is a quick way to compare choices before a long run. See [docs/review/preconditioning.rst](docs/review/preconditioning.rst) and [docs/review/sampling.rst](docs/review/sampling.rst) for the reasoning.

### Precision

The fit runs in float32, which is what fits in GPU memory for realistic grids. Three things keep float32 accurate enough for NUTS: the matrix products in the forward model use full float32 precision (not the TF32 mode of recent GPUs), the log-posterior is evaluated relative to a reference point (the MAP, via `center_at_init`), and an `error_floor` of 1–2% on the images caps the signal-to-noise of each pixel near the emulator's own accuracy. float64 is available through `jax.config.update("jax_enable_x64", True)` before importing the model, at twice the memory.

### Diagnostics

Two tools help find performance bottlenecks and problems with the posterior. Run them after building the model and observations, before a long fit.

`profile_forward_model(model, obs_list, sm)` times each stage of one model evaluation:

```
=== Forward Model Profile ===
  Grid: 40x40 = 1600 pixels, 8 observations
  Averaged over 3 calls (after 1 warmup call)

  spectral_model_evaluate (jit)       ...
  spectral_model_to_photometry (jit)  ...
  obs0_psf_convolve                   ...
  obs0_rebin                          ...
  ...
  full_forward_model                  ...
```

Each NUTS sample needs many gradient evaluations of the full model, so even small per-call costs add up. The spectral model is usually cheapest with `max_resolution=500` on the emulator (see [MODULAR_SPECTRAL_MODEL.md](MODULAR_SPECTRAL_MODEL.md#speed)).

`diagnose_posterior(model, obs_list, sm, spatial_priors=spatial_priors, theta=...)` evaluates the log-posterior and its gradient at a point (by default `model.theta`; the MAP is a good second check) and prints the prior, likelihood and spatial-prior terms, gradient norms per parameter group, and the χ² of each image:

| Symptom | Diagnosis | Fix |
|---------|-----------|-----|
| non-finite log-posterior | Parameters outside their bounds, or bad data | Move `init` values inside the prior bounds; check masks and uncertainties |
| `non-finite > 0` | NaN/Inf in gradients | Check for zero uncertainties or extreme parameter values |
| `condition ~ratio > 1e6` | Poorly scaled parameters | Use `logmass`, narrow very wide bounds, fix unconstrained parameters |
| `reduced_chi2 >> 1` at init | Model far from data | Improve initial values, check flux units and zeropoints |
| One parameter dominates `\|grad\|` | That parameter sets the step size | Tighten its prior, rescale it, or fix it |

## SEDs from a Fit

`JaxSceneModel` can extract spectra and photometry for a pixel or an aperture from any parameter vector (the MAP or a posterior sample):

- `pixel_sed(theta, observations, sps, pixel)`: the model pixel's own spectrum and synthetic photometry, before the PSF.
- `aperture_sed(theta, observations, sps, pixel, radius)`: the model and observed photometry in a circular aperture, with the model seen through each band's PSF and pixel grid, so the two are directly comparable.
- `component_sed(theta, sm, pixel, radius=None, ...)`: the spectrum split into the emitters of the `SpectralModel` `sm` (`SpeculatorContinuum`, `NebularLines`, `AGNDisk`, `DustEmission`, ...), each after dust attenuation; they sum to the total. Stellar age ranges (`age_ranges=`) are recomputed with FSPS through `age_model=ProspectorAlphaComponents()` (`prospect.sources.fsps_components`, needs python-fsps). Passing a `ProspectorAlphaComponents` instead of `sm` gives the older all-FSPS decomposition. `plot_scene_components(..., components=["AGNDisk", ...])` chooses which components are drawn.

With a `SpectralModel`, emission lines appear in these spectra drawn into the model's wavelength bins, so their synthetic photometry agrees with the fit's. The plotting helpers in `prospect.plotting.sed` show these outputs.

## Installation and Dependencies

From the repository root: `pip install -e .`. This installs everything a fit needs, at the newest versions available for your platform:

- `numpy`, `scipy`, `astropy`, `matplotlib`, `tqdm`
- `astro-sedpy` for the filter curves (imported as `sedpy`; the package called `sedpy` on PyPI is a different one)
- `jax` and `blackjax`. For a GPU, add the CUDA build of the same JAX version (`pip install "jax[cuda12]==<version>"`).

Optional extras: `fsps` (python-fsps), `test` (pytest, `dust_extinction`), `legacy` (emcee, dynesty, h5py for Prospector's 1D fitting) and `speculator` (see below). `conda_install.sh` creates a conda environment with any of them: `bash conda_install.sh [--speculator] [--gpu cuda12|cuda13] [--fsps]`.

Training new emulator networks needs the speculator package and TensorFlow 2.13, which requires `numpy` <= 1.24.3 and so fixes the JAX stack. The `speculator` extra (`bash conda_install.sh --speculator`) installs a tested set on Python 3.10: TensorFlow 2.13.1, TensorFlow Probability 0.21.0, `numpy` 1.24.3, `jax` 0.4.30, `blackjax` 1.2.5. Fitting works the same without it.

The stock emulator networks live in `trained_models/prospector_alpha/` of the [speculator](https://github.com/justinalsing/speculator) repository, cloned separately (for example to `~/software/speculator`), and are read without TensorFlow or the speculator package. The FSPS tables for `SSPStars` are built once into `$SPASED_DATA` (default `~/.spased`) on a machine with python-fsps and `$SPS_HOME` (`python scripts/build_spased_data.py ssp`, `nebular`, `bins --zred z`; `list` shows what is there); fits only read them. The spectral data tables ship with the package in `prospect/spectral/data/`; rebuilding them (for another IMF or isochrone set) needs python-fsps and `$SPS_HOME`, through `scripts/build_spectral_tables.py`. `component_sed` needs python-fsps for age ranges and the FSPS decomposition.

## Testing

```bash
python -m pytest tests/
```

`tests/test_spectral_model.py` covers the spectral model and its use in the scene model and needs neither FSPS nor the emulator, like `test_ssp.py`, `test_attenuation.py`, `test_dust_emission.py`, `test_agn_modules.py`, `test_spectral_infra.py`, `test_data_index.py` and `test_priors_package.py`; `test_ssp_fsps.py` measures the FSPS parity of the tables and needs python-fsps; the JAX tests are skipped if JAX is missing. `tests/test_spectral_fsps.py` compares the modules with python-fsps and is skipped without it; set `SPECULATOR_MODEL_DIR` to include the emulator checks. `tests/test_jax_scene_helpers.py` and `tests/test_whitening_blockimm.py` cover the geometry, whitening and block mass matrix. The original Prospector tests need `$SPS_HOME`.

## Repository Structure

```
prospect/
  models/
    jax_scene_model.py      # JaxSceneModel - forward model, log-posterior, SED extraction
    image_geometry.py       # exact overlap matrices, image and PSF resampling
    pixel_grid.py           # PixelGrid - model spatial grid
    initialization.py       # Sersic fitting and logmass initialization
    parameters.py           # ProspectorParams base class
  priors/                   # all priors
    distributions.py        # TopHat, Normal, ClippedNormal, LogUniform, StudentT, ...
    parameter_prior.py      # JAX log-density of the parameter vector
    base.py                 # SpatialPrior (interface), SpatialPriorSet
    gmrf_prior.py           # GMRFPrior, gmrf_prior_scale, lambda_from_pixel_sigma, GMRF whitening
    agn_prior.py            # RadialAGNPrior, agn_center_config
    beta.py                 # Prospector-beta population priors
  observation/
    image_observation.py    # ImageObservation - one image per band
  spectral/                 # per-pixel spectral model
    base.py                 # SpectralModel, components, links, ties, scene_configs
    speculator.py           # SpeculatorContinuum (stock networks, intrinsic mode)
    ssp.py                  # SSPStars (exact FSPS tables, any SFH)
    sfh.py                  # SFH families: ContinuityBins, DirichletBins, BinnedSFH, parametric
    young.py                # YoungStars (< 10 Myr stars, FSPS table)
    nebular.py              # NebularLines, NebularContinuum
    attenuation.py          # DustAttenuation and its curves
    dust_emission.py        # DustEmission, ModifiedBlackbody, Casey12, TwoComponentDust, NDTemplateDust
    agn.py                  # AGN disk, narrow and broad lines, Balmer/FeII, tori
    presets.py              # named configurations (prospector_alpha)
    data.py                 # $SPASED_DATA registry: tables, .json records, index.json
    builders/               # FSPS, FeII and SKIRTOR table builders
    igm.py, cosmology.py
    data/                   # shipped tables (nebular, young stars, DL07, torus)
  sources/
    jax_speculator_basis.py   # legacy emulator-only source (still accepted as sps)
    fsps_components.py      # FSPS component spectra for component_sed
  fitting/
    jax_sampling.py         # run_jax_optimize, mass-matrix estimators, run_jax_nuts
    diagnostics.py          # profile_forward_model, diagnose_posterior
    jax_chees.py            # ChEES HMC (experimental, not maintained)
  plotting/                 # SED and SFH plots
  utils/jax_dtype.py        # float32/float64 switch for the JAX path
scripts/
  build_spectral_tables.py     # the shipped tables
  build_spased_data.py         # the $SPASED_DATA tables (FSPS grids, nebular, FeII, SKIRTOR)
tests/
docs/                       # Sphinx documentation (tutorial, technical review, API summary)
doc/, demo/                 # upstream Prospector's documentation and demo
EXAMPLES.md                 # worked examples of model set-ups
MODULAR_SPECTRAL_MODEL.md   # the spectral model in detail
```

## Future Work

- **Hierarchical smoothing**: sample GMRF smoothing strengths as hyperparameters, letting the data determine the regularisation per parameter
- **Gaussian process spatial priors**: GP-based priors as an alternative to GMRF for non-stationary smoothing
- **IFU support**: extend to spectroscopic data cubes (e.g., MaNGA, SAMI, GIRMOS)
- **Parametric morphology**: Sersic or multi-component spatial priors (a `sersic_prior.py` in `prospect.priors`) to reduce the effective number of free parameters

## References

- Johnson, B. D., Leja, J., Conroy, C., & Speagle, J. S. (2021). Stellar Population Inference with Prospector. *ApJS*, 254, 22. [arXiv:2012.01426](https://arxiv.org/abs/2012.01426)
- Alsing, J., Peiris, H., Leja, J., et al. (2020). SPECULATOR: Emulating Stellar Population Synthesis for Fast and Accurate Galaxy Spectra and Photometry. *ApJS*, 249, 5. [arXiv:1911.11778](https://arxiv.org/abs/1911.11778)
- Leja, J., Johnson, B. D., Conroy, C., van Dokkum, P. G., & Byler, N. (2017). Deriving Physical Properties from Broadband Photometry with Prospector. *ApJ*, 837, 170.
- Leja, J., Carnall, A. C., Johnson, B. D., Conroy, C., & Speagle, J. S. (2019). How to Measure Galaxy Star Formation Histories. II. Nonparametric Models. *ApJ*, 876, 3.
- Kriek, M., & Conroy, C. (2013). The Dust Attenuation Law in Distant Galaxies. *ApJL*, 775, L16.
- Draine, B. T., & Li, A. (2007). Infrared Emission from Interstellar Dust. IV. *ApJ*, 657, 810.
- Conroy, C., Gunn, J. E., & White, M. (2009). The Propagation of Uncertainties in Stellar Population Synthesis Modeling. I. *ApJ*, 699, 486.
- Salim, S., Boquien, M., & Lee, J. C. (2018). Dust Attenuation Curves in the Local Universe. *ApJ*, 859, 11.
- Casey, C. M. (2012). Far-infrared spectral energy distribution fitting for galaxies near and far. *MNRAS*, 425, 3094.
- da Cunha, E., Charlot, S., & Elbaz, D. (2008). A simple model to interpret the ultraviolet, optical and infrared emission from galaxies. *MNRAS*, 388, 1595.
- Vanden Berk, D. E., et al. (2001). Composite Quasar Spectra from the Sloan Digital Sky Survey. *AJ*, 122, 549.
- Lower, S., Narayanan, D., Leja, J., et al. (2022). How Well Can We Measure Galaxy Dust Attenuation Curves? *ApJ*, 931, 14.
- Nenkova, M., Sirocky, M. M., Nikutta, R., Ivezić, Ž., & Elitzur, M. (2008). AGN Dusty Tori. II. *ApJ*, 685, 160.
