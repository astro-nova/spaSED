# spaSED

Spatially-resolved spectral energy distribution (SED) fitting.

spaSED is a JAX-based framework for spatially-resolved spectral energy distribution fitting. It fits all pixels in multi-wavelength images simultaneously, recovering maps of stellar population properties (stellar mass, star formation history, dust, metallicity, AGN) across a galaxy. Originally developed from [Prospector](https://github.com/bd-j/prospector) (Johnson et al., 2021), it now combines a modular spectral model with joint image fitting, spatial priors, and gradient-based inference. It retains Prospector-derived code and conventions and supports Prospector-α model configurations.

For step-by-step set-ups of common cases, see [EXAMPLES.md](EXAMPLES.md). The per-pixel spectral model (components, unit conventions, validation against FSPS) is described in [MODULAR_SPECTRAL_MODEL.md](MODULAR_SPECTRAL_MODEL.md), and everything is covered in the Sphinx documentation under [docs/](docs/index.rst), which has three parts: a [user guide](docs/guide/index.rst) that walks through a fit, a [technical summary](docs/technical/index.rst) of how each part works, and an [API reference](docs/api/index.rst).

## Motivation

Multi-wavelength surveys now cover the full UV-to-IR spectrum (GALEX, SDSS, Pan-STARRS, UNIONS, WISE, Rubin LSST), and high-resolution imaging makes spatially-resolved analysis possible. But current pixel-by-pixel SED fitting tools treat each pixel independently, which:

1. **Requires degrading all images to the worst resolution** -- losing information from well-resolved bands
2. **Ignores spatial information** -- adjacent pixels cannot inform each other, leading to noisy or unphysical maps

spaSED addresses both by fitting a single forward model of the galaxy: a model image is generated at fine resolution, convolved with each filter's PSF, and compared to each observation at its native pixel scale.

## How It Works

```
For each likelihood evaluation:

1. Evaluate a spectrum at every pixel of a fine model grid with the per-pixel
   spectral model: FSPS stellar spectra for the pixel's star formation history
   and metallicity, plus nebular, dust and AGN modules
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

spaSED has its own scene model (`JaxSceneModel`), field-shaped parameter handling (`ParameterLayout`), image noise model (`IndependentGaussian`), and modular spectral model (`SpectralModel`). The forward model and log-posterior are written in JAX so that the whole posterior is differentiable. Prospector-derived prior distributions live in `spased.priors` alongside spaSED's spatial priors; the original 1D models, parameter handling, and noise models remain available as legacy code. Prospector itself is not an installation dependency. The stellar spectrum comes from precomputed FSPS tables with a star formation history of your choice (`SSPStars`, the default), or from the speculator emulator of Prospector-α (`SpeculatorContinuum`). Differentiability is what makes gradient-based optimisation and sampling of thousands of parameters practical. The 2D model is JAX-only; the old numpy scene model was removed.

### Main components

| Module | Class / function | Purpose |
|--------|-------|---------|
| `spased.models.pixel_grid` | `PixelGrid` | The model's spatial grid (size, pixel scale, centre) |
| `spased.observation.image_observation` | `ImageObservation` | One image (flux, uncertainty, mask, PSF, filter) per band |
| `spased.spectral` | `SpectralModel` and its components | The per-pixel spectrum: stars (FSPS tables with a chosen SFH, or the emulator), nebular emission, dust, AGN |
| `spased.spectral.data`, `.builders`, `.presets` | `load_table`, `resolve_*`, `prospector_alpha` | The `$SPASED_DATA` table index and its builders; named model configurations |
| `spased.models.jax_scene_model` | `JaxSceneModel` | Parameters → model images, the log-posterior, SED extraction |
| `spased.models.initialization` | `initialize_logmass_from_image`, `fit_sersic_2d` | Starting `logmass` maps from a reference image |
| `spased.priors` | `TopHat`, `Normal`, ...; `SpatialPrior`, `GMRFPrior`, `RadialAGNPrior`, `SpatialPriorSet` | All priors: the per-parameter distributions and the spatial priors (one module each: `gmrf_prior`, `agn_prior`), GMRF whitening |
| `spased.priors.parameter_prior` | `build_parameter_log_prior` | JAX log-densities of the parameter priors |
| `spased.models.image_geometry` | overlap matrices, `resample_flux`, `resample_psf` | Exact pixel geometry for resampling images and PSFs |
| `spased.fitting.jax_sampling` | `run_multistart_optimize`, `prepare_sampling`, `run_jax_nuts`, ... | MAP, sampler coordinates and NUTS |
| `spased.fitting.diagnostics` | `profile_forward_model`, `diagnose_posterior` | Timing and posterior checks before a long run |

### Design notes

- **Shared and spatial parameters.** Every parameter is either shared (one value for the galaxy, e.g. redshift) or spatial (one value per model pixel, e.g. stellar mass). The parameter vector is `[shared..., spatial...]`, with each spatial parameter stored pixel by pixel.
- **All pixels at once.** The spectral model evaluates every pixel in one batched pass through the stellar component and the modules.
- **A modular spectrum.** The stellar component (FSPS tables, or the emulator) provides only the dust-free stellar spectrum; dust attenuation and emission, nebular lines and AGN emission are separate modules that share parameters and physical quantities (for example, the nebular lines follow the stars' recent SFR). See [The spectral model](#the-spectral-model).
- **Mass in log space.** `logmass` (log10 M⊙ formed per pixel) enters the model directly, which keeps gradients well scaled.
- **Unconstrained sampling.** The sampler and optimiser work in an unconstrained space: bounded parameters go through smooth bijections, and the full prior densities are evaluated in JAX (see [Priors](#priors)).
- **float32 by default.** The fit runs in single precision, which is what fits on a GPU; the log-posterior is centred on a reference point to keep float32 arithmetic accurate (see [Precision](#precision)).

## Quick Start

A fit of optical to near-IR images with exact FSPS stars and a delayed-τ star formation history in every pixel: MAP, a per-pixel mass matrix at the MAP, then NUTS. [EXAMPLES.md](EXAMPLES.md) walks through this in more detail and covers mid-IR data, AGN, other star formation histories, the emulator, and working with the results.

The FSPS tables are built once, on a machine with python-fsps and `$SPS_HOME` (they are also built automatically on first use when python-fsps is importable); the fit itself only reads them:

```bash
python scripts/build_spased_data.py ssp        # every FSPS SSP, for any SFH and redshift
```

```python
import numpy as np
from spased import priors
from spased.models import JaxSceneModel, PixelGrid, initialize_logmass_from_image
from spased.priors import GMRFPrior, lambda_from_pixel_sigma
from spased.observation import ImageObservation
from spased.spectral import (SpectralModel, SSPStars, DelayedTauSFH, NebularLines,
                             NebularContinuum, DustAttenuation, age_of_universe_yr)
from spased.fitting import (run_multistart_optimize, prepare_sampling, run_jax_nuts,
                            compare_chains)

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
        error_floor=0.02),              # 2% systematic floor (calibration, SPS models)
    # ... one per band
]

# 3. The per-pixel spectral model: FSPS stars with a delayed-tau SFH (SFR ~ t exp(-t/tau)),
#    FSPS nebular lines and continuum (the tables shipped with the package), and dust
sm = SpectralModel(
    [SSPStars(basis="ssp", sfh=DelayedTauSFH(), max_resolution=500),
     NebularLines(), NebularContinuum(),
     DustAttenuation("kc13")],
    param_ties={"gas_logz": "logzsol"})

# 4. Which parameters vary per pixel, which are fitted, their priors and starting values
zred = 1.0
tuniv = age_of_universe_yr(zred) / 1e9           # Gyr; star formation cannot start earlier
_, logmass_init, _ = initialize_logmass_from_image(obs_list[0], grid, band="i", zred=zred)
T = lambda lo, hi: priors.TopHat(mini=lo, maxi=hi)
params = {       # spatial: one value per pixel; free: fitted with this prior; init: start
    "logmass": {"spatial": True, "free": True, "prior": T(4, 12), "init": logmass_init},
    "logzsol": {"spatial": True, "free": True, "prior": T(-1.98, 0.19), "init": -0.5},
    "tage":    {"spatial": True, "free": True, "prior": T(0.1, tuniv), "init": 0.5 * tuniv},
    "tau":     {"spatial": True, "free": True, "prior": T(0.1, 10), "init": 1.0},
    "dust2":   {"spatial": True, "free": True, "prior": T(0, 4), "init": 0.3},
    "zred":    {"init": zred},                  # not spatial, not free: shared and fixed
}
shared, spatial = sm.scene_configs(params)
model = JaxSceneModel(shared, spatial, grid)

# 5. Smoothness priors (lambda = (s / step)^2, s = the prior's 68% half-width)
smoothing = {"logmass": 750, "logzsol": 200,                    # 0.1 dex and 0.05 dex steps
             "tage": lambda_from_pixel_sigma(0.2, params["tage"]["prior"]),  # 0.2 Gyr steps
             "tau": lambda_from_pixel_sigma(0.5, params["tau"]["prior"])}    # 0.5 Gyr steps
spatial_priors = [GMRFPrior(smoothing=smoothing)]

# 6. MAP from several starts (inspect ms before going on)
ms = run_multistart_optimize(obs_list, model, sm, spatial_priors=spatial_priors)

# 7. Sampler coordinates: reference point, per-pixel blocks, coarse-grid correction
prep = prepare_sampling(obs_list, model, sm, ms, spatial_priors=spatial_priors)

# 8. Warmup of every chain start, then compare the warmup traces
warmups = [run_jax_nuts(obs_list, model, sm, spatial_priors=spatial_priors,
                        mass_chol=prep["mass_chol"],
                        coarse_correction=prep["coarse_correction"], warmup_only=True,
                        **{k: v for k, v in start.items() if k != "label"})[0]
           for start in prep["chain_starts"]]
cmp = compare_chains([w["trace"][-300:] for w in warmups], model)

# 9. Production for one chain per region found, then posterior maps
result, _ = run_jax_nuts(obs_list, model, sm, spatial_priors=spatial_priors,
                         warmup_result=warmups[cmp["groups"][0][0]], num_samples=2000)
idx = model.theta_index
logmass = result["samples"][:, idx["logmass"]].reshape(-1, grid.n_y, grid.n_x)
print(np.median(logmass, axis=0))
```

### Initializing mass from a reference image

`initialize_logmass_from_image` fits a 2D Sersic profile to a reference image, converts its total flux to a total mass with a mass-to-light ratio, and spreads that mass over the model grid following the Sersic profile. It returns `(logmass_map, logmass_flat, sersic_params)`; `logmass_flat` is ready to use as the `init` of `logmass`. The `band` argument names the *rest-frame* band the image traces, which selects a default M/L (Chabrier IMF, from Bell et al. 2003): `u` (2.0), `g` (1.8), `r` (1.5), `i` (1.2), `z` (1.0), `J` (0.8), `H` (0.6), `K` (0.5). Pass `ml_ratio=` directly for other bands, or if you have a better estimate from rest-frame colours. The image must be in maggies (give the `ImageObservation` a `zeropoint` if it is in counts).

### Extracting parameter maps

`result["samples"]` has shape `(n_samples, ndim)` in physical units, and `model.theta_index` gives the slice of each parameter. A spatial parameter reshapes to `(n_samples, n_y, n_x)`, or `(n_samples, n_y, n_x, N)` when it has `N` values per pixel, such as `logsfr_ratios`. `model.get_pixel_map(name)` returns the map of the model's *current* parameters, e.g. after `model.set_parameters(np.median(result["samples"], axis=0))`. [EXAMPLES.md](EXAMPLES.md) shows how to turn samples into SFR maps, model images and SEDs.

## The Spectral Model

The spectrum at each model pixel comes from a `SpectralModel` (`spased.spectral`), built from components. The stellar component is one of two:

- **Exact FSPS stars**, `SSPStars` (the default): a weighted sum of precomputed FSPS spectra for the pixel's star formation history and metallicity, with no emulator error, no training ranges, FSPS's full wavelength grid, and a star formation history of your choice. See [Stars from FSPS tables](#stars-from-fsps-tables-sspstars) below.
- **The stellar emulator**, `SpeculatorContinuum`: the speculator networks trained on the Prospector-α model, with its continuity star formation history. See [Stars from the emulator](#stars-from-the-emulator-speculatorcontinuum).

The other components work with either:

- **Nebular emission**, `NebularLines` and `NebularContinuum`: FSPS/Cloudy line and continuum luminosities per unit SFR, scaled by the stars' SFR over the last 20 Myr. `SSPStars` needs both; the emulator already contains the nebular continuum and only needs the lines.
- **Dust**, `DustAttenuation` (birth cloud plus diffuse dust; KC13, Calzetti, Salim+18/Noll+09 with a free UV bump, CCM89, F99, G03 SMC/LMC; partly unobscured screens; the absorbed energy split into birth-cloud, diffuse and AGN parts) and dust emission with energy balance: `DustEmission` (Draine & Li 2007), `Casey12`, `ModifiedBlackbody`, `TwoComponentDust` (MAGPHYS-like warm + cold) or any template grid.
- **AGN**, `AGNDisk` (Temple+21, power law or broken power law), `AGNLines` (narrow), `AGNBroadLines` (Vanden Berk+01, with a common width, obscured with the disk), `AGNBalmerContinuum`, `AGNFeII`, and a torus (`AGNTorus`, Nenkova et al. 2008, or `AGNTorusTable`, e.g. SKIRTOR) normalised to the stars or to the disk.
- **IGM absorption**, `IGMAbsorption` (Madau 1995).
- **Presets**, `presets.prospector_alpha(zred)`: the spectral model and scene configuration of Prospector-α, on FSPS tables (the default, `backend="fsps_bins"`) or on the emulator (`backend="speculator"`).

`print(sm.describe())` shows how the components are linked, which table `SSPStars` read, and every parameter with its default. [MODULAR_SPECTRAL_MODEL.md](MODULAR_SPECTRAL_MODEL.md) covers the design, the unit conventions and their verification against python-fsps, the validation of each module, and how to add new components.

### Stars from FSPS tables (`SSPStars`)

`SSPStars` computes the dust-free stellar spectrum of every pixel as a weighted sum of FSPS spectra,

```
L_nu(pixel, lambda) = M(pixel) * sum_{Z, a}  w_Z(logzsol) * f_a(SFH) * S[Z, a, lambda]
```

where `S` is a table of FSPS spectra (per solar mass formed) at each of FSPS's metallicities `Z` and ages `a`, `w_Z` are the metallicity weights, `f_a` the fraction of the mass formed in each age, and `M = 10**logmass` the total mass formed. The table is built once from python-fsps; in the fit the whole sum is one dense matrix product per channel, `(n_pix, n_Z × n_age) @ (n_Z × n_age, n_wave)`, differentiable in every parameter. Because the spectra are FSPS's own, there is no emulator error and no training range, only the edges of the FSPS grids, and the spectrum covers FSPS's full wavelength grid, from the extreme UV into the far-IR (the emulator stops at 30 µm).

```python
from spased.spectral import SSPStars, DelayedTauSFH, BinnedSFH, DirichletBins

SSPStars(basis="ssp", sfh=DelayedTauSFH(), max_resolution=500)     # the default set-up
SSPStars(basis="ssp", sfh=BinnedSFH("zred", nbins=7))              # continuity bins that follow zred
SSPStars(basis="ssp", sfh=BinnedSFH(my_agebins, bins=DirichletBins(5)))
SSPStars(basis="bins", zred=1.2)                                   # exactly Prospector's FastStepBasis
SSPStars(basis="ssp", sfh=DelayedTauSFH(), sps_kwargs={"imf_type": 2})   # Kroupa IMF instead of Chabrier
```

**Two bases.** The table holds either every FSPS single stellar population, or the spectrum of each bin of one fixed set of age bins:

| | `basis="ssp"` (recommended) | `basis="bins"` |
|---|---|---|
| Table | every FSPS SSP (for MIST, 12 metallicities × 107 ages) | FSPS's `sfh=3` spectrum of 1 M⊙ formed in each age bin, built exactly like Prospector's `FastStepBasis` |
| SFHs | any parametric SFH, and `BinnedSFH` (continuity or Dirichlet masses in any age bins) | `ContinuityBins` (default) or `DirichletBins` on the table's bins |
| Redshift | free or fixed; star formation is cut at the age of the universe at `zred` | fixed at the table's value (the bins depend on it) |
| Tables needed | one per FSPS set-up, for every SFH, redshift and prior | one per set of bins and redshift |
| Agreement with FSPS | FSPS's SSP interpolation rule, its own time integration: per-cent level (median below 1% against FSPS `sfh=3` in `test_ssp_fsps.py`) | to float32 rounding (below 1e-4 against `FastStepBasis`) |
| Columns in the product | n_Z × n_age (1284 for MIST) | n_Z × n_bins (84 for 7 bins), per channel |

`basis="bins"` is the choice when the fit must reproduce Prospector-α spectrum for spectrum (the preset uses it). Otherwise `basis="ssp"` is more flexible: one table serves every star formation history, bin set and redshift.

**Star formation histories.** The SFH is an object passed as `sfh=`; its parameters become model parameters, which, like all others, can be spatial or shared, fitted or fixed, and smoothed with the GMRF prior. All of them are normalised to the total mass formed, `logmass`.

| SFH | Parameters | Basis | SFR(t) |
|---|---|---|---|
| `DelayedTauSFH()` | `tage`, `tau` (Gyr) | `ssp` | ∝ t e^(−t/τ), t the time since star formation began, `tage` ago (FSPS `sfh=4` without the extra burst, constant or truncation terms) |
| `ExponentialSFH()` | `tage`, `tau` (Gyr) | `ssp` | ∝ e^(−t/τ), started `tage` ago |
| `ConstantSFH()` | `tage` (Gyr) | `ssp` | constant since `tage` ago |
| `BurstSFH()` | `burst_logage` (log10 yr) | `ssp` | all mass in one burst, shared between the two nearest SSP ages |
| `DoublePowerLawSFH()` | `dpl_tau` (Gyr), `dpl_alpha`, `dpl_beta` | `ssp` | ∝ 1 / ((t/τ)^α + (t/τ)^−β), t since the Big Bang (Carnall et al. 2018) |
| `LogNormalSFH()` | `lognorm_t0` (ln Gyr), `lognorm_tau` | `ssp` | log-normal in the time since the Big Bang (Gladders et al. 2013) |
| `BinnedSFH(agebins, bins=...)` | those of `bins` | `ssp` | piecewise constant in any age bins: fixed log10(yr) edges, `"zred"` for the Prospector-α bins of the current redshift, or a function of the parameters. No table per bin set; each bin's mass is spread over the SSPs by exact integration |
| `ContinuityBins(nbins)` | `logsfr_ratios` (`nbins − 1`) | `bins`, or inside `BinnedSFH` | log10 SFR ratios of adjacent bins, youngest first (Leja et al. 2019) |
| `DirichletBins(nbins)` | `z_fraction` (`nbins − 1`) | `bins`, or inside `BinnedSFH` | stick-breaking mass fractions (Leja et al. 2017) |

The delayed-τ SFH is the default because it suits gradient-based fitting best among the parametric forms. It starts from zero SFR, so the spectrum changes smoothly with `tage`. The exponential and constant SFHs switch on at full strength, so the start of star formation moves in small steps on the internal time grid (`n_t` points) and the gradient with respect to `tage` is zero between the steps. With broadband images `tage` and `tau` are strongly degenerate within a pixel; the per-pixel block mass matrix (see [Fitting](#fitting)) takes care of that for NUTS. Keep the `tage` prior below the age of the universe at `zred` (`spased.spectral.age_of_universe_yr(zred) / 1e9`): beyond it the SFH is cut and the model stops changing.

Parametric SFHs are integrated on a fine lookback-time grid (trapezoids, `n_t = 3000` points), and each time's mass is shared between the two nearest SSP ages, linearly in log age, as FSPS does for tabular SFHs. `BinnedSFH` integrates each bin exactly through a precomputed cumulative table, so its bin edges are exact and differentiable.

**Metallicity.** One stellar metallicity per pixel, `logzsol`, interpolated between FSPS's metallicity nodes linearly in flux, exactly as FSPS does with `zcontinuous=1` (for MIST the nodes span −2.5 to +0.5). Outside the nodes FSPS's rule extrapolates linearly, so keep the prior inside them. With `gas_logz` tied to `logzsol`, the nebular grid (−1.98 to 0.2) is the tighter limit. `zinterp="mdf"` replaces the single metallicity by a Gaussian distribution of metallicities of width `logzsol_sigma` (dex): a different physical model, not a smoothed version of the default.

**Young and old stars.** The spectrum comes out in two channels, stars younger and older than `t_esc_yr` (10 Myr, FSPS's `dust_tesc`), so that `DustAttenuation` applies the birth-cloud dust to the young stars only, as FSPS does. With `basis="bins"` the split is built into the table; with `basis="ssp"` it is made by SSP age.

**What it passes to other components.** `sfr_young` (the mean SFR over 0–10 and 10–20 Myr, which drives the nebular emission), `mass_formed`, `mass_surviving` (the stellar mass still present, after mass loss), `logzsol`, `L_bol_star` (FSPS's stellar bolometric luminosity, which normalises `AGNTorus("fagn")`), `ln_L5500` (which normalises `AGNDisk("galaxy_5500")`) and, with `basis="ssp"`, `Q_H` (log10 of the H-ionising photon rate). All of them appear in `sm.evaluate(...).quantities` as `"stellar.<name>"`.

**Nebular emission.** The tables are purely stellar (no nebular emission, dust or dust emission), so add both `NebularLines()` and `NebularContinuum()`. Without a `table` they read the tables shipped with the package: FSPS's Cloudy grids (Byler et al. 2017) weighted by the ionising photon rates of MIST SSPs with a Chabrier IMF, i.e. the default set-up. For another IMF, see **Tables** below. They follow `sfr_young`. For a continuity SFH, whose first bin (0–30 Myr) has a constant SFR, this is exactly FSPS's nebular emission; for other SFHs it assumes a constant SFR within each of the two young windows.

**Speed.** The cost is the matrix product above, so it grows with the number of wavelengths: use `max_resolution=500`, which averages the table's L_ν into bins no narrower than λ/500 once, before the fit (fine for broadband photometry, not for spectra). The `ssp` basis has about 15 times more columns than a 7-bin `bins` basis. A parametric SFH also integrates each pixel's SFR on the time grid, whose size `n_t` can be reduced; `BinnedSFH` does not. `profile_forward_model` shows where the time goes.

**Tables.** Tables live in `$SPASED_DATA` (default `~/.spased`). Each `<kind>/<name>.npz` has a readable `.json` record next to it (FSPS version, isochrones and spectral library, IMF, every FSPS parameter, and for a bin table the bins and redshift), and `index.json` lists them all. `SSPStars` finds its table by these build parameters, not by name. If no table matches and python-fsps is importable it builds and registers one (`auto_build=False` forbids this); otherwise the error message gives the command to run on a machine with FSPS:

```bash
export SPASED_DATA=/path/to/tables
python scripts/build_spased_data.py ssp                 # the SSP table, once per FSPS set-up
python scripts/build_spased_data.py nebular             # nebular tables, only for a non-default IMF
python scripts/build_spased_data.py bins --zred 1.2     # a bin table, only for basis="bins"
python scripts/build_spased_data.py prospector-alpha --zred 1.2   # all three, for the preset
python scripts/build_spased_data.py list                # what is there
```

The SSP table depends only on the FSPS set-up (isochrones, spectral library, IMF and the other SSP-level parameters): not on the SFH, the redshift or the priors. The default set-up is Prospector-α's (Chabrier IMF, `imf_type=1`, and the isochrones and spectra FSPS was compiled with). `sps_kwargs=` chooses another, e.g. `{"imf_type": 2}`. The shipped nebular tables are for the default set-up only, so with another IMF pass the same `sps_kwargs` to `resolve_nebular` (`spased.spectral.builders.fsps`, found in `$SPASED_DATA` or built on first use): `neb = resolve_nebular(kw)`, then `NebularLines(table=neb["lines"])` and `NebularContinuum(table=neb["cont"])`.

**Options.** `basis` (`"ssp"` or `"bins"`); `sfh`; `max_resolution`; `zinterp` (`"reference"` or `"mdf"`); `sps_kwargs`; `table` (a registry name or a path, instead of the lookup); `zred` and `agebins` (for `basis="bins"` without `table`); `t_esc_yr` (10 Myr; for `bins` it must equal the table's split); `mass_param` (`"auto"`, `"logmass"` or `"mass"`); `expect` (table meta the fit requires, e.g. `{"imf_type": 1}`, checked on load); `n_t` (time-grid size for parametric SFHs); `auto_build`; `name` (default `"stellar"`).

### Stars from the emulator (`SpeculatorContinuum`)

`SpeculatorContinuum` uses the [speculator](https://arxiv.org/abs/1911.11778) networks (Alsing et al., 2020) trained on the Prospector-α model: a 7-bin continuity SFH with bins set by `zred`, covering 1000 Å to 30 µm in three stitched sub-networks. The networks are read from their pickles without TensorFlow, and the forward pass runs in JAX. The emulator is accurate to a few per cent, and its inputs must stay inside the training ranges (see [the parameter table](#stars-speculatorcontinuum)). It remains available, for example to compare with earlier emulator-based fits:

```python
SpeculatorContinuum("/path/to/speculator/trained_models/prospector_alpha",
                    intrinsic=True, max_resolution=500)
```

With `intrinsic=True` (recommended) the network provides only the dust-free stars, split into stars younger and older than 10 Myr (using an exact FSPS table for the young stars) so that birth-cloud dust can be applied to the young ones, as in FSPS. The stock networks were trained on FSPS spectra that include dust attenuation, dust emission, the AGN torus and the nebular *continuum*, but not nebular emission lines. `SpeculatorContinuum(model_dir)` without `intrinsic` uses the network as trained (dust, dust emission and torus included), in which case `NebularLines` and `DustAttenuation` only add the attenuated lines. A legacy `JaxSpeculatorBasis` passed as `sps` still works, through the original emulator-only path (no emission lines).

## Model Parameters

These are all the parameters the spectral modules in `spased.spectral` can take. A parameter is only fitted if you make it free (`"free": True` with a `"prior"` in its `scene_configs` entry, or `isfree=True` in a hand-written config); everything else stays fixed at its default, so a longer list here does not mean more free parameters. `print(sm.describe())` lists the parameters of the model you actually built, with the defaults it will use.

The *range* column means one of three things:

- **grid**: the range of a data table (an FSPS table in `$SPASED_DATA` or a table shipped with the package). Interpolation is clamped at the edges, so the model stops changing (and the gradient is zero) outside it. The stellar metallicity of `SSPStars` is the exception: beyond FSPS's outer metallicity nodes it extrapolates linearly, as FSPS does, which is no more reliable, so keep the prior inside the nodes too.
- **training**: the range the stock `prospector_alpha` emulator was trained on (only for `SpeculatorContinuum`). Outside it the network extrapolates, so keep the prior inside it. These ranges are read from the networks' input normalisation (midpoint ± 3σ of each input), and they match the Prospector-α priors. The exception is `logzsol`, which was drawn from a mass–metallicity prior: its normalisation is centred at −0.37 with σ = 0.36, so most of its training spectra lie near there, and the range given is the Prospector-α bound.
- **prior**: a reasonable prior when neither of the above applies.

In the suggestion column, *spatial* means one value per pixel, *shared* means one value for the whole galaxy, and *fixed* means leave it at its default.

### Stars (`SSPStars`)

| Parameter | Units | Default | Range | Suggestion |
|---|---|---|---|---|
| `logmass` (or `mass`) | log10 M⊙ formed | required | no limit (a pure scale factor) | free, spatial. Initialise with `initialize_logmass_from_image` |
| `logzsol` | log10 Z*/Z⊙ | required | grid: FSPS's metallicity nodes, −2.5 to 0.5 for MIST | free, spatial, smoothed with the GMRF prior. With `gas_logz` tied to it, keep it within the nebular grid, e.g. `TopHat(-1.98, 0.19)` |
| `logzsol_sigma` | dex | 0.2 | prior, e.g. 0.05 to 0.5 | only with `zinterp="mdf"`; fixed or shared |
| `zred` | | 0 (`bins`: the table's) | | shared. Fixed at the known redshift; with `basis="ssp"` it can be free, and with `basis="bins"` it must equal the table's |
| `gas_logz`, `gas_logu` | | | | read by the nebular modules; see [below](#nebular-emission-nebularlines-nebularcontinuum) |

Plus the parameters of the star formation history passed as `sfh=`:

| Parameter | SFH | Units | Default | Range | Suggestion |
|---|---|---|---|---|---|
| `tage` | `DelayedTauSFH`, `ExponentialSFH`, `ConstantSFH` | Gyr since star formation began | 5 | up to the age of the universe at `zred` | free, spatial, `TopHat(0.1, age_of_universe_yr(zred) / 1e9)`; GMRF smoothing with a step of ~0.2 Gyr. Start it well inside the bounds |
| `tau` | `DelayedTauSFH`, `ExponentialSFH` | Gyr | 1 | prior 0.1 to 10 | free, spatial, `TopHat(0.1, 10)`; GMRF smoothing with a step of ~0.5 Gyr |
| `logsfr_ratios` (`nbins − 1` values) | `ContinuityBins`, `BinnedSFH` | log10 SFR_j/SFR_j+1, youngest first | 0 (constant SFR) | prior −5 to 5 | free, spatial, bounded prior `TopHat(-5, 5)`, GMRF smoothing |
| `z_fraction` (`nbins − 1` values) | `DirichletBins` | | 0.5 | 0 to 1 | free, spatial, with `Beta` priors (Prospector's Dirichlet prior) |
| `burst_logage` | `BurstSFH` | log10 yr | 8 | grid: the SSP ages | free |
| `dpl_tau`, `dpl_alpha`, `dpl_beta` | `DoublePowerLawSFH` | Gyr, slopes | 3, 2, 2 | prior | free; the slopes often shared |
| `lognorm_t0`, `lognorm_tau` | `LogNormalSFH` | ln Gyr, width | 1.5, 0.5 | prior | free |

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

The other attenuation curves add their shape parameters as `dust_bump` and `dust_R_V`; partly unobscured screens add a covering fraction; `Casey12` and `ModifiedBlackbody` use `dust_temp`, `dust_beta` (and `alpha_mir`); `TwoComponentDust` uses `bc_temp_warm`, `ism_temp_cold` and three fractions; the broad-line region uses `log_lhbeta_broad_to_l5500` (or the broad-to-narrow ratio `log_bl_nl`), `agn_blr_fwhm`, `log_balmer_to_l5500` and `log_lfeii_to_l5500`; the disk-normalised torus uses `agn_cf`. Each model's parameters, with suggested priors, are on its own page under [docs/guide/spectral/](docs/guide/spectral/index.rst).

### Other

| Parameter | Module | Default | Suggestion |
|---|---|---|---|
| `igm_factor` | `IGMAbsorption` | 1 | fixed |
| `log_sfr_young` (any name you choose) | `param_quantity("sfr_young", ...)` | | only if you want the nebular SFR decoupled from the stellar SFH |

### A typical set of free parameters

For optical to near-IR imaging, a sensible starting point is `SSPStars` with a delayed-τ SFH and `logmass`, `logzsol`, `tage`, `tau` and `dust2` free per pixel, `dust_index` free and shared or fixed, `gas_logz` tied to `logzsol`, and everything else fixed. That is 5 parameters per pixel. A 7-bin continuity SFH (`logsfr_ratios`, on either stellar source) makes it 9 per pixel, for a more flexible history at a higher cost. Add `fagn` per pixel (with the radial AGN prior) if a nucleus is expected, and the `duste_*` parameters only with mid/far-IR coverage. The [Quick Start](#quick-start) uses this set, and [EXAMPLES.md](EXAMPLES.md) shows the variations.

### Tying parameters

A parameter can follow another one instead of being set. The common case is the gas-phase metallicity, which broadband images barely constrain:

```python
sm = SpectralModel([...], param_ties={"gas_logz": "logzsol"})                        # equal, pixel by pixel
sm = SpectralModel([...], param_ties={"gas_logz": lambda p, xp: p["logzsol"] - 0.2})  # any function
```

A tied parameter stops being a parameter of the model. It disappears from `scene_configs`, `describe()` lists it under "Tied parameters", every module that reads it (here the nebular lines and continuum; with the emulator also the network and its young/old split) sees the tied value, and putting it in a config raises an error. Prospector's own `depends_on` config entry is not supported by `JaxSceneModel`, which refuses it, because its compiled forward model would ignore it.

## Priors

### Parameter priors

Priors are given in the usual Prospector form (`from spased import priors`, then `priors.TopHat(...)`), and the log-posterior evaluates their full densities in JAX. The supported classes are `Uniform`, `TopHat`, `Normal`, `StudentT`, `ClippedNormal`, `LogUniform`, `LogNormal` and `Beta`; any other prior raises an error rather than being silently treated as flat. Every free parameter needs a prior.

The optimiser and the sampler work in an unconstrained space. A parameter with two finite bounds is mapped through a sigmoid, one with a single bound through an exponential, and an unbounded one is left as it is; the Jacobian of the transform is included when sampling. Samples and the MAP are returned in physical units.

Bounded priors are the natural choice for parameters with physical or training limits (the emulator inputs, `dust2`, the table-grid parameters). For spatial parameters that are whitened (see [Fitting](#fitting)), unbounded priors such as `Normal` or `StudentT` let the whitening decorrelate the posterior exactly; with bounded priors it is approximate, and a warning says so.

### Spatial priors

Spatial priors couple the pixels and are the main regularisation of a fit. Pass them as a list or a `SpatialPriorSet`. They live in `spased.priors`, one module per prior (`gmrf_prior.py`, `agn_prior.py`), all subclasses of `SpatialPrior`.

| Prior | Class | Description |
|-------|-------|-------------|
| GMRF | `GMRFPrior(smoothing={name: λ})` | Penalises differences between 4-connected neighbouring pixels, in units of the parameter's prior scale `s`: `ln p = -λ/2 Σ ((x_i - x_j) / s)²`. For a parameter with several values per pixel (`logsfr_ratios`) each component is smoothed with the same λ and its own `s`. |
| Radial AGN | `RadialAGNPrior(r_scale, param_names, center, off_values)` | Pulls an AGN amplitude to its "no AGN" value away from the AGN centre: `ln p = -½ Σ (r_i / r_scale)² (x_i - x_off)²`, with `r_i` in model pixels. `x_off` defaults to the lower bound of the parameter's prior; the centre defaults to the grid midpoint. Default `param_names=["fagn", "fagn_bbb", "log_fagn_bbb"]`; only spatial parameters are affected. |

λ is dimensionless: it is a precision on neighbour differences measured in units of `s`, the half-width of the parameter's prior's central 68% interval (σ for a `Normal`, 0.34 × the width of a `TopHat`; `spased.priors.gmrf_prior_scale`). The same λ therefore means the same smoothness relative to the prior for every parameter. Each penalty term has width `s/√λ`, so λ = 100 allows steps of up to about 0.1 prior widths from one pixel to the next (under the prior alone the typical interior step is `s/√(2λ)`, since every pixel has four neighbours), and λ ≈ 1 means almost no smoothing. `spased.priors.lambda_from_pixel_sigma(sigma, prior)` converts a step in the parameter's own units into λ, `(s/sigma)²`. Every pixel must have the same prior. Finer model grids have more similar neighbours and call for larger λ. Some starting points, for the priors in the [Quick Start](#quick-start) (`s` = 2.73 dex for `logmass`, 0.74 dex for `logzsol`, 1.99 Gyr for `tage` at z = 1, 3.38 Gyr for `tau`, 1.37 for `dust2`, and 3.41 for `logsfr_ratios` with `TopHat(-5, 5)`):

| Parameter | λ | Neighbour step | Rationale |
|-----------|---|-----------|-----------|
| `logmass` | ~750 | 0.1 dex | Smooth mass distributions, but allow structure |
| `logzsol` | ~200 | 0.05 dex | Metallicity gradients are generally smooth |
| `tage` | ~100 | 0.2 Gyr | Stellar ages vary smoothly, apart from star-forming clumps |
| `tau` | ~46 | 0.5 Gyr | As `tage`; the two are degenerate within a pixel, and smoothing both helps |
| `logsfr_ratios` | ~600 | 0.14 | Spatially coherent, but localised star formation is possible |
| `dust2` | 0–20 | | Dust is patchy and irregular |

The radial AGN prior is a Gaussian on the amplitude whose width shrinks as `r_scale / r` with radius, centred on the "no AGN" value: the lower bound of the parameter's prior (0 for `fagn`/`fagn_bbb` with a `TopHat(0, ...)` prior, the floor for `log_fagn_bbb`), or `off_values={name: value}`. For the absolute disk normalisation use `param_names=["log_lagn_5500"]` with an `off_values` entry at a negligible luminosity. Leave `agn_tau` and the broad-line and torus shape parameters shared or fixed.

The AGN centre is `center=(y, x)` in model-grid pixels (0-based, pixel centres at integers). It can also name shared model parameters, `center=("agn_yc", "agn_xc")`: `agn_center_config((y, x))` builds their shared-config entries (fixed), and `agn_center_config((y, x), half_width=2)` makes them free with a `TopHat` of ±2 pixels. `image_geometry.observation_to_model_pixel((y, x), obs, grid)` converts a peak measured on an observed image. A free centre is informed only through where the fit puts the AGN light, so a peak measured on a sharp image is usually better; with a free centre the penalised parameters need `TopHat`/`Uniform` priors (the prior is then normalised per pixel, which a free centre requires).

A new spatial prior is a subclass of `SpatialPrior` with one JAX method, `log_prior(params, layout)`: `params[name]` is each parameter's value in its field shape (a `(n_y, n_x)` map for a spatial parameter, `(n_y, n_x, N)` with `N` values per pixel), and `layout` (the model's `ParameterLayout`) gives the grid shape, which parameters are free, and their priors. Put it in its own module `spased/priors/<name>_prior.py` and export it from `spased/priors/__init__.py`. The old import paths (`spased.models.priors`, `.spatial_priors`, `.jax_priors`, `.priors_beta`) still work. See [docs/guide/spatial_priors/custom.rst](docs/guide/spatial_priors/custom.rst) for an example.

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
| `tage` | spatial | 100 |
| `tau` | spatial | 100 |
| `dust2` | spatial | 100 |
| `dust_index` | shared | 1 |
| **Total** | | **501** |

A 7-bin continuity SFH in place of `tage` and `tau` has 6 `logsfr_ratios` per pixel, 901 in total. This is a high-dimensional problem, which is why the fitting relies on gradients, spatial priors and well-chosen sampling coordinates. The count grows with the number of model pixels, so the grid should be no finer than the data need.

## Fitting

The recommended workflow has four stages, each a separate call so that its output can be checked before the next one: find the MAP, build the sampler's coordinates, warm up every chain, then sample. [EXAMPLES.md](EXAMPLES.md#the-map) goes through them on a full example.

1. **MAP.** `run_multistart_optimize(observations, model, sps, spatial_priors=...)` runs L-BFGS on exact JAX gradients from the current parameters and nine dispersed starts (`make_map_starts`, `n_starts=10`). Each start is optimized in two stages, `logmass` first and then everything, with `tol=1e-4` and one re-centering round (looser settings stop the runs short of their optima). It prints how many distinct optima it found (grouped by their regional means, `region_tol=0.2` prior widths) with their log-posteriors and regional means (`ms["best"]`, `ms["distinct"]`, and per start the log-posterior, termination message and projected gradient). A single optimization (`run_jax_optimize`) can stop in a local optimum well below the best one. In float32, `success=False` is common at a usable optimum (the line search gives up first).
2. **Sampler coordinates.** `prepare_sampling(observations, model, sps, ms, spatial_priors=...)`:
   - finds the **reference point**: the posterior mode in the sampler's own unbounded coordinates (`run_jax_optimize(..., jacobian=True)`, started from the best optimum). The MAP often puts parameters on their bounds, where the geometry is poor; the reference is inside them. `model.theta` is left there, and the sampler centres its coordinates on it.
   - builds **per-pixel blocks** `mass_chol` (`estimate_gn_block_diag_imm_fast`, Gauss-Newton curvature of each pixel's parameters; `prep["gn_info"]["n_jittered"]` should be close to 0) and the **coarse-grid correction** (`estimate_coarse_correction`), which adds the curvature of smooth patterns spanning many pixels that the blocks miss (GMRF-held patterns in faint regions, PSF-coupled ones).
   - **checks** the result with `assess_inverse_mass_matrix` (Lanczos condition number; about 100 is good, thousands mean long trajectories).
   - lists the **chain starts**: one per distinct optimum (`n_reference_chains=1` adds one at the reference with a random offset, useful when there is only one optimum).
3. **Warmup.** `run_jax_nuts(..., mass_chol=..., coarse_correction=..., warmup_only=True)` for each start. It tunes the step size (the coordinates already carry the mass matrix) and gives the chain time to settle (`num_warmup=1000` by default). `warmup["trace"]` holds the positions; `compare_chains` on the traces shows whether each chain has settled (drift) and which chains sit in different posterior regions (groups). NUTS does not move between separate regions, so each region is sampled by the chains that settled in it and reported on its own.
4. **Sampling.** `run_jax_nuts(..., warmup_result=warmup, num_samples=...)` for one chain per region. `result["continue_from"]` extends a chain with no new warmup (`continue_from=...`), so a long chain can run in chunks that are saved as they finish. Warmup and continuation results contain only NumPy arrays and can be pickled.

Collective slice moves are on by default (`slice_moves="auto"`): every iteration, a few smooth patterns of one parameter (a constant shift, radial ramps) get an exact one-dimensional slice update. They speed up the slow galaxy-wide directions (about 2× more effective samples per hour in a 69×69 test fit, for 7–18% more time per iteration), but do not move chains between regions.

The result holds `samples` `(num_samples, ndim)` in physical units, `log_posterior` (relative to the centring point; add `result["lnp_offset"]` for absolute values), `step_size`, `inverse_mass_matrix`, `acceptance_rate`, `num_steps`, `divergences`, `tree_depth_saturation` (should be near 0) and `continue_from`. After sampling, `compare_chains(chains, model, observations, sps, spatial_priors=...)` reports, per region, drift, split R-hat and the effective sample size of each regional summary (it also accepts a single chain); R-hat should be close to 1 and the ESS large enough before the maps are used.

### Whitening the GMRF

Not part of the default set-up: with the coarse-grid correction it is not needed, and in the fit that motivated that correction, whitening all parameters made the geometry worse (it over-stretches the data-dominated patterns). With strong smoothing, the GMRF couples each parameter across the whole grid. `whiten_gmrf={name: λ}` (accepted by `run_jax_nuts` and `build_log_posterior_fn`) samples those parameters in a 2D-DCT basis in which the GMRF is diagonal. The λ values must match the `GMRFPrior`. It combines with `mass_chol`; in that case estimate the mass matrix with `add_gmrf_diag=False` (the whitening already accounts for the GMRF) and keep `add_bijection_diag=True`:

```python
mass_chol, _, _ = estimate_gn_block_diag_imm_fast(
    obs_list, model, sm, u_map=map_result["u_map"], spatial_priors=spatial_priors,
    add_prior_diag=False, add_bijection_diag=True)
result, _ = run_jax_nuts(obs_list, model, sm, spatial_priors=spatial_priors,
                         mass_chol=mass_chol, whiten_gmrf=smoothing,   # same as the GMRFPrior
                         num_samples=2000)
```

These are changes of coordinates only: they affect how efficiently the sampler explores, not the posterior. `assess_inverse_mass_matrix` measures how well a given mass matrix (with or without `mass_chol`, the coarse correction and whitening) conditions the posterior at the reference, which is a quick way to compare choices before a long run. See [docs/technical/fitting/preconditioning.rst](docs/technical/fitting/preconditioning.rst) and [docs/technical/fitting/sampling.rst](docs/technical/fitting/sampling.rst) for the reasoning.

### Precision

The fit runs in float32, which is what fits in GPU memory for realistic grids. Three things keep float32 accurate enough for NUTS: the matrix products in the forward model use full float32 precision (not the TF32 mode of recent GPUs), the log-posterior is evaluated relative to a reference point (the model's parameters when sampling starts, i.e. the reference from `prepare_sampling`, via `center_at_init`), and an `error_floor` of 1–2% on the images caps the signal-to-noise of each pixel near the accuracy of the stellar population models themselves (and of the emulator, when it is used). float64 is available through `jax.config.update("jax_enable_x64", True)` before importing the model, at twice the memory.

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

Each NUTS sample needs many gradient evaluations of the full model, so even small per-call costs add up. The spectral model is usually cheapest with `max_resolution=500` on the stellar component, `SSPStars` or the emulator (see [MODULAR_SPECTRAL_MODEL.md](MODULAR_SPECTRAL_MODEL.md#speed)).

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
- `component_sed(theta, sm, pixel, radius=None, ...)`: the spectrum split into the emitters of the `SpectralModel` `sm` (`SSPStars`, `NebularLines`, `NebularContinuum`, `AGNDisk`, `DustEmission`, ...), each after dust attenuation; they sum to the total. Stellar age ranges (`age_ranges=`) are available for the Prospector-α continuity SFH: they are recomputed with FSPS through `age_model=ProspectorAlphaComponents()` (`spased.sources.fsps_components`, needs python-fsps). Passing a `ProspectorAlphaComponents` instead of `sm` gives the older all-FSPS decomposition. `plot_scene_components(..., components=["AGNDisk", ...])` chooses which components are drawn.

With a `SpectralModel`, emission lines appear in these spectra drawn into the model's wavelength bins, so their synthetic photometry agrees with the fit's. The plotting helpers in `spased.plotting.sed` show these outputs.

## Installation and Dependencies

From the repository root: `pip install -e .`. This installs everything a fit needs, at the newest versions available for your platform:

- `numpy`, `scipy`, `astropy`, `matplotlib`, `tqdm`
- `astro-sedpy` for the filter curves (imported as `sedpy`; the package called `sedpy` on PyPI is a different one)
- `jax` and `blackjax`. For a GPU, add the CUDA build of the same JAX version (`pip install "jax[cuda12]==<version>"`).

Optional extras: `fsps` (python-fsps), `test` (pytest, `dust_extinction`), `legacy` (emcee, dynesty, h5py for Prospector's 1D fitting) and `speculator` (see below). `conda_install.sh` creates a conda environment with any of them: `bash conda_install.sh [--speculator] [--gpu cuda12|cuda13] [--fsps]`.

Training new emulator networks needs the speculator package and TensorFlow 2.13, which requires `numpy` <= 1.24.3 and so fixes the JAX stack. The `speculator` extra (`bash conda_install.sh --speculator`) installs a tested set on Python 3.10: TensorFlow 2.13.1, TensorFlow Probability 0.21.0, `numpy` 1.24.3, `jax` 0.4.30, `blackjax` 1.2.5. Fitting works the same without it.

The FSPS tables for `SSPStars`, the default stellar source, are built once into `$SPASED_DATA` (default `~/.spased`) on a machine with python-fsps (the `fsps` extra) and `$SPS_HOME` (`python scripts/build_spased_data.py ssp`, `bins --zred z` for `basis="bins"`, and `nebular` for a non-default IMF; `list` shows what is there); fits only read them, so the GPU machine needs neither FSPS nor `$SPS_HOME` once the tables are copied there. The stock emulator networks, needed only for `SpeculatorContinuum`, live in `trained_models/prospector_alpha/` of the [speculator](https://github.com/justinalsing/speculator) repository, cloned separately (for example to `~/software/speculator`), and are read without TensorFlow or the speculator package. The spectral data tables ship with the package in `spased/spectral/data/`; rebuilding them (for another IMF or isochrone set) needs python-fsps and `$SPS_HOME`, through `scripts/build_spectral_tables.py`. `component_sed` needs python-fsps for age ranges and the FSPS decomposition.

## Testing

```bash
python -m pytest tests/
```

`tests/test_spectral_model.py` covers the spectral model and its use in the scene model and needs neither FSPS nor the emulator, like `test_ssp.py`, `test_attenuation.py`, `test_dust_emission.py`, `test_agn_modules.py`, `test_spectral_infra.py`, `test_data_index.py` and `test_priors_package.py`; `test_ssp_fsps.py` measures the FSPS parity of the tables and needs python-fsps; the JAX tests are skipped if JAX is missing. `tests/test_spectral_fsps.py` compares the modules with python-fsps and is skipped without it; set `SPECULATOR_MODEL_DIR` to include the emulator checks. `tests/test_jax_scene_helpers.py` and `tests/test_whitening_blockimm.py` cover the geometry, whitening and block mass matrix. The original Prospector tests need `$SPS_HOME`.

## Repository Structure

```
spased/
  models/
    jax_scene_model.py      # JaxSceneModel - forward model, log-posterior, SED extraction
    image_geometry.py       # exact overlap matrices, image and PSF resampling
    pixel_grid.py           # PixelGrid - model spatial grid
    initialization.py       # Sersic fitting and logmass initialization
    parameter_layout.py     # ParameterLayout - field-shaped parameters, the flat theta vector, prior bounds
    parameters.py           # ProspectorParams (1D models)
  priors/                   # all priors
    distributions.py        # TopHat, Normal, ClippedNormal, LogUniform, StudentT, ...
    parameter_prior.py      # JAX densities of the 1D prior distributions
    base.py                 # SpatialPrior (interface), SpatialPriorSet
    gmrf_prior.py           # GMRFPrior, gmrf_prior_scale, lambda_from_pixel_sigma, GMRF whitening
    agn_prior.py            # RadialAGNPrior, agn_center_config
    beta.py                 # Prospector-beta population priors
  observation/
    image_observation.py    # ImageObservation - one image per band
  spectral/                 # per-pixel spectral model
    base.py                 # SpectralModel, components, links, ties, scene_configs
    ssp.py                  # SSPStars (exact FSPS tables, any SFH; the default stellar source)
    speculator.py           # SpeculatorContinuum (stock networks, intrinsic mode)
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
    jax_sampling.py         # MAP (multi-start), prepare_sampling, mass-matrix estimators, run_jax_nuts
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
- **Parametric morphology**: Sersic or multi-component spatial priors (a `sersic_prior.py` in `spased.priors`) to reduce the effective number of free parameters

## References

- Johnson, B. D., Leja, J., Conroy, C., & Speagle, J. S. (2021). Stellar Population Inference with Prospector. *ApJS*, 254, 22. [arXiv:2012.01426](https://arxiv.org/abs/2012.01426)
- Alsing, J., Peiris, H., Leja, J., et al. (2020). SPECULATOR: Emulating Stellar Population Synthesis for Fast and Accurate Galaxy Spectra and Photometry. *ApJS*, 249, 5. [arXiv:1911.11778](https://arxiv.org/abs/1911.11778)
- Leja, J., Johnson, B. D., Conroy, C., van Dokkum, P. G., & Byler, N. (2017). Deriving Physical Properties from Broadband Photometry with Prospector. *ApJ*, 837, 170.
- Leja, J., Carnall, A. C., Johnson, B. D., Conroy, C., & Speagle, J. S. (2019). How to Measure Galaxy Star Formation Histories. II. Nonparametric Models. *ApJ*, 876, 3.
- Carnall, A. C., McLure, R. J., Dunlop, J. S., & Davé, R. (2018). Inferring the star formation histories of massive quiescent galaxies with BAGPIPES. *MNRAS*, 480, 4379.
- Gladders, M. D., Oemler, A., Dressler, A., et al. (2013). The IMACS Cluster Building Survey. IV. The Log-normal Star Formation History of Galaxies. *ApJ*, 770, 64.
- Kriek, M., & Conroy, C. (2013). The Dust Attenuation Law in Distant Galaxies. *ApJL*, 775, L16.
- Draine, B. T., & Li, A. (2007). Infrared Emission from Interstellar Dust. IV. *ApJ*, 657, 810.
- Conroy, C., Gunn, J. E., & White, M. (2009). The Propagation of Uncertainties in Stellar Population Synthesis Modeling. I. *ApJ*, 699, 486.
- Salim, S., Boquien, M., & Lee, J. C. (2018). Dust Attenuation Curves in the Local Universe. *ApJ*, 859, 11.
- Casey, C. M. (2012). Far-infrared spectral energy distribution fitting for galaxies near and far. *MNRAS*, 425, 3094.
- da Cunha, E., Charlot, S., & Elbaz, D. (2008). A simple model to interpret the ultraviolet, optical and infrared emission from galaxies. *MNRAS*, 388, 1595.
- Vanden Berk, D. E., et al. (2001). Composite Quasar Spectra from the Sloan Digital Sky Survey. *AJ*, 122, 549.
- Lower, S., Narayanan, D., Leja, J., et al. (2022). How Well Can We Measure Galaxy Dust Attenuation Curves? *ApJ*, 931, 14.
- Nenkova, M., Sirocky, M. M., Nikutta, R., Ivezić, Ž., & Elitzur, M. (2008). AGN Dusty Tori. II. *ApJ*, 685, 160.
