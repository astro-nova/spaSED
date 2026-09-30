# Worked examples

These examples show how to set up spaSED fits for a few common situations. The first one goes through a complete fit step by step; the later ones start from it and only show what changes. The [README](README.md) has the reference material they rely on: the [parameter tables](README.md#model-parameters), how [priors](README.md#priors) are treated, and the rules for [multi-resolution images](README.md#multi-resolution-images). The spectral components themselves are described in [MODULAR_SPECTRAL_MODEL.md](MODULAR_SPECTRAL_MODEL.md).

All examples use the JAX scene model, and assume these imports:

```python
import numpy as np
from prospect import priors
from prospect.models import JaxSceneModel, PixelGrid, initialize_logmass_from_image
from prospect.priors import GMRFPrior, RadialAGNPrior
from prospect.observation import ImageObservation
from prospect.spectral import (SpectralModel, SpeculatorContinuum, SSPStars, presets,
                               NebularLines, NebularContinuum, DustAttenuation, DustEmission,
                               AGNTorus, AGNDisk, AGNLines, AGNBroadLines)
from prospect.fitting import (run_jax_optimize, run_jax_nuts,
                              profile_forward_model, diagnose_posterior)
from prospect.fitting.jax_sampling import estimate_gn_block_diag_imm_fast

MODEL_DIR = "/path/to/speculator/trained_models/prospector_alpha"   # in your speculator clone
T = lambda lo, hi: priors.TopHat(mini=lo, maxi=hi)
```

`T` is only a short name for a top-hat prior, which suits parameters with physical or training limits. Other prior shapes (`Normal`, `StudentT`, `ClippedNormal`, `LogUniform`, `LogNormal`, `Beta`) work as well; the README's [priors section](README.md#priors) explains how they are handled. All priors, the per-parameter distributions and the spatial priors, live in the `prospect.priors` package.

## 1. Preparing the images

### The model grid

The model grid defines the field that is fitted and the resolution of the parameter maps. Its pixels should be about half the FWHM of the sharpest PSF, and there is little to gain from going finer: the number of free parameters grows with the number of model pixels, and so does the cost of each gradient. For HST WFC3/IR (FWHM ≈ 0.18") a 0.06–0.09" grid is reasonable; for ground-based seeing of 0.7" a grid of 0.3" is plenty.

```python
grid = PixelGrid(n_x=40, n_y=40, pixel_scale=0.05)     # a 2" x 2" field
```

### One `ImageObservation` per band

Each band is a cutout of the same field as the model grid, centred on the same position, with its own pixel scale and PSF. Fluxes are in maggies, or in counts with a `zeropoint`. The mask uses `True` for bad pixels.

```python
obs_f160w = ImageObservation(
    flux=f160w_sci, uncertainty=f160w_err, mask=~np.isfinite(f160w_sci),
    filter_name="wfc3_ir_f160w",
    psf=f160w_psf, psf_supersampling=2,     # PSF sampled at twice the image resolution
    pixel_scale=0.1, model_pixel_scale=grid.pixel_scale,
    zeropoint=25.95,
    error_floor=0.02)                       # 2% systematic floor on the uncertainties
```

The error floor adds 2% of each pixel's flux to its uncertainty in quadrature. The emulator itself is accurate to a few per cent, so pixels with a signal-to-noise far above 50 would otherwise be fitted more tightly than the model can support, and the floor also keeps float32 sampling comfortable.

When a filter is not in sedpy's library, build a sedpy `Filter` from its transmission curve and pass that instead of a name:

```python
from sedpy.observate import Filter

wave, trans = np.loadtxt("filters/Roman_WFI.F158.dat", unpack=True)   # Angstrom, transmission
roman_f158 = Filter("roman_f158", data=(wave, trans))
obs_f158 = ImageObservation(flux=..., uncertainty=..., mask=..., filter_name=roman_f158,
                            psf=..., pixel_scale=0.11, model_pixel_scale=grid.pixel_scale)
```

```python
obs_list = [obs_f435w, obs_f606w, obs_f814w, obs_f125w, obs_f160w]
```

The scene model checks the geometry when it first sees the observations: each image must cover exactly the model's footprint, and pixels with non-finite values or non-positive uncertainty are masked. If an image is offset from the model grid, give it `spatial_offset=(dy, dx)` in arcseconds; if it deliberately covers a different area (a model halo around the data, or a cropped image), pass `allow_partial_overlap=True`.

## 2. Optical to near-IR imaging of a star-forming galaxy

This is the basic set-up: HST-like imaging from the rest-frame UV to the near-IR, a galaxy without an AGN, and no mid-IR data.

### The spectral model

The emulator provides the dust-free stars, `NebularLines` adds the emission lines, and `DustAttenuation` applies birth-cloud dust to the young stars and their lines and diffuse dust to everything. Without mid-IR data there is no need for dust emission; the bands never see it.

```python
sm = SpectralModel(
    [SpeculatorContinuum(MODEL_DIR, intrinsic=True, max_resolution=500),
     NebularLines(),
     DustAttenuation("kc13")],
    param_ties={"gas_logz": "logzsol"})
print(sm.describe())
```

`max_resolution=500` bins the emulator output to R ≤ 500, which changes broadband photometry by less than 0.005 mag and makes the whole model several times cheaper. The tie makes the gas-phase metallicity follow the stellar metallicity in every pixel, since broadband images barely constrain it on its own. `describe()` prints how the components are linked and every parameter with its default; that list is worth reading once for each new set-up.

### Parameters

`scene_configs` turns the spectral model's parameters into the two config dictionaries of the scene model. Parameters listed in `spatial` get one value per pixel, parameters in `free` are fitted with that prior, and everything else is fixed at its default or at the value in `init`.

```python
zred = 1.2

# Starting logmass map from the band closest to rest-frame i
_, logmass_init, _ = initialize_logmass_from_image(obs_f160w, grid, band="i", zred=zred)

shared, spatial = sm.scene_configs(
    spatial=["logmass", "logzsol", "logsfr_ratios", "dust2"],
    free={"logmass": T(4, 12),
          "logzsol": T(-1.98, 0.19),
          "logsfr_ratios": T(-5, 5),
          "dust2": T(0, 4),
          "dust_index": T(-1, 0.4)},        # free, but one value for the galaxy
    init={"logmass": logmass_init, "zred": zred,
          "logzsol": -0.5, "dust2": 0.3, "dust_index": -0.3})
model = JaxSceneModel(shared, spatial, grid)
print(model.ndim)          # 9 per pixel + 1 shared = 14401 for 40 x 40
```

A few things about the choices here:

- `zred` stays fixed here, as it usually is for a galaxy with a known redshift. It can be free (the filter weights are then recomputed as it moves), but remember that the stock emulator was trained for 0.5 < z < 2.5.
- The starting values sit strictly inside the bounds (`dust2` at 0.3, not 0): a bounded parameter is sampled through a sigmoid, which only reaches its bounds at infinity.
- `dust_ratio`, `gas_logu`, `dust1_index` and the rest keep their defaults, which are the Prospector-α values.

### Spatial priors

The GMRF prior ties neighbouring pixels together. λ is measured against each parameter's prior: the difference between neighbours is penalised with width `s/√λ`, where `s` is the half-width of the prior's central 68% interval (0.34 × the width of a top-hat, so 2.73 dex for `logmass`, 0.74 dex for `logzsol` and 3.41 for the SFR ratios here). `prospect.priors.lambda_from_pixel_sigma(step, prior)` converts a step in the parameter's own units: here mass may change by about 0.1 dex from one pixel to the next, metallicity by about 0.05 dex, and each SFR ratio by about 0.14. Dust is left unsmoothed.

```python
smoothing = {"logmass": 750, "logzsol": 200, "logsfr_ratios": 600}
spatial_priors = [GMRFPrior(smoothing=smoothing)]
```

### Checks before fitting

```python
timings = profile_forward_model(model, obs_list, sm)
info = diagnose_posterior(model, obs_list, sm, spatial_priors=spatial_priors)
```

The profile shows where the time goes in one evaluation (often the spectral model and the PSF convolutions of the largest images). The diagnostics should show a finite log-posterior, no non-finite gradients, and reduced χ² values that are large but not absurd at the starting point. A reduced χ² of 10⁴ or more usually means a unit problem: a missing or wrong zeropoint, or images in different flux units.

### The MAP

```python
map_result, t_map = run_jax_optimize(obs_list, model, sm, spatial_priors=spatial_priors,
                                     maxiter=10000, tol=1e-4)
model.set_parameters(map_result["theta_map"])
info = diagnose_posterior(model, obs_list, sm, spatial_priors=spatial_priors,
                          theta=map_result["theta_map"])
```

The MAP is a good point to look at the fit before sampling: the reduced χ² of each image should now be close to 1, and the residual images (see [section 10](#10-working-with-the-results)) should show no strong structure. Setting the model's parameters to the MAP matters, because the sampler centres its coordinates on the model's current parameters.

### The mass matrix

Within one pixel, mass, age, dust and metallicity are strongly correlated. A per-pixel block mass matrix, estimated from the Gauss-Newton curvature at the MAP, lets NUTS take long steps along those degeneracies:

```python
mass_chol, inv_blocks, gn_info = estimate_gn_block_diag_imm_fast(
    obs_list, model, sm, u_map=map_result["u_map"], spatial_priors=spatial_priors)
print("near-singular blocks:", gn_info["n_jittered"])      # should be ~0
```

### Sampling

```python
warmup, t_warm = run_jax_nuts(obs_list, model, sm, spatial_priors=spatial_priors,
                              mass_chol=mass_chol, initial_step_size=0.1,
                              num_warmup=500, max_tree_depth=8, warmup_only=True)
print(f"step size {float(warmup['step_size']):.2e}, warmup took {t_warm / 60:.1f} min")

result, t_prod = run_jax_nuts(obs_list, model, sm, spatial_priors=spatial_priors,
                              mass_chol=mass_chol, warmup_result=warmup,
                              num_samples=2000, max_tree_depth=8)
print(f"{result['divergences'].sum()} divergences, "
      f"mean acceptance {result['acceptance_rate'].mean():.2f}")
```

With `mass_chol`, warmup adapts only the step size, since the mass matrix is already in the right scale; that is why the initial step size can start at 0.1. A very small adapted step size (below about 1e-3) or many steps per sample usually points to a direction the mass matrix does not capture. `diagnose_posterior` shows which parameter group has the largest gradients; tightening its prior, smoothing it, or fixing it are the usual remedies.

With strong smoothing, the GMRF also couples each parameter across the whole grid. Whitening it (the README's [fitting section](README.md#whitening-the-gmrf) explains how) removes that coupling; the smoothing strengths given to `whiten_gmrf` must be the same as in the `GMRFPrior`, and the mass matrix is then estimated without the GMRF term:

```python
mass_chol, _, _ = estimate_gn_block_diag_imm_fast(
    obs_list, model, sm, u_map=map_result["u_map"], spatial_priors=spatial_priors,
    add_prior_diag=False, add_bijection_diag=True)
result, _ = run_jax_nuts(obs_list, model, sm, spatial_priors=spatial_priors,
                         mass_chol=mass_chol, whiten_gmrf=smoothing,
                         num_warmup=500, num_samples=2000, max_tree_depth=8)
```

[Section 10](#10-working-with-the-results) shows what to do with `result`.

## 3. Adding mid-IR bands

With bands in the rest-frame mid-IR, for example WISE W3 and W4 or Spitzer MIPS 24 µm, the dust emission becomes visible and `DustEmission` should be added. It re-emits the luminosity absorbed by `DustAttenuation` with Draine & Li (2007) templates, so the total IR luminosity is fixed by energy balance and adds no free parameters. Only the shape of the IR spectrum depends on the `duste_*` parameters.

```python
sm = SpectralModel(
    [SpeculatorContinuum(MODEL_DIR, intrinsic=True, max_resolution=500),
     NebularLines(),
     DustAttenuation("kc13"),
     DustEmission()],
    param_ties={"gas_logz": "logzsol"})

shared, spatial = sm.scene_configs(
    spatial=["logmass", "logzsol", "logsfr_ratios", "dust2"],
    free={"logmass": T(4, 12), "logzsol": T(-1.98, 0.19), "logsfr_ratios": T(-5, 5),
          "dust2": T(0, 4), "dust_index": T(-1, 0.4),
          "duste_qpah": T(0.5, 4.5)},       # shared: one PAH fraction for the galaxy
    init={"logmass": logmass_init, "zred": zred, "logzsol": -0.5, "dust2": 0.3,
          "dust_index": -0.3, "duste_qpah": 2.5})
```

`duste_qpah` is the first `duste_*` parameter worth freeing, because the PAH features dominate bands such as W3. With only one or two mid-IR bands, keep `duste_umin` and `duste_gamma` fixed; the mid-IR images have large PSFs and cover the galaxy with a handful of pixels, so they constrain galaxy-wide values rather than maps.

The emulator's wavelength grid ends at 30 µm in the rest frame, so a band redward of 30 µm × (1 + z) sees no model flux at all. Leave such bands out, or check that they fall inside the grid. The emulator's `wave_range` option, which trims the grid, should not be used together with `DustEmission`: the absorbed luminosity is integrated over the grid, and trimming the UV would lose most of it.

`DustEmission` can be swapped for another energy-balanced model: `Casey12()` (a modified blackbody plus a mid-IR power law, with `dust_temp`, `dust_beta`, `alpha_mir`; no PAH features), or `TwoComponentDust()`, where the energy absorbed in birth clouds heats warm dust and the energy absorbed in the diffuse ISM heats cold dust, so the warm-to-cold balance follows the attenuation. With `SSPStars` (section 7) the stellar grid extends well beyond 30 µm.

## 4. A galaxy with an AGN

For an AGN, the torus (`AGNTorus`) adds mid-IR emission and the accretion disk (`AGNDisk`) adds a blue point-like component. Both are normalised relative to the galaxy here: `fagn` is the torus luminosity as a fraction of the stellar bolometric luminosity (FSPS's definition), and `fagn_bbb` is the disk's L_ν at 5500 Å relative to the dust-free galaxy. `AGNLines("disk")` adds narrow lines with fixed ratios, scaled to the disk.

```python
sm = SpectralModel(
    [SpeculatorContinuum(MODEL_DIR, intrinsic=True, max_resolution=500),
     NebularLines(),
     AGNTorus("fagn"),
     AGNDisk(normalization="galaxy_5500"),
     AGNLines(normalization="disk"),
     DustAttenuation("kc13"),
     DustEmission()],
    param_ties={"gas_logz": "logzsol"})

shared, spatial = sm.scene_configs(
    spatial=["logmass", "logzsol", "logsfr_ratios", "dust2", "fagn", "fagn_bbb"],
    free={"logmass": T(4, 12), "logzsol": T(-1.98, 0.19), "logsfr_ratios": T(-5, 5),
          "dust2": T(0, 4), "dust_index": T(-1, 0.4),
          "fagn": T(0, 3), "fagn_bbb": T(0, 2)},
    init={"logmass": logmass_init, "zred": zred, "logzsol": -0.5, "dust2": 0.3,
          "dust_index": -0.3, "fagn": 0.01, "fagn_bbb": 0.01})

spatial_priors = [
    GMRFPrior(smoothing={"logmass": 190, "logzsol": 55, "logsfr_ratios": 120}),
    RadialAGNPrior(r_scale=2.0, param_names=["fagn", "fagn_bbb"]),
]
```

The AGN parameters are spatial so that the fit can place the AGN light, and the radial prior keeps them near the grid centre: at a distance r (in model pixels) it acts as a Gaussian of width `r_scale / r` on each amplitude, pulling it towards the lower bound of its prior (zero here). If the nucleus is not at the centre of the grid, give its position, e.g. `RadialAGNPrior(r_scale=2.0, param_names=[...], center=observation_to_model_pixel(peak_yx, obs, grid))`, or add `extra_shared=agn_center_config(yx)` to `scene_configs` and pass `center=("agn_yc", "agn_xc")` (with `half_width=` to fit the position as well). Choose `r_scale` near the PSF's half-width in model pixels, since the AGN is a point source smeared only by the PSF. The prior suits linear amplitudes where zero means "no AGN"; that is why `fagn_bbb` is used rather than a log parameter, and why the bounds start at 0 here (the torus and disk modules accept 0, unlike the stock emulator's `fagn` input). `agn_tau` stays shared and fixed at 20; with good mid-IR coverage it can be freed as a shared parameter within 5–150.

For a galaxy without an AGN, leave the AGN modules out altogether: every continuum channel costs time in each gradient. A type-1 nucleus with broad lines is in section 8.

## 5. Reproducing a fit with the emulator's own dust

Earlier fits used the stock network with dust, dust emission and the torus built in. That set-up is still available, and with `NebularLines` it now has emission lines:

```python
sm = SpectralModel([SpeculatorContinuum(MODEL_DIR, max_resolution=500),
                    NebularLines(),
                    DustAttenuation("kc13")],
                   param_ties={"gas_logz": "logzsol"})
```

Here `dust2` (which has no default in this mode, so it needs an `init` or a prior), `dust_index`, `dust_ratio`, `fagn` and `agn_tau` go into the network, and `DustAttenuation` applies the same values to the lines only. Their training ranges are then hard limits: `dust2` 0–4, `dust_index` −1–0.4, `dust_ratio` 0–2, `fagn` 1e-5–3, `agn_tau` 5–150. Starting values have to sit inside them, e.g. `fagn` at 1e-3 with `T(1e-5, 3)`. The IR spectrum is whatever the network learned; the intrinsic set-up of section 3 follows FSPS much more closely in the mid-IR.

A legacy `JaxSpeculatorBasis` can still be passed as `sps`; it behaves like this set-up without `NebularLines`. Fits made with it before this version are not directly comparable to new ones: it used to multiply `logzsol` and `gas_logz` by ln 10 before they entered the network, so those fits used more extreme metallicities than their parameter values say. Older versions of the code also had the flux normalisation wrong (see [MODULAR_SPECTRAL_MODEL.md](MODULAR_SPECTRAL_MODEL.md#behaviour-changes-for-existing-code)).

## 6. Other ways to link parameters

A tie can be any function of the other parameters, for example a fixed offset between gas-phase and stellar metallicity:

```python
sm = SpectralModel([...], param_ties={"gas_logz": lambda p, xp: p["logzsol"] - 0.2})
```

The function receives the per-pixel parameters in `p` and must use `xp` (numpy or jax.numpy) for any array operation, so that it works in both backends.

The nebular emission normally follows the emulator's SFR over the last 20 Myr. To fit the nebular SFR separately, for example when narrow-band images of Hα are available, make it a parameter of its own:

```python
from prospect.spectral import param_quantity

sm = SpectralModel([SpeculatorContinuum(MODEL_DIR, intrinsic=True, max_resolution=500),
                    NebularLines(), DustAttenuation("kc13"),
                    param_quantity("sfr_young", "log_sfr_young", log=True)],
                   ties={"sfr_young": "from:log_sfr_young"},
                   param_ties={"gas_logz": "logzsol"})
```

`log_sfr_young` (log10 M⊙/yr) is then an ordinary parameter that can be spatial and free. See [MODULAR_SPECTRAL_MODEL.md](MODULAR_SPECTRAL_MODEL.md#untying-a-link) for scoping such links to a single component.

## 7. Exact FSPS stars and other star formation histories

`SSPStars` replaces the emulator with a weighted sum of precomputed FSPS spectra: no emulator error, no training ranges, and a star formation history of your choice. Its tables live in `$SPASED_DATA` (default `~/.spased`). Build them once on a machine with python-fsps; each gets a `.json` record of how it was built, and an `index.json` lists them all:

```bash
export SPASED_DATA=/path/to/tables
python scripts/build_spased_data.py ssp         # every FSPS SSP: serves any SFH, redshift and prior
python scripts/build_spased_data.py nebular     # FSPS nebular tables for the same IMF
python scripts/build_spased_data.py list
```

Components find their tables by build parameters (IMF, FSPS settings, bins, redshift), and build a missing one on the spot if FSPS is importable. The Prospector-α model on exact FSPS spectra is one line:

```python
sm, shared, spatial = presets.prospector_alpha(zred=1.2)       # continuity bins, KC13, DL07, torus
model = JaxSceneModel(shared, spatial, grid)
```

Or choose the star formation history yourself:

```python
from prospect.spectral import BinnedSFH, DirichletBins, DelayedTauSFH
from prospect.spectral.builders.fsps import resolve_nebular

neb = resolve_nebular()
stars = SSPStars(basis="ssp", sfh=DelayedTauSFH())             # tage, tau (Gyr)
# stars = SSPStars(basis="ssp", sfh=BinnedSFH("zred", nbins=7))              # bins follow a free zred
# stars = SSPStars(basis="ssp", sfh=BinnedSFH(my_agebins, bins=DirichletBins(5)))
# stars = SSPStars(basis="bins", zred=zred)                                    # exact FastStepBasis

sm = SpectralModel([stars, NebularLines(table=neb["lines"]), NebularContinuum(table=neb["cont"]),
                    DustAttenuation("kc13")],
                   param_ties={"gas_logz": "logzsol"})
shared, spatial = sm.scene_configs(
    spatial=["logmass", "logzsol", "tage", "tau", "dust2"],
    free={"logmass": T(4, 12), "logzsol": T(-2.0, 0.4), "tage": T(0.1, 5.0),
          "tau": T(0.1, 10.0), "dust2": T(0, 4)},
    init={"logmass": logmass_init, "zred": zred, "logzsol": -0.5, "tage": 2.0,
          "tau": 1.0, "dust2": 0.3})
```

The SSP table depends only on the FSPS set-up, not on the SFH, the redshift or the priors. Keep the `logzsol` prior inside FSPS's metallicity grid (about −2.5 to +0.5 for MIST), and `tage` below the age of the universe at `zred` (star formation before the Big Bang is cut). `basis="bins"` is the one mode with a table per set of bins and redshift, and needs `zred` fixed.

## 8. A type-1 AGN: broad lines and the broad-line region

A nucleus with broad lines also shows the broad-line region's Balmer continuum and Fe II. Normalised absolutely to the disk, the disk luminosity is the one spatial AGN amplitude, and everything else scales with it:

```python
sm = SpectralModel(
    [SpeculatorContinuum(MODEL_DIR, intrinsic=True, max_resolution=500),
     NebularLines(),
     AGNDisk(),                          # log_lagn_5500 = log10 lambda L_lambda(5500 A) / Lsun
     AGNLines(normalization="disk"),     # narrow lines: log_hbeta_to_l5500
     AGNBroadLines(),                    # broad lines: log_lhbeta_broad_to_l5500, width agn_blr_fwhm
     AGNTorus("disk"),                   # L_torus = agn_cf x L_disk
     DustAttenuation("kc13"),
     DustEmission()],
    param_ties={"gas_logz": "logzsol"})

shared, spatial = sm.scene_configs(
    spatial=["logmass", "logzsol", "logsfr_ratios", "dust2", "log_lagn_5500"],
    free={"logmass": T(4, 12), "logzsol": T(-1.98, 0.19), "logsfr_ratios": T(-5, 5),
          "dust2": T(0, 4), "log_lagn_5500": T(3, 12),
          "log_hbeta_to_l5500": T(-4, -1), "log_lhbeta_broad_to_l5500": T(-3, -1)},
    init={"logmass": logmass_init, "zred": zred, "logzsol": -0.5, "dust2": 0.3,
          "log_lagn_5500": 4.0, "log_hbeta_to_l5500": -2.5, "log_lhbeta_broad_to_l5500": -2.0})

spatial_priors = [
    GMRFPrior(smoothing={"logmass": 190, "logzsol": 55, "logsfr_ratios": 120}),
    RadialAGNPrior(r_scale=2.0, param_names=["log_lagn_5500"], off_values={"log_lagn_5500": 3.0}),
]
```

The broad and narrow Hβ normalisations are separate shared parameters, so their ratio is fitted rather than fixed. To put a prior on the ratio itself, add `bl_nl_param()` to the components: it replaces `log_lhbeta_broad_to_l5500` with `log_bl_nl`, the log of broad over narrow Hβ. The broad lines are seen through the same screens as the disk, so a large `dust4` hides the disk and broad lines together (a type-2 nucleus) and leaves the narrow lines. The line width `agn_blr_fwhm` (km/s, shared) matters for broadband photometry only where a broad line falls near a filter edge or in a medium band. `AGNBalmerContinuum()` adds the Balmer continuum (`log_balmer_to_l5500`), and `AGNFeII("feii_table")` an Fe II template built from a file you download (`build_spased_data.py feii --file ... --name feii_table`).

Two copies of any component can have separate parameters with `rename_params`, e.g. separate UV and optical Fe II amplitudes: `AGNFeII("feii_opt", channel="agn_feii_opt", name="agn_feii_opt").rename_params({"log_lfeii_to_l5500": "log_lfeii_opt_to_l5500"})`.

## 9. Your own spatial prior

A spatial prior is a subclass of `prospect.priors.SpatialPrior` with a `log_prior` method written in JAX. For example, a linear radial metallicity gradient with scatter:

```python
import jax.numpy as jnp
from prospect.priors import SpatialPrior

class MetallicityGradientPrior(SpatialPrior):
    def __init__(self, z0=0.0, slope=-0.02, sigma=0.3):
        self.z0, self.slope, self.sigma = z0, slope, sigma

    def log_prior(self, theta, theta_index, spatial_param_names,
                  spatial_n_per_pixel, n_y, n_x, config_dict=None):
        z = self.field(theta, theta_index, "logzsol", 1, n_y, n_x)[..., 0]
        y, x = jnp.mgrid[:n_y, :n_x]
        r = jnp.hypot(y - (n_y - 1) / 2, x - (n_x - 1) / 2)       # model pixels
        return -0.5 * jnp.sum(((z - self.z0 - self.slope * r) / self.sigma)**2)

spatial_priors = [GMRFPrior(smoothing=smoothing), MetallicityGradientPrior()]
```

Pass the same list to every fitting function. To add it to the library, put it in `prospect/priors/<name>_prior.py` and export it from `prospect/priors/__init__.py`, next to `gmrf_prior.py` and `agn_prior.py`.

## 10. Working with the results

### Parameter maps from the samples

`result["samples"]` has shape `(n_samples, ndim)`, in physical units, and `model.theta_index` gives each parameter's slice. Spatial parameters are stored pixel by pixel, so they reshape directly into maps:

```python
samples = result["samples"]
idx = model.theta_index
ny, nx = grid.n_y, grid.n_x

logmass = samples[:, idx["logmass"]].reshape(-1, ny, nx)
dust2 = samples[:, idx["dust2"]].reshape(-1, ny, nx)
sfr_ratios = samples[:, idx["logsfr_ratios"]].reshape(-1, ny, nx, 6)

logmass_med = np.median(logmass, axis=0)
logmass_err = 0.5 * np.diff(np.percentile(logmass, [16, 84], axis=0), axis=0)[0]
dust_index = np.median(samples[:, idx["dust_index"]])     # a shared parameter
```

`logmass` is the mass *formed* in each pixel; the surviving stellar mass is lower by the mass returned to the gas by evolved stars.

### Star formation rate maps

The SFR in each age bin follows from `logmass` and `logsfr_ratios` through the continuity SFH. The same functions the model uses give it for every sample and pixel at once:

```python
from prospect.spectral import zred_to_agebins, continuity_ln_sfrs

agebins = zred_to_agebins(zred, 7)                        # (7, 2), log10(yr); bin 0 is 0-30 Myr
ln_sfr = continuity_ln_sfrs(logmass.reshape(-1), sfr_ratios.reshape(-1, 6), agebins)
sfr = np.exp(ln_sfr).reshape(-1, ny, nx, 7)               # Msun/yr per pixel, per bin

sfr_recent = np.median(sfr[..., 0], axis=0)               # SFR over the last 30 Myr
```

For the SFR averaged over the last 100 Myr, weight the first two bins (0–30 and 30–100 Myr) by their durations:

```python
dt = 10**agebins[:2, 1] - 10**agebins[:2, 0]              # years (the first bin's "0" edge is 1 yr)
sfr_100 = np.median((sfr[..., :2] * dt).sum(-1) / dt.sum(), axis=0)
```

### Model images and residuals

```python
theta_med = np.median(samples, axis=0)
model_images, _ = model.predict(theta_med, obs_list, sm)
for obs, im in zip(obs_list, model_images):
    chi = (obs.flux - np.asarray(im)) / obs.uncertainty
    print(obs.filter_name, np.sqrt(np.mean(chi[obs.mask]**2)))
```

### Spectra and derived quantities of the pixels

After setting the model's parameters, the spectral model can be evaluated on its own. This gives the rest-frame spectrum of every pixel and the physical quantities the components pass to each other, such as the recent SFR or the dust mass:

```python
model.set_parameters(theta_med)
out = sm.evaluate(model.params, n_pix=grid.n_pix)
lnu = out.lnu.reshape(ny, nx, -1)                     # rest-frame L_nu [Lsun/Hz], lines not included
sfr_young = out.quantities["stellar.sfr_young"]       # (n_pix, 2): mean SFR in 0-10 and 10-20 Myr
# with DustEmission in the model:
# log_mdust = out.quantities["dust_emission.log_dust_mass"]

wave, spec = sm.spectrum(model.params, n_pix=grid.n_pix)   # continuum + lines drawn as Gaussians
```

`sm.describe()` lists every quantity each component provides; they appear in `out.quantities` as `"<component>.<quantity>"`.

### SEDs of a pixel or an aperture

The scene model extracts observed-frame spectra and photometry directly, in maggies:

```python
sed = model.pixel_sed(theta_med, obs_list, sm, pixel=(20, 20))           # the model pixel itself
ap = model.aperture_sed(theta_med, obs_list, sm, pixel=(20, 20), radius=0.3)
print(ap["phot_model"], ap["phot_obs"], ap["phot_unc"])

# one spectrum per emitter of sm, attenuated; stellar age ranges from FSPS
from prospect.sources.fsps_components import ProspectorAlphaComponents
from prospect.plotting.sed import plot_scene_components
comp = model.component_sed(theta_med, sm, pixel=(20, 20), radius=0.3,
                           observations=obs_list,
                           age_ranges=[(0, 1e8), (1e8, 14e9)],
                           age_model=ProspectorAlphaComponents())
print(comp["components"])        # e.g. ['stellar', 'nebular_lines', 'agn_disk', ...]
plot_scene_components(comp, components=["SpeculatorContinuum", "NebularLines", "AGNDisk"])
```

`pixel_sed` gives the pixel's own spectrum before the PSF. `aperture_sed` gives the model and observed photometry in a circular aperture (radius in arcseconds), with the model seen through each band's PSF and pixel grid, so `phot_model` and `phot_obs` can be compared directly. `ap["spectrum"]` is the model's own spectrum summed over the aperture, and its filter projection is `ap["phot_intrinsic"]`; for an aperture that contains the PSF's spread the two photometries agree closely. Emission lines are drawn into the wavelength bins of the model, so the synthetic photometry of these spectra agrees with the fit's. `component_sed` splits the spectrum into the model's emitters, which add up to the total; the optional age ranges are recomputed with FSPS (python-fsps). `components=` of `plot_scene_components` takes component names or emitter classes. The plotting helpers in `prospect.plotting.sed` draw all three.

## 11. Speed

A few settings make most of the difference:

- `max_resolution=500` on the stellar component (see section 2). Without it the optical network samples at 0.9 Å, far finer than photometry needs; `SSPStars` takes the same option.
- A model grid no finer than about half the PSF FWHM. Cost and the number of parameters both scale with the number of model pixels.
- Only the modules the data can see. Every continuum channel (young and old stars, dust emission, torus, disk) is a full `n_pix × n_wave` array in the forward and backward pass; emission lines are cheap.
- Small image cutouts. The PSF convolutions grow with the image size, and the largest images often dominate `profile_forward_model`.
- The fast mass-matrix estimator. `estimate_gn_block_diag_imm_fast` needs one backward pass per filter; its one-time spatial-response step can be made to use less memory with a smaller `w_chunk`.

Measured costs of the different set-ups are in [MODULAR_SPECTRAL_MODEL.md](MODULAR_SPECTRAL_MODEL.md#speed).
