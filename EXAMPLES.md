# Worked examples

These examples show how to set up Prospector 2D fits for a few common situations. The first one goes through a complete fit step by step; the later ones start from it and only show what changes. The [README](README.md) has the reference material they rely on: the [parameter tables](README.md#model-parameters), how [priors](README.md#priors) are treated, and the rules for [multi-resolution images](README.md#multi-resolution-images). The spectral components themselves are described in [MODULAR_SPECTRAL_MODEL.md](MODULAR_SPECTRAL_MODEL.md).

All examples use the JAX scene model and NUTS, and assume these imports:

```python
import numpy as np
from prospect.models import JaxSceneModel, PixelGrid, priors, initialize_logmass_from_image
from prospect.models.spatial_priors import GMRFPrior, RadialAGNPrior
from prospect.observation import ImageObservation
from prospect.spectral import (SpectralModel, SpeculatorContinuum, NebularLines,
                               DustAttenuation, DustEmission, AGNTorus, AGNDisk, AGNLines)
from prospect.fitting import run_jax_nuts, profile_forward_model, diagnose_posterior

MODEL_DIR = "speculator/trained_models/prospector_alpha"
T = lambda lo, hi: priors.TopHat(mini=lo, maxi=hi)
```

`T` is only a short name for a top-hat prior. Since the JAX posterior uses only the bounds of a prior, top-hats are the natural choice everywhere.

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
    zeropoint=25.95)
```

When a filter is not in sedpy's library, build a sedpy `Filter` from its transmission curve and pass that instead of a name:

```python
from sedpy.observate import Filter

wave, trans = np.loadtxt("filters/Roman_WFI.F158.dat", unpack=True)   # Angstrom, transmission
roman_f158 = Filter("roman_f158", data=(wave, trans))
obs_f158 = ImageObservation(flux=..., uncertainty=..., mask=..., filter_name=roman_f158,
                            psf=..., pixel_scale=0.11, model_pixel_scale=grid.pixel_scale)
```

Finally, run `rectify()` on every observation (it also masks non-finite pixels and pixels with non-positive uncertainty) and check that every image covers the model's field. The model image is resampled to each image's shape, so a cutout that covers a different area silently distorts the fluxes.

```python
obs_list = [obs_f435w, obs_f606w, obs_f814w, obs_f125w, obs_f160w]
[obs.rectify() for obs in obs_list]

for obs in obs_list:
    ny, nx = obs.flux.shape
    assert np.isclose(nx * obs.pixel_scale, grid.n_x * grid.pixel_scale, rtol=0.02), obs.name
    assert np.isclose(ny * obs.pixel_scale, grid.n_y * grid.pixel_scale, rtol=0.02), obs.name
```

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

- `zred` stays fixed. The JAX scene model computes the continuum filter matrix at the initial redshift, and the stock emulator was trained for 0.5 < z < 2.5.
- The starting values sit inside the bounds (`dust2` at 0.3, not 0), because each bound is a steep soft barrier.
- `dust_ratio`, `gas_logu`, `dust1_index` and the rest keep their defaults, which are the Prospector-α values.

### Spatial priors

The GMRF prior ties neighbouring pixels together. The difference between neighbours is roughly Gaussian with σ = 1/√λ, which gives a way to choose λ: here mass may change by about 0.2 dex from one pixel to the next, metallicity by about 0.1 dex, and each SFR ratio by about 0.3. Dust is left unsmoothed.

```python
spatial_priors = [GMRFPrior(smoothing={"logmass": 25, "logzsol": 100, "logsfr_ratios": 10})]
```

### Checks before sampling

```python
timings = profile_forward_model(model, obs_list, sm)
info = diagnose_posterior(model, obs_list, sm, spatial_priors=spatial_priors)
```

The profile shows where the time goes in one evaluation (often the spectral model and the PSF convolutions of the largest images). The diagnostics should show a finite log-posterior, no non-finite gradients, and reduced χ² values that are large but not absurd at the starting point. A reduced χ² of 10⁴ or more usually means a unit problem: a missing or wrong zeropoint, or images in different flux units.

### Sampling

```python
warmup, t_warm = run_jax_nuts(obs_list, model, sm, spatial_priors=spatial_priors,
                              num_warmup=500, warmup_only=True)
print(f"step size {float(warmup['step_size']):.2e}, warmup took {t_warm / 60:.1f} min")

result, t_prod = run_jax_nuts(obs_list, model, sm, spatial_priors=spatial_priors,
                              num_samples=1000, warmup_result=warmup)
print(f"{result['divergences'].sum()} divergences, "
      f"mean acceptance {result['acceptance_rate'].mean():.2f}")
```

A very small adapted step size (below about 1e-4) usually points to a badly scaled or unconstrained direction. `diagnose_posterior` shows which parameter group has the largest gradients; tightening its bounds, smoothing it, or fixing it are the usual remedies. [Section 7](#7-working-with-the-results) shows what to do with `result`.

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
    GMRFPrior(smoothing={"logmass": 25, "logzsol": 100, "logsfr_ratios": 10}),
    RadialAGNPrior(r_scale=2.0, param_names=["fagn", "fagn_bbb"]),
]
```

The AGN parameters are spatial so that the fit can place the AGN light, and the radial prior keeps them near the grid centre: at a distance r (in model pixels) it acts as a Gaussian of width `r_scale / r` on each amplitude, pulling it towards zero. This only makes sense when the nucleus sits at the centre of the grid, so centre the cutouts on it. Choose `r_scale` near the PSF's half-width in model pixels, since the AGN is a point source smeared only by the PSF. The prior suits linear amplitudes where zero means "no AGN"; that is why `fagn_bbb` is used rather than a log parameter, and why the bounds start at 0 here (the torus and disk modules accept 0, unlike the stock emulator's `fagn` input). `agn_tau` stays shared and fixed at 20; with good mid-IR coverage it can be freed as a shared parameter within 5–150.

For a galaxy without an AGN, leave the AGN modules out altogether: every continuum channel costs time in each gradient.

## 5. Reproducing a fit with the emulator's own dust

Earlier fits used the stock network with dust, dust emission and the torus built in. That set-up is still available, and with `NebularLines` it now has emission lines:

```python
sm = SpectralModel([SpeculatorContinuum(MODEL_DIR, max_resolution=500),
                    NebularLines(),
                    DustAttenuation("kc13")],
                   param_ties={"gas_logz": "logzsol"})
```

Here `dust2` (which has no default in this mode, so it needs an `init` or a prior), `dust_index`, `dust_ratio`, `fagn` and `agn_tau` go into the network, and `DustAttenuation` applies the same values to the lines only. Their training ranges are then hard limits: `dust2` 0–4, `dust_index` −1–0.4, `dust_ratio` 0–2, `fagn` 1e-5–3, `agn_tau` 5–150. Starting values have to sit inside them, e.g. `fagn` at 1e-3 with `T(1e-5, 3)`. The IR spectrum is whatever the network learned; the intrinsic set-up of section 3 follows FSPS much more closely in the mid-IR.

A legacy `JaxSpeculatorBasis` can still be passed as `sps`; it behaves like this set-up without `NebularLines`. Note that the flux normalisation was corrected after the earlier fits (the network outputs L_ν per solar mass, not L_λ), so masses from those fits are about 2 dex too low and are not directly comparable.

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

## 7. Working with the results

### Parameter maps from the samples

`result["samples"]` has shape `(n_samples, ndim)`, and `model.theta_index` gives each parameter's slice. Spatial parameters are stored pixel by pixel, so they reshape directly into maps:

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

## 8. Speed

A few settings make most of the difference:

- `max_resolution=500` on the emulator (see section 2). Without it the optical network samples at 0.9 Å, far finer than photometry needs.
- A model grid no finer than about half the PSF FWHM. Cost and the number of parameters both scale with the number of model pixels.
- Only the modules the data can see. Every continuum channel (young and old stars, dust emission, torus, disk) is a full `n_pix × n_wave` array in the forward and backward pass; emission lines are cheap.
- Small image cutouts. The PSF convolutions grow with the image size, and the largest images often dominate `profile_forward_model`.

Measured costs of the different set-ups are in [MODULAR_SPECTRAL_MODEL.md](MODULAR_SPECTRAL_MODEL.md#speed).
