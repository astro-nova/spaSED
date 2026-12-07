# Worked examples

These examples show how to set up spaSED fits for a few common situations. The first one goes through a complete fit step by step, with exact FSPS stars (`SSPStars`) and a delayed-τ star formation history in every pixel, the default set-up; the later ones start from it and only show what changes. The [README](README.md) has the reference material they rely on: the [stellar component](README.md#stars-from-fsps-tables-sspstars), the [parameter tables](README.md#model-parameters), how [priors](README.md#priors) are treated, and the rules for [multi-resolution images](README.md#multi-resolution-images). The spectral components themselves are described in [MODULAR_SPECTRAL_MODEL.md](MODULAR_SPECTRAL_MODEL.md).

All examples use the JAX scene model, and assume these imports:

```python
import numpy as np
from spased import priors
from spased.models import Model, PixelGrid
from spased.priors import ContinuityPrior, RadialDecayPrior
from spased.observation import ObservationSet
from spased.spectral import (ModelComponents, SSPStars, DelayedTauSFH, SpeculatorContinuum, presets,
                             NebularLines, NebularContinuum, DustAttenuation, DustEmission,
                             AGNTorus, AGNDisk, AGNLines, AGNBroadLines, age_of_universe_yr)
from spased.fitting import (BasicConfig, SamplingConfig, PipelineConfig, prepare_model,
                            fit_integrated, initialize_model, warmup, explore, sample,
                            profile_forward_model, diagnose_posterior)

T = lambda lo, hi: priors.TopHat(mini=lo, maxi=hi)
MODEL_DIR = "/path/to/speculator/trained_models/prospector_alpha"   # only for the emulator (section 6)
```

`T` is only a short name for a top-hat prior, which suits parameters with physical or grid limits. Other prior shapes (`Normal`, `StudentT`, `ClippedNormal`, `LogUniform`, `LogNormal`, `Beta`) work as well; the README's [priors section](README.md#priors) explains how they are handled. All priors, the per-parameter distributions and the spatial priors, live in the `spased.priors` package.

## 1. Preparing the images

### The model grid

The model grid defines the field that is fitted and the resolution of the parameter maps. Its pixels should be about half the FWHM of the sharpest PSF, and there is little to gain from going finer: the number of free parameters grows with the number of model pixels, and so does the cost of each gradient. For HST WFC3/IR (FWHM ≈ 0.18") a 0.06–0.09" grid is reasonable; for ground-based seeing of 0.7" a grid of 0.3" is plenty.

```python
grid = PixelGrid(n_x=40, n_y=40, pixel_scale=0.05)     # a 2" x 2" field
```

### The `ObservationSet`

An `ObservationSet` holds every band at its native resolution: the image as flux **per pixel**, its 1-sigma uncertainty in the same units, the PSF on the image's pixels (or supersampled), the filter and the pixel scale. It needs no model grid; the model-grid observations are prepared from it when the model exists. Each band's centre is given as `spatial_offset=(dy, dx)` (arcsec) from the declared common centre (zero for aligned cutouts). The mask uses `True` for excluded pixels; pixels with non-finite values or non-positive uncertainty are excluded too, and both reasons are kept.

```python
obs = ObservationSet()
obs.add_band(name="f160w", image=f160w_sci, uncertainty=f160w_err,
             mask=~np.isfinite(f160w_sci), filter="wfc3_ir_f160w",
             psf=f160w_psf, psf_supersampling=2,   # PSF sampled at twice the image resolution
             pixel_scale=0.1, flux_unit="counts", zeropoint=25.95,
             error_floor=0.02)                     # 2% systematic floor on the uncertainties
```

`flux_unit` is one of `"counts"`, `"counts/s"` (both need the AB `zeropoint` of those units), `"maggies"`, `"nanomaggies"`, `"Jy"`, `"mJy"`, `"uJy"`, `"nJy"`; flux and uncertainty are converted exactly once. Surface-brightness images must be converted to flux per pixel first. The error floor adds 2% of each pixel's flux to its uncertainty in quadrature, once, when the model-grid observations are prepared (the original uncertainty is kept). Stellar population models, filter curves and flux calibrations are not better than a few per cent, so pixels with a signal-to-noise far above 50 would otherwise be fitted more tightly than the model can support (with an emulator, its own error adds to this). The floor also keeps float32 sampling comfortable. It does not describe correlated noise or a band-wide calibration error.

When a filter is not in sedpy's library, build a sedpy `Filter` from its transmission curve and pass that instead of a name:

```python
from sedpy.observate import Filter

wave, trans = np.loadtxt("filters/Roman_WFI.F158.dat", unpack=True)   # Angstrom, transmission
roman_f158 = Filter("roman_f158", data=(wave, trans))
obs.add_band(name="f158", image=..., uncertainty=..., psf=..., filter=roman_f158,
             pixel_scale=0.11, flux_unit="nJy")
```

```python
obs.plot_thumbnails()     # AB mag and S/N per pixel per band, PSF FWHM, total magnitudes
obs.plot_psfs()
obs.plot_sed(rest_frame=False)   # whole-image photometry: a preview only (rest frame: zred=)
```

The scene model checks the geometry when the observations are prepared: each image must cover exactly the model's footprint. If an image deliberately covers a different area (a model halo around the data, or a cropped image), pass `allow_partial_overlap=True`. The current geometry supports aligned axes and offsets, not rotations or distortions, and the likelihood assumes independent Gaussian pixel noise.

## 2. Optical to near-IR imaging of a star-forming galaxy

This is the basic set-up: HST-like imaging from the rest-frame UV to the near-IR, a galaxy without an AGN, and no mid-IR data. The stars are exact FSPS spectra with a delayed-τ star formation history, SFR ∝ t e^(−t/τ), whose age `tage` and timescale `tau` vary from pixel to pixel.

### The FSPS tables

`SSPStars` reads a table of FSPS spectra (the nebular modules read tables shipped with the package, for the default Chabrier IMF). It is built once, on a machine with python-fsps and `$SPS_HOME`, into `$SPASED_DATA` (default `~/.spased`):

```bash
export SPASED_DATA=/path/to/tables
python scripts/build_spased_data.py ssp         # every FSPS SSP: serves any SFH, redshift and prior
python scripts/build_spased_data.py list
```

The fit only reads the tables, so the GPU machine needs neither FSPS nor `$SPS_HOME`; copy `$SPASED_DATA` there. Components find their tables by build parameters (IMF, FSPS settings), not by name, and build a missing one on the spot if FSPS is importable. The SSP table depends only on the FSPS set-up, so this one build serves every example below except the exact Prospector-α basis of section 5.

### The spectral model

`SSPStars` provides the dust-free stars, `NebularLines` and `NebularContinuum` add the nebular emission (the FSPS tables are purely stellar), and `DustAttenuation` applies birth-cloud dust to the young stars and their nebular emission and diffuse dust to everything. Without mid-IR data there is no need for dust emission; the bands never see it.

```python
sm = ModelComponents(
    [SSPStars(basis="ssp", sfh=DelayedTauSFH(), max_resolution=500),
     NebularLines(),                     # shipped FSPS nebular tables (Chabrier IMF)
     NebularContinuum(),
     DustAttenuation("kc13")],
    param_ties={"gas_logz": "logzsol"})
print(sm.describe())
```

`basis="ssp"` uses a table of every FSPS single stellar population, which any star formation history can be built from; `DelayedTauSFH()` adds the parameters `tage` and `tau`. `max_resolution=500` averages the table's spectra into bins no narrower than λ/500 once, before the fit, which leaves broadband photometry essentially unchanged and makes the stellar component correspondingly cheaper. The nebular emission follows the stars' SFR over the last 20 Myr. The tie makes the gas-phase metallicity follow the stellar metallicity in every pixel, since broadband images barely constrain it on its own. `describe()` prints the table `SSPStars` read, how the components are linked, and every parameter with its default; that list is worth reading once for each new set-up.

### Parameters

`Model(components, params, grid, ...)` takes one entry per parameter you want to change (`ModelComponents.scene_configs` turns them into the scene model's shared and spatial configs), with up to four settings:

- `spatial`: `True` for one value per pixel; otherwise (the default) one value for the whole galaxy.
- `free`: `True` to fit it; otherwise it is fixed. It defaults to `True` when a `prior` is given.
- `prior`: the prior of a free parameter.
- `init`: its starting value, or its value if fixed; a map for a spatial parameter.

Parameters you leave out are shared and fixed at their defaults.

```python
zred = 1.2
tuniv = age_of_universe_yr(zred) / 1e9          # 5.19 Gyr

params = {
    "logmass":    {"spatial": True, "free": True, "prior": T(4, 12), "init": 8.0},
    "logzsol":    {"spatial": True, "free": True, "prior": T(-1.98, 0.19), "init": -0.5},
    "tage":       {"spatial": True, "free": True, "prior": T(0.1, tuniv),   # Gyr since star
                   "init": 0.5 * tuniv},                                    # formation began
    "tau":        {"spatial": True, "free": True, "prior": T(0.1, 10), "init": 1.0},  # Gyr
    "dust2":      {"spatial": True, "free": True, "prior": T(0, 4), "init": 0.3},
    "dust_index": {"free": True, "prior": T(-1, 0.4), "init": -0.3},  # one value for the galaxy
    "zred":       {"init": zred},                                     # shared and fixed
}
```

The free `init` values are provisional (finite and inside the priors) until the initialization stage replaces them; fixed `init` values are the model's actual values.

A few things about the choices here:

- `zred` stays fixed here, as it usually is for a galaxy with a known redshift. With `basis="ssp"` it can be free: the filter weights are then recomputed as it moves, and the start of star formation is cut at the age of the universe at each redshift.
- The `tage` prior ends at the age of the universe. Beyond it the star formation history is cut, so the model stops changing and the gradient vanishes. The delayed-τ SFH starts from zero SFR, so the model changes smoothly with `tage`, which is what makes it the recommended parametric history for gradient-based fitting (the exponential and constant ones switch on at full strength and change with `tage` only in small steps).
- `tage` and `tau` are strongly degenerate within a pixel: broadband colours constrain roughly the mean stellar age and the recent SFR per unit mass, and many (`tage`, `tau`) pairs give both. The sampler's per-pixel preconditioner follows that degeneracy, and the continuity prior ties it down between neighbours.
- The FSPS metallicity grid would allow `logzsol` from −2.5 to +0.5 (MIST), but with `gas_logz` tied to it the nebular grid (−1.98 to 0.2) is the tighter limit.
- The starting values sit strictly inside the bounds (`dust2` at 0.3, not 0): a bounded parameter is sampled through a sigmoid, which only reaches its bounds at infinity.
- `dust_ratio`, `gas_logu`, `dust1_index` and the rest keep their defaults, which are the Prospector-α values.

### Spatial priors

The continuity prior ties neighbouring pixels together. Each width is in the parameter's own units: the difference between neighbours is penalised with a Gaussian of that width. Here mass may change by about 0.1 dex from one pixel to the next, metallicity by about 0.05 dex, `tage` by about 0.2 Gyr and `tau` by about 0.5 Gyr. Dust is left unsmoothed. A parameter can have at most one spatial prior.

```python
spatial_priors = [ContinuityPrior(pixel_sigma={"logmass": 0.1,     # dex
                                               "logzsol": 0.05,    # dex
                                               "tage": 0.2,        # Gyr
                                               "tau": 0.5})]       # Gyr
model = Model(sm, params, grid, spatial_priors=spatial_priors)
print(model.ndim)          # 5 per pixel + 1 shared = 8001 for 40 x 40
```

### Checks before fitting

```python
obs_list = obs.prepare(grid)                 # the model-grid observations
timings = profile_forward_model(model, obs_list, sm)
info = diagnose_posterior(model, obs_list, sm, spatial_priors=spatial_priors)
```

The profile shows where the time goes in one evaluation (often the spectral model and the PSF convolutions of the largest images). The diagnostics should show a finite log-posterior, no non-finite gradients, and reduced χ² values that are large but not absurd at the starting point. A reduced χ² of 10⁴ or more usually means a unit problem: a missing or wrong zeropoint, or images in different flux units.

### The fit: six stages

```python
config = PipelineConfig(
    BasicConfig(workdir="sf_galaxy", integrated_error_floor=0.02,
                integrated_prior_mapping={"logmass": T(6, 13)},   # one-zone prior on the TOTAL mass
                max_call_minutes=180, max_total_hours=10, seed=0,
                report_fields=["logmass", "tage", "dust2", "logzsol"]),
    SamplingConfig.load_default())

prepared = prepare_model(obs, model=model, workdir="sf_galaxy", emulator="build", config=config)
prepared.report()
integrated = fit_integrated(prepared)
integrated.report()
initial = initialize_model(prepared, integrated)
initial.report()
adapted = warmup(initial)
adapted.report()            # traces, numerical failures, projected hours: decide before going on
discovery = explore(adapted)
discovery.report()
fit = sample(discovery)
fit.report()
```

1. `prepare_model` validates the data and the model, builds the per-run photometry emulator (a table of each pixel's photometry; `emulator="none"` fits the full spectral model) and validates it band by band on independent states; it measures the integrated photometry over the model footprint (the floor of `BasicConfig` applied once to the sums).
2. `fit_integrated` fits the one-zone model to that photometry with dynesty, using each parameter's own prior. A per-pixel prior is not the prior of a total: `integrated_prior_mapping` gives the one-zone prior of a total amplitude (without it the per-pixel prior is used for the total, and the report says so). The report shows the SED with residuals and a weighted corner plot.
3. `initialize_model` takes the saved integrated sample with the highest likelihood, spreads its total mass over the pixels (total `logmass` 10 on 1600 pixels gives 6.8 per pixel), keeps its other values uniform, and fits the mass map to the images with all priors (everything else held). `method="custom"` takes complete arrays from the notebook instead.
4. `warmup` adapts the replica-exchange sampler (temperature ladder, step sizes, metrics, HMC trajectory lengths) from that start, freezes it and projects the cost of exploration.
5. `explore` runs the ladder, finds candidate solutions with fixed-temperature lanes, checks them with heated and held-out lanes and freezes their regions. A single candidate does not prove that no other solution exists.
6. `sample` computes the probability of each region and the weighted posterior, with stability across sampling windows and finite-sampling errors; unresolved probabilities give explicitly conditional results instead.

Every call saves its outputs (`01_model.h5` … `06_sampling.h5`, every sampling step unthinned) and resumes when called again; calling a finished stage reads its result back. Each report ends with **ready to continue**, **more work needed** or **cannot continue** and the next action. Numerical choices live in the packaged `sampling.default.yaml`; to change one, `SamplingConfig.write_default("sampling.yaml")`, edit, and `SamplingConfig.load("sampling.yaml")`.

The local tools (`run_multistart_optimize`, `prepare_sampling`, `run_jax_nuts`, `compare_chains`) remain for diagnostics. NUTS does not move between separate posterior regions and gives no relative probabilities, so they do not replace the stages above.

[Section 10](#10-working-with-the-results) shows what to do with the samples.

## 3. Adding mid-IR bands

With bands in the rest-frame mid-IR, for example WISE W3 and W4 or Spitzer MIPS 24 µm, the dust emission becomes visible and `DustEmission` should be added. It re-emits the luminosity absorbed by `DustAttenuation` with Draine & Li (2007) templates, so the total IR luminosity is fixed by energy balance and adds no free parameters. Only the shape of the IR spectrum depends on the `duste_*` parameters.

```python
sm = ModelComponents(
    [SSPStars(basis="ssp", sfh=DelayedTauSFH(), max_resolution=500),
     NebularLines(),
     NebularContinuum(),
     DustAttenuation("kc13"),
     DustEmission()],
    param_ties={"gas_logz": "logzsol"})

params_ir = dict(params,
                 duste_qpah={"free": True, "prior": T(0.5, 4.5), "init": 2.5})  # one PAH fraction
model = Model(sm, params_ir, grid, spatial_priors=spatial_priors)
```

`duste_qpah` is the first `duste_*` parameter worth freeing, because the PAH features dominate bands such as W3. With only one or two mid-IR bands, keep `duste_umin` and `duste_gamma` fixed; the mid-IR images have large PSFs and cover the galaxy with a handful of pixels, so they constrain galaxy-wide values rather than maps.

`SSPStars` covers FSPS's full wavelength grid, so bands far into the IR still see the model. The emulator of section 6 does not: its grid ends at 30 µm in the rest frame.

`DustEmission` can be swapped for another energy-balanced model: `Casey12()` (a modified blackbody plus a mid-IR power law, with `dust_temp`, `dust_beta`, `alpha_mir`; no PAH features), or `TwoComponentDust()`, where the energy absorbed in birth clouds heats warm dust and the energy absorbed in the diffuse ISM heats cold dust, so the warm-to-cold balance follows the attenuation.

## 4. A galaxy with an AGN

For an AGN, the torus (`AGNTorus`) adds mid-IR emission and the accretion disk (`AGNDisk`) adds a blue point-like component. Both are normalised relative to the galaxy here: `fagn` is the torus luminosity as a fraction of the stellar bolometric luminosity (FSPS's definition; `SSPStars` passes FSPS's own stellar L_bol to the torus), and `fagn_bbb` is the disk's L_ν at 5500 Å relative to the dust-free galaxy. `AGNLines("disk")` adds narrow lines with fixed ratios, scaled to the disk.

```python
sm = ModelComponents(
    [SSPStars(basis="ssp", sfh=DelayedTauSFH(), max_resolution=500),
     NebularLines(),
     NebularContinuum(),
     AGNTorus("fagn"),
     AGNDisk(normalization="galaxy_5500"),
     AGNLines(normalization="disk"),
     DustAttenuation("kc13"),
     DustEmission()],
    param_ties={"gas_logz": "logzsol"})

params_agn = dict(
    params,
    fagn={"spatial": True, "free": True, "prior": T(0, 3), "init": 0.01},
    fagn_bbb={"spatial": True, "free": True, "prior": T(0, 2), "init": 0.01})

spatial_priors = [
    ContinuityPrior(pixel_sigma={"logmass": 0.1, "logzsol": 0.05, "tage": 0.2, "tau": 0.5}),
    RadialDecayPrior(r_scale=2.0, param_names=["fagn", "fagn_bbb"],
                     off_values={"fagn": 0.0, "fagn_bbb": 0.0}),
]
model = Model(sm, params_agn, grid, spatial_priors=spatial_priors)
```

The AGN parameters are spatial so that the fit can place the AGN light, and the radial prior keeps them near the grid centre: at a distance r (in model pixels) it acts as a Gaussian of width `r_scale / r` on each amplitude, pulling it towards its explicit off value (zero here). It says where AGN light may appear; it is not a surface-brightness profile. If the nucleus is not at the centre of the grid, give its position in model pixels, e.g. `RadialDecayPrior(..., center=observation_to_model_pixel(peak_yx, obs_list[0], grid))`, or pass `extra_shared=radial_center_config(yx)` to `Model` and `center=("center_y", "center_x")` (with `half_width=` to fit the position as well). Choose `r_scale` near the PSF's half-width in model pixels, since the AGN is a point source smeared only by the PSF. The prior suits linear amplitudes where zero means "no AGN"; that is why `fagn_bbb` is used rather than a log parameter, and why the bounds start at 0 here (the torus and disk modules accept 0, unlike the stock emulator's `fagn` input). `agn_tau` stays shared and fixed at 20; with good mid-IR coverage it can be freed as a shared parameter within 5–150.

For a galaxy without an AGN, leave the AGN modules out altogether: every continuum channel costs time in each gradient. A type-1 nucleus with broad lines is in section 8.

## 5. Other star formation histories

The star formation history is the `sfh=` argument of `SSPStars`; everything else in the set-up stays as in section 2. The README's [SFH table](README.md#stars-from-fsps-tables-sspstars) lists all of them with their parameters.

### Continuity bins, as in Prospector-α

The nonparametric continuity SFH (Leja et al. 2019) has a constant SFR in each of a few age bins, and fits the log SFR ratios of adjacent bins. On the SSP table it is a `BinnedSFH`, with no table of its own:

```python
from spased.spectral import BinnedSFH, DirichletBins

stars = SSPStars(basis="ssp", sfh=BinnedSFH("zred", nbins=7), max_resolution=500)
# spatial: "logmass", "logzsol", "logsfr_ratios", "dust2"
# free:    "logsfr_ratios": T(-5, 5)               6 values per pixel
# continuity: "logsfr_ratios": 0.14               pixel_sigma per neighbour step
```

`"zred"` gives the Prospector-α bins (0–30 Myr, 30–100 Myr, then log-spaced to the age of the universe) for the scene's redshift, and they move with it if `zred` is free. Fixed bins are `BinnedSFH(my_agebins)` with a `(n_bins, 2)` array of log10(yr) lookback edges, youngest first; `BinnedSFH(my_agebins, bins=DirichletBins(5))` uses the Dirichlet parameterisation (`z_fraction`, with `Beta` priors) instead of the continuity one. Keep the `logsfr_ratios` prior bounded. This set-up has 9 parameters per pixel instead of 5, and is the more flexible description of bursts and quenching.

### Exactly Prospector-α

`basis="bins"` uses a table of FSPS's own spectra of each age bin, built the way Prospector's `FastStepBasis` builds them, and reproduces Prospector-α spectrum for spectrum (to float32 rounding). The table belongs to one set of bins and one redshift, which is then fixed:

```bash
python scripts/build_spased_data.py prospector-alpha --zred 1.2    # SSP grid, bin basis, nebular tables
```

```python
sm, shared, spatial = presets.prospector_alpha(zred=1.2)       # continuity bins, KC13, DL07, torus
model = Model.from_configs(shared, spatial, grid, components=sm,
                           spatial_priors=[ContinuityPrior(pixel_sigma={"logmass": 0.1,
                                                                        "logzsol": 0.05,
                                                                        "logsfr_ratios": 0.14})])

# or by hand: stars = SSPStars(basis="bins", zred=1.2, max_resolution=500)
```

The preset fits `logmass`, `logzsol`, `logsfr_ratios`, `dust2` and `dust_ratio` per pixel with the Prospector-α priors, `dust_index` as a shared parameter, and includes the torus (`agn=False` leaves it out); `spatial=`, `free=` and `init=` override its choices (a list of per-pixel names, name → prior, name → value).

### Parametric histories

```python
from spased.spectral import ExponentialSFH, ConstantSFH, BurstSFH, DoublePowerLawSFH, LogNormalSFH

stars = SSPStars(basis="ssp", sfh=DoublePowerLawSFH(), max_resolution=500)
# dpl_tau (Gyr after the Big Bang, near the peak), dpl_alpha (falling), dpl_beta (rising slope)
```

`DoublePowerLawSFH` and `LogNormalSFH` are defined in the time since the Big Bang, like Bagpipes' (Carnall et al. 2018); their slopes or widths are often best shared. `BurstSFH` puts all the mass in one burst `burst_logage` (log10 yr) ago. `ExponentialSFH` and `ConstantSFH` switch on at full strength `tage` ago, so their spectra change with `tage` only in small steps and its gradient is zero in between: with NUTS, prefer the delayed-τ SFH, or fix `tage`.

### IMF and metallicity distribution

The tables are built for the Prospector-α set-up, a Chabrier IMF, and so are the nebular tables shipped with the package. For another IMF, build the SSP and nebular tables for it and ask for them by the same FSPS parameters:

```bash
python scripts/build_spased_data.py ssp --imf-type 2        # Kroupa
python scripts/build_spased_data.py nebular --imf-type 2
```

```python
from spased.spectral.builders.fsps import resolve_nebular

kw = {"imf_type": 2}
neb = resolve_nebular(kw)                # the FSPS nebular tables for this IMF
stars = SSPStars(basis="ssp", sfh=DelayedTauSFH(), sps_kwargs=kw, max_resolution=500)
nebular = [NebularLines(table=neb["lines"]), NebularContinuum(table=neb["cont"])]
```

`SSPStars(..., zinterp="mdf")` replaces the single metallicity of each pixel by a Gaussian distribution of metallicities of width `logzsol_sigma` (dex, default 0.2). It is a different physical model, not a smoothing trick; `logzsol_sigma` is best fixed or shared.

## 6. The speculator emulator

`SpeculatorContinuum` replaces the FSPS tables with the speculator networks trained on the Prospector-α model, with its 7-bin continuity SFH. It needs the networks from a clone of the speculator repository (`MODEL_DIR`), but no FSPS tables. The emulator is accurate to a few per cent, and its inputs must stay inside the training ranges (the README's [parameter table](README.md#stars-speculatorcontinuum)); in particular it was trained for 0.5 < z < 2.5.

### Stars from the emulator, dust and nebular emission from the modules

With `intrinsic=True` the network provides only the dust-free stars, split at 10 Myr so that birth-cloud dust applies to the young ones; everything else comes from the modules, as with `SSPStars`:

```python
sm = ModelComponents(
    [SpeculatorContinuum(MODEL_DIR, intrinsic=True, max_resolution=500),
     NebularLines(),
     DustAttenuation("kc13")],
    param_ties={"gas_logz": "logzsol"})

params_emu = {
    "logmass":       {"spatial": True, "free": True, "prior": T(4, 12), "init": 8.0},
    "logzsol":       {"spatial": True, "free": True, "prior": T(-1.98, 0.19), "init": -0.5},
    "logsfr_ratios": {"spatial": True, "free": True, "prior": T(-5, 5)},
    "dust2":         {"spatial": True, "free": True, "prior": T(0, 4), "init": 0.3},
    "dust_index":    {"free": True, "prior": T(-1, 0.4), "init": -0.3},
    "zred":          {"init": zred},
}
spatial_priors = [ContinuityPrior(pixel_sigma={"logmass": 0.1, "logzsol": 0.05,
                                               "logsfr_ratios": 0.14})]
model = Model(sm, params_emu, grid, spatial_priors=spatial_priors)
```

The network already contains the nebular continuum, so only `NebularLines` is added. `max_resolution=500` bins the emulator output to R ≤ 500, which changes broadband photometry by less than 0.005 mag. The whole Prospector-α set-up on the emulator is `presets.prospector_alpha(zred, backend="speculator", speculator_dir=MODEL_DIR)`.

The set-ups of sections 3, 4 and 8 work the same way with the emulator in place of `SSPStars` (and without `NebularContinuum`), with one caveat for the mid-IR: the emulator's wavelength grid ends at 30 µm in the rest frame, so a band redward of 30 µm × (1 + z) sees no model flux at all. Leave such bands out, or check that they fall inside the grid. The emulator's `wave_range` option, which trims the grid, should not be used together with `DustEmission`: the absorbed luminosity is integrated over the grid, and trimming the UV would lose most of it.

### The emulator's own dust

Earlier fits used the stock network with dust, dust emission and the torus built in. That set-up is still available, and with `NebularLines` it now has emission lines:

```python
sm = ModelComponents([SpeculatorContinuum(MODEL_DIR, max_resolution=500),
                    NebularLines(),
                    DustAttenuation("kc13")],
                   param_ties={"gas_logz": "logzsol"})
```

Here `dust2` (which has no default in this mode, so it needs an `init` or a prior), `dust_index`, `dust_ratio`, `fagn` and `agn_tau` go into the network, and `DustAttenuation` applies the same values to the lines only. Their training ranges are then hard limits: `dust2` 0–4, `dust_index` −1–0.4, `dust_ratio` 0–2, `fagn` 1e-5–3, `agn_tau` 5–150. Starting values have to sit inside them, e.g. `fagn` at 1e-3 with `T(1e-5, 3)`. The IR spectrum is whatever the network learned; the intrinsic set-up above follows FSPS much more closely in the mid-IR.

A legacy `JaxSpeculatorBasis` can still be passed as `sps`; it behaves like this set-up without `NebularLines`. Fits made with it before this version are not directly comparable to new ones: it used to multiply `logzsol` and `gas_logz` by ln 10 before they entered the network, so those fits used more extreme metallicities than their parameter values say. Older versions of the code also had the flux normalisation wrong (see [MODULAR_SPECTRAL_MODEL.md](MODULAR_SPECTRAL_MODEL.md#behaviour-changes-for-existing-code)).

## 7. Other ways to link parameters

A tie can be any function of the other parameters, for example a fixed offset between gas-phase and stellar metallicity:

```python
sm = ModelComponents([...], param_ties={"gas_logz": lambda p, xp: p["logzsol"] - 0.2})
```

The function receives the per-pixel parameters in `p` and must use `xp` (numpy or jax.numpy) for any array operation, so that it works in both backends.

The nebular emission normally follows the stars' SFR over the last 20 Myr, as the SFH implies it. To fit the nebular SFR separately, for example when narrow-band images of Hα are available, make it a parameter of its own:

```python
from spased.spectral import param_quantity

sm = ModelComponents([SSPStars(basis="ssp", sfh=DelayedTauSFH(), max_resolution=500),
                    NebularLines(), NebularContinuum(),
                    DustAttenuation("kc13"),
                    param_quantity("sfr_young", "log_sfr_young", log=True)],
                   ties={"sfr_young": "from:log_sfr_young"},
                   param_ties={"gas_logz": "logzsol"})
```

`log_sfr_young` (log10 M⊙/yr) is then an ordinary parameter that can be spatial and free. See [MODULAR_SPECTRAL_MODEL.md](MODULAR_SPECTRAL_MODEL.md#untying-a-link) for scoping such links to a single component.

## 8. A type-1 AGN: broad lines and the broad-line region

A nucleus with broad lines also shows the broad-line region's Balmer continuum and Fe II. Normalised absolutely to the disk, the disk luminosity is the one spatial AGN amplitude, and everything else scales with it:

```python
sm = ModelComponents(
    [SSPStars(basis="ssp", sfh=DelayedTauSFH(), max_resolution=500),
     NebularLines(),
     NebularContinuum(),
     AGNDisk(),                          # log_lagn_5500 = log10 lambda L_lambda(5500 A) / Lsun
     AGNLines(normalization="disk"),     # narrow lines: log_hbeta_to_l5500
     AGNBroadLines(),                    # broad lines: log_lhbeta_broad_to_l5500, width agn_blr_fwhm
     AGNTorus("disk"),                   # L_torus = agn_cf x L_disk
     DustAttenuation("kc13"),
     DustEmission()],
    param_ties={"gas_logz": "logzsol"})

params_t1 = dict(
    params,
    log_lagn_5500={"spatial": True, "free": True, "prior": T(3, 12), "init": 4.0},
    log_hbeta_to_l5500={"free": True, "prior": T(-4, -1), "init": -2.5},
    log_lhbeta_broad_to_l5500={"free": True, "prior": T(-3, -1), "init": -2.0})

spatial_priors = [
    ContinuityPrior(pixel_sigma={"logmass": 0.1, "logzsol": 0.05, "tage": 0.2, "tau": 0.5}),
    RadialDecayPrior(r_scale=2.0, param_names=["log_lagn_5500"], off_values={"log_lagn_5500": 3.0}),
]
model = Model(sm, params_t1, grid, spatial_priors=spatial_priors)
```

The broad and narrow Hβ normalisations are separate shared parameters, so their ratio is fitted rather than fixed. To put a prior on the ratio itself, add `bl_nl_param()` to the components: it replaces `log_lhbeta_broad_to_l5500` with `log_bl_nl`, the log of broad over narrow Hβ. The broad lines are seen through the same screens as the disk, so a large `dust4` hides the disk and broad lines together (a type-2 nucleus) and leaves the narrow lines. The line width `agn_blr_fwhm` (km/s, shared) matters for broadband photometry only where a broad line falls near a filter edge or in a medium band. `AGNBalmerContinuum()` adds the Balmer continuum (`log_balmer_to_l5500`), and `AGNFeII("feii_table")` an Fe II template built from a file you download (`build_spased_data.py feii --file ... --name feii_table`).

Two copies of any component can have separate parameters with `rename_params`, e.g. separate UV and optical Fe II amplitudes: `AGNFeII("feii_opt", channel="agn_feii_opt", name="agn_feii_opt").rename_params({"log_lfeii_to_l5500": "log_lfeii_opt_to_l5500"})`.

## 9. Your own spatial prior

A spatial prior is a subclass of `spased.priors.SpatialPrior` with a `log_prior` method written in JAX. For example, a linear radial metallicity gradient with scatter:

```python
import jax.numpy as jnp
from spased.priors import SpatialPrior

class MetallicityGradientPrior(SpatialPrior):
    def __init__(self, z0=0.0, slope=-0.02, sigma=0.3):
        self.z0, self.slope, self.sigma = z0, slope, sigma

    def log_prior(self, params, layout):
        n_y, n_x = layout.grid_shape
        z = params["logzsol"]                                      # (n_y, n_x) map
        y, x = jnp.mgrid[:n_y, :n_x]
        r = jnp.hypot(y - (n_y - 1) / 2, x - (n_x - 1) / 2)       # model pixels
        return -0.5 * jnp.sum(((z - self.z0 - self.slope * r) / self.sigma)**2)

    def parameter_names(self):
        return ("logzsol",)                # the maps it acts on (one spatial prior each)

spatial_priors = [ContinuityPrior(pixel_sigma={"logmass": 0.1, "tage": 0.2, "tau": 0.5}),
                  MetallicityGradientPrior()]
model = Model(sm, params, grid, spatial_priors=spatial_priors)
```

`parameter_names` lets the model check that no map has two spatial priors (here `logzsol` is left out of the continuity prior for that reason). A prior without an exact sampler is moved from the replica-exchange reference into the tempered part automatically. To add it to the library, put it in `spased/priors/<name>_prior.py` and export it from `spased/priors/__init__.py`, next to `continuity_prior.py` and `radial_prior.py`.

## 10. Working with the results

### Parameter maps from the samples

`fit.export()` gives the eligible posterior samples with their weights (samples of different regions carry different weights, so every summary must use them); heated and warmup states are never included. They have shape `(n_samples, ndim)`, in physical units, and `model.theta_index` gives each parameter's slice. Spatial parameters are stored pixel by pixel, so they reshape directly into maps:

```python
from spased.utils.stats import weighted_quantile

out = fit.export()
samples, w = out["theta"], out["weight"]
idx = model.theta_index
ny, nx = grid.n_y, grid.n_x

logmass = samples[:, idx["logmass"]].reshape(-1, ny, nx)
tage = samples[:, idx["tage"]].reshape(-1, ny, nx)
tau = samples[:, idx["tau"]].reshape(-1, ny, nx)
dust2 = samples[:, idx["dust2"]].reshape(-1, ny, nx)

q16, logmass_med, q84 = weighted_quantile(logmass, [0.16, 0.5, 0.84], w)
logmass_err = 0.5 * (q84 - q16)
dust_index = weighted_quantile(samples[:, idx["dust_index"]], [0.5], w)[0]   # a shared parameter
fit.plot_maps(fields=["logmass", "dust2"])         # the same summaries, drawn
fit.plot_corner(parameters=["logmass", "dust2"], pixel=(20, 20))
```

A parameter with several values per pixel, such as `logsfr_ratios`, reshapes to `(-1, ny, nx, n)`. `logmass` is the mass *formed* in each pixel; the surviving stellar mass is lower by the mass returned to the gas by evolved stars, and `SSPStars` provides it as the quantity `stellar.mass_surviving` (see [below](#spectra-and-derived-quantities-of-the-pixels)).

### Star formation rate maps

For the delayed-τ SFH the mass formed within the last Δt follows in closed form from `tage`, `tau` and `logmass`, for every sample and pixel at once:

```python
def delayed_tau_cumulative(t, tau):
    """Unnormalised mass of a delayed-tau SFH formed in its first t (t, tau in Gyr)."""
    x = t / tau
    return 1 - (1 + x) * np.exp(-x)

t_sf = np.minimum(tage, age_of_universe_yr(zred) / 1e9)   # Gyr of star formation (cut at t_univ)

def mean_sfr(dt_gyr):
    """Mean SFR [Msun/yr] over the last dt_gyr, per sample and pixel."""
    before = np.clip(t_sf - dt_gyr, 0.0, None)
    frac = ((delayed_tau_cumulative(t_sf, tau) - delayed_tau_cumulative(before, tau))
            / delayed_tau_cumulative(t_sf, tau))
    return 10**logmass * frac / (dt_gyr * 1e9)

sfr_100 = weighted_quantile(mean_sfr(0.1), [0.5], w)[0]                   # SFR, last 100 Myr
ssfr_100 = weighted_quantile(mean_sfr(0.1) / 10**logmass, [0.5], w)[0]
```

This is the analytic integral (the built-in report quantity `delayed_tau_sfr(100)` sums it over the pixels); the model integrates the same SFH on a fine time grid, which agrees with it closely. The SFR the model itself uses for the nebular emission, the mean over 0–10 and 10–20 Myr, is the quantity `stellar.sfr_young` (see [below](#spectra-and-derived-quantities-of-the-pixels)).

With a continuity SFH (section 5 or 6), the SFR in each age bin follows from `logmass` and `logsfr_ratios`, through the same functions the model uses:

```python
from spased.spectral import zred_to_agebins, continuity_ln_sfrs

sfr_ratios = samples[:, idx["logsfr_ratios"]].reshape(-1, ny, nx, 6)
agebins = zred_to_agebins(zred, 7)                        # (7, 2), log10(yr); bin 0 is 0-30 Myr
ln_sfr = continuity_ln_sfrs(logmass.reshape(-1), sfr_ratios.reshape(-1, 6), agebins)
sfr = np.exp(ln_sfr).reshape(-1, ny, nx, 7)               # Msun/yr per pixel, per bin

sfr_recent = weighted_quantile(sfr[..., 0], [0.5], w)[0]  # SFR over the last 30 Myr
```

For the SFR averaged over the last 100 Myr, weight the first two bins (0–30 and 30–100 Myr) by their durations:

```python
dt = 10**agebins[:2, 1] - 10**agebins[:2, 0]              # years (the first bin's "0" edge is 1 yr)
sfr_100 = weighted_quantile((sfr[..., :2] * dt).sum(-1) / dt.sum(), [0.5], w)[0]
```

### Model images and residuals

```python
fit.plot_thumbnails()                 # data, mean predicted image of posterior draws, residuals
fit.plot_thumbnails(fine_grid=True)   # plus the PSF-convolved model on the model grid
```

The model image of a vector of marginal medians is not the posterior-predicted image; for one state use an actual sample:

```python
theta = samples[np.argmax(w)]                                  # one sampled state
model_images, _ = model.predict(theta, obs_list, sm)
for o, im in zip(obs_list, model_images):
    chi = (o.flux - np.asarray(im)) / o.uncertainty
    print(o.filter_name, np.sqrt(np.mean(chi[o.mask]**2)))
```

### Spectra and derived quantities of the pixels

After setting the model's parameters, the spectral model can be evaluated on its own. This gives the rest-frame spectrum of every pixel and the physical quantities the components pass to each other, such as the recent SFR, the surviving stellar mass or the dust mass:

```python
model.set_parameters(theta)
out = sm.evaluate(model.params, n_pix=grid.n_pix)
lnu = out.lnu.reshape(ny, nx, -1)                         # rest-frame L_nu [Lsun/Hz], lines not included
sfr_young = out.quantities["stellar.sfr_young"]           # (n_pix, 2): mean SFR in 0-10 and 10-20 Myr
mstar = out.quantities["stellar.mass_surviving"].reshape(ny, nx)   # Msun still in stars
log_qh = out.quantities["stellar.Q_H"]                    # log10 H-ionising photons/s (basis="ssp")
# with DustEmission in the model:
# log_mdust = out.quantities["dust_emission.log_dust_mass"]

wave, spec = sm.spectrum(model.params, n_pix=grid.n_pix)  # continuum + lines drawn as Gaussians
```

`sm.describe()` lists every quantity each component provides; they appear in `out.quantities` as `"<component>.<quantity>"`. For posterior maps of any of them, evaluate them for a set of samples in turn.

### SEDs of a pixel or an aperture

The scene model extracts observed-frame spectra and photometry directly, in maggies:

```python
sed = model.pixel_sed(theta, obs_list, sm, pixel=(20, 20))           # the model pixel itself
ap = model.aperture_sed(theta, obs_list, sm, pixel=(20, 20), radius=0.3)
print(ap["phot_model"], ap["phot_obs"], ap["phot_unc"])

# one spectrum per emitter of sm, attenuated
from spased.plotting.sed import plot_scene_components
comp = model.component_sed(theta, sm, pixel=(20, 20), radius=0.3, observations=obs_list)
print(comp["components"])        # e.g. ['stellar', 'nebular_lines', 'nebular_continuum', ...]
plot_scene_components(comp, components=["SSPStars", "NebularLines", "NebularContinuum"])
```

`pixel_sed` gives the pixel's own spectrum before the PSF. `aperture_sed` gives the model and observed photometry in a circular aperture (radius in arcseconds), with the model seen through each band's PSF and pixel grid, so `phot_model` and `phot_obs` can be compared directly. `ap["spectrum"]` is the model's own spectrum summed over the aperture, and its filter projection is `ap["phot_intrinsic"]`; for an aperture that contains the PSF's spread the two photometries agree closely. Emission lines are drawn into the wavelength bins of the model, so the synthetic photometry of these spectra agrees with the fit's. `component_sed` splits the spectrum into the model's emitters, which add up to the total. `components=` of `plot_scene_components` takes component names or emitter classes. The plotting helpers in `spased.plotting.sed` draw all three.

For the Prospector-α continuity SFH, `component_sed` can also split the stars by age: `age_ranges=[(0, 1e8), (1e8, 14e9)]` with `age_model=ProspectorAlphaComponents()` (from `spased.sources.fsps_components`) recomputes each range with FSPS (python-fsps). It does not apply to parametric histories such as the delayed-τ one.

## 11. Speed

A few settings make most of the difference:

- `max_resolution=500` on the stellar component, `SSPStars` or the emulator. The FSPS optical spectra and the emulator's optical network are sampled far more finely than photometry needs, and the cost of the stellar component grows with the number of wavelengths.
- A model grid no finer than about half the PSF FWHM. Cost and the number of parameters both scale with the number of model pixels.
- Only the modules the data can see. Every continuum channel (young and old stars, nebular continuum, dust emission, torus, disk) is a full `n_pix × n_wave` array in the forward and backward pass; emission lines are cheap.
- Small image cutouts. The PSF convolutions grow with the image size, and the largest images often dominate `profile_forward_model`.
- For `SSPStars`: the `ssp` basis sums over every FSPS age (about 15 times more terms than a 7-bin `bins` basis), and a parametric SFH is integrated on a time grid of `n_t` points per pixel (3000 by default; fewer is cheaper). `BinnedSFH` needs no per-pixel time integration.
- The fast mass-matrix estimator. `estimate_gn_block_diag_imm_fast` (called by `prepare_sampling`) needs one backward pass per filter; its one-time spatial-response step can be made to use less memory with a smaller `w_chunk` (`prepare_sampling(..., gn_kwargs={"w_chunk": 128})`).
- The number of long chains. Each NUTS iteration costs about as many gradients as the trajectory has steps (around 130 with the coarse correction), and chains run one after another on a GPU. Warm up every start, then run one long chain in each region found.

Measured costs of the emulator set-ups are in [MODULAR_SPECTRAL_MODEL.md](MODULAR_SPECTRAL_MODEL.md#speed); `profile_forward_model` measures your own.
