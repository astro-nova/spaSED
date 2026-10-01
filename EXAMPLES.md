# Worked examples

These examples show how to set up spaSED fits for a few common situations. The first one goes through a complete fit step by step, with exact FSPS stars (`SSPStars`) and a delayed-τ star formation history in every pixel, the default set-up; the later ones start from it and only show what changes. The [README](README.md) has the reference material they rely on: the [stellar component](README.md#stars-from-fsps-tables-sspstars), the [parameter tables](README.md#model-parameters), how [priors](README.md#priors) are treated, and the rules for [multi-resolution images](README.md#multi-resolution-images). The spectral components themselves are described in [MODULAR_SPECTRAL_MODEL.md](MODULAR_SPECTRAL_MODEL.md).

All examples use the JAX scene model, and assume these imports:

```python
import numpy as np
from spased import priors
from spased.models import JaxSceneModel, PixelGrid, initialize_logmass_from_image
from spased.priors import GMRFPrior, RadialAGNPrior, lambda_from_pixel_sigma
from spased.observation import ImageObservation
from spased.spectral import (SpectralModel, SSPStars, DelayedTauSFH, SpeculatorContinuum, presets,
                             NebularLines, NebularContinuum, DustAttenuation, DustEmission,
                             AGNTorus, AGNDisk, AGNLines, AGNBroadLines, age_of_universe_yr)
from spased.fitting import (run_multistart_optimize, prepare_sampling, run_jax_nuts,
                            compare_chains, profile_forward_model, diagnose_posterior)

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

The error floor adds 2% of each pixel's flux to its uncertainty in quadrature. Stellar population models, filter curves and flux calibrations are not better than a few per cent, so pixels with a signal-to-noise far above 50 would otherwise be fitted more tightly than the model can support (with the emulator of section 6, its own few-per-cent error adds to this). The floor also keeps float32 sampling comfortable.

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
sm = SpectralModel(
    [SSPStars(basis="ssp", sfh=DelayedTauSFH(), max_resolution=500),
     NebularLines(),                     # shipped FSPS nebular tables (Chabrier IMF)
     NebularContinuum(),
     DustAttenuation("kc13")],
    param_ties={"gas_logz": "logzsol"})
print(sm.describe())
```

`basis="ssp"` uses a table of every FSPS single stellar population, which any star formation history can be built from; `DelayedTauSFH()` adds the parameters `tage` and `tau`. `max_resolution=500` averages the table's spectra into bins no narrower than λ/500 once, before the fit, which leaves broadband photometry essentially unchanged and makes the stellar component correspondingly cheaper. The nebular emission follows the stars' SFR over the last 20 Myr. The tie makes the gas-phase metallicity follow the stellar metallicity in every pixel, since broadband images barely constrain it on its own. `describe()` prints the table `SSPStars` read, how the components are linked, and every parameter with its default; that list is worth reading once for each new set-up.

### Parameters

`scene_configs` turns the spectral model's parameters into the two config dictionaries of the scene model. It takes one entry per parameter you want to change, with up to four settings:

- `spatial`: `True` for one value per pixel; otherwise (the default) one value for the whole galaxy.
- `free`: `True` to fit it; otherwise it is fixed. It defaults to `True` when a `prior` is given.
- `prior`: the prior of a free parameter.
- `init`: its starting value, or its value if fixed; a map for a spatial parameter.

Parameters you leave out are shared and fixed at their defaults.

```python
zred = 1.2
tuniv = age_of_universe_yr(zred) / 1e9          # 5.19 Gyr

# Starting logmass map from the band closest to rest-frame i
_, logmass_init, _ = initialize_logmass_from_image(obs_f160w, grid, band="i", zred=zred)

params = {
    "logmass":    {"spatial": True, "free": True, "prior": T(4, 12), "init": logmass_init},
    "logzsol":    {"spatial": True, "free": True, "prior": T(-1.98, 0.19), "init": -0.5},
    "tage":       {"spatial": True, "free": True, "prior": T(0.1, tuniv),   # Gyr since star
                   "init": 0.5 * tuniv},                                    # formation began
    "tau":        {"spatial": True, "free": True, "prior": T(0.1, 10), "init": 1.0},  # Gyr
    "dust2":      {"spatial": True, "free": True, "prior": T(0, 4), "init": 0.3},
    "dust_index": {"free": True, "prior": T(-1, 0.4), "init": -0.3},  # one value for the galaxy
    "zred":       {"init": zred},                                     # shared and fixed
}
shared, spatial = sm.scene_configs(params)
model = JaxSceneModel(shared, spatial, grid)
print(model.ndim)          # 5 per pixel + 1 shared = 8001 for 40 x 40
```

A few things about the choices here:

- `zred` stays fixed here, as it usually is for a galaxy with a known redshift. With `basis="ssp"` it can be free: the filter weights are then recomputed as it moves, and the start of star formation is cut at the age of the universe at each redshift.
- The `tage` prior ends at the age of the universe. Beyond it the star formation history is cut, so the model stops changing and the gradient vanishes. The delayed-τ SFH starts from zero SFR, so the model changes smoothly with `tage`, which is what makes it the recommended parametric history for gradient-based fitting (the exponential and constant ones switch on at full strength and change with `tage` only in small steps).
- `tage` and `tau` are strongly degenerate within a pixel: broadband colours constrain roughly the mean stellar age and the recent SFR per unit mass, and many (`tage`, `tau`) pairs give both. The per-pixel mass matrix below follows that degeneracy, and the GMRF prior ties it down between neighbours.
- The FSPS metallicity grid would allow `logzsol` from −2.5 to +0.5 (MIST), but with `gas_logz` tied to it the nebular grid (−1.98 to 0.2) is the tighter limit.
- The starting values sit strictly inside the bounds (`dust2` at 0.3, not 0): a bounded parameter is sampled through a sigmoid, which only reaches its bounds at infinity.
- `dust_ratio`, `gas_logu`, `dust1_index` and the rest keep their defaults, which are the Prospector-α values.

### Spatial priors

The GMRF prior ties neighbouring pixels together. λ is measured against each parameter's prior: the difference between neighbours is penalised with width `s/√λ`, where `s` is the half-width of the prior's central 68% interval (0.34 × the width of a top-hat: 2.73 dex for `logmass`, 0.74 dex for `logzsol`, 1.74 Gyr for `tage` and 3.38 Gyr for `tau` here). `lambda_from_pixel_sigma(step, prior)` converts a step in the parameter's own units: here mass may change by about 0.1 dex from one pixel to the next, metallicity by about 0.05 dex, `tage` by about 0.2 Gyr and `tau` by about 0.5 Gyr. Dust is left unsmoothed.

```python
smoothing = {"logmass": 750,                                      # 0.1 dex
             "logzsol": 200,                                      # 0.05 dex
             "tage": lambda_from_pixel_sigma(0.2, params["tage"]["prior"]),  # 0.2 Gyr, lambda ~ 75
             "tau": lambda_from_pixel_sigma(0.5, params["tau"]["prior"])}    # 0.5 Gyr, lambda ~ 46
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
ms = run_multistart_optimize(obs_list, model, sm, spatial_priors=spatial_priors, maxcor=100)
best = ms["best"]
info = diagnose_posterior(model, obs_list, sm, spatial_priors=spatial_priors,
                          theta=best["theta_map"])
```

A single optimization from the starting values can stop in a local optimum far below the best one; in one test fit the difference was 1,760 in log-posterior. `run_multistart_optimize` therefore starts from the current parameters and nine dispersed starts (`make_map_starts`: each sets every free parameter except `logmass` to a prior quantile, one value across the galaxy for a spatial parameter, with the quantiles spread over the starts), and optimizes each in two stages: first `logmass` alone, so that the mass matches the starting stellar populations, then everything. The defaults (`tol=1e-4` with one re-centering round, `maxiter=5000`) take a few hundred iterations per start; `n_starts` sets the number of starts. The re-centering round matters: the stopping rule is relative to the lnP gained so far, and without it the runs stopped well short of the optimum. Looser still (`tol=1e-3`), they stopped after a few dozen iterations close to their starting points, and every start then looks like a distinct optimum.

It prints one line per start (log-posterior, termination message, projected gradient), then how many distinct optima it found, with the log-posterior, the number of starts that reached each, and the regional means (core, middle and outer annuli) of every spatial parameter. Two optima count as the same when all their regional means agree to within 0.2 prior widths (`region_tol`). Optima that still differ are then checked for a barrier: the log-posterior is evaluated along the straight line between them, and if it never dips more than 50 below the lower end (`barrier_tol`), they lie in one basin and are merged. This catches flat degeneracies along which the runs stopped at different points, such as `tage` and `tau` of a delayed-τ history once `tau` is much longer than `tage`. Each distinct optimum is a candidate posterior region: a chain is started from each, and the warmup shows which of them lead to the same region. In float32, L-BFGS often stops on a failed line search, so `success=False` is common at a usable optimum.

The best optimum is the place to look at the fit before sampling: the reduced χ² of each image should be close to 1, and the residual images (see [section 10](#10-working-with-the-results)) should show no strong structure. In the prior-dominated outskirts the MAP often puts parameters on their bounds, which is why the sampler is not centred on it (next step).

### Preparing the sampler

```python
prep = prepare_sampling(obs_list, model, sm, ms, spatial_priors=spatial_priors)
print("near-singular blocks:", prep["gn_info"]["n_jittered"])           # should be ~0
print(f"condition number >= {prep['assessment']['cond']:.0f}")          # ~100 is good
```

`prepare_sampling` builds the coordinates NUTS samples in, all at one reference point:

- **The reference.** Starting from the best optimum, it maximizes the posterior density in the sampler's own (unbounded) coordinates, `run_jax_optimize(..., jacobian=True)`. Unlike the MAP, this point is inside the bounds and the posterior's curvature there is well behaved. The model's parameters are left at it, because the sampler centres its coordinates on the model's current parameters.
- **Per-pixel blocks** (`mass_chol`, from the Gauss-Newton curvature): within one pixel, mass, age, dust and metallicity are strongly correlated, and so are `tage` and `tau`.
- **A coarse-grid correction** (`coarse_correction`): the per-pixel blocks miss curvature that adds up over many pixels, such as smooth patterns held by the GMRF in the faint outskirts and patterns coupled by the PSF. Without it NUTS trajectories can fail to turn around before the tree-depth limit; with it, the test fit's condition number dropped from about 4,800 to about 120.
- **A check** (`assess_inverse_mass_matrix`): the condition number of the preconditioned curvature, from Lanczos iterations. Values around 100 are good; thousands mean the trajectories will be long.

`prep["chain_starts"]` lists the chains to run: one from each distinct optimum. The optima are what finds the posterior regions; `n_reference_chains=1` adds a chain from the reference with a random offset, which is worth it when there is only one distinct optimum.

### Warmup

```python
import pickle
from spased.fitting import compare_chains

warmups = {}
for k, start in enumerate(prep["chain_starts"]):
    kw = {key: v for key, v in start.items() if key != "label"}
    warmups[start["label"]], t = run_jax_nuts(
        obs_list, model, sm, spatial_priors=spatial_priors,
        mass_chol=prep["mass_chol"], coarse_correction=prep["coarse_correction"],
        num_warmup=1000, warmup_only=True, **kw)
    with open(f"warmup_{k}.pkl", "wb") as f:
        pickle.dump(warmups[start["label"]], f)
    print(f"{start['label']}: step size {warmups[start['label']]['step_size']:.3f}, "
          f"{t / 60:.0f} min")

labels = list(warmups)
cmp = compare_chains([w["trace"][-300:] for w in warmups.values()], model)
```

With these preconditioners, warmup only tunes the step size, but it is also the time a chain needs to settle from its start; prior-dominated parameters in the outskirts can take several hundred iterations. Collective slice moves are on by default: every iteration, a few smooth patterns (a constant shift or a radial ramp of one parameter) get an exact one-dimensional slice update, which speeds up exactly these slow, galaxy-wide directions (about 2× more effective samples per hour in the test fit).

`warmup["trace"]` holds the warmup positions in physical units. `compare_chains` reduces them to regional means (core, middle and outer annuli) of each parameter and reports, for the last 300 iterations:

- **drift:** a chain whose regional means still move has not settled;
- **groups:** chains that sit in clearly different places, which usually means separate posterior regions (for example young and dusty versus old and dust-free). NUTS does not move between them, so each region is sampled by the chains that settled in it, and the regions are reported separately; their relative weights are not known.

To look at the traces themselves:

```python
import matplotlib.pyplot as plt
full = compare_chains([w["trace"] for w in warmups.values()], model, verbose=False)
for label, series in zip(labels, full["summaries"]["tage[outer]"]):
    plt.plot(series, label=label)
plt.legend()
```

### Sampling

```python
keep = [labels[group[0]] for group in cmp["groups"]]               # one chain per region
draws = {label: [] for label in keep}
state = {label: {"warmup_result": warmups[label]} for label in keep}
for chunk in range(6):                                  # 6 x 500 draws per chain
    for label in keep:
        res, _ = run_jax_nuts(obs_list, model, sm, spatial_priors=spatial_priors,
                              num_samples=500, **state[label])
        draws[label].append(res["samples"])
        state[label] = {"continue_from": res["continue_from"]}
        with open(f"chain_{keep.index(label)}_{chunk}.pkl", "wb") as f:
            pickle.dump({"samples": res["samples"], "continue_from": res["continue_from"]}, f)
        print(f"{label}: chunk {chunk}, saturation {res['tree_depth_saturation']:.0%}, "
              f"{res['divergences'].sum()} divergences")

chains = [np.concatenate(draws[label]) for label in keep]
final = compare_chains(chains, model, obs_list, sm, spatial_priors=spatial_priors)
region_samples = [np.concatenate([chains[i] for i in group]) for group in final["groups"]]
```

Production starts from each warmup and runs in chunks: `continue_from` extends a chain with no new warmup, so the chunks join into one chain, and each chunk is saved as soon as it finishes. One long chain per region is enough; the other chains in a region have already done their job by showing where their optima lead. A second long chain in a region adds a check that the first is not stuck, at the cost of its warmup. Tree-depth saturation should stay near 0 and divergences near 0.

`final` repeats the checks on the production draws. For each region it reports the worst split R-hat (with one chain per region, this compares the chain's first and second halves) and the lowest effective sample size (ESS) over the regional summaries. R-hat should be close to 1 (below about 1.01–1.05), no chain should drift, and the ESS should be enough for what you report (about 100 for medians and 68% intervals). `region_samples` holds the pooled draws of each region. The slowest quantities are usually the regional means of age, metallicity and mass, at a few effective samples per 100 draws, so about 3,000 draws per region give an effective sample size of about 100.

On one GPU the chains run one after another, since a single chain already keeps the GPU busy. In the 69×69 test fit (23,805 parameters) one iteration took about 2.7 s, so a 10-hour budget is about 13,000 iterations in total, warmups included.

[Section 10](#10-working-with-the-results) shows what to do with the samples.

## 3. Adding mid-IR bands

With bands in the rest-frame mid-IR, for example WISE W3 and W4 or Spitzer MIPS 24 µm, the dust emission becomes visible and `DustEmission` should be added. It re-emits the luminosity absorbed by `DustAttenuation` with Draine & Li (2007) templates, so the total IR luminosity is fixed by energy balance and adds no free parameters. Only the shape of the IR spectrum depends on the `duste_*` parameters.

```python
sm = SpectralModel(
    [SSPStars(basis="ssp", sfh=DelayedTauSFH(), max_resolution=500),
     NebularLines(),
     NebularContinuum(),
     DustAttenuation("kc13"),
     DustEmission()],
    param_ties={"gas_logz": "logzsol"})

shared, spatial = sm.scene_configs(dict(
    params,
    duste_qpah={"free": True, "prior": T(0.5, 4.5), "init": 2.5}))  # one PAH fraction for the galaxy
```

`duste_qpah` is the first `duste_*` parameter worth freeing, because the PAH features dominate bands such as W3. With only one or two mid-IR bands, keep `duste_umin` and `duste_gamma` fixed; the mid-IR images have large PSFs and cover the galaxy with a handful of pixels, so they constrain galaxy-wide values rather than maps.

`SSPStars` covers FSPS's full wavelength grid, so bands far into the IR still see the model. The emulator of section 6 does not: its grid ends at 30 µm in the rest frame.

`DustEmission` can be swapped for another energy-balanced model: `Casey12()` (a modified blackbody plus a mid-IR power law, with `dust_temp`, `dust_beta`, `alpha_mir`; no PAH features), or `TwoComponentDust()`, where the energy absorbed in birth clouds heats warm dust and the energy absorbed in the diffuse ISM heats cold dust, so the warm-to-cold balance follows the attenuation.

## 4. A galaxy with an AGN

For an AGN, the torus (`AGNTorus`) adds mid-IR emission and the accretion disk (`AGNDisk`) adds a blue point-like component. Both are normalised relative to the galaxy here: `fagn` is the torus luminosity as a fraction of the stellar bolometric luminosity (FSPS's definition; `SSPStars` passes FSPS's own stellar L_bol to the torus), and `fagn_bbb` is the disk's L_ν at 5500 Å relative to the dust-free galaxy. `AGNLines("disk")` adds narrow lines with fixed ratios, scaled to the disk.

```python
sm = SpectralModel(
    [SSPStars(basis="ssp", sfh=DelayedTauSFH(), max_resolution=500),
     NebularLines(),
     NebularContinuum(),
     AGNTorus("fagn"),
     AGNDisk(normalization="galaxy_5500"),
     AGNLines(normalization="disk"),
     DustAttenuation("kc13"),
     DustEmission()],
    param_ties={"gas_logz": "logzsol"})

shared, spatial = sm.scene_configs(dict(
    params,
    fagn={"spatial": True, "free": True, "prior": T(0, 3), "init": 0.01},
    fagn_bbb={"spatial": True, "free": True, "prior": T(0, 2), "init": 0.01}))

spatial_priors = [
    GMRFPrior(smoothing=smoothing),
    RadialAGNPrior(r_scale=2.0, param_names=["fagn", "fagn_bbb"]),
]
```

The AGN parameters are spatial so that the fit can place the AGN light, and the radial prior keeps them near the grid centre: at a distance r (in model pixels) it acts as a Gaussian of width `r_scale / r` on each amplitude, pulling it towards the lower bound of its prior (zero here). If the nucleus is not at the centre of the grid, give its position, e.g. `RadialAGNPrior(r_scale=2.0, param_names=[...], center=observation_to_model_pixel(peak_yx, obs, grid))`, or add `extra_shared=agn_center_config(yx)` to `scene_configs` and pass `center=("agn_yc", "agn_xc")` (with `half_width=` to fit the position as well). Choose `r_scale` near the PSF's half-width in model pixels, since the AGN is a point source smeared only by the PSF. The prior suits linear amplitudes where zero means "no AGN"; that is why `fagn_bbb` is used rather than a log parameter, and why the bounds start at 0 here (the torus and disk modules accept 0, unlike the stock emulator's `fagn` input). `agn_tau` stays shared and fixed at 20; with good mid-IR coverage it can be freed as a shared parameter within 5–150.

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
# smoothing: "logsfr_ratios": 600                  steps of ~0.14
```

`"zred"` gives the Prospector-α bins (0–30 Myr, 30–100 Myr, then log-spaced to the age of the universe) for the scene's redshift, and they move with it if `zred` is free. Fixed bins are `BinnedSFH(my_agebins)` with a `(n_bins, 2)` array of log10(yr) lookback edges, youngest first; `BinnedSFH(my_agebins, bins=DirichletBins(5))` uses the Dirichlet parameterisation (`z_fraction`, with `Beta` priors) instead of the continuity one. Keep the `logsfr_ratios` prior bounded. This set-up has 9 parameters per pixel instead of 5, and is the more flexible description of bursts and quenching.

### Exactly Prospector-α

`basis="bins"` uses a table of FSPS's own spectra of each age bin, built the way Prospector's `FastStepBasis` builds them, and reproduces Prospector-α spectrum for spectrum (to float32 rounding). The table belongs to one set of bins and one redshift, which is then fixed:

```bash
python scripts/build_spased_data.py prospector-alpha --zred 1.2    # SSP grid, bin basis, nebular tables
```

```python
sm, shared, spatial = presets.prospector_alpha(zred=1.2)       # continuity bins, KC13, DL07, torus
model = JaxSceneModel(shared, spatial, grid)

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
sm = SpectralModel(
    [SpeculatorContinuum(MODEL_DIR, intrinsic=True, max_resolution=500),
     NebularLines(),
     DustAttenuation("kc13")],
    param_ties={"gas_logz": "logzsol"})

shared, spatial = sm.scene_configs({
    "logmass":       {"spatial": True, "free": True, "prior": T(4, 12), "init": logmass_init},
    "logzsol":       {"spatial": True, "free": True, "prior": T(-1.98, 0.19), "init": -0.5},
    "logsfr_ratios": {"spatial": True, "free": True, "prior": T(-5, 5)},
    "dust2":         {"spatial": True, "free": True, "prior": T(0, 4), "init": 0.3},
    "dust_index":    {"free": True, "prior": T(-1, 0.4), "init": -0.3},
    "zred":          {"init": zred},
})
spatial_priors = [GMRFPrior(smoothing={"logmass": 750, "logzsol": 200, "logsfr_ratios": 600})]
```

The network already contains the nebular continuum, so only `NebularLines` is added. `max_resolution=500` bins the emulator output to R ≤ 500, which changes broadband photometry by less than 0.005 mag. The whole Prospector-α set-up on the emulator is `presets.prospector_alpha(zred, backend="speculator", speculator_dir=MODEL_DIR)`.

The set-ups of sections 3, 4 and 8 work the same way with the emulator in place of `SSPStars` (and without `NebularContinuum`), with one caveat for the mid-IR: the emulator's wavelength grid ends at 30 µm in the rest frame, so a band redward of 30 µm × (1 + z) sees no model flux at all. Leave such bands out, or check that they fall inside the grid. The emulator's `wave_range` option, which trims the grid, should not be used together with `DustEmission`: the absorbed luminosity is integrated over the grid, and trimming the UV would lose most of it.

### The emulator's own dust

Earlier fits used the stock network with dust, dust emission and the torus built in. That set-up is still available, and with `NebularLines` it now has emission lines:

```python
sm = SpectralModel([SpeculatorContinuum(MODEL_DIR, max_resolution=500),
                    NebularLines(),
                    DustAttenuation("kc13")],
                   param_ties={"gas_logz": "logzsol"})
```

Here `dust2` (which has no default in this mode, so it needs an `init` or a prior), `dust_index`, `dust_ratio`, `fagn` and `agn_tau` go into the network, and `DustAttenuation` applies the same values to the lines only. Their training ranges are then hard limits: `dust2` 0–4, `dust_index` −1–0.4, `dust_ratio` 0–2, `fagn` 1e-5–3, `agn_tau` 5–150. Starting values have to sit inside them, e.g. `fagn` at 1e-3 with `T(1e-5, 3)`. The IR spectrum is whatever the network learned; the intrinsic set-up above follows FSPS much more closely in the mid-IR.

A legacy `JaxSpeculatorBasis` can still be passed as `sps`; it behaves like this set-up without `NebularLines`. Fits made with it before this version are not directly comparable to new ones: it used to multiply `logzsol` and `gas_logz` by ln 10 before they entered the network, so those fits used more extreme metallicities than their parameter values say. Older versions of the code also had the flux normalisation wrong (see [MODULAR_SPECTRAL_MODEL.md](MODULAR_SPECTRAL_MODEL.md#behaviour-changes-for-existing-code)).

## 7. Other ways to link parameters

A tie can be any function of the other parameters, for example a fixed offset between gas-phase and stellar metallicity:

```python
sm = SpectralModel([...], param_ties={"gas_logz": lambda p, xp: p["logzsol"] - 0.2})
```

The function receives the per-pixel parameters in `p` and must use `xp` (numpy or jax.numpy) for any array operation, so that it works in both backends.

The nebular emission normally follows the stars' SFR over the last 20 Myr, as the SFH implies it. To fit the nebular SFR separately, for example when narrow-band images of Hα are available, make it a parameter of its own:

```python
from spased.spectral import param_quantity

sm = SpectralModel([SSPStars(basis="ssp", sfh=DelayedTauSFH(), max_resolution=500),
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
sm = SpectralModel(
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

shared, spatial = sm.scene_configs(dict(
    params,
    log_lagn_5500={"spatial": True, "free": True, "prior": T(3, 12), "init": 4.0},
    log_hbeta_to_l5500={"free": True, "prior": T(-4, -1), "init": -2.5},
    log_lhbeta_broad_to_l5500={"free": True, "prior": T(-3, -1), "init": -2.0}))

spatial_priors = [
    GMRFPrior(smoothing=smoothing),
    RadialAGNPrior(r_scale=2.0, param_names=["log_lagn_5500"], off_values={"log_lagn_5500": 3.0}),
]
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

spatial_priors = [GMRFPrior(smoothing=smoothing), MetallicityGradientPrior()]
```

Pass the same list to every fitting function. To add it to the library, put it in `spased/priors/<name>_prior.py` and export it from `spased/priors/__init__.py`, next to `gmrf_prior.py` and `agn_prior.py`.

## 10. Working with the results

### Parameter maps from the samples

The pooled draws of one region (`region_samples` from [Sampling](#sampling)) have shape `(n_samples, ndim)`, in physical units, and `model.theta_index` gives each parameter's slice. Spatial parameters are stored pixel by pixel, so they reshape directly into maps:

```python
samples = np.asarray(region_samples[0], dtype=float)
idx = model.theta_index
ny, nx = grid.n_y, grid.n_x

logmass = samples[:, idx["logmass"]].reshape(-1, ny, nx)
tage = samples[:, idx["tage"]].reshape(-1, ny, nx)
tau = samples[:, idx["tau"]].reshape(-1, ny, nx)
dust2 = samples[:, idx["dust2"]].reshape(-1, ny, nx)

logmass_med = np.median(logmass, axis=0)
logmass_err = 0.5 * np.diff(np.percentile(logmass, [16, 84], axis=0), axis=0)[0]
dust_index = np.median(samples[:, idx["dust_index"]])     # a shared parameter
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

sfr_100 = np.median(mean_sfr(0.1), axis=0)                # SFR over the last 100 Myr
ssfr_100 = np.median(mean_sfr(0.1) / 10**logmass, axis=0)
```

This is the analytic integral; the model integrates the same SFH on a fine time grid, which agrees with it closely. The SFR the model itself uses for the nebular emission, the mean over 0–10 and 10–20 Myr, is the quantity `stellar.sfr_young` (see [below](#spectra-and-derived-quantities-of-the-pixels)).

With a continuity SFH (section 5 or 6), the SFR in each age bin follows from `logmass` and `logsfr_ratios`, through the same functions the model uses:

```python
from spased.spectral import zred_to_agebins, continuity_ln_sfrs

sfr_ratios = samples[:, idx["logsfr_ratios"]].reshape(-1, ny, nx, 6)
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

After setting the model's parameters, the spectral model can be evaluated on its own. This gives the rest-frame spectrum of every pixel and the physical quantities the components pass to each other, such as the recent SFR, the surviving stellar mass or the dust mass:

```python
model.set_parameters(theta_med)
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
sed = model.pixel_sed(theta_med, obs_list, sm, pixel=(20, 20))           # the model pixel itself
ap = model.aperture_sed(theta_med, obs_list, sm, pixel=(20, 20), radius=0.3)
print(ap["phot_model"], ap["phot_obs"], ap["phot_unc"])

# one spectrum per emitter of sm, attenuated
from spased.plotting.sed import plot_scene_components
comp = model.component_sed(theta_med, sm, pixel=(20, 20), radius=0.3, observations=obs_list)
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
