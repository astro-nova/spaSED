# Prospector 2D

Spatially-resolved SED fitting: fit all pixels of multi-wavelength galaxy images simultaneously, recovering maps of stellar population properties.

## What This Project Does

Extends the [Prospector](https://github.com/bd-j/prospector) framework to 2D. Instead of fitting one SED per galaxy, it fits an SED at every pixel on a model grid, then for each photometric band: projects through the filter, convolves with that filter's PSF, and resamples to the observation's pixel scale. This handles multi-resolution data natively (e.g., HST at 0.1"/pix + Spitzer at 0.6"/pix) without degrading any image.

## Architecture

Built as a layer on top of existing Prospector. The fitting loop, likelihood, samplers, and prior system are unchanged. Two parallel backends:

- **Numpy** (`SceneModel` + `SpeculatorBasis`): for emcee/dynesty, small grids
- **JAX** (`JaxSceneModel` + `JaxSpeculatorBasis`): for BlackJAX NUTS, large grids with autodiff

### Forward Model Pipeline (per likelihood call)

1. Evaluate the per-pixel `SpectralModel` (`prospect/spectral/`): emitters (speculator
   continuum, nebular lines, AGN disk/lines, ...) -> stages (dust, IGM) -> rest-frame
   ln L_nu [Lsun/Hz] continuum + line luminosities [Lsun]
2. For each filter/observation:
   a. Project continuum (F_nu weights) and lines (delta functions) through the filter → model flux image
   b. Convolve with PSF on the fine model grid
   c. Resample to observation pixel scale (flux-conserving `resize`)
3. Compare to observed images via chi-squared likelihood

The scene models take a `SpectralModel` as `sps` (shared/spatial configs unchanged; see
`SpectralModel.scene_configs`); legacy `SpeculatorBasis`/`JaxSpeculatorBasis` objects are wrapped
automatically. Recommended for the stock networks: `SpeculatorContinuum(dir, intrinsic=True)` +
`NebularLines`, `DustAttenuation`, `DustEmission`, `AGNTorus` (emulator for dust-free stars only). See `MODULAR_SPECTRAL_MODEL.md` for the component system,
the parameter/quantity registry and the verified unit conventions.

### Key Modules

```
prospect/
  models/
    scene_model.py          # SceneModel (numpy forward model, inherits ProspectorParams)
    jax_scene_model.py      # JaxSceneModel (JAX forward model, jit/grad compatible)
    pixel_grid.py           # PixelGrid (model spatial grid definition)
    spatial_priors.py       # GMRFPrior, RadialAGNPrior, SpatialPriorSet (JAX)
    initialization.py       # Sersic fitting and logmass initialization from images
    parameters.py           # ProspectorParams base class (theta <-> params, priors)
    sedmodel.py             # SpecModel (original 1D model)
    priors.py               # Prior distributions
  observation/
    image_observation.py    # ImageObservation (2D image data, one per filter)
    observation.py          # Base Observation, Photometry, Spectrum, Lines (1D)
  spectral/                 # modular per-pixel spectral model (numpy + JAX, one code path)
    base.py                 # SpectralModel, Emitter/Stage/Derived, quantity resolution, ties, param_ties, scene_configs
    speculator.py           # SpeculatorContinuum (stock networks; intrinsic mode + young split; max_resolution)
    young.py                # YoungStars (<10 Myr stars per unit SFR, FSPS table)
    nebular.py              # NebularLines / NebularContinuum (tied to sfr_young, logzsol)
    dust_emission.py        # DustEmission (DL07, energy balance incl. self-absorption)
    agn.py                  # AGNDisk (Temple+21, Wang+24), AGNLines (Richardson+14), AGNTorus (Nenkova+08)
    attenuation.py          # DustAttenuation stage (FSPS curves), provides L_absorbed, tau_diffuse
    igm.py, sfh.py, cosmology.py
    build_tables.py         # builds all data tables from $SPS_HOME (needs python-fsps)
    data/                   # shipped .npz tables (nebular, young stars, DL07, torus)
  sources/
    speculator_basis.py     # SpeculatorBasis (legacy, numpy; wrapped by prospect.spectral)
    jax_speculator_basis.py # JaxSpeculatorBasis (legacy, JAX; wrapped by prospect.spectral)
    galaxy_basis.py         # FSPS-based sources (original)
  likelihood/
    likelihood.py           # compute_lnlike, compute_chi (thin wrappers on noise model)
    noise_model.py          # NoiseModel, NoiseModelCov, NoiseModelKDE
  fitting/
    fitting.py              # lnprobfn, fit_model (dispatches to emcee/dynesty/NUTS)
    jax_sampling.py         # run_jax_nuts (BlackJAX NUTS with window adaptation)
```

### Parameter System

Parameters split into **shared** (global, e.g., redshift) and **spatial** (per-pixel, e.g., logmass, dust). `SceneModel.__init__` expands spatial params to `n_pix * N` and replicates priors. The theta vector is: `[shared_params..., spatial_params...]`.

**`logmass` vs `mass`**: Both backends accept `logmass` (log10 Msun) as a spatial parameter. When present, the forward model uses it directly — the JAX backend avoids the exp→log round-trip (`logmass * ln10` instead of `log(10**logmass)`), producing exact gradients and equalizing parameter scales. Use `initialize_logmass_from_image()` to set spatially varying initial values from a reference-band Sersic fit.

For a 10x10 grid, typical ndim ~900. JAX+NUTS is recommended for grids >= 10x10.

## Conventions

- **Mask convention in `ImageObservation`**: User passes `True` = bad pixel. Stored internally as inverted (`True` = good) for consistency with the rest of Prospector (noise model indexes with `obs.mask`).
- **Flux units**: maggies throughout. `ImageObservation` accepts an optional `zeropoint` to convert from counts.
- **PSF**: Provided on observation pixel scale (optionally supersampled). Rescaled to model grid internally by `ImageObservation.__init__`.
- **Resampling**: Both backends use bilinear `resize` (not integer block-sum) with flux conservation via `n_in / n_out` scaling.
- **Speculator input**: Parameters are transformed from Prospector conventions to speculator's native space (`PROSPECTOR_ALPHA_INPUTS` in `spectral/speculator.py`, legacy `DEFAULT_PARAM_MAP`). Verified against python-fsps: logzsol, logsfr_ratios, gas_logz in **log10**; sqrt(dust2); ln fagn, ln agn_tau.
- **Speculator output**: ln(F_nu / maggies) of 1 Msun formed at 10 pc = ln L_nu[Lsun/Hz] + 29.8117 (`LN_MAGGIES_10PC_OFFSET`). Not L_lambda. No emission lines (add `NebularLines`).
- **Spectral-model units**: continuum channels are ln L_nu [Lsun/Hz], absolute (mass applied); lines are L [Lsun]. F_nu = L_nu Lsun (1+z)/(4 pi d_L^2); line flux = L Lsun/(4 pi d_L^2).

## Testing

```bash
cd prospector2D && python -m pytest tests/
```

Tests don't require JAX. JAX-specific tests are in `tests/` but may be skipped if JAX is not installed.
The original Prospector tests need `$SPS_HOME` (FSPS data); `tests/test_spectral_fsps.py` also needs
python-fsps, and `SPECULATOR_MODEL_DIR` for the emulator-convention check. `sedpy` on PyPI is a
different package; install `astro-sedpy`.

## Dependencies

Core: numpy, scipy, sedpy, speculator (bundled), scikit-image
JAX backend: jax, jaxlib, blackjax >= 1.0
