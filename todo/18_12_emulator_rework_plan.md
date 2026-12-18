# Spectral library and photometry emulator rework

A researcher should be able to write a component in a separate file, add it to `ModelComponents`
and use it for exact and emulated photometry through the public API. Keep the exact predictions,
fitting API and scientific priors unchanged.

## 1. Define two public class hierarchies

`Model` uses `ModelComponents` to assemble spectral components. Each component declares its own
parameters. Extend the [base classes](../spased/spectral/base.py), migrate all built-ins and
export both hierarchies from [`spased.spectral`](../spased/spectral/__init__.py).

```text
Component                            Parameter
├── EmitterComponent                 ├── AmplitudeParameter
├── AttenuatorComponent              └── ShapeParameter
└── Derived
```

- **Components** produce named continuum or line channels (`EmitterComponent`) or apply
  transmission to selected channels (`AttenuatorComponent`, e.g. dust or IGM). Keep
  [`Screen`](../spased/spectral/attenuation.py) for dust configuration and `Derived` for
  quantity calculations.
- Remove the intermediate `Stage` class. Model [`AGNScatteredLight`](../spased/spectral/agn.py)
  as an emitter with explicit input channels. Replace stage-based ordering checks with dependencies
  so it copies the intrinsic AGN continuum after its sources run and before attenuation.
  Preserve configured dust and IGM treatment of the new channel.
- **Parameters** rescale all wavelengths of a channel equally (`AmplitudeParameter`, linear or log10 scale)
  or change its profile (`ShapeParameter`, e.g. slope, width or dust optical depth).
  Classify each use in its component. If a parameter also changes shape, retain that
  dependence. A line ratio can scale one channel without being an absolute normalisation
  for the [sampler](../spased/models/amplitude_map.py). Derive `Parameter.amplitude` only for
  absolute normalisations. Allow derived channel amplitudes from other components.

Update the [extension guide](../docs/guide/spectral/new_modules.rst) with a runnable custom emitter
and attenuator. Use the same interface for all built-ins. Test the example outside the package
with public imports, arbitrary parameter names and no edits to the builder or emulator.

## 2. Convert dictionaries once at model construction

- Provide `Parameter.from_dict(...)` for component declarations. For example,
  `{"name": "logmass", "type": "amplitude", "scale": "log10"}` constructs an
  `AmplitudeParameter`. Support `"type": "shape"` and direct subclass construction.
- For [scene dictionaries](../spased/models/jax_scene_model.py), resolve each name against its
  typed declaration. Keep `init`, `free`, `prior`, ties, renaming and parametric sources.
  Name the parameter in errors for unknown types or conflicting declarations.
- Keep the existing `shared` and `spatial` sections, flat `spatial` flag and
  [parameter layout](../spased/models/parameter_layout.py). Add no new scope settings.
  Broadcast shared values where needed. A uniformly initialised spatial field stays spatial.
- Spatial `zred` is unsupported. Raise `NotImplementedError` with guidance to put `zred` in
  `shared` in both `ModelComponents.scene_configs` and the `Model.prepare_obs` guard for
  prebuilt configurations. Preserve existing shared-redshift behaviour and line-width restrictions.

## 3. Build tables from declarations

For each independently scalable contribution, compute
`band fluxes = amplitude × interpolated band fluxes per unit amplitude`. Sum contributions per pixel.
One emitter may produce several channels with different amplitudes or dust screens.

- Replace random dependency discovery in [the emulator](../spased/models/photometry_emulator.py)
  with `ChannelInfo`, `requires`/`provides`, ties, renamed parameters and applicable screens.
  Apply attenuation and IGM before filter integration. Use free shape inputs as candidate axes.
- Keep numerical checks for scaling and missing dependencies. If a dependency cannot be resolved,
  preserve the existing path or fail explicitly with the affected component and reason.

## 4. Migrate and check each family

1. Start with [AGN lines](../spased/spectral/agn.py). For disk-normalised narrow lines, compute
   `L_Hβ = 10**(agn_log_l5500 + log_hbeta_to_l5500)` exactly. In a disk plus narrow-line test,
   varying the ratio must rescale the lines while leaving the disk unchanged, with no extra table
   axis. Test absolute normalisation too. Extend to disk, torus and broad-line channels, checking
   luminosity-dependent line ratios separately.
2. Extend to [stars](../spased/spectral/ssp.py) and [nebular emission](../spased/spectral/nebular.py).
   Respect young and old screens. Use the corresponding recent SFR for each nebular window.
   Preserve stellar basis, combined and conditional tables, automatic sizing and JAX interpolation.
3. For [dust emission](../spased/spectral/dust_emission.py), carry absorbed luminosity from the
   configured channels into the dust amplitude. Preserve separate energy budgets and self-absorption
   where used. Check against the exact model before retiring the corresponding probes.

## 5. Verify the public API and results

Check all built-ins for missing or conflicting types. Verify that dictionaries and direct
constructors give identical types, layouts and predictions. Test a free `dust2` on N pixels in
the exact model. At equal values, both scopes must predict the same flux. Check 1 versus N
fit coordinates and scalar prior terms. The shared log-likelihood gradient must equal the sum
of the per-pixel gradients. Test spatial `zred` rejection through both configuration paths.
Verify scattering uses the intrinsic AGN spectrum even when dust attenuates the direct light.

Run the guide example with NumPy and JAX. Compare exact and emulated photometry and gradients. Extend
[the emulator tests](../tests/test_photometry_emulator.py) to check selected axes, channel
scaling, tied parameters and fixed/free metallicity. Run
`python -m pytest tests/test_photometry_emulator.py tests/test_pipeline.py`.

Compare against the exact model at identical parameter values. Apply the existing per-band
[stage 1 validation criteria](../spased/config/inference.default.yaml) and report image,
log-likelihood and gradient differences. Benchmark split versus combined tables on the
[mock galaxy](../tests/mock_galaxy/fit_setup.py) using the same inputs and hardware. Report build
time, table memory and warmed-up gradient time. Keep the combined option if splitting costs more.

List any components still using probes and any unverified cases. Defer neural-network backends.
