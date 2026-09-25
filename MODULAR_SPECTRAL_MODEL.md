# Modular spectral model (`prospect.spectral`)

This documents the refactor of how the per-pixel spectrum is built in prospector2D, the unit and
log conventions that were tested along the way, and how to use and extend the new pieces.

## TL;DR

- The per-pixel SED is now a `SpectralModel` built from **components**: *emitters* (the stellar
  emulator, nebular lines, nebular continuum, AGN disk, AGN lines), *stages* (dust attenuation,
  IGM) and *derived* pieces (parameter mappings). Both scene models accept it as `sps`; the legacy
  `SpeculatorBasis`/`JaxSpeculatorBasis` still work and are wrapped automatically.
- Components are linked by **quantities** (`sfr_young`, `logzsol`, `mass_formed`,
  `ln_L5500_intrinsic`, `agn_log_l5500`, ...) that one component *provides* and another *requires*.
  The model resolves all links when it is built and fails loudly on anything missing. This is how
  the nebular lines follow the emulator's SFH and metallicity without either module knowing
  about the other. Swap the emulator for a Bagpipes-trained one and the nebular module still works,
  as long as the new emitter provides the same quantities.
- **Unit bug, now fixed.** The stock speculator networks output **ln Fν in maggies for 1 M⊙ at
  10 pc** (= ln Lν[L⊙/Hz] + 29.81), not ln Lλ[L⊙/Å]. `logzsol` and `gas_logz` go into the network in
  **log10**, not ln. The previous code got both wrong. The flux error was ∝ λ² (×90 at 5500 Å,
  ×1200 at 2 µm), which is a colour distortion as well as a normalisation error. Existing fits are
  affected, see [Behaviour changes](#behaviour-changes-for-existing-code).
- Nebular lines use FSPS's Cloudy grids (Byler+17) × FSPS SSP ionising-photon rates, tabulated per
  unit SFR. They agree with python-fsps to ≤1% (≤3% is the test threshold) for all strong lines,
  including dust and off-grid U. The nebular continuum agrees to 0.5%.
- Dust is its own stage. On CPU, the cost for 20×20 pixels (value+grad of the full log-posterior)
  goes from 25 ms with the emulator alone, to 31 ms with nebular lines + dust, to 41 ms with
  nebular + AGN disk + AGN lines + dust. At 10×10 the full stack adds about 11%.

## Unit and log conventions (tested, not assumed)

I downloaded the stock `trained_models/prospector_alpha/{100_400,400_1100,1100_30000}/model.pkl`
from the speculator repo. They load without TensorFlow via a stub for TF's `ListWrapper`. I ran
the network against python-fsps: `FastStepBasis`, MIST + C3K, 7-bin continuity SFH with
`zred_to_agebins`, `dust_type=4`, `imf_type=1`, nebular continuum on and lines off, DL07 dust
emission and the Nenkova torus. The residuals (emulator − FSPS) are in natural log over
1300 Å–5 µm:

| quantity | convention | evidence |
|---|---|---|
| network output | **ln(Fν / maggies) of 1 M⊙ formed at 10 pc**, rest frame = ln Lν[L⊙/Hz] + ln(to_cgs/3631 Jy) = ln Lν + **29.8117** | as ln Lν: offset 29.86, scatter 0.13. As ln Lλ or log10 Lλ: scatter 0.6–0.9 with a λ² tilt |
| θ0 `logzsol` | **log10 Z/Z⊙** (the speculator demo labels it ln, which is wrong) | at logzsol = −1: scatter 0.061 as log10 vs 0.206 as ln |
| θ1–6 `logsfr_ratios` | **log10** (Prospector) | 0.123 vs 0.235 plus a 0.5 offset if ×ln10 |
| θ7 | √`dust2` (τ_V) | 0.14 vs 0.31 if linear |
| θ8, θ9 | `dust_index` (KC13), τ₁/τ₂ (= Prospector `dust_ratio`) | training mean of θ9 is 1.0 ± 0.33, i.e. the α prior ClippedNormal(1, 0.3) |
| θ10, θ11 | ln `fagn`, ln `agn_tau` | training means −5.2, 3.31 (= ln 27) |
| θ12 `gas_logz` | **log10** | 0.12 vs 2.3 if ×ln10 |
| θ13 `zred` | sets the SFH bins through `transforms.zred_to_agebins` (0–30, 30–100 Myr fixed, 5 log bins to 0.85 t_univ, last to t_univ) | residuals unchanged at z = 0.05 and 2 |
| emission lines | **not in the emulator** | as you found from the residuals |

With the correct conventions the new emitter reproduces python-fsps to a mean ln offset of −0.056
with a scatter of 0.063 (≈5%, which is emulator accuracy plus C3K vs the library used for
training).

Prospector and FSPS conventions, from their code:

- FSPS `get_spectrum(peraa=False)` returns L⊙/Hz per M⊙ formed. `emline_luminosity` is in L⊙
  (Prospector divides it by the formed mass). FSPS itself uses L⊙ = 3.839e33 and Prospector uses
  3.846e33.
- Prospector `flux_norm`: maggies = Lν · mass · to_cgs/(3631 Jy) · (1+z)/dfactor. Per-Hz densities
  gain a factor (1+z). Line flux = L · to_cgs/dfactor, with no (1+z).
- `logzsol`, `gas_logz`, `logsfr_ratios`, `logmass` are log10. `dust2` is τ_V.

Canonical units inside the new framework:

- Continuum channels: **ln Lν [L⊙/Hz], absolute** (mass already applied), rest frame.
- Lines: **L [L⊙]** at rest vacuum wavelengths.
- Photometry: `maggies = Σ Fν T c dλ /(λ · ab_zero_counts)` for the continuum, and
  `F_line T(λ_obs) λ_obs / ab_zero_counts` per line, i.e. a delta function in Fλ. This is sedpy's
  photon-counting convention and matches `SpecModel.nebline_photometry`. A test checks the scene
  model against an independent trapezoid integration to 1e-6.

## Architecture

```
params ──► [derived]  e.g. Av,eta → dust2,dust1 ; ContinuitySFH ; param_quantity
             │ quantities
             ▼
         [emitters]  SpeculatorContinuum ──provides──► sfr_young, logzsol, mass_formed,
             │                                        ln_L5500, ln_L5500_intrinsic
             │       NebularLines   ◄─requires── sfr_young, logzsol   (+ gas_logz, gas_logu)
             │       NebularContinuum (same)
             │       AGNDisk        ──provides──► agn_log_l5500
             │       AGNLines       ◄─requires── mass_formed | agn_log_l5500 (mode dependent)
             ▼ channels: stellar (pre-attenuated), neb_young, neb_old, agn, agn_lines, ...
         [stages]    DustAttenuation (screens per channel), IGMAbsorption
             ▼
         SpectralOutput: lnu (n_pix, n_wave), line_lum (n_pix, n_lines), quantities
```

- **Parameters are shared by name.** If the emulator and the dust stage both declare `dust2`,
  they see the same per-pixel value. Every parameter can be shared (scalar) or spatial
  (`n_pix` values) in the scene config, and the model broadcasts accordingly.
- **Quantities are resolved once, at construction:** (1) an explicit `ties=` entry, then (2) the
  first component that provides it, then (3) a parameter of that name. Anything else raises
  `ValueError` naming the component and the missing quantity. `sm.describe()` prints the resolved
  graph, and `sm.parameter_table()` / `sm.config_template()` list every parameter with its
  default and owners.
- **Channels** carry an `attenuated` flag. The stock emulator's `stellar` channel is already
  attenuated, so the dust stage skips it. Nebular and AGN channels are intrinsic and get screens.
  Once there is a dust-free emulator it emits `stellar_young`/`stellar_old`, and the same stage
  attenuates it; nothing else changes.
- **One code path for numpy and JAX.** Every component takes the array namespace `xp`. The numpy
  `SceneModel` and the jit/grad `JaxSceneModel` call the same code (they agree to 5e-5), and there
  is no TensorFlow dependency any more.

## Parameter registry

### A. Quantities that link modules (defaults and how to untie)

| quantity | units / shape | default provider | consumers | untie with |
|---|---|---|---|---|
| `sfr_young` | M⊙/yr, `(n_pix, 2)` = mean SFR in [0,10) and [10,20) Myr | stellar emitter's SFH (α: `logmass, logsfr_ratios, zred` via `continuity_sfr_young`) | NebularLines, NebularContinuum | `param_quantity("sfr_young", "log_sfr_young", log=True)` + `ties={"sfr_young": "from:log_sfr_young"}` |
| `logzsol` | log10 Z*/Z⊙ | stellar emitter (it sets Q(t, Z*)) | nebular modules | `ties={"nebular_lines.logzsol": "param:logzsol_neb"}` |
| `gas_logz` | log10 Zgas/Z⊙ | a parameter, shared by the emulator (nebular continuum is baked in) and the nebular modules | both | rename in the module: `NebularLines(gas_logz="gas_logz_lines")` |
| `mass_formed` | M⊙ | stellar emitter | `AGNLines("mass")` only | default AGN modes don't use it |
| `ln_L5500_intrinsic` | ln L⊙/Hz; the galaxy de-reddened by the `dust2` screen only, as Prospector's `add_dust` treats the AGN | stellar emitter | `AGNDisk("galaxy_5500")` only | default `AGNDisk("absolute")` doesn't use it |
| `agn_log_l5500` | log10 λLλ(5500)/L⊙ | AGNDisk | `AGNLines("disk")` only | — |
| `zred` | shared parameter | — | emulator (age bins), distances, line λ_obs, IGM | always shared |
| dust: `dust2, dust_index, dust_ratio, dust1_index, dust4, dust4_index` | τ_V, index | parameters | emulator (baked in) **and** `DustAttenuation` for the neb/AGN channels | give a channel its own screen: `DustAttenuation(screens={"agn_diffuse": Screen("dust2_agn", "kc13", "dust_index")}, channel_screens={"agn": ("agn_diffuse",)})` (`Screen` from `prospect.spectral`) |

The "SFR tracers, metallicity, etc." of whichever stellar emulator you use are exactly these
provided quantities. Any emulator (Prospector-α, a Bagpipes-trained network, your own) only has to
provide `sfr_young`, `logzsol` and `mass_formed` for the nebular and AGN modules to work unchanged.
`sfr_young` is defined on fixed young-age windows, not on a particular SFH parameterisation, for
that reason.

### B. Parameters per module

| module | parameters (default) | notes |
|---|---|---|
| `SpeculatorContinuum` (α preset) | `logzsol` (req.), `logsfr_ratios`[6] (0), `dust2` (req.), `dust_index` (0), `dust_ratio` (1), `fagn` (1e-5), `agn_tau` (20), `gas_logz` (0), `zred` (shared, 0), `logmass` or `mass` | verified map above; the torus stays inside the emulator |
| `SpeculatorContinuum` (other network) | whatever its `inputs=[EmulatorInput(...)]` map says; `sfh=callable` to provide `sfr_young` | `output_units="ln_maggies_10pc"` / `"ln_Lnu"` / `"ln_Llambda"` |
| `NebularLines` | `gas_logz` (0), `gas_logu` (−2) | requires `sfr_young, logzsol`; channels `neb_young` (dust1+dust2) / `neb_old` (dust2); `lines=`/`exclude=` subsets |
| `NebularContinuum` | same | only for emitters **without** nebular continuum (the stock α networks have it). Needs a table built with `--continuum` |
| `AGNDisk` | `log_lagn_5500` = log10 λLλ(5500 Å)/L⊙ (−10) **[default, separable]**, or `fagn_bbb` / `log_fagn_bbb` with `normalization="galaxy_5500"` (Wang+24); `agn_alpha_nu` (−0.44) for `template="powerlaw"` | channel `agn`, attenuated by `dust2` (+ `dust4`) |
| `AGNLines` | `log_lhbeta_agn` = log10 L_Hβ/L⊙ (0) **[default]**, or `agn_elum` (L⊙(Hβ)/M⊙, Prospector) or `log_hbeta_to_l5500` (−2.5, tied to the disk) | Richardson+14 ratios as in `AGNSpecModel`; channel `agn_lines`, unattenuated by default (as in Prospector) |
| `DustAttenuation` | `dust2` (0), `dust_index` (0), `dust_ratio` (1) or `dust1` (`birth="dust1"`), `dust1_index` (−1), `dust4` (0), `dust4_index` (−0.8) | curves `kc13` (α), `calzetti`, `power_law`, `reddy`; identical to `fake_fsps.attenuate` |
| `IGMAbsorption` | `zred`, `igm_factor` (1) | Madau95, identical to `fake_fsps.add_igm`; default targets intrinsic channels only |

## Usage

### Prospector-α emulator + nebular lines (the new default you probably want)

```python
from prospect.spectral import SpectralModel, SpeculatorContinuum, NebularLines, DustAttenuation
from prospect.models import JaxSceneModel, PixelGrid, priors

sm = SpectralModel([
    SpeculatorContinuum("/path/to/speculator/trained_models/prospector_alpha"),
    NebularLines(),              # L = SFR_young x Lambda(logzsol, gas_logz, gas_logu)
    DustAttenuation("kc13"),     # same dust2/dust_index/dust_ratio as the emulator
])
print(sm.describe())             # links, channels, all parameters with defaults

shared = {"zred": {"N": 1, "isfree": False, "init": 0.3},
          "gas_logu": {"N": 1, "isfree": False, "init": -2.0}}
spatial = {"logmass": {..., "N": 1}, "logzsol": {...}, "logsfr_ratios": {"N": 6, ...},
           "dust2": {...}, "dust_ratio": {...}}
model = JaxSceneModel(shared, spatial, PixelGrid(10, 10, 0.06))
log_post = model.build_log_posterior_fn(observations, sm)     # sm is passed as `sps`
```

### Prospector's AGN model (Wang+24 disk, Prospector-style lines)

```python
from prospect.spectral import AGNDisk, AGNLines
sm = SpectralModel([SpeculatorContinuum(md), NebularLines(),
                    AGNDisk(normalization="galaxy_5500"),    # fagn_bbb = L_AGN/L_gal at 5500 A
                    AGNLines(normalization="mass"),          # agn_elum in Lsun(Hb)/Msun formed
                    DustAttenuation("kc13")])                # AGN gets dust2 (+ dust4)
```

The separable version needs no stellar quantity: `AGNDisk()` with `log_lagn_5500` and
`AGNLines()` with `log_lhbeta_agn`. To tie the lines to the disk, use `AGNLines("disk")` with
`log_hbeta_to_l5500`.

### Untying a link

```python
from prospect.spectral import param_quantity
sm = SpectralModel([SpeculatorContinuum(md), NebularLines(),
                    param_quantity("sfr_young", "log_sfr_young", log=True)],
                   ties={"sfr_young": "from:log_sfr_young"})   # nebular SFR is now free per pixel
```

`ties` also accepts `"param:<name>"` (use a parameter as-is) and callables `f(p, xp)` (for
functions of already-declared parameters). A key can be scoped to one consumer, e.g.
`"nebular_lines.logzsol"`.

### Writing a new emission mechanism

```python
import numpy as np
from prospect.spectral import Emitter, Parameter, ChannelInfo, Output, LN10

class PowerLawXRB(Emitter):
    channels = {"xrb": ChannelInfo("continuum", attenuated=False)}

    def __init__(self):
        super().__init__(name="xrb")
        self.parameters = [Parameter("log_lxrb", -10.0, "log10 Lsun/Hz", "at 1 um")]
        self.requires = ["sfr_young"]    # quantities it reads arrive in q["sfr_young"]

    def setup(self, model):
        self._ln_shape = -0.5 * np.log(model.wave / 1e4)

    def __call__(self, p, q, ctx, xp):
        ln = p["log_lxrb"][:, None] * LN10 + self.const("_ln_shape", xp)[None, :]
        return Output(continuum={"xrb": ln})
```

Write with `xp` operations only, and fetch numpy constants through `self.const` (which caches them
safely outside `jit`). The component then works in both scene models and is differentiable. Add
`"xrb": ("diffuse",)` to `DustAttenuation(channel_screens=...)` if it should be attenuated. It
gets the diffuse screen by default, with a warning.

### Emulating Bagpipes (recipe, not yet built)

1. Train a speculator-style network on Bagpipes stellar spectra, ideally dust-free, and load it
   with `SpeculatorContinuum(model_dir, inputs=[EmulatorInput(...)...], output_units=...,
   sfh=my_sfr_young_fn, attenuated=False)`. `sfh` computes `sfr_young` from the Bagpipes SFH
   parameters.
2. Add `Derived(lambda p, q, xp: {"dust2": p["Av"] / 1.086, ...})` to map Bagpipes dust parameters.
3. Use `DustAttenuation("calzetti")` or add Bagpipes' CF00 curve to `CURVES`.
4. For Bagpipes' own Cloudy grids, write a table in the `NebularTable` format (axes `logzsol`,
   `gas_logz`, `gas_logu`, `windows_yr`, `ln_line`) and pass it to `NebularLines(table=...)`.

### Nebular tables

`prospect/spectral/data/nebular_lines_fsps_mist.npz` (800 kB, shipped) comes from
`scripts/build_nebular_tables.py`. It contains the Cloudy line grids in FSPS
(`$SPS_HOME/nebular/ZAU_ND_mist.lines`, 11 Zgas × 10 ages × 7 logU × 166 lines) combined with
FSPS SSP ionising-photon rates Q(t, Z*) for MIST + Chabrier, on 11 values of log Z* from −2 to 0.5.
For each window, `Λ = ∫ Q(t) ℓ(Zgas, t, U) dt`, log-interpolated in age exactly as
`add_nebular.f90`. At runtime the model does trilinear interpolation in ln Λ, clamped at the grid
edges like FSPS. Rebuild with a different IMF, isochrones or the continuum:

```bash
SPS_HOME=/path/to/fsps python scripts/build_nebular_tables.py --continuum --out neb_cont.npz
```

## Dust as a stage: design and speed

Your plan to emulate only the dust-free stellar templates and do AGN, lines and dust analytically
is supported as is. The emulator emits unattenuated young/old channels and `DustAttenuation`
applies birth-cloud + diffuse screens with the same code the nebular and AGN channels use now.

Measured cost of the scene log-posterior (JAX, 4 CPU cores, 4 filters, 5232-point grid, 40 repeats):

| grid | model | forward | value+grad |
|---|---|---|---|
| 10×10 | emulator only | 3.4 ms | 6.1 ms |
| 10×10 | + nebular lines + AGN disk + AGN lines + dust | 3.8 ms | 6.8 ms |
| 20×20 | emulator only | 6.0 ms | 24.8 ms |
| 20×20 | + nebular lines + dust | 9.1 ms | 31.4 ms |
| 20×20 | + nebular + AGN disk + AGN lines + dust | 9.9 ms | 41.2 ms |

Lines are nearly free: they are 166 numbers per pixel and go through filters as delta functions.
The dust screens are cheap. What costs is every extra **full-resolution continuum channel**
(n_pix × n_wave, forward and backward): the AGN disk alone is most of the 1.65×. A dust-free
emulator with young/old channels plus a dust stage should therefore cost roughly one or two extra
channels, so ~1.3–1.8× on the gradient at this size on CPU, and less on GPU, where these are
bandwidth-bound elementwise operations. It stays cheap because channels are summed in linear
space, not with `logaddexp`, which by itself was costing 2× on the gradient in a first version.
If your filters cover a narrow range, `SpeculatorContinuum(wave_range=(lo, hi))` slices the PCA
columns. For the stock grid it didn't help much, because 75% of its points lie at 0.4–1.1 µm anyway.

## Validation (all in `tests/`)

- `tests/test_spectral_model.py` (26 tests, needs no FSPS or emulator). It covers parameter
  broadcasting, link resolution and error messages, ties and `param_quantity`, the line-list
  union, channel sums, and the SFR ∝ nebular scaling and dust. The continuity SFRs match
  `transforms.logsfr_ratios_to_masses` to 1e-10 and the xp `zred_to_agebins` matches the Prospector
  one to 2e-3 dex. The attenuation curves match `fake_fsps.attenuate` and IGM matches
  `fake_fsps.add_igm` to machine precision. It also covers the AGN normalisation modes, a fake
  speculator network against an independent forward pass, the unit conversions, `wave_range`,
  numpy ≡ JAX, finite gradients, and legacy `JaxSpeculatorBasis` ≡ new emitter. Scene photometry
  is checked against a hand integration (1e-6), `JaxSceneModel` against `SceneModel`, and the
  posterior gradient is finite.
- `tests/test_spectral_fsps.py` (skipped without python-fsps). NebularLines is checked against
  FSPS lines for 3 settings, including dust and off-grid U. With `SPECULATOR_MODEL_DIR` set, the
  test above checks the stock-emulator conventions against FSPS.
- The existing suite (102 tests) still passes.

## Behaviour changes for existing code

1. **Legacy `DEFAULT_PARAM_MAP` fixed:** `logzsol` and `gas_logz` are no longer multiplied by
   ln10. Earlier fits fed the network 2.3× more extreme metallicities than the parameter said.
2. **Flux normalisation fixed** in both scene models (legacy bases included, since they now go
   through the same path). The output is treated as ln Fν maggies at 10 pc, and the filter weights
   are Fν weights with Prospector's (1+z). Before this, photometry was too bright by λ²/c ×
   e^29.81 (≈90× at 5500 Å, ≈1200× at 2 µm), so inferred masses were ~2 dex low and colours were
   tilted redwards. The old ln-Lλ assumption from the "fix units vol 2/3" commits was the wrong
   one of the two candidates. Initial `logmass` values tuned against the old normalisation will
   look ~2 dex off now.
3. The JAX luminosity distance used Simpson's rule on an even number of points (1% low, i.e. 2%
   in flux). It now uses `prospect.spectral.cosmology`, which agrees with astropy WMAP9 to <4e-4.
4. The numpy `SceneModel` filter cache is keyed by (filter, z), so it is correct for free `zred`.
   The JAX continuum filter matrix is still frozen at the initial `zred`, as before. Line weights
   are recomputed inside the trace.
5. Defaults for inputs you don't put in the config differ from the legacy basis: `dust_ratio` = 1
   (legacy `dust1_fraction` fell back to 0) and `agn_tau` = 20 (legacy 0 → floored to 5). With all
   inputs explicit, the legacy and new paths are identical (tested). The new α preset calls the
   birth-cloud ratio `dust_ratio` (Prospector's name); the legacy map keeps `dust1_fraction`.
6. `import prospect` no longer needs `$SPS_HOME`: the Nenkova torus file loads on first use.
   `pyproject.toml` had an unterminated string that stopped pytest from starting; fixed. It now
   also ships `agn_data/*.txt` and the nebular table as package data.
7. `profile_forward_model` in `fitting/diagnostics.py` profiles the new stages
   (`spectral_model_evaluate`, normalisation, filter projection, PSF, rebin).

## Caveats and open questions

- **Lyα**: included, as in FSPS and Prospector. It is Case-B Lyα from Cloudy, with no escape
  fraction and no IGM. If your blue filters see rest 1216 Å, use
  `NebularLines(exclude=["Ly-alpha 1215"])` or add `IGMAbsorption`.
- **Rest < 1216 Å of the emulator**: I didn't check whether the training spectra include IGM
  absorption. The FSPS comparison used 1300 Å–5 µm.
- **Q(H)**: MIST (rotating) + C3K gives Hα ≈ 3.1e41 erg/s per M⊙/yr, 1.7× Kennicutt's
  Starburst99-based calibration. This is a property of FSPS/MIST, not of this code. Other
  isochrones need a rebuilt table.
- The nebular link assumes the SFR is constant within each window ([0,10) and [10,20) Myr). For the
  α bins (0–30 Myr first bin) this is exact. A bursty parametric SFH should provide window-averaged
  SFRs.
- Interpolation is linear in ln L inside the (logzsol, gas_logz, gas_logu) grid and clamped
  outside it, so gradients are piecewise constant and zero outside the grid. Keep priors inside
  logzsol ∈ [−2, 0.5], gas_logz ∈ [−1.98, 0.2], gas_logu ∈ [−4, −1].
- `AGNDisk("galaxy_5500")` de-reddens the galaxy with `dust2` only (Prospector's AGN treatment),
  and the emulator output includes the torus and nebular continuum at 5500 Å. Both effects are
  small, but it isn't identical to Wang+24's `gal_tot` (young+old, no dust).
- The 1.3% numpy-vs-JAX difference on *resampled* images is the existing mismatch between
  skimage `resize(anti_aliasing=True)` and `jax.image.resize`. It is unrelated to this change, but
  worth aligning.

## Files

New: `prospect/spectral/{__init__,base,speculator,nebular,nebular_build,agn,attenuation,igm,sfh,cosmology}.py`,
`prospect/spectral/data/nebular_lines_fsps_mist.npz`, `scripts/build_nebular_tables.py`,
`tests/test_spectral_model.py`, `tests/test_spectral_fsps.py`.
Modified: `models/scene_model.py`, `models/jax_scene_model.py`, `sources/speculator_basis.py`,
`sources/jax_speculator_basis.py`, `sources/fake_fsps.py`, `fitting/diagnostics.py`,
`fitting/jax_sampling.py` (docstring), `pyproject.toml`, `CLAUDE.md`.
