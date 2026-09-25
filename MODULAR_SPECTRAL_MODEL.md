# Modular spectral model (`prospect.spectral`)

This documents how the per-pixel spectrum is built in prospector2D: the component system, the unit
and log conventions that were tested along the way, and how to use and extend it. The main use
case is emulating only the stellar templates and doing everything else (dust, nebular emission,
IR re-emission, AGN) with separate modules.

## TL;DR

- The per-pixel SED is a `SpectralModel` built from **components**:
  - *emitters*: stellar emulator, young stars, nebular lines and continuum, AGN disk, torus and
    lines, dust emission
  - *stages*: dust attenuation, IGM
  - *derived* pieces: parameter mappings

  Both scene models take it as `sps` and keep their old interface,
  `SceneModel(shared_config, spatial_config, grid)`. Every parameter of every module can be shared
  or spatial, exactly as before. The legacy `SpeculatorBasis`/`JaxSpeculatorBasis` still work and
  are wrapped automatically.
- **Speculator for the stellar templates only: yes, today, with the stock networks.**
  `SpeculatorContinuum(model_dir, intrinsic=True)` pins the network's dust and torus inputs to zero,
  so it returns the dust-free stellar (+ nebular continuum) spectrum. It then splits that spectrum
  at 10 Myr into young and old parts using an exact FSPS table for the young stars. Everything else
  comes from modules: `DustAttenuation` (birth cloud + diffuse), `NebularLines`, `DustEmission`
  (DL07 energy balance), `AGNTorus` and the AGN disk and lines.
  - The modules alone, fed FSPS's own young/old stars, reproduce full FSPS to ≤0.6% (typically
    ≤0.3%) from 1200 Å to 300 µm.
  - With the stock network as the stellar input, the modular chain matches FSPS as well as the
    stock network does in UV–NIR, and much better at 5–30 µm.
  - With `max_resolution=500` a gradient costs 1.0–1.2× what the stock setup you ran before
    cost.
- Components are linked by **quantities** (`sfr_young`, `logzsol`, `mass_formed`, `L_bol_star`,
  `L_absorbed`, ...) that one component provides and another requires. That is how the stellar
  emulator's SFR and metallicity drive the nebular emission, and how the absorbed luminosity drives
  the IR, without the modules knowing about each other. The model resolves all links at
  construction and fails loudly on anything missing.
- **Unit bug, fixed.** The stock speculator networks output **ln Fν in maggies for 1 M⊙ at 10 pc**
  (= ln Lν[L⊙/Hz] + 29.81), not ln Lλ[L⊙/Å]. `logzsol` and `gas_logz` go into the network in
  **log10**, not ln. The previous code got both wrong, with a λ²-shaped flux error: ×90 at 5500 Å,
  ×1200 at 2 µm. See [Behaviour changes](#behaviour-changes-for-existing-code).

## Unit and log conventions (tested, not assumed)

I downloaded the stock `trained_models/prospector_alpha/{100_400,400_1100,1100_30000}/model.pkl`
from the speculator repo. They load without TensorFlow via a stub for TF's `ListWrapper`. I ran
the network against python-fsps: `FastStepBasis`, MIST + C3K, 7-bin continuity SFH with
`zred_to_agebins`, `dust_type=4`, `imf_type=1`, nebular continuum on and lines off, DL07 and the
Nenkova torus. The residuals (emulator − FSPS) are in natural log over 1300 Å–5 µm:

| quantity | convention | evidence |
|---|---|---|
| network output | **ln(Fν / maggies) of 1 M⊙ formed at 10 pc**, rest frame = ln Lν[L⊙/Hz] + ln(to_cgs/3631 Jy) = ln Lν + **29.8117** | as ln Lν: offset 29.86, scatter 0.13. As ln Lλ or log10 Lλ: scatter 0.6–0.9 with a λ² tilt |
| θ0 `logzsol` | **log10 Z/Z⊙** (the speculator demo labels it ln, which is wrong) | at logzsol = −1: scatter 0.061 as log10 vs 0.206 as ln |
| θ1–6 `logsfr_ratios` | **log10** (Prospector) | 0.123 vs 0.235 plus a 0.5 offset if ×ln10 |
| θ7 | √`dust2` (τ_V) | 0.14 vs 0.31 if linear |
| θ8, θ9 | `dust_index` (KC13), τ₁/τ₂ (= Prospector `dust_ratio`) | training mean of θ9 is 1.0 ± 0.33, i.e. the α prior ClippedNormal(1, 0.3) |
| θ10, θ11 | ln `fagn`, ln `agn_tau` | training means −5.2, 3.31 (= ln 27) |
| θ12 `gas_logz` | **log10** | 0.12 vs 2.3 if ×ln10 |
| θ13 `zred` | sets the SFH bins through `transforms.zred_to_agebins` (0–30, 30–100 Myr fixed, then log bins to t_univ) | residuals unchanged at z = 0.05 and 2 |
| emission lines | **not in the emulator** | as you found from the residuals |
| at `dust2 = 0` | UV–NIR as accurate as at any other `dust2`: ln residual UV ±0.05, optical −0.07, NIR −0.13…+0.07 | this is what makes `intrinsic=True` possible |

Prospector and FSPS conventions, from their code:

- FSPS `get_spectrum(peraa=False)` returns L⊙/Hz per M⊙ formed; `emline_luminosity` is in L⊙.
- Prospector `flux_norm`: maggies = Lν · mass · to_cgs/(3631 Jy) · (1+z)/dfactor. Line flux =
  L · to_cgs/dfactor, with no (1+z).
- `logzsol`, `gas_logz`, `logsfr_ratios`, `logmass` are log10. `dust2` is τ_V.

Canonical units inside the framework:

- Continuum channels: **Lν [L⊙/Hz], absolute** (mass applied), rest frame, passed in ln or linear
  form.
- Lines: **L [L⊙]** at rest vacuum wavelengths.
- Photometry: `maggies = Σ Fν T c dλ /(λ · ab_zero_counts)` for the continuum and
  `F_line T(λ_obs) λ_obs / ab_zero_counts` per line. This is sedpy's photon-counting convention;
  a test checks it against a hand integration to 1e-6.

## Use case: speculator for the stellar templates, modules for the rest

```python
from prospect.spectral import (SpectralModel, SpeculatorContinuum, NebularLines, DustAttenuation,
                               DustEmission, AGNTorus)
from prospect.models import JaxSceneModel, PixelGrid, priors

sm = SpectralModel([
    SpeculatorContinuum(model_dir, intrinsic=True,   # dust-free stars + nebular continuum
                        max_resolution=500),          # optional, see "Speed"
    NebularLines(),              # L_line = SFR_young x Lambda(logzsol, gas_logz, gas_logu)
    DustAttenuation("kc13"),     # birth cloud on young stars + lines, diffuse on everything
    DustEmission(),              # DL07, energy balance with the absorbed luminosity
    AGNTorus("fagn"),            # Nenkova+08, L_torus = fagn x L_bol,stars (FSPS definition)
])
print(sm.describe())             # what links to what, and every parameter with its default
```

`describe()` shows how the pieces connect:

```
[emitter] stellar           channels stellar_young, stellar_old (intrinsic)
                            fixed inputs: dust2=0, dust_index=0, dust_ratio=0, fagn=1e-05, agn_tau=20
                            provides sfr_young, logzsol, mass_formed, L_bol_star, ...
[emitter] nebular_lines     requires sfr_young <- stellar, logzsol <- stellar
[emitter] agn_torus         requires L_bol_star <- stellar
[stage]   dust              attenuates stellar_young: diffuse + birth; stellar_old: diffuse;
                            neb_young: diffuse + birth; neb_old: diffuse; agn_torus: diffuse
                            provides L_absorbed, tau_diffuse
[emitter] dust_emission     requires L_absorbed <- dust, tau_diffuse <- dust
```

Parameters now belong to the physics they describe: `dust2, dust_index, dust_ratio` to the dust
stage, `fagn, agn_tau` to the torus, `duste_umin, duste_qpah, duste_gamma` to dust emission. The
emulator keeps only `logmass, logzsol, logsfr_ratios, gas_logz, zred`.

### The scene configs are what they were

```python
T = lambda lo, hi: priors.TopHat(mini=lo, maxi=hi)
shared = {
    "zred":        {"N": 1, "isfree": False, "init": 0.3},
    "gas_logu":    {"N": 1, "isfree": False, "init": -2.0},
    "dust_index":  {"N": 1, "isfree": True,  "init": 0.0, "prior": T(-1.0, 0.4)},
    "duste_umin":  {"N": 1, "isfree": True,  "init": 1.0, "prior": T(0.1, 25.0)},
}
spatial = {                      # N is per pixel, as before
    "logmass":       {"N": 1, "isfree": True, "init": logmass_map.ravel(), "prior": T(6, 12)},
    "logzsol":       {"N": 1, "isfree": True, "init": -0.5, "prior": T(-1.9, 0.19)},
    "logsfr_ratios": {"N": 6, "isfree": True, "init": 0.0,  "prior": T(-5, 5)},
    "dust2":         {"N": 1, "isfree": True, "init": 0.3,  "prior": T(0, 4)},
    "dust_ratio":    {"N": 1, "isfree": True, "init": 1.0,  "prior": T(0, 2)},
    "fagn":          {"N": 1, "isfree": True, "init": 1e-3, "prior": T(1e-5, 3)},
}
model = JaxSceneModel(shared, spatial, PixelGrid(20, 20, 0.06))
log_post = model.build_log_posterior_fn(observations, sm)          # sm goes where sps went
```

Anything you leave out (`gas_logz`, `duste_qpah`, `duste_gamma`, `agn_tau`, `dust1_index`, ...)
is fixed at the default that `describe()` prints. To generate the dicts instead:

```python
shared, spatial = sm.scene_configs(
    spatial=["logmass", "logzsol", "logsfr_ratios", "dust2", "dust_ratio", "fagn"],
    free={"logmass": T(6, 12), "logzsol": T(-1.9, 0.19), "logsfr_ratios": T(-5, 5),
          "dust2": T(0, 4), "dust_ratio": T(0, 2), "fagn": T(1e-5, 3), "duste_umin": T(0.1, 25)},
    init={"logmass": logmass_map.ravel(), "zred": 0.3})
```

This lists every parameter of the model explicitly. Parameters in `spatial` get per-pixel
entries, everything else is shared, parameters not in `free` are fixed, and it refuses to make a
scene-wide parameter such as `zred` spatial.

### What each piece does, and how it compares to FSPS

- **Intrinsic stars** (`intrinsic=True`). The network is evaluated at `dust2 = 0`, which also
  switches off its dust emission because nothing is absorbed, and with the torus at its training
  floor. What is left is stars plus nebular continuum.
- **Young/old split** (`young_split=True`, the default in intrinsic mode). FSPS applies birth-cloud
  dust only to stars younger than 10 Myr. Per unit SFR those stars and their nebular continuum
  depend only on metallicity (and gas Z, U), so they come from exact FSPS tables:
  `young_stars_fsps_mist.npz` and `nebular_cont_fsps_mist_svd.npz`, times the emulator's own
  `sfr_young`. The old part is the network total minus the young part, floored at 1e-4 of the
  total. Network errors therefore land in the old part and are not amplified by the split.
- **Dust emission.** FSPS's energy balance with self-absorption iterates to convergence; its
  limit has a closed form, `L_dust = S·T_diff·L_abs / ∫ S·T_diff dν`, which is what is computed
  (exact and differentiable). `S` is bilinear in (qpah, Umin) with a mixture weight γ, as in FSPS.
  `L_absorbed` counts every channel the dust stage attenuates, lines included. The dust mass is
  also provided (`dust_emission.log_dust_mass`, FSPS convention).
- **Torus.** FSPS's `agn_dust`: Nenkova templates interpolated in `agn_tau`, scaled by
  `fagn × L_bol,stars` and seen through the diffuse screen. `AGNTorus("absolute")` with
  `log_ltorus` is the separable alternative.

Validation against python-fsps, as ln(model/FSPS) mean ± scatter per band (these are also tests):

| setup | UV 0.13–0.3 µm | opt 0.3–1 µm | NIR 1–5 µm | MIR 5–30 µm |
|---|---|---|---|---|
| FSPS young/old stars → dust + dust emission + torus + lines (modules only), max \|Δ ln\| | 0.0000 | 0.006 | 0.002 | 0.003 |
| stock network, dust baked in, flat SFH, dust2 = 0.3 | +0.02±0.04 | −0.06±0.07 | −0.01±0.05 | −0.29±0.30 |
| **modular chain** (intrinsic network + modules), same galaxy | +0.02±0.06 | −0.07±0.07 | +0.02±0.07 | −0.05±0.04 |
| modular chain, rising SFH, dust2 = 1 | +0.01±0.17 | −0.12±0.07 | −0.14±0.06 | −0.10±0.02 |
| modular chain, flat SFH, fagn = 0.3 | +0.03±0.07 | −0.07±0.07 | +0.01±0.05 | +0.01±0.02 |
| intrinsic network *without* the young split, rising SFH, dust2 = 1 | **+1.22±0.14** | +0.45±0.19 | −0.07±0.05 | −0.15±0.02 |

The UV–NIR residuals of the modular chain are the network's own, identical to the stock setup. In
the MIR the modular chain is much better. The stock networks have no dust-emission inputs, and
their baked-in dust emission disagrees with FSPS's DL07 at Prospector's default `duste_*`. Most
likely they were trained with other `duste_*` values, but I can't check that. The last row is why the split is on by default: without it, young stars miss their
birth-cloud dust.

### Going further: an emulator for the old stars only

The cheapest and cleanest end point is a network trained on **dust-free stars older than 10 Myr**
(no nebular emission, no dust emission, no torus). Inputs would be `logzsol`, the SFH parameters
and `zred`, so there are no dust or AGN dimensions for it to learn. Young stars, nebular emission,
dust and IR then all come from exact tables and modules:

```python
sm = SpectralModel([
    SpeculatorContinuum(old_star_dir, inputs=MY_INPUTS, n_inputs=len(MY_INPUTS),
                        output_units="ln_Lnu", attenuated=False, channel="stellar_old"),
    YoungStars(),                # < 10 Myr stars from FSPS SSPs, per unit SFR
    NebularContinuum(), NebularLines(),
    DustAttenuation("kc13"), DustEmission(), AGNTorus("absolute"),
])
```

`sfh=` on the emulator (default: continuity bins from `zred`) provides `sfr_young`, so the young
stars and nebular emission follow the emulator's SFH. To use `AGNTorus("fagn")` here, sum the two
stellar luminosities with a `Derived` component (`L_bol_star + L_bol_young`) and tie the torus to
it. The tables are built with `scripts/build_spectral_tables.py`, so a different IMF or isochrone
set means one rebuild.

## Architecture

```
params ──► [derived]   e.g. Av,eta → dust2,dust1 ; ContinuitySFH ; param_quantity
             ▼
         [emitters]    SpeculatorContinuum ─► sfr_young, logzsol, mass_formed, L_bol_star,
             │                                ln_L5500(_intrinsic)
             │         YoungStars          ◄─ sfr_young, logzsol          ─► L_bol_young
             │         NebularLines / NebularContinuum ◄─ sfr_young, logzsol (+ gas_logz, gas_logu)
             │         AGNDisk             ─► agn_log_l5500
             │         AGNLines            ◄─ mass_formed | agn_log_l5500 (mode dependent)
             │         AGNTorus            ◄─ L_bol_star ("fagn" mode)
             ▼ channels: stellar | stellar_young, stellar_old, neb_*, nebc_*, agn, agn_torus, ...
         [stages]      DustAttenuation ─► L_absorbed, tau_diffuse ; IGMAbsorption
             ▼
         [emitters]    DustEmission        ◄─ L_absorbed, tau_diffuse
             ▼
         SpectralOutput: lnu (n_pix, n_wave), line_lum (n_pix, n_lines), quantities
```

- **Parameters are shared by name.** Each one is shared or spatial in the scene config, and the
  model broadcasts accordingly.
- **Quantities are resolved once, at construction:** (1) an explicit `ties=` entry, then (2) the
  first component that provides it, then (3) a parameter of that name. Anything else raises
  `ValueError` naming the component and the missing quantity. The evaluation order is a
  topological sort, which is why dust emission runs after the dust stage without you ordering
  anything. Providers are told which of their quantities are used, so e.g. `L_absorbed` is only
  computed when something needs it.
- **Channels** carry an `attenuated` flag. The dust stage only touches intrinsic channels, with
  default screens per channel name that you can override. Emitters can return channels as
  ln Lν or linear Lν; linear saves exp/log passes, which matter for gradients.
- **One code path for numpy and JAX.** The numpy `SceneModel` and the jit/grad `JaxSceneModel` run
  the same components (agreement 5e-5). There is no TensorFlow dependency.

## Parameter registry

### A. Quantities that link modules

| quantity | units / shape | default provider | consumers | untie with |
|---|---|---|---|---|
| `sfr_young` | M⊙/yr, `(n_pix, 2)`: mean SFR in [0,10) and [10,20) Myr | stellar emitter's SFH (α: `logmass, logsfr_ratios, zred`) | NebularLines/Continuum, YoungStars, young split | `param_quantity("sfr_young", "log_sfr_young", log=True)` + `ties={"sfr_young": "from:log_sfr_young"}` |
| `logzsol` | log10 Z*/Z⊙ | stellar emitter | nebular modules (Q(t, Z*)), YoungStars | `ties={"nebular_lines.logzsol": "param:logzsol_neb"}` |
| `gas_logz` | log10 Zgas/Z⊙ | a parameter shared by the emulator and the nebular modules | both | `NebularLines(gas_logz="gas_logz_lines")`; tie to the stars with `param_ties={"gas_logz": "logzsol"}` |
| `mass_formed` | M⊙ | stellar emitter | `AGNLines("mass")` | default AGN modes don't use it |
| `L_bol_star` | L⊙ | intrinsic stellar emitter (grid integral + young-star EUV) | `AGNTorus("fagn")` | `AGNTorus("absolute")` |
| `L_absorbed` | L⊙ | DustAttenuation (all channels it attenuates, or `energy_balance=[...]`) | DustEmission | — |
| `tau_diffuse` | callable λ → (n_pix, n_λ) | DustAttenuation | DustEmission (self-absorption) | — |
| `ln_L5500_intrinsic` | ln L⊙/Hz | stellar emitter | `AGNDisk("galaxy_5500")` | default `AGNDisk("absolute")` |
| `agn_log_l5500` | log10 λLλ(5500)/L⊙ | AGNDisk | `AGNLines("disk")` | — |
| `zred` | shared parameter | — | emulator (age bins), distances, line λ_obs, IGM | always shared |
| dust: `dust2, dust_index, dust_ratio, dust1_index, dust4, dust4_index` | τ_V, index | parameters | DustAttenuation (and the stock emulator, when not intrinsic) | per-channel screens: `DustAttenuation(screens={"agn_diffuse": Screen("dust2_agn", "kc13", "dust_index")}, channel_screens={"agn": ("agn_diffuse",)})` |

### B. Parameters per module

| module | parameters (default) | notes |
|---|---|---|
| `SpeculatorContinuum` (α, dust baked in) | `logzsol` (req.), `logsfr_ratios`[6] (0), `dust2` (req.), `dust_index` (0), `dust_ratio` (1), `fagn` (1e-5), `agn_tau` (20), `gas_logz` (0), `zred` (shared), `logmass` or `mass` | channel `stellar`, pre-attenuated |
| `SpeculatorContinuum(intrinsic=True)` | `logzsol`, `logsfr_ratios`, `gas_logz`, `zred`, `logmass`, `gas_logu` (−2, for the young split) | dust/torus inputs pinned; channels `stellar_young`/`stellar_old` (or `stellar_nosplit`); `max_resolution=R` bins the output |
| `SpeculatorContinuum` (your network) | whatever `inputs=[EmulatorInput(...)]` says; `sfh=callable` provides `sfr_young` | `output_units="ln_maggies_10pc" / "ln_Lnu" / "ln_Llambda"` |
| `YoungStars` | — (reads `sfr_young`, `logzsol`) | channel `stellar_young` |
| `NebularLines` | `gas_logz` (0), `gas_logu` (−2) | channels `neb_young` / `neb_old`; `lines=` / `exclude=` |
| `NebularContinuum` | same | shipped SVD table; only for emitters without nebular continuum |
| `DustAttenuation` | `dust2` (0), `dust_index` (0), `dust_ratio` (1) or `dust1`, `dust1_index` (−1), `dust4` (0), `dust4_index` (−0.8) | curves `kc13`, `calzetti`, `power_law`, `reddy` (≡ `fake_fsps.attenuate`) |
| `DustEmission` | `duste_umin` (1), `duste_qpah` (4), `duste_gamma` (1e-3) | DL07; channel `dust_emission` |
| `AGNTorus` | `fagn` (1e-5) with `"fagn"`, or `log_ltorus` (0) with `"absolute"`; `agn_tau` (20) | Nenkova+08; channel `agn_torus` (diffuse screen) |
| `AGNDisk` | `log_lagn_5500` (−10) **[default]**, or `fagn_bbb` / `log_fagn_bbb` with `"galaxy_5500"` (Wang+24); `agn_alpha_nu` for `"powerlaw"` | channel `agn` (diffuse + `dust4`) |
| `AGNLines` | `log_lhbeta_agn` (0) **[default]**, `agn_elum` (`"mass"`, Prospector) or `log_hbeta_to_l5500` (`"disk"`) | Richardson+14; channel `agn_lines`, unattenuated as in Prospector |
| `IGMAbsorption` | `zred`, `igm_factor` (1) | Madau95 (≡ `fake_fsps.add_igm`) |

## Other usage

### Stock network with dust baked in, plus nebular lines

```python
sm = SpectralModel([SpeculatorContinuum(model_dir), NebularLines(), DustAttenuation("kc13")])
```

Here the dust stage only attenuates the lines, using the same `dust2`/`dust_ratio` the network
sees. This is the minimal fix of the setup you had, but the IR stays whatever the network learned.

### Prospector's AGN model

```python
sm = SpectralModel([SpeculatorContinuum(model_dir), NebularLines(),
                    AGNDisk(normalization="galaxy_5500"),    # fagn_bbb = L_AGN/L_gal at 5500 A
                    AGNLines(normalization="mass"),          # agn_elum in Lsun(Hb)/Msun formed
                    DustAttenuation("kc13")])
```

### Untying a link

```python
from prospect.spectral import param_quantity
sm = SpectralModel([SpeculatorContinuum(model_dir), NebularLines(),
                    param_quantity("sfr_young", "log_sfr_young", log=True)],
                   ties={"sfr_young": "from:log_sfr_young"})   # nebular SFR free per pixel
```

`ties` also accepts `"param:<name>"` and callables `f(p, xp)`. A key can be scoped to one
consumer, e.g. `"nebular_lines.logzsol"`.

### Tying one parameter to another

`ties` links *quantities*. To make a *parameter* follow another one, use `param_ties`:

```python
sm = SpectralModel([SpeculatorContinuum(model_dir, intrinsic=True), NebularLines(),
                    DustAttenuation("kc13")],
                   param_ties={"gas_logz": "logzsol"})     # or a callable f(p, xp)
```

The tied parameter is computed before any component runs, so the emulator, the young/old split
and the nebular lines all see the same value. It is no longer a parameter of the model: it is left
out of `scene_configs`, listed under "Tied parameters" by `describe()`, and setting it raises.
`JaxSceneModel` rejects Prospector's `depends_on`, which its compiled forward model would ignore.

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
        return Output(continuum={"xrb": ln})       # or continuum_lin={...} for linear L_nu
```

Use `xp` operations only, and fetch numpy constants through `self.const`, which caches them
safely outside `jit`. The component then works in both scene models and is differentiable. Map
its channel in `DustAttenuation(channel_screens=...)`; unmapped intrinsic channels get the diffuse
screen, with a warning.

### Emulating Bagpipes (recipe)

1. Train a network on Bagpipes stellar spectra (dust-free, ideally old stars only, as above), and
   load it with `SpeculatorContinuum(model_dir, inputs=[...], output_units=..., sfh=fn,
   attenuated=False)`.
2. Map Bagpipes dust parameters with `Derived(lambda p, q, xp: {"dust2": p["Av"] / 1.086, ...})`.
3. Use `DustAttenuation("calzetti")` or add Bagpipes' CF00 curve to `CURVES`.
4. For Bagpipes' Cloudy grids, write a table in the `NebularTable` format and pass it to
   `NebularLines(table=...)`.

### Data tables

All are built from `$SPS_HOME` by `scripts/build_spectral_tables.py`, with MIST + Chabrier and
FSPS's own constants, and shipped in `prospect/spectral/data`:

| file | content | size |
|---|---|---|
| `nebular_lines_fsps_mist.npz` | Cloudy lines × Q(t, Z*) integrated per unit SFR, 2 windows × 11 Z* × 11 Zgas × 7 U × 166 lines | 0.8 MB |
| `nebular_cont_fsps_mist_svd.npz` | nebular continuum, same axes, SVD with 16 components (max \|Δ ln L\| 0.005), 900 Å–100 µm | 0.3 MB |
| `young_stars_fsps_mist.npz` | ∫₀^10 Myr L_ssp dt per unit SFR, 11 Z* | 0.1 MB |
| `dust_emission_dl07.npz` | DL07 MW3.1, 7 qpah × 22 Umin × (δ, power law) | 1.1 MB |
| `agn_torus_nenkova08.npz` | Nenkova+08, 9 τ | 9 kB |

## Speed

Measured value+grad of the full scene log-posterior (JAX, 4 CPU cores, 8 filters FUV–MIPS24):

| model | `max_resolution` | n_wave | 10×10 fwd | 10×10 value+grad | 20×20 fwd | 20×20 value+grad |
|---|---|---|---|---|---|---|
| stock network + neb lines + dust stage | native | 5232 | 4.8 ms | 7.4 ms | 9.6 ms | 30.5 ms |
| stock network + neb lines + dust stage | 500 | 1354 | 3.4 ms | 4.5 ms | 5.3 ms | 11.7 ms |
| intrinsic network + split + lines + dust + dust emission + torus | native | 5232 | 9.8 ms | 29.5 ms | 48.3 ms | 101.8 ms |
| same | 1000 | 1670 | 5.5 ms | 8.0 ms | 28.9 ms | 39.0 ms |
| same | 500 | 1354 | 5.1 ms | 7.5 ms | 15.3 ms | 37.4 ms |

What costs is every extra **full-resolution continuum channel** (young, old, torus, dust
emission), each n_pix × n_wave in the forward and backward pass. Lines and screens are cheap. The
stock optical network samples at 0.9 Å (R ≈ 6000), which photometry doesn't need.
`max_resolution=R` folds a bin-average of ln Lν into the network's PCA basis, so the network
outputs the coarse grid directly at no runtime cost. Over FUV–W3 and random α parameters, the
99th-percentile photometric change is < 0.003 mag at R = 1000 and < 0.005 mag at R = 500, well
below the ~5% emulator accuracy. It is off by default. Use it for photometry, not spectra.

Two implementation choices keep the rest fast: channels are summed in linear space (a
`logaddexp` version cost 2× on the gradient), and dust emission is only computed where the DL07
templates are non-zero (λ ≥ 1 µm). On a GPU all of this is bandwidth-bound elementwise work, and
the relative overheads should be smaller.

## Validation (all in `tests/`)

- `tests/test_spectral_model.py` (34 tests, needs no FSPS or emulator). It covers:
  - core machinery: broadcasting, link resolution and error messages, ties, `param_quantity`,
    line-list union, channel sums, `scene_configs` round-trip through `SceneModel`
  - SFH, curves and IGM against Prospector's `transforms` / `fake_fsps` (1e-10 / machine
    precision)
  - AGN normalisation modes
  - DustEmission energy conservation (bolometric luminosity conserved to 0.5% with dust
    emission), and `L_absorbed` only computed when used
  - torus normalisation, young-star SFR scaling, the shipped nebular continuum (Balmer jump)
  - a fake speculator network against an independent forward pass: units, intrinsic mode (pinned
    inputs, young + old = total), `max_resolution` equals the bin-mean of ln Lν
  - numpy ≡ JAX, finite gradients, legacy `JaxSpeculatorBasis` ≡ new emitter
  - scene photometry against a hand integration (1e-6), `JaxSceneModel` ≡ `SceneModel`
- `tests/test_spectral_fsps.py` (skipped without python-fsps):
  - nebular lines ≤ 3% of FSPS for 3 settings
  - FSPS young/old → dust + dust emission + torus + lines ≤ 1% of full FSPS at 1200 Å–300 µm
    (measured ≤ 0.6%)
  - YoungStars ≤ 0.5% (measured 0.1%)
  - with `SPECULATOR_MODEL_DIR` set: the stock-emulator conventions, and the modular emulator
    chain against FSPS
- The existing suite (102 tests) still passes: 144 in total.

## Behaviour changes for existing code

1. **Legacy `DEFAULT_PARAM_MAP` fixed:** `logzsol` and `gas_logz` are no longer multiplied by
   ln10. Earlier fits fed the network 2.3× more extreme metallicities than the parameter said.
2. **Flux normalisation fixed** in both scene models, legacy bases included. Photometry was too
   bright by λ²/c × e^29.81 (≈90× at 5500 Å, ≈1200× at 2 µm), so inferred masses were ~2 dex low
   and colours were tilted redwards. The ln-Lλ assumption from the "fix units vol 2/3" commits was
   the wrong one of the two candidates. Initial `logmass` values tuned against the old
   normalisation will look ~2 dex off now.
3. The JAX luminosity distance used Simpson's rule on an even number of points (1% low, i.e. 2%
   in flux). It now agrees with astropy WMAP9 to < 4e-4.
4. The numpy `SceneModel` filter cache is keyed by (filter, z), so it is correct for free `zred`.
   The JAX continuum filter matrix is still frozen at the initial `zred`, as before. Line weights
   are recomputed inside the trace.
5. Defaults for network inputs missing from the config differ from the legacy basis:
   `dust_ratio` = 1 (legacy `dust1_fraction` fell back to 0) and `agn_tau` = 20 (legacy 0 →
   floored to 5). With all inputs explicit the two paths are identical (tested).
6. `import prospect` no longer needs `$SPS_HOME` (the Nenkova file loads lazily). `pyproject.toml`
   had an unterminated string that stopped pytest from starting; fixed, and the data tables ship
   as package data.
7. `profile_forward_model` in `fitting/diagnostics.py` profiles the new stages.

## Caveats and open questions

- **Stock network, intrinsic mode.** The young split uses `gas_logu` (default −2) for the young
  nebular continuum it subtracts. If the networks were trained with another value, the split is
  slightly inconsistent. The effect is second order, because nebular continuum is a small
  fraction of young-star light.
- **`L_bol_star`** for the torus is the grid integral (1000 Å–30 µm) plus the young stars'
  luminosity blueward of the grid, which is where almost all EUV comes from. It includes the
  nebular continuum, a few-per-cent difference from FSPS's stellar `lbol`.
- **Lyα** is included, as in FSPS and Prospector: Case B, no escape fraction, no IGM. Use
  `NebularLines(exclude=["Ly-alpha 1215"])` or `IGMAbsorption` if blue filters see it.
- **Rest < 1216 Å of the emulator**: I didn't check whether the training spectra include IGM
  absorption.
- **Q(H)**: MIST (rotating) + C3K gives Hα ≈ 3.1e41 erg/s per M⊙/yr, 1.7× Kennicutt's
  Starburst99-based calibration. This is a property of FSPS/MIST.
- **Grid edges.** Interpolation in the nebular and dust tables is clamped at the grid edges
  (no extrapolation, like FSPS), so gradients are zero outside them. Keep priors inside:
  - logzsol ∈ [−2, 0.5], gas_logz ∈ [−1.98, 0.2], gas_logu ∈ [−4, −1]
  - duste_qpah ∈ [0.47, 4.58], duste_umin ∈ [0.1, 25]
  - agn_tau ∈ [5, 150]
- **Emulator training ranges.** The stock networks' input normalisation (midpoint ± 3σ) gives
  their training ranges, which match the Prospector-α priors: `logsfr_ratios` −5 to 5, `dust2`
  0 to 4, `dust_index` −1 to 0.4, `dust_ratio` 0 to 2, `fagn` 1e-5 to 3, `agn_tau` 5 to 150,
  `gas_logz` −2 to 0.5 and `zred` 0.5 to 2.5. `logzsol` was drawn from a mass–metallicity prior
  (normalisation centred at −0.37, σ 0.36) within the Prospector-α bound −1.98 to 0.19. Below
  z = 0.5 the oldest SFH bin is older than anything in the training set. The README has the full
  parameter table.
- `AGNDisk("galaxy_5500")` de-reddens the galaxy with `dust2` only, which is Prospector's AGN
  treatment.
- The 1.3% numpy-vs-JAX difference on *resampled* images is the existing mismatch between
  skimage `resize(anti_aliasing=True)` and `jax.image.resize`, unrelated to this change.

## Files

New: `prospect/spectral/{__init__,base,speculator,young,nebular,dust_emission,agn,attenuation,igm,sfh,cosmology,build_tables}.py`,
`prospect/spectral/data/*.npz`, `scripts/build_spectral_tables.py`,
`tests/test_spectral_model.py`, `tests/test_spectral_fsps.py`.
Modified: `models/scene_model.py`, `models/jax_scene_model.py`, `sources/speculator_basis.py`,
`sources/jax_speculator_basis.py`, `sources/fake_fsps.py`, `fitting/diagnostics.py`,
`fitting/jax_sampling.py` (docstring), `prospect/__init__.py`, `pyproject.toml`, `CLAUDE.md`.
