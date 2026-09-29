# spaSED implementation plan: SSP grids, attenuation, dust emission, AGN, emission lines

Status: **plan only, nothing implemented.** Written 2026-09-29. Background and literature are in
`SPASED_MODEL_IDEAS.md`. Section numbers there are referred to as "Ideas §n".

## Session status (2026-09-29): implemented, not yet run

- **Done:**
  - Phase 0.1, 0.3 and 0.5
  - Phase 1 (FSPS builders, `SSPStars`, SFH families, `presets.prospector_alpha`)
  - Phase 2, except MW foreground and joint priors
  - Phase 3.1–3.4, except the DL14/THEMIS/Dale14 *builders*: `NDTemplateDust` reads any
    `nd_template` table, but the source-file parsers need the real files to write
  - Phase 4, except photoionisation-grid narrow lines: grid availability is unknown, so
    Richardson+14 stays the default
  - Polar dust (as a documented recipe)
  - `scripts/build_spased_data.py`
- **Simplified:** FSPS nebular emission uses the existing FSPS Cloudy × Q(t, Z*) tables per
  young window, driven by `sfr_young`. This is exact for bins; for parametric SFHs it assumes
  constant SFR within each young window. The per-SSP-age table (`fsps_nebular_ssp` schema) is
  not built.
- **Parametric SFHs** use FSPS's interpolation rule but not its exact quadrature; bins are
  FSPS-exact.
- **Nothing has been executed.** Run the server checklist first.

## Current session scope (branch `modules_rework`), overrides the full plan below

- **Stellar library: FSPS only.** SSP grids and the per-bin basis are built from python-fsps.
  Nebular lines and continuum come **directly from FSPS** (per young SSP age × Z* × gas_logz ×
  gas_logu). Other libraries, Cue and grid pairing (6.3–6.4) are deferred.
- **SFH families in scope:** continuity (bounded `logsfr_ratios`), Dirichlet, delayed-τ,
  exponential, constant, burst, double power law, lognormal. Deferred: continuity_flex,
  continuity_psb, stochastic PSD prior, Dense Basis GP, multi-component SFH sums.
- **Data:** all built tables go to `$SPASED_DATA` (default `~/.spased` when unset). Builders need
  python-fsps and are run on the server by the user. Nothing is executed locally except
  `python -m py_compile`.
- **Skipped:** benchmarks (0.4, 1.7), scene-level/non-local energy balance (Phase 5), MW foreground
  (2.7), joint dust priors (2.8), inclination attenuation, package rename. Per-pixel energy
  balance (normalising dust emission to `L_absorbed_*`, as DL07 does now) **is** in scope.
- **Waves:**
  - wave 1 = Phase 0.1/0.3/0.5 (agent *core*) + Phase 2 and 3.1 (agent *attenuation*)
  - wave 2 = FSPS builders (*fsps-data*), `SSPStars`/SFH/nebular/presets (*fsps-model*), Phase 3.2–3.4
    (*dust*), Phase 4 except polar dust (*agn*)
  - wave 3 = merge, `spectral/__init__.py`, `scripts/build_spased_data.py`, polar dust, docs,
    review, server checklist
- **File ownership** (agents edit only their own files):
  - *core*: `spectral/base.py`, the line-projection code in `models/jax_scene_model.py`,
    `spectral/data.py` (new), `tests/test_spectral_infra.py` (new)
  - *attenuation*: `spectral/attenuation.py`, `tests/test_attenuation.py` (new)
  - *fsps-data*: `spectral/builders/__init__.py`, `spectral/builders/fsps.py`
  - *fsps-model*: `spectral/ssp.py`, `spectral/sfh.py`, `spectral/nebular.py`, `spectral/presets.py`,
    `tests/test_ssp*.py`
  - *dust*: `spectral/dust_emission.py`, `spectral/builders/dust.py`, `tests/test_dust_emission.py`
  - *agn*: `spectral/agn.py`, `spectral/builders/agn.py`, `tests/test_agn_modules.py`
  - `spectral/__init__.py`, `scripts/`, the docs and `CLAUDE.md` are left to wave-3 integration

## Ground rules (apply to every phase)

- **Components, not special cases.** Every addition is an `Emitter`, `Stage` or `Derived` in
  `prospect/spectral/`, written against `xp`, so it runs in numpy (tests, analysis) and inside the
  jitted scene model. Scene-level (neighbour-aware) physics is the one exception; it gets its own
  hook (Phase 5).
- **float32 only.** No x64 fallbacks. Every new matmul goes through `matmul(..., xp)`
  (`Precision.HIGHEST`). Every Planck function / exponential gets an overflow-safe form and a test
  at extreme arguments.
- **Physics and backend are separate choices** (Ideas §10). The stellar backend (SSP grid,
  pre-integrated bins, speculator) is swappable behind one emitter contract.
- **Parity tests against the reference code**, with a stated and *measured* tolerance. They run on
  the server (FSPS / CIGALE / Bagpipes / `dust_extinction` installed there). Tests that need no
  external code go in `tests/test_spectral_model.py`, which also runs on the server.
- **Tables are built offline** by `build_tables.py` functions / `scripts/build_spectral_tables.py`.
  They carry metadata: source code and version, libraries, IMF, build parameters, content hash.
  Small tables ship in `spectral/data`; large ones (SSP grids) are fetched or built into a data
  directory (`$SPASED_DATA`, default `~/.spased`). Nothing GPL/CeCILL is vendored; data come from
  the original authors' releases.
- Keep what already works: `SpeculatorContinuum` stays as a backend, `logsfr_ratios` stays bounded,
  AGN amplitude stays spatial with `RadialAGNPrior`.

## Order and dependencies

```
Phase 0 (infrastructure) ──┬─► Phase 2 (attenuation) ──► Phase 3 (dust emission)
                           ├─► Phase 4 (AGN, incl. broad lines)
                           └─► Phase 1 (SSP grids) ──► Phase 6 (nebular from grids / Cue)
Phase 5 (scene-level energy balance): research track, after 3
```

Suggested sequence by value per effort:

1. Phase 0
2. Phase 4.1–4.3 (unblocks your broad lines, and is small)
3. Phase 2
4. Phase 1 (largest)
5. Phase 3
6. Rest of Phase 4
7. Phase 6
8. Phase 5

Sizes: S ≈ a session, M ≈ a few sessions, L ≈ a multi-week effort.

---

## Phase 0: infrastructure (S–M)

| # | Task | Why | Where |
|---|---|---|---|
| 0.1 | **Per-instance parameter renaming** for every component, e.g. `AGNLines(..., rename={"log_hbeta_to_l5500": "log_hbeta_broad_to_l5500"})`. Generalises the existing `NebularLines(gas_logz=...)` pattern | Parameters are shared *by name*, so two instances of one class are silently tied. This is exactly why your broad/narrow ratio is fixed | `spectral/base.py` (`Component`) |
| 0.2 | **Multi-parameter attenuation curves.** `CURVES` entries take a dict of shape parameters, not a single `index` (`k(wave, shape: dict, xp)`), and `Screen` declares them | Salim+18 needs slope *and* bump; CCM/F99 need `R_V` | `spectral/attenuation.py` |
| 0.3 | **Finite line widths in the filter projection.** Lines get an optional per-channel velocity width (parameter name). The filter weight of a Gaussian line is computed with Gauss–Hermite quadrature (~12 nodes): `Σ_k w_k T(λ0 (1 + √2 σ x_k / c)) λ…`. It is differentiable in σ and cheap (n_lines × n_filters) | Broad AGN lines (FWHM 2000–10000 km/s) straddle medium-band and filter edges. Delta functions get this wrong | `_line_filter_matrix` in `jax_scene_model.py`; line metadata in `SpectralModel` |
| 0.4 | **Benchmark harness** `scripts/benchmark_spectral.py`: value+grad time, peak device memory, and ESS/s from a short NUTS run on identical mock scenes (20×20, 100×100) | Gates default choices (Phase 1.7); catches regressions | `scripts/`, uses `profile_forward_model` |
| 0.5 | **Data registry.** Table schema + metadata, loader, `spased fetch <table>` / build helpers, and validation of metadata against the requested preset | Grids are too large for git; presets must pin versions | `spectral/data.py` (new) |

Done when: existing tests still pass on the server; new unit tests for 0.1–0.3 pass (0.3 against a
brute-force fine-grid Gaussian integral to ≤1e-4).

---

## Phase 1: SSP-grid stellar emitter (L)

**1.1 Grid builders** (`build_tables.py`)
- `build_fsps_ssp_grid()`: python-fsps with `zcontinuous=0`, at every metallicity node. Output:
  - `tage=0` → all SSP spectra `(n_Z, n_age, n_wave)` in L_ν per M⊙ formed
  - per SSP: surviving mass, L_bol, Q(H)
  - metadata from `sps.libraries`, IMF, FSPS version
- `build_fsps_bin_basis(agebins, zred)`: FSPS `sfh=3` outputs for unit mass in each bin, exactly as
  `FastStepBasis` builds them, split at `dust_tesc` into young/old. This is the parity basis for
  Prospector (Ideas §10).
- Later readers: Bagpipes grid (from the user's install), DSPS SSP files, BPASS, CB19, BC03.

**1.2 SFH → weights** (`Derived` components, `spectral/sfh.py`)
- Bin masses: existing `ContinuitySFH`, plus `DirichletSFH`.
- Per-SSP weights for parametric SFHs (delayed-τ, exponential, double power law, lognormal,
  burst, constant). Two integrators:
  - `fsps` mode: a port of FSPS's SFH→SSP weighting, for parity
  - `native` mode: trapezoid in age
- Stochastic PSD prior on continuity bins (Wan+24): a prior in `priors`/`jax_priors`, not a
  component.

**1.3 Metallicity weights**
- `reference` (default): port of FSPS `zcontinuous=1` interpolation (from the FSPS Fortran
  source), verified against python-fsps.
- `mdf`: Gaussian metallicity distribution, opt-in. It is a different physical model.

**1.4 `SSPStars` emitter** (`spectral/ssp.py`, new)
- `basis="bins"` (fixed `zred`, fixed agebins): at setup, collapse to `(n_Z × n_bins_split,
  n_wave)`.
- `basis="ssp"`: full `(n_Z × n_age, n_wave)`.
- **Contraction rule:** build a *dense* per-pixel weight matrix `(n_pix, n_cols)` (zeros except the
  active Z nodes) and do one matmul with the shared basis. Never gather a per-pixel basis
  (that would be pixels × ages × wavelengths, 5.6 GB at 10⁴ pixels).
- Channels: `stellar_young`, `stellar_old` as `continuum_lin`. The young/old split is two column
  subsets (no subtraction trick).
- Provides:
  - the same quantities as `SpeculatorContinuum`: `sfr_young`, `logzsol`, `mass_formed`,
    `L_bol_star`, `ln_L5500_intrinsic`
  - new: `mass_surviving` (stellar mass maps, which people want) and `Q_H`
- `max_resolution=R` bins the basis at setup.
- Errors if `zred` is free with `basis="bins"`.

**1.5 Prospector-α preset** (`spectral/presets.py`, new):
`presets.prospector_alpha(backend="fsps_bins" | "speculator")` returns the `SpectralModel` + scene
configs, mirroring the current intrinsic chain.

**1.6 Tests**
- `SSPStars` bins vs python-fsps `FastStepBasis` (random continuity draws, several logzsol, both
  sides of the Z nodes): **measure** the agreement and set the tolerance from it.
- `SSPStars` vs the speculator intrinsic chain: expect the emulator's ~1–5%.
- Mass/Q(H) quantities vs FSPS.
- numpy ≡ JAX; finite gradients; gradients at Z nodes behave (document the kinks).

**1.7 Benchmark gate** (Phase 0.4): `SSPStars` bins vs speculator intrinsic on the same scenes.
Record value+grad time, memory and ESS/s in `MODULAR_SPECTRAL_MODEL.md`, then decide the default
backend.

**1.8 Later (M each):** Bagpipes preset (grid reader + age weighting + Inoue+14 IGM + its
cosmology); BPASS/CB19 libraries; Dense Basis GP SFH.

---

## Phase 2: attenuation curves (S–M)

All go into `CURVES` via the Phase 0.2 API. Reference implementations for tests: the
`dust_extinction` package (CCM89, F99, G03, …) and the CIGALE formulae (Salim/Noll).

| # | Curve / feature | Parameters | Notes |
|---|---|---|---|
| 2.1 | `salim18` / `noll09` (CIGALE `dustatt_modified_starburst`) | `δ` (slope), `B` (bump amplitude); bump λ0 = 2175 Å and FWHM = 350 Å as constants, optionally free | Calzetti × (λ/5500)^δ + Drude. Normalised so τ_V = `dust2`; document the conversion from CIGALE's E(B−V)/R_V form |
| 2.2 | `ccm89` (FSPS `dust_type=1`, with `mwr`, `uvb`), `f99`, `g03_smc`, `g03_lmc` | `R_V`, bump strength where applicable | Gives FSPS `dust_type=1` parity (Prospector presets) |
| 2.3 | Bagpipes naming layer | `Av`, `eta`, `n`, `delta`, `B` | `Derived` mappings only (`Av → dust2`, `eta → dust_ratio`, CF00 `n` → power-law index) |
| 2.4 | **Non-uniform screen** (Lower+22) | `f_unobscured` per screen | `T = f + (1 − f) e^{−τ}`; `L_absorbed` uses `(1 − f)(1 − e^{−τ})`. Test energy bookkeeping |
| 2.5 | Line/continuum differential attenuation | `line_tau_scale` | Multiplies τ for line channels only |
| 2.6 | CF00 `μ` parameterisation | `A_V_total`, `mu` | `Derived → dust2, dust1` |
| 2.7 | MW foreground | `ebv_mw` (fixed) | Applied at observed λ; a scene-level stage or a fixed per-channel stage at fixed `zred` |
| 2.8 | Joint dust priors (Nagaraj+22 / Prospector-β) | — | `priors` / `jax_priors` |

Later / research: Tuffs+04 inclination-dependent attenuation (shared inclination, spatial
face-on τ), Starduster-style geometry emulator.

Tests: each curve vs its reference to ≤1e-4 relative on 912 Å–5 µm; energy bookkeeping of 2.4;
numpy ≡ JAX.

---

## Phase 3: dust emission (M)

**3.1 Split absorbed luminosity by screen.** `DustAttenuation` provides `L_absorbed_birth`,
`L_absorbed_diffuse` and `L_absorbed_agn` next to the total. Each is computed only if consumed (as
now). Prerequisite for 3.4 and AGN polar dust.

**3.2 Analytic models** (`spectral/dust_emission.py`)
- `ModifiedBlackbody(T, beta, lambda0=None)`, optically thin or general opacity.
- `Casey12(T, beta, alpha_mir, lambda0)`: MBB + MIR power law joined with Casey's λ_c(α, T)
  relation. Parity target: CIGALE `casey2012`.
- Both are normalised to the consumed `L_absorbed_*` (energy balance). Self-absorption uses the
  existing closed form.
- **Overflow-safe Planck:** `x³ / expm1(x)` evaluated in log space, with a test at T = 10 K,
  λ = 0.1 µm.
- Note: no PAHs in either. Optional `PAHTemplate` emitter (DL07 PAH component at fixed qpah)
  for MIRI/IRAC bands.

**3.3 Table models.** Generalise the existing DL07 class to N-D tables:
- `DustEmission(model="dl07" | "dl14" | "themis" | "dale14")`
- DL14 adds the `α` axis and a wider `U_min`
- THEMIS: `q_hac`, `U_min`, `α`, `γ`
- Dale14: one `α` (+ AGN fraction off)
- Data from the original authors' releases (Draine, Jones, Dale).
- Keep clamped multilinear interpolation. Consider PCA compression if a table exceeds ~10 MB.

**3.4 Two-component (MAGPHYS-like)** `TwoComponentDust`
- Birth clouds: `L_absorbed_birth` → PAH + hot MIR + warm MBB (`T_W` 30–60 K).
- ISM: `L_absorbed_diffuse` → cold MBB (`T_C` 15–25 K) + small PAH/MIR share.
- Parameters: `T_W`, `T_C`, `ξ` fractions.
- Built from da Cunha+08's formulae; the PAH shape comes from our DL07 table (no MAGPHYS code or
  data copied).

**3.5 Tests:**
- ∫L_dust dν = L_absorbed to float32 precision
- vs CIGALE `casey2012`/`dl2014`/`themis` spectra at parameter draws (server)
- float32 extremes; numpy ≡ JAX; gradients finite at table edges

---

## Phase 4: AGN (M)

**4.1 Fix the broad/narrow tie now** (uses Phase 0.1). With renaming, a second `AGNLines` gets its
own `log_hbeta_broad_to_l5500`, so the broad/narrow ratio becomes free. This alone fixes the
limitation in the Manda notebook.

**4.2 `AGNBroadLines` emitter** (`spectral/agn.py`)
- Template ratios from the Vanden Berk+01 composite (or the Temple+21 qsogen line template; check
  its license). Lyα, CIV, CIII], MgII, the Balmer series, HeI and Paschen.
- **Normalisation relative to the disk** (the physical anchor): `log_lhbeta_broad_to_l5500`,
  i.e. broad-line EW. Optional Baldwin effect `EW ∝ L^{−β}` with `β` fixed or free.
- **Width:** `agn_blr_fwhm` (shared by default) feeds the Phase 0.3 line widths.
- **Screens:** the same as the disk (`agn` channel screens), so type-1/type-2 obscuration by
  `dust4` hits the disk and broad lines together, and not the narrow lines.
- Optional shape parameter: Balmer decrement or a MgII/Hβ scaling.

**4.3 BL/NL as an *emergent* quantity**
- Narrow lines keep their own normalisation (absolute, or relative to the disk).
- Provide a `Derived` for users who prefer to fit the ratio directly:
  `log_bl_nl → log_lhbeta_broad_to_l5500 = log_bl_nl + log_hbeta_to_l5500`.
- Expose `bl_nl_ratio` as an output quantity for posteriors.

**4.4 `AGNPseudoContinuum`** (type-1 continuum features that broadband photometry *does* see)
- UV FeII (Vestergaard & Wilkes 01) and optical FeII (Boroson & Green 92 / Véron-Cetty+04)
  templates, broadened by `agn_blr_fwhm`.
- Balmer continuum (Grandi 82 analytic form, λ < 3646 Å).
- Normalised relative to the disk. Same screens as the disk.
- Alternative: port the full qsogen model (Temple+21: continuum breaks + Balmer continuum + FeII
  + lines with luminosity dependence), if its license allows.

**4.5 Physically motivated narrow lines** `AGNNarrowLines(table=...)`
- Photoionisation grids over the NLR's U, Z, n_H and ionizing-spectrum slope: Feltre, Charlot &
  Gutkin 16 (UV + optical), Groves+04, or the CIGALE `Nebular_AGN` grids.
- Reuses `NebularTable` + `trilinear` (extended to 4-D).
- Richardson+14 fixed ratios remain the default for Prospector parity.
- Gains: UV narrow lines (CIV, HeII 1640, [NeV]) for high-z; line ratios that respond to U and Z.

**4.6 Torus**
- `AGNTorus(model="skirtor")` from the public SKIRTOR library (Stalevski+12/16). Interpolate in
  `τ_9.7` and inclination; fix p, q, opening angle, R and M_cl at CIGALE defaults. PCA + small MLP
  if more axes are wanted.
- **New normalisation `"disk"`**: `L_torus = CF × L_bol,disk`, with covering factor `CF`. Natural
  with the absolute disk normalisation.
- Fritz06 as an optional model.

**4.7 Polar dust** (Yang+20): an extra screen on `agn` + `agn_broad` (`E(B−V)_polar`, SMC curve),
re-emitted as an MBB normalised to `L_absorbed_agn` (energy balance, via Phase 3.1).

**4.8 Disk variants:** a Bagpipes-style broken power law at 5100 Å, and the SKIRTOR disk (for
consistency with the SKIRTOR torus).

**4.9 Spatial note.** The NLR is extended (kpc-scale) while the BLR/disk is unresolved. Allow the
narrow-line amplitude its own spatial map with its own `RadialAGNPrior` scale. The disk and broad
lines share the nuclear map.

**4.10 Tests:**
- template ratios; broad-line EW definition vs the disk continuum
- Gauss–Hermite vs brute force for broad lines crossing filter edges
- screen routing (type-2: broad lines vanish with `dust4`, narrow lines don't)
- torus normalisation modes; polar-dust energy conservation
- SKIRTOR vs CIGALE `skirtor2016` output (server)

---

## Phase 5 (research track): scene-level energy balance (M–L)

- Needs a new **scene-level stage** in `JaxSceneModel`: it receives `(ny, nx, …)` maps of chosen
  quantities (e.g. `L_absorbed`) between the spectral model and the projection, and returns maps.
- First model: `L_dust_map = K_ℓ * L_absorbed_map` (FFT, shared ℓ). Boundary treatment is
  required for energy conservation: renormalise by in-grid kernel mass, or require padding.
- Then `U_min` tied to the smoothed stellar surface brightness, and the soft global
  energy-balance term (Ideas §4).
- Validate on a simulated galaxy with radiative transfer (e.g. a SKIRT mock) before trusting it.

---

## Phase 6: realistic nebular lines tied to the stellar library (M–L)

See the answer below. Tasks:

- **6.1** Nebular tables per SSP age (or per bin) × Z* × gas_logz × gas_logu, built with FSPS
  alongside the Phase 1.1 basis. `NebularLines(source="ssp")` contracts them with the young SSP
  weights. Parity with FSPS; replaces the two-window approximation.
- **6.2** New parameters: `f_esc` (LyC escape) and `f_dust` (dust absorption of ionizing photons),
  with CIGALE's scaling; `f_esc_lya`; `n_e` as a grid axis where the grid has it.
- **6.3** One nebular grid per stellar library (FSPS↔FSPS grid, Bagpipes↔Bagpipes grid,
  BPASS↔BPASS-driven Cloudy grid). The data registry refuses mismatched pairs unless forced.
- **6.4** `CueNebular`: port the Cue emulator (Li+24) to JAX, like speculator. Per pixel, compute
  the ionizing spectrum from the SSP grid's EUV (a small extra basis), reduce it to Cue's
  4-segment power-law parameters + Q(H), and predict lines and continuum. This gives
  self-consistent nebular emission for *any* stellar library, plus free [O/H], [N/O], [C/O] and
  n_H. Accuracy ~5% on lines.

---

## Answers to the questions in the request

**Can stellar and AGN models have realistic emission lines?** Yes. The key requirement is that
the lines come from photoionisation models driven by *the same ionizing spectrum* as the
continuum model:

- *Stars.* `NebularLines` is already realistic in this sense: Cloudy grids (Byler+17, as in FSPS),
  166 lines, driven by the young SFH and Z*, with gas_logz and gas_logu. It is consistent only
  with FSPS/MIST stars, though. Once other libraries arrive (Phase 1), each needs a matching
  grid (6.3) or Cue (6.4). Cue is the general solution because it takes the ionizing spectrum as
  input.
- *AGN.* Now: narrow lines only, with one fixed Richardson+14 ratio set; the disk template
  (Prospector's Temple-based `temple.txt`) is a pure power-law continuum with no lines, FeII or
  Balmer continuum. Realistic narrow lines need NLR photoionisation grids (4.5). Realistic type-1
  spectra need broad lines (4.2) *and* the FeII + Balmer-continuum pseudo-continuum (4.4). In
  broadband photometry the pseudo-continuum often matters as much as the lines.

**Broad lines and the BL/NL ratio.** It should not be a fixed constant. Right now it is fixed only
by accident: both `AGNLines` instances in the notebook read the same `log_hbeta_to_l5500`
parameter, so the 30× in `BROAD_TO_NARROW_HB` is locked in. Physically the two scale differently:

- The broad lines come from the BLR, deep inside the torus. They track the *current* disk
  luminosity closely (EW(Hβ_broad) of order 100 Å, with a Baldwin effect), and they share the
  disk's line-of-sight obscuration (type 1 vs type 2).
- The narrow lines come from the kpc-scale NLR, outside the torus. They respond to the AGN
  luminosity averaged over ~10³–10⁴ yr and are attenuated only by host dust.

So BL/NL varies with obscuration, AGN variability/fading, and luminosity. The plan normalises each
to the disk separately and lets the ratio emerge (4.2–4.3). A `log_bl_nl` `Derived` is there if
you'd rather put a prior on the ratio directly. Line *width* matters for photometry only where a
broad line crosses a filter edge or sits in a medium band. That is handled by 0.3 with a shared
FWHM parameter.

## Decisions for you

1. **First reference backend:** FSPS bins (Prospector-α parity, reusing all existing FSPS tests)
   is my recommendation over Bagpipes first.
2. **Where large grids live:** `$SPASED_DATA` with a fetch/build command (recommended), vs a
   separate data repository.
3. **Broad-line template:** Vanden Berk+01 ratios (simple, public) now; qsogen later if its
   license is permissive.
4. **Default BL/NL parameterisation:** separate disk-relative normalisations (recommended) vs
   ratio-first.
