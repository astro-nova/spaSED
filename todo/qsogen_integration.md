# QSOGen (Temple+21) as an alternative AGN model

Written **2026-11-16**, reviewed **2026-11-17**. Status (2026-11-18): **implemented; table built and
`tests/test_qsogen_agn.py` (V1 parity, V2 JAX) passed on the server [reported, user 2026-11-18; output not recorded]**.
**V3 passed** on the AGN host: `prepare_model(..., emulator="build")` reported "data, model and emulator
validated" [reported, user 2026-11-18; per-band numbers not recorded], i.e. under the config's pass/fail thresholds
(p95 |rel| ≤ 0.005, p95 |Δ|/σ ≤ 0.1; values in `sampling.default.yaml`, origin not confirmed by the user).
QR1 first run [reported 2026-11-18]: relative-to-AGN errors up to 50% in g/r/VIS only at extreme dust (flux
e^-hundreds below unattenuated; a grid-step effect of steep screens, the stars share it); zero dust <= 0.1%, H 0.94%
(narrow [O III]/Hbeta on the 27 AA step; 0.19 of the floor); no lines ~1e-4. Reading revised (user): error over the
likelihood's uncertainty, z = |dF| / sqrt(sigma_b^2 + (floor F)^2), amplitude drawn. Rerun [reported 2026-11-18]: max z = 0.18 in H (p99 0.16; the bright limit 0.94% / 0.05),
J 0.075, all others <= 0.03; reference converged (z change <= 8e-6). Accepted by the user (2026-11-18: "this is fine").
**Validation complete (user, 2026-11-18):** parity with QSOGen's own SEDs (V1/V2), the emulator (V3) and the
resolution check (QR1) suffice; V4 (comparison with the modular AGN model) is dropped. Committing the table is deferred (user decides
which data ship with the package; to-do in the cell index). A model change, separate from the sampler work
order in [new_plan.md](new_plan.md): adopting it for the AGN host changes the target, so every reference number
(ladder TI, S1 / SC / SB log Z, SR1's weight, the L/M/H configurations) belongs to the old model and would need new
reference runs.

## Implementation (2026-11-18, agent; user go-ahead 2026-11-18)

- `spased/spectral/agn.py`: `QSOGenAGN(lines, hot_dust, narrow_lines, line_scaling, M_i, emline_type, table)`,
  `qsogen_table()`. Channel `agn`, `continuum_lin`. Setup caches the four template bases and the reference continuum
  on the grid (`np.interp`, upstream's convention), the native dip-window correction (indices + weights of the
  affected output points; runtime: one gather, one scatter-add), window masks and the intensity anchor. Runtime:
  analytic continuum + blackbody (log form with QSOGen's own hc/k = 1.43877735e8, not `ln_planck_nu`'s 1.438777e8,
  so float64 parity holds), mixture, scalings, clipping, support mask.
- Agreed fixes from the 2026-11-17 review (user, 2026-11-18):
  - **Trimming:** the window edges and the 5500 Å anchor are the nearest points of the *full* grid, kept on the
    component; a trimmed copy whose grid is a subset reuses them (`_grid_anchors`). Membership is by wavelength.
  - **`agn_lbol_disk`:** analytic integral of the power law over 979.3–30000 Å (per piece, `expm1(x)/x` with a
    series near x = 0), identical on any grid; no full-IR flag needed.
  - **Support warning:** `valid_wave = (lo, hi)` on the emitter; `Model._check_wave_support` (called by
    `prepare_obs`) warns for every band with **any nonzero transmission** outside the support at the ends of the
    redshift range (no cutoff number) and reports the photon-weighted response fraction outside; records in
    `model.wave_support`, the stage-1 HDF5 tree and report.
  - Reference-continuum positivity is a one-line build assertion only (it is positive by construction; min 0.032).
- `attenuation.py`: curve `"temple21_qso"` = 1 + e(λ)/3.1 (`np.interp`, clamped; e(5500) = 0 exactly in the file).
  Evaluated in numpy per call (a constant under `jit`), as the other static curves.
- `builders/agn.py: build_qsogen_table(qsogen_dir, out=None)`: templates, extinction curve, all `config.py`
  scalars and the M_i(z) table (runs `config.py` in the checkout), method defaults by `inspect`, literal
  constants from method bodies checked against `qsosed.py`'s source; meta: commit, dirty flag, sha256 per file,
  citation, MIT licence text. Schema `qsogen_t21` in `data.py`. Script: `build_spased_data.py qsogen --dir`.
  Default output: the shipped `spased/sources/agn_data/agn_qsogen_t21.npz` (next to `temple.txt`) (**not built yet**; commit it after the
  server build).
- Refusals in `QSOGenAGN.setup`: `AGNDisk` always; with `lines=True` also `AGNBroadLines`, `AGNFeII`,
  `AGNBalmerContinuum`, and `AGNLines` unless `narrow_lines=False` (= QSOGen `scal_nlr = 0`; replaces the doc's
  "unless fixed at 0", which a component cannot check); warning with a torus when `hot_dust=True`.
- Setup cells: `AGN_MODEL = "modular" | "qsogen"` (default modular); qsogen = `temple21_qso` AGN screen +
  `QSOGenAGN()`, shape parameters fixed at T21 (D1 open), emulator `emu_agn_qsogen.pkl` (to be built, V3).
- Docs: `docs/guide/spectral/agn/qsogen.rst`, API entries, `disk_temple21` note; CLAUDE.md module map.
- Thresholds (user, 2026-11-18): float64 same-grid parity to rounding (tests: 1e3 ε of the peak); JAX float32 to
  the documented ~1e-5 floor; resolution check: band-integral error well below each band's `error_floor`.
- Emulator: no code change. At fixed `zred` t is constant and the output is linear in `10**log_lagn_5500`. Free
  `agn_line_scale` / `agn_scal_*` enter piecewise linearly (clipping knots), free `agn_bbnorm` has a knot at 0;
  V3 decides whether the default cubic axes suffice.

Source: `/home/liza/software/qsogen` (commit `d2f9abf`, MIT licence, Temple, Hewett & Banerji 2021, MNRAS 508, 737).

## Scattered light (2026-11-23, user decision; implemented; `-k scattered` tests passed on the server [reported, user 2026-11-23; output not recorded])

`AGNScatteredLight` (stage, `agn.py`): Stepney et al. 2024 (arXiv:2408.10403, model 3.2.1),
`F = F_int e^-tau + f_UV F_int`, grey, the whole intrinsic QSOGen SED. The only change (user): strictly
co-spatial, the fraction x the same pixel's intrinsic AGN; fraction `10**log_agn_f_scat` by default (user,
2026-11-23: log-uniform via a TopHat on the log keeps exact prior draws), `fraction="linear"` -> `agn_f_scat`. Channel `agn_scattered`, no screens by default (the
paper attenuates nothing; host dust optional through `channel_screens`), not in `L_absorbed`; IGM applies.
The paper gives no equation, so this is reconstructed from its text, Table 1 and Fig. 3. Rejected alternatives
(discussion 2026-11-20): an extended scattered map with its own amplitude; scattering as a fraction of the
extinguished flux (needs a closed screen, conflicts with the observed unreddened UV and broad lines).
Tests: `test_scattered_light_*` in `tests/test_qsogen_agn.py` (known answer, refusals). Emulator: no code
change expected; the fraction, if free, becomes a measured axis of the `log_lagn_5500` term (linear in it).
Open: its prior (the paper: uniform, no range; fitted 4.5e-4).

## Review priorities (2026-11-17)

Preserve QSOGen's intrinsic SED calculations while using spaSED's existing units, spectral grid, dust screens,
host, IGM and scene projection. Distinguish an equivalent implementation from an intentional physical change.
In particular, QSOGen reddening can be expressed exactly as our nuclear screen; changing its curve is a separate
choice. Keep the previously agreed wavelength cutoff (D3) explicit in comparisons.

**Line-type rule [resolved 2026-11-17, user]:** use QSOGen's pinned M_i(z) relation by default, with an optional
custom shared `M_i` override. The selected line type is independent of AGN amplitude and host light (D2).

**Wavelength interpolation belongs in `setup`, once per distinct model grid.** Cache the resampled fixed templates
and the interpolation geometry needed for QSOGen's parameter-dependent negative-dip correction. Evaluate mixtures,
continuum, clipping and attenuation at runtime. Do not re-interpolate all native templates on every likelihood call.
Start with QSOGen's own linear interpolation convention; validate coarse-grid photometry before choosing any rebinning.
The old proposal to rebin the line/continuum ratio was neither exact QSOGen parity nor flux conservation.

## Why

- The current `AGNDisk(template="temple21")` is **only the continuum**: `spased/sources/agn_data/temple.txt` is "a
  3-piece power law, adapted from Temple+21" (91 Å – 1e8 Å, no line features). The AGN host setup adds lines and
  pseudo-continua from other sources: Richardson+14 narrow lines, Vanden Berk+01 broad lines, the UV Fe II template,
  a Grandi Balmer continuum. Each of these has its own free ratio to the disk.
- QSOGen is the full empirical model: power-law continuum, hot-dust blackbody, and the empirical emission-line
  templates (broad + narrow lines, Fe II and Balmer continuum already inside), controlled by one line-type parameter
  and a few scalings, plus its own quasar extinction curve.
- Possibly relevant to the AGN host's open issues (hypothesis only): the core misfit in VIS / J / H (M1), the slow
  "core-light partition" direction, the offsets in `log_hbeta_to_l5500` through the β 0.015–0.025 transition.

## What QSOGen computes (`qsosed.Quasar_sed`, in order)

1. `set_continuum`: F_ν power law, slopes `plslp1` = −0.349 blueward of `plbrk1` = 3880 Å, `plslp2` = 0.593 redward,
   steepened by `plstep` = −1 below `plbrk3` = 1200 Å; F_ν = 1 at 5500 Å.
2. `add_blackbody`: hot dust, T = `tbb` = 1243.6 K, F_ν(2 µm) = `bbnorm` = 3.961 **in units of the power law's
   F_ν(5500)** (the docstring's "relative to power-law continuum at 2 micron" is misleading; the code is as stated).
3. `add_balmer_continuum` only if `bcnorm` (default off: the line templates already contain it).
4. `convert_fnu_flambda`: to F_λ, normalized at 3000 Å to `LogL3000` (erg/s) with its own cosmology (Ωm 0.27,
   H0 71), or at 5100 Å.
5. `add_emission_lines`: templates `[wave, median, reference continuum, peaky (high EW), windy (high blueshift),
   narrow]` (3116 rows, 979–30000 Å). Line type t (`emline_type`): t > 0 mixes median → peaky (capped at 3), t < 0
   median → windy (capped at 2), plus `(scal_nlr − 1) × narrow`. If t is None it comes from the Baldwin effect,
   t = (M_i − `benorm`) × `beslope`, with M_i interpolated from an SDSS DR16Q luminosity–redshift relation.
   Default **EW scaling** (`scal_emline` = −0.9936 < 0): flux += |s| × lines × flux / reference continuum, so lines
   scale with the local continuum (including the blackbody). `scal_halpha` multiplies 6000–7000 Å and `scal_lya`
   < 1350 Å (index windows). Negative template dips are zeroed near [O III] and Lyα, then any negative flux is zeroed.
6. `host_galaxy` (`gflag`, on by default): an S0 template scaled by `fragal`, `gplind` and M_i.
7. `redden_spectrum`: quasar only, A(λ) = E(B−V) × (e(λ) + 3.1), e = E(λ−V)/E(B−V) from `pl_ext_comp_03.sph`
   (500–60000 Å, zero at 5500 Å).
8. `lyForest`: zero below 912 Å (Lyman-limit system) and Becker+13 Lyα/β/γ forest; then redshift.

## Changes to QSOGen before it enters spaSED

QSOGen itself cannot run inside the model: NumPy-only and object-based, not jit/grad, a cwd-relative
`from config import params`, and index-based windows. So it is **ported** as a spaSED emitter. The original stays
untouched as the reference for the parity test. Every deviation below is explicit and tested.

| # | QSOGen behaviour | Change | Reason |
|---|---|---|---|
| Q1 | Host galaxy (`gflag`, `fragal`, `gplind`, S0 template) | **Removed** (not ported; refuse `gflag=True`). | spaSED models the host with SSPs; a second host would double count it. |
| Q2 | IGM: Lyman-limit zeroing and Becker+13 forest (`lyForest`, `lylim`) | **Removed**; spaSED's `IGMAbsorption` stage applies to all channels. The AGN is zero below 979.3 Å anyway (D3). | One IGM for every channel. |
| Q3 | `LogL3000` normalization, `four_pi_dL_sq` (own cosmology), z clamp ≥ 0.005, output F_λ | **Replaced**: output L_ν [Lsun/Hz] on the model grid; amplitude `log_lagn_5500` = log10 λL_λ(5500) / Lsun **of the pre-line continuum (power law + blackbody)**, the same meaning as `AGNDisk`; distance and redshift handled by the scene model. | spaSED units and cosmology; keeps `log_lagn_5500` as the emulator amplitude and the `RadialDecayPrior` target. |
| Q4 | Line type from explicit M_i, or a median M_i(z) when M_i is absent; independent of `LogL3000` | **Kept**: use the pinned redshift-table rule by default, or a supplied shared `M_i`. Apply the same t(M_i) relation and caps to every AGN pixel. D2 resolved. | Direct QSOGen parity; no luminosity-map coupling or host-light dependence. |
| Q5 | `scal_emline` sign selects EW (< 0) or intensity (≥ 0) scaling | Mode becomes a constructor option `line_scaling="ew"` (default) / `"intensity"`; the scale is a positive parameter `agn_line_scale` (default 0.9936). See "Line scaling" below. | A sampled parameter must not switch the model's form at 0. |
| Q6 | t branches with `min(t, 3)`, `min(|t|, 2)` | Use median + min(max(t, 0), 3)(peaky − median) + min(max(−t, 0), 2)(windy − median). Declare the t = 0 knot; retain caps even for a derived t. | The mixture is piecewise linear; negative-dip and final clipping introduce further knots. Emulator interpolation is not automatically exact with only the t = 0 knot. |
| Q7 | `np.interp` of the mixed line template and reference continuum separately onto the requested `wavlen`; endpoint extension | Cache fixed templates on `model.wave` once in `setup`, plus the sparse correction described below. Form their ratio only after interpolation. **The whole AGN component remains zero outside rest 979.3–30000 Å** (D3), with affected-band warnings. | Same-grid parity without repeated wavelength searches; coarse-grid accuracy is a separate validation. |
| Q8 | Hα and Lyα scalings applied after interpolation using nearest indices on the requested output grid | Cache those same index-slice masks on the full chosen model grid; preserve them when trimming. | Reproduces QSOGen on that grid. The earlier claim that native-template-grid windows were exactly equivalent was incorrect. |
| Q9 | Clip negative mixed-template dips on the native grid, then interpolate; clip final flux on the output grid | Preserve both operations in this order using cached interpolation geometry for the native dip correction and `xp.maximum` for the final flux. | Clipping and interpolation do not commute. No smoothing or omission of these corrections for convenience. |
| Q10 | Blackbody `wav⁻³ / (exp(hc/kTλ) − 1)` | Log form via `dust_emission.ln_planck_nu` (overflow-safe in float32). | float32: the exponent reaches ~1e3 at short λ. |
| Q11 | `bcnorm` path (astropy convolution, index-based width) | **Not ported** (refuse `bcnorm`); its templates contain the Balmer continuum. | Not used by the T21 fit; avoids double counting. |
| Q12 | Reddening applied inside the quasar SED with its own curve | Move to `DustAttenuation`: `"temple21_qso"`, k(λ)/k(V) = 1 + e(λ)/3.1, with `np.interp` endpoint clamping as upstream; `Screen("dust4", "temple21_qso")`. E(B−V) = dust4 / (0.4 ln(10) × 3.1). | Equivalent nuclear reddening; the host's extra `dust2` screen is a spaSED extension. No assumption of zero extinction beyond the table. |
| Q13 | Data loaded from cwd at import (`config.py`) | Builder pins the emission-template and extinction files, config defaults, commit, file hashes, citation and MIT notice; no host template needed in the port. | Reproducible, cwd independent. |
| Q14 | Parameters with QSOGen names | spaSED names `agn_alpha_nu_blue` (−0.349), `agn_alpha_nu_red` (0.593), `agn_tbb` (1243.6 K), `agn_bbnorm` (3.961), optional shared `M_i` (default None), derived `agn_emline_type`, `agn_line_scale`, `agn_scal_halpha`, `agn_scal_lya`, `agn_scal_nlr` (1); `plbrk1`, `plbrk3`, `plstep` are constructor constants (not fitted in T21). Defaults = `config.py`. | Naming convention; documented units and meaning. |

Not changed (kept exactly): the continuum form and breaks, the hot-dust shape, the four line templates, EW scaling
against the **total** pre-line continuum (power law + blackbody), and reddening of lines, blackbody and continuum alike
(all one channel).

### Wavelength grid and one-time interpolation

`ModelComponents` selects `wave` before calling each component's `setup(self)`. Normally the stellar SPS supplies
that grid; an explicit `ModelComponents(..., wave=...)` is also possible. `AGNDisk`, `AGNFeII` and the tabulated
torus components already resample their fixed spectra in `setup`. QSOGen should follow the same lifecycle.

- **Offline builder:** store the native templates and provenance, independent of any SPS choice.
- **Once per chosen grid:** interpolate median, peaky-minus-median, windy-minus-median, narrow lines and reference
  continuum separately, linearly in wavelength as upstream. Cache masks, normalization anchors and extinction-curve
  values. This can be reused across pixels and likelihood evaluations. An optional cross-model cache must include
  actual grid values, source hashes and relevant construction options, not merely the SPS name.
- **Per evaluation:** mix these arrays with the current shared t and line scales; evaluate the analytic continuum
  and hot blackbody for current parameters; apply EW/intensity scaling and final clipping. The existing attenuation
  stage then applies the current per-pixel screens. Free slopes, temperature, blackbody strength or dust do not
  require a new wavelength interpolation. Redshift changes the observer-frame projection, not this rest grid.
- **Native negative-dip correction:** let B be the native linear template mixture, W the two dip windows, and I
  the fixed linear interpolation map. Cache I applied to each basis template. The required line spectrum is
  `I(B) + I(1_W * (maximum(B, 0) - B))`. Only native samples in W and their affected output intervals are needed for
  the second term. Cache their indices and weights at setup; runtime uses weighted gathers/additions, with no new
  wavelength search or dense rebinning matrix. Simply clipping the cached mixture on the output grid is not exact.
- **Trimming:** `restrict_wave` currently copies components and calls setup again. A trimmed model may therefore
  have its own one-time preparation. Preserve full-grid window membership and the 5500 Å normalization anchor even
  if the fitting subset excludes them; quantities integrated over the full support must not change on trimming.
  Keep the original full-grid model for SED extraction. Changed wavelength sampling requires new cached arrays.

There are two distinct accuracy questions:

1. **Same-grid parity:** compare with unmodified `Quasar_sed(wavlen=model.wave, ...)` at matching parameters,
   units and pre-line normalization. Interpolation is linear, so cached template mixtures plus the native clipping
   correction reproduce its order of operations. In particular, use `I(lines) / I(reference)`, not
   `I(lines / reference)`. In intensity mode retain the upstream nearest-grid 5500 Å anchor and F_lambda-to-L_nu
   conversion; the ratio alone is not the EW-mode formula.
2. **Resolution accuracy:** compare band integrals on the chosen SPS grid with a converged fine-grid reference
   over the intended parameters, screens and redshift range. Same-grid parity does not prevent undersampling a
   narrow line. Current spaSED filter weights integrate sampled L_nu by the trapezoidal rule; generic bin averages
   cannot be substituted without checking that convention. No chosen-SPS resolution result exists yet.

If the second comparison fails, investigate a finer common grid or a projection of the full physical spectral
basis consistent with our integration weights. This is a follow-up design decision, not a reason to resample at
every likelihood call. For fixed continuum shape, linear physical flux bases can be projected once, subject to
the clipping rules. With changing continuum or attenuation, `R(C * lines/reference)` is generally different from
`C_on_grid * R(lines/reference)`, and attenuation need not commute with R either. The earlier ratio-rebinning
proposal must not be called flux-conserving or exact.

### Dust

- **Attenuation: one `DustAttenuation` stage for everything, as now.** Stars: birth clouds (`dust1`) + diffuse ISM
  (`dust2`, `salim18` with `dust_index` / `dust_bump`). The AGN channel: the same diffuse ISM screen (`dust2`, host
  curve), then the nuclear screen (`dust4`). QSOGen brings no second dust model, only (D4) an alternative curve for
  `dust4`: its E(B−V) reddening is exactly the role `dust4` already plays. QSOGen leaves its optional host template
  unreddened and has no separate host-ISM screen; here AGN light also crosses the host's ISM.
- **Parity setting:** `dust2=0`, a fully covering nuclear screen (`f_unobscured=0`), `temple21_qso`, and
  `dust4 = 0.4 ln(10) × 3.1 × E(B−V)`. This gives exactly the upstream transmission law. Retaining `g03_smc`
  is compatible with spaSED but deliberately changes the reddened QSO SED. Dust depth remains a fitted parameter;
  only the extinction-curve sampling is cached.
- **Differences from the current AGN setup:**
  - the narrow lines are now attenuated with the rest of the AGN (one channel, as in QSOGen; the current
    `agn_lines` are unattenuated, a Prospector convention);
  - the hot-dust blackbody is attenuated too (as in QSOGen; small in the near-IR).
- **Dust emission: the AGN host model has none today** (no `DustEmission`; the reddest band, Euclid H, sees rest
  ≲ 2 µm, where cold dust is negligible). QSOGen's blackbody is **AGN hot-dust emission** (~1240 K, the inner torus),
  part of the quasar SED, normalized to the power law (`bbnorm`), not to absorbed energy. It is new: the current model
  has no hot dust, so it adds rest-frame near-IR AGN light in the core. **[hypothesis]** This may bear on the core
  misfit in J / H (M1).
- **If energy balance is added later:** the absorbed AGN light (`L_absorbed_agn`) goes to whatever `DustEmission`
  consumes it; the blackbody stays separate and is not energy conserving (empirical, as in QSOGen). Do not combine it
  with a torus (`AGNTorus`) that also models hot dust. The energy-consistent alternative is `hot_dust=False` +
  `AGNTorus(normalization="disk")`.

### Line type (Baldwin effect)

In QSOGen, t sets the shape of the high-ionization lines: t > 0 means strong, peaky lines at the systemic velocity;
t < 0 means weak, blueshifted ones. Its rule is t = 0.183 (M_i + 27), with effective caps −2 and 3 and M_i in
the SDSS absolute-i convention referenced to z = 2. **Upstream does not measure M_i from its generated spectrum.**

- **Adopted default rule (D2, user 2026-11-17).** Before generating any light, upstream takes an explicitly supplied
  M_i, or linearly interpolates its pinned `zlum_lumval` table at the source redshift (endpoint clamping as in
  `np.interp`; retain upstream's minimum z=0.005 inside this selector only). Then it computes t from that M_i.
  Port this selector directly, once per evaluation of shared redshift, and use the same t in every AGN pixel.
  At fixed redshift it is a constant. With a custom `M_i`, use that value instead of the table regardless of
  redshift. `M_i` uses QSOGen's SDSS absolute-i convention referenced to z=2, not apparent i magnitude.
  No measured i-band flux, summed amplitude, or host-light estimate enters the selector.
- **Implementation:** `M_i=None` selects the pinned upstream table; a supplied scalar is shared across the scene.
  Compute `t = clip(0.183 * (M_i + 27), -2, 3)` within the spectral component from this selector. If redshift is
  free, retain this dependency in JAX and the photometry emulator; an explicit M_i removes only the selector
  dependence on redshift, not the observer-frame projection dependence. Do not add a free t or scatter parameter
  to the adopted configuration. Direct t inputs may be used by the low-level template parity tests.
- **What happens when QSOGen includes stars?** The same already-selected M_i controls its empirical S0 host
  scaling. It matches the host template to the unreddened QSO's sampled flux sum in 4000–5000 Å and multiplies by
  `[fragal/(1-fragal)] * [10**(-0.4*(M_i+23))]**(gplind-1)` (defaults 0.244 and 0.684). It then reddens the QSO
  and adds the host. There is no remeasurement of combined i-band light and no feedback to t. In spaSED the SSP
  host replaces this host prescription; the default t selector can still be copied unchanged.
- **Source check (2026-11-17):** unmodified QSOGen at z=2 gives M_i=−26.85 and t=0.02745 for both
  LogL3000=44 and 46, with the host either enabled or disabled. These are verification cases, not parameter defaults.

The earlier proposal to derive M_i from summed AGN luminosity is removed from the implementation scope.
No scene-level derived-quantity hook or luminosity-to-M_i conversion is required.

### Line scaling

QSOGen adds the line template in one of two ways, chosen by the **sign** of `scal_emline` (default −0.9936):

- **EW mode (s < 0, the default):** lines = |s| × (line template / reference continuum template) × model continuum.
  Equivalent widths stay those of the template whatever the model continuum: a redder slope or a stronger blackbody
  raises the line fluxes with the local continuum.
- **Intensity mode (s ≥ 0):** lines = |s| × line template × (model continuum / reference continuum) at 5500 Å only.
  Line fluxes are tied to the 5500 Å continuum; equivalent widths change with the continuum shape.

With the T21 slopes and blackbody fixed, the two nearly coincide. They differ when those are free.

As a sampled parameter, s crossing 0 would switch the formula (and at 0 remove all lines). So the mode is a
construction choice, `line_scaling="ew"` (default, QSOGen's) or `"intensity"`, and the parameter `agn_line_scale` = |s|
is positive (default 0.9936, fixed unless D1 frees it).

### Windows

QSOGen has two optional extra scalings of the line template:

- `scal_halpha` multiplies everything between 6000 and 7000 Å: Hα and its neighbours, [N II], [O I] 6300 / 6363,
  He I 6678, [S II] 6716 / 6731.
- `scal_lya` multiplies everything below 1350 Å: Lyα, N V, O I, C II.

QSOGen finds the window edges as the output-grid point nearest to 6000, 7000 and 1350 Å and uses half-open index
slices, after interpolating the line template. Cache these masks on the chosen full model grid for same-grid parity;
do not move the operation to the native template grid. Edges can move with coarse sampling, so include non-unit
scalings in the resolution check. **With both scalings at their default of 1 (D1), the windows have no effect.**

## spaSED changes

1. **`spased/spectral/agn.py`: new emitter `QSOGenAGN`** (name open). Channel `agn` (default screens `diffuse` +
   `agn`, as `AGNDisk`), `continuum_lin`.
   - `setup` precomputes: templates interpolated to `model.wave`, sparse native-dip correction weights, output-grid
     window masks, normalization anchors and support mask, as specified above. No dense rebinning matrix.
   - `__call__`:
     - combine the cached line bases and add the native negative-dip correction;
     - apply output-grid Hα / Lyα scalings and divide by the cached reference continuum to form R;
     - C = PL(α) + BB(T, bbnorm);
     - L = C · max(1 + s · R, 0) (EW mode);
     - intensity mode instead follows upstream's F_lambda anchor scaling before conversion to L_nu;
     - normalize the pre-line continuum to λL_λ,C(5500) = 10^log_lagn_5500 Lsun, then apply the support mask.
   - Provides `agn_log_l5500` and `agn_lbol_disk`. `agn_lbol_disk` is **the power law only**, over the support
     range, without blackbody and lines.
   - Options: `lines=True`, `hot_dust=True`, `line_scaling`, `M_i=None` (QSOGen redshift rule), or a custom
     shared scalar `M_i`. Line type is derived, not an independent fitted parameter in the adopted configuration.
2. **Incompatible components refused in `QSOGenAGN.setup`**: `AGNDisk`, `AGNBroadLines`, `AGNFeII`,
   `AGNBalmerContinuum` (already in the templates); `AGNLines` unless `agn_scal_nlr` is fixed at 0 (narrow lines are in
   the templates); a warning with `AGNTorus` / `AGNTorusTable` (the blackbody already models the hot dust; the torus
   adds the mid-IR).
3. **`spased/spectral/attenuation.py`**: curve `"temple21_qso"` in `CURVES` (static, no shape parameters).
4. **Data**: `spased/spectral/builders/agn.py: build_qsogen_table(qsogen_dir)`, writing the line templates and the
   extinction curve, pinned M_i(z) table and selector defaults, with meta pins. The tables are small, so ship them as
   `spased/sources/agn_data/agn_qsogen_t21.npz` (next to `temple.txt`; user 2026-11-18) with the MIT notice, so the curve needs no `$SPASED_DATA`. Add an entry to
   `scripts/build_spased_data.py`.
5. **Photometry emulator** (`photometry_emulator.py`): `log_lagn_5500` remains an amplitude at fixed shape and t;
   shared QSOGen parameters become axes or a conditional term. Validate clipping-related interpolation errors.
   Keep t derived from the current shared redshift or custom M_i in both exact and emulated paths (change 8).
   At fixed redshift/M_i, t is constant; no amplitude-map dependency or extra free t axis is needed. Check with
   `validate_photometry_emulator` (V3), including variable redshift if enabled.
6. **Setup cells**: `AGN_MODEL = "modular" | "qsogen"` in `notebook_setup_cell.py` and
   `notebook_setup_pipeline_cell.py`. The qsogen branch uses
   `DustAttenuation(..., screens={"agn": Screen("dust4", "temple21_qso")})` + `QSOGenAGN()` and drops the five
   modular AGN line / continuum components and their parameters. The `RadialDecayPrior` on `log_lagn_5500` is
   unchanged. The screen curve remains subject to D4; `temple21_qso` is the parity configuration.
7. **Docs**: `MODULAR_SPECTRAL_MODEL.md` (component, units, deviations Q1–Q14), the `agn.py` line in `CLAUDE.md`, a
   corrected `AGNDisk` docstring ("temple21" is the continuum only).
8. **Shared line-type selector**, inside `QSOGenAGN`: implement the pinned upstream M_i(z) interpolation with
   endpoint clamping and the optional custom shared M_i override, then apply t(M_i) and its caps. Use existing
   shared-parameter plumbing for redshift; validate this dependency in the emulator. No new scene-map reduction
   hook is needed.
9. **Wavelength-support warning**: an emitter may declare `valid_wave = (lo, hi)` (rest frame, Å); it emits zero
   outside. `Model` already knows the filters and redshift for `trim_wavelengths`. At construction it warns once per
   affected band and component, e.g. "QSOGenAGN: band 'X' responds at rest 950–1120 Å; the AGN contributes 0 outside
   979.3–30000 Å (3% of the band's response outside)" (illustrative fraction). Report the response fraction and
   use a documented filter-support convention; the earlier 1e-3 peak-response cutoff was an unconfirmed proposal.
   Also recorded in `prepare_model`'s report.

## Decisions for the user

- **D1, free vs fixed.** Proposed free: `agn_bbnorm` and perhaps `agn_line_scale`. Line type: derived by the resolved
  D2 rule. Fixed at T21: slopes, `tbb`, Hα / Lyα / NLR scalings. Every free shared parameter adds an emulator axis or conditional
  cost. Priors: T21's population scatter (from the paper) or boxes around it.
- **D2, line type [resolved 2026-11-17, user]**: use QSOGen's default M_i(z) table and t(M_i) rule, with an
  option to supply a custom shared `M_i`. Independent of fitted AGN amplitude and host light; one t for the whole
  source. The proposed summed-luminosity coupling and free/scatter t alternatives are outside the adopted scope.
- **D3, support range [resolved 2026-11-16, user]**: zero outside rest 979.3–30000 Å for the whole AGN component, with
  a warning per affected band. (The templates start at 979.3 Å, not 939 Å; QSOGen's own grid starts at 891 Å, but
  there it only extends the first template value and zeroes everything below 912 Å.)
- **D4, extinction curve for the AGN screen**: `temple21_qso` (consistent with the templates, derived from the same
  sample) or keep `g03_smc` as now.
- **D5, wavelength handling [review recommendation]**: cache interpolation once per grid, preserving QSOGen's
  operation order. Retain the chosen SPS grid if its photometry passes the resolution check; investigate refinement
  or physical-flux projection only if it fails. No resolution claim before that check.

## Validation (server; in order, each a gate)

- **V1, parity** (`tests/test_qsogen_agn.py`, skips without `QSOGEN_DIR`): `QSOGenAGN` (numpy) against
  unmodified `Quasar_sed(..., gflag=False, lyForest=False, ebv=0, LogL3000=None, emline_type=t, params=<from the
  builder, no config.py import>)`, over a grid of t ∈ {−2, −1, −0.3, 0, 0.5, 1, 3}, the line scalings, `bbnorm`,
  slopes:
  - same-grid spectra on QSOGen's default grid and each chosen SPS grid, normalized by the **pre-line** 5500 Å
    continuum, with F_lambda/L_nu conversion explicit; test both scaling modes, native-dip clipping, final clipping,
    non-unit windows, template endpoints and normalization anchors;
  - separate the intentional support cutoff: mask the reference identically for implementation comparisons, and
    report the effect of D3 separately. Do not demand equality to the unmasked upstream spectrum outside support;
  - resolution: synthetic photometry on the SPS grid versus a fine-grid reference checked for convergence, over
    the intended filters, redshift range, continuum shapes, line scales and dust screens;
  - reddening: `redden_spectrum` against the `temple21_qso` screen at matching dust4, with host dust disabled;
  - preparation: interpolation/searches occur at setup, not at repeated evaluation; full/trimmed predictions agree
    on common wavelengths, including cases where the trimmed range excludes the normalization wavelength.
    This refers to wavelength interpolation, not evaluating the scalar M_i(z) table if redshift is free;
  - selector: compare the direct QSOGen mode against upstream with `emline_type=None`, with and without an
    explicit M_i, at redshift-table knots, between them and beyond its endpoints. Changing AGN amplitude or
    enabling the upstream host must not change default t at fixed redshift. A custom M_i must override the table
    and keep t fixed when redshift changes. In spaSED, changing stellar parameters must likewise leave t unchanged;
  - Acceptance thresholds (user, 2026-11-18): float64 parity to rounding error; float32 JAX to the documented
    ~1e-5 floor; resolution: band-integral error well below each band's `error_floor`. The earlier 1e-4
    relative-spectrum and 1e-3 mag numbers are withdrawn.
  - Implemented in `tests/test_qsogen_agn.py` (all except the resolution check, which is a server cell still to
    write: it needs the chosen SPS grid and the filters).
- **V2, JAX**: the same values under jit at float32; finite gradients at t = 0, at the prior bounds and where clipping
  is active.
- **V3, emulator**: build and `validate_photometry_emulator` on the AGN host configuration with the qsogen branch.
  **Passed 2026-11-18 [reported]** (stage 1, config thresholds).
- **V4, science comparison: dropped (user, 2026-11-18).** QSOGen is taken to work as intended because it reproduces
  QSOGen's own spectra (V1/V2) and the fit grid samples it adequately (QR1); no integrated or scene comparison with
  the modular AGN model. (Was: integrated ln Z / residuals and β = 1 core-pixel χ² under both models.)
- **V5**: if adopted, new reference runs on the new target before any sampler comparison resumes. The plan's
  benchmark rule applies to the new configurations as before.

**Review check (2026-11-17):** a temporary NumPy prototype of cached line bases plus the native-dip correction was
compared with unmodified upstream `add_emission_lines` on its default grid and an illustrative 701-point coarse
grid (a probe, not a proposed resolution), for both line-scaling modes, t on both branches and at the caps, NLR
changes and non-unit Hα/Lyα windows. Across 168 comparisons, the maximum absolute difference divided by peak flux
was 4.31e-16. The screen-transmission identity agreed to 1.11e-16 absolute at a probe E(B−V)=0.2. This checks
the caching algebra and screen conversion only; it does not validate the chosen SPS grid, a full spaSED port,
JAX or the emulator.

Done separately from this: the PSF misalignment (`spatial_offset` is metadata only in the scene forward model;
`add_band` warns about off-centre PSF centroids but does not correct them). Both changes alter the target, so
changing both before the new reference runs saves one reset.
