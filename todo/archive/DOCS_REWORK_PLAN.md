# Docs rework: plan

Working document for restructuring the documentation into a **user guide** (a walkthrough of
one fit, explaining choices as they come up) followed by a **technical summary** in the same
section order. Every subsection is its own page, and so is every model in §5 (see "Page
structure"). Use cases (AGN, mid-IR dust, emulator fits, ...) go in separate tutorial
notebooks, not in the guide.

Status: skeleton built (2026-10-01). `docs/guide/` (Part I, 100 pages), `docs/technical/`
(Part II, review pages moved with `git mv`, `likelihood_priors.rst` split, new drafts:
`fitting/jax`, `fitting/multistart`, `fitting/nuts`, `model/spatial_model`, `results/index`),
`docs/tutorials/index.rst` (placeholder). `docs/tutorial/` and `docs/review/` removed; every
`:doc:` link, toctree entry and list-table checked by script (Sphinx not run locally).

Remaining (each marked with a `.. note::` in its page):
- Quickstart notebook from the TNG fit (replaces `guide/quickstart.rst`; add myst-nb to
  `docs/conf.py` and `docs/requirements.txt` at that point).
- Figures: the "Figure to add" notes (14 pages) and the two example-figure placeholders.
- Drafts in Part II to finish: `jax`, `spatial_model`, `results/index`; review `multistart`, `nuts`.
- A helper for SFR(t)/recent SFR/mass-weighted age of parametric SFHs (`guide/results/derived`).
- `SSPStars` timings in `guide/tips/speed`.
- Zenodo fetch (`guide/installation/data` describes it as planned).
- Split the long technical pages (`preconditioning`, `forward_model`, `emission`) into
  one page per concept, as in Part I.

---

## Page structure

Each section is a directory with an `index.rst` (the section intro: what and why, 1 screen at
most, plus a toctree). Each subsection is a page. In §5 each model is a page too, and the
subsection index carries the catalogue table, whose rows link to the model pages. The
sidebar then shows: section → subsection → model.

```
docs/
  index.rst                          # landing page: what spaSED is, example figure, where to go
  guide/
    1_introduction.rst               # single page (short)
    2_installation/  index, base, data, emulator, training, check, docs
    3_quickstart.ipynb
    4_observations/  index, grid, images, filters, psfs, rebinning, checklist
    5_spectral/
      index.rst                      # what a SpectralModel is, choosing components, describe()
      ssp/        index (catalogue + the SSPStars emitter), continuity, dirichlet, binned,
                  delayed_tau, exponential, constant, burst, double_power_law, lognormal
      emulator/   index, intrinsic, as_trained, young_stars, continuity_helper
      nebular/    index, lines, continuum
      dust_attenuation/  index, kc13, calzetti, power_law, reddy, salim18, noll09, ccm89,
                  f99, g03, birth_cloud, agn_screen, unobscured, line_tau_scale,
                  custom_screens, other_conventions
      dust_emission/  index, dl07, modified_blackbody, casey12, two_component, nd_template
      agn/        index, disk_temple21, disk_powerlaw, disk_broken_powerlaw, torus_nenkova,
                  torus_table, narrow_lines, broad_lines, bl_nl_ratio, balmer_continuum, feii
      igm/        index, madau95
      linking.rst
      new_modules.rst
      presets.rst
    6_spatial_priors/  index, gmrf, radial_agn, custom
    7_initialization/  index, parameters, starting_values, mass_map
    8_fitting/         index (flowchart + pre-fit checks), map, preparing, warmup, production,
                       saving
    9_results/         index, maps, derived, images, seds, checks
    10_tips/           index, speed, memory, struggling_sampler, precision, errors
  tutorials/           # use-case notebooks
  technical/           # Part II, same layout: one directory per T-section, one page per item
  api/                 # unchanged
```

Small pages are fine: a model page may be half a screen (create line, table, a paragraph, a
figure). Navigation within a section: "previous / next" links at the bottom of every page
(Sphinx theme default) plus the catalogue table on each index. The final layout (numbers in
file names or not) is cosmetic; the numbers above only show the order.

---

## Style rules for the user guide

- Reader: an astronomer who knows SED fitting (has used Prospector, Bagpipes, CIGALE or similar)
  but not JAX, HMC or this code.
- **Reuse the existing pages.** Most of the text in `docs/tutorial/` and `docs/review/` is
  accurate and well written; move it into the new structure and edit it, rather than rewrite.
  New text only where a section doesn't exist yet or the current one is too technical for its
  new place (mainly §8).
- Each section starts with **what this step does and why it is needed** (2–4 sentences), then
  code, then the choices you can make, each with a recommendation.
- Plain statements, no metaphors (no "landscape", "basin", "valley", "funnel", "energy" outside
  the technical summary). Section 8 explains MCMC steps only by what they do and why.
- Equations only where they define a user-facing quantity (GMRF λ, error floor). Everything
  else links to the technical summary: "Details: [T8.3](...)".
- Every parameter, class and option named in the text is a link to its API entry.
- Recommendations are concrete ("use `max_resolution=500`"), with the reason in one sentence.
- No object-specific numbers from our test fits unless they illustrate a general rule
  (e.g. "≈2.7 s per iteration on a 69×69 grid" is fine as an order of magnitude).
- Priors are written out: `TopHat(mini=0, maxi=4)`, never a shorthand like `T(0, 4)`.
- References as in papers: `` `Calzetti et al. (2000)`_ `` (or `` `Calzetti et al. 2000 <Calzetti
  et al. (2000)_>`_ `` in parentheses), linking to the DOI (ADS if none). Targets live in
  `docs/reference_links.py` and reach every page through `rst_epilog`; add new papers there,
  with the DOI checked against Crossref.
- Navigation: every model is its own page; `titles_only` sidebar (pages only, collapsible).
  Section index pages give the catalogue as a table with a `:hidden:` toctree.
- Dust curve pages end with "Original set-up and screens": what geometry the curve was
  designed for and how to reproduce it (default birth screen is on for every curve).

---

## Part I — User guide

### 1. Introduction

- What spaSED does, in one paragraph: one spectrum per model pixel, every band fitted at its own
  resolution (filter → PSF → pixel integration per band), neighbouring pixels linked by spatial
  priors, posterior maps from gradient-based sampling. (Reuse `docs/index.rst`.)
- When to use it (multi-band imaging with different resolutions; resolved stellar population
  maps with uncertainties) and when not (a single integrated SED: use Prospector).
- Relation to Prospector: a fork, reuses the 1D priors and conventions; imported as `spased`.
- **Example fit** (placeholder): one figure — input images (a few bands, different PSFs) →
  posterior maps (mass, sSFR, dust, metallicity) → residuals. Filled in once the quickstart fit
  exists.
- How the docs are organised: user guide, tutorial notebooks, technical summary, API reference.
- Conventions box (from `tutorial/index.rst`): maggies, `True` = bad pixel, arcsec, `(y, x)`,
  base-10 logs, row-major maps, `$SPASED_DATA`.

### 2. Installation

Three set-ups, with a table at the top: *what you want → what to install*.

| You want to... | Install | Extra data |
|---|---|---|
| Fit with **exact FSPS stars**, standard set-up (Chabrier, MIST/MILES; the quickstart) | `pip install -e .` (+ CUDA JAX) | the prebuilt `$SPASED_DATA` download (fetched automatically, see 2.2) |
| Fit with **exact FSPS stars**, other IMF/isochrones/SFH bins | `pip install -e ".[fsps]"` on a machine with `$SPS_HOME` | build the extra tables once (`build_spased_data.py`), copy `$SPASED_DATA` to the fitting machine |
| Fit with the **emulator** (fastest, Prospector-α physics only) | `pip install -e .` (+ CUDA JAX) | clone `speculator` for the trained networks; no TensorFlow |
| **Train new emulator networks** | `conda_install.sh --speculator` (TF 2.13, Python 3.10, pinned stack) | — |

Subsections (reuse `tutorial/installation.rst`, reordered):
- 2.1 Base install and GPU JAX (`jax[cuda12]` matching version; `astro-sedpy` ≠ `sedpy`).
- 2.2 **The data tables** — what `$SPASED_DATA` is; the prebuilt download (what it contains,
  size, where it goes, how it is fetched, how to fetch it by hand on a node without internet);
  building other tables (`scripts/build_spased_data.py ssp|nebular|bins|list`; on a CPU node
  with python-fsps, then copy to the GPU node; auto-build when python-fsps is present).
- 2.3 Emulator networks (clone path, `prospector_alpha/` with three sub-networks; no TF needed).
- 2.4 The training environment (`speculator` extra) — short, and why it pins old versions.
- 2.5 Checking the installation (`sm.describe()`, `pytest tests/test_spectral_model.py`).
- 2.6 Building these docs.

### 3. Quickstart

A notebook (`docs/quickstart.ipynb`, rendered with stored outputs via myst-nb; the docs build
does not execute it). I write it and `docs/quickstart/make_mock.py`; you run both on the server
and copy the executed notebook back.

**Model:** exact FSPS stars with a delayed-τ SFH:

```python
neb = resolve_nebular()
sm = SpectralModel(
    [SSPStars(basis="ssp", sfh=DelayedTauSFH(), max_resolution=500),
     NebularLines(table=neb["lines"]), NebularContinuum(table=neb["cont"]),
     DustAttenuation("calzetti")],
    param_ties={"gas_logz": "logzsol"})
```

Free and spatial: `logmass`, `logzsol`, `tage`, `tau`, `dust2` (5 per pixel); `zred` fixed.

**Mock data:** made with the forward model itself, so the notebook can show true vs recovered
maps. Known maps (exponential-disk `logmass`, older and more metal-rich centre, smooth `dust2`)
→ `model.predict` → Gaussian noise. ~20×20 model grid at z ≈ 0.5; 5 bands at three pixel scales
(e.g. 3 optical at 0.05", 2 NIR at 0.1", PSFs of matching widths), so the multi-resolution
handling is visible. Runs in minutes on one GPU.

One cell per step, each preceded by 1–3 sentences of markdown ending in a link to the full section:

| Cell | Markdown (gist) | Links to |
|---|---|---|
| 0 | Load mock data: images, uncertainties, PSFs, true maps | — |
| 1 | Model grid + one `ImageObservation` per band | §4 |
| 2 | Spectral model: delayed-τ FSPS stars + nebular emission + dust | §5, §5.1.5 |
| 3 | Spatial priors (GMRF) | §6.1 |
| 4 | Free / spatial parameters and priors | §7.1 |
| 5 | Starting values: `logmass` map from an image; build the model | §7.2–7.3 |
| 6 | Checks: `profile_forward_model`, `diagnose_posterior` | §8 |
| 7 | MAP from several starts (the tage–τ degeneracy shows up here) | §8.1 |
| 8 | Sampler set-up (`prepare_sampling`) | §8.2 |
| 9 | Warm-up + `compare_chains` | §8.3 |
| 10 | Production run | §8.4 |
| 11 | Maps vs truth, residuals, an aperture SED | §9 |

### 4. Defining observations

Intro: one `PixelGrid` (where the galaxy is modelled) + one `ImageObservation` per band. Example
adapted from the Manda notebook (custom filter curves from files, PSF supersampling from the
PSF pixel scale, zeropoint, error floor), with `spased` imports:

```python
grid = PixelGrid(n_x=nx, n_y=ny, pixel_scale=0.1)      # finest image's scale
obs_list = []
for band in bands:
    wave, trans = np.loadtxt(f"filters/{band}.dat", unpack=True)
    obs_list.append(ImageObservation(
        flux=data[band]["sci"], uncertainty=data[band]["unc"],
        mask=data[band]["mask"],                        # True = bad
        filter_name=Filter(band, data=(wave, trans)),
        psf=data[band]["psf"],
        psf_supersampling=data[band]["pxscale"] / data[band]["psf_pxscale"],
        pixel_scale=data[band]["pxscale"], model_pixel_scale=grid.pixel_scale,
        zeropoint=data[band]["zp"], error_floor=0.02))
```

Subsections (reuse `tutorial/observations.rst`, reordered):
- 4.1 **The model grid** — pixel size ≈ half the sharpest PSF FWHM; no finer (cost, prior-set
  structure); at least as fine as every image; a margin of one PSF width.
- 4.2 **Image requirements**
  - Different pixel scales are fine, including non-integer ratios; do **not** resample images
    to a common grid first (it correlates noise and loses resolution).
  - All images centred on the same sky position and aligned (same orientation, no WCS handling
    in the code); `spatial_offset` for known small offsets; footprints must match unless
    `allow_partial_overlap=True` (worked IRAC example).
  - Units: maggies per pixel, or counts + `zeropoint`; conversion recipes (Jy, µJy, MJy/sr).
  - Background-subtracted; keep negative pixels; mask or model neighbours.
  - Uncertainty = 1σ map (not variance / ivar); independent-pixel assumption.
  - The error floor (why 0.01–0.02: emulator accuracy + float32 budget).
  - The mask.
- 4.3 **Filter bandpasses** — sedpy names; custom `Filter` from a curve; the curve must lie inside
  the model's rest-frame range × (1+z); partial coverage is not caught.
- 4.4 **PSFs** — on the image scale or supersampled; odd sizes; enough extent for the wings;
  check `obs.psf`.
- 4.5 Optional: rebinning a very large image before the fit (`rebin_to_pixel_scale`).
- 4.6 Checklist.

**Diagrams:** forward-model geometry (model grid → per-band PSF → per-band pixels, three
resolutions side by side); footprint/offset/partial-overlap cartoon.

### 5. The spectral model

Intro page (`spectral/index`; reuse the top of `tutorial/spectral_models.rst`):
- What a `SpectralModel` is: a list of components, evaluated per pixel. *Emitters* make light,
  *stages* change it (dust, IGM), *derived* components compute quantities. Order of the list
  does not matter.
- The quickstart model + `print(sm.describe())` output, annotated.
- **Choosing components from your rest-frame coverage** — a table: UV–NIR only → stars + nebular
  + attenuation; + mid/far-IR → + dust emission; nucleus → + AGN; blue bands at z ≳ 3 → + IGM.
- Avoiding double counting (the emulator already includes the nebular continuum, etc.).
- Evaluating a spectral model on its own (`sm.evaluate`, `sm.spectrum`) to get a feel for the
  parameters.
- Figure: `spectral_energy_flow.svg` (exists).

Each subsection below is its own directory: an index page with the **catalogue table** (each
row links to a model page) and the material shared by its models, then **one page per model**
in the format given under "Entry format" below.

#### 5.1 Stellar populations: SSP grid (`SSPStars`)

| § | Model | Create with | Free parameters |
|---|---|---|---|
| 5.1.1 | The `SSPStars` emitter | `SSPStars(basis=..., sfh=...)` | `logmass`, `logzsol` (`logzsol_sigma`), `zred` |
| 5.1.2 | Continuity SFH, fixed bins (Leja+19) | `SSPStars(basis="bins", zred=z)` | `logsfr_ratios` (n−1) |
| 5.1.3 | Dirichlet SFH, fixed bins (Leja+17) | `SSPStars(basis="bins", zred=z, sfh=DirichletBins(7))` | `z_fraction` (n−1) |
| 5.1.4 | Continuity / Dirichlet in any bins | `SSPStars(basis="ssp", sfh=BinnedSFH(agebins, bins=...))` | as above |
| 5.1.5 | Delayed-τ | `SSPStars(basis="ssp", sfh=DelayedTauSFH())` | `tage`, `tau` |
| 5.1.6 | Exponential | `SSPStars(basis="ssp", sfh=ExponentialSFH())` | `tage`, `tau` |
| 5.1.7 | Constant | `SSPStars(basis="ssp", sfh=ConstantSFH())` | `tage` |
| 5.1.8 | Burst | `SSPStars(basis="ssp", sfh=BurstSFH())` | `burst_logage` |
| 5.1.9 | Double power law | `SSPStars(basis="ssp", sfh=DoublePowerLawSFH())` | `dpl_tau`, `dpl_alpha`, `dpl_beta` |
| 5.1.10 | Log-normal | `SSPStars(basis="ssp", sfh=LogNormalSFH())` | `lognorm_t0`, `lognorm_tau` |

5.1.1 covers what every SFH shares: exact FSPS spectra as a weighted sum of a precomputed
table (no emulator error); `basis="bins"` vs `basis="ssp"`; tables in `$SPASED_DATA`, found by
build parameters; `sps_kwargs` for IMF/isochrones; metallicity interpolation
(`zinterp="reference"` / `"mdf"`); the young/old split `t_esc_yr`; `max_resolution`. Each SFH
sub-subsection then has its own create line, parameter table, physics and figure, e.g.
5.1.5 notes the tage–τ degeneracy when τ ≫ `tage`, and 5.1.6–5.1.7 the zero `tage` gradient
between SSP ages (prefer delayed-τ with NUTS, or fix `tage`).

**Diagrams:** SFR(t) for a few parameter values, one per SFH family (create; numpy only);
continuity bins at z = 1 with example ratios (`stellar_sfh.svg` exists — check it covers this).

#### 5.2 Stellar populations: emulators (`SpeculatorContinuum`)

| § | Model | Create with | Free parameters |
|---|---|---|---|
| 5.2.1 | Intrinsic stars (recommended) | `SpeculatorContinuum(dir, intrinsic=True, max_resolution=500)` | `logmass`, `logzsol`, `logsfr_ratios`, (`gas_logz`, `gas_logu`) |
| 5.2.2 | As trained (dust + torus inside the network) | `SpeculatorContinuum(dir, max_resolution=500)` | + `dust2`, `dust_index`, `dust_ratio`, `fagn`, `agn_tau` |
| 5.2.3 | Young stars (< 10 Myr) | `YoungStars()` | — (uses `sfr_young`, `logzsol`) |
| 5.2.4 | Continuity SFH helper | `ContinuitySFH()` | `logmass`, `logsfr_ratios` |

Page intro: what the emulator is (neural network trained on Prospector-α FSPS spectra;
Alsing+20), speed vs `SSPStars`, accuracy (~1–few %), fixed Prospector-α physics, training
ranges table, low-z caveat (oldest bin beyond training for z < 0.5). Options: `intrinsic`,
`young_split`, `max_resolution`, `wave_range` (and why not with dust emission), `mass_param`,
`fixed_inputs`. Legacy `JaxSpeculatorBasis` in a footnote.

**Diagrams:** intrinsic vs as-trained (which physics comes from the network vs the modules);
the young/old split at 10 Myr; emulator vs FSPS residual vs wavelength (from validation).

#### 5.3 Nebular emission

| § | Model | Create with | Free parameters |
|---|---|---|---|
| 5.3.1 | Nebular lines | `NebularLines()` | `gas_logz`, `gas_logu` |
| 5.3.2 | Nebular continuum | `NebularContinuum()` (only with `SSPStars`) | `gas_logz`, `gas_logu` |

Plus: tying `gas_logz` to `logzsol`; decoupling the nebular SFR (`param_quantity`); Lyα caveat.
**Diagrams:** `nebular_processes.svg` (exists).

#### 5.4 Dust attenuation

| § | Model | Create with | Free parameters |
|---|---|---|---|
| 5.4.1 | Kriek & Conroy 2013 (Prospector-α) | `DustAttenuation("kc13")` | `dust2`, `dust_index`, `dust_ratio` |
| 5.4.2 | Calzetti 2000 | `DustAttenuation("calzetti")` | `dust2`, `dust_ratio` |
| 5.4.3 | Power law | `DustAttenuation("power_law")` | `dust2`, `dust_index`, `dust_ratio` |
| 5.4.4 | Reddy 2015 | `DustAttenuation("reddy")` | `dust2`, `dust_ratio` |
| 5.4.5 | Salim 2018 | `DustAttenuation("salim18")` | + `dust_index`, `dust_bump` |
| 5.4.6 | Noll 2009 | `DustAttenuation("noll09")` | + `dust_index`, `dust_bump` (+ centre/width) |
| 5.4.7 | Cardelli 1989 | `DustAttenuation("ccm89")` | + `dust_R_V`, `dust_bump` |
| 5.4.8 | Fitzpatrick 1999 | `DustAttenuation("f99")` | + `dust_R_V` |
| 5.4.9 | Gordon 2003 SMC / LMC | `DustAttenuation("g03_smc")`, `("g03_lmc")` | `dust2`, `dust_ratio` |
| 5.4.10 | Birth-cloud screen | `birth="ratio"` / `birth="dust1"` | `dust_ratio` / `dust1`, `dust1_index` |
| 5.4.11 | AGN screen | (default for AGN channels) | `dust4`, `dust4_index` |
| 5.4.12 | Partly unobscured screens (Lower+22) | `Screen(..., f_unobscured=...)` | your name |
| 5.4.13 | Line optical depth scaling | `DustAttenuation(..., line_tau_scale=True)` | `line_tau_scale` |
| 5.4.14 | Custom screens and channel mapping | `screens=`, `channel_screens=` | your names |
| 5.4.15 | Other conventions: CF00, Bagpipes | `cf00_dust_derived()`, `bagpipes_dust_derived()` | `tau_V_total`, `mu`; `Av`, `eta`, ... |

**Diagrams:** `dust_transmission.svg` (exists; check it shows all curves); channel → screen
mapping (which light passes through birth / diffuse / AGN screens) — create; Charlot & Fall
2000 two-component schematic (cite or redraw).

#### 5.5 Dust emission

| § | Model | Create with | Free parameters |
|---|---|---|---|
| 5.5.1 | Draine & Li 2007 (Prospector-α) | `DustEmission()` | `duste_umin`, `duste_qpah`, `duste_gamma` |
| 5.5.2 | Modified blackbody | `ModifiedBlackbody()` | `dust_temp`, `dust_beta` |
| 5.5.3 | Casey 2012 | `Casey12()` | `dust_temp`, `dust_beta`, `alpha_mir` |
| 5.5.4 | Two-component (MAGPHYS-like) | `TwoComponentDust()` | `bc_xi_pah`, `bc_xi_mir`, `bc_temp_warm`, `ism_xi_cold`, `ism_temp_cold` |
| 5.5.5 | Any template grid | `NDTemplateDust(table)` | `duste_<axis>` |

Page intro: energy balance (total IR set by the absorbed luminosity; the parameters only set the
shape), when to include dust emission at all, `energy=` choices, self-absorption, two copies via
`rename_params`.
**Diagrams:** `dust_emission_shapes.svg` (exists); energy-balance sketch (absorbed UV/optical
= emitted IR) — create.

#### 5.6 AGN

| § | Model | Create with | Free parameters |
|---|---|---|---|
| 5.6.1 | Accretion disk, Temple+21 | `AGNDisk()` / `AGNDisk("galaxy_5500")` | `log_lagn_5500` / `fagn_bbb` (`log_fagn_bbb`) |
| 5.6.2 | Disk, power law | `AGNDisk(template="powerlaw")` | + `agn_alpha_nu` |
| 5.6.3 | Disk, broken power law | `AGNDisk(template="broken_powerlaw")` | + `agn_alpha_lam_blue`, `agn_alpha_lam_red` |
| 5.6.4 | Torus, Nenkova+08 (FSPS) | `AGNTorus("fagn")` / `("absolute")` / `("disk")` | `fagn` / `log_ltorus` / `agn_cf`; `agn_tau` |
| 5.6.5 | Torus, template grid (SKIRTOR) | `AGNTorusTable("skirtor")` | `agn_cf`, `agn_tau97`, `agn_incl` |
| 5.6.6 | Narrow lines, Richardson+14 | `AGNLines("disk")` / `("absolute")` / `("mass")` | `log_hbeta_to_l5500` / `log_lhbeta_agn` / `agn_elum` |
| 5.6.7 | Broad lines, Vanden Berk+01 | `AGNBroadLines()` | `log_lhbeta_broad_to_l5500`, `agn_blr_fwhm` (+ `agn_baldwin_beta`) |
| 5.6.8 | Broad/narrow ratio | `bl_nl_param()` | `log_bl_nl` |
| 5.6.9 | Balmer continuum | `AGNBalmerContinuum()` | `log_balmer_to_l5500` |
| 5.6.10 | Fe II | `AGNFeII(table)` | `log_lfeii_to_l5500` |

Page intro: the AGN is spatial (an amplitude map) kept at the nucleus by the radial prior (§6.2);
normalisation choices and what each amplitude means (`fagn` ≠ observed AGN fraction); start
with amplitudes only, add shape freedom later.
**Diagrams:** `agn_regions.svg`, `agn_disk_shapes.svg`, `agn_torus_shapes.svg` (exist).

#### 5.7 IGM absorption

| § | Model | Create with | Free parameters |
|---|---|---|---|
| 5.7.1 | Madau 1995 | `IGMAbsorption()` | `igm_factor` |

When you need it (a band below rest-frame Lyα). **Diagram:** `igm_transmission.svg` (exists).

#### 5.8 Linking components

`param_ties` (gas_logz = logzsol), `ties` / `param_quantity` (free nebular SFR), scoped ties,
`rename_params` (two copies of a component). Short, example-driven (reuse "Linking components"
from `tutorial/spectral_models.rst`).

#### 5.9 Adding new modules

Writing an `Emitter` (the `PowerLawXRB` example), a `Stage`, a `Derived`; channels and
`ChannelInfo`; requires/provides; `self.const` for float32-safe constants; mapping the new
channel to dust screens; tables in `$SPASED_DATA` with `save_table`/`register`; testing it with
numpy before using it in a fit. Link to T5.2 for the full interface.

#### 5.10 Emulating an existing SED-fitter model

- `mode="prospector"` / `mode="bagpipes"`: **not yet implemented.**
- What exists now: `presets.prospector_alpha(zred, backend="fsps_bins" | "speculator")` — what it
  contains, what is fixed vs free, how close it is to Prospector (bin-basis parity with
  `FastStepBasis`).
- Bagpipes by hand: parametric SFHs on `SSPStars(basis="ssp")`, `bagpipes_dust_derived()`,
  Calzetti/CF00 curves; not matched: BC03 grid, Inoue+14 IGM, Bagpipes nebular grid.

#### Entry format (every model in 5.1–5.7)

Each sub-subsection has, in this order:

1. **Create** — the constructor call(s), copy-pasteable, plus a table of its arguments
   (argument | default | meaning) when it has any; the quantities it requires/provides in one
   line if relevant.
2. **Free parameters** — table: parameter | meaning (units) | default | suggested prior |
   suggested start | usually (spatial / shared / fixed / tied). Suggested priors stay inside
   training / grid ranges; source: `tutorial/parameter_reference.rst`.
3. **Physics** — what the model computes, in a few sentences and at most one equation; the
   choices and caveats that matter for fitting; references.
4. **Figure** — existing figure, or an entry in the diagram list below.

Longer worked examples go in the tutorial notebooks, not here.

### 6. Spatial priors

Intro: what spatial priors do (link neighbouring pixels; faint pixels borrow information from
their neighbours; without them the outskirts are noise) and how they combine (a list,
log-densities add, the same list passed everywhere). Reuse `tutorial/spatial_priors.rst`.

- 6.1 **GMRF prior** — the penalty in one equation; λ dimensionless (prior widths);
  `lambda_from_pixel_sigma`; suggested λ table (logmass ~750, logzsol ~200, logsfr_ratios ~600,
  dust2 0–20; add tage/tau suggestions for the quickstart); dependence on grid size; it
  constrains differences only; checking λ by refitting.
  **Diagram:** prior draws / MAP maps for λ = 10, 100, 1000 (create); 4-neighbour stencil.
- 6.2 **Radial (AGN) prior** — what it encodes, `r_scale` ≈ PSF half-width in model pixels,
  `off_values`, fixed vs free centre (`agn_center_config`), use with `log_lagn_5500`.
  **Diagram:** allowed AGN amplitude width vs radius (create).
- 6.3 Writing your own spatial prior (metallicity-gradient example).

### 7. Initializing the model

- 7.1 **Choosing the parameters** — the two decisions per parameter (spatial/shared,
  free/fixed) and `sm.scene_configs(spatial=, free=, init=)`; writing the dicts by hand (the
  Manda-notebook style); per-parameter priors (supported classes, bounded vs unbounded, keep
  priors inside training/grid ranges, spatially varying priors `TopHat(mini=floor_map, ...)`);
  redshift (always shared, normally fixed); a typical set of free parameters and the resulting
  `ndim`; the parameter vector (`theta`, `theta_index`, `get_pixel_map`), briefly. Reuse
  `tutorial/parameters.rst`.
- 7.2 **Starting values** — why they matter (the MAP search starts from them); a single value
  (broadcast to every pixel) vs a map (`(n_y, n_x)` or flat `n_pix`), and per-component values
  for multi-valued parameters; starting strictly inside the bounds.
- 7.3 **A starting mass map** — `initialize_logmass_from_image`: Sérsic fit → total flux → M/L
  → spread over the grid; choosing the rest-frame band; `ml_ratio`; `logmass_floor` and keeping
  it inside the prior (the Manda notebook clips at 7); what to check in its printout. Worked
  example. Other maps, e.g. an AGN amplitude starting as a point at the nucleus.
- **Diagram:** image → Sérsic model → starting `logmass` map (from the quickstart).

### 8. Fitting

Intro: four calls, each inspected before the next. Flowchart diagram (create):
`run_multistart_optimize` → `prepare_sampling` → `run_jax_nuts(warmup_only)` per start →
`compare_chains` → `run_jax_nuts(warmup_result)` per region (chunks).
Before fitting: `profile_forward_model`, `diagnose_posterior` (symptom → fix table, from
`tutorial/fitting.rst`).

Level of explanation (draft, to agree on):

- **8.1 The best fit (MAP).** The fit first finds the most probable set of parameters, the
  maximum a posteriori (MAP) point. This gives you a best-fit model to inspect before spending
  hours on sampling, and gives the sampler its starting points. One optimisation can stop at a
  solution that is the best among nearby parameter values but much worse than the best overall
  (for example, the outskirts fitted as old and dust-free from one start and as young and
  dusty from another). `run_multistart_optimize` therefore starts from ten points: your
  starting values, and nine more in which every parameter except `logmass` is set to a
  different value across its prior range. Each start first adjusts only `logmass`, so the
  model has the right brightness, then all parameters. The results are then compared: runs
  that end with the same average parameters in the core, middle and outskirts are counted as
  one solution, and solutions that can be joined without the posterior dropping in between are
  merged. The printout lists the distinct solutions; each is treated separately from here on.
  What to look at: the table; `diagnose_posterior` at the best point; residual images.
  Options: `n_starts`, `tol` (don't loosen), `region_tol`, `barrier_tol`.
- **8.2 Preparing the sampler.** The sampler changes all parameters together, using the
  gradient of the posterior. It takes steps of one size for every direction, so it is efficient
  only if the posterior is about equally wide in every direction. In a galaxy fit it is not:
  within one pixel, mass, age, dust and metallicity are strongly correlated, and smooth
  changes spread over many faint pixels are much less constrained than changes in one bright
  pixel. `prepare_sampling` measures these widths at the best solution and builds a change of
  coordinates in which they are similar: one correction per pixel, and one for smooth patterns
  over groups of pixels. It first moves the reference point slightly away from the MAP so that
  no parameter sits exactly on a prior bound, where these widths cannot be measured. It reports
  a condition number, the ratio of the widest to the narrowest direction after the correction:
  about 100 is good, thousands mean the sampler will be slow. It also lists the chains to run,
  one per distinct solution.
- **8.3 Warm-up.** Each chain is first run for a while without keeping the draws. During this
  time the sampler chooses its step size, and the chain moves from its starting point to the
  parameter values typical of the posterior, which for faint outer pixels can take several
  hundred iterations (hence `num_warmup=1000`). `compare_chains` then checks two things: whether
  a chain is still moving (it needs more warm-up), and whether chains from different starts
  ended in clearly different places (separate posterior regions, which the sampler does not
  move between and which are reported separately). Collective slice moves (on by default):
  what they do in one sentence.
- **8.4 Production run.** One long chain per region, run in chunks (`continue_from`), saved
  after each chunk. How long (ESS ≈ 100 for medians and 68% intervals; order-of-magnitude
  timing). Checks: divergences, tree-depth saturation, R-hat/ESS per region. Report regions
  separately; don't pool them.
- 8.5 Saving and resuming (pickles, `np.savez`, what to archive).
- **8.6 (future) Global sampling with replica exchange.** Draft explanation (2026-10-05,
  pitched at a STEM high-school level; the user liked it; adapt once the global sampler
  replaces the per-region workflow above):
  - *Goal.* Thousands of parameters (mass, dust, age, ... in every pixel). The posterior gives
    a probability to every combination; we want samples, drawn so that likelier sets appear
    more often, for averages and error bars. A grid is impossible (10 values per axis →
    10^20000 points), so we use a random walk (MCMC) that spends time in each region in
    proportion to its probability.
  - *HMC.* Treat −ln(probability) as a height landscape and put a frictionless marble on it:
    a random push, Newton's laws simulated for a while (leapfrog steps, using the gradient),
    the end point is the next sample; an accept/reject test corrects the time-step error.
    The step size is the time step (too large: the simulated energy blows up, a
    *divergence*). NUTS chooses how long to roll (until the path turns back); fixed-length
    HMC rolls for a set time.
  - *Valleys.* The landscape can have deep valleys separated by ridges thousands of units
    high; the marble never crosses them, so one chain reports one valley and never learns
    about the others or their relative probability.
  - *Temperature.* A family of easier landscapes π_β ∝ q exp(β V), q the prior (sampled
    directly), V the log-likelihood, 0 ≤ β ≤ 1: β = 0 is the prior (no ridges), β = 1 the
    posterior, in between the ridges are scaled by β. The same idea as the Boltzmann factor
    exp(−E/kT): hot systems hop over barriers, cold ones freeze into one valley.
  - *Replica exchange.* N copies (replicas) at 0 = β₀ < … < β = 1 run at once on the GPU.
    After each round of local moves, neighbours propose to swap states, accepted with
    probability min(1, exp[(β_{i+1} − β_i)(V_i − V_{i+1})]) — the Metropolis rule for the
    joint system, so every replica still samples exactly its own π_β. Hot replicas find new
    valleys; swaps hand them down the ladder to β = 1. The non-reversible version swaps
    even pairs, then odd pairs, alternately, so states flow in one direction instead of
    diffusing.
  - *Numbers the run reports.* Per-pair swap acceptance (neighbours too far apart rarely
    swap); the communication barrier Λ (sum of pair rejections: how hard it is to get a
    state from β = 0 to 1; replicas N ≈ Λ / 0.3); round trips and tours (a state's journey
    between the ends; checked for physical change on arrival, otherwise they are empty);
    warmup (the sampler places the temperatures, sets their number, step sizes and HMC
    lengths) vs production (all frozen, samples kept).
  - Also worth a short box: why one chain at β = 1 is not enough even if it "looks
    converged" (it cannot see other valleys), and what the run cannot certify (no finite
    run proves every region was found).

### 9. Exploring and plotting the results

Reuse `tutorial/results.rst` and `tutorial/seds.rst`.
- Parameter maps and uncertainty maps; integrated quantities per sample.
- Derived quantities: SFR in bins / SFR₁₀₀, sSFR, mass-weighted age (continuity:
  `continuity_ln_sfrs`, `nonpar_*`; parametric: via `sm.evaluate(...).quantities`); surviving
  vs formed mass.
- Model images, residual (χ) maps, what common residual patterns mean.
- Pixel SEDs (`pixel_sed`), aperture SEDs (`aperture_sed`, PSF-matched), component SEDs
  (`component_sed`); plotting with `plot_scene_sed` / `plot_scene_components`.
- Spectral-model quantities per pixel (`sm.evaluate(...).quantities`, e.g. dust mass).
- Sanity checks on the maps (uncertainty growth outwards, λ sensitivity, parameters at bounds).
- **Figures:** from the quickstart fit (maps vs truth, residual triptych, aperture SED,
  components).

### 10. Tips and tricks

Reuse `tutorial/tips.rst`.
- Making a fit faster (table of measured costs), fitting in GPU memory.
- When the sampler struggles (ordered remedies).
- Precision: float32, `error_floor`.
- Common errors (message → cause → fix).
- FAQ-style items gathered while writing (e.g. "my images are already on a common grid").

---

## Tutorial notebooks (separate from the guide)

Use cases with full worked examples; each links back to the guide sections it relies on.
Candidates:
- An AGN host (disk + narrow/broad lines + radial prior; based on the Manda fit).
- Adding mid-IR bands: dust emission and energy balance.
- Fitting with the emulator (Prospector-α, continuity SFH).
- Several posterior regions: reading `compare_chains`, reporting regions separately.
- Writing a new spectral module.

---

## Part II — Technical summary

Same order as Part I; each section expands its counterpart. Most content exists in
`docs/review/`; the work is reordering, filling the gaps marked **new**, and cutting repetition.

- **T1 The problem and the model in one page** — notation; the posterior (from
  `review/index.rst`).
- **T4 Observations and the forward model** — filter projection (continuum: photon-counting
  weights; lines: delta functions), PSF resampling onto the model grid (odd grid, centring),
  convolution, exact area-overlap resampling and footprint rules, the likelihood and error floor.
  Source: `review/forward_model.rst`, part of `likelihood_priors.rst`.
- **T5 The model**
  - T5.1 **Spatial model** — mathematical definition on the grid: θ_i per pixel, θ_s shared,
    per-band prediction d̂_b = W_y [I_b(θ) ⋆ P_b] W_xᵀ, the parameter layout and `theta` storage
    contract. **New as a standalone section** (pieces in `review/index`, `forward_model`).
  - T5.2 **Spectral model** — components, channels, quantities, ties, evaluation order, units;
    then per-component physics and verification (emulator conventions, SSP tables and FSPS
    parity, SFH weights on the SSP grid, nebular, attenuation, dust emission, AGN, IGM).
    Source: `spectral_model.rst`, `stellar_emulator.rst`, `emission.rst`, component pages. The
    per-component *user* content (API, parameter tables) moves to §5; derivations and
    validation stay here.
- **T6 Spatial priors** — GMRF definition, scale `s`, the Neumann Laplacian, DCT
  diagonalisation; radial prior and its normalisation when the centre is free.
- **T7 Parameters, priors and initialization** — parameter priors, bijections to unconstrained
  space, the JAX log prior (`likelihood_priors.rst`); the Sérsic recipe (`initialization.rst`).
- **T8 Optimization and sampling**
  - T8.1 **JAX and automatic differentiation** — why everything is in JAX; exact gradients;
    `jit`; cost of a gradient ≈ a few forward passes; memory. **New.**
  - T8.2 **L-BFGS-B MAP and re-centring** (`optimization.rst`).
  - T8.3 **Multi-start MAP** — start design (prior quantiles, Latin hypercube, `keep`), the
    staged optimisation, grouping by regional means, the barrier merge along straight paths,
    choices and defaults with the evidence for them (tol 1e-3 vs 1e-6), what it cannot detect.
    **New** (now only in docstrings, CLAUDE.md and `todo/history.md`).
  - T8.4 **NUTS vs Metropolis–Hastings** — random-walk proposals scale badly with dimension
    (step ∝ d^{-1/2}, cost per independent sample ∝ d); HMC uses the gradient to make long
    moves with high acceptance (cost ∝ d^{1/4}); NUTS chooses the trajectory length
    automatically (U-turn criterion, tree depth); what limits it (condition number, step size
    set by the narrowest direction); why ensemble/nested samplers don't scale to 10⁴ dims.
    References: Neal 2011, Hoffman & Gelman 2014, Betancourt 2017. **New.**
  - T8.5 **Setting up for NUTS** — one subsection each:
    - unconstrained coordinates and the Jacobian-adjusted reference;
    - reference centring and the delta-χ² form (precision);
    - the mass matrix and why preconditioning is a change of coordinates;
    - per-pixel Gauss–Newton blocks and their Cholesky factors (`mass_chol`), fast estimator;
    - the coarse-grid correction T;
    - assessing the geometry (Lanczos condition number);
    - GMRF whitening (optional; when it hurts);
    - shared coupling (experimental).
    Source: `preconditioning.rst`, `sampling.rst`, `precision.rst`.
  - T8.6 **Warm-up, slice moves and production** — dual averaging, collective slice moves (the
    pattern set, exactness), continuation, multiple regions and why their weights are not
    computed (BAR / Laplace failures). Source: `sampling.rst` + investigation notes (**partly
    new**).
- **T9 Results** — PSF-matched aperture photometry derivation; regional summaries in
  `compare_chains`; R-hat/ESS definitions.
- **T10 Numerics and precision** — float32 measures (TF32, centring, floor); `_float_dtype`.
  Source: `precision.rst`.
- **T11 Other design decisions** — anything from `design_summary.rst` not placed above (removed
  numpy backend, data registry, table pinning); validation (`validation.rst`); references.

---

## What happens to the existing pages

| Current | Goes to |
|---|---|
| `tutorial/index.rst` (overview + full code) | §1 (overview, conventions) |
| `tutorial/installation.rst` | §2 (restructured around the three set-ups) |
| `tutorial/observations.rst` | §4 (mostly as is, reordered) |
| `tutorial/spectral_models.rst` | §5 intro, 5.1–5.10 |
| `tutorial/parameter_reference.rst` | dissolved into the per-model tables of §5 |
| `tutorial/parameters.rst` | §7.1–7.3 |
| `tutorial/spatial_priors.rst` | §6 |
| `tutorial/fitting.rst` | §8 (rewritten to the plain level above; the details to T8) |
| `tutorial/results.rst`, `seds.rst` | §9 |
| `tutorial/tips.rst` | §10 |
| `review/*` | Part II, reordered as above |
| `review/spectral_components.rst` + component pages | user content → §5; derivations → T5.2 |
| `api/*` | kept as the API reference; every §5 entry links to it |

## Diagrams

**Existing** (`docs/_static/figures/`): `spectral_energy_flow`, `stellar_sfh`,
`nebular_processes`, `dust_transmission`, `dust_emission_shapes`, `agn_regions`,
`agn_disk_shapes`, `agn_torus_shapes`, `igm_transmission` (generator:
`docs/figures/generate_spectral_figures.py`).

**To create** (numpy/matplotlib, run on the server; or drawn as SVG):
1. Forward-model pipeline per band (grid → spectrum → filter → PSF → pixels), three resolutions.
2. Image placement: footprints, `spatial_offset`, `allow_partial_overlap`.
3. SFR(t) for each SFH family (one panel per 5.1.x entry).
4. Intrinsic vs as-trained emulator: which physics comes from where.
5. Channel → dust screen mapping (birth / diffuse / AGN).
6. Energy balance (absorbed = emitted).
7. GMRF: effect of λ on a map; neighbour stencil.
8. Radial AGN prior width vs radius.
9. `logmass` initialisation: image → Sérsic → map.
10. Fitting flowchart (the four calls and what each returns).
11. Multi-start: optima table / barrier path along a straight line.
12. MH vs HMC/NUTS trajectories on a correlated 2D Gaussian (technical summary).
13. Preconditioning: posterior shape before/after, condition number.
14. Quickstart results: true vs recovered maps, residuals, aperture SED, `compare_chains` traces.

**From papers** (cite, or redraw with permission): Leja+2019 continuity-SFH prior draws;
Carnall+2019 parametric SFH shapes; Charlot & Fall 2000 birth-cloud schematic; Kriek & Conroy
2013 curves; Draine & Li 2007 templates; Nenkova+2008 torus; Temple+2021 disk template;
Madau 1995 transmission; Betancourt 2017 figures for HMC.

---

## Decisions so far

- One sub-subsection per model in §5, including one per SFH in §5.1.
- Every subsection is its own page; every model in §5 is its own page (see "Page structure").
- No full worked entries in the guide; use cases go in separate tutorial notebooks.
- `mode="prospector"` / `mode="bagpipes"`: documented as not yet implemented.
- Parameter configuration is §7.1, the first subsection of "Initializing the model".
- Quickstart: `SSPStars` + `DelayedTauSFH` on mock data; notebook rendered with myst-nb from
  stored outputs, executed on the server.
- Parameter tables: parameter | meaning (units) | default | suggested prior | suggested start |
  usually.
- Reuse the existing text wherever it fits.
- `$SPASED_DATA` is a separate download (not on GitHub), fetched during installation.

## Code tasks this implies (outside the docs)

**Fetching `$SPASED_DATA`.** pip does not run code at install time (a wheel or editable install
just copies files; `setup.py` post-install hooks are unreliable and don't exist for
`pyproject.toml` builds), so "fetch during install" needs one of these, and I'd do all three:

1. `conda_install.sh` fetches the data as its last step (that *is* during install, for conda
   users).
2. A command, `spased-data fetch` (console script) / `python -m spased.spectral.data fetch`,
   that downloads the archive, checks its SHA-256, unpacks into `$SPASED_DATA` and rebuilds the
   index. Used by (1), and by hand on clusters where compute nodes have no internet.
3. Fetch on first use: when `data.resolve()` misses a table that the prebuilt archive contains,
   it downloads the archive before trying to build (and says so). Then `pip install -e .` users
   never have to do anything; `SPASED_OFFLINE=1` disables it.

Hosting: Zenodo (versioned, DOI, no size problem) with the URL + checksum + data version pinned
in the package, so a code version always fetches matching tables. Contents: the Chabrier/MIST
SSP grid and its nebular tables at minimum; the Prospector-α bin bases for a few redshifts are
optional (they are cheap to build but need FSPS). Size to check before deciding what goes in.
