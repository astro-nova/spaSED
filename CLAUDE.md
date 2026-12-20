# spaSED

Spatially-resolved SED fitting: fit all pixels of multi-wavelength galaxy images simultaneously, recovering maps of stellar population properties.

## Designing for users who extend spaSED

Design each module from the perspective of a researcher adding their own implementation.
They should be able to write it in a separate file, import the public API and pass it to
the existing workflow without editing spaSED internals. Built-in modules should use the
same interface. Keep declarations of inputs, outputs, units and dependencies alongside
the implementation so other parts of the library can use them without special cases.

When adding or changing an extension point, document a minimal working example and test
it as an external user would. Make errors identify the module, the offending declaration
and how to fix it. For spectral components, start with the
[guide to adding modules](docs/guide/spectral/new_modules.rst).

## Current inference development objective

Build a **general global sampling pipeline** for scene fits: one adaptive procedure
across images, models, filters and supported priors, under 10 h per source, without
manual regional fits merged with unknown weights. Computed configuration weights are
acceptable (user, 2026-10-15) when the configurations are discovered automatically by
the procedure itself (e.g. by the sampler's own population or ladder, then the
automatic rule), not by multistart optimization; precedent: per-mode evidences (MultiNest) and BAR/MBAR
free-energy differences between metastable states.

**Before interpreting a sampler run, reviewing a proposal or suggesting another test or method,
read [todo/sampler_gates.md](todo/sampler_gates.md)** for the evidence standards and stopping rules.
Apply its [testing philosophy](todo/sampler_gates.md#testing-philosophy) even when diagnostics look good.
Report mock recovery and sampler reliability separately. If a proposed test cannot distinguish the
claimed outcomes, flag that in the work order and keep the cause unresolved.

Read [todo/new_plan.md](todo/new_plan.md) for the current work order and status. Search
[todo/history.md](todo/history.md) with `python scripts/history.py` (by image, approach, kind,
date and text; the `history` skill) and read only the matching entries, never the whole file. [scripts/cells/README.md](scripts/cells/README.md)
indexes the active cells and scripts. Archived plans, investigations and the local-fitting
recipe below are background.

**`scripts/archive/` holds finished development work** (moved 2026-12-20; [its README](scripts/archive/README.md)):
notebook cells, scripts and tests of closed, parked or abandoned workstreams (October drivers, umbrella, NRST,
the six-stage pipeline, SMC screens, finished diagnostics). Leave it out of routine searches, reviews and
suggestions; open it only when looking up how an old result was produced. It is not maintained, and pytest never
collects it. If a current task needs one of its files again, copy it back to its former location and say so.

Keep exact prior draws, the emulator, amplitude-map coordinates, HMC with an adapted
metric and collective slices as the baseline building blocks. The global sampler stays
open until one works well (user, 2026-11-17). The workflow (`spased.fitting`: prepare_model,
fit_integrated, initialize_model, warmup, fit) runs physical-coordinate NRPT
(`spased.inference.nrpt`) through a sampler-agnostic backend interface (user, 2026-12-17;
design `todo/pipeline_redesign.md`); SMC is parked. The development copies
(`spased/dev/nrpt_physical.py`, `physical_kernel.py`, `scalable_metric.py`) stay for experiments
and their tests; change them first, port to `spased/inference` once adopted. Experiment
status, the current hypothesis and the queue live only in the plan.

Plan maintenance (user rule, 2026-10-15): keep `todo/new_plan.md` a concise current
work order of 100–250 lines, replacing outdated content rather than appending. Whenever you
edit the plan, `scripts/cells/README.md` or `todo/archive/`, follow the `plan-maintenance`
skill (`.claude/skills/plan-maintenance/SKILL.md`); add history entries with the `history` skill.

Persistent rules:
- **Prefer existing code to new machinery (user, 2026-12-20).** Before writing a helper, look for one in spaSED
  itself (e.g. `_fftconvolve_same` for a PSF-like convolution, the code path the model actually runs) or in a
  common scientific / astronomical library (numpy, scipy, astropy, photutils, statmorph, scikit-image, reproject,
  ...), and use it when it fits. In-house code is fine when it brings a real gain: running on the GPU / under JAX
  (jit, grad, vmap), speed or memory, or a fit the library cannot do; say briefly what the gain is.
- Preserve the scientific priors and target. Resolve unsupported components
  explicitly rather than changing the prior to suit a sampler.
- Learned mode/direction information is allowed under the user's 2026-10-14 rule:
  the procedure must be automatic and the same on every image, with no hand-named
  mode menu, per-image code or assumption of an exhaustive basin catalogue.
- Freeze adapted settings for production; recompute state-dependent compensation
  at the current state. Exact reverse/density/Jacobian accounting is required.
- Design ground rules (user, 2026-11-17):
  - **No arbitrary numbers.** Every numerical choice in a method (breakpoints, chain lengths,
    cutoffs, tolerances, gate thresholds) is either derived automatically by the procedure from
    the run itself, or a general default the user has explicitly confirmed. User-facing choices
    (e.g. ESS target, number of seeds) are config entries with a sourced default, recorded per run. When proposing one,
    state where it comes from. Existing values in `inference.default.yaml` and the cells don't count
    as confirmed just because they exist; check where they came from before relying on them.
  - **No transfer of tuning between images.** A value found or tuned on one image (e.g. SB's chain
    length 20 → 40 at β 0.012, set from the AGN host's β 0.015–0.025 transition) is not a setting
    for another image or a default. If one is reused for comparability, label it as image-specific
    and get the user's agreement.
  - **No mixing of complex algorithms** unless necessary and agreed with the user. A method must
    not run on another method's driver or adapted state (e.g. SMC moves through the
    replica-exchange driver with NRPT-tuned step sizes and metrics), so that failures can be
    attributed. Shared low-level pieces are fine: target, emulator, preconditioners, HMC step,
    metric map, slice moves.
  - **Prefer a clean restart** over continuing a run under a changed or mixed method, unless the
    user says otherwise.
- One GPU job at a time, bounded screens first. Follow the plan's gates (thresholds
  set by the user) and compare samplers at matched wall time; both images are
  required before adoption.
- No Prospector compatibility (user, 2026-12-09). The collaboration is over: deviate from
  Prospector conventions, code and API shapes wherever a choice is arguably more correct
  or makes the library more readable or convenient, and add no shims or re-exports for
  Prospector users. Changes to the forward model's numbers still need the user's call on
  timing relative to running experiments. Speculator support was dropped as legacy
  (user, 2026-12-09); stars come from FSPS tables (`SSPStars`).
- Do not require cold-chain convergence or proof that cold NUTS fails before
  pursuing global exploration. This does not waive the comparative kernel gates.
- Benchmark rule (user, 2026-10-15): the AGN L/H residual branches and L/M/M′/H
  configurations (and TNG's β 0.01–0.1 origin memory) are benchmarks. Methods take no
  inputs computed from them (mode differences, directions, alignments); diagnostics may
  only evaluate methods on them (fixed-b basin labels, crossing counts, start dependence).
- Agreement across starts does not prove completeness; disagreement does not
  establish distinct modes. Multistart provides geometry/starts, not posterior
  weights. Likelihood, projected labels and forced-trip counts are not weights.

## What This Project Does

A JAX-based framework originally developed from [Prospector](https://github.com/bd-j/prospector), with its own scene model, modular spectral model, spatial priors, and gradient-based inference. It fits an SED at every pixel on a model grid, then for each photometric band: projects through the filter, convolves with that filter's PSF, and resamples to the observation's pixel scale. This handles multi-resolution data natively (e.g., HST at 0.1"/pix + Spitzer at 0.6"/pix) without degrading any image.

## Architecture

spaSED has its own scene model and modular `ModelComponents`, parameter bookkeeping (`ParameterLayout`, field-shaped parameters), and image noise model (`IndependentGaussian`). It retains Prospector-derived prior distributions and conventions, inherited from the fork rather than chosen. The upstream 1D models (`SpecModel`, `ProspectorParams`, emcee/dynesty fitting, results I/O) were retired on 2026-10-16 to `archive/legacy_1d/` (not packaged); `NoiseModel` stays only so pickled observations load. Prospector itself is not an installation dependency. The 2D forward model and fitting are **JAX-only**:

- **JAX** (`Model` + `ModelComponents`): forward model is `jit`/`grad` compatible; the workflow samples with NRPT (`spased.inference`), and BlackJAX NUTS (`run_jax_nuts`) remains for local fits.

The old numpy 2D backend (`SceneModel` + numpy `SpeculatorBasis`, for emcee/dynesty) was **removed** — it duplicated the forward model, only worked on small grids, and was never used in practice. The speculator emulator (`SpeculatorContinuum`, the legacy `JaxSpeculatorBasis` path, `YoungStars`, `ContinuitySFH`, the `speculator` extra) was removed on 2026-12-09.

### Precision (important for NUTS)

The JAX path runs in **float32 by default** (fast on GPU). Three things make float32 NUTS viable; the first two are built in, the third is the default:

1. **True-fp32 matmuls.** On **Ampere+ GPUs only**, JAX silently runs float32 matmuls on TF32 tensor cores (10-bit mantissa, ~1e-3 relative error). For high-SNR pixels that is O(1)·sigma of *prediction noise*, which makes the chi2/NUTS energy stochastic and collapses the step size. The spectral model's matrix products (`spectral.base.matmul`) and the filter projection pass `precision=jax.lax.Precision.HIGHEST` explicitly (negligible cost; these matmuls are small). Pre-Ampere GPUs (e.g. V100) were never affected — this fix changes nothing there.
2. **Reference centering** (`u_ref` in `build_log_posterior_fn`, `center_at_init=True` in `run_jax_nuts`/`run_jax_chees`): sampling coordinates become offsets from the reference (so leapfrog positions are O(1) instead of O(|L^T u_map|) ~ 1e3-1e4 where float32 updates quantize), and the data term is computed in delta-chi2 form (each summand O(1) instead of an O(1e4-1e6) total). Posterior unchanged; `result["log_posterior"]` is relative to the reference, with the constant in `result["lnp_offset"]`. `model.theta` must be the reference before sampling (`prepare_sampling` leaves it at the Jacobian-adjusted mode). When resuming from `warmup_result` / `continue_from`, the stored `u_ref` and transforms are reused automatically (the stored reference wins over `model.theta`).
3. The intrinsic float32 floor: predicted fluxes carry ~1e-5 relative rounding (`exp` of the log-spectrum + fp32 accumulation over the wavelength grid), i.e. ~1e-5·SNR per pixel in chi units. With max-pixel SNR ≲ few hundred this contributes ≪1 to the energy error and float32 mixes; for SNR ≳ few thousand the accumulated energy noise approaches O(1). Before reaching for float64, note that SNR ≳ 100 per pixel already exceeds the **spectral model's few-per-cent systematic accuracy** — such data should carry an `error_floor` (~0.01–0.02, see `ImageObservation`) on statistical grounds anyway, which as a side effect caps SNR and keeps float32 comfortably inside budget.

For float64, enable at the top of your script **before importing the model**: `import jax; jax.config.update("jax_enable_x64", True)`. All dtype-sensitive arrays go through `_float_dtype()` (in `jax_scene_model.py`, `priors/continuity_prior.py`, `priors/radial_prior.py`, `jax_sampling.py`, `diagnostics.py`, the `spased.dev` modules), which returns float64 when x64 is enabled and float32 otherwise. `spased.spectral` does not use `_float_dtype()`: it builds its arrays at JAX's default float, which follows the same x64 switch (fine at float32; float64 runs of the full model don't fit on the GPU anyway). `run_jax_nuts` reports tree-depth saturation; if it's still high despite centering + `mass_chol`, check the geometry with `assess_inverse_mass_matrix` (Lanczos) and add a `coarse_correction` (below).

### Forward Model Pipeline (per likelihood call)

1. Evaluate the per-pixel `ModelComponents` (`spased/spectral/`): emitters (`SSPStars`,
   nebular lines, AGN disk/lines, ...) -> stages (dust, IGM) -> rest-frame
   ln L_nu [Lsun/Hz] continuum + line luminosities [Lsun]
   The fit evaluates the spectral model only on the rest-frame range its filters can see
   (`Model(trim_wavelengths=True)`, default: filter transmission / (1+z) over the
   redshift range, ±10%; with energy balance the blue end stays at the grid start and the red
   end reaches ≥ 5 µm), via `ModelComponents.restrict_wave` (a grid-defining component must support it, as
   `SSPStars` does; a grid given with `ModelComponents(wave=...)` and defined by no component,
   e.g. an AGN-only model, is sliced directly; components that integrate over the full grid
   refuse, and the full grid is kept). Displayed
   spectra and SED extraction keep the full grid. `SSPStars(wave_range=...)` trims explicitly.
2. For each filter/observation:
   a. Project continuum (F_nu weights) and lines (delta functions) through the filter → model flux image
   b. Convolve with PSF on the fine model grid (exact linear convolution on fast FFT lengths;
      PSF spectra precomputed in `prepare_obs`; bands with equal PSF shapes batched)
   c. Resample to observation pixel scale (exact flux-conserving area overlap)
3. Compare to observed images via chi-squared likelihood

`Model` takes a `ModelComponents` as `sps` (shared/spatial configs unchanged; see
`ModelComponents.scene_configs`); anything else is refused. See `todo/archive/MODULAR_SPECTRAL_MODEL.md`
for the component system, the parameter/quantity registry and the verified unit conventions.

### Key Modules

The package is `spased/` at the repository root, imported as `spased` (originally forked from Prospector and renamed from `prospect` so the two can coexist).

```
spased/
  models/
    jax_scene_model.py      # Model(components, params, grid, spatial_priors=, emulator=) (validates one
                            # spatial prior per map; Model.from_configs for prepared configs;
                            # fingerprint(); JAX forward model, jit/grad; build_log_posterior_fn;
                            # its .parametric: the same functions with the preconditioner arrays
                            # (mass_chol, coarse, shared coupling, u_ref, amplitude-map beta) as P)
    parameter_layout.py     # ParameterLayout: field-shaped params, flat theta contract, prior bounds/scales, block indices
    pixel_grid.py           # PixelGrid (model spatial grid definition)
    initialization.py       # Sersic fitting and logmass initialization from images
    source_profiles.py      # parametric sources as derived per-pixel maps (todo/parametric_agn.md):
                            # PointSource (AGN: log_lagn_5500 = log L_total + log10 w, w = quadratic
                            # B-spline weights of a free sub-pixel centre); given in Model's
                            # params["parametric"] (params = {"shared", "spatial", "parametric"}), its parameters
                            # shared <field>_<parameter>; generated in ParameterLayout.unpack, never sampled
    amplitude_map.py        # flux-level sampling coordinate for amplitude parameters (declared by
                            # components via Parameter.amplitude): y = v + a, a = flux in noise units
                            # (log-like below the noise, linear above); triangular, exact Jacobian;
                            # build_amplitude_map -> build_log_posterior_fn(amplitude_map=...)
    scene_prediction.py     # ScenePrediction (Model.predict_scene(theta, obs_set, component_breakdown=,
                            # include_dustfree=)): the full spectral model once at one theta: per-pixel spectra
                            # per emitter (+ without dust: evaluate(dustfree=True)), fine-grid band images,
                            # PSF-convolved observed-pixel images; pixel_sed / aperture_sed(photutils pixel
                            # aperture in model-grid pixels, mapped to each band by WCS) sum them;
                            # Model.predict_scenes(thetas, ..., batch_size=): the same for many states, jit + vmap
    photometry_emulator.py  # per-run photometry emulator: sum of terms, exact amplitude x table
                            # (stellar mass per SSP age/bin from the exact SFH, young-window SFRs,
                            # absolute AGN amplitudes); terms with many galaxy-wide (shared)
                            # parameters are conditional: a table over the per-pixel axes,
                            # recomputed from the exact model at the current shared values;
                            # build/validate/emulator_log_weights;
                            # model.emulator = emu replaces the SED step in the forward model
  priors/                   # own package (import from spased.priors; the old spased.models.* prior modules are gone)
    distributions.py        # 1D prior distributions (TopHat, Normal, ClippedNormal, LogUniform, StudentT, ...)
    parameter_prior.py      # JAX densities of the 1D distributions (build_log_prior; allow-list)
    scales.py               # prior_half_width: the prior scale of the MAP coordinates
    beta.py, prior_data/    # Prospector-beta population priors (import explicitly; needs astropy)
    base.py                 # SpatialPrior (interface: log_prior(params, layout), params = field-shaped maps), SpatialPriorSet
    continuity_prior.py     # ContinuityPrior(pixel_sigma={name: physical width}); precision 1/sigma^2; DCT helpers
    radial_prior.py         # RadialDecayPrior(r_scale, param_names, off_values, center), radial_center_config
                            # new spatial priors: <name>_prior.py subclassing SpatialPrior, exported in priors/__init__
  observation/
    observation_set.py      # ObservationSet: native bands (add_band: flux_unit, zeropoint, mask by reason,
                            # PSF checks, error floor), prepare(grid) -> ImageObservations, plots, HDF5
    image_observation.py    # ImageObservation (one band on the model pixel scale)
  spectral/                 # modular per-pixel spectral model (xp-generic; used with JAX in the scene model)
    base.py                 # ModelComponents, Emitter/Stage/Derived, quantity resolution, ties, param_ties, scene_configs
    ssp.py                  # SSPStars: exact FSPS stars from $SPASED_DATA tables (bins or SSP basis) + chosen SFH
    presets.py              # named configurations, e.g. prospector_alpha(zred) (FSPS bin basis)
    data.py                 # $SPASED_DATA registry (default ~/.spased): save/load/validate tables with meta pins
    builders/               # offline table builders: fsps.py (SSP grid, FastStepBasis-exact bin basis, nebular), agn.py (FeII, SKIRTOR)
    nebular.py              # NebularLines / NebularContinuum (tied to sfr_young, logzsol)
    dust_emission.py        # DustEmission (DL07), ModifiedBlackbody, Casey12, TwoComponentDust (MAGPHYS-like), NDTemplateDust; energy balance
    agn.py                  # AGNDisk (Temple+21 continuum only, Wang+24, broken power law), AGNLines (Richardson+14),
                            # AGNBroadLines (VdB01), AGNBalmerContinuum, AGNFeII, AGNTorus (Nenkova+08; fagn/absolute/disk),
                            # AGNTorusTable (SKIRTOR), QSOGenAGN (full QSOGen SED: continuum + hot dust + line templates,
                            # line type from QSOGen's M_i(z); zero outside 979-30000 AA, `valid_wave` -> Model warns per band;
                            # todo/qsogen_integration.md); attenuation.py curve "temple21_qso" = QSOGen's quasar curve;
                            # AGNScatteredLight (stage, Stepney+24): 10**log_agn_f_scat (default; or linear
                            # agn_f_scat) x the pixel's intrinsic AGN
                            # continuum, channel agn_scattered, unattenuated by default; before every other stage
    attenuation.py          # DustAttenuation (kc13, calzetti, salim18, noll09, ccm89, f99, g03_*; f_unobscured screens),
                            # provides L_absorbed (+ _birth/_diffuse/_agn split), tau_diffuse
    sfh.py                  # continuity helpers; SFH families for SSPStars: ContinuityBins, DirichletBins,
                            # Exponential/DelayedTau/Constant/Burst/DoublePowerLaw/LogNormal SFH
    igm.py
    build_tables.py         # builds all data tables from $SPS_HOME (needs python-fsps)
    data/                   # shipped .npz tables (nebular, DL07, torus)
  sources/
    constants.py, agn_data/ # physical constants; AGN template tables (read by spectral/agn.py; incl. the
                            # QSOGen table agn_qsogen_t21.npz from builders/agn.build_qsogen_table)
  likelihood/
    noise_model.py          # NoiseModel (kept so pickled observations with the old default load)
    image_noise.py          # IndependentGaussian (the scene likelihood's image noise model), image_noise(obs)
  fitting/                  # the workflow (spased.fitting exports it; experiments: spased/dev/)
    stages.py               # the five stage calls: prepare_model (+ preflight: the sampler's reference),
                            # fit_integrated, initialize_model (refine "amplitudes" | "joint" | False; every start
                            # kept, best_start), warmup (backend adapts and freezes; per run in workdir/runs/<run>),
                            # fit (production; more n_production extends; rerun restarts from the freeze);
                            # (+ optimize_model); content fingerprints decide reuse / continuation / new revision
                            # (earlier outputs -> workdir/revisions/); budgets; assessments
    config.py               # ScienceConfig (what is fitted/reported), InferenceConfig
                            # (spased/config/inference.default.yaml: every numerical choice with its source; the
                            # seed), ExecutionConfig (workdir, budgets, cadence, memory: never fingerprinted),
                            # FitConfig; from_legacy converts pre-2026-12-17 PipelineConfigs (stage 1-3
                            # fingerprints unchanged)
    results.py              # Result parent + ModelResult (model_summary, preflight) ... WarmupResult (rounds,
                            # warmup traces, ladder) and FitResult (samples() -> SampleSet, quantity_table, export);
                            # compare_runs (never pools); load_result converts old configs on load
    assessment.py           # per quantity: median, 16-84%, tau by three estimators, ESS from the largest,
                            # resolved or not (spased.inference.autocorr.RESOLUTION_RULE); no quality labels
    information.py          # prior_posterior_distance(fit): descriptive KS distances for scalar quantities
                            # and absolute / mean-subtracted pixels. Keep MCMC repeats, no iid p-values.
                            # See todo/information_gain_design.md and scripts/information_gain_validation.py.
    storage.py              # HDF5 helpers (write_tree / read_tree); SampleStore (the old pipeline's store)
    quantities.py           # named quantities with explicit definitions (mass formed, SFR_100, mw_age,
                            # pixel_mean, ...): the sampler's per-sweep records and the reports use the same ones
    integrated.py           # integrated photometry (footprint overlap, floor once), one-zone model + prior
                            # mapping, run_nested (dynesty, own priors, weighted samples kept),
                            # select_best_fit / select_representatives, lift (validated), fit_amplitudes
                            # (shared=True: joint refinement)
    prior_draws.py          # exact joint prior draws (draw_exact_prior, _exact_prior_plan): uniform shared
                            # params, box-truncated continuity maps (DCT rejection), radial maps; _as_prior_set
    jax_sampling.py         # MAP (run_jax_optimize, run_multistart_optimize), prepare_sampling,
                            # IMM estimators (diag/block/GN), shared block, coarse correction, assess,
                            # slice patterns and slice sweeps, run_jax_nuts
    diagnostics.py          # profile_forward_model, diagnose_posterior, compare_chains, split_rhat,
                            # summary_matrix (regional-mean summaries used by the samplers)
  inference/                # the workflow's samplers and their machinery (copies of the dev modules, 2026-12-17)
    target.py               # Target (dict + documented keys), make_target, scene_target(model, obs, reference_theta,
                            # tempered_continuity=, quantities=): exact reference, V, move box, collective
                            # directions, metric parts + scalable structure, summaries, named quantities,
                            # fingerprint parts (= the dev target's, so dev runs' identities match)
    nrpt.py                 # NRPT with the physical kernel (= dev nrpt_physical VERSION 2026-11-25a, same chain):
                            # records outside the checkpoint (<run>.records.h5), stop_at_freeze, named quantities
                            # recorded per rung and sweep (Q), execution settings may change on resume,
                            # fixed-beta identity by content (run_digest, starts sha); dev checkpoints read only
    physical_kernel.py, scalable_metric.py   # copies of the dev modules (SamplerStop for SMCStop)
    records.py              # RecordStore (HDF5 streams + blobs, truncate to the checkpoint's counts), MemoryRecords
    backends.py             # SamplerBackend (the workflow's interface), NRPTBackend, register_backend
    samples.py              # SampleSet (states, weights, per-sweep traces, provenance)
    ladder.py, tuning.py, autocorr.py, errors.py   # ladders / fronts, Buchholz pilot rule, tau estimators
                            # + assess_trace, SamplerStop (numpy only, testable without JAX)
  plotting/                 # observations (plot_observations, plot_psfs), images (plot_maps, plot_model_images),
                            # sed, samples (plot_corner, plot_traces, plot_pairs, plot_stability), diagnostics
                            # (plot_emulator_histograms, plot_ladder, plot_rounds), tables (parameter_table,
                            # model_summary), _common (show, extents)
  dev/                      # experimental code, not in the production path (importable for the cells;
                            # smc_mutation.py: standalone waste-free SMC + adaptive HMC, no NRPT driver
                            # (design todo/smc_standalone_design.md; baseline default, extensions behind switches, e.g.
                            # metric="affine_scalable"; replay_dir + replay_stage for tests / dev only);
                            # spased.dev re-exports it; tests in tests/dev/; physical_kernel.py: the reflective
                            # HMC in physical coordinates shared by the samplers (affine metric from weighted samples,
                            # luminosity shear of the amplitudes, full or with a stage-adaptive strength per pixel /
                            # pooled, per-chain or shared metric; todo/physical_kernel.md);
                            # scalable_metric.py: its exactly invertible structured metric for large grids (completion,
                            # per-pixel blocks + dense coarse "m1" (leading) / CDF 5/3 lifting "m2" (parked) / DCT
                            # benchmark "b0", collective correction + decoupling;
                            # make_affine_kernel(ops_fn=make_structured_ops(...))); every experiment cell
                            # imports the driver as `import spased.dev.jax_pt_dev as jpt`)
    nrpt_physical.py        # NRPT with the shared physical kernel (todo/nrpt_shared_kernel.md): exact prior draw
                            # at beta 0, DEO swaps, doubling warmup rounds (N = ceil(2 Lambda) + 1, per-rung M1 metric
                            # from online moments, Buchholz pilot rule per rung), frozen production, exact resume
                            # (the development copy; the workflow's is spased/inference/nrpt.py)
    regional/               # the old six-stage pipeline, frozen 2026-12-17: jax_pt (replica-exchange driver),
                            # engine, msm, hierarchy, production, and frozen copies of the old stages / results /
                            # config (+ sampling.default.yaml); its load_result reads old six-stage workdirs
    jax_pt_dev.py           # frozen copy of the driver at revision 2026-10-16a WITH the hooks:
                            # transport=, bias= (umbrella windows), extra_move=, MAMS, hmc_length=
                            # "adapt", metric_pool, reestimate= / reestimate_preconditioners,
                            # reference={"gaussian_u"}, shared_slices, photometric shared coupling,
                            # per-lane HMC lengths, tempered_transition_log_ratio; not maintained
    jax_st.py               # non-reversible simulated tempering (NRST; todo/n3_nrst_design.md), BAR helpers
    jax_umbrella.py         # umbrella windows: origin labels, CV selection (quench_direction), MBAR,
                            # window_check, umbrella_analysis (uses the driver's bias= hook)
    jax_smc.py              # tempered SMC, prior-only NUTS draws (sample_joint_prior), region classifier
    jax_batched.py          # run_batched_nuts (lockstep NUTS at fixed betas), compare_starts
    jax_transport.py        # ridge-transport builders (find_degeneracies, build_ridges); their run_jax_nuts hook is retired
    jax_pt_transport.py     # transport-assisted swaps (affine family, curvature prototype; transport= hook)
    jax_compensated.py      # compensated collective moves, maps A/B (extra_move= hook)
    jax_chees.py            # ChEES adaptive HMC -- never worked reliably; not maintained
```

### Parameter System

Parameters split into **shared** (global, e.g., redshift) and **spatial** (per-pixel, e.g., logmass, dust). `Model.layout` (a `ParameterLayout`) stores each in its **field shape**: shared `(N,)`, spatial `(n_y, n_x)`, or `(n_y, n_x, N)` with `N` components per pixel. `model.params` holds the current values in those shapes; `get_pixel_map` returns a copy. Priors are **not tiled**: a scalar or per-component prior broadcasts over the field, and a spatially varying prior may give its parameters as `(n_y, n_x[, N])` grids. Spatial priors receive the same field-shaped dict (`log_prior(params, layout)`).

Flattening is confined to the numerical boundary, the free-parameter vector `theta` (`layout.pack`/`unpack`, `theta_index`). Its order is a storage contract: free params in declaration order, shared first, each a contiguous block holding its field in C order (pixel-major, row-major grid, components last). This is identical to the old `ProspectorParams`-tiled order, so saved samples, `mass_chol` blocks and `warmup_result`s stay valid. Don't flatten a dict of fields with `jax.flatten_util.ravel_pytree` (it sorts keys). Prior bounds, prior scales and the JAX log prior come only from the layout (`bounds`, `prior_scales`, `build_log_prior`). Fixed params enter the forward model at their configured `init`.

**`logmass` vs `mass`**: The model accepts `logmass` (log10 Msun) as a spatial parameter. When present, the forward model uses it directly (`logmass * ln10` instead of `log(10**logmass)`), producing exact gradients and equalizing parameter scales. Use `initialize_logmass_from_image()` to set spatially varying initial values from a reference-band Sersic fit.

For a 10x10 grid, typical ndim ~900.

### Existing local fitting pipeline (available implementation)

This describes the available local-sampling API and its historical regional
workflow. Separate regional inference is not the deliverable or a fallback for
the active global-sampler task; follow `todo/new_plan.md`. These calls remain useful
for initialization and local diagnostics (EXAMPLES.md section 2,
docs/guide/fitting/). The numbers below (tolerances, start counts, iteration counts,
speed-ups) were measured on one fit, the TNG galaxy. They are not confirmed general
defaults (see the design ground rules above):

1. `run_multistart_optimize` — staged (logmass first) L-BFGS from the current theta + 9 dispersed galaxy-wide starts (`n_starts=10`), `tol=1e-4`, `n_recenter=1`, `maxiter=5000` (tested: within 2 lnP of tol=1e-6 at ~half the time; tol=1e-4 without recentering stopped ~350 lnP short; tol=1e-3 stopped after 30–100 iterations next to the starts, so all 10 looked distinct); groups optima by regional means (`region_tol=0.2` prior scales), then merges optima whose straight connecting path dips < `barrier_tol=50` (flat ridges such as delayed-τ tage–tau, where runs stop at different points) and prints how many distinct optima (candidate regions) it found with their regional means (`success=False` is common in float32 at a usable optimum).
2. `prepare_sampling(obs, model, sps, map_result)` — Jacobian-adjusted reference from the best optimum (left in `model.theta`), `mass_chol` + `coarse_correction` there, `assess_inverse_mass_matrix` (cond ~100 good), and `chain_starts` (one per distinct optimum; `n_reference_chains=1` adds a reference + jitter chain, useful with a single optimum).
3. `run_jax_nuts(..., warmup_only=True)` per chain start (`num_warmup=1000` default: outskirt params need >750 iterations to settle from the reference) → picklable result with `trace`; `compare_chains` on the traces diagnoses drift and disagreement between starts, which do not by themselves establish distinct posterior regions.
4. `run_jax_nuts(..., warmup_result=w)`, extended in chunks with `continue_from=result["continue_from"]` (exact continuation, picklable). Historically, one chain per region was reported separately (a second was used as a stuck-chain check); this did not provide global posterior weights. Fitted-map/BAR and Laplace weight estimates failed by thousands of nats in ~24k dims. Use the active plan's chain counts, starts and evaluation protocol for current experiments.

`slice_moves="auto"` (default): collective slice moves on whenever the model has free spatial params (~2× ESS/h on the slowest regional summaries, +7–18% per iteration; they don't cross regions). Historical budget before the new photometry emulator: one chain saturated the GPU; 69×69 ≈ 2.7 s/iteration with T (~130 leapfrog steps). The new emulator does benefit from batching; use current measurements in `todo/mcmc_investigation_new.md`. Historical background: `todo/history.md`.

### Reparameterizations for HMC (optional)

`Model.build_log_posterior_fn` accepts opt-in reparameterizations that reshape the posterior geometry seen by NUTS (the posterior itself is unchanged; samples are still returned in physical units):

- **GMRF whitening** (`whiten_gmrf`) was retired on 2026-10-16: it made the likelihood-dominated geometry worse. The DCT helpers in `priors/continuity_prior.py` remain.
- **`mass_chol`**: per-pixel block-diagonal stretch `u = L^{-T} w` on the spatial parameter axis. Captures intra-pixel parameter correlations (mass-age-dust degeneracies). Estimate via `estimate_block_diag_inverse_mass_matrix` in `jax_sampling.py` (Hutchinson with structured Rademacher: `E[(Hv)_i v_i^T] = H_ii`, then per-pixel Cholesky). When `mass_chol` is supplied without an explicit IMM, `run_jax_nuts` defaults to identity IMM with step-size-only adaptation.

- **`shared_coupling`** (experimental, requires `mass_chol`): extends the block transform to the free shared params: `u_s = L_S^{-T} w_s`, `u_i = L_i^{-T} w_i - K_i u_s`. `K_i` is the per-pixel change that compensates a shared change at the **photometry level** (damped weighted LS `G_i K_i ≈ h_i`; exact before the PSF ⇒ exact in every image), so shared steps follow the global shared/pixel degeneracy (e.g. mass-to-light). `L_S = chol(S)`, with `S` the Rayleigh-Ritz curvature along `e_s - K e_s` (GN Gram matrix of the residual photometry through PSF+rebin, plus exact prior HVPs, PSD-clipped). Never use `A - B^T D_block^{-1} B`: with block-diagonal `D` it is not a Schur complement (PSF/GMRF couple pixels) and is indefinite by ~the PSF area. Build with `estimate_gn_block_diag_imm_fast(..., shared_coupling=True)` → `info["shared_coupling"]` (diagnostics: `step_gain`, `residual_fraction`, `k_regularized_fraction`). `S ≥ S_true` only within that curvature model — no guarantee on the full geometry; A/B on ESS/s. `run_jax_nuts` stores the full transform in `warmup_result` and reuses/validates it on resume.
  **Measured status (2026-10-06):** the fixed K ≠ 0 photometric coupling was neutral against K = 0 in the AGN host relaxation screen at β ≈ 0.02 and 1. It remains experimental, not the production default. This fixed-reference transform is distinct from the state-dependent compensated moves tested in the history; its API description is not a work order to repeat the completed comparison.
- **`coarse_correction`**: coarse-grid (two-level) correction in front of `mass_chol`, `z = T y`, `T = I + V (S^{-1/2} - I) V^T`, with `V` piecewise constant over `patch x patch` cells (one column per block slot and cell, `coarse_patch_basis`) and `S = V^T A V` the coarse curvature in the `mass_chol` coordinates (`estimate_coarse_correction`, one HVP per coarse unknown, ~1000 for 5 params on 69x69; `curvature="gauss-newton"` (default in `build_tempered_preconditioners`) uses `J^T W J` + PSD-projected prior/Jacobian for builds away from a mode; `S` is regularized: non-positive eigenvalues keep the per-pixel metric, positive ones floored at `1/max_stretch²`, default stretch ≤ 30). Per-pixel blocks miss curvature that adds up over many pixels (PSF-coupled smooth modes, GMRF-held soft modes in faint regions); in the investigated fit `mass_chol` alone left cond >= 3.8e3 and saturated trees, with T cond ~120. Build `mass_chol` and T at the same reference; stored/validated in `warmup_result`.
- **`u_ref`** (or `center_at_init=True` in `run_jax_nuts`): affine recentering of the sampling space on a reference point plus delta-chi2 evaluation of the data term. Pure numerics — see the Precision section. Composition order: `u = u_ref + mass_transform(T(s))`.
- **Reference point**: when the physical MAP puts parameters on prior bounds (common for prior-dominated spatial params), use `run_jax_optimize(..., jacobian=True)` started from the MAP: the optimum of the sampler-coordinate density, interior, with clean geometry. Find the MAP itself with `run_multistart_optimize` (staged, dispersed starts): a single run from the pipeline init can stop in a narrow local optimum. Compare chains from distinct optima/dispersed starts with `diagnostics.compare_chains`; NUTS does not cross between well-separated posterior regions.

The centering shift composes outermost. See `docs/technical/fitting/preconditioning.rst` for the algorithmic discussion.

### Continuity prior widths (`pixel_sigma`)

`ContinuityPrior(pixel_sigma={name: sigma})` penalizes neighbour differences with a width in the parameter's **physical units**: `ln p = -0.5 * Σ ((x_i − x_j) / sigma)²` (0.1 for `logmass` is 0.1 dex). It does not depend on the scalar prior. Multi-component params take one sigma or one per component. `ContinuityPrior.precision(name, layout)` = `1/sigma²` per component is the single source for the density, exact prior draws (`prior_draws._continuity_precision`) and the GN/IMM curvature. At most one spatial prior per parameter (`SpatialPriorSet.validate`, run by `Model`).

Converting the former dimensionless `lambda` (2026-09-26 to 2026-10-21; measured in prior widths `s`, 0.3413·(maxi − mini) for a TopHat): `sigma = s / sqrt(lambda)`. The notebook setup cell was converted this way.

## Conventions

- **Mask convention**: `True` = excluded pixel everywhere (`ObservationSet.mask(name)`, `ImageObservation.mask`, `fit_sersic_2d(mask=)`); `ImageObservation.good` (= `~mask`) selects the pixels the likelihood uses. Until 2026-12-09 `ImageObservation.mask` was stored inverted (Prospector's convention); older pickles are converted on load (`__setstate__`).
- **Flux units**: maggies throughout. `ObservationSet.add_band(flux_unit=...)` converts once (counts and counts/s need the AB `zeropoint`); `ImageObservation` keeps the pre-floor uncertainty (`input_uncertainty()`) so the error floor is applied once.
- **Workdir**: `01_model.h5` … `03_initialization.h5` (+ `restart/`: pickled results, emulator, `time_used.json`), `runs/<run>/` (`nrpt.pkl` checkpoint, `nrpt.records.h5`, `frozen.pkl`, `04_warmup.h5`, `05_fit.h5`, result pickles), `revisions/`, `science.resolved.yaml`, `inference.resolved.yaml`, `execution.resolved.yaml`.
- **PSF**: Provided on observation pixel scale (optionally supersampled). Rescaled to model grid internally by `ImageObservation.__init__`.
- **Resampling**: exact flux-conserving area-overlap matrices (`Wy @ image @ Wx.T`, built in `prepare_obs` from `image_geometry.py`), or a block sum when the ratio is an integer. Model and observation footprints must match unless `allow_partial_overlap=True`.
- **Spectral-model units**: continuum channels are ln L_nu [Lsun/Hz], absolute (mass applied); lines are L [Lsun]. F_nu = L_nu Lsun (1+z)/(4 pi d_L^2); line flux = L Lsun/(4 pi d_L^2). In `jax_scene_model.py` the continuum goes through the normalized photon-counting filter weights and lines through `_line_filter_matrix` (delta functions).

## Testing

```bash
python -m pytest tests/
```

**Environments (user, 2026-12-20).** Locally (the user's Mac), always use the `astro` conda env
(`/Users/saifa/Software/miniforge3/envs/astro/bin/python`, Python 3.13 with pytest and PyYAML), never the system
`python3`; e.g. `.../envs/astro/bin/python -m pytest tests/test_history_tool.py`. It has no JAX, by design: anything
that needs JAX (model, sampling, their tests) runs on the GPU server, where the user runs the pytest commands; local
checks are numpy / astropy / standard-library only.

Tests marked `@pytest.mark.slow` (minutes each, e.g. full SMC runs) are skipped unless `--run-slow` (`tests/conftest.py`); run them only when the code they cover changed.

The suite covers code still under development, including: `test_pipeline.py` (configuration layers and legacy conversion, revisions, stage-3 starts, the five stages end to end on the toy scene (`tests/toy_scene.py`) with resume, extension, rerun from the freeze, a second run and compare_runs), `tests/inference/` (`test_nrpt.py`: the workflow's NRPT runs the same chain as the dev driver, records outside the checkpoint, stop at freeze, extension, execution settings on resume, fixed-beta identity; `test_numpy_parts.py`: records, tau / resolution rule, ladder, pilot rule, SampleSet, no JAX) and `test_slice_moves.py`, `tests/mock_quasar/test_description.py` (the mock's description and manifest match the generator; numpy only), `test_information_gain.py` (prior–posterior KS distances, weights, spatial contrasts and trace flags), `test_history_tool.py` (`scripts/history.py`: search semantics, bounded output, `--check`; standard library only, runs locally), and `test_scene_prediction.py` (`Model.predict_scene` / `ScenePrediction` against the forward model on a toy scene with a real PSF and coarser observed pixels: fine and observed-pixel images, pixel and photutils-aperture sums, masks, totals only, dust-free spectra = a dust2 = 0 prediction, ObservationSet input, the SED plots); `tests/dev/` tests the development modules: `test_replica_exchange.py` (the frozen regional driver, whose ladder construction and respacing the dev NRPT still imports), `test_smc_standalone.py` (standalone waste-free SMC + adaptive HMC: estimators, pretuning, kernel, known-answer runs, fresh-target resume; it also covers the Buchholz pilot rule, step limit, τ estimators and reflections that the dev NRPT imports from `smc_mutation`), `test_step_ceiling.py` / `test_stiffness_review.py` / `test_stiffness_followup.py` (the stiffness remedies; `scripts/stiffness/run_tests.sh`), `test_readiness.py`, `test_collective_basis.py`, `test_native_resampling.py`. Tests of `jax_pt_dev`, NRST, umbrella windows, the six-stage pipeline's engine / hierarchy / stages and the October SMC screens (`jax_smc2`) moved to `scripts/archive/tests/dev/` on 2026-12-20. `test_physical_kernel.py` (the shared physical-coordinate kernel: shear exactness, per-chain metrics, the metric in shear coordinates, a curved-wall known answer; the adaptive shear strength: exact map for any s, the estimator against known slopes, zero strength = the no-shear kernel, known answers with an adaptive strength incl. a spatial nuisance field (slow)). `test_nrpt_physical.py` (NRPT with the shared kernel: DEO swaps, round-trip counting, a linear-Gaussian known answer, exact stop / resume). `test_scalable_metric.py` (the scalable metric against dense references: lifting, matrix-free H0, coloured probing, exact operations, the collective correction vs the dense block replacement, β = 0, the contrast check, the kernel with structured ops, the scene adapter). `tests/test_qsogen_agn.py` (QSOGenAGN against unmodified QSOGen, V1/V2 of todo/qsogen_integration.md; skipped unless `QSOGEN_DIR` points at a QSOGen checkout). Tests of finished or abandoned functionality (spectral modules, FSPS parity, emulator, amplitude map, scene contracts, upstream 1D Prospector, transport, SMC, compensated moves, shared coupling) were removed on 2026-10-09 and live in git history (commit `c7e99de`); restore one with `git show c7e99de:tests/<file>` when that code changes again. Built tables live in `$SPASED_DATA` (default `~/.spased`): `python scripts/build_spased_data.py prospector-alpha --zred <z>`. `sedpy` on PyPI is a different package; install `astro-sedpy`.

## Dependencies

Core (`pip install -e .`): numpy, scipy, astropy, matplotlib, astro-sedpy, photutils, tqdm, jax, blackjax — newest versions by default. Extras: `fsps`, `test`. `conda_install.sh [--gpu cuda12|cuda13] [--fsps]` builds the environment.
