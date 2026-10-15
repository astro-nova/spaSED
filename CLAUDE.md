# spaSED

Spatially-resolved SED fitting: fit all pixels of multi-wavelength galaxy images simultaneously, recovering maps of stellar population properties.

## Current inference development objective

The user wants a **general global sampling pipeline**: one adaptive procedure that
samples the full posterior of a spaSED scene fit across images, models, filter sets
and supported priors, without manually identifying regions, sampling them
separately, or merging them with unknown weights. **`todo/new_plan.md` is the active
work order:** continue its current stage and follow its gates; `todo/history.md`
records everything tried. Investigation documents (`todo/mcmc_investigation_new.md`,
its full archive, and the geometry investigations) and the local-fitting recipe
below provide background, not competing next steps.

State (2026-10-14):
- **Local machinery in place, kept as the baseline:** exact prior draws for the
  reference, the photometry emulator, amplitude-map coordinates, fixed-length HMC
  with per-temperature low-rank metrics, collective slice moves, and the
  execution speedups. No tested change yet gives adequate global mixing.
- **Driver:** non-reversible replica exchange (`jax_pt.py`); both pilots have 0
  tours. Non-reversible simulated tempering (`jax_st.py`, N3) failed its N3b gate
  on the prior temperature path (0 tours in 3 h on the TNG galaxy; NRPT also 0);
  NRST stays a candidate driver for other level families.
- **The two test images fail for different reasons:**
  - **TNG galaxy:** the tempering path's length (Λ ≈ 51), with origin memory
    at β 0.01–0.1. At β = 1, U2 found no hysteresis, and the name-free rule
    below finds no slow direction there.
  - **AGN host:** two galaxy-wide configurations at β = 1.
    - The pilot's metal-poor one, against a metal-rich / high-dust1 one with
      more mass, less dust4 and a brighter core AGN.
    - They fit equally well (V); their weights are unmeasured.
    - The sampler neither enters nor leaves the second one, on a mock without
      misspecification too (A3b), so it is a sampler problem.
    - The direction separating them collapses exactly at the front
      (β ≈ 0.018), so the front and the β = 1 metastability are plausibly one
      first-order-like transition that temperature cannot carry states
      across (A3f).
    - U3 (restrained windows along that direction) showed hysteresis at a
      fixed CV, and a second slow direction: the logmass level with dust1,
      F0's old "uniform logmass shift" stuck mode. So a 1-D CV bias cannot
      convert the configurations.
- **Tested without gain at equal time** (scoped in the plan):
  - extra local moves: shared-parameter slices, compensated maps A/B with or
    without the border, the stand-alone scale move;
  - NRST on the prior path;
  - fixed transport.
- **Name-free slow-direction rule** (`jax_umbrella.quench_direction`): the
  between- vs within-chain eigenvector over dispersed chains at one
  temperature, repeatable with earlier directions excluded. It is the basis of
  the candidate general recipe:
  1. warmup;
  2. quench dispersed warmup states to the target temperature;
  3. find the slow directions;
  4. act along them (frozen);
  5. re-quench.

  No pilot in production.
- **Open lines:**
  - **next:** U4 (`u4_path_pull_cell.py`), review4's two-coordinate
    sufficiency test: windows along the path between the two configurations
    in (quench CV, next direction), a 1-D vs a 2-D restraint arm, and the
    residual start dependence at matched coordinate values. If it passes:
    an N-D umbrella, then a temperature-plus-coordinate ensemble (review4;
    needs exchanges between bias windows). If not: mode-aware tempering /
    ALPS-type mode jumping, or NCMC;
  - **rule (user, 2026-10-14):** learned mode or direction information is
    allowed when the procedure is the same on every image and needs no
    per-image code;
  - the TNG galaxy: the same rule at β 0.01–0.1;
  - a structured variational reference (V2).
- **Adoption:** nothing is adopted for production without the plan's
  matched-wall-time comparisons on both images (E1–E5).

Preserve the plan's HMC/amplitude-map/low-rank-metric baseline, emulator and
scientific priors. Keep the ladder as the global exploration mechanism; changes
to the ladder or reference and an NCMC wrapper follow the scope gates in
`todo/new_plan.md`. Use the same adaptation and evaluation rules on both images.
Known basin labels may be used for diagnostics, but must not determine the
proposal menu or require a catalogue of previously discovered basins.
Freeze adapted settings for production; state-dependent compensation must still
be recomputed at the current state, not frozen at a reference point.

Do not make a cold-chain convergence check a prerequisite for building the global
sampler or require proof that cold NUTS fails before pursuing global exploration.
This does not waive the comparative kernel tests in `todo/new_plan.md` (including
E1–E3 when their stage is reached). Agreement across starts does not establish
unimodality or complete exploration, and disagreement does not establish distinct
posterior modes. Multistart may supply geometry and initial states; it does not
determine how many regions exist or whether global sampling is needed. Resolve
unsupported model/prior components explicitly rather than changing the scientific
prior to suit the sampler.

## What This Project Does

A JAX-based framework originally developed from [Prospector](https://github.com/bd-j/prospector), with its own scene model, modular spectral model, spatial priors, and gradient-based inference. It fits an SED at every pixel on a model grid, then for each photometric band: projects through the filter, convolves with that filter's PSF, and resamples to the observation's pixel scale. This handles multi-resolution data natively (e.g., HST at 0.1"/pix + Spitzer at 0.6"/pix) without degrading any image.

## Architecture

spaSED has its own scene model and modular `SpectralModel`, parameter bookkeeping (`ParameterLayout`, field-shaped parameters), and image noise model (`IndependentGaussian`). It retains Prospector-derived prior distributions and conventions; `SpecModel`, `ProspectorParams`, and `NoiseModel` remain for the legacy 1D models. The scene model does not use these legacy classes, and Prospector itself is not an installation dependency. The 2D forward model and fitting are **JAX-only**:

- **JAX** (`JaxSceneModel` + `SpectralModel`): forward model is `jit`/`grad` compatible; sampling is BlackJAX NUTS via `run_jax_nuts`.

The old numpy 2D backend (`SceneModel` + numpy `SpeculatorBasis`, for emcee/dynesty) was **removed** — it duplicated the forward model, only worked on small grids, and was never used in practice. emcee/dynesty remain available for upstream 1D Prospector models, just not for the 2D scene model.

### Precision (important for NUTS)

The JAX path runs in **float32 by default** (fast on GPU). Three things make float32 NUTS viable; the first two are built in, the third is the default:

1. **True-fp32 matmuls.** On **Ampere+ GPUs only**, JAX silently runs float32 matmuls on TF32 tensor cores (10-bit mantissa, ~1e-3 relative error). For high-SNR pixels that is O(1)·sigma of *prediction noise*, which makes the chi2/NUTS energy stochastic and collapses the step size. The speculator NN and the filter projection now pass `precision=jax.lax.Precision.HIGHEST` explicitly (negligible cost; these matmuls are small). Pre-Ampere GPUs (e.g. V100) were never affected — this fix changes nothing there.
2. **Reference centering** (`u_ref` in `build_log_posterior_fn`, `center_at_init=True` in `run_jax_nuts`/`run_jax_chees`): sampling coordinates become offsets from the reference (so leapfrog positions are O(1) instead of O(|L^T u_map|) ~ 1e3-1e4 where float32 updates quantize), and the data term is computed in delta-chi2 form (each summand O(1) instead of an O(1e4-1e6) total). Posterior unchanged; `result["log_posterior"]` is relative to the reference, with the constant in `result["lnp_offset"]`. `model.theta` must be the reference before sampling (`prepare_sampling` leaves it at the Jacobian-adjusted mode). When resuming from `warmup_result` / `continue_from`, the stored `u_ref` and transforms are reused automatically (the stored reference wins over `model.theta`).
3. The intrinsic float32 floor: predicted fluxes carry ~1e-5 relative rounding (`exp` of the log-spectrum + fp32 accumulation over the wavelength grid), i.e. ~1e-5·SNR per pixel in chi units. With max-pixel SNR ≲ few hundred this contributes ≪1 to the energy error and float32 mixes; for SNR ≳ few thousand the accumulated energy noise approaches O(1). Before reaching for float64, note that SNR ≳ 100 per pixel already exceeds the **speculator emulator's ~1% accuracy** — such data should carry an `error_floor` (~0.01–0.02, see `ImageObservation`) on statistical grounds anyway, which as a side effect caps SNR and keeps float32 comfortably inside budget.

For float64, enable at the top of your script **before importing the model**: `import jax; jax.config.update("jax_enable_x64", True)`. All dtype-sensitive arrays go through `_float_dtype()` (in `jax_scene_model.py`, `jax_speculator_basis.py`, `priors/gmrf_prior.py`, `priors/agn_prior.py`, `jax_sampling.py`, `jax_chees.py`, `diagnostics.py`), which returns float64 when x64 is enabled and float32 otherwise. `spased.spectral` does not use `_float_dtype()`: it builds its arrays at JAX's default float, which follows the same x64 switch (fine at float32; float64 runs of the full model don't fit on the GPU anyway). `run_jax_nuts` reports tree-depth saturation; if it's still high despite centering + `mass_chol`, check the geometry with `assess_inverse_mass_matrix` (Lanczos) and add a `coarse_correction` (below).

### Forward Model Pipeline (per likelihood call)

1. Evaluate the per-pixel `SpectralModel` (`spased/spectral/`): emitters (speculator
   continuum, nebular lines, AGN disk/lines, ...) -> stages (dust, IGM) -> rest-frame
   ln L_nu [Lsun/Hz] continuum + line luminosities [Lsun]
   The fit evaluates the spectral model only on the rest-frame range its filters can see
   (`JaxSceneModel(trim_wavelengths=True)`, default: filter transmission / (1+z) over the
   redshift range, ±10%; with energy balance the blue end stays at the grid start and the red
   end reaches ≥ 5 µm), via `SpectralModel.restrict_wave` (needs `SSPStars` as the grid owner;
   components that integrate over the full grid refuse, and the full grid is kept). Displayed
   spectra and SED extraction keep the full grid. `SSPStars(wave_range=...)` trims explicitly.
2. For each filter/observation:
   a. Project continuum (F_nu weights) and lines (delta functions) through the filter → model flux image
   b. Convolve with PSF on the fine model grid (exact linear convolution on fast FFT lengths;
      PSF spectra precomputed in `prepare_obs`; bands with equal PSF shapes batched)
   c. Resample to observation pixel scale (exact flux-conserving area overlap)
3. Compare to observed images via chi-squared likelihood

`JaxSceneModel` takes a `SpectralModel` as `sps` (shared/spatial configs unchanged; see
`SpectralModel.scene_configs`); a legacy `JaxSpeculatorBasis` still works through the original
emulator-only path (no lines, wavelength-subset evaluation at fixed z). Recommended for the stock networks: `SpeculatorContinuum(dir, intrinsic=True)` +
`NebularLines`, `DustAttenuation`, `DustEmission`, `AGNTorus` (emulator for dust-free stars only). See `MODULAR_SPECTRAL_MODEL.md` for the component system,
the parameter/quantity registry and the verified unit conventions.

### Key Modules

The package is `spased/` at the repository root, imported as `spased` (originally forked from Prospector and renamed from `prospect` so the two can coexist).

```
spased/
  models/
    jax_scene_model.py      # JaxSceneModel (JAX forward model, jit/grad; build_log_posterior_fn;
                            # its .parametric: the same functions with the preconditioner arrays
                            # (mass_chol, coarse, shared coupling, u_ref, amplitude-map beta) as P)
    parameter_layout.py     # ParameterLayout: field-shaped params, flat theta contract, prior bounds/scales, block indices
    pixel_grid.py           # PixelGrid (model spatial grid definition)
    initialization.py       # Sersic fitting and logmass initialization from images
    amplitude_map.py        # flux-level sampling coordinate for amplitude parameters (declared by
                            # components via Parameter.amplitude): y = v + a, a = flux in noise units
                            # (log-like below the noise, linear above); triangular, exact Jacobian;
                            # build_amplitude_map -> build_log_posterior_fn(amplitude_map=...)
    photometry_emulator.py  # per-run photometry emulator: sum of terms, exact amplitude x table
                            # (stellar mass per SSP age/bin from the exact SFH, young-window SFRs,
                            # absolute AGN amplitudes); terms with many galaxy-wide (shared)
                            # parameters are conditional: a table over the per-pixel axes,
                            # recomputed from the exact model at the current shared values;
                            # build/validate/emulator_log_weights;
                            # model.emulator = emu replaces the SED step in the forward model
    parameters.py           # ProspectorParams (1D models only; the scene model uses ParameterLayout)
    sedmodel.py             # SpecModel (original 1D model)
  priors/                   # own package (old spased.models.{priors,priors_beta,jax_priors,spatial_priors} are shims)
    distributions.py        # 1D prior distributions (TopHat, Normal, ClippedNormal, LogUniform, StudentT, ...)
    parameter_prior.py      # JAX densities of the 1D distributions (build_log_prior; allow-list)
    scales.py               # prior_half_width: the prior scale for GMRF lambda and MAP coordinates
    beta.py, prior_data/    # Prospector-beta population priors (import explicitly; needs astropy)
    base.py                 # SpatialPrior (interface: log_prior(params, layout), params = field-shaped maps), SpatialPriorSet
    gmrf_prior.py           # GMRFPrior, gmrf_prior_scale, lambda_from_pixel_sigma, GMRF whitening helpers
    agn_prior.py            # RadialAGNPrior (centre fixed or shared agn_yc/agn_xc), agn_center_config
                            # new spatial priors: <name>_prior.py subclassing SpatialPrior, exported in priors/__init__
  observation/
    image_observation.py    # ImageObservation (2D image data, one per filter)
    observation.py          # Base Observation, Photometry, Spectrum, Lines (1D)
  spectral/                 # modular per-pixel spectral model (xp-generic; used with JAX in the scene model)
    base.py                 # SpectralModel, Emitter/Stage/Derived, quantity resolution, ties, param_ties, scene_configs
    speculator.py           # SpeculatorContinuum (stock networks; intrinsic mode + young split; max_resolution)
    ssp.py                  # SSPStars: exact FSPS stars from $SPASED_DATA tables (bins or SSP basis) + chosen SFH
    presets.py              # named configurations, e.g. prospector_alpha(zred, backend="fsps_bins"|"speculator")
    data.py                 # $SPASED_DATA registry (default ~/.spased): save/load/validate tables with meta pins
    builders/               # offline table builders: fsps.py (SSP grid, FastStepBasis-exact bin basis, nebular), agn.py (FeII, SKIRTOR)
    young.py                # YoungStars (<10 Myr stars per unit SFR, FSPS table)
    nebular.py              # NebularLines / NebularContinuum (tied to sfr_young, logzsol)
    dust_emission.py        # DustEmission (DL07), ModifiedBlackbody, Casey12, TwoComponentDust (MAGPHYS-like), NDTemplateDust; energy balance
    agn.py                  # AGNDisk (Temple+21, Wang+24, broken power law), AGNLines (Richardson+14), AGNBroadLines (VdB01),
                            # AGNBalmerContinuum, AGNFeII, AGNTorus (Nenkova+08; fagn/absolute/disk), AGNTorusTable (SKIRTOR)
    attenuation.py          # DustAttenuation (kc13, calzetti, salim18, noll09, ccm89, f99, g03_*; f_unobscured screens),
                            # provides L_absorbed (+ _birth/_diffuse/_agn split), tau_diffuse
    sfh.py                  # continuity helpers; SFH families for SSPStars: ContinuityBins, DirichletBins,
                            # Exponential/DelayedTau/Constant/Burst/DoublePowerLaw/LogNormal SFH
    igm.py, cosmology.py
    build_tables.py         # builds all data tables from $SPS_HOME (needs python-fsps)
    data/                   # shipped .npz tables (nebular, young stars, DL07, torus)
  sources/
    jax_speculator_basis.py # JaxSpeculatorBasis (legacy emulator-only source, JAX)
    galaxy_basis.py         # FSPS-based sources (original 1D)
    fsps_components.py      # FSPS age-bin / legacy component spectra for component_sed
  likelihood/
    likelihood.py           # compute_lnlike, compute_chi (thin wrappers on noise model)
    noise_model.py          # NoiseModel, NoiseModelCov, NoiseModelKDE (1D)
    image_noise.py          # IndependentGaussian (the scene likelihood's image noise model), image_noise(obs)
  fitting/
    fitting.py              # lnprobfn, fit_model (dispatch; jax_hmc -> run_jax_nuts)
    jax_sampling.py         # MAP (run_jax_optimize, run_multistart_optimize), prepare_sampling,
                            # IMM estimators (diag/block/GN), coarse correction, assess, run_jax_nuts
    jax_chees.py            # ChEES adaptive HMC -- experimental, never worked reliably; not maintained
    jax_smc.py              # adaptive tempered SMC (experimental benchmark): tempered_smc, sample_joint_prior,
                            # make_region_classifier, run_tempered_smc (same coordinates as NUTS)
    jax_transport.py        # ridge-transport moves (experimental): find_degeneracies (per-pixel Fisher
                            # soft directions + branch catalog), build_ridges, make_transport_moves;
                            # run_jax_nuts(transport_moves=..., beta=...); region_occupancy, heat_capacity
    jax_batched.py          # run_batched_nuts: B chains in lockstep (vmapped NUTS), per-chain beta and
                            # step size, shared transforms, slice moves; compare_starts (R-hat per beta)
    jax_pt.py               # adaptive non-reversible replica exchange (development candidate for the
                            # global sampler): replica_exchange (generic core: first ladder from
                            # reweighted reference draws, whole-call time budget, exact stop/resume in
                            # warmup and production, per-sweep records incl. local vs swap movement,
                            # independence proposals, timing split; the local kernels return V and
                            # the summaries at their end state (slice moves carry their density;
                            # emulator tables once per slice sweep); local_kernel "nuts", "hmc" or
                            # "mams" (length from settled NUTS sweeps, or hmc_length="adapt":
                            # from the length jitter, no NUTS); metric="diag"|
                            # "lowrank": per-slot draw+gradient metric adaptation (_fit_metric)
                            # as a linear map outside the kernels; keep_warmup_states;
                            # shared_kernel: one compiled kernel per kind for all bands, equal
                            # batches of consecutive temperatures across bands, each replica
                            # selecting its band's arrays (log_posterior.parametric);
                            # transport=family: transport-assisted swaps mixed with plain
                            # ones (exact; recorded per pair);
                            # exchange=False + fixed_temperature_start: fixed-beta
                            # chains from stored states, in the run's adaptation or
                            # re-adapted without swaps (local relaxation diagnostic);
                            # extra_move: an exact extra per-sweep move after the local
                            # kernels, e.g. compensated moves; run_replica_exchange(
                            # shared_slices=True): slice moves along every free shared
                            # parameter (full V per trial; A3b's +S); bias=: per-slot restraints
                            # on summary-matrix CVs (column indices or summary weights,
                            # "cv_weights") in fixed-beta runs (umbrella windows,
                            # per-lane arrays, one kernel for all windows, V unbiased);
                            # DRIVER_REVISION in result settings), run_replica_exchange
                            # (scene: reference q = exact prior or prior minus unsampleable spatial
                            # priors, or experimentally a diagonal Gaussian in a band's sampler
                            # coordinates, reference={"gaussian_u": (mu, var)}, the V0c pilot; reestimate= experimental per-band preconditioner re-estimation;
                            # keeps target + compiled kernels for later calls in the session,
                            # clear_kernel_cache() after editing model code),
                            # build_tempered_preconditioners (Gauss-Newton curvature, amplitude map;
                            # shared_coupling="photometric": K != 0 per temperature, experimental),
                            # reestimate_preconditioners, pt_report, project_pt_cost, compare_pt_runs,
                            # pt_emulator_check
    jax_st.py               # non-reversible simulated tempering (N3, experimental; design
                            # todo/n3_nrst_design.md): st_start_from_pt (NRPT result -> level
                            # subset at edge rejection 0.5, BAR weights, per-level settings
                            # inherited, dispersed chains), simulated_tempering (M chains,
                            # lifted level walk, per-chain leapfrog counts, sorted batches;
                            # weights by BAR rounds over visited states, ESS-weighted per
                            # chain cluster (or occupancy SA),
                            # frozen validation via directional acceptance over tested edges,
                            # production frozen; regeneration at (0, -1)),
                            # run_simulated_tempering, ratio_ess, compare_tempering, st_report
    jax_umbrella.py         # restrained windows along one CV (U0, plan Phase 3c; NumPy):
                            # origin labels, front_slot, select_cv (origin difference;
                            # tau_int where groups are degenerate), quench_direction (name-free
                            # CV: between- vs within-chain eigenvector over dispersed chains,
                            # A3f; strata= removes window means, exclude= gives the next
                            # direction; ratio_along held out, cv_support), window_centers/starts,
                            # umbrella_start, MBAR + overlap, window_check/adjust_kappa,
                            # umbrella_analysis (start/half profiles, within-window
                            # agreement, regions, verdict); evaluation evidence only
    jax_compensated.py      # compensated collective moves (experimental F2 prototype, todo/new_plan.md
                            # map B draft 3): feature-preserving map (per-pixel Newton solve on damped
                            # features P log f + Lambda c, stability screen of the settings; separate
                            # builds with/without the border (no shared tangents without it; emulator
                            # tables once per solve), single-loop window schedule, optional
                            # bordered shared followers, start-minus-end log|det M| weights, link-wise
                            # reverse check), explicit map A and frozen arms, settings from the
                            # data-vs-prior eigenproblems (setup_feature_moves), numerical error
                            # contract (solver_logdet_pixel/_dense: autodiff through the actual
                            # solver), orbit_window_step (random-offset window rule); not used by
                            # the samplers except through jax_pt's extra_move hook
    jax_pt_transport.py     # transport swaps for replica exchange (experimental, stage 1 affine):
                            # temperature-indexed affine family in one band's coordinates
                            # (identity = plain swap), fitted from kept warmup states (fit /
                            # select / test time blocks; gradient control-variate means, shared
                            # low-rank basis, smoothed over slots, shrunk toward the identity):
                            # fit_pt_transport, fit_scene_pt_transport, evaluate_pt_transport
                            # (stage 1, negative on the AGN host); curvature prototype:
                            # build_scene_curvature_transport (per-pixel GN/prior curvature
                            # blocks, centres and scales from one surrogate),
                            # select_transport_strength (regional strengths, held-out sweeps)
```

### Parameter System

Parameters split into **shared** (global, e.g., redshift) and **spatial** (per-pixel, e.g., logmass, dust). `JaxSceneModel.layout` (a `ParameterLayout`) stores each in its **field shape**: shared `(N,)`, spatial `(n_y, n_x)`, or `(n_y, n_x, N)` with `N` components per pixel. `model.params` holds the current values in those shapes; `get_pixel_map` returns a copy. Priors are **not tiled**: a scalar or per-component prior broadcasts over the field, and a spatially varying prior may give its parameters as `(n_y, n_x[, N])` grids. Spatial priors receive the same field-shaped dict (`log_prior(params, layout)`).

Flattening is confined to the numerical boundary, the free-parameter vector `theta` (`layout.pack`/`unpack`, `theta_index`). Its order is a storage contract: free params in declaration order, shared first, each a contiguous block holding its field in C order (pixel-major, row-major grid, components last). This is identical to the old `ProspectorParams`-tiled order, so saved samples, `mass_chol` blocks and `warmup_result`s stay valid; `tests/test_parameter_layout.py` checks it against `ProspectorParams`. Don't flatten a dict of fields with `jax.flatten_util.ravel_pytree` (it sorts keys). Prior bounds, prior scales and the JAX log prior come only from the layout (`bounds`, `prior_scales`, `build_log_prior`). Fixed params enter the forward model at their configured `init`.

**`logmass` vs `mass`**: The model accepts `logmass` (log10 Msun) as a spatial parameter. When present, the forward model uses it directly (`logmass * ln10` instead of `log(10**logmass)`), producing exact gradients and equalizing parameter scales. Use `initialize_logmass_from_image()` to set spatially varying initial values from a reference-band Sersic fit.

For a 10x10 grid, typical ndim ~900. JAX+NUTS is recommended for grids >= 10x10.

### Existing local fitting pipeline (available implementation)

This describes the available local-sampling API and its historical regional
workflow. Separate regional inference is not the deliverable or a fallback for
the active global-sampler task; follow `todo/new_plan.md`. These calls remain useful
for initialization and local diagnostics (EXAMPLES.md section 2,
docs/guide/fitting/):

1. `run_multistart_optimize` — staged (logmass first) L-BFGS from the current theta + 9 dispersed galaxy-wide starts (`n_starts=10`), `tol=1e-4`, `n_recenter=1`, `maxiter=5000` (tested: within 2 lnP of tol=1e-6 at ~half the time; tol=1e-4 without recentering stopped ~350 lnP short; tol=1e-3 stopped after 30–100 iterations next to the starts, so all 10 looked distinct); groups optima by regional means (`region_tol=0.2` prior scales), then merges optima whose straight connecting path dips < `barrier_tol=50` (flat ridges such as delayed-τ tage–tau, where runs stop at different points) and prints how many distinct optima (candidate regions) it found with their regional means (`success=False` is common in float32 at a usable optimum).
2. `prepare_sampling(obs, model, sps, map_result)` — Jacobian-adjusted reference from the best optimum (left in `model.theta`), `mass_chol` + `coarse_correction` there, `assess_inverse_mass_matrix` (cond ~100 good), and `chain_starts` (one per distinct optimum; `n_reference_chains=1` adds a reference + jitter chain, useful with a single optimum).
3. `run_jax_nuts(..., warmup_only=True)` per chain start (`num_warmup=1000` default: outskirt params need >750 iterations to settle from the reference) → picklable result with `trace`; `compare_chains` on the traces diagnoses drift and disagreement between starts, which do not by themselves establish distinct posterior regions.
4. `run_jax_nuts(..., warmup_result=w)`, extended in chunks with `continue_from=result["continue_from"]` (exact continuation, picklable). Historically, one chain per region was reported separately (a second was used as a stuck-chain check); this did not provide global posterior weights. Fitted-map/BAR and Laplace weight estimates failed by thousands of nats in ~24k dims. Use the active plan's chain counts, starts and evaluation protocol for current experiments.

`slice_moves="auto"` (default): collective slice moves on whenever the model has free spatial params (~2× ESS/h on the slowest regional summaries, +7–18% per iteration; they don't cross regions). Historical budget before the new photometry emulator: one chain saturated the GPU; 69×69 ≈ 2.7 s/iteration with T (~130 leapfrog steps). The new emulator does benefit from batching; use current measurements in `todo/mcmc_investigation_new.md`. Historical background: `todo/history.md`.

### Reparameterizations for HMC (optional)

`JaxSceneModel.build_log_posterior_fn` accepts opt-in reparameterizations that reshape the posterior geometry seen by NUTS (the posterior itself is unchanged; samples are still returned in physical units):

- **`whiten_gmrf={name: lam, ...}`**: 2D-DCT-based non-centered reparameterization for spatial parameters with a GMRF prior. Diagonalizes the Neumann Laplacian of the GMRF, absorbing the prior's spatial correlation structure into a change of variables. Supports `n_per_pixel >= 1` (multi-component params like `logsfr_ratios` are whitened per component, broadcasting the DCT over the component axis). Decorrelation is exact for unbounded bijections; for bounded bijections it's approximate (warning emitted; change of variables remains exact, posterior unbiased). Helpers: `gmrf_dct_eigenvalues`, `gmrf_whiten_inverse`, `gmrf_whiten_forward` in `priors/gmrf_prior.py`.
- **`mass_chol`**: per-pixel block-diagonal stretch `u = L^{-T} w` on the spatial parameter axis. Captures intra-pixel parameter correlations (mass-age-dust degeneracies). Estimate via `estimate_block_diag_inverse_mass_matrix` in `jax_sampling.py` (Hutchinson with structured Rademacher: `E[(Hv)_i v_i^T] = H_ii`, then per-pixel Cholesky). When `mass_chol` is supplied without an explicit IMM, `run_jax_nuts` defaults to identity IMM with step-size-only adaptation.

- **`shared_coupling`** (experimental, requires `mass_chol`, not with `whiten_gmrf`): extends the block transform to the free shared params: `u_s = L_S^{-T} w_s`, `u_i = L_i^{-T} w_i - K_i u_s`. `K_i` is the per-pixel change that compensates a shared change at the **photometry level** (damped weighted LS `G_i K_i ≈ h_i`; exact before the PSF ⇒ exact in every image), so shared steps follow the global shared/pixel degeneracy (e.g. mass-to-light). `L_S = chol(S)`, with `S` the Rayleigh-Ritz curvature along `e_s - K e_s` (GN Gram matrix of the residual photometry through PSF+rebin, plus exact prior HVPs, PSD-clipped). Never use `A - B^T D_block^{-1} B`: with block-diagonal `D` it is not a Schur complement (PSF/GMRF couple pixels) and is indefinite by ~the PSF area. Build with `estimate_gn_block_diag_imm_fast(..., shared_coupling=True)` → `info["shared_coupling"]` (diagnostics: `step_gain`, `residual_fraction`, `k_regularized_fraction`). `S ≥ S_true` only within that curvature model — no guarantee on the full geometry; A/B on ESS/s. `run_jax_nuts` stores the full transform in `warmup_result` and reuses/validates it on resume.
  **Measured status (2026-10-06):** the fixed K ≠ 0 photometric coupling was neutral against K = 0 in the AGN host relaxation screen at β ≈ 0.02 and 1. It remains experimental, not the production default. This fixed-reference transform is distinct from the state-dependent compensated moves proposed in `todo/new_plan.md`; its API description is not a work order to repeat the completed comparison.
- **`coarse_correction`**: coarse-grid (two-level) correction in front of `mass_chol`, `z = T y`, `T = I + V (S^{-1/2} - I) V^T`, with `V` piecewise constant over `patch x patch` cells (one column per block slot and cell, `coarse_patch_basis`) and `S = V^T A V` the coarse curvature in the `mass_chol` coordinates (`estimate_coarse_correction`, one HVP per coarse unknown, ~1000 for 5 params on 69x69; `curvature="gauss-newton"` (default in `build_tempered_preconditioners`) uses `J^T W J` + PSD-projected prior/Jacobian for builds away from a mode; `S` is regularized: non-positive eigenvalues keep the per-pixel metric, positive ones floored at `1/max_stretch²`, default stretch ≤ 30). Per-pixel blocks miss curvature that adds up over many pixels (PSF-coupled smooth modes, GMRF-held soft modes in faint regions); in the investigated fit `mass_chol` alone left cond >= 3.8e3 and saturated trees, with T cond ~120. Build `mass_chol` and T at the same reference; stored/validated in `warmup_result`.
- **`u_ref`** (or `center_at_init=True` in `run_jax_nuts`): affine recentering of the sampling space on a reference point plus delta-chi2 evaluation of the data term. Pure numerics — see the Precision section. Composition order: `u = u_ref + whiten(mass_transform(T(s)))`.
- **Reference point**: when the physical MAP puts parameters on prior bounds (common for prior-dominated spatial params), use `run_jax_optimize(..., jacobian=True)` started from the MAP: the optimum of the sampler-coordinate density, interior, with clean geometry. Find the MAP itself with `run_multistart_optimize` (staged, dispersed starts): a single run from the pipeline init can stop in a narrow local optimum. Compare chains from distinct optima/dispersed starts with `diagnostics.compare_chains`; NUTS does not cross between well-separated posterior regions.

The whitening and block transforms act on perpendicular axes of the spatial-param array (spatial vs parameter) and may be combined; they commute only if the per-pixel blocks are identical, so the code applies the block stretch first, then the whitening. The centering shift composes outermost with either. See `docs/technical/fitting/preconditioning.rst` for the algorithmic discussion.

### GMRF smoothing strength (`lambda`)

`GMRFPrior` penalizes neighbour differences **in units of each parameter's prior scale** `s`: `ln p = -0.5 * lambda * Σ ((x_i − x_j) / s)²`, with `s = gmrf_prior_scale(prior)` the half-width of the prior's central 68% interval, `(ppf(0.841) − ppf(0.159)) / 2` (σ for a Normal, 0.34·(maxi − mini) for a TopHat, finite for StudentT). So `lambda` is **dimensionless** and means the same for every parameter: each penalty term has width `s / sqrt(lambda)`; the RMS neighbour step under the prior alone is ≈ `s / sqrt(2 lambda)` in the interior (each pixel has four neighbours). Multi-component params use one `lambda` and a per-component `s`. Every pixel must share the same prior. `s` comes from the parameter's prior in the model's `ParameterLayout`.

- `lambda = 100` → steps of ≲ 0.1 prior widths; `lambda ≈ 1` → essentially **no** smoothing.
- For a step in the parameter's own units use `lambda_from_pixel_sigma(sigma, prior)` = `(s / sigma)²`; e.g. `logmass` with `TopHat(4, 12)` (s = 2.73 dex) and 0.1 dex steps → `lambda ≈ 750`.
- `GMRFPrior.precision(name, layout)` gives the physical-units precision `lambda / s²` per component; the whitening and the GN/IMM curvature use it internally.

This replaced the old physical-units `lambda` (2026-09-26): a value from an older script corresponds to `lambda_old * s²` now. When `whiten_gmrf` is used, its `lam` per parameter **must match** the `GMRFPrior` smoothing for that parameter (the same dimensionless value; it is converted with the same `s`).

## Conventions

- **Mask convention in `ImageObservation`**: User passes `True` = bad pixel. Stored internally as inverted (`True` = good) for consistency with the rest of Prospector (`obs.mask` selects the good pixels).
- **Flux units**: maggies throughout. `ImageObservation` accepts an optional `zeropoint` to convert from counts.
- **PSF**: Provided on observation pixel scale (optionally supersampled). Rescaled to model grid internally by `ImageObservation.__init__`.
- **Resampling**: exact flux-conserving area-overlap matrices (`Wy @ image @ Wx.T`, built in `prepare_obs` from `image_geometry.py`), or a block sum when the ratio is an integer. Model and observation footprints must match unless `allow_partial_overlap=True`.
- **Speculator input**: Parameters are transformed from Prospector conventions to speculator's native space (`PROSPECTOR_ALPHA_INPUTS` in `spectral/speculator.py`, legacy `DEFAULT_PARAM_MAP` in `jax_speculator_basis.py`). Verified against python-fsps: logzsol, logsfr_ratios, gas_logz in **log10**; sqrt(dust2); ln fagn, ln agn_tau.
- **Speculator output**: ln(F_nu / maggies) of 1 Msun formed at 10 pc = ln L_nu[Lsun/Hz] + 29.8117 (`LN_MAGGIES_10PC_OFFSET`). Not L_lambda. No emission lines (add `NebularLines`).
- **Spectral-model units**: continuum channels are ln L_nu [Lsun/Hz], absolute (mass applied); lines are L [Lsun]. F_nu = L_nu Lsun (1+z)/(4 pi d_L^2); line flux = L Lsun/(4 pi d_L^2). In `jax_scene_model.py` the continuum goes through the normalized photon-counting filter weights and lines through `_line_filter_matrix` (delta functions).

## Testing

```bash
python -m pytest tests/
```

The suite covers only the sampler code still under development: `test_replica_exchange.py` (NRPT driver, production configuration: HMC + low-rank metric + slice moves; toy targets with known answers, exact stop/resume, scene smoke tests), `test_simulated_tempering.py` (NRST), `test_umbrella.py` (bias hook, MBAR, umbrella analysis) and `test_slice_moves.py`. Tests of finished or abandoned functionality (spectral modules, FSPS parity, emulator, amplitude map, scene contracts, upstream 1D Prospector, transport, SMC, compensated moves, shared coupling) were removed on 2026-10-09 and live in git history (commit `c7e99de`); restore one with `git show c7e99de:tests/<file>` when that code changes again. Built tables live in `$SPASED_DATA` (default `~/.spased`): `python scripts/build_spased_data.py prospector-alpha --zred <z>`. `sedpy` on PyPI is a different package; install `astro-sedpy`.

## Dependencies

Core (`pip install -e .`): numpy, scipy, astropy, matplotlib, astro-sedpy, tqdm, jax, blackjax — newest versions by default. Extras: `fsps`, `test`, `legacy` (emcee/dynesty/h5py), `speculator` (training only: TF 2.13.1 + TFP 0.21.0 pin Python 3.10, numpy 1.24.3, jax 0.4.30, blackjax 1.2.5 — a tested set). Fitting never needs TensorFlow or the speculator package. `conda_install.sh [--speculator] [--gpu cuda12|cuda13] [--fsps]` builds either environment.
