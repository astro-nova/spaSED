.. :changelog:

Unreleased (six-stage pipeline rework, 2026-10-21)
++++++++++++++++++++++++++++++++++++++++++++++++++
Implements ``todo/pipeline_rework.md``. Not run on a GPU yet.

- **Departures from Prospector (2026-12-09), breaking.** Compatibility with
  Prospector is no longer a goal; no aliases or re-exports.

  - **Speculator removed:** ``SpeculatorContinuum``, the legacy
    ``JaxSpeculatorBasis`` and its scene-model path, ``as_spectral_model``,
    ``YoungStars`` (and its shipped table and builder), ``ContinuitySFH`` /
    ``continuity_sfr_young``, the preset's ``backend``/``speculator_dir``
    arguments (``prospector_alpha`` is the FSPS bin basis), the ``speculator``
    extra and ``conda_install.sh --speculator``. Stars come from ``SSPStars``.
    ``LN_MAGGIES_10PC_OFFSET`` moved to ``spased.sources.constants``.
    ``_unpack_scene_params`` returns only the parameter dict.
  - **Cosmology** moved to ``spased.utils.cosmology``: ``COSMOLOGY``
    (astropy's WMAP9) is the one definition; ``luminosity_distance_mpc`` and
    ``age_of_universe_yr`` (numpy/JAX, for a traced redshift) read H0 and Om0
    from it. The scene model's own copy of the distance is gone.
  - **Masks:** ``ImageObservation.mask`` is stored as given, ``True`` =
    excluded (it was inverted); ``ImageObservation.good`` is ``~mask``.
    Observations pickled earlier are converted on load. ``fit_sersic_2d(mask=)``
    also takes ``True`` = excluded. Fingerprints of observations are unchanged.
  - **Solar luminosity:** ``constants.lsun`` is FSPS's 3.839e33 erg/s (the unit
    of the FSPS-built tables), not Prospector's 3.846e33. **Predicted fluxes
    are 0.18% fainter** (``LN_MAGGIES_10PC_OFFSET`` 29.8117 → 29.8099; lines
    likewise): do not resume a run started before this change.
  - **Exact cosmology:** ``luminosity_distance_mpc`` and ``age_of_universe_yr``
    now include radiation (photons and massless neutrinos) and agree with
    astropy's WMAP9 to < 3e-7 at z ≤ 20 (201 Simpson points); before, matter
    + Λ only (age 0.1% high at z = 1.2, 0.3% at z = 6). The Prospector-α age
    bins at a given ``zred`` move with the age, so **bin-basis tables built
    for zred-derived bins must be rebuilt** (``build_spased_data.py bins
    --zred z``; built automatically where FSPS is installed). ``tage`` prior
    bounds computed from ``age_of_universe_yr`` shift accordingly.
  - **Exact speed of light:** ``lightspeed`` = 2.99792458e18 Å/s and ``ckms``
    (Prospector rounded to 2.998); the table builders use the same constants.
  - ``ImageObservation`` no longer supports dictionary-style access
    (``obs["flux"]``, ``obs.get``); ``spased/models/transforms.py`` (an unused
    copy of Prospector's transforms) and the stale root ``diagnostics.py`` are
    removed.

- **SEDs of pixels and apertures (2026-12-07), breaking:** ``Model.predict_scene(theta,
  obs_set, component_breakdown=True, include_dustfree=False)`` runs the forward model
  once (full spectral model, no emulator) and returns a ``ScenePrediction``
  (per-pixel spectra per emitter, fine-grid and observed-pixel band images);
  ``pred.pixel_sed((iy, ix))`` and ``pred.aperture_sed(aperture)`` (any photutils
  pixel aperture in model-grid pixels) sum them. ``Model.pixel_sed``,
  ``aperture_sed`` and ``component_sed``, the FSPS decomposition and age ranges
  (``spased.sources.fsps_components``, ``galaxy_basis``) and
  ``circular_aperture_weights`` are removed. ``plot_scene_sed`` → ``plot_sed``,
  ``plot_scene_components`` → ``plot_sed_breakdown`` (µm, µJy, bandpass strip on
  top, default range the filters ±10%, residuals only with observed photometry).
  Public functions taking observations accept the ``ObservationSet``. photutils
  is a dependency.

- **Breaking renames, no aliases:** ``JaxSceneModel`` → ``Model``,
  ``SpectralModel`` → ``ModelComponents``, ``GMRFPrior`` → ``ContinuityPrior``,
  ``RadialAGNPrior`` → ``RadialDecayPrior``, ``is_spectral_model`` →
  ``is_model_components``, ``agn_center_config`` → ``radial_center_config``;
  modules ``priors/gmrf_prior.py`` → ``continuity_prior.py``,
  ``priors/agn_prior.py`` → ``radial_prior.py``. The shims
  ``spased.models.{priors, priors_beta, jax_priors, spatial_priors}`` are
  removed; pickles holding the old classes must be regenerated.
- **Model:** ``Model(components, params, grid, spatial_priors=..., emulator=...)``;
  ``Model.from_configs(shared, spatial, grid, components=...)`` for prepared
  configs. At most one spatial prior per parameter (validated).
- **ContinuityPrior(pixel_sigma=...)**: widths in each parameter's physical
  units; ``lambda_from_pixel_sigma`` and ``gmrf_prior_scale`` removed. A former
  λ converts as σ = s/√λ. Density, exact prior draws and curvature share
  ``precision = 1/σ²``. ``RadialDecayPrior`` requires ``param_names`` and an
  explicit ``off_values`` entry for each.
- **Pipeline:** ``run_scene_pipeline`` / ``PIPELINE_SETTINGS`` replaced by six
  stage calls exported from ``spased.fitting`` (``prepare_model``,
  ``fit_integrated``, ``initialize_model``, ``warmup``, ``explore``,
  ``sample``) returning ``Result`` subclasses with reports; ``BasicConfig`` /
  ``SamplingConfig`` / ``PipelineConfig``; every numerical default in
  ``spased/config/sampling.default.yaml`` (``PRODUCTION_SETTINGS`` reads it).
- **ObservationSet** for native bands with explicit flux units; the image
  error floor is applied once (``ImageObservation.input_uncertainty``).
- **Storage:** every completed sweep of every temperature appended to the
  stage HDF5 files (``SampleStore``; ``replica_exchange(sweep_store=...)``),
  duplicate-free resume, disk-space pause.
- **Integrated fit:** dynesty with each parameter's own prior; original
  weighted samples kept; explicit emulator compatibility decision (no broad
  fallback); rectangular footprints; best-fit initialization from the
  highest-likelihood sample; validated lifting; amplitude-refinement outcomes.
- Content-based kernel-cache keys (``spased.utils.fingerprint``); weighted
  SED bands (``plot_sed(weights=...)``); ``spased.utils.stats``.
- New dependencies: dynesty, h5py, pyyaml.

Unreleased (NUTS geometry and pipeline tools, 2026-10-01)
+++++++++++++++++++++++++++++++++++++++++++++++++++++++++
From the NUTS geometry investigation (``todo/history.md``, full record in ``todo/archive/``).

- New ``spased.spectral.builders.ssp_grid.save_ssp_grid``: writes an SSP
  table (``fsps_ssp_grid`` schema) from another library's arrays (e.g. BC03,
  Chabrier) for ``SSPStars(table=..., basis="ssp")``; drops age-0 SSPs,
  converts L_λ to L_ν, computes ``lbol``/``log_qh``. The ``SSPStars`` guide
  has a new "SSP settings" section (table contents, how a table is chosen,
  what each setting changes, BC03 example).

- **New default fitting pipeline** (README, EXAMPLES.md section 2, tutorial):
  ``run_multistart_optimize`` → ``prepare_sampling`` → ``run_jax_nuts(...,
  warmup_only=True)`` per chain start → ``compare_chains`` on the warmup
  traces → ``run_jax_nuts(..., warmup_result=...)`` and ``continue_from=``
  for one chain per posterior region.
- **Shorter output by default.** ``verbose`` now has levels (helper
  ``spased.utils.verbosity``): 1 / ``True`` (default) prints progress bars
  and short summaries, 2 / ``"debug"`` the previous full diagnostics, 0 /
  ``False`` nothing. ``initialize_logmass_from_image`` (new ``verbose``
  argument): Sersic parameters, apparent magnitude, total and per-pixel log
  mass. ``run_multistart_optimize``: a progress bar over the starts, then the
  distinct optima with ΔlnP, start counts and the regional means that differ
  most. ``prepare_sampling``: one line per stage (reference lnP; warnings for
  jittered blocks or negative curvature; condition number, expected
  trajectory length and the ``max_tree_depth`` it needs). ``run_jax_nuts``:
  progress bars plus a one- or two-line summary after warmup and after
  sampling. Sub-steps called from these functions print only at level 2.
- ``JaxSceneModel(..., verbose=...)`` / ``model.verbose`` now sets the
  default level of every fitting function the model is passed to: their
  ``verbose`` defaults to None, meaning ``model.verbose``; an explicit
  argument overrides it.
- New ``prepare_sampling(observations, model, sps, map_result)``: the
  Jacobian-adjusted reference from the best optimum, ``mass_chol`` and the
  coarse correction there, ``assess_inverse_mass_matrix``, and the list of
  chain starts (one per distinct optimum, optional reference chains).
- ``run_jax_nuts``: **default changes** ``num_warmup=1000`` (was 500) and
  ``slice_moves="auto"`` (was off: collective slice moves now run whenever
  the model has free spatial parameters; pass ``None`` for the old
  behaviour).
- ``run_jax_nuts(continue_from=result["continue_from"])`` extends a finished
  production run (same position, step size, transforms, advanced random key)
  with no new warmup; ``continue_from["n_draws"]`` counts the draws.
- ``run_jax_nuts(warmup_only=True)`` now returns the warmup trace (``trace``
  in physical units, ``trace_log_posterior``, ``trace_iteration``;
  ``warmup_trace_every``) and a picklable result: ``constrain_fn`` was
  removed and ``last_state`` is None (the NUTS state is rebuilt from
  ``position`` on resume). Older warmup results with ``last_state`` still
  resume.
- The step-size warmup of ``run_jax_nuts`` shows a tqdm progress bar (step
  size, leapfrog steps, recent acceptance, divergences) instead of periodic
  prints when tqdm is installed.
- ``run_multistart_optimize``: **default changes** ``n_starts=10`` (was 5
  via ``make_map_starts``), ``tol=1e-4``, ``maxiter=5000`` and
  ``n_recenter=1`` (the re-centering round resets the relative stopping
  rule; without it runs stopped short of their optima). Optima are grouped by regional means (``group_by="regions"``,
  ``region_tol=0.2`` prior scales; ``"pixels"`` gives the old lnP + RMS
  criterion; shared parameters are compared directly), then merged when the
  straight path between them has no lnP dip above ``barrier_tol=50``
  (``merge_connected``; dips in ``ms["barriers"]``), and it prints the
  number of distinct optima with their
  log-posteriors, start counts and regional means. It also reports each
  start's termination message, projected gradient and iteration count.
- ``prepare_sampling`` and ``estimate_gn_block_diag_imm_fast`` are exported
  from ``spased.fitting``.
- ``make_map_starts`` spreads free shared parameters as well (``shared=True``)
  and defaults to ``n_starts=10``; ``compare_chains`` includes free shared
  parameters among its summaries.
- ``compare_chains`` accepts a single chain (or a warmup result, read from
  its ``trace``) and reports R-hat and bulk ESS within each group
  (``group_rhat``, ``group_ess``, per-chain ``ess``); ``flagged`` now uses the
  within-group R-hat. ``prepare_sampling`` starts one chain per distinct
  optimum by default (``n_reference_chains=0``).

- New coarse-grid correction: ``estimate_coarse_correction`` builds the
  coarse curvature ``S = V^T A V`` (piecewise-constant patches, one HVP per
  coarse unknown); ``run_jax_nuts`` / ``build_log_posterior_fn`` /
  ``assess_inverse_mass_matrix`` take ``coarse_correction=`` and apply
  ``T = I + V (S^-1/2 - I) V^T`` before ``mass_chol``. It fixes tree-depth
  saturation from smooth, extended directions that per-pixel blocks miss.
  Stored in and validated against ``warmup_result``. The sampler IMM
  defaults to identity with it.
- ``run_jax_optimize(jacobian=True)``: optimum of the sampler-coordinate
  density (with the bijection log-Jacobian), an interior reference when the
  physical MAP has parameters on prior bounds. ``freeze=`` holds parameters
  fixed. Results now include ``physical_log_posterior``.
- New ``make_map_starts`` and ``run_multistart_optimize``: staged
  (``logmass`` first) MAP from dispersed starts, with distinct optima listed.
- ``assess_inverse_mass_matrix`` uses Lanczos with full reorthogonalization
  for both spectral ends (with residuals; ``n_power_iter`` is ignored), takes
  ``coarse_correction``, ``shared_coupling`` and ``step_size``, defaults the
  inverse mass matrix to identity, centres on the reference, reports both
  extreme directions and heuristic trajectory lengths from the step size.
- New ``spased.fitting.diagnostics.compare_chains`` (multimodality
  detection across chains, plus a per-chain drift check (spread of
  consecutive-window means) that flags chains which moved between regions
  mid-run) and ``split_rhat``.
- ``run_jax_nuts(init_theta=...)``: start a chain elsewhere (e.g. another
  optimum) while keeping the reference and transforms;
  ``init_jitter=...`` (experimental): start at the reference plus Gaussian
  jitter in sampling coordinates.
- ``run_jax_nuts(slice_moves=...)`` (experimental) with
  ``make_slice_patterns``: exact collective slice updates of the physical
  posterior along smooth directions (constant shifts and radial ramps per
  parameter), interleaved with NUTS, fully on device.
- ``SSPStars(basis="ssp")``: the young and old spectra multiply only their
  own SSP ages (one full basis product instead of two; identical results,
  about 1.35x faster gradients in the investigated fit).
- The tree-depth saturation warning now points to the geometry diagnostic
  and the coarse correction.

Unreleased (field-shaped scene parameters, 2026-09-30)
++++++++++++++++++++++++++++++++++++++++++++++++++++++
- New ``spased.models.parameter_layout.ParameterLayout`` (``model.layout``):
  the scene's parameters in their field shapes (shared ``(N,)``, spatial
  ``(n_y, n_x)`` or ``(n_y, n_x, N)``), the flat ``theta`` of the free ones,
  and the single definition of prior bounds, prior scales, the JAX log-prior
  and the per-pixel/shared index tables. The flat order is unchanged, so
  saved samples, ``mass_chol`` and warmup results remain valid.
- **Breaking:** ``JaxSceneModel`` no longer inherits ``ProspectorParams``.
  ``theta``, ``theta_index``, ``ndim``, ``params``, ``set_parameters``,
  ``free_params``, ``fixed_params``, ``theta_labels`` and ``get_pixel_map``
  remain; ``config_dict`` is gone (use ``model.layout``). ``model.params`` of
  a spatial parameter is now an ``(n_y, n_x[, N])`` map, not a flat array.
- Priors are no longer tiled per pixel: a scalar or per-component prior
  broadcasts over the map; a spatially varying prior may give its parameters
  as ``(n_y, n_x[, N])`` maps. A spatial ``init`` must be a scalar, one value
  per component, or a full map (other sizes used to be tiled silently).
- **Breaking:** spatial priors implement ``log_prior(params, layout)``, where
  ``params`` holds the field-shaped values; ``requires_config`` and
  ``SpatialPrior.field`` are gone (``SpatialPrior.components`` adds the
  component axis). ``GMRFPrior.precision(name, layout)``. Priors written for
  the old signature raise a ``TypeError`` naming the new one.
- **Breaking (internal):** ``jax_predict(theta, sps, obs_data_list, layout,
  combined_filter_matrix)``, ``jax_predict_on_grid(theta, sps, n_filters,
  layout, combined_filter_matrix)``, ``_compute_filter_fluxes(theta, sps,
  layout, combined_filter_matrix)`` and ``_unpack_scene_params(theta,
  layout)`` take the layout instead of the name lists, ``theta_index``,
  ``config_dict`` and grid size.
- New ``spased.likelihood.IndependentGaussian``, the image noise model and
  ``ImageObservation``'s default; ``image_noise(obs)`` validates. A plain
  ``NoiseModel`` without outliers or kernels is still accepted. The
  reference-centred delta-chi2 likelihood is unchanged.
- New ``spased.priors.prior_half_width``; ``gmrf_prior_scale`` accepts
  per-pixel priors given as maps.

Unreleased (spaSED rename and packaging, 2026-09-30)
++++++++++++++++++++++++++++++++++++++++++++++++++++
- **Breaking:** the package is now ``spased`` (was ``prospect``) and the
  distribution ``spased`` (was ``astro-prospector``), so it can be installed
  next to upstream Prospector. Replace ``import prospect`` and
  ``from prospect...`` with ``spased``. Results pickled with the old class
  paths (``prospect.*``) need those paths remapped to load.
- The repository is flattened: ``pyproject.toml``, ``spased/``, ``tests/`` and
  ``scripts/`` are at the root. Reinstall editable installs from the root.
- Dependencies: ``jax``, ``blackjax`` and ``tqdm`` are core; ``scikit-image``
  is dropped. Extras ``fsps``, ``test``, ``legacy`` and ``speculator`` (the
  TensorFlow 2.13.1 training set). ``conda_install.sh`` takes
  ``--speculator``, ``--gpu`` and ``--fsps``.

Unreleased (shared-spatial coupling, experimental, 2026-09-26)
++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
- New ``shared_coupling`` reparameterization (``build_log_posterior_fn``,
  ``run_jax_nuts``, ``assess_inverse_mass_matrix``): extends ``mass_chol`` to
  the free shared parameters, ``u_s = L_S^{-T} w_s``,
  ``u_i = L_i^{-T} w_i - K_i u_s``, so a shared step carries the per-pixel
  compensation along (e.g. a global mass-to-light shift). Estimated by
  ``estimate_gn_block_diag_imm_fast(..., shared_coupling=True)``: ``K`` from a
  damped per-pixel fit at the photometry level (``coupling_weights``
  ``"coherent"``/``"diagonal"``), ``S`` as the Rayleigh-Ritz curvature along
  the combined directions (Gauss-Newton Gram matrix through PSF + rebin plus
  exact prior HVPs, PSD-clipped), with diagnostics. Not combinable with
  ``whiten_gmrf``. Experimental: benchmark ESS/s against the uncoupled run.
- ``run_jax_nuts(warmup_only=True)`` records ``whiten_gmrf``, ``mass_chol``
  and ``shared_coupling``; resuming reuses them when not passed and raises if
  different ones are passed (older warmup results are unchecked).
- ``build_log_posterior_fn`` exposes ``log_posterior.log_prior_u`` (parameter
  + spatial prior + bijection log-Jacobian at bare-bijection ``u``).

Unreleased (dimensionless GMRF strength, 2026-09-26)
++++++++++++++++++++++++++++++++++++++++++++++++++++
- **Behaviour change:** ``GMRFPrior`` measures neighbour differences in units
  of each parameter's prior scale ``s`` (half-width of the prior's central
  68% interval, new ``spatial_priors.gmrf_prior_scale``):
  ``ln p = -lambda/2 sum ((x_i - x_j) / s)^2``. ``lambda`` is now
  dimensionless and means the same smoothness relative to the prior for every
  parameter; multi-component parameters get a per-component ``s``. An old
  ``lambda`` corresponds to ``lambda_old * s**2``. Every pixel must share the
  same prior.
- ``GMRFPrior`` sets ``requires_config`` and its ``log_prior`` needs
  ``config_dict``; new ``GMRFPrior.precision`` returns ``lambda / s**2`` per
  component. ``whiten_gmrf`` takes the same dimensionless ``lambda`` and is
  converted with the same ``s``; ``gmrf_whiten_inverse``/``_forward`` accept a
  per-component precision. The GN/IMM analytic GMRF curvature uses the scaled
  precision.
- ``lambda_from_pixel_sigma(sigma, prior=None)`` returns ``(s / sigma)**2``;
  docs note that the typical interior neighbour step under the prior alone is
  ``s / sqrt(2 lambda)``, not ``s / sqrt(lambda)``.

Unreleased (RadialAGNPrior centre, 2026-09-26)
++++++++++++++++++++++++++++++++++++++++++++++
- ``RadialAGNPrior`` takes ``center=(y, x)`` in model-grid pixels, either
  numbers or the names of shared parameters (``("agn_yc", "agn_xc")``),
  fixed or free. A free centre adds the per-pixel normalisation of the
  truncated Gaussian (needs ``Uniform``/``TopHat`` priors on the amplitudes).
  New helpers ``spatial_priors.agn_center_config`` and
  ``image_geometry.observation_to_model_pixel``.
- ``RadialAGNPrior`` pulls each parameter to its "no AGN" value, by default
  the lower bound of its prior (``off_values`` overrides), instead of to
  zero, so log amplitudes such as ``log_fagn_bbb`` work. **Behaviour
  change:** the default ``param_names`` are now
  ``["fagn", "fagn_bbb", "log_fagn_bbb"]`` (``agn_tau`` dropped, it is not an
  amplitude).
- Spatial priors with ``requires_config = True`` receive the model's
  ``config_dict``; ``build_log_posterior_fn`` wraps a bare prior or list in a
  ``SpatialPriorSet``.

Unreleased (2D / float32 sampling improvements, 2026-06-10)
+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
- **float32 NUTS fixes** (the headline change — float32 sampling was
  previously unusable and required ``jax_enable_x64``):

  - Force ``Precision.HIGHEST`` on the speculator NN and filter-projection
    matmuls. On Ampere+ GPUs the JAX default dispatches float32 matmuls to
    TF32 (~1e-3 relative error), which injects O(sigma) prediction noise
    into high-SNR pixels and makes the NUTS energy stochastic.
  - New ``u_ref`` reparameterization in
    ``JaxSceneModel.build_log_posterior_fn`` (exposed as
    ``center_at_init=True``, the new default, in ``run_jax_nuts`` and
    ``run_jax_chees``): samples the *offset* from a reference point
    (typically the MAP) and evaluates the data term in delta-chi2 form.
    Posterior identical; ``result["log_posterior"]`` is now relative to the
    reference, with the dropped constant in ``result["lnp_offset"]``.
    ``warmup_result`` round-trips the reference automatically.

- ``JaxSpeculatorBasis.build_theta_batch(params)`` is a pure function of its
  argument; the 2D forward model no longer calls ``sps.update`` inside
  traced code (previously leaked JAX tracers into ``sps.params``).
- ``ImageObservation`` gains an ``error_floor`` option: a fractional
  systematic uncertainty added in quadrature
  (``sqrt(unc^2 + (error_floor*|flux|)^2)``). Use ~0.01-0.02 to encode the
  speculator emulator's ~1% accuracy — without it, pixels with SNR >> 100
  are fit below the model's own systematic floor, and the float32 energy
  budget can be exceeded on very deep / mock data.
- ``prepare_obs`` warns if ``zred`` is free: filter weights are frozen at
  ``zred_init`` and only the flux normalization responds to redshift.
- Fixed ``profile_forward_model`` flux normalization (it computed
  ``log(logmass)``) and made diagnostics respect the active float dtype.
- ``run_jax_optimize`` now optimizes the **centered** log-posterior and
  re-centers on the current best for ``n_recenter`` (default 1) refinement
  stages. Rationale: scipy L-BFGS-B's stopping test is relative
  (``df <= ftol * max(|f|, 1)``), so an uncentered ~1e6-magnitude objective
  stops once per-iteration gains drop below ``tol * 1e6`` — leaving the
  "MAP" unconverged along sloppy directions (observed as the sampler
  drifting to better lnp than the MAP). The stage ladder self-terminates
  once a stage gains less than ``recenter_min_gain`` lnp units (default 1).
  ``result["u_map"]`` remains in bare
  coordinates; ``result["log_posterior"]`` is absolute. The progress
  callback no longer re-evaluates the objective (one fewer forward+grad per
  iteration), and ``u_map`` is returned at the active dtype instead of
  hard-coded float32.
- Internal dedup: one canonical ``_build_pixel_block_indices`` (shared by the
  ``mass_chol`` transform and the GN block-IMM estimators) and one
  ``_cholesky_blocks`` used by all block estimators; ``jax_predict`` dropped
  three unused arguments (``spatial_n_per_pixel``, ``n_pix``,
  ``pixel_scale``).
- Simplified ``GMRFPrior``/``RadialAGNPrior`` to a single
  ``(n_y, n_x, n_per_pixel)`` code path.


v1.4.0 (2024-07-06)
+++++++++++++++++++
- Adds the stochastic SFH hyper-prior courtesy @jwan22
- Adds an explicit check of any provided emission line names and fixes a bug
  when multiple emission lines are ignored

Last release before v2.0

`Full Changelog <https://github.com/bd-j/prospector/compare/v1.3.0...v1.4.0>`_


v1.3.0 (2024-03-27)
+++++++++++++++++++
- Adds the prospector-beta SFH priors and documentation courtesy @wangbingjie
- Bugfixes in emission line masking, polynomial regularization, sfr_ratio
  clipping (h/t @mjastro, @wangbingjie, @davidjsetton)
- Documentation updates

`Full Changelog <https://github.com/bd-j/prospector/compare/v1.2.0...v1.3.0>`_


v1.2.0 (2022-12-31)
+++++++++++++++++++

- Document, improvements, and bugfixes in ``LineSpecModel`` (h/t @kgarofali)
- Add ``AGNSpecModel`` with a scalable, empirical AGN emission line template.
- Fix floating point issue with Dirichlet SFH transforms.
- Implement ``nested_target_n_effective`` as dynesty stopping criterion.
- Fixes to the dynesty interface for dynesty >= 2.0 (h/t @mjastro)
- Fix sign error in Powell minimization (h/t @blanton144)
- Fix bugs in parameter template for emission line fitting.
- numerous documentation updates including nebular emission details.


v1.1.0 (2022-02-20)
+++++++++++++++++++

- Improved treatment of emission lines in ``SpecModel``, including ability to ignore
  selected lines entirely.
- New ``NoiseModelKDE`` and ``Kernel`` classes to accommodate non-Gaussian and
  correlated uncertainties, courtesy of @wpb-astro
- New flexible SFH parameterization courtesy @wrensuess
- Support for ``sedpy.observate.FilterSet`` objects and computing rest-frame
  absolute magnitudes.
- Documentation updates, including a dedicated SFH page and a quickstart.
- Several bugfixes including fixes to the "logm_sfh" parameter template, a fix
  for the nested sampling argument parsing, and bestfit spectrum saving.

v1.0 (2020-12-02)
+++++++++++++++++

Release to accompany submitted paper. Includes

- New plotting module
- Demonstrations of MPI usage with dynesty
- Numerous small bugfixes.

v0.4 (2020-07-08)
+++++++++++++++++

- New ``models.SpecModel`` class that handles much of the conversion from FSPS
  spectra to observed frame spectra (redshifting, smoothing, dimming,
  spectroscopic calibration, filter projections) internally instead of relying
  on source classes.
- The ``SpecModel`` class enables analytic marginalization of emission line
  amplitudes, with or without FSPS based priors.
- A new mixture model option in the likelihood to handle outlier points (for
  diagonal covariance matrices)
- A noise model kernel for photometric calibration offsets.
- Rename ``mean_model()`` to ``predict()`` (old method kept for backwards compatibility)
- Some fixes to priors and optimization
- Python3 compatibility improvements (now developed and tested with Python3)

v0.3 (2019-04-23)
+++++++++++++++++

- New UI, based on ``argparse`` command line options and a high level
  ``fit_model()` function that can use emcee, dynesty, or optimization algorithms
- New ``prospector_parse`` module that generates a default argument parser.
- Importable default probability function as ``fitting.lnprobfn()``
- Non-object prior methods removed
- Documentation and new notebook reflect UI changes
- ``model_setup`` methods are deprecated, better usage of warnings
