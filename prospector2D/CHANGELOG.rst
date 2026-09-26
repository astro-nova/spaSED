.. :changelog:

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
