Fitting
=======

The production scene sampler (adaptive non-reversible replica exchange in
one fixed configuration, below), then the local-fitting tools it builds on:
the MAP optimiser (single and multi-start), the sampler preparation
(reference point, mass-matrix estimators, coarse-grid correction, the
preconditioning diagnostic), single-chain NUTS, and the diagnostics.
Experimental samplers and moves are in ``spased.dev`` and are not documented
here. For a local single-chain fit the sequence is :py:func:`run_multistart_optimize`, :py:func:`prepare_sampling`,
``run_jax_nuts(..., warmup_only=True)`` per chain start,
:py:func:`~spased.fitting.diagnostics.compare_chains` on the warmup traces,
then ``run_jax_nuts(..., warmup_result=...)`` and
``run_jax_nuts(..., continue_from=...)`` for the chains kept. All functions take the same
first three arguments: the list of
:py:class:`~spased.observation.image_observation.ImageObservation`, the
:py:class:`~spased.models.jax_scene_model.JaxSceneModel`, and the spectral
model (``sps``). ``spatial_priors`` is a list of spatial priors or a
:py:class:`~spased.priors.SpatialPriorSet`, and must be the
same in every call of a fit. ``verbose`` takes three levels in
:py:func:`run_multistart_optimize`, :py:func:`prepare_sampling` and
:py:func:`run_jax_nuts`: 1 or ``True`` (progress bars and a short summary),
2 or ``"debug"`` (full diagnostics) and 0 or ``False`` (silent). In every
function that takes the model, ``verbose`` defaults to None, which uses
``model.verbose`` (default 1); an explicit argument overrides it.

``spased.fitting.production``
-------------------------------

.. py:module:: spased.fitting.production

.. py:data:: PRODUCTION_SETTINGS

   The measured baseline configuration of the scene sampler: exact prior
   draws as the reference, the adaptive ladder (``n_replicas="auto"``,
   target pair rejection 0.3), independence proposals, fixed-length HMC with
   NUTS-calibrated trajectory lengths (``hmc_length_scale=0.25``), a
   per-temperature low-rank metric (rank 16), collective spatial slice moves
   (5 patterns per sweep) and ``batch_size=16``.

.. py:function:: run_production_ladder(observations, model, sps, spatial_priors=None, preconditioners=None, **kwargs)

   :py:func:`~spased.fitting.jax_pt.run_replica_exchange` with
   :py:data:`PRODUCTION_SETTINGS`; keyword arguments override them and are
   recorded in the manifest (the local kernel stays HMC and the reference the
   exact prior). Returns the replica-exchange result plus ``manifest``.

.. py:function:: production_feasibility(observations, model, sps, spatial_priors=None, preconditioners=None, **kwargs)

   :py:func:`~spased.fitting.jax_pt.pt_feasibility` (short ladder rounds and a
   projected cost) in the production configuration.

.. py:function:: sampler_manifest(result, model=None, overrides=None)

   A compact description of a replica-exchange result: target, coordinate
   stack per preconditioner band, warmup, frozen kernel, ladder and
   diagnostics.

``spased.fitting.jax_pt``
---------------------------

.. py:module:: spased.fitting.jax_pt

.. py:function:: run_replica_exchange(observations, model, sps, spatial_priors=None, preconditioners=None, precondition_betas=(1.0, 0.1, 0.01, 0.001), reference="auto", slice_moves="auto", slice_patterns_per_sweep=5, slice_width=0.1, slice_max_steps=8, regions=None, continue_from=None, reuse_kernels=True, verbose=None, **kwargs)

   Adaptive non-reversible replica exchange for a scene model: reference
   draws, per-temperature preconditioner bands, ladder adaptation in rounds,
   step sizes, metric and trajectory lengths, then frozen production;
   resumable (``continue_from``, ``checkpoint_path``, ``time_budget``).
   ``**kwargs`` go to :py:func:`replica_exchange`.

.. py:function:: build_tempered_preconditioners(observations, model, sps, spatial_priors=None, betas=(1.0, 0.1, 0.01, 0.001), patch=5, shared_block="auto", amplitude="auto", amplitude_kwargs=None, curvature="gauss-newton", gn_kwargs=None, verbose=None)

   Per-temperature bands: amplitude map, per-pixel blocks, shared block and
   coarse correction at ``model.theta``.

.. py:function:: fixed_temperature_start(result, slots, theta, match_steps=True, burn_in=0, phase="production", keep_adaptation=False)

   Fixed-temperature lanes from a production result (``exchange=False``),
   e.g. anchors of the hierarchical weights.

.. py:function:: region_constraint(model, kind, side)

   One constraint of a frozen region (LDA/QDA on summaries and ``V``) for
   ``replica_exchange(region={"constraints": [...]})``.

``spased.fitting.prior_draws``
--------------------------------

.. py:module:: spased.fitting.prior_draws

.. py:function:: draw_exact_prior(model, spatial_priors, n, rng)

   Exact independent draws of the joint prior (uniform parameter priors,
   box-truncated GMRF maps, radial AGN maps): ``(theta, acceptance)``.

``spased.fitting.jax_sampling``
---------------------------------

.. py:module:: spased.fitting.jax_sampling

.. py:function:: run_jax_optimize(observations, model, sps, spatial_priors=None, method="L-BFGS-B", maxiter=500, tol=1e-4, center=True, n_recenter=1, recenter_min_gain=1.0, verbose=None, parameterization="auto", jacobian=False, freeze=None, **min_opts)

   The MAP, by ``scipy.optimize.minimize`` on exact JAX gradients of the
   physical-space log-posterior, moving in unconstrained coordinates.

   :param int maxiter: Iterations per stage.
   :param float tol: Tolerance; with ``center=True`` effectively absolute in
      the later stages.
   :param bool center: Optimise the log-posterior re-centred on the current
      best point.
   :param int n_recenter: Maximum number of re-centred stages after the first.
   :param float recenter_min_gain: Stop re-centring when a stage gains less
      than this in log-posterior.
   :param bool jacobian: Maximize the density of the sampler's bare
      unconstrained coordinates (physical posterior plus the bijection's
      log-Jacobian) instead of the physical posterior. Its optimum is interior
      even when the physical MAP has parameters on prior bounds, which makes
      it the better reference for ``mass_chol``, the coarse correction and
      centring. Start it from the physical MAP.
   :param freeze: Parameter names held at their current values (staged
      optimization).
   :param min_opts: Extra options for ``scipy.optimize.minimize``.
   :returns: ``(result, seconds)``. ``result`` holds ``theta_map`` (physical),
      ``u_map`` (bare unconstrained, for the estimators), ``log_posterior``
      (absolute; the sampler-coordinate density with ``jacobian=True``),
      ``physical_log_posterior``, ``lnp_offset``, ``n_iter``, ``n_fev``,
      ``success``, ``message``, ``history``, ``scipy_result`` (its ``x`` is in
      centred coordinates) and ``constrain_fn``.

.. py:function:: make_map_starts(model, n_starts=10, keep=("logmass",), include_current=True, shared=True, margin=0.05, rng_seed=0)

   Dispersed starts: the current parameters, plus starts in which every free
   parameter not in ``keep`` is set to a prior quantile, stratified across
   starts (spatial parameters: one value across the galaxy; shared
   parameters too if ``shared``). Generic: whichever parameters are free
   are spread.

   :returns: A list of ``(label, theta)``.

.. py:function:: run_multistart_optimize(observations, model, sps, starts=None, spatial_priors=None, n_starts=10, stage1_free=("logmass",), group_by="regions", region_tol=0.2, merge_connected=True, barrier_tol=50.0, n_path=11, lnp_tol=10.0, theta_tol=0.1, set_best=True, verbose=None, **optimize_kwargs)

   Staged MAP from several starts (``stage1_free`` alone, then everything),
   sorted and grouped into distinct optima. A single optimization from the
   pipeline's initialization can stop in a narrow local optimum. Defaults
   ``tol=1e-4``, ``maxiter=5000``, ``n_recenter=1`` (overridable through
   ``optimize_kwargs``; without the re-centering round, or with a looser
   ``tol``, runs stop short of their optima). Optima are grouped by their regional means
   (``group_by="regions"``: all within ``region_tol`` prior scales) or by lnP
   and RMS pixel distance (``group_by="pixels"``: ``lnp_tol``,
   ``theta_tol``). With ``merge_connected``, optima whose straight
   connecting path (``n_path`` points, physical parameters) never dips more
   than ``barrier_tol`` below the lower endpoint are merged. Prints the
   number of distinct optima with their log-posteriors, start counts and
   regional means.

   :returns: A dict with ``results`` (best first; each with ``label``,
      ``log_posterior``, ``physical_log_posterior``, ``theta_map``, ``u_map``,
      ``optimum``, ``distance_to_best``, ``success``, ``message``,
      ``projected_gradient_norm``, ``n_iter``, ``regional_means``,
      ``duration``, ``result``), ``best``, ``n_distinct``, ``distinct`` (one
      entry per optimum, with ``n_starts`` and ``merged``),
      ``region_labels`` and ``barriers``. Leaves ``model.theta`` at
      the best optimum unless ``set_best=False``. In float32, ``success`` is
      often False at a usable optimum (the line search stops first); compare
      log-posteriors across starts instead.

.. py:function:: prepare_sampling(observations, model, sps, map_result, spatial_priors=None, patch=5, n_reference_chains=0, assess=True, reference_kwargs=None, gn_kwargs=None, verbose=None)

   Everything between the MAP and warmup: the Jacobian-adjusted reference
   (``run_jax_optimize(..., jacobian=True)`` from the best optimum),
   ``mass_chol`` (:py:func:`estimate_gn_block_diag_imm_fast`) and the
   coarse-grid correction (:py:func:`estimate_coarse_correction`) at it, and
   optionally :py:func:`assess_inverse_mass_matrix`. Leaves ``model.theta``
   at the reference.

   :param dict map_result: Output of :py:func:`run_multistart_optimize` or
      of :py:func:`run_jax_optimize`.
   :param int patch: Coarse patch size in pixels.
   :param int n_reference_chains: Extra chain starts at the reference plus
      jitter (default 0; 1 is useful with a single distinct optimum).
   :param dict reference_kwargs: For the reference optimization (defaults
      ``tol=1e-12, gtol=1e-4, maxiter=5000, maxcor=50, n_recenter=2``).
   :param dict gn_kwargs: For :py:func:`estimate_gn_block_diag_imm_fast`.
   :returns: A dict with ``reference``, ``mass_chol``, ``gn_info``,
      ``coarse_correction``, ``assessment`` and ``chain_starts`` (a list of
      dicts with ``label`` and the ``run_jax_nuts`` arguments ``init_theta``
      or ``init_jitter``, and ``rng_seed``: one per distinct optimum, then
      the reference chains).

.. py:function:: make_slice_patterns(model, params=None, n_rings=3, include_constant=True, center=None)

   Collective directions for ``run_jax_nuts(slice_moves=...)``: per free
   spatial parameter and component, a constant shift and ``n_rings + 1``
   radial hat functions around the logmass-weighted centre, in prior-scale
   units.

   :returns: ``{"labels": [...], "patterns": (n, ndim) array}``.

.. py:function:: estimate_coarse_correction(observations, model, sps, mass_chol=None, spatial_priors=None, shared_coupling=None, u_ref=None, patch=5, eig_floor=1e-6, estimation_dtype="float32", verbose=None)

   The coarse curvature :math:`S = V^T A V` for the coarse-grid correction
   :math:`T = I + V(S^{-1/2} - I)V^T`, with :math:`V` piecewise constant over
   ``patch x patch`` cells, one HVP per coarse unknown. It targets the
   smooth, spatially extended directions that per-pixel blocks miss.

   :returns: A dict for ``run_jax_nuts(coarse_correction=...)``, with ``S``,
      ``patch``, ``grid_shape``, ``block_param_layout``, ``eig_floor``,
      ``eigenvalues``, ``n_negative``, ``n_floored`` and
      ``mass_chol_fingerprint``.

.. py:function:: estimate_gn_block_diag_imm_fast(observations, model, sps, u_map=None, spatial_priors=None, jitter_factor=1e-6, add_prior_diag=True, add_gmrf_diag=None, add_bijection_diag=None, w_chunk=512, estimation_dtype="float32", verbose=None)

   The exact Gauss–Newton per-pixel blocks of the posterior curvature, by the
   factorisation into per-pixel SED gradients (one backward pass per band)
   and a fixed spatial response. The recommended estimator.

   :param u_map: The MAP in bare unconstrained coordinates
      (``map_result["u_map"]``); default: the model's current parameters.
   :param float jitter_factor: Relative jitter added before the Cholesky
      factorisation.
   :param bool add_prior_diag: Add the parameter-prior blocks, and by default
      the GMRF and bijection terms.
   :param add_gmrf_diag: Add the GMRF diagonal (default: ``add_prior_diag``).
      Set False for parameters that are whitened.
   :param add_bijection_diag: Add the bijection's log-Jacobian curvature
      (default: ``add_prior_diag``).
   :param int w_chunk: Pixels per chunk of the one-time spatial-response
      computation; lower it if it runs out of memory.
   :param estimation_dtype: Precision of the computation (``"float32"``,
      ``"float64"``, or None for the global setting).
   :returns: ``(mass_chol, inverse_mass_blocks, info)``: the Cholesky factors
      ``(n_pix, k, k)`` for ``run_jax_nuts``, the inverse blocks, and a dict
      with ``hessian_blocks``, ``pixel_block_indices``, ``block_param_layout``,
      ``n_jittered`` and ``w_spatial_response``.

.. py:function:: estimate_gn_block_diag_imm(observations, model, sps, u_map=None, spatial_priors=None, batch_size=8, jitter_factor=1e-6, add_prior_diag=True, add_gmrf_diag=None, add_bijection_diag=None, estimation_dtype="float32", low_memory=False, verbose=None)

   The same blocks by one Jacobian–vector product per pixel and parameter.
   The reference implementation, for validating the fast estimator on small
   grids.

   :param int batch_size: Pixels processed in parallel.
   :param bool low_memory: Run a pixel's products sequentially, so that
      memory scales with ``batch_size`` alone.
   :returns: As :py:func:`estimate_gn_block_diag_imm_fast`, without
      ``w_spatial_response``.

.. py:function:: estimate_block_diag_inverse_mass_matrix(observations, model, sps, u_map=None, spatial_priors=None, n_samples=64, jitter=1e-3, rng_seed=0, estimation_dtype="float32", verbose=None)

   Per-pixel blocks of the full Hessian by a block Hutchinson estimator,
   for single-component spatial parameters only. Noisier than the
   Gauss–Newton estimators.

   :returns: ``(mass_chol, inverse_mass_blocks, info)``, with ``info``
      holding ``hessian_blocks``, ``block_param_names`` and ``n_jittered``.

.. py:function:: estimate_diag_inverse_mass_matrix(observations, model, sps, u_map=None, spatial_priors=None, n_samples=64, floor_factor=1e-3, rng_seed=0, estimation_dtype="float32", verbose=None)

   A diagonal inverse mass matrix, :math:`1/\operatorname{diag}(H)`, by
   Hutchinson's estimator, with small entries floored at ``floor_factor``
   times the median.

   :returns: ``(inverse_mass_matrix, info)``; pass the first to
      ``run_jax_nuts(initial_inverse_mass_matrix=...)``. ``info`` holds
      ``hessian_diag``, ``floor`` and ``n_negatives``.

.. py:function:: assess_inverse_mass_matrix(observations, model, sps, inverse_mass_matrix=None, u_map=None, spatial_priors=None, mass_chol=None, shared_coupling=None, coarse_correction=None, step_size=None, n_lanczos=120, n_diag_samples=64, rng_seed=0, estimation_dtype="float32", verbose=None)

   The conditioning of the posterior at ``u_map`` after preconditioning,
   :math:`A = \sqrt{m}\odot H\odot\sqrt{m}`, in the coordinates defined by
   the sampling transforms (pass the same as to the sampler; the inverse mass
   matrix defaults to the identity). Both ends of the spectrum come from
   Lanczos with full reorthogonalization, with residuals; ``cond`` is a lower
   bound. Trajectory lengths are heuristic estimates from the step size
   (``step_size`` if given). Prints an interpretation and both extreme
   directions.

   :returns: A dict with ``lambda_min``, ``lambda_max``, ``cond``,
      ``ritz_values``, ``ritz_residuals``, ``n_below``, ``n_above_10``,
      ``indefinite``, ``step_size``, ``trajectory_steps``,
      ``implied_max_tree_depth``, ``diag_A`` and the stiffest and softest
      directions (``top_direction_*``, ``soft_direction_*``).

.. py:function:: run_jax_nuts(observations, model, sps, spatial_priors=None, num_warmup=1000, num_samples=1000, initial_step_size=0.01, max_tree_depth=10, target_acceptance=0.80, is_mass_matrix_diagonal=True, initial_inverse_mass_matrix=None, mass_chol=None, shared_coupling=None, coarse_correction=None, adapt_imm_with_mass_chol=False, center_at_init=True, init_theta=None, init_jitter=0.0, slice_moves="auto", slice_every=1, slice_patterns_per_sweep=5, slice_width=0.1, slice_max_steps=8, rng_seed=0, verbose=None, warmup_only=False, warmup_trace_every=1, warmup_result=None, continue_from=None, **kwargs)

   NUTS (BlackJAX), centred on the model's current parameters.

   :param int num_warmup: Length of warmup (step-size adaptation, and the
      time the chain has to settle from its start).
   :param int num_samples: Length of production.
   :param float initial_step_size: Starting step size for adaptation.
   :param int max_tree_depth: At most :math:`2^d - 1` leapfrog steps per
      sample.
   :param float target_acceptance: Target of the step-size adaptation.
   :param bool is_mass_matrix_diagonal: Diagonal (default) or dense window
      adaptation.
   :param initial_inverse_mass_matrix: A fixed diagonal inverse mass matrix;
      only the step size is adapted.
   :param mass_chol: Per-pixel Cholesky factors; the sampler's own inverse
      mass matrix is then the identity and only the step size is adapted,
      unless ``adapt_imm_with_mass_chol``.
   :param dict coarse_correction: From
      :py:func:`estimate_coarse_correction`, built with the same
      ``mass_chol`` at the same reference.
   :param bool adapt_imm_with_mass_chol: Run window adaptation of a diagonal
      on top of ``mass_chol``.
   :param init_theta: Start the chain at these physical parameters; the
      centring reference and the transforms stay at the model's parameters.
   :param float init_jitter: Start at the reference plus this times a
      standard normal in the sampling coordinates.
   :param slice_moves: ``"auto"`` (default: on with the default patterns
      when the model has free spatial parameters), ``True``, ``None``/``False``
      (off), a dict from :py:func:`make_slice_patterns`, or an ``(n, ndim)``
      array of physical directions. Interleaves exact 1-D slice updates of
      the physical posterior along randomly chosen collective directions with
      NUTS (``slice_patterns_per_sweep`` per sweep, every ``slice_every``
      iterations; stepping-out with ``slice_max_steps`` steps of
      ``slice_width``). The result then holds ``slice_moves``,
      ``slice_pattern_index`` and ``slice_pattern_labels``.
   :param bool center_at_init: Centre the coordinates and the likelihood on
      the model's current parameters (the reference from
      :py:func:`prepare_sampling`).
   :param bool warmup_only: Return after warmup.
   :param int warmup_trace_every: With ``warmup_only``, keep every n-th
      warmup position (0 or None: none).
   :param dict warmup_result: Start production from a previous warmup (its
      position, step size, mass matrix, random key, centring point and
      transforms).
   :param dict continue_from: ``result["continue_from"]`` of a previous
      production run: extend that chain with no new warmup.
   :returns: ``(result, seconds)``. After production, ``result`` holds
      ``samples`` (physical, ``(num_samples, ndim)``), ``log_posterior``
      (sampler coordinates, relative to the centring point), ``step_size``,
      ``inverse_mass_matrix``, ``acceptance_rate``, ``num_steps``,
      ``divergences``, ``tree_depth_saturation``, ``u_ref``, ``lnp_offset``
      and ``continue_from`` (NumPy only, picklable; ``n_draws`` counts the
      draws so far). After warmup only, it holds ``step_size``,
      ``inverse_mass_matrix``, ``position``, ``warmup_info``, ``rng_key``,
      ``u_ref``, ``lnp_offset``, the sampling transforms (``mass_chol``,
      ``shared_coupling``, ``coarse_correction``) and, with
      ``warmup_trace_every``, ``trace`` (physical), ``trace_log_posterior``
      and ``trace_iteration``; it is picklable.

``spased.fitting.diagnostics``
--------------------------------

.. py:module:: spased.fitting.diagnostics

.. py:function:: profile_forward_model(model, observations, sps, theta=None, n_repeat=3)

   Time each stage of one model evaluation (the spectral model, the filter
   projection, each band's convolution and resampling, and the full model),
   after one warm-up call, and print a table.

   :returns: ``{stage: seconds}``.

.. py:function:: diagnose_posterior(model, observations, sps, spatial_priors=None, theta=None)

   Evaluate the physical-space log-posterior and its gradient at ``theta``
   (default: the model's current parameters) and print the prior,
   likelihood and spatial-prior terms, out-of-bounds parameters, non-finite
   gradients, gradient norms per parameter, and the :math:`\chi^2` of each
   image. The values are uncentred and include no Jacobian.

   :returns: A dict with ``lnp_prior``, ``lnp_likelihood``, ``lnp_spatial``,
      ``lnp_total``, ``grad_norm``, ``n_nonfinite_grad``, the gradients, and
      per-parameter details under ``params``.

.. py:function:: compare_chains(chains, model, observations=None, sps=None, spatial_priors=None, regions=None, n_eval=50, separation=5.0, rhat_threshold=1.05, n_show=12, verbose=None)

   Detect chains that settled in different posterior regions. Per chain:
   every free shared parameter, regional means of every free spatial
   parameter (default core / mid / outer
   annuli), and with ``observations`` and ``sps`` the physical log-posterior
   and the bijection log-Jacobian on ``n_eval`` draws. Chains separated by
   more than ``separation`` pooled standard deviations on any summary fall
   into different groups; more than one group means the pooled draws are not
   a posterior sample.

   R-hat and ESS are computed within each group (over separate regions they
   would only measure the gap). A single chain is accepted: then its drift,
   split R-hat (first vs second half) and ESS are reported. Warmup results
   are read from their ``trace``.

   Each chain is also checked for drift: the spread of the means of up to 6
   consecutive windows, in median within-window standard deviations. A
   chain above ``separation`` moved during the run (for example crossed
   between regions), and its group assignment is unreliable. Use it on
   warmup traces (``warmup["trace"]``) to see where each chain settled.

   :returns: A dict with ``summaries``, ``chain_means``, ``chain_sds``,
      ``max_separation``, ``rhat``, ``groups``, ``group_rhat``,
      ``group_ess``, ``ess`` (per chain), ``multimodal``, ``flagged``,
      ``drift`` and ``drifting``.

.. py:function:: split_rhat(draws)

   Rank-normalized split :math:`\hat R` (bulk and tail, maximum) of a scalar
   summary, ``draws`` of shape ``(n_chains, n_draws)``.
