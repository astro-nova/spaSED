Fitting
=======

The MAP optimiser, the mass-matrix estimators, the preconditioning
diagnostic, NUTS, and the pre-fit diagnostics. All functions take the same
first three arguments: the list of
:py:class:`~spased.observation.image_observation.ImageObservation`, the
:py:class:`~spased.models.jax_scene_model.JaxSceneModel`, and the spectral
model (``sps``). ``spatial_priors`` is a list of spatial priors or a
:py:class:`~spased.priors.SpatialPriorSet`, and must be the
same in every call of a fit.

``spased.fitting.jax_sampling``
---------------------------------

.. py:module:: spased.fitting.jax_sampling

.. py:function:: run_jax_optimize(observations, model, sps, spatial_priors=None, method="L-BFGS-B", maxiter=500, tol=1e-4, center=True, n_recenter=1, recenter_min_gain=1.0, verbose=True, parameterization="auto", jacobian=False, freeze=None, **min_opts)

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

.. py:function:: make_map_starts(model, n_starts=5, keep=("logmass",), include_current=True, margin=0.05, rng_seed=0)

   Dispersed starts: the current parameters, plus starts in which every free
   spatial parameter not in ``keep`` is set to a spatially constant value at
   a prior quantile, stratified across starts.

   :returns: A list of ``(label, theta)``.

.. py:function:: run_multistart_optimize(observations, model, sps, starts=None, spatial_priors=None, stage1_free=("logmass",), lnp_tol=10.0, theta_tol=0.1, set_best=True, verbose=True, **optimize_kwargs)

   Staged MAP from several starts (``stage1_free`` alone, then everything),
   sorted and grouped into distinct optima. A single optimization from the
   pipeline's initialization can stop in a narrow local optimum.

   :returns: A dict with ``results`` (best first; each with ``label``,
      ``log_posterior``, ``physical_log_posterior``, ``theta_map``, ``u_map``,
      ``optimum``, ``distance_to_best``), ``best``, ``n_distinct`` and
      ``distinct``. Leaves ``model.theta`` at the best optimum unless
      ``set_best=False``.

.. py:function:: make_slice_patterns(model, params=None, n_rings=3, include_constant=True, center=None)

   Collective directions for ``run_jax_nuts(slice_moves=...)``: per free
   spatial parameter and component, a constant shift and ``n_rings + 1``
   radial hat functions around the logmass-weighted centre, in prior-scale
   units.

   :returns: ``{"labels": [...], "patterns": (n, ndim) array}``.

.. py:function:: estimate_coarse_correction(observations, model, sps, mass_chol=None, spatial_priors=None, whiten_gmrf=None, shared_coupling=None, u_ref=None, patch=5, eig_floor=1e-6, estimation_dtype="float32", verbose=True)

   The coarse curvature :math:`S = V^T A V` for the coarse-grid correction
   :math:`T = I + V(S^{-1/2} - I)V^T`, with :math:`V` piecewise constant over
   ``patch x patch`` cells, one HVP per coarse unknown. It targets the
   smooth, spatially extended directions that per-pixel blocks miss.

   :returns: A dict for ``run_jax_nuts(coarse_correction=...)``, with ``S``,
      ``patch``, ``grid_shape``, ``block_param_layout``, ``eig_floor``,
      ``eigenvalues``, ``n_negative``, ``n_floored`` and
      ``mass_chol_fingerprint``.

.. py:function:: estimate_gn_block_diag_imm_fast(observations, model, sps, u_map=None, spatial_priors=None, jitter_factor=1e-6, add_prior_diag=True, add_gmrf_diag=None, add_bijection_diag=None, w_chunk=512, estimation_dtype="float32", verbose=True)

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

.. py:function:: estimate_gn_block_diag_imm(observations, model, sps, u_map=None, spatial_priors=None, batch_size=8, jitter_factor=1e-6, add_prior_diag=True, add_gmrf_diag=None, add_bijection_diag=None, estimation_dtype="float32", low_memory=False, verbose=True)

   The same blocks by one Jacobian–vector product per pixel and parameter.
   The reference implementation, for validating the fast estimator on small
   grids.

   :param int batch_size: Pixels processed in parallel.
   :param bool low_memory: Run a pixel's products sequentially, so that
      memory scales with ``batch_size`` alone.
   :returns: As :py:func:`estimate_gn_block_diag_imm_fast`, without
      ``w_spatial_response``.

.. py:function:: estimate_block_diag_inverse_mass_matrix(observations, model, sps, u_map=None, spatial_priors=None, n_samples=64, jitter=1e-3, rng_seed=0, estimation_dtype="float32", verbose=True)

   Per-pixel blocks of the full Hessian by a block Hutchinson estimator,
   for single-component spatial parameters only. Noisier than the
   Gauss–Newton estimators.

   :returns: ``(mass_chol, inverse_mass_blocks, info)``, with ``info``
      holding ``hessian_blocks``, ``block_param_names`` and ``n_jittered``.

.. py:function:: estimate_diag_inverse_mass_matrix(observations, model, sps, u_map=None, spatial_priors=None, whiten_gmrf=None, n_samples=64, floor_factor=1e-3, rng_seed=0, estimation_dtype="float32", verbose=True)

   A diagonal inverse mass matrix, :math:`1/\operatorname{diag}(H)`, by
   Hutchinson's estimator, with small entries floored at ``floor_factor``
   times the median.

   :returns: ``(inverse_mass_matrix, info)``; pass the first to
      ``run_jax_nuts(initial_inverse_mass_matrix=...)``. ``info`` holds
      ``hessian_diag``, ``floor`` and ``n_negatives``.

.. py:function:: assess_inverse_mass_matrix(observations, model, sps, inverse_mass_matrix=None, u_map=None, spatial_priors=None, whiten_gmrf=None, mass_chol=None, shared_coupling=None, coarse_correction=None, step_size=None, n_lanczos=120, n_diag_samples=64, rng_seed=0, estimation_dtype="float32", verbose=True)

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

.. py:function:: run_jax_nuts(observations, model, sps, spatial_priors=None, num_warmup=500, num_samples=1000, initial_step_size=0.01, max_tree_depth=10, target_acceptance=0.80, is_mass_matrix_diagonal=True, initial_inverse_mass_matrix=None, whiten_gmrf=None, mass_chol=None, shared_coupling=None, coarse_correction=None, adapt_imm_with_mass_chol=False, center_at_init=True, init_theta=None, init_jitter=0.0, slice_moves=None, slice_every=1, slice_patterns_per_sweep=5, slice_width=0.1, slice_max_steps=8, rng_seed=0, verbose=True, warmup_only=False, warmup_result=None, **kwargs)

   NUTS (BlackJAX), starting from the model's current parameters.

   :param int num_warmup: Length of warmup.
   :param int num_samples: Length of production.
   :param float initial_step_size: Starting step size for adaptation.
   :param int max_tree_depth: At most :math:`2^d - 1` leapfrog steps per
      sample.
   :param float target_acceptance: Target of the step-size adaptation.
   :param bool is_mass_matrix_diagonal: Diagonal (default) or dense window
      adaptation.
   :param initial_inverse_mass_matrix: A fixed diagonal inverse mass matrix;
      only the step size is adapted.
   :param dict whiten_gmrf: ``{name: lambda}``, GMRF whitening, with the
      same dimensionless ``lambda`` as the ``GMRFPrior``.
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
   :param float init_jitter: Experimental: start at the reference plus this
      times a standard normal in the sampling coordinates.
   :param slice_moves: Experimental: ``True``, a dict from
      :py:func:`make_slice_patterns`, or an ``(n, ndim)`` array of physical
      directions. Interleaves exact 1-D slice updates of the physical
      posterior along randomly chosen collective directions with NUTS
      (``slice_patterns_per_sweep`` per sweep, every ``slice_every``
      iterations; stepping-out with ``slice_max_steps`` steps of
      ``slice_width``). The result then holds ``slice_moves``,
      ``slice_pattern_index`` and ``slice_pattern_labels``.
   :param bool center_at_init: Centre the coordinates and the likelihood on
      the model's current parameters (set them to the MAP first).
   :param bool warmup_only: Return after warmup.
   :param dict warmup_result: Start production from a previous warmup (its
      state, step size, mass matrix, random key and centring point).
   :returns: ``(result, seconds)``. After production, ``result`` holds
      ``samples`` (physical, ``(num_samples, ndim)``), ``log_posterior``
      (sampler coordinates, relative to the centring point), ``step_size``,
      ``inverse_mass_matrix``, ``acceptance_rate``, ``num_steps``,
      ``divergences``, ``tree_depth_saturation``, ``u_ref`` and
      ``lnp_offset``. After warmup only, it holds ``step_size``,
      ``inverse_mass_matrix``, ``last_state``, ``warmup_info``, ``rng_key``,
      ``constrain_fn``, ``u_ref``, ``lnp_offset`` and the sampling transforms
      (``whiten_gmrf``, ``mass_chol``, ``shared_coupling``,
      ``coarse_correction``).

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

.. py:function:: compare_chains(chains, model, observations=None, sps=None, spatial_priors=None, regions=None, n_eval=50, separation=5.0, rhat_threshold=1.05, n_show=12, verbose=True)

   Detect chains that settled in different posterior regions. Per chain:
   regional means of every free spatial parameter (default core / mid / outer
   annuli), and with ``observations`` and ``sps`` the physical log-posterior
   and the bijection log-Jacobian on ``n_eval`` draws. Chains separated by
   more than ``separation`` pooled standard deviations on any summary fall
   into different groups; more than one group means the pooled draws are not
   a posterior sample.

   :returns: A dict with ``summaries``, ``chain_means``, ``chain_sds``,
      ``max_separation``, ``rhat``, ``groups``, ``multimodal`` and
      ``flagged``.

.. py:function:: split_rhat(draws)

   Rank-normalized split :math:`\hat R` (bulk and tail, maximum) of a scalar
   summary, ``draws`` of shape ``(n_chains, n_draws)``.

``spased.fitting.fitting``
----------------------------

.. py:module:: spased.fitting.fitting

.. py:function:: fit_model(observations, model, sps, lnprobfn=lnprobfn, optimize=False, emcee=False, nested_sampler="", jax_hmc=False, **kwargs)

   Prospector's dispatcher. With ``jax_hmc=True`` it forwards ``**kwargs`` to
   :py:func:`~spased.fitting.jax_sampling.run_jax_nuts` and returns
   ``{"optimization": ..., "sampling": (result, seconds)}``. The other
   options are for 1D models.
