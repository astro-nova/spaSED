Running the fit
===============

A fit has three stages: find the maximum a posteriori (MAP) point, estimate a
per-pixel mass matrix there, and sample the posterior with NUTS preconditioned
by that mass matrix. Before the first stage, two quick checks catch most
set-up problems. This page goes through all of it; the methods behind each
stage are described in :doc:`/review/optimization`,
:doc:`/review/preconditioning` and :doc:`/review/sampling`.

Everything below assumes the objects from the previous pages: ``obs_list``,
the spectral model ``sm``, the scene model ``model`` and the list
``spatial_priors``.

Checks before fitting
---------------------

Two functions are worth running whenever you set up a new fit.
:py:func:`~prospect.fitting.diagnostics.profile_forward_model` times each
stage of one model evaluation:

.. code-block:: python

   timings = profile_forward_model(model, obs_list, sm)

.. code-block:: text

   === Forward Model Profile ===
     Grid: 40x40 = 1600 pixels, 5 observations
     Averaged over 3 calls (after 1 warmup call)

     spectral_model_evaluate (jit)       ...
     spectral_model_to_photometry (jit)  ...
     obs0_psf_convolve                   ...
     obs0_rebin                          ...
     ...
     full_forward_model                  ...

Each NUTS sample needs many gradient evaluations, so even small per-call costs
add up; the profile shows where the time goes (often the spectral model and
the PSF convolutions of the largest images). :doc:`tips` lists what to do
about it.

:py:func:`~prospect.fitting.diagnostics.diagnose_posterior` evaluates the
log-posterior and its gradient at a point (by default the starting point) and
prints the prior, likelihood and spatial-prior terms, the gradient norm of
each parameter, and the :math:`\chi^2` of each image:

.. code-block:: python

   info = diagnose_posterior(model, obs_list, sm, spatial_priors=spatial_priors)

At the starting point the log-posterior should be finite, no gradients should
be non-finite, and the reduced :math:`\chi^2` of each image should be large
but not absurd. Common problems and their usual causes:

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Symptom
     - Diagnosis
     - Fix
   * - non-finite log-posterior
     - parameters outside their prior bounds, or bad data
     - move ``init`` values inside the bounds; check masks and uncertainties
   * - non-finite gradients
     - NaN or Inf in the model or data
     - check for zero uncertainties and extreme parameter values
   * - reduced :math:`\chi^2` of :math:`10^4` or more
     - a unit problem
     - check the zeropoints and flux units of each image
   * - one image with a much larger :math:`\chi^2` than the others
     - a problem with that band
     - check its zeropoint, PSF, filter and footprint
   * - one parameter dominates the gradient
     - that parameter will set the step size
     - check units, scaling, bounds and preconditioning before changing priors

The MAP
-------

:py:func:`~prospect.fitting.jax_sampling.run_jax_optimize` finds the MAP with
L-BFGS-B on exact JAX gradients:

.. code-block:: python

   map_result, t_map = run_jax_optimize(obs_list, model, sm, spatial_priors=spatial_priors,
                                        maxiter=10000, tol=1e-4, n_recenter=5)
   model.set_parameters(map_result["theta_map"])

The optimiser works on a log-posterior that is re-centred on its current best
point, and it restarts from each new best point up to ``n_recenter`` times.
This is what lets it actually reach the mode: L-BFGS-B's stopping rule is
relative to the size of the objective, and near the mode the re-centred
objective is of order one, so ``tol`` becomes an effective absolute tolerance
(:doc:`/review/optimization` explains why). The printout reports the gain in
log-posterior of each stage; the ladder stops early once a stage gains less
than ``recenter_min_gain`` (default 1), so a generous ``n_recenter`` costs
little. ``maxiter`` is per stage.

The result is a dictionary with:

``theta_map``
   The MAP in physical units.
``u_map``
   The MAP in the unconstrained coordinates used by the sampler, which the
   mass-matrix estimators take.
``log_posterior``
   The absolute log-posterior at the MAP, comparable between runs of the same
   model and data.
``success``, ``message``, ``n_iter``, ``n_fev``, ``history``
   Convergence information from the optimiser.

Setting the model's parameters to the MAP matters: the sampler centres its
coordinates on the model's current parameters, and the MAP is the best
reference point.

The MAP is also a good moment to look at the fit before spending time on
sampling. Run ``diagnose_posterior`` at ``theta=map_result["theta_map"]``.
Per-band mean squared standardized residuals near one are a useful check,
not an exact degrees-of-freedom test for a regularized scene. Look at the
residual images (:doc:`results`) for structure, such as a PSF mismatch around
a bright nucleus or a misaligned band.

Read ``success`` and ``message`` alongside objective gains and gradients;
an iteration limit or tiny objective change is not proof of a good optimum.
For a new model, try more than one plausible starting SFH, dust level and
AGN amplitude. Compare posterior values only for the same likelihood and
priors, and inspect whether different starts give different physical
solutions. A better local MAP does not establish that MCMC will find every
posterior mode.

The mass matrix
---------------

Within one pixel, mass, age, dust and metallicity are strongly correlated,
and NUTS mixes slowly through such degeneracies unless it knows about them. A
per-pixel block mass matrix, estimated from the curvature of the posterior at
the MAP, captures them:

.. code-block:: python

   mass_chol, inv_blocks, gn_info = estimate_gn_block_diag_imm_fast(
       obs_list, model, sm, u_map=map_result["u_map"], spatial_priors=spatial_priors)
   print("near-singular blocks:", gn_info["n_jittered"])

:py:func:`~prospect.fitting.jax_sampling.estimate_gn_block_diag_imm_fast`
computes, for every pixel, the Gauss–Newton curvature of the posterior with
respect to that pixel's parameters (exactly, for the data term), adds the
curvature of the parameter priors and the GMRF, and returns the Cholesky
factors of these blocks as ``mass_chol``, with shape ``(n_pix, k, k)`` for
``k`` parameter values per pixel. It needs only one backward pass through the
model per filter, so it is cheap even for large grids.

``gn_info["n_jittered"]`` counts blocks that were nearly singular and needed a
small diagonal addition to factorise; it should be close to zero. The
reference implementation
:py:func:`~prospect.fitting.jax_sampling.estimate_gn_block_diag_imm` computes
the same blocks by brute force; when you first use the fast estimator on a new
kind of set-up, it is worth comparing the two once on a small grid
(``np.allclose(chol_fast, chol_slow, rtol=1e-3)``). If the one-time
spatial-response step of the fast estimator runs out of memory, lower
``w_chunk``.

Checking the preconditioner
~~~~~~~~~~~~~~~~~~~~~~~~~~~

:py:func:`~prospect.fitting.jax_sampling.assess_inverse_mass_matrix` measures
how well a mass matrix conditions the posterior at the MAP, which is a quick
way to compare choices before a long run. Pass exactly the reparameterisations
you intend to sample with; with ``mass_chol``, the sampler's own mass matrix
is the identity:

.. code-block:: python

   from prospect.fitting.jax_sampling import assess_inverse_mass_matrix

   check = assess_inverse_mass_matrix(obs_list, model, sm, np.ones(model.ndim),
                                      u_map=map_result["u_map"], spatial_priors=spatial_priors,
                                      mass_chol=mass_chol)

It reports the condition number of the preconditioned curvature and the NUTS
tree depth it implies, with a short interpretation. A condition number below
about 100 (an implied tree depth of 5 or less) means NUTS should mix well. A
negative smallest eigenvalue means the MAP is not converged: go back and
optimise further.

Sampling
--------

:py:func:`~prospect.fitting.jax_sampling.run_jax_nuts` runs the sampler.
Warming up and sampling in two calls lets you check the adapted step size
before the long run:

.. code-block:: python

   warmup, t_warm = run_jax_nuts(obs_list, model, sm, spatial_priors=spatial_priors,
                                 mass_chol=mass_chol, initial_step_size=0.1,
                                 num_warmup=500, max_tree_depth=8, warmup_only=True)
   print(f"step size {float(warmup['step_size']):.2e}, warmup took {t_warm / 60:.1f} min")

   result, t_prod = run_jax_nuts(obs_list, model, sm, spatial_priors=spatial_priors,
                                 mass_chol=mass_chol, warmup_result=warmup,
                                 num_samples=2000, max_tree_depth=8)

A single call without ``warmup_only`` does both. With ``mass_chol``, warmup
adapts only the step size, because the mass matrix is already in the right
scale; that is also why the initial step size can start as large as 0.1.
Without ``mass_chol``, warmup uses BlackJAX's window adaptation to learn a
diagonal mass matrix as well.

The most useful arguments are:

.. list-table::
   :header-rows: 1
   :widths: 28 14 58

   * - Argument
     - Default
     - Meaning
   * - ``num_warmup``, ``num_samples``
     - 500, 1000
     - Lengths of warmup and production.
   * - ``max_tree_depth``
     - 10
     - Each NUTS trajectory has at most :math:`2^{d}-1` leapfrog steps. With a
       good mass matrix, 8 is usually enough and caps the cost of a sample.
   * - ``target_acceptance``
     - 0.8
     - Target mean acceptance for step-size adaptation. Lower values (0.65)
       give larger steps; raise it if there are divergences.
   * - ``initial_step_size``
     - 0.01
     - Starting step size for adaptation; 0.1 with ``mass_chol``.
   * - ``mass_chol``
     - None
     - Per-pixel block preconditioner from the estimator above.
   * - ``adapt_imm_with_mass_chol``
     - False
     - Also learn a diagonal mass matrix on top of ``mass_chol`` during
       warmup (see below).
   * - ``whiten_gmrf``
     - None
     - Sample GMRF-smoothed parameters in whitened coordinates (see below).
   * - ``center_at_init``
     - True
     - Centre the sampling coordinates on the model's current parameters,
       which should be the MAP. Keep it on (:doc:`/review/precision`).
   * - ``rng_seed``
     - 0
     - Random seed.
   * - ``warmup_only``, ``warmup_result``
     - False, None
     - Split warmup and production into two calls.

The result is a dictionary:

``samples``
   Shape ``(num_samples, ndim)``, in physical units.
``log_posterior``
   The log-posterior of each sample, in the sampler's coordinates and relative
   to the centring point; add ``result["lnp_offset"]`` for absolute values.
``acceptance_rate``, ``num_steps``, ``divergences``
   Per-sample NUTS diagnostics.
``tree_depth_saturation``
   The fraction of samples whose trajectory hit ``max_tree_depth``.
``step_size``, ``inverse_mass_matrix``
   The adapted values.

What to check after sampling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   print(f"{result['divergences'].sum()} divergences, "
         f"mean acceptance {result['acceptance_rate'].mean():.2f}, "
         f"tree-depth saturation {result['tree_depth_saturation']:.0%}, "
         f"mean steps/sample {result['num_steps'].mean():.0f}")

* **Acceptance** should be near the target.
* **Divergences** warrant investigation, even if few. Examine where they
  occur, try higher ``target_acceptance`` (for example 0.9) with a new warmup,
  and check bounds and parameterization. More production draws do not fix
  biased exploration.
* **Tree-depth saturation** signals truncated trajectories and possible
  inefficiency. At the library's 20% warning threshold, inspect the
  preconditioner, whitening, and ESS per unit time. A larger depth can help
  if otherwise healthy trajectories need more steps, but increases cost;
  saturation alone does not prove bias or lack of movement.
* **A very small adapted step size** (below about 1e-3) points the same way.
  ``diagnose_posterior`` shows which parameter group has the largest
  gradients. Check scaling and preconditioning first; changing a prior or
  fixing a parameter changes the scientific model and needs justification.

These distinctions follow the general
`HMC diagnostic guidance <https://mc-stan.org/docs/cmdstan-guide/diagnose_utility.html>`_.
Acceptance, divergence counts and tree depth do not replace convergence
checks across chains (:doc:`results`).

Convergence statistics (R-hat, effective sample size) are not built in; they
come from running several chains, as described in :doc:`results`.

Whitening the GMRF
------------------

With strong smoothing, the GMRF prior couples each parameter across the whole
grid, and the per-pixel blocks cannot capture that coupling.
``whiten_gmrf={name: λ}`` samples those parameters in a transformed basis (a
2D discrete cosine transform) in which the GMRF prior is diagonal. The
:math:`\lambda` values must match the ``GMRFPrior``. It combines with
``mass_chol``, and the mass matrix is then estimated without the GMRF term,
since the whitening already accounts for it:

.. code-block:: python

   smoothing = {"logmass": 750, "logzsol": 200, "logsfr_ratios": 600}
   spatial_priors = [GMRFPrior(smoothing=smoothing)]

   mass_chol, _, _ = estimate_gn_block_diag_imm_fast(
       obs_list, model, sm, u_map=map_result["u_map"], spatial_priors=spatial_priors,
       add_gmrf_diag=False)                          # keep parameter-prior and bijection terms
   result, _ = run_jax_nuts(obs_list, model, sm, spatial_priors=spatial_priors,
                            mass_chol=mass_chol, whiten_gmrf=smoothing,
                            num_warmup=500, num_samples=2000, max_tree_depth=8)

Whitening works best for parameters with unbounded priors (``Normal`` or
``StudentT``). With a bounded prior, a sigmoid sits between the whitened
coordinates and the physical map, the decorrelation is only approximate, and a
warning says so; the posterior is still sampled correctly. Whether whitening
helps is easy to check with ``assess_inverse_mass_matrix`` (pass the same
``whiten_gmrf``).

These transforms are changes of coordinates only. They affect how efficiently
the sampler explores, never the posterior itself.

Learning a diagonal on top of the blocks
----------------------------------------

With ``adapt_imm_with_mass_chol=True``, warmup runs the full window adaptation
on top of the ``mass_chol`` reparameterisation, learning a diagonal mass
matrix in the transformed coordinates. This absorbs scaling the per-pixel
blocks miss, for example directions that are much wider than their curvature
at the MAP suggests. It needs a warmup long enough for the variance estimates
to settle.

Precision
---------

The fit runs in single precision (float32) by default, which is what fits in
GPU memory for realistic grids. Three measures keep float32 accurate enough
for NUTS, and all are on by default: the matrix products in the model use full
float32 precision rather than the reduced-precision mode of recent GPUs, the
log-posterior is evaluated relative to the MAP (``center_at_init``), and the
``error_floor`` of the images caps the signal-to-noise of each pixel.
:doc:`/review/precision` explains each of these. Double precision is available
by enabling it at the top of your script, before importing the model, at
about twice the memory:

.. code-block:: python

   import jax
   jax.config.update("jax_enable_x64", True)
   # ... then import prospect

Several chains and reusing warmup
---------------------------------

The production call takes its random key from ``warmup_result``, so two
production runs from the same warmup give identical chains. For independent
chains, run separate warmups with different ``rng_seed`` values, which also
gives each chain its own adaptation and is the better test of convergence.
Keep the model, observations and reparameterisation arguments unchanged
between a warmup and its production run: the log-posterior is rebuilt from
them, and nothing checks that they still match. The centring point is stored
in ``warmup_result`` and reused automatically, so do not change
``model.theta`` in between either (the stored point takes precedence anyway).

For example, using the same MAP and preconditioner but separate adaptation:

.. code-block:: python

   results = []
   for seed in (11, 22, 33, 44):
       model.set_parameters(map_result["theta_map"])
       chain, _ = run_jax_nuts(
           obs_list, model, sm, spatial_priors=spatial_priors,
           mass_chol=mass_chol, rng_seed=seed,
           num_warmup=500, num_samples=2000, max_tree_depth=8)
       results.append(chain)

These runs test reproducibility around one starting solution. For possible
multiple modes, also use distinct plausible starts with preconditioners
appropriate to those starts. Do not flatten the chain axis before computing
R-hat. Warmup samples are not included in ``result["samples"]``.

Reusing a warmup is not continuation from the last production sample: the
production result does not expose the final sampler state and random key
required for exact continuation. Choose the production length accordingly;
do not concatenate repeated production calls from the same warmup as though
they were new draws.

Saving the results
------------------

The result dictionaries hold numpy arrays. A simple way to keep a fit is to
save the samples, diagnostics and MAP together with the parameter layout:

.. code-block:: python

   np.savez("fit.npz", samples=result["samples"], log_posterior=result["log_posterior"],
            lnp_offset=result["lnp_offset"], divergences=result["divergences"],
            acceptance_rate=result["acceptance_rate"], num_steps=result["num_steps"],
            theta_map=map_result["theta_map"], mass_chol=mass_chol)

Rebuilding the same ``model`` (from the same script) then recovers
``theta_index`` for reading the samples back.
Keep the configuration script, package revision, emulator/table versions,
filter definitions, masks, PSFs, priors, seeds and sampling settings with the
arrays. This archive is an analysis product, not a resumable sampler checkpoint.

Other samplers
--------------

:py:func:`~prospect.fitting.fitting.fit_model` with ``jax_hmc=True`` forwards
to ``run_jax_nuts``, for compatibility with Prospector scripts; calling the
functions above directly is clearer. The ensemble and nested samplers of
Prospector (emcee, dynesty) do not work with the scene model, and scale poorly
to its dimensions anyway.

The next page describes what to do with the samples (:doc:`results`).
