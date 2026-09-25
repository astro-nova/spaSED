The fitting workflow
====================

*Where we are:* the previous chapters covered the
:doc:`forward model <forward_model>`, the :doc:`priors <priors>`, the
:doc:`sampler <sampling>`, and the :doc:`geometry <geometry>`. This
chapter puts them together into the recommended end-to-end sequence,
with the diagnostics to run at each step. The same sequence in compact
code form is in the :doc:`quickstart </usage>`.

Step 0 — prepare the data
-------------------------

Each photometric band becomes one
:py:class:`~prospect.observation.image_observation.ImageObservation`.
Before constructing them:

* *Common footprint.* Cut out every image so that it covers the same
  patch of sky as the model grid. The resampling operator works from
  array shapes, not world coordinates (:doc:`forward_model`), so
  footprint consistency is your responsibility. There is no WCS
  handling anywhere in the pipeline.
* *Rebinned data.* If you want to fit an image at a different pixel
  scale than its native one, resample the image and its PSF together
  with :py:func:`~prospect.models.jax_scene_model.rebin_to_pixel_scale`
  — it uses the same exact area-overlap operator as the forward model,
  keeps the PSF odd-sized (avoiding a half-pixel convolution shift),
  and returns the *realised* pixel scale, which is what you should pass
  to the observation (the requested scale is generally not achievable
  exactly on an integer-sized array).
* *Units.* Fluxes and uncertainties should be in maggies. If your data
  are in counts, pass the AB ``zeropoint`` and the conversion happens
  at construction. This matters doubly if you later use the flux-based
  mass initialization (Step 2).
* *Masks.* The constructor takes ``True`` = bad pixel and stores the
  inverse; everything downstream uses ``True`` = good.
* *Error floor.* Set ``error_floor=0.01``–``0.02`` to encode the
  emulator's ~1% accuracy; this also protects float32 sampling
  (:doc:`geometry`).
* *PSFs.* Supply each band's PSF on that band's pixel grid (or
  supersampled, with ``psf_supersampling``); it is rescaled to the
  model grid at construction. Prefer odd-sized kernels.

Finally, call ``obs.rectify()`` on every observation. It validates
shapes, auto-masks non-finite pixels and non-positive uncertainties,
and checks the PSF normalization.
:py:func:`~prospect.fitting.fitting.fit_model` does this for you, but
if you drive the pipeline directly (as below), it is your call to make.

Step 1 — configure the scene
----------------------------

Define the model grid and the parameter specifications, shared and
spatial (:doc:`forward_model` explains the split):

.. code-block:: python

   from prospect.models import JaxSceneModel, PixelGrid, priors

   grid = PixelGrid(n_x=87, n_y=87, pixel_scale=0.0494)

   shared = {
       "zred": {"N": 1, "isfree": False, "init": 0.05},
   }
   spatial = {
       "logmass":       {"N": 1, "isfree": True, "init": 8.0,
                         "prior": priors.Uniform(mini=4.0, maxi=12.0)},
       "logzsol":       {"N": 1, "isfree": True, "init": -0.3,
                         "prior": priors.Uniform(mini=-1.98, maxi=0.19)},
       "dust2":         {"N": 1, "isfree": True, "init": 0.3,
                         "prior": priors.Uniform(mini=0.0, maxi=4.0)},
       "logsfr_ratios": {"N": 6, "isfree": True, "init": 0.0,
                         "prior": priors.Uniform(mini=-5.0, maxi=5.0)},
   }

Keep in mind that per-pixel priors enter the 2D posterior through their
bounds (:doc:`priors`), and that any emulator input left undeclared
silently defaults to ``transform(0.0)`` (:doc:`forward_model`) — so
declare AGN and dust parameters explicitly even when fixing them.

Step 2 — initialize the mass map
--------------------------------

A spatially reasonable starting point saves a lot of optimizer time.
:py:func:`~prospect.models.initialization.initialize_logmass_from_image`
fits a 2D Sersic profile to a reference band, converts the total flux
to a total stellar mass (distance modulus plus a band-dependent
mass-to-light ratio from Bell et al. 2003), and distributes it over the
model grid following the profile:

.. code-block:: python

   from prospect.models import initialize_logmass_from_image

   logmass_map, logmass_flat, sersic = initialize_logmass_from_image(
       ref_obs, grid, band="H", zred=0.05)
   spatial["logmass"]["init"] = logmass_flat

   model = JaxSceneModel(shared, spatial, grid)

This is a rough initialization, not a measurement — there is no
K-correction, the solar absolute magnitude is band-independent, and the
Sersic fit ignores the uncertainty map — but it only needs to land the
optimizer in the right basin. Details and caveats:
:doc:`/modules/initialization`.

Step 3 — spatial priors
-----------------------

Choose smoothing strengths from the pixel-to-pixel roughness you
consider plausible (:doc:`priors`; :math:`\lambda = 1/\sigma^2`):

.. code-block:: python

   from prospect.models.spatial_priors import GMRFPrior, SpatialPriorSet

   gmrf = GMRFPrior(smoothing={"logmass": 500.0, "logzsol": 500.0,
                               "dust2": 500.0, "logsfr_ratios": 500.0})
   spatial_priors = SpatialPriorSet([gmrf])

Step 4 — check the posterior before optimizing
----------------------------------------------

:py:func:`~prospect.fitting.diagnostics.diagnose_posterior` evaluates
the posterior and its gradient at the current point and prints a
readable report — which parameter groups are out of bounds, whether any
gradients are non-finite, per-observation chi-squared values. It is a
cheap way to catch configuration mistakes before they cost GPU time.
(:py:func:`~prospect.fitting.diagnostics.profile_forward_model` is the
equivalent check for speed, timing each pipeline stage.)

Step 5 — MAP optimization
-------------------------

.. code-block:: python

   from prospect.fitting.jax_sampling import run_jax_optimize

   opt_result, t_opt = run_jax_optimize(
       obs_list, model, sps,
       spatial_priors=spatial_priors,
       method="L-BFGS-B", maxiter=10000, tol=1e-4,
       n_recenter=1,
   )
   model.set_parameters(opt_result["theta_map"])

The last line matters: it makes the MAP the model's current state, so
the sampler's centering reference (:doc:`geometry`) is the mode. Check
``opt_result["success"]`` and the printed per-stage gains; if the last
re-centering stage still gained a lot, raise ``n_recenter`` and let
``recenter_min_gain`` stop the ladder. Note that ``opt_result["u_map"]``
(not ``scipy_result.x``, which lives in stage-local centered
coordinates) is the mode in unconstrained space — the estimators in the
next step want it.

Step 6 — estimate the preconditioner
------------------------------------

For real fits, use the fast Gauss–Newton block estimator
(:doc:`sampling`):

.. code-block:: python

   from prospect.fitting.jax_sampling import estimate_gn_block_diag_imm_fast

   mass_chol, inv_blocks, gn_info = estimate_gn_block_diag_imm_fast(
       obs_list, model, sps,
       u_map=opt_result["u_map"],
       spatial_priors=spatial_priors,
       add_prior_diag=True,        # set add_gmrf_diag=False if whitening
       add_bijection_diag=True,
       w_chunk=512,
   )

Check ``gn_info["n_jittered"]`` — it counts blocks that needed jitter
to factorize and should be near zero. If you whiten a parameter
(``whiten_gmrf``), drop the GMRF diagonal for it
(``add_gmrf_diag=False``) so the prior curvature is not counted twice,
but keep the bijection term. When you first adopt the fast estimator,
validate it once against
:py:func:`~prospect.fitting.jax_sampling.estimate_gn_block_diag_imm`
on a small grid.

Step 7 — assess the geometry
----------------------------

.. code-block:: python

   from prospect.fitting.jax_sampling import assess_inverse_mass_matrix
   import numpy as np

   assess_inverse_mass_matrix(
       obs_list, model, sps,
       inverse_mass_matrix=np.ones(model.ndim),
       u_map=opt_result["u_map"],
       spatial_priors=spatial_priors,
       mass_chol=mass_chol,          # match what you will pass to NUTS
       whiten_gmrf=None,
   )

Pass exactly the reparameterizations you intend to sample with, so the
check sees the same geometry NUTS will. The printed interpretation
covers the common cases; the summary numbers are the condition number
and the implied tree depth (:doc:`sampling`). A negative smallest
eigenvalue means the MAP is not converged — go back to Step 5.

Step 8 — warmup, then production
--------------------------------

The two-stage pattern lets you inspect the adaptation before the long
run, and reuses everything on resume:

.. code-block:: python

   from prospect.fitting import run_jax_nuts

   warmup, t_w = run_jax_nuts(
       obs_list, model, sps,
       spatial_priors=spatial_priors,
       mass_chol=mass_chol,
       adapt_imm_with_mass_chol=True,
       initial_step_size=0.1,     # the preconditioner sets the scale
       num_warmup=500,
       max_tree_depth=8,
       target_acceptance=0.65,
       warmup_only=True,
   )

   result, t_p = run_jax_nuts(
       obs_list, model, sps,
       spatial_priors=spatial_priors,
       mass_chol=mass_chol,
       warmup_result=warmup,
       num_samples=3000,
       max_tree_depth=8,
       target_acceptance=0.65,
   )

Between the two calls, do not modify the model, the observations, or
the reparameterization arguments — the log posterior is rebuilt from
them on resume and nothing checks that they still match. The stored
centering reference travels with ``warmup_result`` and takes precedence
over ``center_at_init``.

Step 9 — look at what came back
-------------------------------

``result["samples"]`` has shape ``(num_samples, ndim)`` and is already
in physical units. Useful patterns:

.. code-block:: python

   # a point estimate: the highest-posterior sample
   best = result["samples"][np.argmax(result["log_posterior"])]
   model.set_parameters(best)

   logmass_map = model.get_pixel_map("logmass")        # (n_y, n_x)
   sfh_cube    = model.get_pixel_map("logsfr_ratios")  # (n_y, n_x, 6)

   # model images for the same parameters
   predictions, _ = model.predict(model.theta, obs_list, sps)
   fine_images, _ = model.predict_model_grid(model.theta, obs_list, sps)

Per-pixel uncertainties come from doing the same reshape on sample
percentiles. ``result["log_posterior"]`` is relative to the centering
reference; add ``result["lnp_offset"]`` if you need absolute values
(for comparing separate runs, say). Note that samples are returned at
float32 precision even in x64 runs.

Step 10 — convergence and diagnostics
-------------------------------------

What the sampler itself reports:

* ``result["acceptance_rate"]`` — should hover near the target;
* ``result["divergences"]`` — occasional divergences are tolerable,
  clusters of them mean the geometry still has a problem
  (:doc:`geometry`);
* ``result["tree_depth_saturation"]`` — the fraction of trajectories
  hitting ``max_tree_depth``; above ~20% the run is doing maximal work
  for minimal movement, and the escalation path is float64 → whitening
  + ``mass_chol`` → a better MAP (:doc:`sampling`);
* ``result["num_steps"]`` — leapfrog steps per sample, the direct cost
  measure.

There are deliberately no built-in R-hat or effective-sample-size
routines; standard tools work directly on the returned array. For
example, with `arviz <https://python.arviz.org>`_, run a few chains
with different ``rng_seed`` values, stack them to
``(n_chains, num_samples, ndim)``, and compute ``arviz.rhat`` /
``arviz.ess`` on the parameters you care about (or on a subset — at
:math:`d \sim 10^4`, per-parameter diagnostics are usually inspected
for the map pixels of interest).

If things look wrong at any point,
:py:func:`~prospect.fitting.diagnostics.diagnose_posterior` (any
point, any time) and the warmup trace inside ``warmup["warmup_info"]``
are the first places to look; :doc:`/modules/diagnostics` describes
both.

.. admonition:: For the paper
   :class: tip

   * The methods section version of this chapter is a short paragraph:
     data preparation (native units to maggies, error floor, masks,
     PSF handling), Sersic-based mass initialization, L-BFGS-B MAP
     optimization with staged recentering, Gauss–Newton block
     preconditioning validated by the preconditioned condition number,
     NUTS warmup and production with the settings you used, and
     convergence evidence from multiple seeds (R-hat/ESS via standard
     tools).
   * Report the actual numbers: grid size, pixel scales per band,
     error floor, λ per parameter, warmup/production lengths, target
     acceptance, tree-depth cap, saturation fraction, divergence
     counts, wall-clock times and hardware.
