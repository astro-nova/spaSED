Fitting
=======

A fit has four steps. Each is a separate function call, so that its output
can be looked at before the next, and each output can be saved:

.. list-table::
   :header-rows: 1
   :widths: 6 34 60

   * -
     - Call
     - What it does
   * - 1
     - :doc:`run_multistart_optimize <map>`
     - finds the best fit (the MAP) from several starting points, and lists
       the distinct solutions it found
   * - 2
     - :doc:`prepare_sampling <preparing>`
     - builds the coordinates in which the sampler moves, at the best fit, and
       lists the chains to run
   * - 3
     - :doc:`run_jax_nuts(..., warmup_only=True) <warmup>`
     - runs each chain until it has reached the typical posterior values and
       tuned its step size; ``compare_chains`` checks the chains
   * - 4
     - :doc:`run_jax_nuts(..., warmup_result=...) <production>`
     - draws the posterior samples, in chunks

.. note::

   Figure to add: a flowchart of the four calls, with what each returns.

.. toctree::
   :maxdepth: 1

   map
   preparing
   warmup
   production
   saving

The methods behind each step are described in
:doc:`/technical/fitting/index`.

How much is printed
-------------------

The fitting functions take a ``verbose`` argument with three levels:

* ``verbose=1`` (the default, also ``True``): progress bars and a short
  summary of each step;
* ``verbose=2`` (or ``"debug"``): the full diagnostics, such as one line per
  optimisation start, the internal estimates of ``prepare_sampling`` and the
  mass-matrix statistics of the sampler;
* ``verbose=0`` (or ``False``): nothing.

By default (``verbose=None``) each function uses the model's level, so it can
be set once for the whole fit:

.. code-block:: python

   model.verbose = 2          # or JaxSceneModel(..., verbose=2)
   ms = run_multistart_optimize(obs_list, model, sm, spatial_priors=spatial_priors)
   prep = prepare_sampling(obs_list, model, sm, ms, spatial_priors=spatial_priors,
                           verbose=1)        # an explicit argument overrides it

``initialize_logmass_from_image`` runs before the model exists and takes its
own ``verbose`` (default 1).

Checks before fitting
---------------------

Two functions are worth running whenever you set up a new fit.
:py:func:`~spased.fitting.diagnostics.profile_forward_model` times each
stage of one model evaluation:

.. code-block:: python

   timings = profile_forward_model(model, obs_list, sm)

Each sample of the posterior needs many evaluations of the model and its
gradient, so even small per-call costs add up; the profile shows where the
time goes, often the spectral model and the PSF convolutions of the largest
images. :doc:`/guide/tips/speed` lists what to do about it.

:py:func:`~spased.fitting.diagnostics.diagnose_posterior` evaluates the
log-posterior and its gradient at the starting point and prints the prior,
likelihood and spatial-prior terms, the gradient of each parameter, and the
:math:`\chi^2` of each image:

.. code-block:: python

   info = diagnose_posterior(model, obs_list, sm, spatial_priors=spatial_priors)

At the starting point the log-posterior should be finite, no gradient should
be infinite or NaN, and the reduced :math:`\chi^2` of each image should be
large but not absurd. Common problems and their usual causes:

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
