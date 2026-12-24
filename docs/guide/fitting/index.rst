Fitting
=======

Start by checking whether one spectrum can explain the total fluxes. Then use
that fit to place the light on the grid, let the sampler adapt to the
resolved scene, inspect the adaptation, and sample. The five calls below come
from :py:mod:`spased.fitting`. Each saves a result in the work directory. Its
``report()`` shows what the stage found and whether it is ready to continue.

.. list-table::
   :header-rows: 1
   :widths: 6 30 64

   * -
     - Call
     - What it does
   * - 1
     - ``prepare_model(obs, model=..., emulator=..., config=...)``
     - validates the data and model, builds and validates the photometry
       emulator per band, measures the integrated photometry, and checks what
       the sampler needs before any GPU time; shows the model at a glance
   * - 2
     - ``fit_integrated(prepared)``
     - nested sampling of the one-zone (integrated) model: a model check and
       the source of starting values (``source=None`` skips it)
   * - 3
     - ``initialize_model(prepared, integrated)``
     - the best integrated sample lifted to the grid, amplitude maps fitted to
       the images (or ``method="custom"`` with arrays from the notebook);
       every start is kept with its provenance
   * - 4
     - ``warmup(initial)``
     - the sampler adapts (ladder, metrics, step sizes) and freezes; inspect it
       before production
   * - 5
     - ``fit(adapted)``
     - production with the frozen settings: the sampler explores, then many
       chains sample the posterior; the samples and, quantity by
       quantity, what they support

.. code-block:: python

   from spased.fitting import (FitConfig, ScienceConfig, InferenceConfig, ExecutionConfig,
                               prepare_model, fit_integrated, initialize_model, warmup, fit)

   config = FitConfig(
       science=ScienceConfig(report_quantities=["log_mass_formed", "mw_age"]),
       inference=InferenceConfig.load_default(),        # or .load("inference.yaml")
       execution=ExecutionConfig(workdir="my_fit", max_call_minutes=180))
   prepared = prepare_model(obs, model=model, emulator="build", config=config)
   integrated = fit_integrated(prepared)
   initial = initialize_model(prepared, integrated)
   adapted = warmup(initial)
   adapted.report()                 # the adaptation, before spending time on production
   posterior = fit(adapted)
   posterior.report()

The configuration has three layers. :py:class:`~spased.fitting.ScienceConfig`
holds what is fitted and reported (the integrated photometry's error floor,
one-zone priors, the named quantities and map fields).
:py:class:`~spased.fitting.InferenceConfig` holds every numerical choice of the
methods, from the packaged, commented ``inference.default.yaml``, and the seed;
each value states its source. :py:class:`~spased.fitting.ExecutionConfig`
holds the work directory, time allowances, checkpoint and storage cadence and
device memory options. If a science or inference input of a stage changes,
its previous outputs and the affected later stages go into ``revisions/``;
execution settings never start a revision. :doc:`saving` explains how to pick
up a fit.

From total light to a starting scene
------------------------------------

Stage 1 measures the integrated photometry and can build or load an emulator
for the resolved fit. Use ``emulator="none"`` for the full spectral model.
Stage 2 uses the full model by default even if you built an emulator for the
images. With ``fit_integrated(prepared, use_emulator=True)`` it can use a
compatible emulator. The result's ``forward_model`` records the choice.

Stage 3 starts with the saved integrated draw of highest finite likelihood.
Shared values carry over and the population fields start uniform. A total
luminosity or mass is divided among the pixels in linear units. For a
:doc:`point source </guide/initialization/point_source>` the total stays
with the source. Image refinement then fits the free amplitude maps and
free source parameters. Inspect ``initial.plot_thumbnails()`` to see where
the model placed the light.

If you already have a stellar mass map, you can keep its shape while
letting stage 3 refine another amplitude. For example, in a host fit with
a free per-pixel AGN luminosity::

   initial = initialize_model(prepared, integrated,
                              custom_init_map={"logmass": logmass_map},
                              refine_fields=["log_lagn_5500"])

``custom_init_map`` replaces only the named free parameters before
refinement. Use ``method="custom", init_values=...`` for a complete
starting scene, or ``method="configured"`` to start from the values in
``params``. Both work if you skipped stage 2.

``refine_fields`` narrows the first step only: by default every free parameter
is then optimized together. ``refine="amplitudes"`` stops after the first step.

What to read after warmup
-------------------------

``adapted.report()`` shows the adaptation rounds (rungs, the communication
barrier Lambda, acceptance, numerical rejections, cost), the traces of the
named quantities at full likelihood through every round, the ladder, and the
maps, images and SED of the state the sampler held when it froze. A trend in
the traces that continues into the last round means the frozen settings were
learned from states still relaxing: that is worth knowing before production.
:doc:`nrpt` explains the sampler and how to read its records.

What a fit supports
-------------------

``posterior.report()`` starts with the overall status and one row per named
quantity: the median and 16–84% interval, the effective sample size (ESS),
and whether the quantity's correlation time is *resolved*. A fit can support
some quantities and leave others unresolved: the position of a quasar can be
well sampled while the stellar age is not. An unresolved quantity's ESS is an
upper bound; how many effective samples a question needs is yours to decide.
Then come the corner plot, median and uncertainty maps, posterior-predicted
images, the SED, the production traces and the sampler's diagnostics.

More sweeps continue the same chains, ``fit(adapted, n_production=4096)``;
another start or seed runs alongside, ``warmup(initial, start=1,
run="second")``, and :py:func:`~spased.fitting.compare_runs` compares the two
fits quantity by quantity without pooling them. Agreement between runs does
not prove that nothing was missed, and disagreement does not by itself
establish separate solutions. :doc:`/guide/results/index` shows how to use the
samples.

.. toctree::
   :maxdepth: 1

   nrpt

Local fitting tools (diagnostics)
---------------------------------

The local tools below remain for diagnostics and comparison. NUTS does not
move between separate posterior regions, so they do not replace the
workflow:

.. list-table::
   :header-rows: 1
   :widths: 6 34 60

   * -
     - Call
     - What it does
   * - 1
     - :doc:`run_multistart_optimize <map>`
     - finds the best fit (the MAP) from several starting points
   * - 2
     - :doc:`prepare_sampling <preparing>`
     - builds the coordinates in which a local sampler moves
   * - 3
     - :doc:`run_jax_nuts(..., warmup_only=True) <warmup>`
     - tunes a chain; ``compare_chains`` checks chains
   * - 4
     - :doc:`run_jax_nuts(..., warmup_result=...) <production>`
     - draws samples of one region, in chunks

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

   model.verbose = 2          # or Model(..., verbose=2)
   ms = run_multistart_optimize(obs, model, sm, spatial_priors=spatial_priors)
   prep = prepare_sampling(obs, model, sm, ms, spatial_priors=spatial_priors,
                           verbose=1)        # an explicit argument overrides it

``initialize_logmass_from_image`` runs before the model exists and takes its
own ``verbose`` (default 1).

Checks before fitting
---------------------

Two functions are worth running whenever you set up a new fit.
:py:func:`~spased.fitting.diagnostics.profile_forward_model` times each
stage of one model evaluation:

.. code-block:: python

   timings = profile_forward_model(model, obs, sm)

Each sample of the posterior needs many evaluations of the model and its
gradient, so even small per-call costs add up; the profile shows where the
time goes, often the spectral model and the PSF convolutions of the largest
images. :doc:`/guide/tips/speed` lists what to do about it.

:py:func:`~spased.fitting.diagnostics.diagnose_posterior` evaluates the
log-posterior and its gradient at the starting point and prints the prior,
likelihood and spatial-prior terms, the gradient of each parameter, and the
:math:`\chi^2` of each image:

.. code-block:: python

   info = diagnose_posterior(model, obs, sm, spatial_priors=spatial_priors)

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
