Spatial priors
==============

The priors on individual parameters (:doc:`/guide/initialization/parameters`)
act on each pixel separately. Spatial priors link the pixels to each other,
and they are the main regularisation of a fit: without them, faint pixels are
fitted almost independently and the maps become noisy; with them, each pixel
borrows information from its neighbours. Where the data are informative, the
likelihood dominates and the prior matters little; in faint outskirts, the
prior sets the map.

Two spatial priors are available:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Prior
     - What it expresses
   * - :doc:`gmrf`
     - neighbouring pixels have similar values of a parameter
   * - :doc:`radial_agn`
     - AGN emission comes from the nucleus

They are passed to the optimiser and the sampler as a list, and their
log-densities add:

.. code-block:: python

   from spased.priors import GMRFPrior, RadialAGNPrior

   spatial_priors = [
       GMRFPrior(smoothing={"logmass": 750, "logzsol": 200, "tage": 33, "tau": 46}),
       RadialAGNPrior(r_scale=2.0, param_names=["fagn"]),
   ]

The same list must be passed to every function that evaluates the posterior:
``run_multistart_optimize``, ``prepare_sampling``, ``run_jax_nuts`` and the
diagnostics.

.. toctree::
   :maxdepth: 1

   gmrf
   radial_agn
   custom

The mathematical details are in :doc:`/technical/spatial_priors/index`.
