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
     - an amplitude (e.g. AGN emission) decays toward an off value away from
       a centre

They are passed to the model as a list, and their log-densities add; at most
one spatial prior may act on each parameter (checked when the model is
built):

.. code-block:: python

   from spased.priors import ContinuityPrior, RadialDecayPrior

   spatial_priors = [
       ContinuityPrior(pixel_sigma={"logmass": 0.1, "logzsol": 0.05, "tage": 0.3, "tau": 0.5}),
       RadialDecayPrior(r_scale=2.0, param_names=["fagn"], off_values={"fagn": 0.0}),
   ]
   model = Model(components, params, grid, spatial_priors=spatial_priors)

The pipeline stages read them from the model (``model.spatial_priors``).
Local diagnostics (``run_multistart_optimize``, ``prepare_sampling``,
``run_jax_nuts``) take the same list as ``spatial_priors=``.

.. toctree::
   :maxdepth: 1

   gmrf
   radial_agn
   custom

The mathematical details are in :doc:`/technical/spatial_priors/index`.
