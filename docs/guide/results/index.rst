Exploring and plotting the results
==================================

Start with ``posterior.report()`` (the result of ``fit``). Its table says,
quantity by quantity, what the samples support: the median and 16–84%
interval, the effective sample size and whether the correlation time is
resolved. Then use the samples for maps, spectra and derived quantities::

   posterior.quantity_table()
   posterior.plot_maps()
   posterior.plot_thumbnails()
   out = posterior.export(quantities=["log_mass_formed"])
   theta = out["theta"]                     # equally weighted posterior states

The rows of ``theta`` are physical parameter vectors in the order given by
``model.theta_index``; ``out["provenance"]`` records the sampler, its
settings and the target. ``posterior.samples()`` also holds the per-sweep
traces of the named quantities. A quantity marked unresolved needs more
production (``fit(adapted, n_production=...)``) or independent runs before
its uncertainty can be read.

With the :doc:`physical-coordinate sampler </guide/fitting/nrpt>`, use the
cold production states and check their origins. A local NUTS run stores
its equal-weight draws in ``result["samples"]`` for the region it explored.
The pages below show how to interpret the maps and compare the predictions
with your data.

.. toctree::
   :maxdepth: 1

   maps
   derived
   images
   seds
   checks
