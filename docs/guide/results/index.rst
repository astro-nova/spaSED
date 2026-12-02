Exploring and plotting the results
==================================

Start with ``fit.report()``. For a completed six-stage fit it tells you
whether the relative probabilities of the regions are resolved. When they
are, use the weights for maps, spectra and derived quantities::

   if fit.complete:
       fit.plot_maps()
       fit.plot_thumbnails()
       posterior = fit.export()
       theta, weights = posterior["theta"], posterior["weight"]

The rows of ``theta`` are physical parameter vectors in the order given by
``model.theta_index``. For routines that expect equally weighted rows, use
``fit.export(equal_weight=True, n=500, seed=1)["theta"]``. If the region
probabilities are unresolved, ``fit.samples()`` can still give conditional
samples. Use ``fit.combined["conditional_leaf"]`` to keep the regions
separate when interpreting them.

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
