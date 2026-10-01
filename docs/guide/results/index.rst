Exploring and plotting the results
==================================

The sampler returns ``result["samples"]``, an array of shape
``(n_samples, ndim)`` in physical units, with the layout of
``model.theta_index``. These pages show how to turn it into parameter maps,
derived quantities such as star formation rates, model images and residuals,
and the spectra of pixels and apertures. With several posterior regions
(:doc:`/guide/fitting/warmup`), do all of this for each region separately.

.. toctree::
   :maxdepth: 1

   maps
   derived
   images
   seds
   checks
