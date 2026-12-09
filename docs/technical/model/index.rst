The model
=========

The model has two layers. The *spatial model* places one spectrum on every
pixel of a model grid and turns the grid into predicted images; the
*spectral model* computes each pixel's spectrum from its parameters. The
choice of spectral components, their parameters and their physics are
described for users in :doc:`/guide/spectral/index`; these pages describe
the definitions, the conventions and their verification.

.. toctree::
   :maxdepth: 2

   spatial_model
   spectral_model
   stellar_population
   emission
