Quickstart
==========

.. note::

   Placeholder. This page will be replaced by ``quickstart.ipynb``, rendered
   with its stored outputs: the fit of a TNG galaxy that appears in the paper,
   reproducing the paper's figure. The plan of the notebook is below; each cell
   is preceded by one to three sentences ending in a link to the section that
   explains it.

The galaxy is a TNG50 galaxy at :math:`z = 0.5`, observed in ten bands: CASTOR
UV, u and g, and Roman F087, F106, F129, F146, F158, F184 and F213, at two
pixel scales and with different PSFs. The model grid has 69 × 69 pixels of
0.05". The stars are exact FSPS spectra with a delayed-τ star formation
history; nebular emission, Calzetti dust and dust emission complete the
model. Five parameters vary from pixel to pixel: ``logmass``, ``logzsol``,
``tage``, ``tau`` and ``dust2``.

.. list-table::
   :header-rows: 1
   :widths: 6 64 30

   * - Cell
     - What it does
     - Explained in
   * - 1
     - Load the images, uncertainties, masks and PSFs; build the model grid
       and one ``ImageObservation`` per band, with filter curves from files
     - :doc:`observations/index`
   * - 2
     - The spectral model: ``SSPStars(basis="ssp", sfh=DelayedTauSFH())``,
       ``NebularLines``, ``NebularContinuum``, ``DustAttenuation("calzetti")``,
       ``DustEmission``; ``print(sm.describe())``
     - :doc:`spectral/index`, :doc:`spectral/ssp/delayed_tau`
   * - 3
     - Spatial priors: GMRF smoothing with λ from the plausible step between
       neighbours (``lambda_from_pixel_sigma``)
     - :doc:`spatial_priors/gmrf`
   * - 4
     - Parameters: free, spatial, priors (``sm.scene_configs``)
     - :doc:`initialization/parameters`
   * - 5
     - Starting values: a ``logmass`` map from the F158 image; build the
       ``JaxSceneModel``
     - :doc:`initialization/mass_map`
   * - 6
     - Checks: ``profile_forward_model``, ``diagnose_posterior``
     - :doc:`fitting/index`
   * - 7
     - The best fit from several starts (``run_multistart_optimize``)
     - :doc:`fitting/map`
   * - 8
     - The sampler's coordinates (``prepare_sampling``)
     - :doc:`fitting/preparing`
   * - 9
     - Warm-up of one chain per start, ``compare_chains``
     - :doc:`fitting/warmup`
   * - 10
     - Production run
     - :doc:`fitting/production`
   * - 11
     - Maps compared with the TNG truth, residual images, an aperture SED;
       the paper figure
     - :doc:`results/index`
