Quickstart
==========

This walkthrough follows one galaxy from multi-band cutouts to parameter
maps. Each step links to the inputs or fitting calls you need.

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

   * - Step
     - What it does
     - Explained in
   * - 1
     - Load the images, uncertainties, masks and PSFs into an
       ``ObservationSet`` (one ``add_band`` per band, with filter curves from
       files and explicit flux units); build the model grid
     - :doc:`observations/index`
   * - 2
     - The spectral model: ``SSPStars(basis="ssp", sfh=DelayedTauSFH())``,
       ``NebularLines``, ``NebularContinuum``, ``DustAttenuation("calzetti")``,
       ``DustEmission``; ``print(sm.describe())``
     - :doc:`spectral/index`, :doc:`spectral/ssp/delayed_tau`
   * - 3
     - Spatial priors: ``ContinuityPrior(pixel_sigma=...)`` with the plausible
       step between neighbours in each parameter's own units
     - :doc:`spatial_priors/gmrf`
   * - 4
     - Parameters: free, spatial, priors; ``Model(sm, params, grid,
       spatial_priors=...)``
     - :doc:`initialization/parameters`
   * - 5
     - Starting values: a ``logmass`` map from the F158 image; build the
       ``Model``
     - :doc:`initialization/mass_map`
   * - 6
     - Checks: ``profile_forward_model``, ``diagnose_posterior``
     - :doc:`fitting/index`
   * - 7
     - The six stages: ``prepare_model``, ``fit_integrated``,
       ``initialize_model``, ``warmup``, ``explore``, ``sample``, each with
       its ``report()``
     - :doc:`fitting/index`
   * - 8
     - Compare the recovered maps with the TNG truth and inspect residual
       images and an aperture SED
     - :doc:`results/index`
