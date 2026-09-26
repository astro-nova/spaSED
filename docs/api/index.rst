API summary
===========

This part lists the public classes and functions of the 2D path, with their
signatures, arguments and return values. It is a summary: the docstrings in
the code hold the full details, and the :doc:`/tutorial/index` and
:doc:`/review/index` explain how the pieces are used and how they work.

.. toctree::
   :maxdepth: 2

   scene
   observation
   spectral
   priors
   fitting
   analysis
   utilities

Where things live
-----------------

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Module
     - Contents
   * - ``prospect.models.pixel_grid``
     - :py:class:`~prospect.models.pixel_grid.PixelGrid`, the model grid
   * - ``prospect.models.jax_scene_model``
     - :py:class:`~prospect.models.jax_scene_model.JaxSceneModel` (forward model,
       log-posterior, SED extraction) and
       :py:func:`~prospect.models.jax_scene_model.rebin_to_pixel_scale`
   * - ``prospect.models.initialization``
     - Sérsic fitting and the starting mass map
   * - ``prospect.models.image_geometry``
     - Pixel-overlap matrices and image and PSF resampling
   * - ``prospect.models.spatial_priors``
     - :py:class:`~prospect.models.spatial_priors.GMRFPrior`,
       :py:class:`~prospect.models.spatial_priors.RadialAGNPrior`,
       :py:class:`~prospect.models.spatial_priors.SpatialPriorSet`, GMRF whitening
   * - ``prospect.models.jax_priors``
     - JAX log-densities of the parameter priors
   * - ``prospect.observation.image_observation``
     - :py:class:`~prospect.observation.image_observation.ImageObservation`
   * - ``prospect.spectral``
     - :py:class:`~prospect.spectral.SpectralModel` and all spectral components
   * - ``prospect.fitting.jax_sampling``
     - MAP optimisation, mass-matrix estimators, the preconditioning
       diagnostic, and NUTS
   * - ``prospect.fitting.diagnostics``
     - :py:func:`~prospect.fitting.diagnostics.profile_forward_model` and
       :py:func:`~prospect.fitting.diagnostics.diagnose_posterior`
   * - ``prospect.plotting.sed``, ``prospect.plotting.sfh``
     - SED plots and SFH summaries
   * - ``prospect.sources.fsps_components``
     - FSPS age ranges and comparison spectra for
       :py:meth:`~prospect.models.jax_scene_model.JaxSceneModel.component_sed`
   * - ``prospect.utils.jax_dtype``
     - The float32/float64 switch

Convenient imports
------------------

The most used names are re-exported by their packages:

.. code-block:: python

   from prospect.models import JaxSceneModel, PixelGrid, priors, initialize_logmass_from_image
   from prospect.observation import ImageObservation
   from prospect.spectral import SpectralModel, SpeculatorContinuum, NebularLines, DustAttenuation  # ...
   from prospect.fitting import run_jax_optimize, run_jax_nuts, profile_forward_model, diagnose_posterior

The mass-matrix estimators and the preconditioning diagnostic are imported
from ``prospect.fitting.jax_sampling``, and the spatial priors from
``prospect.models.spatial_priors``. The JAX-dependent names are only exported
when JAX is installed; the rest of the package imports without it.
