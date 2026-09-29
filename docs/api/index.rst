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
   * - ``prospect.priors``
     - All priors: the distributions (``TopHat``, ``Normal``, ...), the
       spatial priors (:py:class:`~prospect.priors.SpatialPrior`,
       :py:class:`~prospect.priors.GMRFPrior` in ``gmrf_prior``,
       :py:class:`~prospect.priors.RadialAGNPrior` in ``agn_prior``,
       :py:class:`~prospect.priors.SpatialPriorSet`), GMRF whitening, and the
       JAX parameter log-prior (``parameter_prior``)
   * - ``prospect.observation.image_observation``
     - :py:class:`~prospect.observation.image_observation.ImageObservation`
   * - ``prospect.spectral``
     - :py:class:`~prospect.spectral.SpectralModel` and all spectral components,
       including :py:class:`~prospect.spectral.SSPStars` and the SFH families
   * - ``prospect.spectral.data``, ``prospect.spectral.builders``
     - The ``$SPASED_DATA`` table registry and the builders of its tables
   * - ``prospect.spectral.presets``
     - Named model configurations (``prospector_alpha``)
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

   from prospect import priors                            # priors.TopHat, ...
   from prospect.priors import GMRFPrior, RadialAGNPrior
   from prospect.models import JaxSceneModel, PixelGrid, initialize_logmass_from_image
   from prospect.observation import ImageObservation
   from prospect.spectral import SpectralModel, SSPStars, SpeculatorContinuum, presets  # ...
   from prospect.fitting import run_jax_optimize, run_jax_nuts, profile_forward_model, diagnose_posterior

The mass-matrix estimators and the preconditioning diagnostic are imported
from ``prospect.fitting.jax_sampling``. The old prior modules
(``prospect.models.priors``, ``.spatial_priors``, ``.jax_priors``,
``.priors_beta``) still work as aliases. The JAX-dependent names are only exported
when JAX is installed; the rest of the package imports without it.
