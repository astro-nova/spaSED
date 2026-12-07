API summary
===========

This part lists the public classes and functions of the 2D path, with their
signatures, arguments and return values. It is a summary: the docstrings in
the code hold the full details, and the :doc:`user guide </guide/introduction>` and
:doc:`/technical/index` explain how the pieces are used and how they work.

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
   * - ``spased.models.pixel_grid``
     - :py:class:`~spased.models.pixel_grid.PixelGrid`, the model grid
   * - ``spased.models.jax_scene_model``
     - :py:class:`~spased.models.jax_scene_model.Model` (forward model,
       log-posterior, scene prediction) and
       :py:func:`~spased.models.jax_scene_model.rebin_to_pixel_scale`
   * - ``spased.models.scene_prediction``
     - :py:class:`~spased.models.ScenePrediction`, the prediction of
       :py:meth:`~spased.models.jax_scene_model.Model.predict_scene` (spectra,
       fine and observed-pixel images; pixel and aperture SEDs)
   * - ``spased.models.initialization``
     - Sérsic fitting and the starting mass map
   * - ``spased.models.image_geometry``
     - Pixel-overlap matrices and image and PSF resampling
   * - ``spased.priors``
     - All priors: the distributions (``TopHat``, ``Normal``, ...), the
       spatial priors (:py:class:`~spased.priors.SpatialPrior`,
       :py:class:`~spased.priors.ContinuityPrior` in ``continuity_prior``,
       :py:class:`~spased.priors.RadialDecayPrior` in ``radial_prior``,
       :py:class:`~spased.priors.SpatialPriorSet`), GMRF whitening, and the
       JAX parameter log-prior (``parameter_prior``)
   * - ``spased.observation.image_observation``
     - :py:class:`~spased.observation.image_observation.ImageObservation`
   * - ``spased.spectral``
     - :py:class:`~spased.spectral.ModelComponents` and all spectral components,
       including :py:class:`~spased.spectral.SSPStars` and the SFH families
   * - ``spased.spectral.data``, ``spased.spectral.builders``
     - The ``$SPASED_DATA`` table registry and the builders of its tables
   * - ``spased.spectral.presets``
     - Named model configurations (``prospector_alpha``)
   * - ``spased.fitting``
     - Six-stage image fitting, result objects and physical quantities
   * - ``spased.dev.nrpt_physical``
     - Physical-coordinate replica exchange and ladder diagnostics
   * - ``spased.fitting.jax_sampling``
     - MAP optimisation, mass-matrix estimators, the preconditioning
       diagnostic, and NUTS
   * - ``spased.fitting.diagnostics``
     - :py:func:`~spased.fitting.diagnostics.profile_forward_model` and
       :py:func:`~spased.fitting.diagnostics.diagnose_posterior`
   * - ``spased.plotting.sed``, ``spased.plotting.reports``
     - SED plots and stage reports
   * - ``spased.utils.jax_dtype``
     - The float32/float64 switch

Convenient imports
------------------

The most used names are re-exported by their packages:

.. code-block:: python

   from spased import priors                            # priors.TopHat, ...
   from spased.priors import ContinuityPrior, RadialDecayPrior
   from spased.models import Model, PixelGrid, initialize_logmass_from_image
   from spased.observation import ImageObservation
   from spased.spectral import ModelComponents, SSPStars, SpeculatorContinuum, presets  # ...
   from spased.fitting import (run_multistart_optimize, prepare_sampling, run_jax_nuts,
                               compare_chains, profile_forward_model, diagnose_posterior)

The other mass-matrix estimators are imported from
``spased.fitting.jax_sampling``. The old prior modules
(``spased.models.priors``, ``.spatial_priors``, ``.jax_priors``,
``.priors_beta``) still work as aliases. The JAX-dependent names are only exported
when JAX is installed; the rest of the package imports without it.
