Priors
======

.. py:module:: spased.priors

Everything about priors lives in the :py:mod:`spased.priors` package:

=========================  ===================================================================
Module                     Contents
=========================  ===================================================================
``distributions``          The per-parameter prior distributions (``TopHat``, ``Normal``,
                           ``ClippedNormal``, ``LogUniform``, ``StudentT``, ...), Prospector's
                           classes, used in every parameter configuration.
``parameter_prior``        The JAX log-density of the whole parameter vector.
``base``                   :py:class:`SpatialPrior`, the interface of spatial priors, and
                           :py:class:`SpatialPriorSet`, their sum.
``gmrf_prior``             :py:class:`GMRFPrior` (smoothness) and the GMRF whitening helpers.
``agn_prior``              :py:class:`RadialAGNPrior` (AGN confined to the nucleus).
``beta``                   Prospector-beta population priors (import it explicitly:
                           ``from spased.priors import beta``; needs astropy).
=========================  ===================================================================

The public names of all modules except ``beta`` are importable from the
package itself (``from spased.priors import TopHat, GMRFPrior``). The
spatial priors and ``parameter_prior`` need JAX; the distributions do not.

The old locations, ``spased.models.priors``, ``spased.models.priors_beta``,
``spased.models.jax_priors`` and ``spased.models.spatial_priors``, still
import the same objects, and results pickled with them still load.

Spatial priors
--------------

A spatial prior is a log-density over whole parameter *maps*: unlike the
per-parameter priors, it links pixels. The fitting functions take a list of
them (wrapped in a :py:class:`SpatialPriorSet`) and add their sum to the
log-posterior. The guide section :doc:`/guide/spatial_priors/index` explains how
to choose them, and the technical page :doc:`/technical/spatial_priors/index` gives the
mathematics.

.. py:class:: SpatialPrior

   Base class (``spased.priors.base``). A spatial prior implements one
   method, evaluated in JAX on the physical parameters in their field shapes:

   .. py:method:: log_prior(params, layout)

      :param dict params: every scene parameter, field-shaped: shared
         ``(N,)``, spatial ``(n_y, n_x)``, or ``(n_y, n_x, N)`` with ``N``
         values per pixel (6 for ``logsfr_ratios``). Free parameters are
         traced values, fixed ones constants.
      :param layout: the model's
         :py:class:`~spased.models.parameter_layout.ParameterLayout`: grid
         shape, ``is_free(name)``, ``spec(name).prior``,
         ``field_bounds(name)``.
      :returns: a scalar log-density. It must be JAX-traceable: ``jax.numpy``
         only, and no Python control flow on parameter values.

   .. py:staticmethod:: components(field)

      A spatial field as ``(n_y, n_x, N)``, adding the component axis of a
      single-component map.

   To add a spatial prior, subclass it in a new module
   ``spased/priors/<name>_prior.py`` and export it from
   ``spased/priors/__init__.py``. Anything with a ``log_prior`` of this
   signature also works in a :py:class:`SpatialPriorSet`, subclass or not; the
   samplers only use the class to recognise :py:class:`GMRFPrior` (for the
   whitening and mass-matrix estimators) and :py:class:`RadialAGNPrior`. A
   prior written for the old flat interface (``log_prior(theta, theta_index,
   ...)``) is rejected with a ``TypeError``.

.. py:class:: SpatialPriorSet(priors=None)

   A sum of spatial priors (``spased.priors.base``). A plain list (or a
   single prior) passed to the fitting functions is wrapped in one
   automatically.

   .. py:attribute:: priors

      The list of priors.

   .. py:method:: log_prior(params, layout)

      The sum of the priors' log-densities.

``spased.priors.gmrf_prior``
------------------------------

.. py:class:: GMRFPrior(smoothing)

   First-order Gaussian Markov random field on the 4-connected grid,
   :math:`\ln p = -\tfrac{\lambda}{2}\sum_{i\sim j}\big((x_i - x_j)/s\big)^2`
   for each listed parameter (component by component for multi-valued
   parameters), where :math:`s` is the parameter's prior scale
   (:py:func:`gmrf_prior_scale`). :math:`\lambda` is dimensionless and means
   the same smoothness relative to the prior for every parameter. Every
   pixel must share the same prior; only free parameters are smoothed.

   :param dict smoothing: ``{name: lambda}``; :math:`\lambda = (s/\sigma)^2`
      for a neighbour step :math:`\sigma` in the parameter's units
      (:py:func:`lambda_from_pixel_sigma`). Unlisted parameters are not
      smoothed.

   .. py:method:: precision(name, layout)

      :math:`\lambda/s^2` per component, shape ``(N,)``: the
      precision on neighbour differences in the parameter's own units, as
      used by the whitening and the mass-matrix estimators.

.. py:function:: gmrf_prior_scale(prior, n_per_pixel=1)

   The GMRF scale :math:`s = (F^{-1}(0.841) - F^{-1}(0.159))/2`, the
   half-width of the prior's central 68% interval: :math:`\sigma` for a
   ``Normal``, :math:`0.34\,(\mathrm{maxi} - \mathrm{mini})` for a
   ``TopHat``, finite for a ``StudentT``. Returns shape ``(n_per_pixel,)``;
   accepts a scalar, per-component or per-pixel prior, and raises if the
   prior differs between pixels.

.. py:function:: lambda_from_pixel_sigma(sigma, prior=None)

   :math:`\lambda = (s/\sigma)^2`, the GMRF strength whose penalty terms
   have width ``sigma``. Without ``prior``, ``sigma`` is in units of the
   prior scale (:math:`s = 1`); with it, in the parameter's own units. The
   typical interior neighbour step under the prior alone is about
   :math:`\sigma/\sqrt{2}`.

.. py:function:: gmrf_dct_eigenvalues(n_y, n_x)

   The eigenvalues :math:`4\sin^2(\pi k_y/2n_y) + 4\sin^2(\pi k_x/2n_x)` of
   the grid Laplacian with free boundaries, shape ``(n_y, n_x)``.

.. py:function:: gmrf_whiten_inverse(z, lam, n_y, n_x, n_per_pixel=1, mu=None, zero_mode_var=1.0)

   Map whitened :math:`z \sim \mathcal{N}(0, I)` to a field
   :math:`x \sim \mathcal{N}(0, (\lambda L)^{-1})` by DCT, scaling and
   inverse DCT; the constant mode gets variance ``zero_mode_var``. Here
   ``lam`` is the precision in the parameter's own units (scalar or one per
   component), i.e. :py:meth:`GMRFPrior.precision`, not the dimensionless
   :math:`\lambda`.

.. py:function:: gmrf_whiten_forward(x, lam, n_y, n_x, n_per_pixel=1, mu=None, zero_mode_var=1.0)

   The inverse of :py:func:`gmrf_whiten_inverse`.

``spased.priors.agn_prior``
-----------------------------

.. py:class:: RadialAGNPrior(r_scale=2.0, param_names=None, center=None, off_values=None)

   :math:`\ln p = -\tfrac12\sum_i (r_i/r_{\rm scale})^2 (x_i - x_{\rm off})^2`,
   with :math:`r_i` the distance in model pixels from the AGN centre. With a
   free centre, :math:`-\sum_i \ln Z_i` is added, :math:`Z_i` being the
   integral of pixel *i*'s Gaussian over the parameter's prior range.

   :param float r_scale: Scale radius in model pixels.
   :param list param_names: Parameters it applies to (default
      ``["fagn", "fagn_bbb", "log_fagn_bbb"]``). Only free spatial
      parameters are affected; absent names are skipped. For the absolute
      AGN normalisations use e.g. ``["log_lagn_5500"]``.
   :param center: ``(y, x)`` in model-grid pixels (0-based, pixel centres at
      integers), default the grid midpoint. Each entry is a number or the
      name of a shared scalar parameter, e.g. ``("agn_yc", "agn_xc")``,
      fixed or free. A free centre needs ``Uniform``/``TopHat`` priors on the
      penalised parameters.
   :param dict off_values: ``{name: value}``, the "no AGN" value each
      parameter is pulled to. Default: the lower bound of its prior.

.. py:function:: agn_center_config(center, half_width=None, names=("agn_yc", "agn_xc"))

   Shared-config entries for the AGN centre, in model pixels, to pass as
   ``extra_shared`` to ``SpectralModel.scene_configs``. Fixed at ``center``,
   or free with ``TopHat(c - half_width, c + half_width)`` priors when
   ``half_width`` is given.

``spased.priors.parameter_prior``
-----------------------------------

.. py:function:: build_log_prior(prior)

   A JAX function returning the element-wise normalised log-density of a
   prior distribution; its parameters broadcast against the value (a scalar
   prior over a whole map). Supported: ``Uniform``, ``TopHat``, ``Normal``,
   ``StudentT``, ``ClippedNormal``, ``LogUniform``, ``LogNormal``, ``Beta``;
   anything else raises ``TypeError``.

.. py:function:: build_parameter_log_prior(config_dict, theta_index)

   A JAX function ``theta -> log p(theta)`` summing the priors of all free
   parameters of a flat configuration. Raises ``ValueError`` for a free
   parameter without a prior. The scene model uses
   ``ParameterLayout.build_log_prior`` instead.

``spased.priors.scales``
--------------------------

.. py:function:: prior_half_width(prior)

   The half-width of the prior's central 68% interval, element-wise over its
   (broadcast) parameters: the scale of the GMRF smoothing strength and of
   the MAP optimiser's coordinates.
