Priors
======

.. py:module:: spased.priors

Everything about priors lives in the :py:mod:`spased.priors` package:

=========================  ===================================================================
Module                     Contents
=========================  ===================================================================
``distributions``          The per-parameter prior distributions (``TopHat``, ``Normal``,
                           ``ClippedNormal``, ``ClippedStudentT``, ``LogUniform``, ...), mostly
                           Prospector's classes, used in every parameter configuration.
``parameter_prior``        The JAX log-density of the whole parameter vector.
``base``                   :py:class:`SpatialPrior`, the interface of spatial priors, and
                           :py:class:`SpatialPriorSet`, their sum.
``continuity_prior``       :py:class:`ContinuityPrior` (smoothness, physical-unit widths) and the
                           DCT helpers of its Laplacian.
``radial_prior``           :py:class:`RadialDecayPrior` (amplitudes pulled to an off value away
                           from a centre).
``beta``                   Prospector-beta population priors (import it explicitly:
                           ``from spased.priors import beta``; needs astropy).
=========================  ===================================================================

The public names of all modules except ``beta`` are importable from the
package itself (``from spased.priors import TopHat, ContinuityPrior``). The
spatial priors and ``parameter_prior`` need JAX; the distributions do not.

The former locations under ``spased.models`` and the former class names
(``GMRFPrior``, ``RadialAGNPrior``) were removed on 2026-10-21; results
pickled with them must be regenerated.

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

   .. py:method:: parameter_names()

      The maps the prior acts on (default: its ``param_names`` attribute);
      used to check that each parameter has at most one spatial prior.

   .. py:staticmethod:: components(field)

      A spatial field as ``(n_y, n_x, N)``, adding the component axis of a
      single-component map.

   To add a spatial prior, subclass it in a new module
   ``spased/priors/<name>_prior.py`` and export it from
   ``spased/priors/__init__.py``. Anything with a ``log_prior`` of this
   signature also works in a :py:class:`SpatialPriorSet`, subclass or not; the
   samplers only use the class to recognise :py:class:`ContinuityPrior` (for
   exact prior draws and curvature estimates) and :py:class:`RadialDecayPrior`;
   any other prior is tempered with the likelihood in the replica-exchange
   reference. A
   prior written for the old flat interface (``log_prior(theta, theta_index,
   ...)``) is rejected with a ``TypeError``.

.. py:class:: SpatialPriorSet(priors=None)

   A sum of spatial priors (``spased.priors.base``). A plain list (or a
   single prior) passed to the fitting functions is wrapped in one
   automatically.

   .. py:attribute:: priors

      The list of priors.

   .. py:method:: coverage()

      ``{parameter: [priors acting on it]}``.

   .. py:method:: validate(layout)

      Raises ``ValueError`` when a listed parameter is not a free spatial
      parameter of the model, or has more than one spatial prior.

   .. py:method:: log_prior(params, layout)

      The sum of the priors' log-densities.

``spased.priors.continuity_prior``
----------------------------------

.. py:class:: ContinuityPrior(pixel_sigma)

   First-order Gaussian Markov random field on the 4-connected grid,
   :math:`\ln p = -\tfrac12\sum_{i\sim j}\big((x_i - x_j)/\sigma\big)^2`
   for each listed parameter (component by component for multi-valued
   parameters), with :math:`\sigma` in the parameter's physical units. The
   width does not depend on the scalar prior; only free spatial parameters
   are smoothed.

   :param dict pixel_sigma: ``{name: sigma}``, finite and positive, a scalar
      or one per component (e.g. ``{"logmass": 0.1}`` is 0.1 dex). Unlisted
      parameters are not smoothed. A former dimensionless :math:`\lambda`
      converts as :math:`\sigma = s/\sqrt{\lambda}` with :math:`s` the
      prior's 68% half-width.

   .. py:method:: precision(name, layout)

      :math:`1/\sigma^2` per component, shape ``(N,)``: the precision on
      neighbour differences used by the density, the exact prior draws and
      the curvature estimates.

   .. py:method:: parameter_names()

      The listed parameters (one spatial prior per parameter is checked by
      :py:meth:`SpatialPriorSet.validate`).

.. py:function:: gmrf_dct_eigenvalues(n_y, n_x)

   The eigenvalues :math:`4\sin^2(\pi k_y/2n_y) + 4\sin^2(\pi k_x/2n_x)` of
   the grid Laplacian with free boundaries, shape ``(n_y, n_x)``.

.. py:function:: gmrf_whiten_inverse(z, lam, n_y, n_x, n_per_pixel=1, mu=None, zero_mode_var=1.0)

   Map whitened :math:`z \sim \mathcal{N}(0, I)` to a field
   :math:`x \sim \mathcal{N}(0, (\lambda L)^{-1})` by DCT, scaling and
   inverse DCT; the constant mode gets variance ``zero_mode_var``. Here
   ``lam`` is the precision in the parameter's own units (scalar or one per
   component), i.e. :py:meth:`ContinuityPrior.precision`.

.. py:function:: gmrf_whiten_forward(x, lam, n_y, n_x, n_per_pixel=1, mu=None, zero_mode_var=1.0)

   The inverse of :py:func:`gmrf_whiten_inverse`.

``spased.priors.radial_prior``
------------------------------

.. py:class:: RadialDecayPrior(r_scale, param_names, off_values, center=None)

   :math:`\ln p = -\tfrac12\sum_i (r_i/r_{\rm scale})^2 (x_i - x_{\rm off})^2`,
   with :math:`r_i` the distance in model pixels from the centre: amplitudes
   pulled toward an explicit off value with increasing distance (not a
   surface-brightness profile). With a free centre, :math:`-\sum_i \ln Z_i`
   is added, :math:`Z_i` being the integral of pixel *i*'s Gaussian over the
   parameter's prior range.

   :param float r_scale: Scale radius in model pixels.
   :param list param_names: Free spatial parameters it applies to (e.g.
      ``["log_lagn_5500"]``).
   :param dict off_values: ``{name: value}`` for every listed parameter, the
      value it is pulled to, in its own units.
   :param center: ``(y, x)`` in model-grid pixels (0-based, pixel centres at
      integers), default the grid midpoint. Each entry is a number or the
      name of a shared scalar parameter, fixed or free. A free centre needs
      ``Uniform``/``TopHat`` priors on the penalised parameters.

.. py:function:: radial_center_config(center, half_width=None, names=("center_y", "center_x"))

   Shared-config entries for the centre, in model pixels, to pass as
   ``Model(..., extra_shared=...)``. Fixed at ``center``, or free with
   ``TopHat(c - half_width, c + half_width)`` priors when ``half_width`` is
   given.

``spased.priors.parameter_prior``
-----------------------------------

.. py:function:: build_log_prior(prior)

   A JAX function returning the element-wise normalised log-density of a
   prior distribution; its parameters broadcast against the value (a scalar
   prior over a whole map). Supported: ``Uniform``, ``TopHat``, ``Normal``,
   ``StudentT``, ``ClippedNormal``, ``ClippedStudentT``, ``LogUniform``, ``LogNormal``, ``Beta``;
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
   (broadcast) parameters: the scale of the MAP optimiser's coordinates.

.. py:function:: prior_pixel_precision(prior, coupled)

   What a map's own prior adds to the curvature of each pixel, for the
   samplers' step directions (never the density): the curvature inside its
   range on a map with a continuity prior, the inverse variance otherwise.
   ``None`` for classes other than ``Uniform``, ``ClippedNormal`` and
   ``ClippedStudentT``.
