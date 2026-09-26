Priors
======

Spatial priors, the GMRF whitening helpers, and the JAX densities of the
parameter priors. The parameter prior classes themselves (``TopHat``,
``Normal``, ...) are Prospector's, in ``prospect.models.priors``.

``prospect.models.spatial_priors``
----------------------------------

.. py:module:: prospect.models.spatial_priors

Every spatial prior has a method

.. code-block:: python

   def log_prior(self, theta, theta_index, spatial_param_names,
                 spatial_n_per_pixel, n_y, n_x): ...   # returns a scalar

evaluated in JAX on the physical parameter vector ``theta``, where
``theta_index`` maps names to slices, ``spatial_n_per_pixel`` gives the
values per pixel of each spatial parameter, and ``(n_y, n_x)`` is the grid
shape. A new spatial prior is any class with this method. A prior that sets
``requires_config = True`` is also passed the model's ``config_dict`` as a
keyword argument (for fixed parameter values and prior bounds).

.. py:class:: GMRFPrior(smoothing)

   First-order Gaussian Markov random field on the 4-connected grid,
   :math:`\ln p = -\tfrac{\lambda}{2}\sum_{i\sim j}\big((x_i - x_j)/s\big)^2`
   for each listed parameter (component by component for multi-valued
   parameters), where :math:`s` is the parameter's prior scale
   (:py:func:`gmrf_prior_scale`). :math:`\lambda` is dimensionless and means
   the same smoothness relative to the prior for every parameter. Sets
   ``requires_config``; every pixel must share the same prior.

   :param dict smoothing: ``{name: lambda}``; :math:`\lambda = (s/\sigma)^2`
      for a neighbour step :math:`\sigma` in the parameter's units
      (:py:func:`lambda_from_pixel_sigma`). Unlisted parameters are not
      smoothed.

   .. py:method:: precision(name, config_dict, n_per_pixel=1)

      :math:`\lambda/s^2` per component, shape ``(n_per_pixel,)``: the
      precision on neighbour differences in the parameter's own units, as
      used by the whitening and the mass-matrix estimators.

   .. py:method:: log_prior(theta, theta_index, spatial_param_names, spatial_n_per_pixel, n_y, n_x, config_dict=None)

      The log-density. ``config_dict`` is required (it holds the priors that
      set :math:`s`); :py:class:`SpatialPriorSet` passes it.

.. py:function:: gmrf_prior_scale(prior, n_per_pixel=1)

   The GMRF scale :math:`s = (F^{-1}(0.841) - F^{-1}(0.159))/2`, the
   half-width of the prior's central 68% interval: :math:`\sigma` for a
   ``Normal``, :math:`0.34\,(\mathrm{maxi} - \mathrm{mini})` for a
   ``TopHat``, finite for a ``StudentT``. Returns shape ``(n_per_pixel,)``;
   accepts the configured prior or the per-pixel prior of the scene model,
   and raises if the prior differs between pixels.

.. py:class:: RadialAGNPrior(r_scale=2.0, param_names=None, center=None, off_values=None)

   :math:`\ln p = -\tfrac12\sum_i (r_i/r_{\rm scale})^2 (x_i - x_{\rm off})^2`,
   with :math:`r_i` the distance in model pixels from the AGN centre. With a
   free centre, :math:`-\sum_i \ln Z_i` is added, :math:`Z_i` being the
   integral of pixel *i*'s Gaussian over the parameter's prior range.

   :param float r_scale: Scale radius in model pixels.
   :param list param_names: Parameters it applies to (default
      ``["fagn", "fagn_bbb", "log_fagn_bbb"]``). Only free spatial
      parameters are affected; absent names are skipped.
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

.. py:class:: SpatialPriorSet(priors=None)

   A sum of spatial priors. A plain list passed to the fitting functions is
   wrapped in one automatically.

   .. py:attribute:: priors

      The list of priors.

   .. py:method:: log_prior(theta, theta_index, spatial_param_names, spatial_n_per_pixel, n_y, n_x, config_dict=None)

      The sum of the priors' log-densities. ``config_dict`` is forwarded to
      priors with ``requires_config``.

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

``prospect.models.jax_priors``
------------------------------

.. py:module:: prospect.models.jax_priors

.. py:function:: build_log_prior(prior)

   A JAX function returning the element-wise normalised log-density of a
   Prospector prior. Supported: ``Uniform``, ``TopHat``, ``Normal``,
   ``StudentT``, ``ClippedNormal``, ``LogUniform``, ``LogNormal``, ``Beta``;
   anything else raises ``TypeError``.

.. py:function:: build_parameter_log_prior(config_dict, theta_index)

   A JAX function ``theta -> log p(theta)`` summing the priors of all free
   parameters. Raises ``ValueError`` for a free parameter without a prior.
