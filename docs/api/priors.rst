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
shape. A new spatial prior is any class with this method.

.. py:class:: GMRFPrior(smoothing)

   First-order Gaussian Markov random field on the 4-connected grid,
   :math:`\ln p = -\tfrac{\lambda}{2}\sum_{i\sim j}(x_i - x_j)^2` for each listed
   parameter (component by component for multi-valued parameters).

   :param dict smoothing: ``{name: lambda}``; :math:`\lambda = 1/\sigma^2` for
      a neighbour step :math:`\sigma` in the parameter's units. Unlisted
      parameters are not smoothed.

.. py:class:: RadialAGNPrior(r_scale=2.0, param_names=None)

   :math:`\ln p = -\tfrac12\sum_i (r_i/r_{\rm scale})^2 x_i^2`, with
   :math:`r_i` the distance in model pixels from the grid centre.

   :param float r_scale: Scale radius in model pixels.
   :param list param_names: Parameters it applies to (default
      ``["fagn", "agn_tau"]``; pass the linear AGN amplitudes you use).
      Only free spatial parameters are affected.

.. py:class:: SpatialPriorSet(priors=None)

   A sum of spatial priors. A plain list passed to the fitting functions is
   wrapped in one automatically.

   .. py:attribute:: priors

      The list of priors.

   .. py:method:: log_prior(theta, theta_index, spatial_param_names, spatial_n_per_pixel, n_y, n_x)

      The sum of the priors' log-densities.

.. py:function:: lambda_from_pixel_sigma(sigma)

   :math:`\lambda = 1/\sigma^2`, the GMRF strength for a neighbour step
   ``sigma``.

.. py:function:: gmrf_dct_eigenvalues(n_y, n_x)

   The eigenvalues :math:`4\sin^2(\pi k_y/2n_y) + 4\sin^2(\pi k_x/2n_x)` of
   the grid Laplacian with free boundaries, shape ``(n_y, n_x)``.

.. py:function:: gmrf_whiten_inverse(z, lam, n_y, n_x, n_per_pixel=1, mu=None, zero_mode_var=1.0)

   Map whitened :math:`z \sim \mathcal{N}(0, I)` to a field
   :math:`x \sim \mathcal{N}(0, (\lambda L)^{-1})` by DCT, scaling and
   inverse DCT; the constant mode gets variance ``zero_mode_var``.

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
