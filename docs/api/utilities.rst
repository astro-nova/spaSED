Utilities and inherited classes
===============================

The precision switch, the legacy emulator basis, and the classes the scene
model inherits from Prospector.

``spased.utils.jax_dtype``
----------------------------

.. py:module:: spased.utils.jax_dtype

.. py:function:: float_dtype()

   The working float type of the JAX path: an active override, else float64
   when ``jax_enable_x64`` is on and float32 otherwise. Every
   precision-sensitive array of the scene model, priors and sampler is
   created with it.

.. py:function:: use_float_dtype(dtype)

   A context manager that pins :py:func:`float_dtype` to ``dtype`` (None
   defers to the global setting). The mass-matrix estimators use it to
   compute in float32.

``spased.sources.jax_speculator_basis``
-----------------------------------------

.. py:module:: spased.sources.jax_speculator_basis

.. py:class:: JaxSpeculatorBasis(model_dir=None, param_map=None, n_params=14, **kwargs)

   The original emulator-only source: the three stock networks, stitched,
   evaluated in JAX, with the network's own dust, dust emission and torus and
   no emission lines. Still accepted as ``sps`` by the scene model, which then
   uses the emulator-only path (evaluating only the wavelengths inside the
   filters at a fixed redshift). Its parameter map follows the verified
   conventions (metallicities in log10); note that it names the birth-cloud
   ratio ``dust1_fraction``, where the modular model uses ``dust_ratio``. New
   fits should use :py:class:`~spased.spectral.SpeculatorContinuum`.

   .. py:method:: build_theta_batch(params)

      The ``(n_pix, 14)`` network inputs from a parameter dictionary, without
      side effects.

   .. py:method:: log_spectrum_batch(theta_batch)

      The network output for a batch of inputs, on the stitched grid.

   .. py:property:: wavelengths

      The stitched rest-frame grid (Å).

Inherited from Prospector
-------------------------

.. py:module:: spased.models.parameters

.. py:class:: ProspectorParams(configuration, verbose=True, param_order=None, **kwargs)

   Prospector's parameter handling, used by the 1D models (the scene model
   has its own
   :py:class:`~spased.models.parameter_layout.ParameterLayout`). It keeps the
   configuration (``config_dict``), the free-parameter vector (``theta``) and
   its index (``theta_index``, ``ndim``), the dictionary of all parameter
   values (``params``), and methods such as ``set_parameters(theta)``,
   ``theta_labels()`` and ``theta_bounds()``.

.. py:module:: spased.likelihood.noise_model

.. py:class:: NoiseModel(frac_out_name="f_outlier", nsigma_out_name="nsigma_outlier")

   Prospector's noise model, for the 1D models. The scene likelihood uses
   :py:class:`~spased.likelihood.IndependentGaussian`; a plain
   ``NoiseModel`` with no outlier fraction and no covariance kernels (the old
   image default) is accepted as equivalent.

.. py:module:: spased.likelihood.image_noise

.. py:class:: IndependentGaussian()

   Independent Gaussian noise with fixed uncertainties on the unmasked image
   pixels: the scene likelihood's noise model and the default of
   ``ImageObservation``. It prepares the per-image constants; the
   log-posterior forms the (reference-centred) chi-square.

   .. py:method:: flux_image(obs, dtype=None)

      The observed flux with masked pixels set to zero.

   .. py:method:: weight_image(obs, dtype=None)

      The weights :math:`1/\sigma^2` on good pixels, zero on masked ones.

.. py:function:: image_noise(obs, layout=None)

   The :py:class:`IndependentGaussian` of an image observation; raises
   ``TypeError`` for a noise model the scene likelihood cannot represent.
