Utilities and inherited classes
===============================

The precision switch, the cosmology, and the classes the scene model
inherits from Prospector.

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

``spased.utils.cosmology``
----------------------------

.. py:module:: spased.utils.cosmology

.. py:data:: COSMOLOGY

   The cosmology of spaSED, astropy's ``WMAP9``. Code at a fixed redshift
   (initial values, plots) calls its astropy methods directly.

.. py:function:: luminosity_distance_mpc(z, xp=numpy, n_steps=201)
                 age_of_universe_yr(z, xp=numpy, n_steps=201)

   Luminosity distance [Mpc] and age of the universe [yr] for numpy or JAX,
   so that the forward model can evaluate them at a traced (free) redshift,
   which astropy cannot. The same model astropy evaluates for ``COSMOLOGY``
   (flat; matter, radiation including massless neutrinos, and Λ), by
   Simpson's rule: within 3e-7 of astropy's values at 0 < z ≤ 20. The SFH is cut at this age, so use
   ``age_of_universe_yr`` for the upper bound of a ``tage`` prior.

Inherited from Prospector
-------------------------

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
