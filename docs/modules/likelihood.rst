``prospect.likelihood``
=======================

Likelihood utilities. Inherited from upstream Prospector; documented
here for how Prospector 2D uses them.

.. currentmodule:: prospect.likelihood.likelihood

prospect.likelihood.likelihood
------------------------------

.. autofunction:: compute_lnlike

Thin wrapper that delegates to ``obs.noise.lnlike(pred, obs, ...)``.
Falls back to a default
:py:class:`~prospect.likelihood.noise_model.NoiseModel` if the
observation's noise object raises. For
:py:class:`~prospect.observation.image_observation.ImageObservation`,
this is the diagonal Gaussian over unmasked 2-D pixels (see
:doc:`../algorithm/likelihood`).

.. autofunction:: compute_chi

Returns :math:`\chi_i = (\hat d_i - d_i) / \sigma_i` for the unmasked
pixels, flattened. Used when :py:func:`~prospect.fitting.fitting.lnprobfn`
is asked to return chi residuals for a least-squares minimizer.

.. currentmodule:: prospect.likelihood.noise_model

prospect.likelihood.noise_model
-------------------------------

NoiseModel
^^^^^^^^^^

.. autoclass:: NoiseModel
   :no-members:

**Purpose.** Diagonal Gaussian log-likelihood with optional Gaussian
outlier mixture. Used unchanged for 2-D image fitting because the
per-pixel flux/uncertainty/mask arrays flatten correctly through
boolean indexing.

Key methods
~~~~~~~~~~~

.. automethod:: NoiseModel.lnlike

Populates vector metadata from ``obs``, constructs the diagonal
covariance, and returns the log-likelihood. If ``f_outlier > 0``, a
two-component Gaussian mixture is used (see
:doc:`../algorithm/likelihood`).

.. automethod:: NoiseModel.populate_vectors

Pulls ``mask``, ``wavelength``, ``uncertainty``, and ``flux`` out of
the observation into a dictionary. For image observations,
``wavelength`` is a 1-element array containing the filter's effective
wavelength.

.. automethod:: NoiseModel.construct_covariance

Builds the diagonal covariance :math:`\Sigma_i = \sigma_i^2` from
``obs.uncertainty`` restricted to the unmasked pixels.

.. automethod:: NoiseModel.compute

Calls ``construct_covariance`` and also stores
:math:`\log \det \Sigma = \sum_i \ln \sigma_i^2` for use in ``lnlike``.

.. automethod:: NoiseModel.lnlikelihood

The diagonal Gaussian log-likelihood itself, computed on pre-selected
unmasked arrays.

Other noise models
^^^^^^^^^^^^^^^^^^

``NoiseModelCov`` and ``NoiseModelKDE`` exist in upstream Prospector
for correlated-noise and non-Gaussian-noise cases. The 2-D pipeline
does not rely on either; if a user has strongly correlated
pixel-to-pixel noise (e.g. drizzle-induced correlations in HST), the
simplest fix is to inflate ``uncertainty`` to absorb it.
