Likelihood
==========

Given predicted images :math:`\hat{d}_b` and observations
:math:`d_b` with per-pixel uncertainties :math:`\sigma_b`, the
pixel-level log-likelihood is the standard Gaussian:

.. math::
   :label: loglike

   \ln p(\mathbf{d} \mid \theta) \;=\; -\frac{1}{2} \sum_b
     \sum_{i \in \mathcal{M}_b}
     \left[\frac{(\hat{d}_{b,i} - d_{b,i})^2}{\sigma_{b,i}^2}
     + \ln\!\bigl(2\pi \sigma_{b,i}^2\bigr)\right] ,

where :math:`\mathcal{M}_b` is the set of **unmasked** pixels for
observation :math:`b`.

Two code paths produce this sum. They are mathematically identical but
serve different samplers.

NumPy Path: Reuse of Noise Model
--------------------------------

For emcee/dynesty,
:py:func:`~prospect.fitting.fitting.lnprobfn` calls the existing
Prospector likelihood:

.. code-block:: python

   lnp_data = [compute_lnlike(pred, obs, vectors={})
               for pred, obs in zip(predictions, observations)]

``compute_lnlike`` delegates to ``obs.noise.lnlike(pred, obs, ...)``,
which is a method on
:py:class:`~prospect.likelihood.noise_model.NoiseModel`.

This works out of the box because
:py:class:`~prospect.observation.image_observation.ImageObservation`
exposes ``flux``, ``uncertainty``, and ``mask`` just like the existing
1-D observation classes, and boolean indexing (``obs.flux[obs.mask]``)
naturally flattens the 2-D arrays to 1-D vectors of unmasked pixels.
The noise model computes a diagonal Gaussian log-likelihood over those
vectors, plus optional outlier modelling.

The upshot: *no change to the Prospector noise model or lnprobfn was
needed to handle 2-D data*.

JAX Path: Inline Gaussian
-------------------------

For NUTS, the likelihood is inlined inside
:py:meth:`~prospect.models.jax_scene_model.JaxSceneModel.build_log_posterior_fn`
because that whole function must be JAX-traceable:

.. code-block:: python

   for pred, flux, unc, mask in zip(predictions, obs_flux_list,
                                    obs_unc_list, obs_mask_list):
       residual = (pred - flux) * mask
       var = unc**2
       safe_var = jnp.where(mask, var, 1.0)
       chi2 = jnp.sum(residual**2 / safe_var)
       n_data = jnp.sum(mask)
       lnp_data = lnp_data - 0.5 * (
           chi2 + n_data * jnp.log(2 * jnp.pi)
           + jnp.sum(jnp.where(mask, jnp.log(safe_var), 0.0))
       )

Three implementation details matter:

* **Mask as a float weight, not an indexer.** Boolean-indexed reshapes
  are not differentiable, so masked contributions are *zeroed out*
  rather than removed. ``residual = (pred - flux) * mask`` drops bad
  pixels out of the chi-squared sum.
* **Safe variance.** ``safe_var = jnp.where(mask, var, 1.0)`` prevents
  a division-by-zero for masked pixels whose variance is zero or
  non-finite. The ``1.0`` is arbitrary; the *numerator* is zero at
  those pixels, so the contribution to the sum is zero regardless.
* **Log-variance masked too.** The :math:`\ln \sigma^2` term is added
  only at unmasked pixels via the same trick
  (``jnp.where(mask, jnp.log(safe_var), 0.0)``) so that the
  normalisation constant is consistent with the data term.

Mask Convention
---------------

:py:class:`~prospect.observation.image_observation.ImageObservation`
accepts the user's mask with **``True`` = bad pixel** (the common
convention in FITS ``MASK`` planes). Internally it is stored inverted
(``True`` = good) for compatibility with the Prospector noise model,
which uses ``obs.mask`` as a *selection* mask.

The auto-mask step in
:py:meth:`~prospect.observation.image_observation.ImageObservation.rectify`
additionally drops pixels that are non-finite or have non-positive
uncertainty:

.. code-block:: python

   good = (np.isfinite(self.flux) & np.isfinite(self.uncertainty)
           & (self.uncertainty > 0))
   self.mask = self.mask & good

so that even if the user forgot to mask a NaN/Inf pixel, it will not
reach the likelihood.

Outlier Model (NumPy only)
--------------------------

When ``f_outlier > 0`` is set in the noise model parameters, the
NumPy path uses a two-component Gaussian mixture at each pixel:

.. math::

   p(d_i \mid \hat d_i) \;=\;
     (1 - f)\,\mathcal{N}\!\bigl(d_i \mid \hat d_i, \sigma_i^2\bigr)
     \;+\;
     f\,\mathcal{N}\!\bigl(d_i \mid \hat d_i, (k \sigma_i)^2\bigr)

with :math:`k = n_\sigma^{\text{out}}` a wider-error dispersion (default
50). This is useful when the uncertainty map is known to under-report
errors on cosmic rays, bad columns, or similar rare defects. The JAX
path currently assumes outliers are pre-masked.

Why No Covariance Between Pixels?
---------------------------------

Adjacent pixels in real images are correlated through the PSF, but
those correlations are accounted for *in the model*, not in the
likelihood: convolving the model image with the PSF before rebinning
induces exactly the same pixel-to-pixel correlation that the data
already has. What remains in the residuals is, to a good
approximation, uncorrelated pixel noise, which is what the diagonal
Gaussian assumes.

If the data have significant *additional* correlated noise (e.g.
drizzle-induced correlation in HST), the user should inflate
``uncertainty`` to absorb the effect, or provide a custom
:py:class:`~prospect.likelihood.noise_model.NoiseModelCov`.
