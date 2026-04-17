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
because that whole function must be JAX-traceable. The chi-squared
block below is *one of three additive terms* in the scalar returned
to BlackJAX — see :ref:`jax-bayesian-framework` for how it combines
with the constraint Jacobian and the spatial priors.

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

.. _jax-bayesian-framework:

Full Bayesian Framework (JAX)
-----------------------------

NUTS samples in an **unconstrained** parameter vector
:math:`\mathbf{u} \in \mathbb{R}^n`, while the forward model and
priors operate on physical :math:`\theta` (redshifts, log-masses,
mass fractions, etc.). The scalar assembled by
:py:meth:`~prospect.models.jax_scene_model.JaxSceneModel.build_log_posterior_fn`
is therefore the log-posterior in :math:`\mathbf{u}`-space:

.. math::
   :label: jax_logpost

   \ln p(\mathbf{u} \mid \mathbf{d}) \;=\;
     \underbrace{\ln p(\mathbf{d} \mid \theta(\mathbf{u}))}_{\text{data (eq.~\ref{loglike})}}
     \;+\;
     \underbrace{\ln p_{\mathrm{spatial}}\bigl(\theta(\mathbf{u})\bigr)}_{\text{spatial prior}}
     \;+\;
     \underbrace{\ln\Bigl|\det \tfrac{\partial \theta}{\partial \mathbf{u}}\Bigr|}_{\text{change-of-variables}}
     \;+\;\mathrm{const}.

The three terms correspond directly to three lines in ``log_posterior(u)``:

.. code-block:: python

   theta          = constrain(u)
   lnp_jacobian   = log_det_jacobian(u)
   # predictions  = jax_predict(theta, ...)
   # lnp_data     = -0.5 * sum_b chi2_b + normalisation   (see above)
   lnp_spatial    = spatial_priors.log_prior(theta, ...)  # if provided
   return lnp_jacobian + lnp_data + lnp_spatial

Parameter Constraints
~~~~~~~~~~~~~~~~~~~~~

For each dimension of :math:`\theta`, bounds are read once from the
prior via ``prior.bounds()`` and a per-element smooth bijection
:math:`\theta_i = g_i(u_i)` is selected. Four cases are handled
inside ``constrain`` / ``unconstrain`` / ``log_det_jacobian``:

.. list-table::
   :header-rows: 1
   :widths: 22 38 40

   * - Bounds on :math:`\theta_i`
     - Bijection :math:`g_i(u)`
     - :math:`\ln |g_i'(u)|`
   * - unbounded
     - :math:`\theta = u`
     - :math:`0`
   * - :math:`[\ell, h]` (both)
     - :math:`\theta = \ell + (h-\ell)\,\sigma(u)`
     - :math:`\ln(h-\ell) - \mathrm{softplus}(-u) - \mathrm{softplus}(u)`
   * - :math:`\theta \geq \ell` (lower only)
     - :math:`\theta = \ell + e^{u}`
     - :math:`u`
   * - :math:`\theta \leq h` (upper only)
     - :math:`\theta = h - e^{-u}`
     - :math:`-u`

Smooth bijections (rather than hard rejection at the boundary) are
essential for HMC: gradients stay finite everywhere and finite-stepsize
leapfrog trajectories can never escape the physical support. The
per-dimension :math:`\ln|g_i'|` is summed into ``lnp_jacobian`` so
that samples drawn uniformly in :math:`\mathbf{u}` correspond to
samples drawn from the intended density in :math:`\theta`.

Base Prior Convention
~~~~~~~~~~~~~~~~~~~~~

Only the **bounds** of each Prospector prior are consumed by
``build_log_posterior_fn`` — the prior density itself is not
evaluated. Combined with the change-of-variables Jacobian, this is
equivalent to placing a *uniform prior on each parameter's bounded
interval*, regardless of whether the underlying
:py:class:`~prospect.models.priors.Prior` was declared ``TopHat``,
``Normal``, ``LogUniform``, etc.

Practical consequences:

* To impose a log-uniform prior on mass, declare a ``TopHat`` prior
  on ``logmass`` rather than a ``LogUniform`` prior on ``mass``. The
  Jacobian of the sigmoid bijection on ``logmass`` then yields
  exactly the intended log-uniform density on ``mass``.
* Informative per-parameter priors (e.g. a Gaussian on redshift)
  must be added explicitly as an extra term in the spatial-prior
  set, or by pre-transforming the parameter so that a uniform
  density on the transformed variable matches the desired density.

Spatial Priors
~~~~~~~~~~~~~~

The ``lnp_spatial`` term is delegated to an optional
:py:class:`~prospect.models.spatial_priors.SpatialPriorSet`, evaluated
on the **physical** :math:`\theta` (post-transform, so smoothing
scales and radii have direct physical meaning). Two priors ship
with the package:

* :py:class:`~prospect.models.spatial_priors.GMRFPrior` — a Gaussian
  Markov Random Field penalising squared differences between
  4-connected neighbouring pixels of a given parameter map, with
  user-supplied strength :math:`\lambda` per parameter.
* :py:class:`~prospect.models.spatial_priors.RadialAGNPrior` — a
  radial Gaussian penalty on AGN-related maps that pulls AGN
  contributions towards the grid centre with scale
  :math:`r_{\mathrm{scale}}`.

Multiple spatial priors combine additively through
:py:class:`~prospect.models.spatial_priors.SpatialPriorSet`. See
:doc:`priors` for the explicit functional forms.

Spatial priors are **JAX-only**: the NumPy path does not apply them.
In practice this is fine because emcee/dynesty are used on small
grids where per-pixel priors alone are tractable, while large grids
(where GMRF smoothing actually matters for identifiability) are run
through NUTS.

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
