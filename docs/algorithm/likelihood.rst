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
block is one term in the scalar returned
to BlackJAX — see :ref:`jax-bayesian-framework` for how it combines
with the parameter densities, constraint Jacobian, and spatial priors.

.. code-block:: python

   safe_flux = jnp.where(mask, flux, 0.0)
   safe_var = jnp.where(mask, uncertainty**2, 1.0)
   weight = jnp.where(mask, 1.0 / safe_var, 0.0)
   residual = prediction - safe_flux
   lnp_data = -0.5 * jnp.sum(weight * residual**2)

Three implementation details matter:

* **Finite masked data.** Masked flux is replaced before residual
  arithmetic. Multiplying a residual by zero is insufficient because
  IEEE floating point defines ``0 * NaN`` as NaN.
* **Safe variance.** ``safe_var = jnp.where(mask, var, 1.0)`` prevents
  a division-by-zero for masked pixels whose variance is zero or
  non-finite. The ``1.0`` is arbitrary; the *numerator* is zero at
  those pixels, so the contribution to the sum is zero regardless.
The Gaussian normalisation is omitted because uncertainty is fixed and it
is constant with respect to the sampled parameters. This path accepts only
the base independent-Gaussian ``NoiseModel``. Custom noise subclasses are
rejected rather than silently ignored.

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
     \underbrace{\ln p_{\mathrm{parameter}}\bigl(\theta(\mathbf{u})\bigr)}_{\text{declared parameter priors}}
     \;+\;
     \underbrace{\ln p_{\mathrm{spatial}}\bigl(\theta(\mathbf{u})\bigr)}_{\text{spatial prior}}
     \;+\;
     \underbrace{\ln\Bigl|\det \tfrac{\partial \theta}{\partial \mathbf{u}}\Bigr|}_{\text{change-of-variables}}
     \;+\;\mathrm{const}.

The three terms correspond directly to three lines in ``log_posterior(u)``:

.. code-block:: python

   theta          = constrain(u)
   lnp_parameter  = parameter_log_prior(theta)
   lnp_jacobian   = log_det_jacobian(u)
   # predictions  = jax_predict(theta, ...)
   # lnp_data     = -0.5 * sum_b chi2_b + normalisation   (see above)
   lnp_spatial    = spatial_priors.log_prior(theta, ...)  # if provided
   return lnp_parameter + lnp_jacobian + lnp_data + lnp_spatial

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

Parameter Prior Convention
~~~~~~~~~~~~~~~~~~~~~~~~~~

The JAX posterior evaluates normalized densities for ``Uniform``/
``TopHat``, ``Normal``, ``StudentT``, ``ClippedNormal``, ``LogUniform``,
``LogNormal``, and ``Beta``. Bounds select the unconstrained bijection;
the density and the change-of-variables Jacobian are separate terms.
Unsupported prior classes are rejected explicitly. Configurations using
``depends_on`` are also rejected because this forward path does not apply
Prospector's Python dependency transforms while tracing JAX code.

NUTS uses ``include_transform_jacobian=True`` because it samples a density
in unconstrained coordinates. ``run_jax_optimize`` uses ``False`` so its
reported ``theta_map`` maximizes the posterior density in physical
parameter coordinates. These objectives differ for nonlinear bijections.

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

Spatial priors are specific to the JAX scene posterior.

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
