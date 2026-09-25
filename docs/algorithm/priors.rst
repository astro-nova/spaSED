Priors
======

Prospector 2D uses two *kinds* of priors:

1. **Per-element priors** — the familiar ``Uniform``, ``Normal``,
   ``TopHat``, etc. attached to each parameter. In the 2-D setting,
   these are expanded element-wise over every pixel's slot by
   :py:meth:`~prospect.models.jax_scene_model.JaxSceneModel._expand_prior` and
   evaluated by the standard Prospector machinery
   (:py:meth:`~prospect.models.parameters.ProspectorParams.prior_product`).

2. **Spatial priors** — cross-pixel priors that encode the idea that
   neighbouring pixels are physically related. Two are provided:

   * :py:class:`~prospect.models.spatial_priors.GMRFPrior`, a Gaussian
     Markov Random Field that penalises differences between adjacent
     pixels.
   * :py:class:`~prospect.models.spatial_priors.RadialAGNPrior`, which
     penalises AGN parameters away from the galaxy centre.

Spatial priors are implemented in JAX (so they add a differentiable
term to the log-posterior) and plug into
:py:meth:`~prospect.models.jax_scene_model.JaxSceneModel.build_log_posterior_fn`
through a
:py:class:`~prospect.models.spatial_priors.SpatialPriorSet`. (The 2-D
model is JAX-only; the old numpy/emcee back-end has been removed.)

Per-Element Priors
------------------

These are the usual Prospector priors. In the 2-D setting the main
subtlety is that the *same* user-supplied prior gets broadcast over
every pixel; the bounds / parameters of the prior are tiled to
length :math:`n_\text{pix} \cdot N_{\text{sub}}` so the prior
evaluates element-wise and then sums.

Sampling in unconstrained space (the JAX path) additionally reads the
prior's ``bounds()`` method and uses them to construct a bijective
reparametrization; see :doc:`sampling`.

Gaussian Markov Random Field
----------------------------

The :py:class:`~prospect.models.spatial_priors.GMRFPrior` implements a
first-order 4-connected GMRF:

.. math::
   :label: gmrf

   \ln p(\mathbf{x}) \;=\; -\frac{\lambda}{2}
     \!\! \sum_{\langle (i,j),(i',j')\rangle}\!\!
     \bigl(x_{i,j} - x_{i',j'}\bigr)^2 ,

where the sum is over all horizontally and vertically adjacent pixel
pairs. This is an *improper* prior (the zero-mode is unconstrained)
that acts as a smoothing regularizer. Equivalently,
:math:`\mathbf{x}` is governed by a precision matrix
:math:`\Lambda = \lambda L`, where :math:`L` is the 4-connected
graph Laplacian on the pixel grid.

Implementation (JAX):

.. code-block:: python

   field = vals.reshape(n_y, n_x)
   diff_v = field[1:, :] - field[:-1, :]
   diff_h = field[:, 1:] - field[:, :-1]
   lnp = -0.5 * lam * (jnp.sum(diff_v**2) + jnp.sum(diff_h**2))

For multi-component parameters (e.g. ``logsfr_ratios`` with 6 bins per
pixel), each component is regularised *independently* — the prior
penalises spatial variation of each SFH bin, not cross-bin
correlations.

**Per-parameter smoothing strengths.** The constructor takes a dict
``smoothing = {param_name: lambda, ...}``. Parameters not listed
receive no spatial smoothing. A typical configuration for a 20×20
Pan-STARRS-style fit:

.. code-block:: python

   GMRFPrior(smoothing={
       "logmass":        100.0,  # ~0.1 dex neighbour steps
       "logzsol":        400.0,  # ~0.05 dex: metallicity varies slowly
       "logsfr_ratios":   50.0,  # ~0.14 dex: SFH can change across features
       # dust2: no smoothing — ISM is genuinely patchy
   })

**How to choose λ.** :math:`\lambda` is a *precision* (inverse squared
variance) on neighbour differences. A single adjacent-pixel difference
therefore has characteristic scale

.. math::

   \sigma_{\text{neigh}} \;\sim\; 1 / \sqrt{\lambda}
   \qquad\Longleftrightarrow\qquad
   \lambda \;\sim\; 1 / \sigma_{\text{neigh}}^2 ,

**in the parameter's own units**. Choose :math:`\lambda` from the
pixel-to-pixel smoothness you actually want. For dex-valued parameters
(``logmass``, ``logzsol``, ``logsfr_ratios``) a *smooth* map means
neighbour steps of only ~0.05–0.1 dex, i.e.
:math:`\lambda \sim 100\text{–}400`.

.. warning::

   :math:`\lambda \sim 1` corresponds to ~1 dex neighbour steps — i.e.
   **essentially no smoothing**. This is why visibly smooth maps need
   :math:`\lambda` of order 100, not order 1. An earlier version of this
   page suggested :math:`\lambda \sim 4` from
   :math:`\sigma_{\text{neigh}} \sim 0.5` dex; that allows half-dex jumps
   between adjacent pixels and is *not* smooth.

Use :py:func:`~prospect.models.spatial_priors.lambda_from_pixel_sigma`
to convert a target :math:`\sigma_{\text{neigh}}` to :math:`\lambda`.
Lower values allow more high-frequency structure; much higher values
will iron out real gradients. When you also turn on whitening, the
``whiten_gmrf`` strength for a parameter **must equal** its
``GMRFPrior`` smoothing.

**Why first-order GMRF and not a Gaussian Process?** A full GP prior
has a dense covariance matrix, :math:`\mathcal{O}(n_{\text{pix}}^3)`
to evaluate, which is prohibitive above :math:`\sim 20 \times 20`. The
GMRF approximation is sparse and local, with log-prior evaluation
:math:`\mathcal{O}(n_{\text{pix}})`, and it captures the same intuition
of "neighbouring pixels are correlated". For typical survey PSFs,
first-order is sufficient because the PSF itself already couples
nearby pixels; the spatial prior is a gentle additional regularizer.

**Sampling efficiency.** A strong GMRF prior couples all pixels of a
parameter through a slanted, high-dimensional Gaussian — geometry
that NUTS with a diagonal mass matrix struggles to follow. The JAX
sampler offers an opt-in **whitening reparameterization** that uses
the 2-D DCT to absorb the GMRF correlation structure into a change
of variables, reducing GMRF-induced correlation in the sampler's working
coordinates. See :doc:`reparameterization` for details. The posterior
itself is unchanged; whitening only affects how efficiently the
sampler explores it.

Radial AGN Prior
----------------

AGN emission is expected to be concentrated at the galactic nucleus.
:py:class:`~prospect.models.spatial_priors.RadialAGNPrior` encodes this
as a Gaussian prior whose variance grows with radius:

.. math::
   :label: radial_agn

   \ln p\!\bigl(f_{\mathrm{agn}, i}\bigr) \;=\;
     -\frac{1}{2}\,\frac{r_i^2}{r_{\text{scale}}^2}\, f_{\mathrm{agn}, i}^2 ,

where :math:`r_i` is the pixel distance to the grid centre and
:math:`r_{\text{scale}}` controls how sharply AGN emission is confined
(in pixels). The default
:math:`r_{\text{scale}} = 2` pix works well for well-centred galaxies
on grids :math:`\gtrsim 10 \times 10`; tighter values (1 pix) enforce
pure nuclear emission, looser values (5 pix) are appropriate for
galaxies where the AGN wind is spatially extended.

By default the prior is applied to both ``fagn`` and ``agn_tau``, but
this is configurable via the ``param_names`` argument.

SpatialPriorSet
---------------

Multiple spatial priors are summed by
:py:class:`~prospect.models.spatial_priors.SpatialPriorSet`:

.. code-block:: python

   gmrf = GMRFPrior(smoothing={"logmass": 100.0, "logzsol": 400.0})
   agn  = RadialAGNPrior(r_scale=2.0)
   spatial_priors = SpatialPriorSet([gmrf, agn])

Inside
:py:meth:`~prospect.models.jax_scene_model.JaxSceneModel.build_log_posterior_fn`,
``spatial_priors.log_prior(theta, ...)`` is added to the log-posterior
on every sampling step. Because everything is JAX, the gradient of
the prior is provided automatically and feeds directly into NUTS.

Extensibility
-------------

Adding a new spatial prior is a matter of implementing a class with a
``log_prior`` method of the signature

.. code-block:: python

   def log_prior(self, theta, theta_index, spatial_param_names,
                 spatial_n_per_pixel, n_y, n_x) -> jnp.ndarray: ...

and adding it to the ``SpatialPriorSet``. For example, a radial
metallicity-gradient prior could penalise deviations from a
best-fit :math:`\log Z(r) = a + b\,r` profile; the implementation is
analogous to ``RadialAGNPrior`` but with a non-zero mean.
