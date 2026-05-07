``prospect.models.spatial_priors``
==================================

Spatial priors for 2-D parameter fields. All three classes are JAX-based
(so that their log-prior contributes a differentiable term to the
posterior) and share the common ``log_prior`` signature

.. code-block:: python

   log_prior(theta, theta_index, spatial_param_names,
             spatial_n_per_pixel, n_y, n_x) -> float

This signature is what
:py:meth:`~prospect.models.jax_scene_model.JaxSceneModel.build_log_posterior_fn`
calls on every NUTS step.

.. currentmodule:: prospect.models.spatial_priors

GMRFPrior
---------

.. autoclass:: GMRFPrior
   :no-members:

**Purpose.** A Gaussian Markov Random Field (GMRF) on the 4-connected
pixel graph. For each configured parameter, it penalises squared
differences between horizontally and vertically adjacent pixels.

.. math::

   \ln p(\mathbf{x}) \;=\; -\frac{\lambda}{2} \!\!
     \sum_{\langle (i,j), (i',j')\rangle}\!\!
     (x_{i,j} - x_{i',j'})^2 .

See :doc:`../algorithm/priors` for the design rationale.

Arguments
^^^^^^^^^

``smoothing : dict``
    Maps spatial parameter name to a smoothing strength
    :math:`\lambda`. A parameter not listed receives no smoothing.
    Example:
    ``{"logmass": 1.0, "logzsol": 2.0, "logsfr_ratios": 0.5}``.

Methods
^^^^^^^

.. automethod:: GMRFPrior.log_prior

For each configured spatial parameter, reshapes the theta slice into
an ``(n_y, n_x)`` field (or ``(n_y, n_x, N_sub)`` for multi-component
parameters), computes vertical and horizontal differences, and adds
:math:`-\lambda/2 \, \sum (\Delta x)^2` to the total. Multi-component
parameters are regularised component-wise (each SFH bin smoothed
independently).

RadialAGNPrior
--------------

.. autoclass:: RadialAGNPrior
   :no-members:

**Purpose.** Penalise AGN contributions away from the grid centre.
For each configured parameter (default ``fagn``, ``agn_tau``),

.. math::

   \ln p(x_i) \;=\; -\frac{1}{2}\,\frac{r_i^2}{r_{\text{scale}}^2}\,
     x_i^2 ,

where :math:`r_i` is the Euclidean pixel distance to the grid centre.
See :doc:`../algorithm/priors`.

Arguments
^^^^^^^^^

``r_scale : float``
    Scale radius in **pixels**. Smaller values confine AGN emission
    more tightly to the centre. Default: 2.0.

``param_names : list of str, optional``
    Which spatial parameters to apply this prior to. Default:
    ``["fagn", "agn_tau"]``.

Methods
^^^^^^^

.. automethod:: RadialAGNPrior.log_prior

Constructs an :math:`(n_y, n_x)` array ``r_i`` of pixel distances
to the grid centre once and reuses it for every configured parameter.
For multi-component parameters, the radial weight is broadcast along
the component axis.

GMRF Whitening Helpers
----------------------

These functions implement the 2-D-DCT-based non-centred
reparameterization used by
:py:meth:`~prospect.models.jax_scene_model.JaxSceneModel.build_log_posterior_fn`
when ``whiten_gmrf`` is supplied. See :doc:`../algorithm/reparameterization`
for the algorithmic background.

.. autofunction:: gmrf_dct_eigenvalues

   Returns the :math:`(n_y, n_x)` array of Neumann-Laplacian
   eigenvalues used by the whitening transforms,

   .. math::

      \mu_{k_y, k_x} = 4\sin^2\!\bigl(\tfrac{\pi k_y}{2 n_y}\bigr)
                     + 4\sin^2\!\bigl(\tfrac{\pi k_x}{2 n_x}\bigr) .

.. autofunction:: gmrf_whiten_inverse

   Map a whitened sampling-space variable :math:`z \sim \mathcal{N}(0, I)`
   to a field :math:`x \sim \mathcal{N}(0, Q^{-1})` with
   :math:`Q = \lambda L` (where :math:`L` is the 4-connected
   Neumann Laplacian). Used inside ``log_posterior(u)`` to substitute
   the whitened slice of ``u`` back to the GMRF-distributed slice the
   prior expects. The constant offset (eigenvalue 0) is given finite
   variance ``zero_mode_var`` to make the prior proper.

.. autofunction:: gmrf_whiten_forward

   Inverse of :func:`gmrf_whiten_inverse`. Used by ``unconstrain_fn``
   so that a MAP estimate (or any physical-space :math:`\theta`) maps
   correctly into the sampler's whitened coordinates.

SpatialPriorSet
---------------

.. autoclass:: SpatialPriorSet
   :no-members:

**Purpose.** Combine multiple spatial priors into a single log-prior
by summation. Inside the log-posterior the set is evaluated once per
NUTS step:

.. code-block:: python

   lnp_spatial = spatial_priors.log_prior(theta, theta_index,
                                          spatial_names, spatial_npp,
                                          n_y, n_x)

Methods
^^^^^^^

.. automethod:: SpatialPriorSet.log_prior

Loops over ``self.priors`` and accumulates their ``log_prior``
contributions. Because the ``priors`` list is static and the loop is
unrolled at JAX trace time, no Python overhead enters the compiled
log-posterior.
