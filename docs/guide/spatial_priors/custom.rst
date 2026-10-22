Writing your own spatial prior
==============================

A spatial prior is a subclass of :py:class:`~spased.priors.SpatialPrior`
with one method, ``log_prior(params, layout)``, which returns a scalar
log-density. ``params`` maps every parameter to its value in its field shape:
shared ones as ``(N,)`` vectors, spatial ones as ``(n_y, n_x)`` maps (or
``(n_y, n_x, N)`` with ``N`` components per pixel). ``layout`` is the model's
:py:class:`~spased.models.parameter_layout.ParameterLayout`: the grid shape,
which parameters are free, and their priors and bounds. The prior runs inside
the JAX log-posterior, so it must use ``jax.numpy`` and no Python ``if`` on
parameter values (checks on names and shapes are fine).

For example, a prior that the metallicity follows a linear radial gradient,
with some scatter:

.. code-block:: python

   import jax.numpy as jnp
   from spased.priors import SpatialPrior

   class MetallicityGradientPrior(SpatialPrior):
       """logzsol ~ Normal(z0 + slope * r, sigma), r in model pixels from the centre."""

       def __init__(self, z0=0.0, slope=-0.02, sigma=0.3, center=None):
           self.z0, self.slope, self.sigma, self.center = z0, slope, sigma, center

       def log_prior(self, params, layout):
           if (not layout.is_free("logzsol")                # static checks: fine
                   or "logzsol" not in layout.spatial_names):
               return 0.0
           n_y, n_x = layout.grid_shape
           z = params["logzsol"]                              # (n_y, n_x) map
           yc, xc = self.center or ((n_y - 1) / 2, (n_x - 1) / 2)
           y, x = jnp.mgrid[:n_y, :n_x]
           r = jnp.hypot(y - yc, x - xc)
           return -0.5 * jnp.sum(((z - self.z0 - self.slope * r) / self.sigma)**2)

       def parameter_names(self):
           return ("logzsol",)      # the maps it acts on: one spatial prior per map

   spatial_priors = [ContinuityPrior(pixel_sigma={"logmass": 0.1}), MetallicityGradientPrior()]

It adds to the per-pixel ``logzsol`` prior rather than replacing it.
``layout.spec(name).prior`` and ``layout.field_bounds(name)`` give a
parameter's prior and its bounds. To make a prior part of the library, put it
in its own module, ``spased/priors/<name>_prior.py``, and export it from
``spased/priors/__init__.py``.
