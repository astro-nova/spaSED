Spatial priors
==============

The parameter priors of :doc:`parameters` act on each pixel separately.
Spatial priors link the pixels to each other, and they are the main
regularisation of a fit: without them, faint pixels are fitted almost
independently and the maps become noisy, while with them each pixel borrows
information from its neighbours. Two spatial priors are available, and they
are passed to the optimiser and the sampler as a list (or a
:py:class:`~spased.priors.SpatialPriorSet`). The review page
:doc:`/review/likelihood_priors` gives the mathematical details.

All priors live in the :py:mod:`spased.priors` package, one module per
spatial prior (``gmrf_prior``, ``agn_prior``); the per-parameter
distributions are in ``spased.priors.distributions``. Everything you need
imports from the package:

.. code-block:: python

   from spased.priors import TopHat, GMRFPrior, RadialAGNPrior, agn_center_config

Smoothness: the GMRF prior
--------------------------

:py:class:`~spased.priors.GMRFPrior` penalises differences
between neighbouring pixels (above, below, left and right) of each parameter
you list, measured in units of the parameter's prior scale :math:`s`:

.. math::

   \ln p(\mathbf{x}) = -\frac{\lambda}{2} \sum_{i \sim j}
   \left(\frac{x_i - x_j}{s}\right)^2 .

:math:`s` is the half-width of the prior's central 68% interval
(:py:func:`~spased.priors.gmrf_prior_scale`): :math:`\sigma`
for a ``Normal`` prior, 0.34 times the width of a ``TopHat``. It is read from
the model, so every pixel of a smoothed parameter must have the same prior.

.. code-block:: python

   spatial_priors = [GMRFPrior(smoothing={"logmass": 750, "logzsol": 200, "logsfr_ratios": 600})]

Parameters that are not listed are not smoothed. A parameter with several
values per pixel, such as ``logsfr_ratios``, has each of its components
smoothed separately with the same :math:`\lambda` (and each component's own
:math:`s`).

Choosing the smoothing strength
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:math:`\lambda` is a dimensionless *precision* on neighbour differences
measured in prior widths, so the same value means the same smoothness
relative to the prior for every parameter. Each penalty term has width
:math:`s/\sqrt{\lambda}`; under the prior alone, the typical step between
interior neighbours is a little smaller, :math:`s/\sqrt{2\lambda}`, because
each pixel is tied to four neighbours. So the natural way to choose it is to
decide how large a step between neighbouring pixels is plausible, and invert:

.. math::

   \lambda = \left(\frac{s}{\sigma_{\rm step}}\right)^2 .

:py:func:`~spased.priors.lambda_from_pixel_sigma` does this
conversion (``lambda_from_pixel_sigma(0.1, prior)`` for a step of 0.1 in the
parameter's units). :math:`\lambda = 100` allows steps of up to about 0.1
prior widths, and :math:`\lambda \approx 1` is essentially no smoothing. Some
starting points, for the priors of the tutorial (``TopHat(4, 12)`` for
``logmass``, :math:`s` = 2.73 dex; ``TopHat(-1.98, 0.19)`` for ``logzsol``,
0.74 dex; ``TopHat(-5, 5)`` for ``logsfr_ratios``, 3.41; ``TopHat(0, 4)`` for
``dust2``, 1.37):

.. list-table::
   :header-rows: 1
   :widths: 20 12 18 50

   * - Parameter
     - λ
     - Step between neighbours
     - Reasoning
   * - ``logmass``
     - ~750
     - 0.1 dex
     - Mass distributions are smooth, but structure such as spiral arms and
       clumps should survive.
   * - ``logzsol``
     - ~200
     - 0.05 dex
     - Metallicity gradients are usually gentle, and broadband data constrain
       metallicity only weakly.
   * - ``logsfr_ratios``
     - ~600
     - 0.14
     - Star formation histories are spatially coherent, but localised star
       formation is possible.
   * - ``dust2``
     - 0–20
     -
     - Dust is patchy and irregular.

The right value depends on the model grid: a finer grid has more similar
neighbours, and a given physical gradient becomes a smaller step per pixel, so
finer grids call for larger :math:`\lambda`. It also depends on what the data
can say. Where the data are informative the likelihood dominates and the
prior matters little; in faint outskirts the prior sets the map. A useful
check after a fit is to compare maps made with :math:`\lambda` a few times
larger and smaller.

Keeping in mind what the prior does
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The GMRF prior constrains only differences, not the overall level of a map:
adding a constant to every pixel leaves it unchanged. The level comes from the
data and from the parameter priors. A very large :math:`\lambda` flattens real
gradients, which is a modelling choice rather than something the sampler can
correct; posterior maps that are too smooth usually mean the prior is too
strong.

The AGN at the centre: the radial prior
---------------------------------------

:py:class:`~spased.priors.RadialAGNPrior` expresses the
expectation that AGN emission comes from the nucleus. At a distance :math:`r`
(in model pixels) from the AGN centre, it acts as a Gaussian on each listed
parameter, centred on its "no AGN" value :math:`x_{\rm off}`, whose width
shrinks as :math:`r_{\rm scale}/r`:

.. math::

   \ln p(x_i) = -\frac{1}{2}\,\frac{r_i^2}{r_{\rm scale}^2}\,(x_i - x_{\rm off})^2 .

.. code-block:: python

   spatial_priors = [
       GMRFPrior(smoothing={"logmass": 750, "logzsol": 200, "logsfr_ratios": 600}),
       RadialAGNPrior(r_scale=2.0, param_names=["fagn", "fagn_bbb"]),
   ]

A few things to keep in mind:

* :math:`x_{\rm off}` is the lower bound of the parameter's prior: 0 for
  ``fagn`` or ``fagn_bbb`` with a ``TopHat(0, ...)`` prior, the floor of the
  range for ``log_fagn_bbb``. Set it with ``off_values={name: value}``.
* Choose ``r_scale`` close to the half-width of the PSF in model pixels: the
  AGN is a point source, spread out only by the PSF.
* Its default ``param_names`` are ``["fagn", "fagn_bbb", "log_fagn_bbb"]``.
  With the absolute AGN normalisations of :doc:`spectral_models`, name them:
  ``param_names=["log_lagn_5500"]`` (with ``off_values`` set to a luminosity
  that is negligible in your images). ``agn_tau`` and the broad-line and
  torus shape parameters are not amplitudes; leave them shared or fixed.
* It only affects parameters that are spatial and free.

By default the prior is centred on the middle of the model grid. If the
nucleus is elsewhere, pass ``center=(y, x)`` in model-grid pixels (0-based,
pixel centres at integers). A peak measured on an observed image converts
with :py:func:`~spased.models.image_geometry.observation_to_model_pixel`:

.. code-block:: python

   from spased.models.image_geometry import observation_to_model_pixel

   yx = observation_to_model_pixel((41.2, 38.7), obs_f160w, grid)
   RadialAGNPrior(r_scale=2.0, param_names=["fagn", "fagn_bbb"], center=yx)

The centre can also be a pair of shared model parameters. Fixed, they simply
keep the position with the model; free, it is fitted:

.. code-block:: python

   from spased.priors import agn_center_config

   shared, spatial = sm.scene_configs(
       ..., extra_shared=agn_center_config(yx, half_width=2.0))  # free, +-2 pix
   RadialAGNPrior(r_scale=2.0, param_names=["fagn", "fagn_bbb"],
                  center=("agn_yc", "agn_xc"))

A free centre is informed only through where the fit puts the AGN light (the
likelihood does not see it directly), so a peak measured on a sharp image is
usually more precise. When it is free, each pixel's Gaussian is normalised
over the parameter's prior range; otherwise the prior alone would pull the
centre towards the middle of the grid. That normalisation needs ``TopHat``
(or ``Uniform``) priors on the penalised parameters.

Combining spatial priors
------------------------

Any number of spatial priors can be combined; their log-densities add. A list
is wrapped in a :py:class:`~spased.priors.SpatialPriorSet`
automatically. The same list must be passed to every function that evaluates
the posterior: :py:func:`~spased.fitting.jax_sampling.run_jax_optimize`, the
mass-matrix estimators, :py:func:`~spased.fitting.jax_sampling.run_jax_nuts`
and :py:func:`~spased.fitting.diagnostics.diagnose_posterior`.

Writing your own spatial prior
------------------------------

A spatial prior is a subclass of :py:class:`~spased.priors.SpatialPrior`
with one method, ``log_prior(params, layout)``, which returns a scalar
log-density. ``params`` maps every parameter to its value in its field shape:
shared ones as ``(N,)`` vectors, spatial ones as ``(n_y, n_x)`` maps (or
``(n_y, n_x, N)`` with ``N`` components per pixel). ``layout`` is the model's
:py:class:`~spased.models.parameter_layout.ParameterLayout`: the grid shape,
which parameters are free, and their priors and bounds. The prior runs inside
the JAX log-posterior, so it must use ``jax.numpy`` and no Python ``if`` on
parameter values (checks on names and shapes are fine). For example, a prior
that the metallicity follows a linear radial gradient, with some scatter:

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

   spatial_priors = [GMRFPrior(smoothing={"logmass": 750}), MetallicityGradientPrior()]

It adds to the per-pixel ``logzsol`` prior rather than replacing it.
``layout.spec(name).prior`` and ``layout.field_bounds(name)`` give a
parameter's prior and its bounds, as :py:class:`~spased.priors.GMRFPrior`
uses to read each prior's width. To make a prior part of the library, put it in its own module,
``spased/priors/<name>_prior.py``, and export it from
``spased/priors/__init__.py``.

With the priors chosen, everything is in place for the fit (:doc:`fitting`).
