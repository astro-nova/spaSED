Spatial priors
==============

The parameter priors of :doc:`parameters` act on each pixel separately.
Spatial priors link the pixels to each other, and they are the main
regularisation of a fit: without them, faint pixels are fitted almost
independently and the maps become noisy, while with them each pixel borrows
information from its neighbours. Two spatial priors are available, and they
are passed to the optimiser and the sampler as a list (or a
:py:class:`~prospect.models.spatial_priors.SpatialPriorSet`). The review page
:doc:`/review/likelihood_priors` gives the mathematical details.

Smoothness: the GMRF prior
--------------------------

:py:class:`~prospect.models.spatial_priors.GMRFPrior` penalises differences
between neighbouring pixels (above, below, left and right) of each parameter
you list:

.. math::

   \ln p(\mathbf{x}) = -\frac{\lambda}{2} \sum_{i \sim j} (x_i - x_j)^2 .

.. code-block:: python

   spatial_priors = [GMRFPrior(smoothing={"logmass": 100, "logzsol": 400, "logsfr_ratios": 50})]

Parameters that are not listed are not smoothed. A parameter with several
values per pixel, such as ``logsfr_ratios``, has each of its components
smoothed separately with the same :math:`\lambda`.

Choosing the smoothing strength
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:math:`\lambda` is a *precision* on neighbour differences: under the prior
alone, the step from one pixel to the next is roughly Gaussian with standard
deviation :math:`1/\sqrt{\lambda}`, in the parameter's own units. So the
natural way to choose it is to decide how large a step between neighbouring
pixels is plausible, and invert:

.. math::

   \lambda = \frac{1}{\sigma_{\rm step}^2} .

:py:func:`~prospect.models.spatial_priors.lambda_from_pixel_sigma` does this
conversion. A value of :math:`\lambda \approx 1` allows neighbouring pixels to
differ by about 1 dex, which is essentially no smoothing; visibly smooth maps
of logarithmic parameters need :math:`\lambda` of order 100. Some starting
points:

.. list-table::
   :header-rows: 1
   :widths: 20 12 18 50

   * - Parameter
     - λ
     - Step between neighbours
     - Reasoning
   * - ``logmass``
     - ~100
     - 0.1 dex
     - Mass distributions are smooth, but structure such as spiral arms and
       clumps should survive.
   * - ``logzsol``
     - ~400
     - 0.05 dex
     - Metallicity gradients are usually gentle, and broadband data constrain
       metallicity only weakly.
   * - ``logsfr_ratios``
     - ~50
     - 0.14
     - Star formation histories are spatially coherent, but localised star
       formation is possible.
   * - ``dust2``
     - 0–10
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

:py:class:`~prospect.models.spatial_priors.RadialAGNPrior` expresses the
expectation that AGN emission comes from the nucleus. At a distance :math:`r`
(in model pixels) from the AGN centre, it acts as a Gaussian on each listed
parameter, centred on its "no AGN" value :math:`x_{\rm off}`, whose width
shrinks as :math:`r_{\rm scale}/r`:

.. math::

   \ln p(x_i) = -\frac{1}{2}\,\frac{r_i^2}{r_{\rm scale}^2}\,(x_i - x_{\rm off})^2 .

.. code-block:: python

   spatial_priors = [
       GMRFPrior(smoothing={"logmass": 100, "logzsol": 400, "logsfr_ratios": 50}),
       RadialAGNPrior(r_scale=2.0, param_names=["fagn", "fagn_bbb"]),
   ]

A few things to keep in mind:

* :math:`x_{\rm off}` is the lower bound of the parameter's prior: 0 for
  ``fagn`` or ``fagn_bbb`` with a ``TopHat(0, ...)`` prior, the floor of the
  range for ``log_fagn_bbb``. Set it with ``off_values={name: value}``.
* Choose ``r_scale`` close to the half-width of the PSF in model pixels: the
  AGN is a point source, spread out only by the PSF.
* Its default ``param_names`` are ``["fagn", "fagn_bbb", "log_fagn_bbb"]``.
  ``agn_tau`` is not an amplitude; leave it shared or fixed.
* It only affects parameters that are spatial and free.

By default the prior is centred on the middle of the model grid. If the
nucleus is elsewhere, pass ``center=(y, x)`` in model-grid pixels (0-based,
pixel centres at integers). A peak measured on an observed image converts
with :py:func:`~prospect.models.image_geometry.observation_to_model_pixel`:

.. code-block:: python

   from prospect.models.image_geometry import observation_to_model_pixel

   yx = observation_to_model_pixel((41.2, 38.7), obs_f160w, grid)
   RadialAGNPrior(r_scale=2.0, param_names=["fagn", "fagn_bbb"], center=yx)

The centre can also be a pair of shared model parameters. Fixed, they simply
keep the position with the model; free, it is fitted:

.. code-block:: python

   from prospect.models.spatial_priors import agn_center_config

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
is wrapped in a :py:class:`~prospect.models.spatial_priors.SpatialPriorSet`
automatically. The same list must be passed to every function that evaluates
the posterior: :py:func:`~prospect.fitting.jax_sampling.run_jax_optimize`, the
mass-matrix estimators, :py:func:`~prospect.fitting.jax_sampling.run_jax_nuts`
and :py:func:`~prospect.fitting.diagnostics.diagnose_posterior`.

A new spatial prior is a class with a ``log_prior`` method of the signature
below, written in JAX; the API page
(:py:class:`~prospect.models.spatial_priors.SpatialPriorSet`) describes the
arguments. A radial metallicity gradient, for example, could be written in the
same way as the radial AGN prior with a non-zero mean.

.. code-block:: python

   def log_prior(self, theta, theta_index, spatial_param_names,
                 spatial_n_per_pixel, n_y, n_x): ...

With the priors chosen, everything is in place for the fit (:doc:`fitting`).
