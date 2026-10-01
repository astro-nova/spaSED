The AGN at the centre: the radial prior
=======================================

:py:class:`~spased.priors.RadialAGNPrior` expresses the expectation that AGN
emission comes from the nucleus. The AGN amplitude is a spatial parameter
(:doc:`/guide/spectral/agn/index`); this prior lets it be large at the
centre and pulls it to its "no AGN" value :math:`x_{\rm off}` with increasing
distance :math:`r` (in model pixels) from the AGN centre. At each pixel it is
a Gaussian around :math:`x_{\rm off}` whose width shrinks as
:math:`r_{\rm scale}/r`:

.. math::

   \ln p(x_i) = -\frac{1}{2}\,\frac{r_i^2}{r_{\rm scale}^2}\,(x_i - x_{\rm off})^2 .

.. code-block:: python

   spatial_priors = [
       GMRFPrior(smoothing={"logmass": 750, "logzsol": 200}),
       RadialAGNPrior(r_scale=2.0, param_names=["fagn", "fagn_bbb"]),
   ]

.. list-table::
   :header-rows: 1
   :widths: 20 25 55

   * - Argument
     - Default
     - Meaning
   * - ``r_scale``
     - 2.0
     - in model pixels; choose it close to the half-width of the PSF in model
       pixels, since the AGN is a point source spread out only by the PSF
   * - ``param_names``
     - ``["fagn", "fagn_bbb", "log_fagn_bbb"]``
     - the amplitude parameters to penalise
   * - ``off_values``
     - the lower bound of each prior
     - ``{name: value}``, the "no AGN" value of each parameter
   * - ``center``
     - the middle of the grid
     - ``(y, x)`` in model pixels, or a pair of shared parameter names

A few things to keep in mind:

* :math:`x_{\rm off}` is the lower bound of the parameter's prior by default:
  0 for ``fagn`` or ``fagn_bbb`` with a ``TopHat(mini=0, maxi=...)`` prior, the floor of
  the range for ``log_fagn_bbb``. With an absolute amplitude such as
  ``log_lagn_5500``, name it in ``param_names`` and set ``off_values`` to a
  luminosity that is negligible in your images.
* Shape parameters (``agn_tau``, slopes, line ratios) are not amplitudes;
  leave them shared or fixed.
* It only affects parameters that are spatial and free.

The position of the nucleus
---------------------------

If the nucleus is not at the middle of the grid, pass ``center=(y, x)`` in
model-grid pixels (0-based, pixel centres at integers). A peak measured on an
observed image converts with
:py:func:`~spased.models.image_geometry.observation_to_model_pixel`:

.. code-block:: python

   from spased.models.image_geometry import observation_to_model_pixel

   yx = observation_to_model_pixel((41.2, 38.7), obs_f160w, grid)
   RadialAGNPrior(r_scale=2.0, param_names=["fagn", "fagn_bbb"], center=yx)

The centre can also be a pair of shared model parameters. Fixed, they simply
keep the position with the model; free, it is fitted:

.. code-block:: python

   from spased.priors import agn_center_config

   shared, spatial = sm.scene_configs(
       params, extra_shared=agn_center_config(yx, half_width=2.0))   # free, +-2 pix
   RadialAGNPrior(r_scale=2.0, param_names=["fagn", "fagn_bbb"],
                  center=("agn_yc", "agn_xc"))

A free centre is informed only through where the fit puts the AGN light (the
likelihood does not see it directly), so a peak measured on a sharp image is
usually more precise. When it is free, each pixel's Gaussian is normalised
over the parameter's prior range; otherwise the prior alone would pull the
centre towards the middle of the grid. That normalisation needs ``TopHat``
(or ``Uniform``) priors on the penalised parameters.

.. note::

   Figure to add: the allowed width of the AGN amplitude as a function of
   radius, with the PSF profile for comparison.
