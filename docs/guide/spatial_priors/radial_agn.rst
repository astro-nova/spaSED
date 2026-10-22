An amplitude at the centre: the radial decay prior
==================================================

:py:class:`~spased.priors.RadialDecayPrior` expresses the expectation that a
kind of emission (typically the AGN) comes from a centre. The amplitude is a
spatial parameter (:doc:`/guide/spectral/agn/index`); this prior lets it be
large at the centre and pulls it toward an explicit off value
:math:`x_{\rm off}` with increasing distance :math:`r` (in model pixels) from
the centre. It is not a surface-brightness profile (not an exponential disk
or a half-light radius). At each pixel it is
a Gaussian around :math:`x_{\rm off}` whose width shrinks as
:math:`r_{\rm scale}/r`:

.. math::

   \ln p(x_i) = -\frac{1}{2}\,\frac{r_i^2}{r_{\rm scale}^2}\,(x_i - x_{\rm off})^2 .

.. code-block:: python

   spatial_priors = [
       ContinuityPrior(pixel_sigma={"logmass": 0.1, "logzsol": 0.05}),
       RadialDecayPrior(r_scale=2.0, param_names=["fagn", "fagn_bbb"],
                        off_values={"fagn": 0.0, "fagn_bbb": 0.0}),
   ]

.. list-table::
   :header-rows: 1
   :widths: 20 25 55

   * - Argument
     - Default
     - Meaning
   * - ``r_scale``
     - required
     - in model pixels; choose it close to the half-width of the PSF in model
       pixels, since the AGN is a point source spread out only by the PSF
   * - ``param_names``
     - required
     - the amplitude parameters to penalise (free spatial maps)
   * - ``off_values``
     - required for every listed parameter
     - ``{name: value}``, the "off" value of each parameter in its own units
   * - ``center``
     - the middle of the grid
     - ``(y, x)`` in model pixels, or a pair of shared parameter names

A few things to keep in mind:

* :math:`x_{\rm off}` is always explicit: 0 for ``fagn`` or ``fagn_bbb``, and
  for an absolute amplitude such as ``log_lagn_5500`` a luminosity that is
  negligible in your images.
* Shape parameters (``agn_tau``, slopes, line ratios) are not amplitudes;
  leave them shared or fixed.
* The listed parameters must be spatial and free, and may not have another
  spatial prior (checked when the model is built).

The position of the nucleus
---------------------------

If the nucleus is not at the middle of the grid, pass ``center=(y, x)`` in
model-grid pixels (0-based, pixel centres at integers). A peak measured on an
observed image converts with
:py:func:`~spased.models.image_geometry.observation_to_model_pixel`:

.. code-block:: python

   from spased.models.image_geometry import observation_to_model_pixel

   yx = observation_to_model_pixel((41.2, 38.7), obs_f160w, grid)
   RadialDecayPrior(r_scale=2.0, param_names=["fagn", "fagn_bbb"],
                    off_values={"fagn": 0.0, "fagn_bbb": 0.0}, center=yx)

The centre can also be a pair of shared model parameters. Fixed, they simply
keep the position with the model; free, it is fitted:

.. code-block:: python

   from spased.priors import radial_center_config

   radial = RadialDecayPrior(r_scale=2.0, param_names=["fagn", "fagn_bbb"],
                             off_values={"fagn": 0.0, "fagn_bbb": 0.0},
                             center=("center_y", "center_x"))
   model = Model(components, params, grid, spatial_priors=[radial],
                 extra_shared=radial_center_config(yx, half_width=2.0))   # free, +-2 pix

A free centre is informed only through where the fit puts the AGN light (the
likelihood does not see it directly), so a peak measured on a sharp image is
usually more precise. When it is free, each pixel's Gaussian is normalised
over the parameter's prior range; otherwise the prior alone would pull the
centre towards the middle of the grid. That normalisation needs ``TopHat``
(or ``Uniform``) priors on the penalised parameters.

.. note::

   Figure to add: the allowed width of the AGN amplitude as a function of
   radius, with the PSF profile for comparison.
