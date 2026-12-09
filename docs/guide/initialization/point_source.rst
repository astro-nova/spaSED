An unresolved nucleus
=====================

If the AGN is unresolved, you may already know more about its shape than
about its brightness or exact position. A point source lets you fit a total
luminosity and a centre. spaSED uses them to generate the luminosity map
that the spectral model needs in each pixel. If you want the images to
determine a more extended shape, you can fit the amplitude map itself with
a :doc:`radial prior </guide/spatial_priors/radial_agn>`.

For a spectral model with an absolute AGN amplitude ``log_lagn_5500``,
use the sectioned form of ``params``. Here the image gives you a first
guess ``(yc, xc)`` on the model grid. The example fits the centre within
two model pixels of that guess.

.. code-block:: python

   params = {
       "shared": {"zred": {"init": zred}},
       "spatial": {"logmass": {"prior": TopHat(mini=4, maxi=11), "init": 7.0}},
       "parametric": {
           "log_lagn_5500": {
               "model": "point",
               "model_params": {
                   "total": {"prior": TopHat(mini=3, maxi=14), "init": 11.0},
                   "yc": {"prior": TopHat(mini=yc-2, maxi=yc+2), "init": yc},
                   "xc": {"prior": TopHat(mini=xc-2, maxi=xc+2), "init": xc},
               },
           },
       },
   }
   # Include the other parameters needed by your stellar and AGN components.
   model = Model(sm, params, grid, spatial_priors=spatial_priors)

Supply the generated field only under ``parametric``. The fitted quantities
appear as shared parameters ``log_lagn_5500_total``, ``log_lagn_5500_yc``
and ``log_lagn_5500_xc``. The total is the log10 of the intrinsic
5500 Å luminosity in solar units, summed over the source. To hold the
position fixed, give ``yc`` and ``xc`` just an ``init`` value. Model pixel
centres are at integers starting at zero. To convert a centre measured in
an observed image, use ``observation_to_model_pixel((y, x), observation,
grid)`` from ``spased.models.image_geometry``.

The point deposits light on up to 3 × 3 model pixels with quadratic
B-spline weights. This lets the centre move smoothly through a pixel. The
deposition adds a spread of half a model pixel (standard deviation per
axis) before the instrumental PSF. Light deposited outside the grid falls
outside the fit. Within the grid, each pixel's own dust attenuates its
share before the usual PSF convolution and resampling.

.. figure:: /_static/figures/point_source_pixels.svg
   :alt: Two pixel maps with the same total luminosity. At a pixel centre most light lands in one pixel. Moving the source towards a pixel boundary shares more of that light with the neighbour.
   :width: 95%

   The same point source at two positions, before attenuation and PSF
   convolution. The cross marks the fitted centre. Each panel contains the
   full intrinsic luminosity.

At :doc:`initialisation </guide/fitting/index>`, the one-zone AGN
luminosity supplies the total and your configured centre sets the
position. The image refinement can adjust all three free source parameters.
Afterwards, ``initial.plot_maps(fields=["log_lagn_5500"])`` shows the
generated field. Plot the shared centre and total to inspect their
uncertainties in a sampled result.
