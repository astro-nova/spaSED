Defining observations
=====================

A fit starts with two things: the *model grid*, on which the galaxy is
described, and an :py:class:`~spased.observation.ObservationSet` holding one
image per photometric band. Every model
pixel gets its own spectrum; for each band, the model images are made on the
model grid, convolved with that band's PSF and integrated over that band's
pixels. The images therefore keep their own pixel scales and resolutions, and
the rules on this and the following pages are what make that possible.

A typical set-up, with filter curves read from files and PSFs supersampled
relative to their images:

.. code-block:: python

   from sedpy.observate import Filter
   from spased.observation import ObservationSet

   grid = PixelGrid(n_x=nx, n_y=ny, pixel_scale=0.1)      # the finest image's scale

   obs = ObservationSet()
   for band in bands:
       wave, trans = np.loadtxt(f"filters/{band}.dat", unpack=True)  # Angstrom, throughput
       obs.add_band(
           name=band,
           image=data[band]["sci"],                # 2D image
           uncertainty=data[band]["unc"],          # 1-sigma, same units as the image
           mask=data[band]["mask"],                # True = bad pixel
           filter=Filter(band, data=(wave, trans)),
           psf=data[band]["psf"],
           psf_supersampling=data[band]["pxscale"] / data[band]["psf_pxscale"],
           pixel_scale=data[band]["pxscale"],      # arcsec per image pixel
           flux_unit="counts", zeropoint=data[band]["zp"],   # or e.g. flux_unit="maggies"
           error_floor=0.02)                       # 2% systematic floor

Every function that needs the observations takes this set. Each prepares it on
the model grid when it needs to (``obs.prepare(grid)``: one
:py:class:`~spased.observation.image_observation.ImageObservation` per band,
its PSF resampled to the model pixel scale; cached per grid). The order of the
bands does not matter, but it is kept everywhere: model images, photometry and
diagnostics are always returned in the same order.

.. toctree::
   :maxdepth: 1

   grid
   images
   filters
   psfs
   rebinning
   checklist

How the forward model uses the images is described in
:doc:`/technical/observations/index`.
