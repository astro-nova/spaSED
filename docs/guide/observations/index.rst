Defining observations
=====================

A fit starts with two things: the *model grid*, on which the galaxy is
described, and a list of observations, one per photometric band. Every model
pixel gets its own spectrum; for each band, the model images are made on the
model grid, convolved with that band's PSF and integrated over that band's
pixels. The images therefore keep their own pixel scales and resolutions, and
the rules on this and the following pages are what make that possible.

A typical set-up, with filter curves read from files and PSFs supersampled
relative to their images:

.. code-block:: python

   from sedpy.observate import Filter

   grid = PixelGrid(n_x=nx, n_y=ny, pixel_scale=0.1)      # the finest image's scale

   obs_list = []
   for band in bands:
       wave, trans = np.loadtxt(f"filters/{band}.dat", unpack=True)  # Angstrom, throughput
       obs_list.append(ImageObservation(
           flux=data[band]["sci"],                 # 2D image
           uncertainty=data[band]["unc"],          # 1-sigma, same units as flux
           mask=data[band]["mask"],                # True = bad pixel
           filter_name=Filter(band, data=(wave, trans)),
           psf=data[band]["psf"],
           psf_supersampling=data[band]["pxscale"] / data[band]["psf_pxscale"],
           pixel_scale=data[band]["pxscale"],      # arcsec per image pixel
           model_pixel_scale=grid.pixel_scale,
           zeropoint=data[band]["zp"],             # image in counts; omit if in maggies
           error_floor=0.02))                      # 2% systematic floor

The order of ``obs_list`` does not matter, but it is kept everywhere: model
images, photometry and diagnostics are always returned in the same order.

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
