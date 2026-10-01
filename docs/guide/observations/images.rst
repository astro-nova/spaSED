Image requirements
==================

Different pixel scales are fine
-------------------------------

Each band keeps its own pixel scale. The pixel scales do not have to be
integer multiples of each other: each image pixel receives exactly the flux of
the model-pixel areas it overlaps, so a 0.05" model grid can be fitted to
images at 0.05", 0.1", 0.13" or 0.6" alike:

.. code-block:: text

   Model grid:     0.05"/pix, 40 x 40  (2" x 2")
                       |  PSF convolution per band, then exact pixel integration
                       v
   HST F814W:      0.05"/pix, 40 x 40
   HST F160W:      0.10"/pix, 20 x 20
   Ground-based:   0.25"/pix,  8 x 8

Do not resample the images to a common pixel scale before the fit. Resampling
correlates the noise of neighbouring pixels, which the likelihood assumes to
be independent, and resampling to a coarser scale throws away resolution.

.. note::

   Diagram to add: the model grid and the footprints of three bands at
   different pixel scales, with the PSF of each.

Images must be centred and aligned
----------------------------------

There is no world-coordinate handling in the library. Cut the images so that
they are centred on the same position on the sky, have their axes along the
same directions, and are aligned to well below a pixel of the model grid; the
scene model then works entirely in these relative coordinates. By default:

* the image and the model grid share the same centre, and
* the image must cover exactly the model grid's footprint, so
  ``n_image * pixel_scale == n_model * model_pixel_scale`` along each axis.

Two options relax this:

``spatial_offset=(dy, dx)``
   Places the image centre at ``(dy, dx)`` arcseconds from the model grid
   centre, for cutouts that are not exactly concentric.

``allow_partial_overlap=True``
   Lets an image cover a different area from the model grid, for example when
   the model has a halo around the data, or when an image with large pixels
   cannot be cut to exactly the model footprint. Without it, a footprint
   mismatch raises an error, because flux falling off the edge of an image
   would otherwise disappear silently.

As an example, a Spitzer IRAC image at 0.6"/pix cannot cover a 2" field
exactly (three pixels cover 1.8", four cover 2.4"). One option is a 2.4" model
grid; another is a 3 × 3 cutout with ``allow_partial_overlap=True``, in which
case the outer 0.1" of the model contributes to no IRAC pixel.

Units and the zeropoint
-----------------------

The model predicts fluxes in maggies. If an image is already in maggies, leave
``zeropoint`` out. If it is in counts (or any unit with a known AB
zeropoint), pass the zeropoint and both the image and the uncertainty are
multiplied by :math:`10^{-0.4\,\mathrm{zp}}` when the observation is built. A
wrong zeropoint is the most common reason for a very large :math:`\chi^2` at
the start of a fit, and it also biases the starting mass map, which is
computed from the image flux.

Use integrated flux **per pixel**, not surface brightness. For Jy/pixel,
divide both flux and uncertainty by 3631; for µJy/pixel divide by 3.631e9.
For MJy/sr, first multiply by ``1e6 * (pixel_scale / 206265)**2`` to obtain
Jy/pixel for square pixels. Do not also supply a zeropoint after converting
to maggies. A counts zeropoint must match the image convention (counts or
counts/second, including any exposure-time normalization).

Backgrounds and neighbours
--------------------------

Subtract the estimated sky background before constructing observations; the
scene model has no fitted sky-offset term. Keep negative noisy fluxes:
clipping them to zero biases faint outskirts. Neighbouring sources must be
masked or included in the modelled field, with enough room for their PSF wings
if they affect the target.

Uncertainty maps
----------------

``uncertainty`` is a 1-sigma map, not a variance, inverse variance or weight
map. For an inverse-variance image, use ``1 / np.sqrt(ivar)`` where positive
and mask the remaining pixels. Include the relevant source and background
noise contributions. The likelihood assumes independent Gaussian image pixels
(:doc:`/technical/observations/likelihood`); drizzling and reprojection can
introduce correlations that a diagonal uncertainty map does not represent. A
fractional error floor also does not model correlated sky errors or a
band-wide calibration uncertainty.

The error floor
---------------

``error_floor`` adds a fractional systematic term to the uncertainty of every
pixel, in quadrature,

.. math::

   \sigma_i^2 \;\to\; \sigma_i^2 + (f_{\rm floor}\,|d_i|)^2 ,

where :math:`d_i` is the observed flux of the pixel. A floor of 0.01–0.02 is
recommended for two reasons. The spectral models reproduce real spectra, and
the emulator reproduces FSPS, only to a few per cent, so a bright pixel with a
signal-to-noise far above 50–100 would otherwise be fitted more tightly than
the model itself can support. The floor also caps the signal-to-noise of each
pixel, which keeps single-precision sampling accurate
(:doc:`/technical/precision`).

The mask
--------

Pass ``True`` for pixels that should be ignored: bad pixels, other sources,
or regions outside the detector. Internally the mask is inverted, so that
``obs.mask`` is ``True`` for the pixels that enter the likelihood. Pixels with
a non-finite flux or uncertainty, or a non-positive uncertainty, are masked
automatically when the scene model first sees the observations, so NaNs in a
masked region do no harm.
