Preparing the observations
==========================

A fit starts with two things: the fine grid on which the galaxy is modelled,
and a list of observations, one per photometric band. This page describes
both, and the rules that connect them. The geometry behind these rules is
described in :doc:`/review/forward_model`.

The model grid
--------------

A :py:class:`~prospect.models.pixel_grid.PixelGrid` defines the field that is
fitted and the resolution of the parameter maps:

.. code-block:: python

   grid = PixelGrid(n_x=40, n_y=40, pixel_scale=0.05)   # a 2" x 2" field
   print(grid.shape, grid.extent)                        # (40, 40), (2.0, 2.0) arcsec

Every model pixel carries its own set of spatial parameters, so the grid
decides both the resolution of the maps and the size of the problem. A few
things guide the choice:

* **Sample the sharpest PSF.** The model pixels should be no larger than about
  half the FWHM of the sharpest PSF among your bands, so that the model can
  represent everything the best image resolves. For HST WFC3/IR (FWHM of about
  0.18") a grid of 0.06–0.09" is reasonable; for ground-based seeing of 0.7",
  a grid of about 0.3" is plenty.
* **Do not go much finer than that.** The number of free parameters grows with
  the number of model pixels, and so does the cost of each gradient. A grid
  finer than the data can constrain gives maps whose pixel-to-pixel structure
  is set by the spatial priors rather than by the data.
* **The model grid must be at least as fine as every image.** Model pixels are
  integrated into each image's pixels, never the other way round, and an image
  finer than the model grid is rejected.
* **Leave some room around the galaxy.** The PSF convolution assumes there is
  no emission outside the model grid, so light near the edge of the grid is
  convolved as if the surroundings were empty. A margin of about one PSF width
  around the region with appreciable flux avoids an edge effect.

The grid is centred on ``center=(y, x)``, which is ``(0, 0)`` by default. Only
positions relative to this centre matter, and all images are placed relative
to it.

One observation per band
------------------------

Each band becomes one
:py:class:`~prospect.observation.image_observation.ImageObservation`, holding
the image, its uncertainty and mask, the filter, the PSF, and the pixel scale:

.. code-block:: python

   obs_f160w = ImageObservation(
       flux=f160w_sci,                 # 2D image
       uncertainty=f160w_err,          # 2D 1-sigma uncertainty, same units as flux
       mask=~np.isfinite(f160w_sci),   # True = bad pixel
       filter_name="wfc3_ir_f160w",    # a sedpy filter name, or a sedpy Filter
       psf=f160w_psf,                  # here sampled at 0.05 arcsec/pixel
       psf_supersampling=2,            # twice as fine as the 0.1 arcsec image
       pixel_scale=0.1,                # arcsec per image pixel
       model_pixel_scale=grid.pixel_scale,
       zeropoint=25.95,                # the image is in counts; omit if already in maggies
       error_floor=0.02)               # 2% systematic floor on the uncertainties

   obs_list = [obs_f435w, obs_f606w, obs_f814w, obs_f125w, obs_f160w]

The order of ``obs_list`` does not matter, but it is kept everywhere: model
images, photometry and diagnostics are always returned in the same order.

Units and the zeropoint
~~~~~~~~~~~~~~~~~~~~~~~

The model predicts fluxes in maggies. If an image is already in maggies, leave
``zeropoint`` out. If it is in counts (or any unit with a known AB
zeropoint), pass the zeropoint and both the image and the uncertainty are
multiplied by :math:`10^{-0.4\,\mathrm{zp}}` when the observation is built. A
wrong zeropoint is the most common reason for a very large :math:`\chi^2` at
the start of a fit (see :doc:`fitting`), and it also biases the starting mass
map, which is computed from the image flux.

Use integrated flux **per pixel**, not surface brightness. For Jy/pixel,
divide both flux and uncertainty by 3631; for µJy/pixel divide by 3.631e9.
For MJy/sr, first multiply by ``1e6 * (pixel_scale / 206265)**2`` to obtain
Jy/pixel for square pixels. Do not also supply a zeropoint after converting
to maggies. A counts zeropoint must match the image convention (counts or
counts/second, including any exposure-time normalization).

Backgrounds and uncertainty maps
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Subtract the estimated sky background before constructing observations; the
standard scene model has no fitted sky-offset term. Keep negative noisy
fluxes: clipping them to zero biases faint outskirts. Neighboring sources
must be masked or included in the modeled field, with enough room for their
PSF wings if they affect the target.

``uncertainty`` is a 1-sigma map, not a variance, inverse variance or weight
map. For an inverse-variance image, use ``1 / np.sqrt(ivar)`` where positive
and mask the remaining pixels. Include the relevant source and background
noise contributions. The standard JAX likelihood assumes independent
Gaussian image pixels (:doc:`/review/likelihood_priors`); drizzle and
reprojection can introduce correlations that a diagonal uncertainty map
does not represent. A fractional error floor also does not model correlated
sky errors or a band-wide calibration uncertainty.

The error floor
~~~~~~~~~~~~~~~

``error_floor`` adds a fractional systematic term to the uncertainty of every
pixel, in quadrature,

.. math::

   \sigma_i^2 \;\to\; \sigma_i^2 + (f_{\rm floor}\,|d_i|)^2 ,

where :math:`d_i` is the observed flux of the pixel. A floor of 0.01–0.02 is
recommended for two reasons. The stock emulator reproduces the spectra it was
trained on to a few per cent, so a bright pixel with a signal-to-noise far
above 50–100 would otherwise be fitted more tightly than the model itself can
support, and the posterior would be shaped by emulator artefacts. The floor
also caps the signal-to-noise of each pixel, which keeps single-precision
sampling comfortably accurate (see :doc:`/review/precision`).

The mask
~~~~~~~~

Pass ``True`` for pixels that should be ignored: bad pixels, other sources,
or regions outside the detector. Internally the mask is inverted, so that
``obs.mask`` is ``True`` for the pixels that enter the likelihood. Pixels with
a non-finite flux or uncertainty, or a non-positive uncertainty, are masked
automatically when the scene model first sees the observations (through
:py:meth:`~prospect.observation.image_observation.ImageObservation.rectify`),
so NaNs in a masked region do no harm.

Filters
~~~~~~~

``filter_name`` is the name of a filter in sedpy's library, such as
``"wfc3_ir_f160w"``, ``"acs_wfc_f814w"``, ``"sdss_r0"``, ``"spitzer_irac_ch1"``
or ``"wise_w3"``. For a filter that sedpy does not have, build a sedpy
``Filter`` from its transmission curve and pass that object instead:

.. code-block:: python

   from sedpy.observate import Filter

   wave, trans = np.loadtxt("filters/Roman_WFI.F158.dat", unpack=True)   # Angstrom, throughput
   roman_f158 = Filter("roman_f158", data=(wave, trans))
   obs_f158 = ImageObservation(flux=..., uncertainty=..., mask=..., filter_name=roman_f158,
                               psf=..., pixel_scale=0.11, model_pixel_scale=grid.pixel_scale)

The filter curve must lie within the model's wavelength grid once redshifted.
The stock emulator covers 1000 Å to 30 µm in the rest frame, so a band whose
curve falls entirely outside :math:`(1+z)` times that range raises an error
when the observations are prepared.

That check detects no overlap, not necessarily incomplete overlap. Inspect
the full transmission curve at the fixed redshift, or across the entire
redshift prior if fitted. Missing UV or IR throughput can bias a partially
covered band even when preparation succeeds. See
:doc:`/review/stellar_emulator` for spectral support and
:doc:`/review/igm_absorption` for blue-band absorption.

The PSF
~~~~~~~

Give each band's PSF on that band's pixel scale, or on a finer grid with
``psf_supersampling`` set to the supersampling factor (for example 2 when each
PSF pixel is half an image pixel). When the observation is built, the PSF is
resampled onto the model grid: it is interpolated at the centres of model
pixels on an odd-sized grid centred on the PSF, and normalised to sum to one.
The odd size keeps the PSF centre on a pixel centre, so the convolution
introduces no half-pixel shift. A PSF supplied with an even size that is
narrower than about one of its own pixels triggers a warning, because moving
it to an odd grid then needs a half-pixel interpolation that is poorly
determined; a more finely supersampled PSF avoids this.

The resampled PSF is available as ``obs.psf``; it is worth a quick look (for
example its sum and its FWHM in model pixels) for each band.

Use a centered, background-subtracted kernel with enough extent to retain
the wings. Normalizing a truncated kernel does not restore those wings.
Increase the PSF cutout and model margin until predictions in the fitted
region are stable. A fine model grid cannot recover information lost to a
broad PSF; compare maps through the forward model, as in :doc:`results`.

How the images are placed on the model grid
-------------------------------------------

The scene model places every image on the sky relative to the model grid and
checks that the two cover the same area. By default:

* the image and the model grid share the same centre, and
* the image must cover exactly the model grid's footprint, so
  ``n_image * pixel_scale == n_model * model_pixel_scale`` along each axis.

The pixel scales do not have to be integer multiples of each other. Each image
pixel receives exactly the flux of the model-pixel areas it overlaps, so a
0.05" model grid can be fitted to images at 0.05", 0.1", 0.13" or 0.6" alike.
For example:

.. code-block:: text

   Model grid:     0.05"/pix, 40 x 40  (2" x 2")
                       |  PSF convolution per band, then exact pixel integration
                       v
   HST F814W:      0.05"/pix, 40 x 40
   HST F160W:      0.10"/pix, 20 x 20
   Ground-based:   0.25"/pix,  8 x 8

Two options relax the default:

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

There is no world-coordinate handling in the library. Cut the images so that
they are aligned, have their axes along the same directions, and have known
centres; the scene model then works entirely in these relative coordinates.

Rebinning an image before the fit
---------------------------------

Sometimes it is convenient to fit an image at a coarser pixel scale than its
native one, for example to make a very large, well-sampled image cheaper.
:py:func:`~prospect.models.jax_scene_model.rebin_to_pixel_scale` rebins an
image and its PSF together, using the same exact area overlaps as the forward
model for the image and a centred odd grid for the PSF:

.. code-block:: python

   from prospect.models.jax_scene_model import rebin_to_pixel_scale

   img2, psf2, scale2 = rebin_to_pixel_scale(img, psf, new_pixel_scale=0.12, pixel_scale=0.03)
   err2 = np.sqrt(rebin_to_pixel_scale(err**2, psf, 0.12, 0.03)[0])   # variances add

The output covers the input footprint, padded to a whole number of output
pixels, so check the new footprint against the model grid (or use
``allow_partial_overlap``). The uncertainty map has to be rebinned as a
variance, as above. That is exact for an integer rebinning factor (here 4)
and an image size that is a multiple of it, where every input pixel falls
wholly into one output pixel; for a non-integer
factor, input pixels are shared between output pixels, the output variances
are :math:`\sum_i W_{ji}^2 \sigma_i^2` rather than :math:`\sum_i W_{ji}
\sigma_i^2`, and neighbouring output pixels become correlated, so an integer
factor is the simpler choice. The mask needs its own treatment too, for
example masking any output pixel that overlaps a masked input pixel.

What happens when the scene model sees the observations
-------------------------------------------------------

The first time a scene model is used with a list of observations (in
:py:meth:`~prospect.models.jax_scene_model.JaxSceneModel.prepare_obs`, which is
called automatically), it:

* runs ``rectify()`` on each observation, which checks the array shapes,
  masks non-finite pixels, and checks that the PSF sums to one;
* checks that each observation's ``model_pixel_scale`` matches the grid, that
  no image is finer than the grid, and that the footprints agree (unless
  ``allow_partial_overlap`` is set);
* computes the filter weights for the model's wavelength grid, the overlap
  matrices for each image, and the PSFs as JAX arrays.

These are cached, and recomputed only if the observations, the grid, the
spectral model or the redshift mode change. Nothing needs to be called by
hand, but the checks mean that problems with units or geometry usually show
up as a clear error when the model is first built, rather than as a poor fit
much later.

A checklist before moving on
----------------------------

* All images in maggies (or with a ``zeropoint``), and uncertainties in the
  same units.
* Masks with ``True`` for bad pixels.
* An ``error_floor`` of 0.01–0.02.
* PSFs on each image's own pixel scale (or with ``psf_supersampling``), with
  odd sizes where possible.
* Every image covering the model footprint, or an explicit
  ``spatial_offset`` / ``allow_partial_overlap``.
* A model grid at about half the sharpest PSF FWHM, with a margin around the
  galaxy.

With the observations ready, the next step is the spectral model
(:doc:`spectral_models`).
