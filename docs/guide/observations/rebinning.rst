Rebinning an image before the fit
=================================

Sometimes it is convenient to fit an image at a coarser pixel scale than its
native one, for example to make a very large, well-sampled image cheaper.
:py:func:`~spased.models.jax_scene_model.rebin_to_pixel_scale` rebins an
image and its PSF together, using the same exact area overlaps as the forward
model for the image and a centred odd grid for the PSF:

.. code-block:: python

   from spased.models.jax_scene_model import rebin_to_pixel_scale

   img2, psf2, scale2 = rebin_to_pixel_scale(img, psf, new_pixel_scale=0.12, pixel_scale=0.03)
   err2 = np.sqrt(rebin_to_pixel_scale(err**2, psf, 0.12, 0.03)[0])   # variances add

The output covers the input footprint, padded to a whole number of output
pixels, so check the new footprint against the model grid (or use
``allow_partial_overlap``). The uncertainty map has to be rebinned as a
variance, as above. That is exact for an integer rebinning factor (here 4)
and an image size that is a multiple of it, where every input pixel falls
wholly into one output pixel; for a non-integer factor, input pixels are
shared between output pixels, the output variances are
:math:`\sum_i W_{ji}^2 \sigma_i^2` rather than :math:`\sum_i W_{ji}
\sigma_i^2`, and neighbouring output pixels become correlated, so an integer
factor is the simpler choice. The mask needs its own treatment too, for
example masking any output pixel that overlaps a masked input pixel.
