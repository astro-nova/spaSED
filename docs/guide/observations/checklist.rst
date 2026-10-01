Checklist
=========

Before moving on to the spectral model:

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

What happens when the scene model sees the observations
-------------------------------------------------------

The first time a scene model is used with a list of observations (in
:py:meth:`~spased.models.jax_scene_model.JaxSceneModel.prepare_obs`, which is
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
