PSF Convolution
===============

Each filter's image is convolved with its own PSF on the fine model
grid before being resampled to the observation grid. This is where
Prospector 2D earns its multi-resolution capability: every band sees
the *same* underlying model, but through *its* PSF.

Convolution on the Model Grid
-----------------------------

Let :math:`\mathbf{I}_b` be the model image in band :math:`b` on the
model grid (shape :math:`n_y \times n_x`), and :math:`\mathrm{PSF}_b`
be the PSF sampled on that same grid. The convolved image is

.. math::

   \mathbf{I}_b^{\star} \;=\; \mathbf{I}_b \star \mathrm{PSF}_b ,

computed with ``scipy.signal.fftconvolve(...,  mode='same')`` in NumPy
and ``jax.scipy.signal.fftconvolve(..., mode='same')`` in JAX. ``same``
preserves the input shape so that downstream rebinning has the
expected target size.

Why FFT? For typical PSFs (:math:`\sim 20–50` pixels across on the
model grid) and typical model grids (:math:`\sim 20–100` pixels on a
side), ``fftconvolve`` is competitive with or faster than direct
convolution and — critically — is differentiable by JAX.

PSF Preparation
---------------

The PSF is supplied by the user on the *observation* pixel grid (or
optionally supersampled by an integer factor). It must be rescaled to
the *model* pixel grid before the convolution because that is the grid
the model image lives on.

:py:meth:`~prospect.observation.image_observation.ImageObservation.__init__`
handles this:

.. code-block:: python

   psf_pixel_scale = pixel_scale / psf_supersampling
   scale_factor = psf_pixel_scale / model_pixel_scale
   self.psf = rescale(psf, scale_factor, order=3,
                      mode='constant', anti_aliasing=True)
   if self.psf.sum() > 0:
       self.psf /= self.psf.sum()

Key choices:

* **Bicubic interpolation (``order=3``)** preserves the PSF core shape
  better than linear during upscaling.
* **Anti-aliasing when downscaling** (``anti_aliasing=True``) prevents
  aliasing artefacts when the observation PSF is supersampled and we
  scale down to the model grid.
* **Normalization to sum to 1** guarantees that convolution conserves
  total flux. Prospector 2D re-normalizes explicitly here because
  trimming / rescaling can change the PSF integral by fractions of a
  percent, and those errors would otherwise leak into the photometric
  zero point.

The ``psf_supersampling`` argument covers the common case where the PSF
model (from, e.g., TinyTim for HST or WebbPSF for JWST) is stored at a
finer pixel scale than the data.

Convolution Scope
-----------------

Convolution happens **after** the filter projection but **before**
rebinning. This ordering is crucial:

* Convolving *before* filter projection would be wrong: the PSF is
  wavelength-dependent only through its own filter, and what we really
  want is the band-integrated image convolved with the band-integrated
  PSF.
* Convolving *after* rebinning would mean each image is convolved on
  its *own* coarse grid, which undersamples the PSF for narrow bands.

Doing convolution on the fine model grid means:

* The PSF is always adequately sampled (the model grid is finer than
  any single observation's grid).
* The output, once rebinned, is automatically at the correct
  resolution.

Per-Band PSFs
-------------

Each :py:class:`~prospect.observation.image_observation.ImageObservation`
carries its own PSF. The forward model simply loops over observations,
retrieving the pre-rescaled PSF from each one. There is no assumption
of a common PSF across bands — that's the whole point.

If a user has a wavelength-dependent PSF *within* a band (e.g., a
chromatic PSF for a wide filter), they should supply an effective PSF
weighted by the SED shape; the current machinery assumes one PSF per
observation.

Edge Effects
------------

``fftconvolve(..., mode='same')`` implicitly treats out-of-bounds values
as zero. For a sufficiently wide model grid (larger than the galaxy
plus a PSF-sized border), this is harmless. If the galaxy extends to
the grid edge, the convolved image will be underestimated near the
boundary. Users should pad the model grid to avoid this — a choice
that is left to the user because it depends on the target extent.
