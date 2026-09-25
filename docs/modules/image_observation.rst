``prospect.observation.image_observation``
==========================================

2-D image data container — one
:py:class:`~prospect.observation.image_observation.ImageObservation`
per filter. Multiple instances are passed to
:py:class:`~prospect.models.scene_model.SceneModel.predict` and to
:py:class:`~prospect.models.jax_scene_model.JaxSceneModel.predict`.

.. currentmodule:: prospect.observation.image_observation

ImageObservation
----------------

.. autoclass:: ImageObservation
   :no-members:

**Purpose.** Holds everything that is specific to one photometric band:

* the observed flux image (2-D) and per-pixel uncertainty;
* the mask (bad-pixel selection);
* the filter (an ``sedpy.observate.Filter``);
* the PSF, rescaled to the model pixel grid at construction;
* the pixel scale, used to size the output of the rebinning step;
* an optional zero-point for converting counts → maggies;
* a noise model (the JAX scene posterior currently accepts only the base
  diagonal-Gaussian model).

**Key design decisions**

* *Mask convention.* The user passes ``True`` = bad pixel, which is
  the FITS ``MASK`` convention. Internally it is stored inverted
  (``True`` = good) for consistency with the rest of Prospector's
  likelihood code (``obs.flux[obs.mask]`` should return the *good*
  pixels).

* *Units.* The ``flux`` and ``uncertainty`` arrays are expected in
  **maggies**, the same unit the forward model produces. If the user
  has data in counts, passing ``zeropoint=<ABmag>`` multiplies both
  flux and uncertainty by :math:`10^{-0.4\,\text{zp}}` at construction
  time, converting them to maggies.

* *PSF on the model grid.* The PSF is supplied at the observation's
  pixel scale (or supersampled by ``psf_supersampling``) and is
  resampled at construction onto a physically centred, odd-sized model
  grid. Explicit centre coordinates avoid the half-pixel shift associated
  with an even convolution kernel.

* *PSF normalisation.* The stored PSF is re-normalised to sum to 1
  after interpolation. This guarantees that convolution conserves flux
  and makes the convolution kernel independent of whether the user's
  raw PSF was photometric or unit-sum.

* *Geometry.* ``spatial_offset=(y, x)`` places the observation centre
  relative to ``PixelGrid.center``. Partial footprint coverage is rejected
  unless ``allow_partial_overlap=True`` is supplied for a deliberate crop
  or model halo.

* *Dict-like access.* The object implements ``__getitem__`` and
  ``get`` so that code written for the original Prospector 1-D
  observations (which are dict-based) continues to work unchanged.

* *2-D arrays flatten naturally.* The stored ``flux``,
  ``uncertainty``, and ``mask`` are kept 2-D. ``obs.flux[obs.mask]``
  returns a 1-D vector of unmasked pixel values — which is exactly
  what the existing
  :py:class:`~prospect.likelihood.noise_model.NoiseModel` expects, so
  no change was needed there.

Methods and Properties
^^^^^^^^^^^^^^^^^^^^^^

.. automethod:: ImageObservation.rectify

Sanity-checks shapes, masks non-finite pixels and non-positive
uncertainties, and verifies that the (already-rescaled) PSF sums to
approximately 1. Call this once after constructing all
:py:class:`ImageObservation` objects, before passing them to the
sampler.

.. autoattribute:: ImageObservation.ndata

Total pixel count (product of shape). Used for diagnostic printing.

.. autoattribute:: ImageObservation.ndof

Number of *unmasked* pixels. This is the number that enters the
likelihood sum.

.. autoattribute:: ImageObservation.wavelength

The filter's effective wavelength as a 1-element array. Provided so
that noise-model code written for 1-D spectra can read
``obs.wavelength`` without special-casing.

.. autoattribute:: ImageObservation.filternames

One-element list holding the filter name. Same reason as above.

.. autoattribute:: ImageObservation.kind

The string ``"image"`` — used by
:py:class:`~prospect.likelihood.noise_model.NoiseModel` to decide
whether to populate filter-name vectors (only for photometry).
