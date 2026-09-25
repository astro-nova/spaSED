``prospect.models.pixel_grid``
==============================

Defines the **model pixel grid** — the fine spatial grid on which the
scene model image lives. Observation grids are derived from this by
PSF convolution + flux-conserving rebinning.

.. currentmodule:: prospect.models.pixel_grid

PixelGrid
---------

.. autoclass:: PixelGrid
   :no-members:

**Purpose.** Holds three pieces of information:

* ``n_x``, ``n_y`` — grid size in pixels (integer).
* ``n_pix = n_x * n_y`` — total pixel count (cached; used everywhere).
* ``pixel_scale`` — linear size of a model pixel in arcseconds.

**Design choices.**

* *Separate from data.* The model grid is chosen by the user, not
  inferred from any single observation. It is normally a little finer
  than the best-sampled observation (half the FWHM of the narrowest
  PSF). This guarantees that every observation's resampling step
  downscales rather than upscales.

* *Rectangular and uniform.* Curvilinear or adaptive grids would
  complicate the PSF convolution and resampling. Prospector 2D assumes
  a rectangular grid of square pixels, which is sufficient for
  galaxy-scale problems.

Methods
^^^^^^^

.. automethod:: PixelGrid.rebin_factor

The integer ratio :math:`r = p_{\text{obs}} / p_{\text{mod}}`. Raises
if :math:`r < 1` (that would mean the observation is *finer* than the
model, which the rebinning step cannot handle meaningfully).

This ratio is informational; the actual rebinning in the forward
model uses exact physical pixel overlaps and therefore does not require
integer-ratio geometry. See
:doc:`../algorithm/resampling`.

.. automethod:: PixelGrid.rebinned_shape

The shape an image on the model grid would become after integer-ratio
rebinning. Mostly useful for sanity checks in user code.
