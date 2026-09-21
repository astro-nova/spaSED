Flux-Conserving Resampling
==========================

After PSF convolution on the model grid, each band is integrated over
the physical pixels of its observation. Prospector 2D uses exact,
axis-aligned pixel-area overlaps. It does not interpolate pixel-centre
values and does not require an integer pixel-scale ratio.

Physical grid geometry
----------------------

A one-dimensional grid with ``n`` pixels, scale :math:`p`, and centre
:math:`c` has edges

.. math::

   e_i = c + (i - n/2)p, \qquad i=0,\ldots,n.

``PixelGrid.center`` gives the model centre and
``ImageObservation.spatial_offset`` gives the observation centre relative
to it, both as ``(y, x)`` pairs in the same angular units as the pixel
scales. For input pixel :math:`i` and output pixel :math:`j`, the
one-dimensional matrix element is

.. math::

   W_{ji} = \frac{\max(0,\,\min(e^{out}_{j+1},e^{in}_{i+1})
                 -\max(e^{out}_{j},e^{in}_{i}))}{p_{in}}.

The two-dimensional overlap separates by axis, so the resampled image is

.. math::
   :label: rebin

   \hat{d} = W_y\,I^\star\,W_x^T.

Each model pixel stores integrated flux. Dividing overlap length by the
input scale therefore assigns the correct fraction of that flux to every
observation pixel. Covered input columns sum to one, including for
non-integer scale ratios and shifted grids.

Coverage policy
---------------

The default geometry check rejects incompatible or partially overlapping
footprints; this prevents flux from disappearing silently at an edge. Set
``ImageObservation(..., allow_partial_overlap=True)`` only when partial
coverage is deliberate, for example when fitting a cropped observation
from a model grid with a surrounding halo. Zero-padded PSF convolution
still assumes no source emission outside the model grid, so a model halo
is advisable when appreciable light reaches its boundary.

Host-side scale conversion
--------------------------

``rebin_to_pixel_scale`` is a preprocessing helper for an image and PSF.
Its returned scale is exactly the requested ``new_pixel_scale``. Output
dimensions are rounded upward to the smallest centred whole-pixel grid
that covers the input footprint, so padding may appear at the edge. The
science image uses the overlap operator above. The PSF is evaluated on a
centred odd grid at the same requested scale and is renormalized, preserving
its physical width without introducing an even-kernel half-pixel shift.

The overlap matrices depend only on observation geometry and are prepared
outside JIT tracing. At likelihood time, resampling is two matrix
multiplications and remains differentiable with respect to the model image
and its parameters.
