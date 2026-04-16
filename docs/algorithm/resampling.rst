Flux-Conserving Resampling
==========================

After PSF convolution on the fine model grid, each band's model image
must be resampled to the observation's pixel grid. Prospector 2D uses
a **bilinear resize with an explicit flux-conservation rescaling**
rather than an integer block-sum. This keeps the model
shape-identical to the observation regardless of whether the
observation-to-model pixel ratio is an exact integer.

Formulation
-----------

Let :math:`\mathbf{I}^\star` be the convolved model image of shape
:math:`n_y^{(\mathrm{mod})} \times n_x^{(\mathrm{mod})}`, and let the
target observation shape be
:math:`n_y^{(\mathrm{obs})} \times n_x^{(\mathrm{obs})}`. The
flux-conserving rebinning is

.. math::
   :label: rebin

   \hat{d} \;=\;
     \frac{n_y^{(\mathrm{mod})} n_x^{(\mathrm{mod})}}
          {n_y^{(\mathrm{obs})} n_x^{(\mathrm{obs})}}
     \cdot \mathrm{bilinear\_resize}\bigl(\mathbf{I}^\star,\,
     (n_y^{(\mathrm{obs})}, n_x^{(\mathrm{obs})})\bigr) .

The bilinear resize is a *surface-brightness*-preserving operation —
each output pixel receives an area-weighted average of the inputs
inside its footprint. Multiplying by the pixel-count ratio converts
that back into *total-flux* conservation. The two back-ends implement
this identically:

.. code-block:: python

   # numpy: skimage.transform.resize with bilinear + anti-aliasing
   rebinned = resize(model_image, output_shape, order=1,
                     anti_aliasing=True, preserve_range=True)
   return rebinned * (n_in / n_out)

.. code-block:: python

   # JAX: jax.image.resize
   rebinned = jax.image.resize(model_image, output_shape, method="bilinear")
   return rebinned * (n_in / n_out)

No Integer-Ratio Requirement
----------------------------

The model grid pixel scale and each observation's pixel scale are
defined independently. In practice the model scale is chosen finer
than all observations (Nyquist-sampling the narrowest PSF), and each
observation's ratio
:math:`r_b = p_b^{(\mathrm{obs})} / p_b^{(\mathrm{mod})}` is usually
close to an integer — but it doesn't have to be, because bilinear
resize handles arbitrary ratios.

:py:meth:`~prospect.models.pixel_grid.PixelGrid.rebin_factor` verifies
that :math:`r_b \geq 1` (a user trying to upsample the model would
mean the model grid is too coarse, which is almost certainly a
configuration error) and rounds to an integer for convenience,
but the forward model does not rely on this integer ratio for the
actual rebinning.

Why Bilinear Instead of a Block-Sum?
------------------------------------

The "obvious" alternative is a block-sum: reshape the model image into
:math:`(r_b, r_b)` blocks and sum inside each block. That has three
problems:

1. **Rigid pixel ratios.** It requires an exact integer ratio.
   Users with, e.g., 0.13"/pix HST and 0.05"/pix model (ratio
   :math:`\approx 2.6`) must either change their scale or accept a
   phase error.
2. **Sub-pixel misalignment.** If the *centre* of the observation pixel
   does not fall on the *centre* of a model block, the block-sum
   introduces a sub-pixel shift of the galaxy in that band — exactly
   what we are trying to avoid by fitting all bands to a common scene.
3. **Not differentiable by convention.** A reshape-and-sum with a
   runtime integer factor is fine under autodiff in JAX, but bilinear
   resize has a built-in, stable kernel and generalises cleanly.

The cost of bilinear resampling is a small smoothing of the output
image at the sub-pixel scale, which is negligible compared with the
PSF smoothing that has already been applied.

Flux Conservation in Practice
-----------------------------

The factor :math:`n_\mathrm{in}/n_\mathrm{out}` in Equation
:eq:`rebin` is the exact factor that converts the bilinear resize
(which preserves the mean) into an operation that preserves the sum.
This is checked by ``tests/test_flux_conservation.py``: a uniform
input image and a realistic Sersic input both satisfy
:math:`\sum \hat{d} = \sum \mathbf{I}^\star` to within float32.

Note that PSF convolution already conserves total flux (because the
PSF is normalized to 1), so the full pipeline is flux-conserving from
model grid to observation grid.
