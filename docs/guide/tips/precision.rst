Numerical precision
===================

The fit runs in single precision (float32), which is what fits in GPU memory
for realistic grids and is fastest. Three measures keep float32 accurate
enough for the sampler, and all are on by default:

* the matrix products in the model use full float32 precision rather than the
  reduced-precision mode of recent GPUs;
* the log-posterior is evaluated relative to the reference point
  (``center_at_init=True``), so that the numbers the sampler compares are
  small;
* the ``error_floor`` of the images caps the signal-to-noise of each pixel.

The last one is the only one you choose. Without a floor, pixels with a
signal-to-noise in the thousands make the rounding of the predicted fluxes
visible to the sampler, as noise on the quantity it uses to accept or reject
a step. A floor of 0.01–0.02 removes that problem, and is justified on its own
grounds: the spectral models are accurate to about that level
(:doc:`/guide/observations/images`).

``result["log_posterior"]`` is therefore relative to the reference; add
``result["lnp_offset"]`` for absolute values.

Why each measure is needed: :doc:`/technical/precision`.
