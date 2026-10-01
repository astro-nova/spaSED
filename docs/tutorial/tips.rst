Speed, memory and troubleshooting
=================================

This page collects practical advice that does not belong to a single step:
how to make a fit faster and smaller, what to do when the sampler struggles,
and what the common error messages mean.

Making a fit faster
-------------------

A few settings make most of the difference:

* **A binned emulator output** (``max_resolution=500``). Without it the optical network
  samples the spectrum at 0.9 Å, far finer than photometry needs, and every
  downstream module works on about four times as many wavelengths.
* **A model grid no finer than about half the PSF FWHM.** Cost and the number
  of parameters both scale with the number of model pixels.
* **Only the modules the data can see.** Every continuum channel (young and
  old stars, dust emission, torus, disk) is a full ``n_pix × n_wave`` array in
  the forward and backward pass; emission lines and dust screens are cheap.
  Without mid-IR bands, leave out ``DustEmission``; without an AGN, leave out
  the AGN modules.
* **Small image cutouts.** The PSF convolutions grow with the size of the
  images, and the largest images often dominate the profile.
* **Good sampler coordinates** (``prepare_sampling``: per-pixel blocks plus
  the coarse-grid correction). The cost of a sample is the number of leapfrog
  steps, up to :math:`2^{d}-1`; with both, trajectories in a 69×69 test fit
  turned around after about 130 steps.
* **Long chains only where they are needed.** Warm up every chain start, then
  run one or two long chains per posterior region found, extending them with
  ``continue_from`` instead of starting new chains with new warmups.
* **The fast mass-matrix estimator**,
  :py:func:`~spased.fitting.jax_sampling.estimate_gn_block_diag_imm_fast`,
  which needs one backward pass per filter rather than one forward pass per
  parameter.

For orientation, these are measured costs of one evaluation of the full
log-posterior and its gradient on a CPU (4 cores, 8 filters from FUV to MIPS
24 µm). On a GPU, where most of the work is bandwidth-bound elementwise
arithmetic, the relative overheads are smaller.

.. list-table::
   :header-rows: 1
   :widths: 44 14 10 16 16

   * - Model
     - ``max_resolution``
     - n_wave
     - 10 × 10 value + grad
     - 20 × 20 value + grad
   * - emulator as trained + nebular lines + dust stage
     - native
     - 5232
     - 7.4 ms
     - 30.5 ms
   * - emulator as trained + nebular lines + dust stage
     - 500
     - 1354
     - 4.5 ms
     - 11.7 ms
   * - intrinsic emulator + split + lines + dust + dust emission + torus
     - native
     - 5232
     - 29.5 ms
     - 101.8 ms
   * - same
     - 1000
     - 1670
     - 8.0 ms
     - 39.0 ms
   * - same
     - 500
     - 1354
     - 7.5 ms
     - 37.4 ms

Fitting in GPU memory
---------------------

* **Stay in float32.** Double precision doubles the memory of every array.
  The measures that make float32 sampling accurate are on by default
  (:doc:`/review/precision`).
* **The mass-matrix estimators** compute in float32 even when the rest of the
  fit is in float64 (``estimation_dtype="float32"``). For the fast estimator,
  lower ``w_chunk`` if the one-time spatial-response step runs out of memory.
  For the reference estimator
  :py:func:`~spased.fitting.jax_sampling.estimate_gn_block_diag_imm`,
  ``low_memory=True`` with a moderate ``batch_size`` fills the GPU without
  running out.
* **Samples** are moved to the CPU before being transformed back to physical
  units, so a long chain does not need GPU memory for the final conversion.
  The chain itself is kept on the device during sampling, so very long runs of
  very large grids are better split into several production calls.
* **Custom components** should build their constant arrays through
  ``self.const`` (or ``backend_const``), so that they follow the working
  precision. An untagged ``jnp.array`` or ``jnp.linspace`` inside the model
  becomes float64 when x64 is enabled and quietly promotes the whole spectrum
  array to float64 with it.

When the sampler struggles
--------------------------

The symptoms of a sampler that is not mixing are a very small adapted step
size, many leapfrog steps per sample, and a high tree-depth saturation. The
usual remedies, roughly in order:

1. **Use the full preconditioner**: ``mass_chol`` and ``coarse_correction``
   from :py:func:`~spased.fitting.jax_sampling.prepare_sampling`, built at the
   Jacobian-adjusted reference rather than at the MAP. The per-pixel blocks
   alone miss smooth patterns that span many pixels, and trajectories then
   run into the tree-depth limit.
2. **Make sure the reference is converged.** ``assess_inverse_mass_matrix``
   reports a negative smallest eigenvalue when it is not; rerun
   ``prepare_sampling`` with a larger ``maxiter`` in ``reference_kwargs``.
3. **Check the geometry** with
   :py:func:`~spased.fitting.jax_sampling.assess_inverse_mass_matrix`, which
   lists the parameters and pixels of the stiffest and softest directions:
   within pixels (a block problem) or spread over many pixels (try a smaller
   coarse ``patch``).
4. **Let the chain settle.** Prior-dominated parameters in faint regions can
   take several hundred iterations to relax from the reference; a drifting
   warmup trace (``compare_chains``) needs a longer warmup, not a different
   sampler.
5. **Look for a parameter the data cannot constrain.** ``diagnose_posterior``
   shows which parameter groups have the largest gradients. A shared parameter
   that couples every pixel, or a parameter with a very wide prior and no data
   constraint, can be tightened or fixed.
6. **Check the precision budget.** Without an ``error_floor``, pixels with a
   signal-to-noise in the thousands can make float32 rounding visible to the
   sampler. Adding the floor is the first step; double precision is the last
   resort, and needs the memory for it.

Chains that settle in clearly different places (``compare_chains`` reports
several groups) are not a mixing problem that a longer run fixes: NUTS does
not cross between well-separated posterior regions. Report the regions
separately.

Divergences are a different symptom: the step size is too large for part of
the posterior. Raising ``target_acceptance`` (to 0.9, say) makes the adapted
step smaller; if the divergences cluster in one region, such as a parameter
near a bound, a reparameterisation or a different prior for that parameter is
the better fix.

Common errors
-------------

``Model and observation footprints differ``
   An image does not cover exactly the model grid's footprint. Check the image
   shape, its pixel scale and ``spatial_offset``; for a deliberate halo or crop,
   pass ``allow_partial_overlap=True`` (:doc:`observations`).
``Observation model_pixel_scale differs from PixelGrid``
   The observation was built with a ``model_pixel_scale`` that is not the
   grid's; pass ``model_pixel_scale=grid.pixel_scale``.
``The model grid must be at least as fine as each observation``
   An image has smaller pixels than the model grid. Use a finer grid, or rebin
   the image (:doc:`observations`).
``Filter ... has no SPS wavelength coverage``
   The redshifted filter curve lies outside the model's wavelength grid, for
   example a band beyond 30 µm × (1 + z).
``JaxSceneModel does not support 'depends_on'``
   Use ``param_ties`` in the spectral model instead (:doc:`spectral_models`).
``Unsupported JAX prior type``
   Only the prior classes listed in :doc:`parameters` have JAX densities.
``... tied through param_ties; they follow other parameters and cannot be set``
   A tied parameter appears in ``spatial``, ``free`` or ``init``; remove it.
``No default for required parameters [...]; pass them in init=``
   A parameter without a default (such as ``logzsol``, or ``dust2`` for the
   emulator as trained) was neither fixed nor freed.
``Component '...' requires quantity '...'``
   A component needs a physical quantity that no other component provides, for
   example ``AGNTorus("fagn")`` without an intrinsic stellar emulator. Add a
   provider, use another normalisation, or tie the quantity
   (:doc:`spectral_models`).
``The scene likelihood supports only independent Gaussian image noise``
   The scene likelihood is an independent Gaussian per pixel
   (:py:class:`~spased.likelihood.IndependentGaussian`, the default noise of
   an ``ImageObservation``); outlier and covariance noise models are not
   supported. Mask outliers instead, and inflate the uncertainties for
   correlated noise.
``zred must be a shared scalar parameter``
   Redshift cannot vary per pixel.
