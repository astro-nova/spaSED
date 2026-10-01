Making a fit faster
===================

A few settings make most of the difference:

* **Binned spectra** (``max_resolution=500`` on the stellar component).
  Without it the emulator's optical network samples the spectrum at 0.9 Å, far
  finer than photometry needs, and every downstream component works on about
  four times as many wavelengths.
* **A model grid no finer than about half the PSF FWHM.** Cost and the number
  of parameters both scale with the number of model pixels.
* **Only the components the data can see.** Every continuum channel (young and
  old stars, dust emission, torus, disk) is a full ``n_pix × n_wave`` array in
  the forward and backward pass; emission lines and dust screens are cheap.
  Without mid-IR bands, leave out dust emission; without an AGN, leave out the
  AGN components.
* **Small image cutouts.** The PSF convolutions grow with the size of the
  images, and the largest images often dominate the profile
  (``profile_forward_model``).
* **Good sampler coordinates** (``prepare_sampling``). The cost of an
  iteration is the number of leapfrog steps, up to :math:`2^{d}-1`; with both
  corrections, trajectories in a 69×69 test fit took about 130 steps.
* **Long chains only where they are needed.** Warm up every chain start, then
  run one long chain per posterior region, extending it with
  ``continue_from`` instead of starting new chains with new warm-ups.

For orientation, these are measured costs of one evaluation of the full
log-posterior and its gradient on a CPU (4 cores, 8 filters from FUV to MIPS
24 µm), with the emulator. On a GPU, where most of the work is bandwidth-bound
elementwise arithmetic, the relative overheads are smaller.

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

.. note::

   To add: the same measurements for ``SSPStars`` with a delayed-τ history,
   and GPU timings for the :doc:`/guide/quickstart` fit.
