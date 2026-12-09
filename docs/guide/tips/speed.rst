Making a fit faster
===================

A few settings make most of the difference:

* **Binned spectra** (``max_resolution=500`` on the stellar component).
  The native FSPS grid is far finer than photometry needs, and every
  downstream component works on every wavelength of it.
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

.. note::

   To add: measured costs of one log-posterior and gradient evaluation for
   ``SSPStars`` with a delayed-τ history at native and binned resolution, and
   GPU timings for the :doc:`/guide/quickstart` fit.
