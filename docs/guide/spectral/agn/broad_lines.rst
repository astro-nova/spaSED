Broad lines: Vanden Berk et al. (2001)
======================================

16 broad emission lines from Lyα to Hα, with the ratios of the SDSS quasar
composite and a common velocity width.

Create
------

.. code-block:: python

   AGNBroadLines()                                  # normalised to the disk
   AGNBroadLines(normalization="absolute")          # log_lhbeta_broad
   AGNBroadLines(baldwin=True)                      # EW falls with luminosity

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Argument
     - Default
     - Meaning
   * - ``normalization``
     - ``"disk"``
     - ``"disk"`` needs ``agn_log_l5500`` from :doc:`disk_temple21`
   * - ``lines``
     - ``VANDENBERK01_BROAD_LINES``
     - a list of ``(name, vacuum wavelength in Å, ratio to broad Hβ)``
   * - ``baldwin``, ``baldwin_pivot``
     - False, 10
     - with ``"disk"``: the equivalent width scales as
       :math:`(L_{5500}/10^{\rm pivot}\,L_\odot)^{-\beta}`
   * - ``width``
     - ``"agn_blr_fwhm"``
     - a shared FWHM parameter (km/s), or a fixed value
   * - ``channel``, ``name``
     - ``"agn_broad"``
     - seen through the disk's screens (diffuse + AGN)

Parameters
----------

.. list-table::
   :header-rows: 1
   :widths: 15 25 10 20 15 15

   * - Parameter
     - Meaning
     - Default
     - Suggested prior
     - Suggested start
     - Usually
   * - ``log_lhbeta_broad_to_l5500``
     - log10 L(Hβ broad) / :math:`\lambda L_\lambda(5500)` of the disk
     - −2.0
     - illustrative ``TopHat(mini=-3, maxi=-1)``
     - −2.0
     - shared
   * - ``log_lhbeta_broad``
     - log10 L(Hβ broad)/L☉ per pixel (``"absolute"``)
     - 0
     - bounded, from the expected line flux
     - —
     - spatial
   * - ``agn_blr_fwhm``
     - FWHM, km/s (shared with :doc:`feii`)
     - 4000
     - illustrative ``TopHat(mini=1000, maxi=10000)``
     - 4000
     - shared or fixed
   * - ``agn_baldwin_beta``
     - Baldwin-effect slope (``baldwin=True``)
     - 0.2
     - —
     - 0.2
     - fixed

Physics
-------

Gas close to the black hole moves at thousands of km/s, so its lines are
broad. The disk normalisation is an equivalent width: the composite's
EW(Hβ) ≈ 46 Å gives about −2.0. The width matters for broadband photometry
only where a line falls near a filter edge or in a medium band; each
broadened line is integrated over the filter curve. The broad lines are seen
through the same screens as the disk, so an obscured nucleus loses them
together with the disk, while the narrow lines remain.

The broad and narrow normalisations are independent, so their ratio is free;
:doc:`bl_nl_ratio` fits the ratio directly.

Reference: `Vanden Berk et al. (2001)`_; `Baldwin (1977)`_.
