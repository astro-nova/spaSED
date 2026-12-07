Stellar populations: emulators
==============================

:py:class:`~spased.spectral.SpeculatorContinuum` computes the stellar
continuum with the speculator neural-network emulator (`Alsing et al. 2020 <Alsing et al. (2020)_>`_) of
the Prospector-α model: FSPS with MIST isochrones, the C3K spectral library, a
Chabrier IMF and a seven-bin continuity star formation history. The networks
reproduce FSPS to a few per cent at a fraction of the cost, but their physics
is fixed by the training set, and they are accurate only inside the training
ranges below. For other physics, or no emulator error, use
:doc:`/guide/spectral/ssp/index`.

.. list-table::
   :header-rows: 1
   :widths: 28 42 30

   * - Model
     - Create with
     - Free parameters
   * - :doc:`intrinsic` (recommended)
     - ``SpeculatorContinuum(MODEL_DIR, intrinsic=True, max_resolution=500)``
     - ``logmass``, ``logzsol``, ``logsfr_ratios``
   * - :doc:`as_trained`
     - ``SpeculatorContinuum(MODEL_DIR, max_resolution=500)``
     - also ``dust2``, ``dust_index``, ``dust_ratio``, ``fagn``, ``agn_tau``
   * - :doc:`young_stars`
     - ``YoungStars()``
     - none
   * - :doc:`continuity_helper`
     - ``ContinuitySFH()``
     - ``logmass``, ``logsfr_ratios``

.. toctree::
   :hidden:

   intrinsic
   as_trained
   young_stars
   continuity_helper

The networks are installed separately (:doc:`/guide/installation/emulator`).

Common options
--------------

.. code-block:: python

   SpeculatorContinuum(model_dir=None, intrinsic=False, young_split=True,
                       max_resolution=None, wave_range=None, mass_param="auto",
                       fixed_inputs=None, name="stellar", ...)

.. list-table::
   :header-rows: 1
   :widths: 18 14 68

   * - Argument
     - Default
     - Meaning
   * - ``model_dir``
     - required
     - The ``prospector_alpha`` directory holding the three sub-networks.
   * - ``intrinsic``
     - False
     - True: the dust-free stars only (:doc:`intrinsic`); False: the full
       spectrum the network was trained on (:doc:`as_trained`).
   * - ``young_split``
     - True
     - With ``intrinsic``, split the output into stars younger and older than
       10 Myr, so that birth-cloud dust reaches only the young ones.
   * - ``max_resolution``
     - None
     - Bin the output to bins no narrower than :math:`\lambda/R`. The binning is
       folded into the network, so it costs nothing at run time and every other
       component works on fewer wavelengths. 500 is a good choice for
       photometry (changes below 0.005 mag); leave it out for full-resolution
       spectra.
   * - ``wave_range``
     - None
     - Keep only rest-frame wavelengths ``(lo, hi)`` in Å. Do not combine with
       dust emission: the absorbed luminosity is integrated over the grid, and
       trimming the UV loses most of it.
   * - ``mass_param``
     - ``"auto"``
     - ``logmass`` (log10 M☉ formed) or ``mass`` (M☉ formed). Use
       ``logmass``: it keeps the gradients well scaled.
   * - ``fixed_inputs``
     - None
     - Network inputs pinned to constants.

The full list of options, including those for networks trained on other
spectra, is in :doc:`/technical/model/stellar_emulator`.

Training ranges
---------------

The networks are accurate only inside the ranges they were trained on, which
match the Prospector-α priors. They do not enforce them: keep the priors
inside.

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Input
     - Training range
     - Note
   * - ``logzsol``
     - −1.98 to 0.19
     - drawn from a mass–metallicity relation (centred at −0.37, width 0.36),
       so the extremes are sparsely sampled
   * - ``logsfr_ratios``
     - −5 to 5
     -
   * - ``gas_logz``
     - −2 to 0.5
     -
   * - ``zred``
     - 0.5 to 2.5
     - sets only the SFH bins; see below
   * - ``dust2``, ``dust_index``, ``dust_ratio``
     - 0–4, −1–0.4, 0–2
     - as-trained mode only
   * - ``fagn``, ``agn_tau``
     - :math:`10^{-5}`–3, 5–150
     - as-trained mode only

In these networks redshift only sets the ages of the star formation history
bins (through the age of the universe). Below :math:`z = 0.5` the oldest bin
reaches ages the network never saw, so low-redshift fits deserve a check, for example by predicting the same parameters with the exact-FSPS preset
``prospector_alpha(zred, backend="fsps_bins")`` (:py:meth:`~spased.models.Model.predict_scene`)
and comparing the spectra (:doc:`/guide/results/seds`).

The common stellar parameters
-----------------------------

.. list-table::
   :header-rows: 1
   :widths: 15 25 10 20 15 15

   * - Parameter
     - Meaning
     - Default
     - Suggested prior
     - Suggested start
     - Usually
   * - ``logmass``
     - log10 total mass formed, M☉ per model pixel
     - required
     - ``TopHat(mini=4, maxi=12)``
     - a map from :doc:`/guide/initialization/mass_map`
     - spatial
   * - ``logzsol``
     - stellar metallicity, log10 Z/Z☉
     - required
     - ``TopHat(mini=-1.98, maxi=0.19)`` (training)
     - −0.3
     - spatial, smoothed
   * - ``logsfr_ratios``
     - 6 values, :math:`\log_{10}(\mathrm{SFR}_j/\mathrm{SFR}_{j+1})`, youngest
       first (:doc:`/guide/spectral/ssp/continuity`)
     - 0
     - ``TopHat(mini=-5, maxi=5)`` (training)
     - 0
     - spatial, smoothed
   * - ``gas_logz``
     - gas-phase metallicity, log10 Z/Z☉
     - 0
     - tie to ``logzsol``
     - —
     - tied
   * - ``zred``
     - redshift
     - 0
     - —
     - the galaxy's redshift
     - shared, fixed

Keep ``logsfr_ratios`` bounded. Prospector-α's own ``StudentT(mean=0,
scale=0.3, df=2)`` is unbounded and lets the ratios leave the training range.

How the networks work, their verified conventions and their accuracy:
:doc:`/technical/model/stellar_emulator`.
