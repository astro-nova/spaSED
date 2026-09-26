Parameter reference
===================

These are all the parameters the components in ``prospect.spectral`` can
take, grouped by component. A parameter is only fitted if you give it a prior;
everything else stays at its default. ``print(sm.describe())`` lists the
parameters of the model you actually built, with the defaults it will use.

How to read the tables
----------------------

The **range** column means one of three things:

training
   The range the stock ``prospector_alpha`` emulator was trained on, read from
   the networks' input normalisation (midpoint ± 3σ of each input). Outside it
   the network extrapolates, so keep the prior inside. These ranges match the
   Prospector-α priors. The exception is ``logzsol``, which was drawn from a
   mass–metallicity prior: its normalisation is centred at −0.37 with a width
   of 0.36, so most training spectra lie near there, and the range given is the
   Prospector-α bound.
grid
   The range of a shipped data table. Interpolation is clamped at the edges,
   so the model stops changing (and its gradient is zero) outside it.
prior
   A reasonable prior when neither of the above applies.

In the **suggestion** column, *spatial* means one value per pixel, *shared* one
value for the whole galaxy, and *fixed* means leaving it at its default.

Stars (``SpeculatorContinuum``)
-------------------------------

.. list-table::
   :header-rows: 1
   :widths: 16 20 12 22 30

   * - Parameter
     - Units
     - Default
     - Range
     - Suggestion
   * - ``logmass`` (or ``mass``)
     - log10 M☉ formed
     - required
     - none (a pure scale factor)
     - free, spatial; start from
       :py:func:`~prospect.models.initialization.initialize_logmass_from_image`
   * - ``logzsol``
     - log10 Z\ :sub:`*`/Z☉
     - required
     - training −1.98 to 0.19
     - free, spatial; smooth with the GMRF prior
   * - ``logsfr_ratios`` (6 values)
     - log10 SFR\ :sub:`j`/SFR\ :sub:`j+1`, youngest first
     - 0 (constant SFH)
     - training −5 to 5
     - free, spatial, with GMRF smoothing; ``TopHat(-5, 5)``, or Prospector-α's
       ``StudentT(mean=0, scale=0.3, df=2)``
   * - ``gas_logz``
     - log10 Z\ :sub:`gas`/Z☉
     - 0
     - training −2 to 0.5; nebular grid −1.98 to 0.2
     - tie to ``logzsol``
   * - ``gas_logu``
     - log10 U
     - −2
     - nebular grid −4 to −1
     - fixed; used by the young/old split and the nebular modules
   * - ``zred``
     -
     - 0
     - training 0.5 to 2.5
     - fixed and shared (always shared)

In the recommended intrinsic mode the network's dust and torus inputs are
pinned (``dust2 = 0``, the torus at its floor), and the parameters below come
from the other components. Without ``intrinsic``, the network reads
``dust2``, ``dust_index``, ``dust_ratio``, ``fagn`` and ``agn_tau`` itself, and
their training ranges become hard limits: ``dust2`` 0 to 4, ``dust_index`` −1
to 0.4, ``dust_ratio`` 0 to 2, ``fagn`` 1e-5 to 3 and ``agn_tau`` 5 to 150.

In these networks redshift only sets the ages of the star formation history
bins. Below :math:`z = 0.5` the oldest bin reaches ages the training set never
included, so low-redshift fits deserve a check.

The SFH has seven bins in lookback time: 0–30 Myr, 30–100 Myr, four bins
spaced logarithmically from 100 Myr to 0.85 of the age of the universe at
``zred``, and a last bin up to the age of the universe. ``logsfr_ratios[j]`` is
the log10 ratio of the SFR in bin *j* to that in bin *j+1*, so all zeros is a
constant SFR and positive values mean more recent star formation
(:doc:`/review/stellar_emulator`).

Dust attenuation (``DustAttenuation``)
--------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 16 24 10 20 30

   * - Parameter
     - Units
     - Default
     - Range
     - Suggestion
   * - ``dust2``
     - :math:`\tau_V` of the diffuse dust
     - 0
     - prior 0 to 4
     - free, spatial; little or no smoothing (dust is patchy); start above 0
   * - ``dust_index``
     - slope of the KC13 or power-law curve
     - 0
     - prior −1 to 0.4
     - free and shared, or fixed at 0
   * - ``dust_ratio``
     - :math:`\tau_{\rm birth}/\tau_{\rm diffuse}` (with ``birth="ratio"``)
     - 1
     - prior 0 to 2; Prospector-α uses ``ClippedNormal(mean=1, sigma=0.3, mini=0, maxi=2)``
     - fixed at 1, or free and shared
   * - ``dust1``
     - :math:`\tau_V` of the birth cloud (only with ``birth="dust1"``)
     - 0
     - prior 0 to 4
     - use instead of ``dust_ratio``
   * - ``dust1_index``
     - slope of the birth-cloud power law
     - −1 (FSPS)
     -
     - fixed
   * - ``dust4``, ``dust4_index``
     - extra reddening of the AGN disk
     - 0, −0.8
     -
     - fixed, unless you use ``AGNDisk``

Nebular emission (``NebularLines``, ``NebularContinuum``)
---------------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 16 20 10 24 30

   * - Parameter
     - Units
     - Default
     - Range
     - Suggestion
   * - ``gas_logz``
     - log10 Z\ :sub:`gas`/Z☉
     - 0
     - grid −1.98 to 0.2
     - tie to ``logzsol``
   * - ``gas_logu``
     - log10 U
     - −2
     - grid −4 to −1
     - fixed, unless you have strong-line images

The line luminosities also follow the stellar ``logzsol`` (through the
ionising photon rate, grid −2 to 0.5) and the SFR of the last 20 Myr from the
stellar SFH, so they add no free parameters of their own.

Dust emission (``DustEmission``)
--------------------------------

.. list-table::
   :header-rows: 1
   :widths: 16 26 10 18 30

   * - Parameter
     - Units
     - Default
     - Range
     - Suggestion
   * - ``duste_umin``
     - minimum radiation field (DL07)
     - 1
     - grid 0.1 to 25
     - fixed
   * - ``duste_qpah``
     - PAH mass fraction, per cent
     - 4
     - grid 0.47 to 4.58
     - fixed; the first to free, as shared, with W3-like bands
   * - ``duste_gamma``
     - fraction of dust heated by the power-law U component
     - 1e-3
     - 0 to 1 (clipped)
     - fixed

The total infrared luminosity is set by energy balance, so these three only
change the *shape* of the spectrum redward of about 1 µm and leave UV to
near-IR photometry untouched. Fix them at the Prospector defaults unless you
have at least two bands in the rest-frame mid- or far-IR (for example WISE W3
and W4 or MIPS 24 µm); even then, fit them as shared parameters, since the
mid-IR images have large PSFs and cover the galaxy with a handful of pixels.

AGN (``AGNTorus``, ``AGNDisk``, ``AGNLines``)
---------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 16 22 20 10 12 20

   * - Parameter
     - Component
     - Units
     - Default
     - Range
     - Suggestion
   * - ``fagn``
     - ``AGNTorus("fagn")``
     - L\ :sub:`torus` / L\ :sub:`bol` of the stars
     - 1e-5 (off)
     - prior 0 to 3
     - free, spatial, with ``RadialAGNPrior``; or fixed at 1e-5 for no AGN
   * - ``log_ltorus``
     - ``AGNTorus("absolute")`` (default)
     - log10 L☉
     - 0
     -
     - alternative to ``fagn``
   * - ``agn_tau``
     - ``AGNTorus``
     - torus optical depth
     - 20
     - grid 5 to 150
     - fixed, or free and shared with mid-IR data
   * - ``fagn_bbb``
     - ``AGNDisk("galaxy_5500")``
     - L\ :sub:`AGN` / L\ :sub:`galaxy` at 5500 Å
     - 0
     - prior 0 to a few
     - free, spatial, with ``RadialAGNPrior``, when a nuclear point source is
       expected
   * - ``log_fagn_bbb``
     - ``AGNDisk("galaxy_5500", amplitude="log")``
     - log10 of the above
     - −5
     -
     - log alternative to ``fagn_bbb``
   * - ``log_lagn_5500``
     - ``AGNDisk("absolute")`` (default)
     - log10 λL\ :sub:`λ` (5500 Å) / L☉
     - −10 (off)
     -
     - the default normalisation of ``AGNDisk``
   * - ``agn_alpha_nu``
     - ``AGNDisk(template="powerlaw")``
     - :math:`L_\nu \propto \nu^\alpha`
     - −0.44
     -
     - fixed
   * - ``log_lhbeta_agn``
     - ``AGNLines("absolute")`` (default)
     - log10 L(Hβ) / L☉
     - 0 (negligible)
     -
     -
   * - ``agn_elum``
     - ``AGNLines("mass")``
     - L☉(Hβ) per M☉ formed
     - 0
     -
     - Prospector's normalisation
   * - ``log_hbeta_to_l5500``
     - ``AGNLines("disk")``
     - log10 L(Hβ) / λL\ :sub:`λ` (5500 Å)
     - −2.5
     -
     - ties the lines to the disk

The radial AGN prior (:doc:`spatial_priors`) is a Gaussian on the parameter's
value that narrows with distance from the centre, so it suits linear
amplitudes where zero means "no AGN", such as ``fagn`` and ``fagn_bbb``, and
not logarithmic ones. The torus and disk components accept a value of 0 for
these amplitudes, unlike the stock emulator's own ``fagn`` input.

Other parameters
----------------

.. list-table::
   :header-rows: 1
   :widths: 20 30 12 38

   * - Parameter
     - Component
     - Default
     - Suggestion
   * - ``igm_factor``
     - ``IGMAbsorption``
     - 1
     - fixed; scales the Madau (1995) optical depth
   * - ``log_sfr_young`` (any name)
     - ``param_quantity("sfr_young", ...)``
     -
     - only if you want the nebular SFR decoupled from the stellar SFH

Where the defaults come from
----------------------------

The defaults are the Prospector-α values: a Chabrier IMF, MIST isochrones with
the C3K spectral library, the Kriek & Conroy (2013) dust curve with
``dust_ratio = 1`` and ``dust1_index = −1``, ``gas_logu = −2``, and the
Prospector dust-emission defaults ``duste_umin = 1``, ``duste_qpah = 4`` and
``duste_gamma = 0.001``. The shipped data tables were built with the same
choices (:doc:`/review/emission`).
