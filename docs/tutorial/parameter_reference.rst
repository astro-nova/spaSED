Parameter reference
===================

These are all the parameters the components in ``prospect.spectral`` can
take, grouped by component. A parameter is only fitted if you give it a prior;
everything else stays at its default. ``print(sm.describe())`` lists the
parameters of the model you actually built, with the defaults it will use.

For constructor options, physical assumptions and examples, see the
:doc:`component reference </review/spectral_components>`, especially the
separate :doc:`AGN disk </review/agn_disk>`, :doc:`torus </review/agn_torus>`
and :doc:`AGN line </review/agn_lines>` pages. Suggested priors below are
starting choices; they are not automatically assigned by the components.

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
     - free, spatial, with GMRF smoothing and a bounded ``TopHat(-5, 5)``
       (the training range)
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
their training ranges should bound the priors: ``dust2`` 0 to 4, ``dust_index`` −1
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

Stars (``SSPStars``) and star formation histories
-------------------------------------------------

With exact FSPS tables (:doc:`spectral_models`), the stellar parameters are
``logmass``, ``logzsol`` and ``zred`` as above, plus those of the chosen star
formation history. The metallicity range is the FSPS grid's (about −2.5 to
+0.5 for MIST); there is no training range.

.. list-table::
   :header-rows: 1
   :widths: 18 22 12 20 28

   * - Parameter
     - Units
     - Default
     - Range
     - Suggestion
   * - ``logzsol``
     - log10 Z\ :sub:`*`/Z☉
     - required
     - grid (FSPS nodes)
     - free, spatial; keep the prior inside the grid
   * - ``logzsol_sigma``
     - dex
     - 0.2
     - prior
     - only with ``zinterp="mdf"``
   * - ``zred``
     -
     - the table's
     -
     - shared, fixed with ``basis="bins"``
   * - ``logsfr_ratios``
     - log10 SFR ratio (``ContinuityBins``)
     - 0
     - prior −5 to 5
     - free, spatial, bounded prior
   * - ``z_fraction``
     - (``DirichletBins``)
     - 0.5
     - 0 to 1
     - free with Beta priors
   * - ``tage``
     - Gyr (exponential, delayed-τ, constant)
     - 5
     - up to the age of the universe
     - free
   * - ``tau``
     - Gyr (exponential, delayed-τ)
     - 1
     - prior e.g. 0.1 to 10
     - free
   * - ``burst_logage``
     - log10 yr (``BurstSFH``)
     - 8
     - the SSP ages
     - free
   * - ``dpl_tau``, ``dpl_alpha``, ``dpl_beta``
     - Gyr, slopes (``DoublePowerLawSFH``)
     - 3, 2, 2
     - prior
     - free
   * - ``lognorm_t0``, ``lognorm_tau``
     - ln Gyr, width (``LogNormalSFH``)
     - 1.5, 0.5
     - prior
     - free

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

Additional attenuation shapes
-----------------------------

Curves other than KC13 add their shape parameters as ``dust_<name>``, and two
options add parameters of their own:

.. list-table::
   :header-rows: 1
   :widths: 18 22 12 20 28

   * - Parameter
     - Units
     - Default
     - Range
     - Suggestion
   * - ``dust_bump``
     - 2175 Å bump amplitude (``salim18``, ``noll09``, ``ccm89``)
     - 0 (1 for ``ccm89``)
     - prior
     - shared, or fixed
   * - ``dust_R_V``
     - (``ccm89``, ``f99``)
     - 3.1
     - prior
     - fixed
   * - ``f_unobscured`` (your name)
     - fraction of light behind no dust (``Screen(f_unobscured=...)``)
     - 0
     - 0 to 1
     - spatial if the UV needs it
   * - ``line_tau_scale``
     - line optical depth / continuum optical depth
     - 1
     - prior
     - shared
   * - ``tau_V_total``, ``mu``
     - (``cf00_dust_derived``)
     - 1, 0.6
     - prior
     - replace ``dust2``/``dust1``
   * - ``Av``, ``eta``
     - mag, multiplier (``bagpipes_dust_derived``)
     - 1, 1
     - ``eta`` ≥ 1
     - replace ``dust2``/``dust_ratio``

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

The total infrared luminosity is set by energy balance, so these three change
the *shape* of the dust spectrum redward of about 1 µm. Their near-IR effect
depends on the bands and dust contribution. Fix them at the defaults unless you
have at least two bands in the rest-frame mid- or far-IR (for example WISE W3
and W4 or MIPS 24 µm); even then, fit them as shared parameters, since the
mid-IR images have large PSFs and cover the galaxy with a handful of pixels.

Other dust emission models
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 18 22 12 20 28

   * - Parameter
     - Units
     - Default
     - Range
     - Suggestion
   * - ``dust_temp``, ``dust_beta``
     - K, emissivity index (``ModifiedBlackbody``, ``Casey12``)
     - 35, 1.6
     - prior
     - shared
   * - ``alpha_mir``
     - mid-IR power-law slope (``Casey12``)
     - 2.0
     - prior
     - shared or fixed
   * - ``bc_xi_pah``, ``bc_xi_mir``
     - fractions of birth-cloud dust luminosity (``TwoComponentDust``)
     - 0.1, 0.2
     - 0 to 1
     - fixed
   * - ``bc_temp_warm``
     - K (``TwoComponentDust``)
     - 45
     - 30 to 60
     - shared
   * - ``ism_xi_cold``, ``ism_temp_cold``
     - fraction, K (``TwoComponentDust``)
     - 0.7, 20
     - 0.5–1, 15–25
     - shared

``NDTemplateDust`` parameters are named after its table's axes
(``duste_<axis>``). Rename any of these with ``rename_params`` to use two
copies of a model.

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

The radial AGN prior (:doc:`spatial_priors`) is a Gaussian that narrows with
distance from the centre, pulling each amplitude to its "no AGN" value: by
default the lower bound of its prior, which is 0 for linear amplitudes such
as ``fagn`` and ``fagn_bbb`` and the lowest allowed value for logarithmic ones
such as ``log_fagn_bbb``. The torus and disk components accept a value of 0
for the linear amplitudes, unlike the stock emulator's own ``fagn`` input.

More AGN components
-------------------

.. list-table::
   :header-rows: 1
   :widths: 18 22 12 20 28

   * - Parameter
     - Units
     - Default
     - Range
     - Suggestion
   * - ``log_lagn_5500``
     - log10 λL\ :sub:`λ` (5500 Å) / L☉ (``AGNDisk``)
     - −10
     - prior
     - free, spatial, with the radial prior
   * - ``agn_alpha_lam_blue``, ``agn_alpha_lam_red``
     - L\ :sub:`λ` slopes (``AGNDisk(template="broken_powerlaw")``)
     - −1.5, −1.5
     - prior
     - shared
   * - ``log_lhbeta_broad_to_l5500``
     - log10 L(Hβ broad) / λL\ :sub:`λ` (5500 Å) (``AGNBroadLines``)
     - −2.0
     - prior
     - shared
   * - ``log_bl_nl``
     - log10 broad / narrow Hβ (``bl_nl_param()``)
     - 1.5
     - prior
     - instead of the above
   * - ``agn_blr_fwhm``
     - km/s, shared by broad lines and Fe II
     - 4000
     - prior
     - shared or fixed
   * - ``agn_baldwin_beta``
     - Baldwin-effect slope (``baldwin=True``)
     - 0.2
     - prior
     - fixed
   * - ``log_balmer_to_l5500``
     - log10 L\ :sub:`ν` (Balmer edge) / disk L\ :sub:`ν` (5500 Å)
     - −0.5
     - prior
     - shared
   * - ``log_lfeii_to_l5500``
     - log10 L(Fe II) / λL\ :sub:`λ` (5500 Å) (``AGNFeII``)
     - −1.0
     - prior
     - shared
   * - ``agn_cf``
     - torus covering factor (``AGNTorus("disk")``, ``AGNTorusTable``)
     - 0.5
     - 0 to 1
     - shared
   * - ``agn_tau97``, ``agn_incl``
     - SKIRTOR optical depth, inclination (``AGNTorusTable``)
     - table midpoints
     - grid
     - shared

With the absolute ``log_lagn_5500`` as the spatial AGN amplitude, give the
radial prior ``param_names=["log_lagn_5500"]`` and an ``off_values`` entry at
a luminosity that is negligible in your images.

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
