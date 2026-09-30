Choosing a spectral model
=========================

The spectrum of each model pixel comes from a
:py:class:`~prospect.spectral.SpectralModel`, which is built from a list of
components. Each component describes one piece of physics: the stellar
population, nebular emission, dust attenuation, dust emission, an AGN, or
absorption by the intergalactic medium. This page describes the available
components and the set-ups that suit common kinds of data.

The stellar light has two interchangeable sources: the **speculator emulator**
of the Prospector-α model (:py:class:`~prospect.spectral.SpeculatorContinuum`),
and **exact FSPS spectra from precomputed tables**
(:py:class:`~prospect.spectral.SSPStars`), which works with any star
formation history you choose. Everything else (nebular emission, dust, AGN)
is the same for both. How the components
work internally is described in :doc:`/review/spectral_model`,
:doc:`/review/stellar_emulator` and :doc:`/review/emission`.

The :doc:`/review/spectral_components` reference has a separate page for each
component, covering every constructor setting, the parameters it exposes,
supported ranges and starting choices. Constructor defaults do not make a
parameter free: use :doc:`parameters` to choose what is fitted.

The physical picture
--------------------

The observed spectrum combines light **produced** by stars, gas and possibly
an AGN with light **removed and reprocessed** by dust and intergalactic gas.
Stellar mass scales the population; the SFH determines which stellar ages
contribute. Young massive stars provide ionizing photons, so their gas can
add bright emission lines even when it contains little stellar mass.
Dust usually suppresses the UV more than the optical and returns absorbed
energy in the infrared. An AGN supplies a separate source of power.

.. figure:: /_static/figures/spectral_energy_flow.svg
   :alt: Stars emit continuum and ionize gas; dust attenuates stellar and gas light and reradiates absorbed energy in the infrared; escaping light passes through the IGM and the telescope response.
   :width: 100%

   A guide to the physics, not the software evaluation order. The dust
   energy balance is local to each model pixel; IGM absorption is external
   to the galaxy and does not heat its dust.

Read :doc:`/review/stellar_emulator` for how stellar populations are added,
:doc:`/review/nebular_lines` and :doc:`/review/nebular_continuum` for the gas,
:doc:`/review/dust_attenuation` and :doc:`/review/dust_emission` for the dust,
and :doc:`/review/agn_disk` for the AGN picture. These pages include diagrams,
parameter-comparison plots and citations; :doc:`/review/references` collects
the original papers with short reading notes.

A first spectral model
----------------------

For optical to near-IR imaging of a galaxy without an AGN, the recommended
model has three components:

.. code-block:: python

   sm = SpectralModel(
       [SpeculatorContinuum(MODEL_DIR, intrinsic=True, max_resolution=500),
        NebularLines(),
        DustAttenuation("kc13")],
       param_ties={"gas_logz": "logzsol"})
   print(sm.describe())

* :py:class:`~prospect.spectral.SpeculatorContinuum` is the stellar emulator.
  With ``intrinsic=True`` it provides only the dust-free light of the stars
  (and their nebular continuum), split into stars younger and older than
  10 Myr so that birth-cloud dust can be applied to the young ones.
* :py:class:`~prospect.spectral.NebularLines` adds the nebular emission lines,
  whose luminosities follow the star formation rate of the last 20 Myr implied
  by the stellar population.
* :py:class:`~prospect.spectral.DustAttenuation` applies dust: a diffuse
  screen (the Kriek & Conroy 2013 curve here) to everything, and an extra
  birth-cloud screen to the young stars and their lines.
* ``param_ties`` makes the gas-phase metallicity equal to the stellar
  metallicity in every pixel, since broadband images constrain it very weakly
  on its own.
* ``max_resolution=500`` bins the emulator output to a resolving power of at
  most 500. Broadband photometry changes by less than 0.005 mag, and the model
  becomes several times cheaper. Leave it out if you want the full-resolution
  spectrum (for plotting spectra, not for fitting photometry).

The same model with exact FSPS stars instead of the emulator (the tables are
found in, or built into, ``$SPASED_DATA``; see `Exact FSPS stars from tables`_):

.. code-block:: python

   from prospect.spectral.builders.fsps import resolve_nebular

   neb = resolve_nebular()
   sm = SpectralModel(
       [SSPStars(basis="bins", zred=1.2, max_resolution=500),   # Prospector-α bins
        NebularLines(table=neb["lines"]), NebularContinuum(table=neb["cont"]),
        DustAttenuation("kc13")],
       param_ties={"gas_logz": "logzsol"})

or, with the same components chosen for you,
``sm, shared, spatial = presets.prospector_alpha(zred=1.2)``.

:py:meth:`~prospect.spectral.SpectralModel.describe` prints how the
components are linked and lists every parameter with its default. It is worth
reading once for every new set-up. For the model above it looks like this
(abridged):

.. code-block:: text

   Evaluation order:
     [emitter] stellar
         channel stellar_young: continuum, intrinsic
         channel stellar_old: continuum, intrinsic
         provides mass_formed
         ...
         provides logzsol
         provides sfr_young
         fixed inputs: dust2=0, dust_index=0, dust_ratio=0, fagn=1e-05, agn_tau=20
         young/old split at 10 Myr (FSPS young-star + nebular-continuum tables)
     [emitter] nebular_lines
         channel neb_young: lines, intrinsic
         channel neb_old: lines, intrinsic
         requires sfr_young <- stellar
         requires logzsol <- stellar
     [stage] dust
         provides L_absorbed
         provides tau_diffuse
         attenuates stellar_young: diffuse + birth; stellar_old: diffuse; neb_young: diffuse + birth; neb_old: diffuse

   Parameters (name [n] default units : used by):
     logzsol          [1] default=required log10 Z/Zsun : stellar
     logsfr_ratios    [6] default=0.0 log10 : stellar
     zred             [1] shared default=0.0  : stellar
     ...
     dust2            [1] default=0.0  : dust
     dust_index       [1] default=0.0  : dust
     dust_ratio       [1] default=1.0  : dust
     ...

   Tied parameters (param_ties):
     gas_logz         <- logzsol : stellar, nebular_lines

The components
--------------

.. list-table::
   :header-rows: 1
   :widths: 24 12 64

   * - Component
     - Kind
     - What it adds
   * - :doc:`SpeculatorContinuum </review/stellar_emulator>`
     - emitter
     - The stellar continuum from the speculator emulator of the Prospector-α
       model (Alsing et al. 2020), 1000 Å – 30 µm. Either the dust-free stars
       (``intrinsic=True``) or the full spectrum as the network was trained,
       with dust, dust emission and the AGN torus built in.
   * - :py:class:`~prospect.spectral.SSPStars`
     - emitter
     - Exact FSPS stellar spectra (stars only) from precomputed tables, with a
       star formation history of your choice (continuity, Dirichlet, any
       age bins, delayed-τ, exponential, constant, burst, double power law,
       log-normal).
   * - :doc:`NebularLines </review/nebular_lines>`
     - emitter
     - 166 nebular emission lines from the FSPS Cloudy grids, scaled by the
       recent star formation rate.
   * - :doc:`NebularContinuum </review/nebular_continuum>`
     - emitter
     - The nebular continuum, for stellar emitters that do not already include
       it (the stock emulator does).
   * - :doc:`YoungStars </review/young_stars>`
     - emitter
     - Stars younger than 10 Myr from exact FSPS tables. Used internally by
       the emulator's young/old split, and on its own next to an emulator of
       old stars only.
   * - :doc:`DustAttenuation </review/dust_attenuation>`
     - stage
     - Diffuse and birth-cloud dust screens with a choice of curve
       (``kc13``, ``calzetti``, ``power_law``, ``reddy``, ``salim18``,
       ``noll09``, ``ccm89``, ``f99``, ``g03_smc``, ``g03_lmc``), optionally
       partly unobscured; computes the absorbed luminosity for energy
       balance, in total and split into birth-cloud, diffuse and AGN parts.
   * - :doc:`DustEmission </review/dust_emission>`
     - emitter
     - Draine & Li (2007) dust emission, normalised by energy balance to the
       luminosity the dust absorbs.
   * - :py:class:`~prospect.spectral.ModifiedBlackbody`,
       :py:class:`~prospect.spectral.Casey12`,
       :py:class:`~prospect.spectral.TwoComponentDust`,
       :py:class:`~prospect.spectral.NDTemplateDust`
     - emitter
     - Other dust emission models, also energy-balanced: a modified
       blackbody, Casey (2012) (blackbody + mid-IR power law), a MAGPHYS-like
       warm birth-cloud + cold ISM model, and any template grid.
   * - :doc:`AGNTorus </review/agn_torus>`,
       :py:class:`~prospect.spectral.AGNTorusTable`
     - emitter
     - The Nenkova et al. (2008) clumpy torus, as in FSPS, or a torus
       template grid such as SKIRTOR; normalised absolutely, to the stars
       (``fagn``) or to the disk (covering factor).
   * - :doc:`AGNDisk </review/agn_disk>`
     - emitter
     - An accretion-disk continuum (the Temple et al. 2021 template used by
       Prospector, a power law, or a broken power law).
   * - :doc:`AGNLines </review/agn_lines>`
     - emitter
     - AGN narrow emission lines with the Richardson et al. (2014) ratios.
   * - :py:class:`~prospect.spectral.AGNBroadLines`
     - emitter
     - Broad emission lines (Vanden Berk et al. 2001 ratios) with a common
       velocity width, seen through the same dust as the disk.
   * - :py:class:`~prospect.spectral.AGNBalmerContinuum`,
       :py:class:`~prospect.spectral.AGNFeII`
     - emitter
     - The broad-line region's Balmer continuum and Fe II pseudo-continuum.
   * - :doc:`IGMAbsorption </review/igm_absorption>`
     - stage
     - Madau (1995) absorption by the intergalactic medium.
   * - :py:func:`~prospect.spectral.param_quantity`,
       :py:class:`~prospect.spectral.Derived`,
       :doc:`ContinuitySFH </review/continuity_sfh>`
     - derived
     - Small helpers that turn parameters into the physical quantities other
       components use, for example to make the nebular SFR a free parameter.

*Emitters* produce light, *stages* change it (dust and the IGM), and *derived*
components compute quantities from parameters. Components pass physical
quantities to each other, such as the recent SFR, the stellar metallicity or
the luminosity absorbed by dust, and the model connects them automatically
(see `Linking components`_ below). The order in which you list the components
does not matter: the model works out the evaluation order from these links,
and the wavelength grid comes from the stellar component wherever it is in the
list.

The stellar emulator in its two modes
-------------------------------------

The stock emulator networks were trained on FSPS spectra of the Prospector-α
model that include dust attenuation, dust emission, the AGN torus and the
nebular continuum, but not the nebular emission lines. The emulator can be
used in two ways.

**Intrinsic mode** (``intrinsic=True``, recommended). The network is
evaluated with no dust and the torus switched off, which leaves the stars and
their nebular continuum. Dust, dust emission and the AGN then come from the
separate modules, with their own parameters. The output is split at 10 Myr
into ``stellar_young`` and ``stellar_old`` channels, using exact FSPS tables
for the young stars, so that birth-cloud dust reaches only the young stars as
in FSPS. This mode follows FSPS as closely as the network itself allows in the
UV to near-IR, and much more closely in the mid-IR, where the network's own
dust emission disagrees with FSPS (see :doc:`/review/validation`).

**As trained** (``intrinsic`` left out). The network produces the full
attenuated spectrum, including dust emission and the torus, from its own
``dust2``, ``dust_index``, ``dust_ratio``, ``fagn`` and ``agn_tau`` inputs. A
``DustAttenuation`` stage in the same model then attenuates only the emission
lines, with the same parameter values. This mode reproduces fits made before
the modular model existed.

A few options of :py:class:`~prospect.spectral.SpeculatorContinuum` are worth
knowing:

``max_resolution``
   Bins the output to bins no narrower than :math:`\lambda/R`. The binning is
   folded into the network's PCA basis, so it costs nothing at run time and
   every other module works on fewer wavelengths. ``500`` is a good choice for
   photometry.

``wave_range=(lo, hi)``
   Keeps only rest-frame wavelengths in this range. It makes the network
   cheaper, but it should not be used together with
   :py:class:`~prospect.spectral.DustEmission`, because the absorbed
   luminosity is integrated over the grid and trimming the UV would lose most
   of it.

``young_split``
   On by default in intrinsic mode. Turning it off gives a single
   ``stellar_nosplit`` channel that receives only the diffuse dust screen, so
   young stars miss their birth-cloud dust; this is mainly useful for
   comparisons.

A note on redshift: in these networks, redshift only sets the ages of the star
formation history bins (through the age of the universe), and the training set
covers :math:`0.5 < z < 2.5`. Below :math:`z = 0.5` the oldest bin reaches
ages the network never saw, so low-redshift fits deserve a check, for example
with :py:meth:`~prospect.models.jax_scene_model.JaxSceneModel.component_sed`
and its comparison against FSPS.

Exact FSPS stars from tables
----------------------------

:py:class:`~prospect.spectral.SSPStars` computes the stellar continuum as a
weighted sum of FSPS spectra stored in a table: one matrix product per pixel,
with no emulator error. The weights come from the star formation history you
pass in and from the metallicity. It has two modes:

``basis="bins"``
   The table holds FSPS's own spectrum of one solar mass formed in each of a
   fixed set of age bins, built exactly like Prospector's ``FastStepBasis``.
   The sum reproduces Prospector's continuity and Dirichlet SFHs spectrum for
   spectrum. The bins, and therefore the table, belong to one redshift, which
   must be fixed in the fit. Use ``ContinuityBins`` (the default, with
   ``logsfr_ratios``) or ``DirichletBins`` (``z_fraction``).
``basis="ssp"``
   The table holds every FSPS single stellar population, and any star
   formation history below can be used, including ones whose bins move with a
   free redshift. The mass formed at each age is spread over the neighbouring
   FSPS ages the way FSPS does for tabular star formation histories.

.. code-block:: python

   from prospect.spectral import (SSPStars, ContinuityBins, DirichletBins, BinnedSFH,
                                  DelayedTauSFH, ExponentialSFH, ConstantSFH, BurstSFH,
                                  DoublePowerLawSFH, LogNormalSFH)

   SSPStars(basis="bins", zred=1.2)                                   # Prospector-α
   SSPStars(basis="ssp", sfh=DelayedTauSFH())                         # tage, tau
   SSPStars(basis="ssp", sfh=BinnedSFH("zred", nbins=7))              # bins follow a free zred
   SSPStars(basis="ssp", sfh=BinnedSFH(my_agebins, bins=DirichletBins(5)))

Choosing the star formation history
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 28 30 42

   * - SFH
     - Parameters
     - Notes
   * - ``ContinuityBins(nbins)``
     - ``logsfr_ratios`` (``nbins - 1``)
     - log10 SFR ratios of adjacent bins (Leja et al. 2019); keep the prior
       bounded, e.g. ``TopHat(-5, 5)``.
   * - ``DirichletBins(nbins)``
     - ``z_fraction`` (``nbins - 1``)
     - Mass fractions with a Dirichlet prior (Leja et al. 2017), Prospector's
       transform.
   * - ``BinnedSFH(agebins, bins=...)``
     - those of ``bins``
     - Either of the above in *any* age bins on the SSP table: fixed edges
       (log10 years), ``"zred"`` for the Prospector-α bins of the current
       redshift, or a function of the parameters. No table per bin set.
   * - ``ExponentialSFH``, ``DelayedTauSFH``
     - ``tage``, ``tau`` (Gyr)
     - :math:`e^{-t/\tau}` and :math:`t\,e^{-t/\tau}`, started ``tage`` ago.
   * - ``ConstantSFH``
     - ``tage`` (Gyr)
     - Constant since ``tage`` ago.
   * - ``BurstSFH``
     - ``burst_logage`` (log10 yr)
     - All mass in one burst.
   * - ``DoublePowerLawSFH``
     - ``dpl_tau`` (Gyr), ``dpl_alpha``, ``dpl_beta``
     - Bagpipes' form in time since the Big Bang.
   * - ``LogNormalSFH``
     - ``lognorm_t0`` (ln Gyr), ``lognorm_tau``
     - Log-normal in time since the Big Bang.

Like every parameter, the SFH parameters can be spatial or shared, fitted or
fixed, and smoothed with the GMRF prior. The mass is always ``logmass``, the
total mass formed.

Metallicity is a single value per pixel (``logzsol``), interpolated between
FSPS's metallicity grid points exactly as FSPS does it. Keep its prior inside
the grid (about −2.5 to +0.5 for MIST); outside it FSPS's rule extrapolates.
``zinterp="mdf"`` replaces the single metallicity by a Gaussian distribution
of width ``logzsol_sigma``: a different physical model, not a smoothing trick.

Nebular emission comes from the FSPS nebular tables built for the same FSPS
set-up (``resolve_nebular`` above) and follows the recent star formation rate
the SFH implies. For the continuity bins this is exactly FSPS's nebular
emission; for other histories it assumes a constant SFR within the last
10 Myr and 10–20 Myr.

Where the tables come from
~~~~~~~~~~~~~~~~~~~~~~~~~~

Tables live in a data directory, ``$SPASED_DATA`` (``~/.spased`` if the
variable is not set). Each table ``<kind>/<name>.npz`` has a readable
``<name>.json`` next to it recording how it was built (the FSPS version,
isochrones and spectral library, IMF, every FSPS parameter, and the bins and
redshift for a bin table), and ``index.json`` lists them all. Components find
their table **by these build parameters**, not by name. If none matches and
python-fsps is installed, the table is built and registered on the spot; if
it is not installed (say, on a GPU node), the error message gives the command
to run elsewhere:

.. code-block:: bash

   export SPASED_DATA=/path/to/tables
   python scripts/build_spased_data.py ssp            # the SSP table (once per FSPS set-up)
   python scripts/build_spased_data.py nebular        # the nebular tables
   python scripts/build_spased_data.py bins --zred 1.2   # a bin table, only for basis="bins"
   python scripts/build_spased_data.py list           # what is there

Build them once and keep them: a fit only reads them, and the fitting machine
does not need FSPS. The SSP table depends only on the FSPS set-up (isochrones,
spectral library, IMF, ...): not on the SFH, the redshift or the priors. Only
``basis="bins"`` needs a table per set of bins and redshift. Pass
``sps_kwargs={"imf_type": ...}`` to ``SSPStars`` (and ``resolve_nebular``) for
another IMF, and ``auto_build=False`` to forbid building.

Presets
~~~~~~~

:py:func:`~prospect.spectral.presets.prospector_alpha` returns the spectral
model and the scene configuration of the Prospector-α model (continuity SFH
with bounded ``logsfr_ratios``, Chabrier IMF, KC13 dust, DL07 dust emission,
FSPS nebular emission, the Nenkova torus), on either stellar source:

.. code-block:: python

   from prospect.spectral import presets

   sm, shared, spatial = presets.prospector_alpha(zred=1.2)                      # FSPS tables
   sm, shared, spatial = presets.prospector_alpha(zred=1.2, backend="speculator",
                                                  speculator_dir=MODEL_DIR)
   model = JaxSceneModel(shared, spatial, grid)

Common set-ups
--------------

Choose components from the *rest-frame* band coverage and the emission you
need to explain. A useful sequence is to fit stars, nebular lines and dust
first, examine residual images and aperture SEDs, then add the IR or nuclear
components the data can constrain. Compare models using the same masks,
uncertainties and priors on their shared parameters. More components can
fit the same colors with different physical interpretations.

Avoid counting the same emission twice:

* In intrinsic mode the stock continuum still includes young stars and
  nebular continuum. Do not add ``YoungStars`` or ``NebularContinuum``.
* In as-trained mode it also includes dust emission and the torus. Do not
  add ``DustEmission`` or ``AGNTorus`` to it.
* Nebular lines and the AGN disk, lines and broad-line-region continua are
  separate from the stock continuum in either mode.

The component reference pages linked above explain these combinations and
the quantities each component needs.

Optical to near-IR imaging
~~~~~~~~~~~~~~~~~~~~~~~~~~

The model at the top of this page. Without bands in the rest-frame mid-IR
there is no need for dust emission: no band sees it.

Adding mid-IR bands
~~~~~~~~~~~~~~~~~~~

With bands in the rest-frame mid-IR, such as WISE W3 and W4 or Spitzer MIPS
24 µm, the dust emission becomes visible and
:py:class:`~prospect.spectral.DustEmission` should be added. It re-emits the
luminosity absorbed by the dust stage with Draine & Li (2007) templates, so
the total infrared luminosity is set by energy balance and adds no free
parameters; only the shape of the infrared spectrum depends on the
``duste_*`` parameters.

.. code-block:: python

   sm = SpectralModel(
       [SpeculatorContinuum(MODEL_DIR, intrinsic=True, max_resolution=500),
        NebularLines(),
        DustAttenuation("kc13"),
        DustEmission()],
       param_ties={"gas_logz": "logzsol"})

The emulator's grid ends at 30 µm in the rest frame. A wholly unsupported
band is rejected during observation preparation, while a partly covered
band can have missing flux. Check the full throughput, not just the band
center, and leave unsupported bands out, or use
:py:class:`~prospect.spectral.SSPStars`, whose FSPS grid extends well beyond
30 µm. See :doc:`/review/dust_emission`
for the shape parameters and the distinction between bolometric energy
balance and the truncated output spectrum.

Other dust emission models replace ``DustEmission()`` in the same place and
are energy-balanced in the same way:

* ``Casey12()``: a modified blackbody (``dust_temp``, ``dust_beta``) plus a
  mid-IR power law (``alpha_mir``). Few parameters and smooth, but no PAH
  features, so it fits 8 µm bands poorly.
* ``ModifiedBlackbody()``: a single blackbody; combine several with
  ``rename_params`` (`Two copies of a component`_).
* ``TwoComponentDust()``: MAGPHYS-like. The energy absorbed in birth clouds
  heats warm dust (``bc_temp_warm``), hot mid-IR dust and PAHs; the energy
  absorbed in the diffuse ISM heats mostly cold dust (``ism_temp_cold``).
  The warm-to-cold balance therefore follows the attenuation.
* ``NDTemplateDust(table)``: any template grid in ``$SPASED_DATA``.

``ModifiedBlackbody``, ``Casey12`` and ``NDTemplateDust`` take ``energy=`` to
choose which absorbed luminosity they re-emit (``"L_absorbed"`` by default, or
``"L_absorbed_birth"``, ``"L_absorbed_diffuse"``, ``"L_absorbed_agn"``).

A galaxy with an AGN
~~~~~~~~~~~~~~~~~~~~

The torus adds mid-IR emission and the accretion disk a blue continuum.
The scene's amplitude map determines its spatial extent; the disk emitter
does not impose a point source. Normalising both relative to the galaxy keeps their parameters
easy to interpret:

.. code-block:: python

   sm = SpectralModel(
       [SpeculatorContinuum(MODEL_DIR, intrinsic=True, max_resolution=500),
        NebularLines(),
        AGNTorus("fagn"),                      # L_torus = fagn x L_bol of the stars (FSPS)
        AGNDisk(normalization="galaxy_5500"),  # fagn_bbb = L_nu,AGN / L_nu,galaxy at 5500 A
        AGNLines(normalization="disk"),        # narrow lines tied to the disk luminosity
        DustAttenuation("kc13"),
        DustEmission()],
       param_ties={"gas_logz": "logzsol"})

The AGN parameters are usually made spatial and kept near the nucleus with a
radial prior (:doc:`spatial_priors`). For a galaxy without an AGN, leave the
AGN modules out altogether: every continuum channel costs time in each
gradient.

The :doc:`disk </review/agn_disk>`, :doc:`torus </review/agn_torus>` and
:doc:`line </review/agn_lines>` references explain all normalization options.
``fagn`` is a torus/stellar *bolometric* ratio; ``fagn_bbb`` is a disk/galaxy
ratio at 5500 Å. Neither is an observed AGN fraction, and they are not tied
to each other. The radial prior pulls each amplitude to its "no AGN" value,
by default the lower bound of its prior: 0 for a linear amplitude such as
``fagn``, the lowest allowed value for a log amplitude such as
``log_fagn_bbb``. Start with fixed template shapes and add amplitude freedom
before fitting slopes, extinction or line ratios.

A type-1 nucleus also shows broad lines and the broad-line region's
pseudo-continuum. Normalising everything absolutely to the disk keeps the
disk as the one spatial amplitude:

.. code-block:: python

   sm = SpectralModel(
       [SpeculatorContinuum(MODEL_DIR, intrinsic=True, max_resolution=500),
        NebularLines(),
        AGNDisk(),                             # log_lagn_5500: lambda L_lambda(5500 A) [Lsun]
        AGNLines(normalization="disk"),        # narrow: log_hbeta_to_l5500
        AGNBroadLines(),                       # broad: log_lhbeta_broad_to_l5500, agn_blr_fwhm
        AGNBalmerContinuum(),                  # log_balmer_to_l5500
        AGNTorus("disk"),                      # L_torus = agn_cf x L_disk
        DustAttenuation("kc13"),
        DustEmission()],
       param_ties={"gas_logz": "logzsol"})

The broad and narrow lines have separate normalisations, so their ratio is
fitted; to put a prior on the ratio itself, add ``bl_nl_param()``, which
replaces ``log_lhbeta_broad_to_l5500`` by ``log_bl_nl``. The broad lines,
Balmer continuum and Fe II are seen through the same screens as the disk, so
a large ``dust4`` hides them together (a type-2 nucleus) while the narrow
lines stay. Their width ``agn_blr_fwhm`` (km/s) matters for broadband
photometry only where a line falls near a filter edge or in a medium band.
Fe II needs a template built from a file you download
(``build_spased_data.py feii``), and a SKIRTOR torus the SKIRTOR library
(``build_spased_data.py skirtor``, then ``AGNTorusTable("skirtor")``).

Reproducing a fit with the emulator's own dust
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   sm = SpectralModel([SpeculatorContinuum(MODEL_DIR, max_resolution=500),
                       NebularLines(),
                       DustAttenuation("kc13")],
                      param_ties={"gas_logz": "logzsol"})

Here ``dust2`` has no default (the network needs it, so give it an ``init`` or
a prior), and ``dust2``, ``dust_index``, ``dust_ratio``, ``fagn`` and
``agn_tau`` go into the network. Their training ranges should bound the priors
(the network does not enforce them):
``dust2`` 0–4, ``dust_index`` −1–0.4, ``dust_ratio`` 0–2, ``fagn`` 1e-5–3 and
``agn_tau`` 5–150, and starting values have to lie inside them (for example
``fagn`` at 1e-3 with a prior of ``T(1e-5, 3)``).

The legacy emulator basis
~~~~~~~~~~~~~~~~~~~~~~~~~

A :py:class:`~prospect.sources.jax_speculator_basis.JaxSpeculatorBasis` can
still be passed wherever a spectral model is expected. It behaves like the
previous set-up without ``NebularLines``: the network as trained, with no
emission lines. Fits made with versions of this basis before the unit fixes
are not directly comparable with new ones (see
:doc:`/review/stellar_emulator`).

Blue bands at high redshift
~~~~~~~~~~~~~~~~~~~~~~~~~~~

When a band reaches below rest-frame Lyα, add
:py:class:`~prospect.spectral.IGMAbsorption`. The nebular line list includes
Lyα with Case B strength and no escape fraction, as in FSPS and Prospector;
drop it with ``NebularLines(exclude=["Ly-alpha 1215"])`` if that is not
wanted.

Dust attenuation options
------------------------

:py:class:`~prospect.spectral.DustAttenuation` follows the two-component
model of FSPS and Prospector. Each channel is seen through a set of *screens*:

``diffuse``
   Optical depth ``dust2`` (:math:`\tau_V`) with the chosen curve. The KC13
   curve (``"kc13"``) has a free slope ``dust_index`` and a UV bump whose
   strength follows the slope; ``"calzetti"`` and ``"reddy"`` have fixed
   shapes; ``"power_law"`` is :math:`(\lambda/5500\,\text{Å})^{\rm index}`.
``birth``
   An extra power-law screen for stars younger than 10 Myr and their nebular
   emission, with optical depth ``dust1 = dust_ratio * dust2``
   (``birth="ratio"``, the default and the Prospector-α choice) or a free
   ``dust1`` (``birth="dust1"``), and slope ``dust1_index`` (−1).
``agn``
   Extra reddening of the AGN disk and broad-line region, ``dust4`` with
   slope ``dust4_index``.

The diffuse curve is chosen by name; curves with shape parameters add them
as ``dust_<name>`` parameters:

.. list-table::
   :header-rows: 1
   :widths: 18 30 52

   * - Curve
     - Shape parameters
     - Notes
   * - ``kc13``
     - ``dust_index``
     - Kriek & Conroy (2013): Calzetti times a power law, with a 2175 Å bump
       tied to the slope (Prospector-α).
   * - ``salim18``, ``noll09``
     - ``dust_index``, ``dust_bump``
     - The same form with the bump strength free (Salim et al. 2018;
       ``noll09`` can also free the bump's centre and width).
   * - ``calzetti``, ``reddy``
     - none
     - Fixed shapes.
   * - ``power_law``
     - ``dust_index``
     - :math:`(\lambda/5500\,\text{Å})^{\rm index}`.
   * - ``ccm89``
     - ``dust_R_V``, ``dust_bump``
     - Cardelli et al. (1989) as FSPS's ``dust_type=1``.
   * - ``f99``, ``g03_smc``, ``g03_lmc``
     - ``dust_R_V`` (``f99``)
     - Fitzpatrick (1999) and the Gordon et al. (2003) SMC and LMC curves.

Two more options change how the screens act. A screen can cover only part of
the light (``Screen(..., f_unobscured="name")``, Lower et al. 2022), which
decouples the UV attenuation from the optical. ``line_tau_scale=True`` adds a
parameter that scales the optical depth seen by emission lines relative to
the continuum. For other conventions, ``cf00_dust_derived()`` fits the total
young-star attenuation and the ISM fraction ``mu`` of Charlot & Fall (2000),
and ``bagpipes_dust_derived()`` fits Bagpipes' ``Av`` and ``eta``.

By default the young stellar and nebular channels get ``diffuse + birth``,
the older ones and the torus get ``diffuse``, the disk gets ``diffuse + agn``,
and the AGN lines are left unattenuated, as in Prospector. The mapping can be
changed per channel, and new screens can be defined, for example a separate
diffuse screen for the AGN:

.. code-block:: python

   from prospect.spectral import Screen

   dust = DustAttenuation(
       "kc13",
       screens={"agn_diffuse": Screen("dust2_agn", "kc13", "dust_index")},
       channel_screens={"agn": ("agn_diffuse",)})

This declares a new parameter ``dust2_agn`` that behaves like any other.

Linking components
------------------

Components are linked by named *quantities*. The emulator, for example,
provides ``sfr_young`` (the mean SFR in the last 0–10 and 10–20 Myr) and
``logzsol``, which the nebular lines require; the dust stage provides
``L_absorbed``, which the dust emission requires. The model resolves every
link when it is built and raises an error naming the component and the
missing quantity if something cannot be found. :doc:`/review/spectral_model`
lists all the quantities.

Two kinds of ties change these links.

Tying one parameter to another
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``param_ties`` makes a parameter follow another one instead of being set:

.. code-block:: python

   sm = SpectralModel([...], param_ties={"gas_logz": "logzsol"})                        # equal, per pixel
   sm = SpectralModel([...], param_ties={"gas_logz": lambda p, xp: p["logzsol"] - 0.2})  # any function

A tied parameter stops being a parameter of the model. It disappears from the
parameter configuration, ``describe()`` lists it under "Tied parameters",
every component that reads it sees the tied value, and trying to set it raises
an error. A function tie receives the per-pixel parameters in ``p`` and must
use ``xp`` (numpy or jax.numpy) for any array operation, so that it works in
both. Prospector's own ``depends_on`` mechanism is not supported by the scene
model, which refuses it, because its compiled forward model would ignore it.

Untying a quantity
~~~~~~~~~~~~~~~~~~

The nebular emission normally follows the emulator's SFH. To fit the nebular
SFR separately, for example with narrow-band Hα imaging, make it a parameter
of its own:

.. code-block:: python

   from prospect.spectral import param_quantity

   sm = SpectralModel([SpeculatorContinuum(MODEL_DIR, intrinsic=True, max_resolution=500),
                       NebularLines(), DustAttenuation("kc13"),
                       param_quantity("sfr_young", "log_sfr_young", log=True)],
                      ties={"sfr_young": "from:log_sfr_young"},
                      param_ties={"gas_logz": "logzsol"})

``log_sfr_young`` (log10 M☉/yr) is then an ordinary parameter that can be
spatial and free. A tie can also be scoped to one consumer, for example
``ties={"nebular_lines.logzsol": "param:logzsol_neb"}`` gives the nebular lines
their own stellar-metallicity parameter while the emulator keeps ``logzsol``.
Note that in intrinsic mode the emulator's young/old split uses its own
``sfr_young``, so untying the nebular SFR affects the lines only.

Two copies of a component
~~~~~~~~~~~~~~~~~~~~~~~~~

Parameters are shared by name, so two copies of the same component read the
same parameters. ``rename_params`` gives one of them its own:

.. code-block:: python

   warm = ModifiedBlackbody(channel="warm_dust", name="warm_dust").rename_params(
       {"dust_temp": "warm_temp", "dust_beta": "warm_beta"})
   cold = ModifiedBlackbody(channel="cold_dust", name="cold_dust")

Renaming onto an existing name ties the two again, deliberately.

Looking at a spectral model on its own
--------------------------------------

A spectral model can be evaluated without a scene, which is useful for getting
a feeling for its parameters. Parameters are given as a dictionary; scalars
are broadcast to every pixel:

.. code-block:: python

   params = {"logmass": 9.0, "logzsol": -0.3, "logsfr_ratios": np.zeros(6),
             "zred": 1.2, "dust2": 0.3}
   out = sm.evaluate(params, n_pix=1)
   wave, lnu = sm.spectrum(params, n_pix=1)    # continuum + lines drawn as Gaussians
   print(out.quantities["stellar.sfr_young"])  # mean SFR in 0-10 and 10-20 Myr

``out.lnu`` is the rest-frame continuum :math:`L_\nu` in L☉/Hz with the mass
applied, ``out.line_lum`` the line luminosities in L☉, and ``out.quantities``
every quantity the components provided, keyed ``"<component>.<quantity>"``.

Writing a new component
-----------------------

A new emission mechanism is a small class: it declares its parameters, the
channels it produces and the quantities it requires or provides, and computes
its output with array operations from ``xp``. The component then works in the
scene model and is differentiable.

.. code-block:: python

   from prospect.spectral import Emitter, Parameter, ChannelInfo, Output, LN10

   class PowerLawXRB(Emitter):
       channels = {"xrb": ChannelInfo("continuum", attenuated=False)}

       def __init__(self):
           super().__init__(name="xrb")
           self.parameters = [Parameter("log_lxrb", -10.0, "log10 Lsun/Hz", "at 1 um")]
           self.requires = ["sfr_young"]    # arrives in q["sfr_young"]

       def setup(self, model):
           self._ln_shape = -0.5 * np.log(model.wave / 1e4)

       def __call__(self, p, q, ctx, xp):
           ln = p["log_lxrb"][:, None] * LN10 + self.const("_ln_shape", xp)[None, :]
           return Output(continuum={"xrb": ln})       # ln L_nu, (n_pix, n_wave)

Map the new channel to dust screens with
``DustAttenuation(channel_screens={"xrb": ("diffuse",)})``; an intrinsic
channel without a mapping receives the diffuse screen, with a warning.
:doc:`/review/spectral_model` describes the component interface in full.

The next step is to decide which parameters vary from pixel to pixel and
which are fitted (:doc:`parameters`).
