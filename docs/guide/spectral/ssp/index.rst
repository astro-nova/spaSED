Stellar populations: SSP grid
=============================

:py:class:`~spased.spectral.SSPStars` computes the stellar continuum as a
weighted sum of FSPS spectra stored in a table: one matrix product per pixel,
with no emulator error and no training range. The weights come from the star
formation history and the metallicity. Any of the histories below can be
used, and all of their parameters can be spatial, shared or fixed like any
other.

.. list-table::
   :header-rows: 1
   :widths: 28 42 30

   * - Model
     - Create with
     - Free parameters
   * - :doc:`continuity`
     - ``SSPStars(basis="bins", zred=z)``
     - ``logsfr_ratios``
   * - :doc:`dirichlet`
     - ``SSPStars(basis="bins", zred=z, sfh=DirichletBins(7))``
     - ``z_fraction``
   * - :doc:`binned`
     - ``SSPStars(basis="ssp", sfh=BinnedSFH(agebins, bins=...))``
     - ``logsfr_ratios`` or ``z_fraction``
   * - :doc:`delayed_tau`
     - ``SSPStars(basis="ssp", sfh=DelayedTauSFH())``
     - ``tage``, ``tau``
   * - :doc:`exponential`
     - ``SSPStars(basis="ssp", sfh=ExponentialSFH())``
     - ``tage``, ``tau``
   * - :doc:`constant`
     - ``SSPStars(basis="ssp", sfh=ConstantSFH())``
     - ``tage``
   * - :doc:`burst`
     - ``SSPStars(basis="ssp", sfh=BurstSFH())``
     - ``burst_logage``
   * - :doc:`double_power_law`
     - ``SSPStars(basis="ssp", sfh=DoublePowerLawSFH())``
     - ``dpl_tau``, ``dpl_alpha``, ``dpl_beta``
   * - :doc:`lognormal`
     - ``SSPStars(basis="ssp", sfh=LogNormalSFH())``
     - ``lognorm_t0``, ``lognorm_tau``

All of them also have the parameters of the emitter itself (``logmass``,
``logzsol``, ``zred``), below.

.. toctree::
   :hidden:

   continuity
   dirichlet
   binned
   delayed_tau
   exponential
   constant
   burst
   double_power_law
   lognormal

The ``SSPStars`` emitter
------------------------

.. code-block:: python

   SSPStars(table=None, basis="bins", sfh=None, zinterp="reference",
            max_resolution=None, t_esc_yr=1e7, mass_param="auto", expect=None,
            n_t=3000, sps_kwargs=None, agebins=None, zred=None, auto_build=True,
            name="stellar")

.. list-table::
   :header-rows: 1
   :widths: 20 18 62

   * - Argument
     - Default
     - Meaning
   * - ``basis``
     - ``"bins"``
     - ``"bins"``: the table holds FSPS's own spectrum of one solar mass
       formed in each of a fixed set of age bins, built exactly like
       Prospector's ``FastStepBasis``; the bins belong to one redshift, which
       must be fixed. ``"ssp"``: the table holds every FSPS single stellar
       population, and any history can be used, including bins that move with
       a free redshift.
   * - ``sfh``
     - ``ContinuityBins`` for ``"bins"``
     - The star formation history: a ``ContinuityBins`` or ``DirichletBins``
       for ``"bins"``, any of the parametric histories (or ``BinnedSFH``) for
       ``"ssp"``.
   * - ``zred``, ``agebins``
     - None
     - For ``"bins"``: the redshift whose Prospector-α bins the table holds,
       or explicit bins.
   * - ``sps_kwargs``
     - Chabrier, MIST
     - FSPS parameters of the table (IMF, ...). Tables are found by these,
       and built if missing (:doc:`/guide/installation/data`). See
       `SSP settings`_.
   * - ``table``
     - None
     - A table name in ``$SPASED_DATA`` or a path, instead of finding it by
       its build parameters; also a table from another library such as BC03
       (`Another library: BC03 with a Chabrier IMF`_).
   * - ``zinterp``
     - ``"reference"``
     - ``"reference"``: FSPS's metallicity interpolation (linear in flux
       between grid points in log Z). ``"mdf"``: a Gaussian metallicity
       distribution of width ``logzsol_sigma``, a different physical model.
   * - ``max_resolution``
     - None
     - Average the tables into bins of at least :math:`\lambda/R`; 500 for
       photometry.
   * - ``t_esc_yr``
     - :math:`10^7`
     - Age that splits the young stars (behind birth-cloud dust) from the old
       ones.
   * - ``expect``
     - None
     - Metadata the table must have, e.g. ``{"imf_type": 1}``.
   * - ``auto_build``
     - True
     - Build a missing table (needs python-fsps).

The emitter produces two channels, ``stellar_young`` and ``stellar_old``,
split at ``t_esc_yr`` so that birth-cloud dust reaches only the young stars.
It provides the quantities other components need: ``sfr_young`` and
``logzsol`` for the nebular emission, ``L_bol_star`` for a torus normalised to
the stars, ``mass_formed`` and ``mass_surviving``.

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
     - inside the FSPS grid (MIST: −2.5 to 0.5); ``TopHat(mini=-1.98, maxi=0.19)`` is the
       Prospector-α range
     - −0.3
     - spatial
   * - ``logzsol_sigma``
     - width of the metallicity distribution (``zinterp="mdf"``), dex
     - 0.2
     - illustrative ``TopHat(mini=0.05, maxi=0.5)``
     - 0.2
     - fixed or shared
   * - ``zred``
     - redshift
     - the table's
     - —
     - the galaxy's redshift
     - shared, fixed

``logmass`` is the mass *formed*; the mass in living stars and remnants today
is lower, and is provided as ``mass_surviving``. Keep the metallicity prior
inside the FSPS grid: outside it, FSPS's interpolation rule extrapolates.

Nebular emission comes from :doc:`/guide/spectral/nebular/index`, with the
tables built for the same FSPS set-up (``resolve_nebular``). For the
continuity bins it reproduces FSPS's nebular emission exactly; for other
histories it assumes a constant SFR within the last 10 Myr and 10–20 Myr.

SSP settings
------------

The stellar populations a fit uses are fixed by the table the emitter reads,
not by its parameters. The table sets the IMF, the isochrones and stellar
spectra, the metallicity and age grids, and the wavelength grid. Two fits
with the same history and parameters but different tables give different
mass-to-light ratios and ages.

The table
~~~~~~~~~

With ``basis="ssp"`` the table (``$SPASED_DATA/fsps_ssp/<name>.npz``, schema
``fsps_ssp_grid``) holds one spectrum per single stellar population:

.. list-table::
   :header-rows: 1
   :widths: 20 25 55

   * - Array
     - Shape
     - Content
   * - ``wave``
     - ``(n_wave,)``
     - rest-frame wavelength, Å
   * - ``logzsol``
     - ``(n_Z,)``
     - metallicity nodes, log10 Z/Z☉ with the library's Z☉
   * - ``logage``
     - ``(n_age,)``
     - SSP ages, log10 yr
   * - ``lnu``
     - ``(n_Z, n_age, n_wave)``
     - L_ν per M☉ formed, L☉/Hz, stars only
   * - ``mass_surviving``
     - ``(n_Z, n_age)``
     - mass in living stars and remnants per M☉ formed
   * - ``lbol``
     - ``(n_Z, n_age)``
     - bolometric luminosity per M☉ formed, L☉
   * - ``log_qh``
     - ``(n_Z, n_age)``
     - log10 H-ionising photons/s per M☉ formed

With ``basis="bins"`` the table (``fsps_bins/<name>.npz``, schema
``fsps_bin_basis``) holds instead FSPS's spectrum of one solar mass formed at
constant SFR in each age bin, split into young and old at ``t_esc_yr``, for
one redshift. FSPS computes these spectra itself (its tabular SFH), so bin
tables exist only for FSPS. With other libraries, use the continuity bins on
the SSP table, :doc:`binned`.

Every table carries its provenance in ``meta``: ``libraries`` (isochrones,
spectra, ...), ``imf_type``, ``zsol`` and, for FSPS, every parameter it was
built with. ``SSPStars(...).describe()`` prints the main ones.

Choosing the table
~~~~~~~~~~~~~~~~~~

.. code-block:: python

   SSPStars(basis="ssp", sfh=DelayedTauSFH())                           # Prospector-α FSPS table
   SSPStars(basis="ssp", sfh=DelayedTauSFH(), sps_kwargs={"imf_type": 2})  # Kroupa
   SSPStars(table="bc03_chab_hr", basis="ssp", sfh=BinnedSFH())         # a named table
   SSPStars(basis="ssp", sfh=DelayedTauSFH(), expect={"imf_type": 1})   # refuse other IMFs

* ``sps_kwargs`` (the default route): the FSPS table built with these
  parameters is looked up in ``$SPASED_DATA/index.json`` and built if
  missing. The default is Prospector-α's, ``{"imf_type": 1}`` (Chabrier) with
  every other FSPS parameter at its default. Any ``fsps.StellarPopulation``
  parameter can be given, and each set of parameters gets its own table.
  Nebular emission, dust, AGN and IGM are always switched off in the table,
  because they are separate components of the model.
* ``table``: a name in ``$SPASED_DATA/fsps_ssp`` (or ``fsps_bins``) or a
  path to a ``.npz``, used as is. This is how a table from another library
  is used.
* ``expect``: metadata the table must have, checked key by key, for example
  ``{"imf_type": 1}`` or ``{"libraries": {"ssp": "BC03"}}``. A mismatch
  raises an error that names the field.

The settings
~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 18 32 50

   * - Setting
     - Set by
     - Effect
   * - IMF
     - ``sps_kwargs={"imf_type": ...}`` (FSPS codes: 0 Salpeter, 1 Chabrier,
       2 Kroupa), or the library's files
     - Mass-to-light ratio at fixed colours: Salpeter masses are ~0.24 dex
       above Chabrier. Build the nebular tables with the same IMF
       (``resolve_nebular(sps_kwargs)``).
   * - Isochrones, stellar spectra
     - fixed when python-fsps is compiled (MIST and its default spectra
       unless you compiled otherwise), or another library's table
     - Colours of a population of given age and metallicity (TP-AGB and
       red-supergiant light above all), hence the ages and mass-to-light
       ratios a fit infers. Recorded in ``meta["libraries"]``.
   * - Metallicity grid
     - the library's nodes; ``logzsol`` is relative to the library's Z☉
       (MIST 0.0142, Padova 0.019, BC03 0.02; ``meta["zsol"]``)
     - ``zinterp="reference"`` interpolates linearly in flux between the two
       nodes around ``logzsol`` and extrapolates linearly outside the grid,
       so keep the ``logzsol`` prior inside the nodes. The same ``logzsol``
       is a different absolute Z in two libraries with different Z☉.
   * - Age grid
     - the library's SSP ages
     - A history is integrated on a fine grid of ``n_t`` lookback times (up
       to the age of the universe at ``zred``). Each time is shared between
       the two neighbouring SSPs, linearly in log age, and clamped to the
       youngest and oldest SSP.
   * - Wavelength grid
     - the table's ``wave``
     - Becomes the model's wavelength grid, so ``SSPStars`` comes first in
       the ``ModelComponents``, and the grid must cover every band at the
       fitted redshift, including far-IR bands when dust emission is fitted.
       ``max_resolution`` (e.g. 500 for photometry) averages it into bins of
       at least :math:`\lambda/R`, which makes the model much faster.
   * - Young/old split
     - ``t_esc_yr``
     - ``"ssp"``: SSPs younger than ``t_esc_yr`` form ``stellar_young``, the
       channel birth-cloud dust acts on. ``"bins"``: must equal the table's
       split.
   * - Surviving mass
     - the table's ``mass_surviving``
     - The quantity ``mass_surviving`` (living stars and remnants, as FSPS's
       ``stellar_mass``), the mass to compare with a simulation's current
       stellar mass. ``logmass`` is always the mass formed.

Another library: BC03 with a Chabrier IMF
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:py:func:`~spased.spectral.builders.ssp_grid.save_ssp_grid` writes an SSP
table from arrays read from any library. It drops age-0 SSPs, converts
L_λ to L_ν, computes ``lbol`` and ``log_qh`` from the spectra, and records the
provenance. It reads no library files itself: read them with the tool of
your choice.

For Bruzual & Charlot (2003) with a Chabrier IMF:

* **Spectra:** the ``*_chab_ssp.ised`` files, one per metallicity, from
  ``m22`` to ``m72`` (Z = 0.0001, 0.0004, 0.004, 0.008, 0.02, 0.05). The
  ``hr`` files have about 6900 wavelengths and the ``lr`` files 1221. Units
  are L_λ in L☉/Å per M☉ formed.
* **Masses:** the matching ``.4color`` files give the mass in living stars
  and in remnants per M☉ formed. Their sum is ``mass_surviving``. Check the
  column order in the file header, and match rows to the spectra by age.
  The age-0 spectrum is dropped, so its mass can be any placeholder.
* **Z☉ = 0.02.**

.. code-block:: python

   import numpy as np
   from spased.spectral import SSPStars, BinnedSFH
   from spased.spectral.builders.ssp_grid import save_ssp_grid

   Z = [0.0001, 0.0004, 0.004, 0.008, 0.02, 0.05]          # m22 ... m72
   # from your reader, one file per Z, stacked on the first axis:
   #   wave (n_wave,) [AA]; ages_yr (n_age,) [yr]
   #   llam (n_Z, n_age, n_wave) [Lsun/AA per Msun formed]
   #   m_liv, m_rem (n_Z, n_age) [Msun per Msun formed]
   save_ssp_grid("bc03_chab_hr", wave, Z, ages_yr, llam, m_liv + m_rem,
                 zsol=0.02, imf_type=1,
                 libraries={"ssp": "BC03", "isochrones": "Padova1994",
                            "spectra": "STELIB/BaSeL"})

   stars = SSPStars(table="bc03_chab_hr", basis="ssp", sfh=BinnedSFH(),
                    max_resolution=500,
                    expect={"libraries": {"ssp": "BC03"}, "imf_type": 1})

Things to keep in mind:

* Only ``basis="ssp"`` is available. The continuity history works on it
  through :doc:`binned`, and the parametric histories work unchanged.
* The ``logzsol`` prior should stay inside the BC03 nodes, −2.3 to +0.4.
* The nebular tables are FSPS's (MIST, Z☉ = 0.0142). Tied to the stars'
  ``logzsol``, the gas then has an absolute metallicity about 0.15 dex below
  the stars'. Use them with the same IMF.
* BC03 stops at 160 µm rest-frame. That grid has no room for dust emission
  in bands beyond 160 µm × (1 + z).
* To test a fit against a mock made with BC03 (for example SKIRT images of
  a simulation), use the files the mock used: same release, resolution and
  IMF. SKIRT often models stars younger than 10 Myr with MAPPINGS instead
  of BC03, and no stellar table reproduces that part.

Presets
-------

:py:func:`~spased.spectral.presets.prospector_alpha` returns the whole
Prospector-α model on this emitter (:doc:`/guide/spectral/presets`).

How the tables are built and the sums are computed:
:doc:`/technical/model/stellar_emulator` (populations and SFH) and
:doc:`/technical/model/emission` (the data tables).
