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
     - FSPS parameters of the table (IMF, isochrones, ...). Tables are found
       by these, and built if missing (:doc:`/guide/installation/data`).
   * - ``table``
     - None
     - A table name in ``$SPASED_DATA`` or a path, instead of finding it by
       its build parameters.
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

Presets
-------

:py:func:`~spased.spectral.presets.prospector_alpha` returns the whole
Prospector-α model on this emitter (:doc:`/guide/spectral/presets`).

How the tables are built and the sums are computed:
:doc:`/technical/model/stellar_emulator` (populations and SFH) and
:doc:`/technical/model/emission` (the data tables).
