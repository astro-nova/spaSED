The stellar population
======================

The stellar spectrum of each pixel comes from
:py:class:`~spased.spectral.SSPStars`, which sums precomputed FSPS spectra:
either the per-bin FSPS spectra of fixed age bins (``basis="bins"``, which
for the Prospector-α bins reproduce Prospector's ``FastStepBasis`` exactly,
including FSPS's metallicity interpolation) or every FSPS single stellar
population with any star formation history (``basis="ssp"``). The tables
are built once from python-fsps (:doc:`/guide/spectral/ssp/index`); how they
are built and stored is in :doc:`emission`.

How a population of stars makes a spectrum
------------------------------------------

A simple stellar population (SSP) represents stars born together with one
metallicity and an initial mass function (IMF). The IMF sets how many stars
form at each mass; evolutionary tracks determine which stages those stars
occupy at a given age; stellar spectral libraries supply their light.
Integrating SSPs over the star formation history gives

.. math::

   L_\nu^*(\lambda) = \int_0^{t_{\rm age}}
       \mathrm{SFR}(t)\,\ell_\nu^{\rm SSP}(\lambda,t,Z_*)\,dt,

where :math:`t` is lookback time and :math:`\ell_\nu^{\rm SSP}` is luminosity
per unit mass formed. FSPS carries out this population synthesis
`Conroy et al. (2009)`_ `Conroy & Gunn (2010)`_. Hot, short-lived stars strongly affect UV light;
longer-lived populations contribute more of the accumulated mass and red
light. Metallicity affects stellar temperatures and spectral absorption,
so mass, age and metallicity cannot be read from a single color.

The IMF, the isochrones and the spectral library are fixed when the tables
are built (``sps_kwargs``); changing them means building new tables, not
changing a prior.

.. figure:: /_static/figures/stellar_sfh.svg
   :alt: Two seven-bin histories with the same formed mass but different recent SFR, plus the separate age windows used for birth-cloud dust and nebular emission.
   :width: 100%

   Stellar mass weights all ages, but different wavelengths weight them
   differently. The age windows at right explain why splitting young light
   for attenuation does not introduce finer fitted SFH time resolution.

The continuity star formation history
-------------------------------------

The non-parametric continuity model of Leja et al. (2019) divides lookback
time into bins; in the Prospector-α set-up there are seven: 0–30 Myr,
30–100 Myr, four bins spaced evenly in :math:`\log t` from 100 Myr to
:math:`0.85\,t_{\rm univ}(z)`, and a last bin from there to
:math:`t_{\rm univ}(z)`, where :math:`t_{\rm univ}` is the age of the universe
at the galaxy's redshift (``zred_to_agebins``). The parameters
``logsfr_ratios`` are :math:`r_j = \log_{10}(\mathrm{SFR}_j/\mathrm{SFR}_{j+1})`,
youngest first. With :math:`c_i = \sum_{j<i} r_j` (so :math:`c_0 = 0`) and bin
durations :math:`\Delta t_i`, the SFR in bin :math:`i` of a pixel with total
formed mass :math:`M` is

.. math::

   \mathrm{SFR}_i = \frac{M\,10^{-c_i}}{\sum_k \Delta t_k\,10^{-c_k}} ,

which is evaluated in logarithmic form with a log-sum-exp, vectorised over
pixels, and with the ratios clipped to ±10 (``continuity_ln_sfrs``). The age
of the universe is :py:func:`~spased.utils.cosmology.age_of_universe_yr`,

.. math::

   t_{\rm univ}(z) = \frac{1}{H_0}\int_0^{1/(1+z)}
   \frac{da}{\sqrt{\Omega_m a^{-1} + \Omega_r a^{-2} + \Omega_\Lambda a^2}} ,

for spaSED's cosmology, astropy's WMAP9 (flat, with radiation
:math:`\Omega_r` from photons and massless neutrinos), integrated by Simpson's
rule in :math:`\sqrt{a}` and equal to astropy's age to :math:`10^{-8}`; it is
written for numpy or JAX so that a free redshift moves the bins
differentiably.

The young-age windows
---------------------

The quantity passed to the nebular modules is ``sfr_young``, the mean SFR in
the two windows :math:`[0, 10)` and :math:`[10, 20)` Myr, obtained from the
star formation history by its overlap with each window. The windows follow
FSPS, which attaches nebular emission to populations younger than 20 Myr and
applies birth-cloud dust to those younger than 10 Myr (``dust_tesc`` = 7 in
log years). Any other SFH parameterisation can drive the nebular modules as
long as it provides this quantity.
