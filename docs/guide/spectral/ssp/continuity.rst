Continuity SFH
==============

A non-parametric history: a constant star formation rate in each of a fixed
set of age bins, parameterised by the ratios of the SFRs of adjacent bins
(`Leja et al. 2019 <Leja et al. (2019)_>`_). The Prospector-α model.

Create
------

.. code-block:: python

   SSPStars(basis="bins", zred=1.2)                          # the 7 Prospector-α bins at z = 1.2
   SSPStars(basis="bins", zred=1.2, sfh=ContinuityBins(7))   # the same, explicitly

``ContinuityBins(nbins=7)`` takes the number of bins, which must match the
table. The bins at a given redshift are fixed: 0–30 Myr, 30–100 Myr, four bins
spaced logarithmically from 100 Myr to 0.85 of the age of the universe at
``zred``, and a last bin up to the age of the universe. The bin table is found
in ``$SPASED_DATA`` by redshift, or built
(``build_spased_data.py bins --zred 1.2``). For bins that follow a free
redshift, or other bins, use :doc:`binned`.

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
   * - ``logsfr_ratios``
     - ``nbins - 1`` values, :math:`\log_{10}(\mathrm{SFR}_j/\mathrm{SFR}_{j+1})`,
       youngest first
     - 0 (constant SFR)
     - ``TopHat(mini=-5, maxi=5)``, or ``ClippedNormal(mean=0, sigma=0.3, mini=-5, maxi=5)``
       to prefer smooth histories
     - 0
     - spatial, with a continuity prior

Keep this prior bounded. Prospector-α's own ``StudentT(0, 0.3, df=2)`` is
unbounded, which lets the sampler wander into histories with negligible mass
in some bins where the ratios no longer change the spectrum.

Physics
-------

A galaxy spectrum is a sum of populations born at different times. Young,
bright stars can hide a much larger old mass, so broadband light does not
measure the SFR at every age independently. A binned history asks for an
average in each interval rather than the exact sequence of bursts. The
continuity parameterisation places the prior on differences of adjacent log
SFRs, which allows flexible histories while expressing how abrupt a change is
expected to be. The SFR in bin :math:`i` follows from the mass and the ratios
:math:`r_j`:

.. math::

   \mathrm{SFR}_i = \frac{10^{\mathrm{logmass}}\,10^{-\sum_{j<i}r_j}}
       {\sum_k \Delta t_k\,10^{-\sum_{j<k}r_j}} .

All ratios zero is a constant SFR, not equal mass per bin; positive ratios
mean more recent star formation. With the bin basis, the spectrum is FSPS's
own spectrum of each bin summed with these masses, which reproduces
Prospector's ``FastStepBasis`` exactly. The SFR of the last 10 and 20 Myr,
which sets the nebular emission, is the SFR of the first bin.

References: `Leja et al. (2019)`_; `Leja et al. (2017)`_.

.. figure:: /_static/figures/stellar_sfh.svg
   :alt: Raising the youngest SFR ratio redistributes a fixed formed mass toward recent ages.
   :width: 100%

   Increasing the first ratio from 0 to 0.6 makes the first-bin SFR about four
   times the second-bin SFR; all bins are renormalised to keep the formed mass
   fixed.

Results in terms of SFRs and ages: :doc:`/guide/results/derived`.
