Star formation history: ContinuitySFH
======================================

:py:class:`~prospect.spectral.ContinuitySFH` is a derived-quantity provider,
not an emitter. It converts formed mass and adjacent SFR ratios into
piecewise-constant star formation, supplying ``mass_formed`` and
``sfr_young`` to other components. The stock stellar emulator already does
this internally; use this provider for custom assemblies or an explicit
alternative quantity link.

What a binned history measures
-------------------------------

A galaxy spectrum is a sum of populations born at different times.
Young, bright stars can hide a much larger old mass, so broadband light
does not independently measure the SFR at every age. A binned history asks
for an average in each interval rather than the exact sequence of bursts.
The continuity approach places priors on differences in adjacent log SFRs,
allowing flexible histories while expressing how abrupt a change is expected
to be [Leja2019]_. This helper performs the conversion; it does **not**
automatically apply that prior.

.. figure:: /_static/figures/stellar_sfh.svg
   :alt: Raising the youngest SFR ratio redistributes a fixed formed mass toward recent ages; the 10 and 20 Myr emission cuts sit inside the first 30 Myr SFH bin.
   :width: 100%

   Computed with the library's age-bin and SFR helpers. Increasing the
   first ratio from 0 to 0.6 makes the first-bin SFR about four times the
   second-bin SFR. All bins are renormalized to keep total formed mass fixed.
   The left panel begins at 1 Myr for logarithmic display; the first bin
   extends to the present.

Constructor settings
--------------------

.. code-block:: python

   ContinuitySFH(nbins=7, agebins="zred", name="continuity_sfh")

``nbins``
   Number of bins; declares ``nbins - 1`` SFR ratios. Default 7 matches the
   stock network. Changing this provider does not change the number of
   network inputs or retrain the network.
``agebins``
   ``"zred"`` (default) uses Prospector-α bins determined by cosmic age.
   Alternatively supply a ``(nbins, 2)`` array of lower/upper log10-year
   edges, in increasing lookback time, with positive durations. A lower
   edge of 0 represents the youngest edge for the window-overlap helper.
   Fixed bins must be chosen consistently with the age of the source.
``name``
   Default ``"continuity_sfh"``; selects the quantity-provider name for ties.

Parameters and meaning
----------------------

``logmass`` is required and is log10 *total mass formed*, in Msun per model
pixel. It is a scale factor with no training limit in this helper. Initialize
it from imaging (:doc:`initialization`); do not treat it as surviving mass.

``logsfr_ratios`` defaults to zero for each ratio and is
:math:`r_j=\log_{10}(\mathrm{SFR}_j/\mathrm{SFR}_{j+1})`, youngest first.
All zeros gives constant SFR, not equal mass per bin. Positive ratios give
more star formation in the younger of two adjacent bins. The helper clips
ratios at ±10 for numerical stability; the stock emulator domain is
narrower, ±5. Use priors appropriate to the stellar provider, such as the
choices in :doc:`/tutorial/parameter_reference`, rather than the numerical
clip as a physical bound.

``zred`` is shared and defaults to 0. In ``agebins="zred"`` it sets cosmic
age; for a fixed array the bin edges no longer depend on it. A valid
redshift and age range must still be supplied to the rest of the model.

The SFR normalization obeys

.. math::

   \mathrm{SFR}_i = \frac{10^{\mathrm{logmass}}\,10^{-\sum_{j<i}r_j}}
       {\sum_k \Delta t_k\,10^{-\sum_{j<k}r_j}}.

``sfr_young`` averages this history over 0–10 and 10–20 Myr by fractional bin
overlap, in Msun/yr, with shape ``(n_pix, 2)``. The seven stock bins put both
windows in the same first bin, so their SFRs agree. A custom SFH must provide
the same units and shape if used instead. This provider does not supply
``logzsol``; young and nebular emitters also need a metallicity provider.

If two components provide the same quantity, select the intended one with
``ties`` rather than relying on their list order (:doc:`spectral_model`).
Results and aperture SFRs should be derived for each posterior draw before
summarizing (:doc:`/tutorial/results`).

Other star formation histories
-------------------------------

``ContinuitySFH`` serves the emulator, whose continuity history is fixed by
its training. The table-based stellar source
:py:class:`~prospect.spectral.SSPStars` instead takes its history as an
argument and computes ``sfr_young`` and ``mass_formed`` itself, so it needs no
separate provider. Its histories are ``ContinuityBins`` (the same
``logsfr_ratios`` as here), ``DirichletBins``, ``BinnedSFH`` for either on
arbitrary or redshift-dependent bins, and parametric forms (exponential,
delayed-τ, constant, burst, double power law, log-normal). They are listed
with their parameters in :doc:`/tutorial/spectral_models`.
