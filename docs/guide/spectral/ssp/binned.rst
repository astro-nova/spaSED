Continuity or Dirichlet SFH in any bins
=======================================

The :doc:`continuity` and :doc:`dirichlet` histories on the SSP table instead
of a bin table, so that the bins can be anything: fixed edges of your choice,
the Prospector-α bins of a *free* redshift, or edges that depend on
parameters. No table per set of bins is needed.

Create
------

.. code-block:: python

   SSPStars(basis="ssp", sfh=BinnedSFH("zred", nbins=7))                 # bins follow a free zred
   SSPStars(basis="ssp", sfh=BinnedSFH(my_agebins))                      # continuity in fixed bins
   SSPStars(basis="ssp", sfh=BinnedSFH(my_agebins, bins=DirichletBins(5)))

.. list-table::
   :header-rows: 1
   :widths: 18 22 60

   * - Argument
     - Default
     - Meaning
   * - ``agebins``
     - ``"zred"``
     - ``"zred"``: the Prospector-α bins at the scene's ``zred``. An array of
       shape ``(nbins, 2)``: fixed lower and upper edges in log10 years of
       lookback time, youngest first (a lower edge of 0 means the present). A
       callable ``f(p, xp)`` returning such an array, for edges driven by
       parameters.
   * - ``bins``
     - ``ContinuityBins(nbins)``
     - How the mass is shared between the bins: ``ContinuityBins`` or
       ``DirichletBins``. Its parameters become the history's.
   * - ``nbins``
     - 7
     - Number of bins when ``bins`` is not given.
   * - ``first_bins``
     - 0–30 and 30–100 Myr
     - The fixed young bins of the ``"zred"`` scheme.

Parameters
----------

Those of ``bins``: ``logsfr_ratios`` (:doc:`continuity`) or ``z_fraction``
(:doc:`dirichlet`), with the same suggested priors. With
``agebins="zred"`` the redshift can be a free shared parameter.

Physics
-------

As in :doc:`continuity` and :doc:`dirichlet`. The mass of each bin is spread
over the FSPS single stellar populations by exact integration of each SSP's
share across the bin (linear in log age, FSPS's rule for tabular histories),
so the bin edges are exact and the spectrum is differentiable with respect to
them. This follows FSPS's interpolation rule but not its exact quadrature, so
it agrees with the bin table to high accuracy rather than bit for bit.
