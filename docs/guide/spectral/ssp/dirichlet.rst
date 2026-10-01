Dirichlet SFH
=============

A non-parametric history in fixed age bins, in which the fractions of star
formation in the bins follow a Dirichlet prior (`Leja et al. 2017 <Leja et al. (2017)_>`_).

Create
------

.. code-block:: python

   SSPStars(basis="bins", zred=1.2, sfh=DirichletBins(7))

``DirichletBins(nbins=7)`` takes the number of bins, which must match the
table. The bins are those of :doc:`continuity`; for other bins use
:doc:`binned`.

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
   * - ``z_fraction``
     - ``nbins - 1`` latent variables in (0, 1)
     - 0.5
     - ``Beta(alpha=[6, 5, 4, 3, 2, 1], beta=1, mini=0, maxi=1)`` for a flat
       Dirichlet over 7 bins
     - 0.5
     - spatial

Physics
-------

The fractions are built by stick-breaking, with Prospector's
``zfrac_to_masses`` transform: :math:`1 - z_1` is the share of the first bin,
:math:`z_1 (1 - z_2)` that of the second, and so on, and the last bin gets
:math:`\prod_j z_j`. A Dirichlet distribution with concentration
:math:`\alpha_D` on these shares corresponds to independent Beta priors,
:math:`z_i \sim \mathrm{Beta}(\alpha_D (N - i), \alpha_D)`, which for
:math:`\alpha_D = 1` and seven bins gives the prior above. Smaller
:math:`\alpha_D` favours histories dominated by a few bins; larger values
favour a constant SFR.

Compared with the :doc:`continuity` parameterisation, the Dirichlet prior
does not prefer smooth histories: neighbouring bins are independent apart from
the normalisation.

Reference: `Leja et al. (2017)`_.

.. note::

   Figure to add: draws of the SFH from the Dirichlet prior for
   :math:`\alpha_D` = 0.3, 1 and 3.
