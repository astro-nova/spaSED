Accretion disk: power law
=========================

A disk continuum :math:`L_\nu \propto \nu^{\alpha_\nu}`, normalised at 5500 Å.

Create
------

.. code-block:: python

   AGNDisk(template="powerlaw")
   AGNDisk(normalization="galaxy_5500", template="powerlaw")

The other arguments are those of :doc:`disk_temple21`.

Parameters
----------

The amplitude of :doc:`disk_temple21` (``log_lagn_5500``, ``fagn_bbb`` or
``log_fagn_bbb``), and:

.. list-table::
   :header-rows: 1
   :widths: 15 25 10 20 15 15

   * - Parameter
     - Meaning
     - Default
     - Suggested prior
     - Suggested start
     - Usually
   * - ``agn_alpha_nu``
     - frequency slope :math:`\alpha_\nu`
     - −0.44
     - illustrative ``TopHat(mini=-1.5, maxi=0.5)``
     - −0.44
     - fixed, or shared

Physics
-------

.. math::

   L_\nu(\lambda) = L_\nu(5500\,\text{Å})
       \left(\frac{\lambda}{5500\,\text{Å}}\right)^{-\alpha_\nu} .

``agn_alpha_nu`` is the slope in *frequency*; the default −0.44 is the
optical slope of the `Vanden Berk et al. (2001)`_ quasar composite. The power law
extends over the whole model grid with no UV or IR cutoff, so its bolometric
integral, and any absorbed energy assigned to dust emission, depend on the
grid. An ideal thin disk approaches :math:`\alpha_\nu = 1/3` over a limited
range; this is an empirical slope, not a measurement of the disk's
temperature profile.

Reference: `Vanden Berk et al. (2001)`_.
