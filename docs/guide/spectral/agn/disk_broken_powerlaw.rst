Accretion disk: broken power law
================================

A disk continuum with separate slopes blueward and redward of a break.

Create
------

.. code-block:: python

   AGNDisk(template="broken_powerlaw", break_wave=5000.0)

``break_wave`` (Å) is the break; the other arguments are those of
:doc:`disk_temple21`.

Parameters
----------

The amplitude of :doc:`disk_temple21`, and:

.. list-table::
   :header-rows: 1
   :widths: 15 25 10 20 15 15

   * - Parameter
     - Meaning
     - Default
     - Suggested prior
     - Suggested start
     - Usually
   * - ``agn_alpha_lam_blue``
     - :math:`L_\lambda` slope blueward of the break
     - −1.5
     - illustrative ``TopHat(mini=-3, maxi=0)``
     - −1.5
     - fixed, or shared
   * - ``agn_alpha_lam_red``
     - :math:`L_\lambda` slope redward of the break
     - −1.5
     - illustrative ``TopHat(mini=-3, maxi=0)``
     - −1.5
     - fixed, or shared

Physics
-------

:math:`L_\lambda \propto \lambda^{\alpha_{\rm blue}}` blueward of ``break_wave``
and :math:`\lambda^{\alpha_{\rm red}}` redward of it, joined continuously and
normalised at 5500 Å. Note the change of convention from
:doc:`disk_powerlaw`: these are slopes in :math:`L_\lambda`, not
:math:`L_\nu`. Equal slopes give a single power law. Free them, as shared
parameters, only with rest-frame UV and optical coverage of the nucleus.
