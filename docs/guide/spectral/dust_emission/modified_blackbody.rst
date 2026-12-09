Modified blackbody
==================

Dust at a single temperature with a power-law emissivity.

Create
------

.. code-block:: python

   ModifiedBlackbody(lambda0=None, energy="L_absorbed", self_absorption=False,
                     lam_min=1e4, channel="dust_mbb", name="dust_mbb")

.. list-table::
   :header-rows: 1
   :widths: 20 22 58

   * - Argument
     - Default
     - Meaning
   * - ``lambda0``
     - None
     - None: optically thin; otherwise the wavelength (µm) at which the dust
       becomes optically thick
   * - ``energy``
     - ``"L_absorbed"``
     - which absorbed luminosity is re-emitted (:doc:`index`)
   * - ``self_absorption``
     - False
     - re-absorption by the diffuse screen
   * - ``lam_min``
     - :math:`10^4` Å
     - the spectrum is computed only redward of this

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
   * - ``dust_temp``
     - dust temperature, K
     - 35
     - illustrative ``TopHat(mini=15, maxi=80)``
     - 35
     - shared
   * - ``dust_beta``
     - emissivity index :math:`\beta`
     - 1.6
     - illustrative ``TopHat(mini=1, maxi=2.5)``
     - 1.6
     - shared or fixed

Physics
-------

Optically thin, :math:`S_\nu \propto \nu^{\beta} B_\nu(T)`; with ``lambda0``,
:math:`S_\nu \propto [1 - e^{-(\lambda_0/\lambda)^{\beta}}]\,B_\nu(T)`. A
single temperature describes the far-infrared peak of cold dust but not the
mid-infrared, which needs hotter dust or PAHs; combine several copies at
different temperatures (with ``rename_params``) or use :doc:`casey12`.

Temperature and :math:`\beta` are degenerate when only a few far-infrared
bands sample the peak.
