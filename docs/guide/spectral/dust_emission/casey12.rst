Casey (2012)
============

A modified blackbody for the far-infrared joined to a power law for the
mid-infrared.

Create
------

.. code-block:: python

   Casey12(lambda0=200.0, energy="L_absorbed", self_absorption=False,
           lam_min=1e4, channel="dust_casey", name="dust_casey")

The arguments are those of :doc:`modified_blackbody`; ``lambda0`` (µm), where
the dust becomes optically thick, defaults to 200.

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
     - temperature of the far-infrared component, K
     - 35
     - illustrative ``TopHat(mini=15, maxi=80)``
     - 35
     - shared
   * - ``dust_beta``
     - emissivity index
     - 1.6
     - illustrative ``TopHat(mini=1, maxi=2.5)``
     - 1.6
     - shared or fixed
   * - ``alpha_mir``
     - mid-infrared power-law slope
     - 2.0
     - illustrative ``TopHat(mini=1, maxi=4)``
     - 2.0
     - shared or fixed

Physics
-------

`Casey (2012)`_ joins a modified blackbody to a mid-infrared power law
:math:`S_\nu \propto \lambda^{\alpha}` at the wavelength where the slope of the
blackbody equals :math:`\alpha`, which represents the warm dust that a single
temperature misses. It has few parameters and a smooth shape, but no PAH
features, so it describes bands near 8 µm poorly; use :doc:`dl07` there.

Reference: `Casey (2012)`_.
