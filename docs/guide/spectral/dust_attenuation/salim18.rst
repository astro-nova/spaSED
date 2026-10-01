Salim et al. (2018)
===================

The Calzetti curve tilted by a power law, with a 2175 Å bump whose strength
is free, unlike in :doc:`kc13`.

Create
------

.. code-block:: python

   DustAttenuation("salim18")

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
   * - ``dust2``
     - :math:`\tau_V` of the diffuse screen
     - 0
     - ``T(0, 4)``
     - 0.3
     - spatial
   * - ``dust_index``
     - power-law tilt :math:`\delta`
     - 0
     - ``T(-1, 0.4)``
     - −0.3
     - shared
   * - ``dust_bump``
     - bump amplitude :math:`B`
     - 0
     - illustrative ``T(0, 4)``
     - 1
     - shared, or fixed

Physics
-------

.. math::

   k(\lambda) = \left[k_{\rm Cal}(\lambda) + \frac{B\,D(\lambda)}{4.05}\right]
       \left(\frac{\lambda}{5500\,\text{Å}}\right)^{\delta} ,

with a Drude bump :math:`D` at 2175 Å of width 350 Å. At
:math:`\delta = B = 0` it is exactly the Calzetti curve, and at
:math:`B = 0.85 - 1.9\,\delta` the Kriek & Conroy curve. Salim et al. (2018)
fitted this form to GALEX–SDSS–WISE galaxies and found a range of slopes and
bump strengths; the bump is only constrained by bands that sample rest-frame
~2000–2500 Å.

Reference: Salim, Boquien & Lee (2018, ApJ 859, 11).
