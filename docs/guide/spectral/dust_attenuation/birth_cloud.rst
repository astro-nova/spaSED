Birth-cloud screen
==================

An extra screen in front of stars younger than 10 Myr and their nebular
emission, which are still inside their natal molecular clouds.

Create
------

.. code-block:: python

   DustAttenuation("kc13")                  # birth="ratio": dust1 = dust_ratio * dust2
   DustAttenuation("kc13", birth="dust1")   # a free dust1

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
   * - ``dust_ratio``
     - :math:`\tau_{\rm birth}/\tau_{\rm diffuse}` (``birth="ratio"``)
     - 1
     - ``ClippedNormal(mean=1, sigma=0.3, mini=0, maxi=2)`` (Prospector-α)
     - 1
     - fixed at 1, or shared
   * - ``dust1``
     - :math:`\tau_V` of the birth cloud (``birth="dust1"``)
     - 0
     - ``T(0, 4)``
     - 0.3
     - spatial, or fixed at 0
   * - ``dust1_index``
     - power-law index of the birth-cloud screen
     - −1
     - —
     - −1
     - fixed

Physics
-------

In the Charlot & Fall (2000) picture, young stars are attenuated both by the
birth clouds they formed in and by the diffuse interstellar medium, while
older stars, having left their clouds, see only the diffuse dust. Young
stars therefore look dustier than old ones, which is what makes the emission
lines (from gas around young stars) more attenuated than the stellar
continuum. The birth-cloud screen is a power law
:math:`(\lambda/5500\,\text{Å})^{-1}` by default, whatever the diffuse
curve. With ``birth="ratio"``, the screen vanishes when ``dust2 = 0``.

The 10 Myr split is the FSPS ``dust_tesc``; with
:doc:`/guide/spectral/ssp/index` it is ``t_esc_yr``.

Reference: Charlot & Fall (2000, ApJ 539, 718).
