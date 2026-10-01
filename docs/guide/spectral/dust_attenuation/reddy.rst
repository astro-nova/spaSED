Reddy et al. (2015)
===================

The attenuation curve of star-forming galaxies at :math:`z \sim 2`, with a
fixed shape (FSPS ``dust_type=6``).

Create
------

.. code-block:: python

   DustAttenuation("reddy")

Parameters
----------

The curve's own parameters come first, then the parameters of the birth-cloud and
AGN screens, which every ``DustAttenuation`` has (:doc:`index`). The last
column gives the values that reproduce the set-up the curve was designed for
(below).

.. list-table::
   :header-rows: 1
   :widths: 12 22 7 19 9 14 17

   * - Parameter
     - Meaning
     - Default
     - Suggested prior
     - Suggested start
     - Usually
     - Reddy et al. (2015)
   * - ``dust2``
     - :math:`\tau_V` of the diffuse screen
     - 0
     - ``TopHat(mini=0, maxi=4)``
     - 0.3
     - spatial
     - free
   * - ``dust_ratio``
     - birth-cloud :math:`\tau_V` / ``dust2`` (:doc:`birth_cloud`)
     - 1
     - ``ClippedNormal(mean=1, sigma=0.3, mini=0, maxi=2)`` (Prospector-α)
     - 1
     - fixed, or shared
     - **0** (one screen)
   * - ``dust1_index``
     - power-law index of the birth-cloud screen
     - −1
     - —
     - −1
     - fixed
     - —
   * - ``dust4``
     - :math:`\tau_V` of the AGN screen (:doc:`agn_screen`); acts only on AGN components
     - 0
     - illustrative ``TopHat(mini=0, maxi=4)``
     - 0.5
     - fixed at 0 without an AGN
     - 0
   * - ``dust4_index``
     - power-law index of the AGN screen
     - −0.8
     - —
     - −0.8
     - fixed
     - —

This curve has a fixed shape and **no** ``dust_index``; passing one to
``scene_configs`` raises an error (``Not parameters of this model``). Use
:doc:`salim18` or :doc:`power_law` for a free slope.

Physics
-------

`Reddy et al. (2015)`_ measured the curve of MOSDEF galaxies at
:math:`1.4 < z < 2.6` from their UV-to-optical SEDs and Balmer decrements.
It is similar in shape to the Calzetti curve in the UV but lower in the
optical, with :math:`R_V = 2.51`. The shape is fixed.

Original set-up and screens
---------------------------

Reddy et al. measured the curve for the *stellar continuum* of the
integrated light, one screen in front of all the stars. From the Balmer
decrements of the same galaxies they found the nebular lines more attenuated
than the continuum, by an amount that grows with the star formation rate.

By default spaSED adds the birth-cloud screen (:doc:`index`). For the
single screen of the original:

.. code-block:: python

   DustAttenuation("reddy")
   # in scene_configs: "dust_ratio": {"init": 0.0}   (fixed: no birth-cloud screen)

The birth-cloud screen, or :doc:`line_tau_scale`, then gives the extra
attenuation of the lines.

Reference: `Reddy et al. (2015)`_.
