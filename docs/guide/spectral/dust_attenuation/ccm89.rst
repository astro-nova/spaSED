Cardelli et al. (1989)
=================================

The Milky Way extinction curve as a function of :math:`R_V`, with the
`O'Donnell (1994)`_ optical update and a variable bump, exactly as FSPS
``dust_type=1``.

Create
------

.. code-block:: python

   DustAttenuation("ccm89")

Curve shape
-----------

The :doc:`screens` set the optical depth and which light crosses it.
These parameters change the wavelength dependence of the diffuse screen.

.. list-table::
   :header-rows: 1
   :widths: 12 22 7 19 9 14 17

   * - Parameter
     - Meaning
     - Default
     - Suggested prior
     - Suggested start
     - Usually
     - foreground screen
   * - ``dust_R_V``
     - :math:`R_V = A_V/E(B-V)` (FSPS ``mwr``)
     - 3.1
     - illustrative ``TopHat(mini=2, maxi=6)``
     - 3.1
     - fixed
     - 3.1 (Milky Way)
   * - ``dust_bump``
     - strength of the 2175 Å bump term (FSPS ``uvb``)
     - 1
     - illustrative ``TopHat(mini=0, maxi=2)``
     - 1
     - fixed or shared
     - 1 (Milky Way)

Physics
-------

`Cardelli et al. (1989)`_ showed that Milky Way extinction curves form a
one-parameter family in :math:`R_V`. This is an *extinction* curve, for a
screen of dust in front of a source; galaxy-integrated attenuation is usually
greyer. ``dust_bump = 0`` removes only the extra bump term that FSPS scales,
not the whole near-UV curve. The curve is renormalised so that
:math:`\tau(5500\,\text{Å})` equals ``dust2`` exactly; it is flat below 833 Å
and zero beyond 10 µm, as in FSPS.

Original set-up and screens
---------------------------

This is an *extinction* curve, measured towards individual stars in the
Milky Way: a screen of dust in front of a point source, with the light
scattered out of the beam counted as lost. It suits dust in front of the
light, rather than mixed with it. Bagpipes offers it as ``"Cardelli"``
(:doc:`other_conventions`).

By default spaSED uses it as the diffuse screen, with the birth-cloud
screen in front of young stars (:doc:`index`); this is FSPS ``dust_type=1``. For a pure foreground
screen in front of all the light:

.. code-block:: python

   DustAttenuation("ccm89")
   # in scene_configs: "dust_ratio": {"init": 0.0}   (fixed: no birth-cloud screen)

References: `Cardelli et al. (1989)`_; `O'Donnell (1994)`_.
