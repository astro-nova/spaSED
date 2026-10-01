Cardelli, Clayton & Mathis (1989)
=================================

The Milky Way extinction curve as a function of :math:`R_V`, with the
O'Donnell (1994) optical update and a variable bump, exactly as FSPS
``dust_type=1``.

Create
------

.. code-block:: python

   DustAttenuation("ccm89")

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
   * - ``dust_R_V``
     - :math:`R_V = A_V/E(B-V)` (FSPS ``mwr``)
     - 3.1
     - illustrative ``T(2, 6)``
     - 3.1
     - fixed
   * - ``dust_bump``
     - strength of the 2175 Å bump term (FSPS ``uvb``)
     - 1
     - illustrative ``T(0, 2)``
     - 1
     - fixed or shared

Physics
-------

Cardelli et al. (1989) showed that Milky Way extinction curves form a
one-parameter family in :math:`R_V`. This is an *extinction* curve, for a
screen of dust in front of a source; galaxy-integrated attenuation is usually
greyer. ``dust_bump = 0`` removes only the extra bump term that FSPS scales,
not the whole near-UV curve. The curve is renormalised so that
:math:`\tau(5500\,\text{Å})` equals ``dust2`` exactly; it is flat below 833 Å
and zero beyond 10 µm, as in FSPS.

References: Cardelli, Clayton & Mathis (1989, ApJ 345, 245); O'Donnell (1994,
ApJ 422, 158).
