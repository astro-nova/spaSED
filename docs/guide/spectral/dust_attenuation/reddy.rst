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

Physics
-------

Reddy et al. (2015) measured the curve of MOSDEF galaxies at
:math:`1.4 < z < 2.6` from their UV-to-optical SEDs and Balmer decrements.
It is similar in shape to the Calzetti curve in the UV but lower in the
optical, with :math:`R_V = 2.51`. The shape is fixed.

Reference: Reddy et al. (2015, ApJ 806, 259).
