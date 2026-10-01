Calzetti (2000)
===============

The empirical attenuation curve of local starburst galaxies, with a fixed
shape (FSPS ``dust_type=2``).

Create
------

.. code-block:: python

   DustAttenuation("calzetti")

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

Calzetti et al. (2000) derived the curve from the UV-to-near-IR SEDs of
starburst galaxies: it is greyer than the Milky Way extinction curve, with
:math:`R_V = 4.05`, and has no 2175 Å bump. It is the most widely used
attenuation curve, and the default of many SED-fitting codes. With a fixed
shape, only the amount of dust varies; a tilt or a bump can be added with
:doc:`salim18` or :doc:`kc13`.

The birth-cloud screen is a power law by default (:doc:`birth_cloud`), not
the Calzetti curve.

Reference: Calzetti et al. (2000, ApJ 533, 682).
