Power law
=========

:math:`k(\lambda) = (\lambda/5500\,\text{Å})^{\delta}` (FSPS ``dust_type=0``).

Create
------

.. code-block:: python

   DustAttenuation("power_law")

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
     - power-law index :math:`\delta`
     - 0
     - illustrative ``T(-1.5, 0)``
     - −0.7
     - shared

Physics
-------

The simplest curve: the optical depth scales as a power of wavelength.
:math:`\delta = 0` is grey attenuation (no reddening), and is *not* the same as
the Kriek & Conroy curve at zero tilt. The Charlot & Fall (2000) model uses
:math:`\delta = -0.7`, a useful starting value. The birth-cloud screen is a
power law of its own index, ``dust1_index`` (:doc:`birth_cloud`).

Reference: Charlot & Fall (2000, ApJ 539, 718).
