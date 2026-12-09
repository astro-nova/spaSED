Salim et al. (2018)
===================

The Calzetti curve tilted by a power law, with a 2175 Å bump whose strength
is free, unlike in :doc:`kc13`.

Create
------

.. code-block:: python

   DustAttenuation("salim18")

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
     - Salim et al. (2018)
   * - ``dust_index``
     - power-law tilt :math:`\delta`
     - 0
     - ``TopHat(mini=-1, maxi=0.4)``
     - −0.3
     - shared
     - free
   * - ``dust_bump``
     - bump amplitude :math:`B`
     - 0
     - illustrative ``TopHat(mini=0, maxi=4)``
     - 1
     - shared, or fixed
     - free

Physics
-------

.. math::

   k(\lambda) = \left[k_{\rm Cal}(\lambda) + \frac{B\,D(\lambda)}{4.05}\right]
       \left(\frac{\lambda}{5500\,\text{Å}}\right)^{\delta} ,

with a Drude bump :math:`D` at 2175 Å of width 350 Å. At
:math:`\delta = B = 0` it is exactly the Calzetti curve, and at
:math:`B = 0.85 - 1.9\,\delta` the Kriek & Conroy curve. `Salim et al. (2018)`_
fitted this form to GALEX–SDSS–WISE galaxies and found a range of slopes and
bump strengths; the bump is only constrained by bands that sample rest-frame
~2000–2500 Å.

Original set-up and screens
---------------------------

Salim et al. fitted galaxies one by one with CIGALE, whose
modified-starburst module puts this curve in front of all the stars; the
emission lines get their own colour excess.

By default spaSED adds the birth-cloud screen (:doc:`index`). For one screen
in front of all the stars, as in the original:

.. code-block:: python

   DustAttenuation("salim18")
   # in scene_configs: "dust_ratio": {"init": 0.0}   (fixed: no birth-cloud screen)

:doc:`line_tau_scale` gives the lines a different optical depth. The
Bagpipes ``"Salim"`` dust maps onto this curve through
``bagpipes_dust_derived(type="Salim")`` (:doc:`other_conventions`).

Reference: `Salim et al. (2018)`_.
