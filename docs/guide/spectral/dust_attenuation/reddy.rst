Reddy et al. (2015)
===================

The attenuation curve of star-forming galaxies at :math:`z \sim 2`, with a
fixed shape (FSPS ``dust_type=6``).

Create
------

.. code-block:: python

   DustAttenuation("reddy")

Curve shape
-----------

The wavelength dependence is fixed. Set the diffuse optical depth with
``dust2`` (see :doc:`screens`).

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
