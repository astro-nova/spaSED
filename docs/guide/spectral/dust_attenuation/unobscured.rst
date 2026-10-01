Partly unobscured screens
=========================

A screen that covers only part of the light: a fraction :math:`f` passes
without dust.

Create
------

.. code-block:: python

   from spased.spectral import Screen, Parameter

   dust = DustAttenuation(
       "kc13",
       screens={"diffuse": Screen("dust2", "kc13", "dust_index",
                                  f_unobscured="f_unobscured",
                                  params=(Parameter("f_unobscured", 0.0),))})

``f_unobscured`` can be a parameter name, a constant or a function
``f(p, xp)``.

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
   * - (your name)
     - fraction of the light behind no dust
     - 0
     - ``TopHat(mini=0, maxi=1)``
     - 0.1
     - spatial, if the UV needs it

Physics
-------

The transmission becomes :math:`f + (1-f)\,e^{-\tau(\lambda)}` instead of
:math:`e^{-\tau(\lambda)}`. With :math:`f = 0` it is the uniform screen. A
small unobscured fraction lets the UV escape while the optical is strongly
attenuated, which decouples the UV attenuation from the optical: `Lower et al.
(2022)`_ showed that this describes the attenuation of simulated galaxies better
than a uniform screen.

Reference: `Lower et al. (2022)`_.
