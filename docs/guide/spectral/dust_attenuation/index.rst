Dust attenuation
================

Which light does the dust cover, and how much bluer light does it remove?
In spaSED you make the first choice with *screens* and the second with an
*attenuation curve*. You can change either one independently. For example,
young stars can sit behind an extra birth cloud whether you choose a
Calzetti curve or a power law for the surrounding galaxy.

.. toctree::
   :maxdepth: 1

   screens
   curves

Start with :doc:`screens` to see where starlight, nebular emission and AGN
light go. Then use :doc:`curves` to choose a dust model and find the
parameters that control its shape. If you also fit the infrared emission,
:doc:`/guide/spectral/dust_emission/index` follows the absorbed energy back
into the spectrum.
