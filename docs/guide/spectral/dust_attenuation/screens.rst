Screens
=======

Think of one model pixel containing old stars, young stars still in their
birth clouds, and perhaps an active nucleus. Their light can cross different
amounts of dust on its way out of that pixel. A *screen* describes one such
layer. Each component supplies named pieces of its spectrum, called
*channels*. spaSED uses the channel to choose the screens.

.. figure:: /_static/figures/dust_screens.svg
   :alt: Young stars and young nebular emission cross birth and diffuse screens. The disk and broad-line region cross AGN and diffuse screens. Old stars, old nebular emission, unsplit stars and the torus cross only diffuse dust. Narrow AGN lines and scattered AGN light bypass all three.
   :width: 100%

   Default paths through the dust. The AGN screen starts at zero depth.
   QSOGen supplies one combined AGN channel, so its whole template follows
   the disk path, including the lines and hot dust inside that template.

For a uniform screen, the fraction of light that gets through at wavelength
:math:`\lambda` is :math:`\exp[-\tau_V k(\lambda)]`. Here :math:`\tau_V`
sets the amount of dust and :math:`k(\lambda)` gives its wavelength
dependence. At V, one optical depth is about 1.086 magnitudes. For a channel
behind two screens, multiply their transmissions. These are effective
descriptions of light emerging from a pixel, including the effects of mixing
stars and dust within it. For the physical background see
`Salim & Narayanan (2020)`_.

Screen parameters
-----------------

.. list-table::
   :header-rows: 1
   :widths: 17 32 51

   * - Screen
     - Parameters and defaults
     - What you are setting
   * - Diffuse
     - ``dust2 = 0``
     - Host optical depth at V. A common fit gives each pixel its own value,
       with ``TopHat(mini=0, maxi=4)`` and a starting value of 0.3.
   * - :doc:`birth_cloud`
     - ``dust_ratio = 1``, ``dust1_index = -1``
     - Extra depth for young stars and their nebular emission. By default it
       is ``dust_ratio * dust2``, with its own power-law slope. With
       ``birth="dust1"``, set ``dust1`` directly (default 0).
   * - :doc:`agn_screen`
     - ``dust4 = 0``, ``dust4_index = -0.8``
     - Extra depth and power-law slope towards the disk and broad-line region.

For example, set ``dust2`` to 0.5 and leave ``dust_ratio`` at 1. Older
stars see the diffuse layer alone. Young stars (normally younger than
10 Myr) see an additional birth-cloud depth of 0.5 at V. To give both ages
one common foreground screen, fix ``dust_ratio`` at zero. An intrinsic
stellar emulator that supplies a single unsplit channel follows the diffuse
path at all ages.

Choosing a :doc:`diffuse curve <curves>` sets the shape of the diffuse layer.
For example, ``dust_index`` tilts a KC13 diffuse curve. The birth cloud keeps
its own slope, ``dust1_index``.

Changing the geometry
---------------------

Pass ``screens`` to add or replace a screen and ``channel_screens`` to
change a path. For example, if the host also reddens the narrow AGN lines,
add the diffuse screen to that channel alone::

   dust = DustAttenuation("calzetti", channel_screens={"agn_lines": ("diffuse",)})

An empty tuple leaves a channel uncovered. A new intrinsic channel with no
mapping receives the diffuse screen and spaSED issues a warning.
:doc:`custom_screens` shows how to give the nucleus its own curve.
:doc:`unobscured` lets a fraction of a channel bypass a particular screen,
and :doc:`line_tau_scale` changes the depth seen by emission lines.
:doc:`other_conventions` gives the equivalent Charlot & Fall and Bagpipes
settings.

Where the absorbed energy goes
------------------------------

By default every attenuated channel contributes to ``L_absorbed``, in solar
luminosities per pixel. To work out which dust absorbed that light, spaSED
counts it first in the birth cloud, then in the nuclear screen and finally
in the diffuse layer. The three contributions sum to the total. A
:doc:`dust-emission component </guide/spectral/dust_emission/index>` can
use the total or an individual contribution to normalise its infrared
spectrum. Include the UV in the model wavelength grid if you need the
energy absorbed there. :doc:`custom_screens` covers ``energy_balance``,
``screen_buckets`` and ``bucket_order``.

.. toctree::
   :hidden:

   birth_cloud
   agn_screen
   unobscured
   line_tau_scale
   custom_screens
   other_conventions
