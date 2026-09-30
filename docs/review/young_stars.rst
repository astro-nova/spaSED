Young stellar light: YoungStars
===============================

:py:class:`~prospect.spectral.YoungStars` supplies stars younger than 10 Myr
from FSPS SSPs integrated at constant SFR:

.. math::

   L_\nu^{\rm young}(\lambda) = \mathrm{SFR}_{0-10\,\mathrm{Myr}}
       Y_\nu(\lambda;Z_*).

The shipped MIST/C3K, Chabrier-IMF table contains stellar light, not nebular
continuum or lines. The first-window SFR and stellar metallicity determine
the whole spectrum; age, IMF and extinction are not parameters of this
emitter. See :doc:`emission` for table construction.

Why the youngest stars need their own component
------------------------------------------------

Massive stars are luminous and hot but consume their fuel rapidly. A small
recently formed mass can therefore dominate the UV and the ionizing photon
budget even when most stellar mass is old. Evolutionary tracks determine
which stars survive and their temperatures at each age; the MIST tracks
used here are described by [Choi2016]_. Metallicity changes both stellar
evolution and the emerging spectrum.

Young stars also tend to remain associated with their natal dusty gas.
The 10 Myr split represents this with an extra birth-cloud screen
[CharlotFall2000]_; it is an adopted population-level timescale, not a claim
that all clouds disperse at exactly that age. The table integrates over
0–10 Myr at constant SFR. If a real region had a very brief burst inside
that interval, the same mean SFR need not give the same detailed spectrum.

.. figure:: /_static/figures/stellar_sfh.svg
   :alt: Star formation histories with equal formed mass but different first SFR ratio, alongside the distinct 30 Myr SFH bin, two nebular age windows and 10 Myr birth-cloud interval.
   :width: 100%

   The age cuts belong to different parts of the model. In the stock
   30 Myr first SFH bin, changing its SFR changes both nebular windows.

Constructor settings
--------------------

.. code-block:: python

   YoungStars(table=None, channel="stellar_young", name="young_stars")

``table``
   ``None`` loads ``young_stars_fsps_mist.npz``. A path or ``YoungStarTable``
   supplies a replacement, which must cover the [0, 10 Myr) window. Changing
   its IMF or isochrones requires matching the rest of the stellar model.
``channel``
   ``"stellar_young"`` by default; intrinsic, receiving both diffuse and
   birth-cloud dust. Set an explicit dust mapping if renamed.
``name``
   ``"young_stars"`` by default; output quantity key
   ``young_stars.L_bol_young`` follows this name.

Inputs and output
-----------------

This component declares no fitted parameters. It consumes ``logzsol``
(log10 solar metallicity) and ``sfr_young`` (Msun/yr). The shipped metallicity
grid spans −2 to 0.5, with linear luminosity interpolation between nodes and
clamping beyond the edges. A typical starting metallicity is −0.3, but the
stellar provider's domain and prior also apply. The SFR must be non-negative;
for a two-column quantity only the 0–10 Myr column is used.

``L_bol_young`` is the luminosity in Lsun integrated over the native table,
including ionizing light below the scene wavelength grid. The returned
continuum only covers the supplied scene grid; outside the native table the
spectral shape is floored. This quantity alone is not the total stellar
``L_bol_star`` required by a galaxy-normalized torus.

When to use it
--------------

The intrinsic ``SpeculatorContinuum`` uses this component internally to
identify young stellar light and apply birth-cloud dust. Adding another
``YoungStars`` next to that emitter duplicates the young contribution (and,
with default names, collides with its channel). Use the stand-alone emitter
only with a complementary old-star continuum and suitable quantity
providers, such as :doc:`continuity_sfh` plus a metallicity provider.
With ``young_split=False`` the stock emulator still contains young stars;
that setting is not an old-star-only model.
