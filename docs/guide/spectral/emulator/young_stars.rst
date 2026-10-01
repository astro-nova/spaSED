Young stars
===========

Stars younger than 10 Myr from exact FSPS tables, for an emulator of old
stars only. The intrinsic emulator uses the same table internally for its
young/old split.

Create
------

.. code-block:: python

   YoungStars(table=None, channel="stellar_young", name="young_stars")

.. list-table::
   :header-rows: 1
   :widths: 18 30 52

   * - Argument
     - Default
     - Meaning
   * - ``table``
     - the shipped MIST/C3K, Chabrier table
     - a replacement table covering 0–10 Myr; its IMF and isochrones must
       match the rest of the stellar model
   * - ``channel``
     - ``"stellar_young"``
     - receives diffuse and birth-cloud dust by default
   * - ``name``
     - ``"young_stars"``
     - prefix of its quantities (``young_stars.L_bol_young``)

Parameters
----------

None of its own. It uses two quantities provided by other components:
``sfr_young`` (the SFR of the last 10 Myr, M☉/yr) and ``logzsol`` (stellar
metallicity; table grid −2 to 0.5, clamped outside).

Physics
-------

.. math::

   L_\nu^{\rm young}(\lambda) = \mathrm{SFR}_{0-10\,\mathrm{Myr}}\;Y_\nu(\lambda; Z_*) ,

with :math:`Y_\nu` the FSPS spectrum of stars formed at a constant rate over
the last 10 Myr. Massive stars are luminous and hot but short-lived, so a
small recent mass can dominate the UV and the ionising photon budget even
when most of the mass is old. Young stars also remain inside their natal
dusty clouds; the 10 Myr split lets them receive an extra birth-cloud screen
(`Charlot & Fall 2000 <Charlot & Fall (2000)_>`_), an adopted population-level timescale rather than a
claim that all clouds disperse at exactly that age.

When to use it
--------------

Only with a stellar continuum of old stars, such as a custom emulator trained
on stars older than 10 Myr. Adding it next to the stock emulator counts the
young stars twice. The table contains stellar light only; the nebular
emission comes from :doc:`/guide/spectral/nebular/index`.

References: `Choi et al. (2016)`_ for the MIST tracks; `Charlot & Fall (2000)`_.
