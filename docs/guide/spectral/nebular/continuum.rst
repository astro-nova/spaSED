Nebular continuum
=================

Free–free, free–bound and two-photon emission of the ionised gas, from the
same FSPS Cloudy calculation as the lines.

Create
------

.. code-block:: python

   NebularContinuum(table=resolve_nebular()["cont"])

.. list-table::
   :header-rows: 1
   :widths: 20 22 58

   * - Argument
     - Default
     - Meaning
   * - ``table``
     - the shipped table
     - a nebular continuum table, e.g. ``resolve_nebular()["cont"]`` for
       ``SSPStars``
   * - ``gas_logz``, ``gas_logu``, ``gas_logu_default``
     - as :doc:`lines`
     - sharing names shares the parameter values with the lines
   * - ``n_components``
     - 12
     - rank used to compress a raw table (the shipped table is
       pre-compressed)
   * - ``channels``
     - ``("nebc_young", "nebc_old")``
     - the 0–10 and 10–20 Myr continua

Use it only with a stellar component that does not already include the
nebular continuum: :doc:`/guide/spectral/ssp/index`, or a custom emulator of
old stars. The stock emulator includes it in both modes.

Parameters
----------

``gas_logz`` and ``gas_logu``, as for :doc:`lines` (grids −1.98 to 0.2 and
−4 to −1). It uses ``sfr_young`` and ``logzsol`` from the stellar component.

Physics
-------

Not every photon from ionised gas comes from a bound–bound transition. In
**free–bound** emission, an electron is captured and its variable kinetic
energy produces a continuum above each recombination threshold, which gives
edges such as the Balmer discontinuity near 3646 Å. In **free–free**
emission, an electron is deflected by an ion and radiates without being
captured. In **two-photon** decay, hydrogen's metastable 2s level decays
through two photons whose energies sum to the Lyα energy. These can change
broadband colours, especially for very young populations.

The table covers 900 Å–100 µm; it is compressed to 16 components per window,
with a maximum log-spectrum error of 0.005 (:doc:`/technical/model/emission`).

Reference: Byler et al. (2017, ApJ 840, 44).
