Nebular emission
================

Gas ionised by young, massive stars emits lines and a continuum. Both follow
the recent star formation rate implied by the stellar population, so they add
no free amplitude of their own; their shape depends on the gas metallicity and
the ionisation parameter.

.. list-table::
   :header-rows: 1
   :widths: 28 42 30

   * - Model
     - Create with
     - Free parameters
   * - :doc:`lines`
     - ``NebularLines()``
     - ``gas_logz``, ``gas_logu``
   * - :doc:`continuum`
     - ``NebularContinuum()`` (with ``SSPStars`` only)
     - ``gas_logz``, ``gas_logu``

.. toctree::
   :hidden:

   lines
   continuum

With :doc:`/guide/spectral/ssp/index`, use the nebular tables built for the
same FSPS set-up:

.. code-block:: python

   from spased.spectral.builders.fsps import resolve_nebular

   neb = resolve_nebular()                                  # sps_kwargs=... for another IMF
   NebularLines(table=neb["lines"]), NebularContinuum(table=neb["cont"])

With the emulator, use ``NebularLines()`` alone: the shipped tables match the
emulator's set-up, and the emulator already includes the nebular continuum.

Broadband images constrain the gas metallicity only weakly, so it is usually
tied to the stellar metallicity, ``param_ties={"gas_logz": "logzsol"}``
(:doc:`/guide/spectral/linking`). To fit the nebular SFR separately from the
stellar history, for example with narrow-band Hα imaging, see "Untying a
quantity" on the same page.

.. figure:: /_static/figures/nebular_processes.svg
   :alt: Ionizing photons from hot stars produce ions and free electrons; bound transitions make lines, while free-bound, free-free and two-photon processes make continuum.
   :width: 100%

   The same ionised gas produces both line and continuum light; including
   one does not automatically include the other.
