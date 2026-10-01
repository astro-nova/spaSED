Continuity SFH helper
=====================

A derived component, not an emitter: it converts ``logmass`` and
``logsfr_ratios`` into the quantities other components need from a
continuity history (``mass_formed`` and ``sfr_young``). The stock emulator
already computes these internally; use this helper for custom assemblies,
such as an emulator that does not provide them.

Create
------

.. code-block:: python

   ContinuitySFH(nbins=7, agebins="zred", name="continuity_sfh")

.. list-table::
   :header-rows: 1
   :widths: 18 18 64

   * - Argument
     - Default
     - Meaning
   * - ``nbins``
     - 7
     - number of bins; declares ``nbins - 1`` SFR ratios
   * - ``agebins``
     - ``"zred"``
     - ``"zred"``: Prospector-α bins set by the age of the universe at
       ``zred``; or a ``(nbins, 2)`` array of log10-year edges, youngest first
   * - ``name``
     - ``"continuity_sfh"``
     - provider name, for ``ties``

Parameters
----------

``logmass``, ``logsfr_ratios`` and ``zred``, as in :doc:`index`. The helper
clips the ratios at ±10 for numerical stability; the emulator's training
range is narrower, ±5.

Physics
-------

The SFR in every bin follows from the mass and the ratios as in
:doc:`/guide/spectral/ssp/continuity`; ``sfr_young`` is that history averaged
over 0–10 and 10–20 Myr, shape ``(n_pix, 2)`` in M☉/yr. The seven stock bins
put both windows in the first bin (0–30 Myr), so their SFRs agree. The helper
does not provide ``logzsol``; young-star and nebular components also need a
metallicity provider.

If two components provide the same quantity, choose the intended one with
``ties`` (:doc:`/guide/spectral/linking`).
