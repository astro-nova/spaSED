Broad-to-narrow line ratio
==========================

A derived component that fits the ratio of broad to narrow Hβ instead of the
broad-line normalisation, when a prior on that ratio is easier to state.

Create
------

.. code-block:: python

   from spased.spectral import bl_nl_param

   sm = ModelComponents([..., AGNDisk(), AGNLines("disk"), AGNBroadLines(),
                       bl_nl_param()])

``bl_nl_param(normalization="disk", ratio="log_bl_nl", name="bl_nl")``:
``"disk"`` pairs ``AGNLines("disk")`` with ``AGNBroadLines("disk")``,
``"absolute"`` pairs the absolute normalisations.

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
   * - ``log_bl_nl``
     - log10 L(Hβ broad) / L(Hβ narrow)
     - 1.5
     - illustrative ``TopHat(mini=0, maxi=2)`` (ratios of 1–100, typical of quasars)
     - 1.5
     - shared

``log_lhbeta_broad_to_l5500`` (or ``log_lhbeta_broad``) is then no longer a
parameter: it is set to ``log_bl_nl`` plus the narrow normalisation.
