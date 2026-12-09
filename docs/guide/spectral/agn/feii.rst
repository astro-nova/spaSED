Fe II emission
==============

The pseudo-continuum of thousands of blended Fe II lines from the broad-line
region, from an empirical template broadened to the broad-line width.

Create
------

.. code-block:: python

   AGNFeII("feii")     # after: python scripts/build_spased_data.py feii

   AGNFeII(table, width="agn_blr_fwhm", channel="agn_feii", name="agn_feii")

The template is built from a file you download (``build_spased_data.py
feii``), as a table with one axis, the FWHM. ``width`` is the shared FWHM
parameter, the same as :doc:`broad_lines` by default. For separate UV and
optical amplitudes, use one instance per template with ``rename_params``
(:doc:`/guide/spectral/linking`). It needs ``agn_log_l5500`` from
:doc:`disk_temple21`, and is seen through the disk's screens.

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
   * - ``log_lfeii_to_l5500``
     - log10 L(Fe II, whole template) / :math:`\lambda L_\lambda(5500)` of the
       disk
     - −1.0
     - illustrative ``TopHat(mini=-2, maxi=0)``
     - −1.0
     - shared
   * - ``agn_blr_fwhm``
     - FWHM, km/s
     - 4000
     - as :doc:`broad_lines`
     - 4000
     - shared or fixed

Physics
-------

Fe II has so many transitions that, broadened by thousands of km/s, they blend
into a pseudo-continuum, strongest between 2000 and 3000 Å and around
4500–5400 Å. Its strength relative to the disk varies widely between quasars,
one of the main axes of quasar diversity. The template is interpolated
linearly in FWHM.

Reference: `Boroson & Green (1992)`_ for the role of Fe II in
quasar spectra.
