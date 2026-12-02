AGN screen
==========

Extra reddening of the AGN accretion disk and broad-line region, on top of
the diffuse screen.

Create
------

On by default: the channels of :doc:`/guide/spectral/agn/index` (the disk,
broad lines, Balmer continuum and Fe II) are seen through the diffuse and the
AGN screens. The torus is seen through the diffuse screen only, and the narrow
lines through none. With :doc:`/guide/spectral/agn/qsogen` the whole quasar
template passes through the AGN screen. To use its quasar reddening law,
replace the default AGN power law with ``Screen("dust4", "temple21_qso")``.
The scattered-light channel bypasses both screens.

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
   * - ``dust4``
     - :math:`\tau_V` of the AGN screen
     - 0
     - illustrative ``TopHat(mini=0, maxi=4)``
     - 0.5
     - fixed at 0, or shared when the nuclear colours constrain it
   * - ``dust4_index``
     - power-law index
     - −0.8
     - —
     - −0.8
     - fixed

Physics
-------

Dust close to the nucleus, such as the torus seen at an intermediate
inclination or the host's central dust lane, can redden the AGN more than the
surrounding starlight. A large ``dust4`` hides the disk, broad lines,
Balmer continuum and Fe II together, as for a type-2 nucleus, while the narrow
lines remain. Disk amplitude, its slope and ``dust4`` can trade off in
broadband colours; begin with ``dust4`` fixed.
