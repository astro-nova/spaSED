IGM absorption
==============

Neutral hydrogen between the galaxy and us absorbs light blueward of
rest-frame Lyα. Add an IGM stage when any band's transmission reaches below
rest-frame 1216 Å, that is, below :math:`1216\,(1+z)` Å observed.

.. list-table::
   :header-rows: 1
   :widths: 28 42 30

   * - Model
     - Create with
     - Free parameters
   * - :doc:`madau95`
     - ``IGMAbsorption()``
     - ``igm_factor``

.. toctree::
   :hidden:

   madau95
