Torus: template grids (SKIRTOR)
===============================

A torus from any template grid in ``$SPASED_DATA``, for example the SKIRTOR
library, whose axes can include inclination and geometry.

Create
------

.. code-block:: python

   AGNTorusTable("skirtor")     # after: python scripts/build_spased_data.py skirtor

   AGNTorusTable(table, normalization="disk", axis_params=None,
                 channel="agn_torus", name="agn_torus")

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Argument
     - Default
     - Meaning
   * - ``table``
     - required
     - the name of an ``nd_template`` table
   * - ``normalization``
     - ``"disk"``
     - as :doc:`torus_nenkova` (``"disk"``, ``"fagn"``, ``"absolute"``)
   * - ``axis_params``
     - ``agn_<axis>``
     - parameter names of the table axes

The SKIRTOR library is downloaded and converted by
``build_spased_data.py skirtor``.

Parameters
----------

The amplitude of the chosen normalisation (as :doc:`torus_nenkova`), and one
parameter per table axis, with the axis midpoint as default. For SKIRTOR:

.. list-table::
   :header-rows: 1
   :widths: 15 25 10 20 15 15

   * - Parameter
     - Meaning
     - Default
     - Suggested prior
     - Suggested start
     - Usually
   * - ``agn_tau97``
     - optical depth at 9.7 µm
     - midpoint
     - the table grid
     - midpoint
     - shared
   * - ``agn_incl``
     - inclination, degrees
     - midpoint
     - the table grid
     - midpoint
     - shared

Physics
-------

SKIRTOR (`Stalevski et al. 2012 <Stalevski et al. (2012)_>`_, 2016) models the torus as a two-phase medium,
clumps embedded in a smooth component, with 3D radiative transfer. The
templates are interpolated multilinearly over every axis, clamped at the
edges, and renormalised to unit luminosity on the model grid.

References: `Stalevski et al. (2012)`_; `Stalevski et al. (2016)`_.
