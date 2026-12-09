Any template grid
=================

Dust emission from any grid of templates registered in ``$SPASED_DATA``,
interpolated over its axes. No builder for other published template sets
ships with the package; you write the table yourself.

Create
------

.. code-block:: python

   NDTemplateDust(table, params=None, prefix="duste_", defaults=None,
                  mix_axis=None, mix_param="duste_gamma", energy="L_absorbed",
                  self_absorption=True, channel="dust_emission", name="dust_emission")

.. list-table::
   :header-rows: 1
   :widths: 20 22 58

   * - Argument
     - Default
     - Meaning
   * - ``table``
     - required
     - the name of an ``nd_template`` table in ``$SPASED_DATA``
   * - ``params``, ``prefix``
     - axis names, ``"duste_"``
     - parameter names of the table axes (``prefix + axis`` by default)
   * - ``defaults``
     - axis midpoints
     - parameter defaults
   * - ``mix_axis``, ``mix_param``
     - None, ``"duste_gamma"``
     - a two-entry axis mixed linearly with ``mix_param``, as the DL07
       :math:`\gamma`
   * - ``energy``, ``self_absorption``
     - ``"L_absorbed"``, True
     - as in :doc:`index`

Parameters
----------

One per table axis, named ``duste_<axis>``, with the axis midpoint as default
and the axis range as the natural prior. Interpolation is multilinear and
clamped at the edges.

Physics
-------

That of the template set. The templates are normalised to the absorbed
luminosity as for :doc:`dl07`. Tables are written with
``spased.spectral.data.save_table`` in the ``nd_template`` schema
(:doc:`/guide/spectral/new_modules`).
