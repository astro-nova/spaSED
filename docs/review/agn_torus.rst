AGN torus: AGNTorus
===================

:py:class:`~prospect.spectral.AGNTorus` interpolates the Nenkova et al. (2008)
clumpy-torus templates used by FSPS. The supplied family varies only the
optical depth ``agn_tau``; it does not expose inclination or cloud geometry.
:py:class:`~prospect.spectral.AGNTorusTable` (below) reads other template
grids, such as SKIRTOR, whose axes can include them. See :doc:`emission` for
the interpolation convention.

Why a torus radiates in the infrared
-------------------------------------

Dust near the nucleus absorbs some of the accretion-powered UV/optical
light and re-emits it thermally. Grains closest to the source are hottest;
farther or shielded grains are cooler. A cloud's illuminated and shaded
sides can have very different temperatures, so even clouds at the same
radius do not emit as a single blackbody [Nenkova2008a]_.

The resulting temperature mixture makes a broad infrared continuum, with
silicate structure near 10 and 18 µm. Changing cloud optical depth changes
the radiation escaping from the clouds and the shape of these features
[Nenkova2008b]_. ``agn_tau`` selects that template behavior; it is not the
host galaxy's ``dust2`` or a direct line-of-sight gas column measurement.

.. figure:: /_static/figures/agn_torus_shapes.svg
   :alt: Three shipped torus spectra with optical depths 5, 20 and 100, normalized to equal bolometric luminosity, show different infrared shapes.
   :width: 100%

   Actual template predictions on an explicit extended wavelength grid.
   Equal bolometric luminosity does not mean equal flux in a particular IR
   band. These curves extend beyond the stock stellar emulator's coverage.

.. math::

   L_\nu^{\rm torus} = L_{\rm torus}\,f_\nu(\lambda;\tau),
   \qquad \int f_\nu\,d\nu = 1.

Constructor settings
--------------------

.. code-block:: python

   AGNTorus(normalization="absolute", table=None,
            channel="agn_torus", name="agn_torus")

``normalization``
   ``"absolute"`` uses ``log_ltorus``; ``"fagn"`` uses
   :math:`L_{\rm torus}=f_{\rm agn} L_{\rm bol,*}` and requires ``L_bol_star``
   from an intrinsic stellar emitter; ``"disk"`` uses
   :math:`L_{\rm torus}=C\,L_{\rm disk}`, a covering factor ``agn_cf`` times
   the disk luminosity ``agn_lbol_disk`` from :doc:`agn_disk`.
``table``
   ``None`` loads ``agn_torus_nenkova08.npz``. A replacement NPZ must contain
   increasing ``wave`` (Å), ``tau`` and normalized ``fnu`` arrays, with shape
   ``(n_tau, n_wave)``. Template flux is zero outside its wavelength support.
``channel``, ``name``
   Both default to ``"agn_torus"``. The channel is intrinsic and receives
   diffuse host dust by default. Renaming it requires checking the screen
   mapping in :doc:`dust_attenuation`.

Parameters
----------

.. list-table::
   :header-rows: 1
   :widths: 22 12 66

   * - Parameter
     - Default
     - Meaning, range and use
   * - ``log_ltorus``
     - 0
     - Absolute normalization only; log10 total template luminosity in Lsun
       per pixel, before host attenuation. No code bounds. A value of 0 is
       one Lsun, not zero emission. Set luminosity bounds from the source
       and model pixel area.
   * - ``fagn``
     - 1e-5
     - Relative normalization only; torus/stellar bolometric luminosity
       ratio. Non-negative, not a fraction constrained below one. An
       illustrative 0–3 prior and initial value 0.01 are compatible with
       the modular emitter. The as-trained emulator instead has a 1e-5 floor.
   * - ``agn_cf``
     - 0.5
     - Disk normalization only; the fraction of the disk luminosity the
       torus re-emits, 0–1. Usually shared: the disk amplitude then carries
       the spatial AGN map for both components.
   * - ``agn_tau``
     - 20
     - Dimensionless template optical depth. Shipped table: 5–150 at nine
       nodes; values outside are clamped. Start fixed at 20; fit within
       5–150 only when IR colors constrain the shape.

Use and limitations
-------------------

.. code-block:: python

   torus = AGNTorus(normalization="fagn")
   # Add torus to an intrinsic stellar model, alongside host DustEmission
   # when the observed bands constrain both sources of infrared emission.

Use rest-frame infrared coverage to distinguish torus light from host dust
emission. In an optical-only fit the torus parameters may be unconstrained.
The stock stellar wavelength grid ends at 30 µm; adding a torus does not
extend it. The integral over a truncated output grid is less than the
template's bolometric luminosity.

Do not add this emitter to the stock as-trained stellar continuum, which
already includes torus emission. ``AGNTorus("fagn")`` also cannot resolve its
``L_bol_star`` dependency from that non-intrinsic emitter. ``fagn`` is
independent of the disk's ``fagn_bbb`` (:doc:`agn_disk`); only the ``"disk"``
normalization ties the torus to the disk. By default the host dust stage
includes any absorbed torus light in ``L_absorbed``; use its
``energy_balance`` setting if a different accounting is intended.

With a spatial amplitude, the radial prior pulls it to its "no AGN" value,
by default the lower bound of its prior (0 for ``fagn``). For ``log_ltorus``
give ``off_values`` a luminosity negligible in your images.

Other torus templates: AGNTorusTable
------------------------------------

.. code-block:: python

   AGNTorusTable(table, normalization="disk", axis_params=None,
                 channel="agn_torus", name="agn_torus")

``AGNTorusTable`` reads any template grid registered in the data directory,
for example the SKIRTOR library after ``build_spased_data.py skirtor``
(``AGNTorusTable("skirtor")``). It interpolates multilinearly over every table
axis, clamped at the edges, and renormalizes each template to unit luminosity
on the model grid. Each axis becomes a parameter ``agn_<axis>`` (for SKIRTOR,
``agn_tau97`` and ``agn_incl``) unless ``axis_params`` renames it, with the
axis midpoint as default. The three normalizations are those of ``AGNTorus``,
but the default here is ``"disk"``.
