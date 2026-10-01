Dust emission
=============

Dust re-emits the light it absorbs in the infrared. All the models here are
*energy-balanced*: the total infrared luminosity of each pixel equals the
luminosity absorbed by :doc:`/guide/spectral/dust_attenuation/index` in that
pixel, and their parameters set only the *shape* of the infrared spectrum.
They add no free amplitude.

.. list-table::
   :header-rows: 1
   :widths: 28 34 38

   * - Model
     - Create with
     - Free parameters
   * - :doc:`dl07` (Prospector-α)
     - ``DustEmission()``
     - ``duste_umin``, ``duste_qpah``, ``duste_gamma``
   * - :doc:`modified_blackbody`
     - ``ModifiedBlackbody()``
     - ``dust_temp``, ``dust_beta``
   * - :doc:`casey12`
     - ``Casey12()``
     - ``dust_temp``, ``dust_beta``, ``alpha_mir``
   * - :doc:`two_component`
     - ``TwoComponentDust()``
     - ``bc_xi_pah``, ``bc_xi_mir``, ``bc_temp_warm``, ``ism_xi_cold``,
       ``ism_temp_cold``
   * - :doc:`nd_template`
     - ``NDTemplateDust(table)``
     - ``duste_<axis>``

.. toctree::
   :hidden:

   dl07
   modified_blackbody
   casey12
   two_component
   nd_template

When to include dust emission
-----------------------------

Only when at least one band reaches the rest-frame mid- or far-infrared
(WISE W3 and W4, Spitzer MIPS 24 µm, ...). Without such bands no band sees it,
and it only costs time. Even with them, fix the shape parameters at first, and
fit them as *shared* parameters when you free them: mid-IR images have large
PSFs and cover the galaxy with a handful of pixels.

The emulator's wavelength grid ends at 30 µm in the rest frame; bands beyond
that need :doc:`/guide/spectral/ssp/index`, whose FSPS grid extends much
further.

Which absorbed energy is re-emitted
-----------------------------------

``DustEmission`` re-emits the total ``L_absorbed``. ``ModifiedBlackbody``,
``Casey12`` and ``NDTemplateDust`` take ``energy=``: ``"L_absorbed"``
(default), one of its parts ``"L_absorbed_birth"``,
``"L_absorbed_diffuse"``, ``"L_absorbed_agn"``, or a list of them, which is
summed. Two models re-emitting different parts do not count any energy twice;
two models re-emitting the same one do. ``TwoComponentDust`` always uses the
birth-cloud and diffuse parts.

``self_absorption=True`` lets the diffuse screen re-absorb the dust's own
emission, in closed form (on by default in ``DustEmission`` and
``NDTemplateDust``).

Two copies of one model, for example a warm and a cold blackbody, need their
own parameter names (``rename_params``, :doc:`/guide/spectral/linking`).

.. figure:: /_static/figures/dust_emission_shapes.svg
   :alt: At equal absorbed luminosity, increasing Umin shifts the far-infrared peak to shorter wavelengths; changing PAH fraction and gamma alters mid-infrared features and warm emission.
   :width: 100%

   ``DustEmission`` spectra at equal absorbed luminosity. In a plot of
   :math:`\nu L_\nu` against log wavelength, area is luminosity, so the
   redistribution of the same energy is easy to see.

.. note::

   Figure to add: an energy-balance sketch (absorbed UV/optical = emitted IR).
