Narrow lines: Richardson et al. (2014)
======================================

23 AGN narrow emission lines with fixed ratios to Hβ, as in Prospector's
``AGNSpecModel``.

Create
------

.. code-block:: python

   AGNLines("disk")       # log_hbeta_to_l5500: tied to the disk luminosity
   AGNLines("absolute")   # log_lhbeta_agn
   AGNLines("mass")       # agn_elum: per solar mass formed (Prospector)

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Argument
     - Default
     - Meaning
   * - ``normalization``
     - ``"absolute"``
     - ``"disk"`` needs ``agn_log_l5500`` from :doc:`disk_temple21`;
       ``"mass"`` needs ``mass_formed``
   * - ``lines``
     - ``RICHARDSON14_LINES``
     - a list of ``(name, vacuum wavelength in Å, ratio to Hβ)``; replaces the
       default list
   * - ``channel``, ``name``
     - ``"agn_lines"``
     - unattenuated by default (as in Prospector); see
       :doc:`/guide/spectral/dust_attenuation/custom_screens` to add host dust

Parameters
----------

Only the amplitude of the chosen normalisation:

.. list-table::
   :header-rows: 1
   :widths: 15 25 10 20 15 15

   * - Parameter
     - Meaning
     - Default
     - Suggested prior
     - Suggested start
     - Usually
   * - ``log_hbeta_to_l5500``
     - log10 L(Hβ) / :math:`\lambda L_\lambda(5500)` of the disk (``"disk"``)
     - −2.5
     - illustrative ``TopHat(mini=-4, maxi=-1)``
     - −2.5
     - shared or fixed
   * - ``log_lhbeta_agn``
     - log10 L(Hβ)/L☉ per pixel (``"absolute"``)
     - 0
     - bounded, from the expected line flux
     - —
     - spatial, with the radial prior
   * - ``agn_elum``
     - L(Hβ) in L☉ per M☉ formed (``"mass"``)
     - 0
     - non-negative, e.g. ``TopHat(mini=0, maxi=0.1)``
     - 0.01
     - spatial, with the radial prior

Physics
-------

An AGN's ionising spectrum is harder than that of young stars, and maintains
highly ionised gas and extended partially ionised zones. Recombination gives
the hydrogen lines; electron collisions excite ions such as O\ :sup:`++`,
which radiate forbidden lines such as [O III]. The locally optimally emitting
cloud models of `Richardson et al. (2014)`_ combine a range of cloud conditions
to explain AGN narrow-line spectra; this component uses one ratio set (their
model ``a42``), so the amplitude brightens all lines together and cannot
change their ratios.

The lines enter the photometry as delta functions. AGN lines and
:doc:`/guide/spectral/nebular/lines` can be used together; broadband images
rarely distinguish their origins, so fix or tie the AGN amplitude unless the
data support the extra freedom.

Reference: `Richardson et al. (2014)`_.
