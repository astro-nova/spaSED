Two-component dust (MAGPHYS-like)
=================================

The dust emission model of MAGPHYS (da Cunha, Charlot & Elbaz 2008): warm
dust in birth clouds and cold dust in the diffuse medium, each heated by the
energy absorbed there.

Create
------

.. code-block:: python

   TwoComponentDust(table=None, lam_min=1e4, channel="dust_2comp", name="dust_2comp")

``table`` is the DL07 table, from which the PAH shape is taken.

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
   * - ``bc_xi_pah``
     - fraction of birth-cloud dust luminosity in PAHs
     - 0.1
     - ``T(0, 1)``
     - 0.1
     - fixed
   * - ``bc_xi_mir``
     - fraction in hot mid-infrared dust
     - 0.2
     - ``T(0, 1)``
     - 0.2
     - fixed
   * - ``bc_temp_warm``
     - warm dust temperature, K
     - 45
     - ``T(30, 60)``
     - 45
     - shared
   * - ``ism_xi_cold``
     - fraction of diffuse dust luminosity in cold dust
     - 0.7
     - ``T(0.5, 1)``
     - 0.7
     - shared
   * - ``ism_temp_cold``
     - cold dust temperature, K
     - 20
     - ``T(15, 25)``
     - 20
     - shared

Physics
-------

The energy absorbed in birth clouds (``L_absorbed_birth``) heats PAHs, hot
mid-infrared dust and warm dust at ``bc_temp_warm``; the energy absorbed in
the diffuse medium (``L_absorbed_diffuse``) heats mostly cold dust at
``ism_temp_cold``, with fixed PAH, hot and warm shares. The balance between
warm and cold emission therefore follows the attenuation, rather than being a
free fraction. Energy absorbed by the AGN screen is not re-emitted. The PAH
shape comes from the DL07 table, an approximation to MAGPHYS's template.

Reference: da Cunha, Charlot & Elbaz (2008, MNRAS 388, 1595).
