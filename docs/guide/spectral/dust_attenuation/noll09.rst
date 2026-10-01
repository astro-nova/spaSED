Noll et al. (2009)
==================

As :doc:`salim18`, with the centre and width of the 2175 Å bump free as
well.

Create
------

.. code-block:: python

   DustAttenuation("noll09")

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
   * - ``dust2``
     - :math:`\tau_V` of the diffuse screen
     - 0
     - ``T(0, 4)``
     - 0.3
     - spatial
   * - ``dust_index``
     - power-law tilt :math:`\delta`
     - 0
     - ``T(-1, 0.4)``
     - −0.3
     - shared
   * - ``dust_bump``
     - bump amplitude :math:`B`
     - 0
     - illustrative ``T(0, 4)``
     - 1
     - shared
   * - ``dust_lam0``
     - bump centre, Å
     - 2175
     - illustrative ``T(2100, 2250)``
     - 2175
     - fixed
   * - ``dust_fwhm``
     - bump width (FWHM), Å
     - 350
     - illustrative ``T(200, 600)``
     - 350
     - fixed

Physics
-------

The same form as :doc:`salim18`, with the bump a Drude profile of free centre
:math:`\lambda_0` and width. Noll et al. (2009) introduced this
parameterisation in the CIGALE code. Broadband photometry rarely constrains
the bump's centre and width; leave them fixed unless medium-band data sample
the bump.

Reference: Noll et al. (2009, A&A 507, 1793).
