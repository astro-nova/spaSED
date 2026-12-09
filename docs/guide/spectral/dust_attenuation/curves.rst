Dust models
===========

Once you know which light passes through the diffuse screen, choose how its
attenuation changes with wavelength. For example, with
``DustAttenuation("calzetti")`` you can fit the amount of dust with ``dust2``.
Switch to ``DustAttenuation("kc13")`` and you can also fit the tilt with
``dust_index``. Both use the same :doc:`screens`.

.. list-table::
   :header-rows: 1
   :widths: 22 34 44

   * - Curve
     - Diffuse curve shape parameters
     - Designed for
   * - :doc:`kc13`
     - ``dust_index``
     - galaxies at :math:`0.5 < z < 2`, as one screen; the diffuse screen of
       Prospector-α
   * - :doc:`calzetti`
     - fixed shape
     - local starburst galaxies, as one screen in front of all the stars
   * - :doc:`power_law`
     - ``dust_index``
     - the two-screen model of `Charlot & Fall (2000)`_ and MAGPHYS
   * - :doc:`reddy`
     - fixed shape
     - star-forming galaxies at :math:`z \sim 2`, as one screen
   * - :doc:`salim18`
     - ``dust_index``, ``dust_bump``
     - local star-forming galaxies, one screen with a free slope and bump
   * - :doc:`noll09`
     - as ``salim18``, plus ``dust_lam0``, ``dust_fwhm``
     - CIGALE: a free slope and a free bump shape
   * - :doc:`ccm89`
     - ``dust_R_V``, ``dust_bump``
     - extinction along single Milky Way sightlines
   * - :doc:`f99`
     - ``dust_R_V``
     - extinction along single Milky Way sightlines
   * - :doc:`g03`
     - fixed shape
     - extinction along sightlines in the SMC and LMC

The fixed ``temple21_qso`` curve is also available for quasar reddening.
See :doc:`/guide/spectral/agn/qsogen` for the table and the AGN screen setup.

How the Calzetti-based curves relate
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Four curves are the Calzetti curve multiplied by a power law of slope
:math:`\delta` (``dust_index``), plus a 2175 Å bump of amplitude :math:`B`:

* :doc:`calzetti`: :math:`\delta = 0`, :math:`B = 0`;
* :doc:`kc13`: :math:`\delta` free, :math:`B = 0.85 - 1.9\,\delta` tied to it;
* :doc:`salim18`: :math:`\delta` and :math:`B` free;
* :doc:`noll09`: as ``salim18``, with the bump's centre and width free.

At zero tilt, KC13 still has a bump. To recover the Calzetti shape with
Salim18, set both ``dust_index`` and ``dust_bump`` to zero.

.. figure:: /_static/figures/dust_transmission.svg
   :alt: Four diffuse dust laws remove more short-wavelength light at dust2 equal to 0.5; adding a birth-cloud screen reduces transmission further for young stars.
   :width: 100%

   Diffuse curves at ``dust2`` = 0.5 (left) and the extra birth-cloud screen
   for young stars (right, KC13 with ``dust_index`` = 0, ``dust_ratio`` = 1).

.. toctree::
   :hidden:

   kc13
   calzetti
   power_law
   reddy
   salim18
   noll09
   ccm89
   f99
   g03
