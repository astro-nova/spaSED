Dust attenuation
================

:py:class:`~spased.spectral.DustAttenuation` dims and reddens the light of
the other components with *screens*: each channel is seen through one or more
screens, each with an optical depth :math:`\tau_V` at 5500 Å and a curve
:math:`k(\lambda)`, and the transmission is
:math:`\exp[-\sum_s \tau_{V,s}\,k_s(\lambda)]`. It follows the two-component
model of FSPS and Prospector (Charlot & Fall 2000): a *diffuse* screen in
front of all the stars, and an extra *birth-cloud* screen in front of stars
younger than 10 Myr and their nebular emission. It also computes the
luminosity the dust absorbs, which :doc:`/guide/spectral/dust_emission/index`
re-emits.

These are effective attenuation laws, not a radiative-transfer calculation:
the attenuation of an unresolved population depends on how stars and dust are
mixed, not only on the grain properties, and the model does not move
scattered light between pixels. For a V-band screen,
:math:`A_V \simeq 1.086\,\tau_V` magnitudes.

The curve of the diffuse screen
-------------------------------

The curve is chosen by name, ``DustAttenuation(curve)``; its shape
parameters become parameters ``dust_index`` (the slope) and ``dust_<name>``
(the others).

.. list-table::
   :header-rows: 1
   :widths: 28 34 38

   * - Model
     - Create with
     - Free parameters
   * - :doc:`kc13` (Prospector-α)
     - ``DustAttenuation("kc13")``
     - ``dust2``, ``dust_index``
   * - :doc:`calzetti`
     - ``DustAttenuation("calzetti")``
     - ``dust2``
   * - :doc:`power_law`
     - ``DustAttenuation("power_law")``
     - ``dust2``, ``dust_index``
   * - :doc:`reddy`
     - ``DustAttenuation("reddy")``
     - ``dust2``
   * - :doc:`salim18`
     - ``DustAttenuation("salim18")``
     - ``dust2``, ``dust_index``, ``dust_bump``
   * - :doc:`noll09`
     - ``DustAttenuation("noll09")``
     - ``dust2``, ``dust_index``, ``dust_bump``, ``dust_lam0``, ``dust_fwhm``
   * - :doc:`ccm89`
     - ``DustAttenuation("ccm89")``
     - ``dust2``, ``dust_R_V``, ``dust_bump``
   * - :doc:`f99`
     - ``DustAttenuation("f99")``
     - ``dust2``, ``dust_R_V``
   * - :doc:`g03`
     - ``DustAttenuation("g03_smc")``, ``("g03_lmc")``
     - ``dust2``

The other screens and options
-----------------------------

.. list-table::
   :header-rows: 1
   :widths: 28 34 38

   * - Model
     - Create with
     - Free parameters
   * - :doc:`birth_cloud`
     - ``birth="ratio"`` (default) or ``birth="dust1"``
     - ``dust_ratio`` or ``dust1``; ``dust1_index``
   * - :doc:`agn_screen`
     - on by default for the AGN disk and broad-line region
     - ``dust4``, ``dust4_index``
   * - :doc:`unobscured`
     - ``Screen(..., f_unobscured="name")``
     - the named fraction
   * - :doc:`line_tau_scale`
     - ``DustAttenuation(..., line_tau_scale=True)``
     - ``line_tau_scale``
   * - :doc:`custom_screens`
     - ``screens=``, ``channel_screens=``
     - your names
   * - :doc:`other_conventions`
     - ``cf00_dust_derived()``, ``bagpipes_dust_derived()``
     - ``tau_V_total``, ``mu``; ``Av``, ``eta``, ...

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
   birth_cloud
   agn_screen
   unobscured
   line_tau_scale
   custom_screens
   other_conventions

Create
------

.. code-block:: python

   DustAttenuation(curve="kc13", birth="ratio", channel_screens=None,
                   screens=None, energy_balance=None, screen_buckets=None,
                   bucket_order=("birth", "agn", "diffuse"),
                   line_tau_scale=None, name="dust")

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Argument
     - Default
     - Meaning
   * - ``curve``
     - ``"kc13"``
     - the curve of the diffuse screen (table above)
   * - ``birth``
     - ``"ratio"``
     - the birth-cloud screen: ``dust1 = dust_ratio * dust2``, or a free
       ``dust1`` (:doc:`birth_cloud`)
   * - ``channel_screens``
     - see below
     - channel → tuple of screen names, merged with the defaults; an empty
       tuple leaves a channel unattenuated (:doc:`custom_screens`)
   * - ``screens``
     - ``diffuse``, ``birth``, ``agn``
     - extra or replacement :py:class:`~spased.spectral.Screen` objects
   * - ``energy_balance``
     - all attenuated channels
     - the channels whose absorbed light counts in ``L_absorbed``
   * - ``screen_buckets``, ``bucket_order``
     - birth, AGN, diffuse
     - how the absorbed light is split into birth-cloud, AGN and diffuse
       parts (:doc:`custom_screens`)
   * - ``line_tau_scale``
     - None
     - an extra factor on the optical depth of line channels
       (:doc:`line_tau_scale`)

Which light passes through which screen
---------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Channels
     - Screens
   * - young stars, their nebular lines and continuum (< 10 Myr)
     - diffuse + birth
   * - older stars and nebular emission
     - diffuse
   * - AGN disk, broad lines, Balmer continuum, Fe II
     - diffuse + AGN
   * - AGN torus
     - diffuse
   * - AGN narrow lines
     - none (as in Prospector)
   * - dust emission
     - its own self-absorption (:doc:`/guide/spectral/dust_emission/index`)

A channel of a new component without an entry gets the diffuse screen, with a
warning.

.. note::

   Figure to add: the channel → screen mapping as a diagram.

The parameter of every curve
----------------------------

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
     - 0.3 (inside the bounds, not 0)
     - spatial; little or no GMRF smoothing (dust is patchy)

Energy accounting
-----------------

The stage provides ``L_absorbed`` (L☉ per pixel), the luminosity removed from
all the channels it attenuates, and its parts ``L_absorbed_birth``,
``L_absorbed_agn`` and ``L_absorbed_diffuse``, which sum to it. The dust
emission models re-emit one of these. ``L_absorbed`` is integrated over the
model's wavelength grid, so trimming the UV (for example with the emulator's
``wave_range``) loses absorbed energy.

.. figure:: /_static/figures/dust_transmission.svg
   :alt: Four diffuse dust laws remove more short-wavelength light at dust2 equal to 0.5; adding a birth-cloud screen reduces transmission further for young stars.
   :width: 100%

   Diffuse curves at ``dust2`` = 0.5 (left) and the extra birth-cloud screen
   for young stars (right, KC13 with ``dust_index`` = 0, ``dust_ratio`` = 1).

References: Charlot & Fall (2000, ApJ 539, 718); Salim & Narayanan (2020,
ARA&A 58, 529) for a review of attenuation curves.
