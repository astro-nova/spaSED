Dust attenuation
================

:py:class:`~spased.spectral.DustAttenuation` dims and reddens the light of
the other components with *screens*. Each part of the spectrum (a *channel*:
young stars, old stars, nebular lines, the AGN disk, ...) is seen through one
or more screens. Each screen has an optical depth :math:`\tau_V` at 5500 Å and
a curve :math:`k(\lambda)`, and the transmission of a channel is
:math:`\exp[-\sum_s \tau_{V,s}\,k_s(\lambda)]` over its screens. The stage also
computes the luminosity the dust absorbs, which
:doc:`/guide/spectral/dust_emission/index` re-emits.

These are effective attenuation laws, not a radiative-transfer calculation:
the attenuation of an unresolved population depends on how stars and dust are
mixed, not only on the grain properties, and the model does not move
scattered light between pixels. For a V-band screen,
:math:`A_V \simeq 1.086\,\tau_V` magnitudes.

Two separate choices
--------------------

Setting up the dust involves two choices that do not depend on each other:

1. **The curve of the diffuse screen**, the shape of :math:`k(\lambda)` in
   front of all the light, chosen by name: ``DustAttenuation("calzetti")``.
   This is what the model pages below describe.
2. **Which screens there are, and which light passes through each**: the
   geometry. This is the same for every curve unless you change it.

A curve published for one geometry can be used with another. The Calzetti
curve, for example, was measured as a single screen in front of all the stars
(see below), but it can serve as the diffuse screen of the two-screen model
of `Charlot & Fall (2000)`_, as Bagpipes does.

The default screens
-------------------

Every ``DustAttenuation``, whatever its curve, creates the same three screens:

.. list-table::
   :header-rows: 1
   :widths: 14 30 26 30

   * - Screen
     - Optical depth :math:`\tau_V`
     - Curve
     - In front of
   * - diffuse
     - ``dust2``
     - the chosen curve
     - all stars, nebular emission, the AGN disk, broad lines and torus
   * - birth
     - ``dust_ratio * dust2`` (default ``dust_ratio`` = 1), or a free
       ``dust1`` with ``birth="dust1"``
     - power law :math:`(\lambda/5500\,\text{Å})^{-1}` (``dust1_index``)
     - stars younger than 10 Myr and their nebular emission, *in addition* to
       the diffuse screen
   * - agn
     - ``dust4`` (default 0, so off)
     - power law :math:`(\lambda/5500\,\text{Å})^{-0.8}` (``dust4_index``)
     - the AGN disk, broad lines, Balmer continuum and Fe II, in addition to
       the diffuse screen

This is the two-component model of FSPS and Prospector-α. Two consequences
are easy to miss:

* **The birth-cloud screen is on by default**, with the same :math:`\tau_V`
  as the diffuse screen. With the defaults, young stars and their emission
  lines see roughly twice the optical depth of older stars, whichever curve
  you choose. For a single screen in front of all the light, as in the
  original Calzetti, Reddy, Salim and Milky Way set-ups, fix
  ``dust_ratio`` at 0.
* **The birth-cloud screen keeps its power-law shape** when you change the
  diffuse curve. Bagpipes, for example, uses the same curve for both; that
  set-up is on :doc:`other_conventions`.

Each curve page ends with the set-up the curve was designed for and how to
reproduce it.

.. figure:: /_static/figures/dust_transmission.svg
   :alt: Four diffuse dust laws remove more short-wavelength light at dust2 equal to 0.5; adding a birth-cloud screen reduces transmission further for young stars.
   :width: 100%

   Diffuse curves at ``dust2`` = 0.5 (left) and the extra birth-cloud screen
   for young stars (right, KC13 with ``dust_index`` = 0, ``dust_ratio`` = 1).

.. note::

   Figure to add: the channel → screen mapping as a diagram.

The curves
----------

.. list-table::
   :header-rows: 1
   :widths: 22 34 44

   * - Curve
     - Curve parameters (besides the screens')
     - Designed for
   * - :doc:`kc13`
     - ``dust2``, ``dust_index``
     - galaxies at :math:`0.5 < z < 2`, as one screen; the diffuse screen of
       Prospector-α
   * - :doc:`calzetti`
     - ``dust2``
     - local starburst galaxies, as one screen in front of all the stars
   * - :doc:`power_law`
     - ``dust2``, ``dust_index``
     - the two-screen model of `Charlot & Fall (2000)`_ and MAGPHYS
   * - :doc:`reddy`
     - ``dust2``
     - star-forming galaxies at :math:`z \sim 2`, as one screen
   * - :doc:`salim18`
     - ``dust2``, ``dust_index``, ``dust_bump``
     - local star-forming galaxies, one screen with a free slope and bump
   * - :doc:`noll09`
     - as ``salim18``, plus ``dust_lam0``, ``dust_fwhm``
     - CIGALE: a free slope and a free bump shape
   * - :doc:`ccm89`
     - ``dust2``, ``dust_R_V``, ``dust_bump``
     - extinction along single Milky Way sightlines
   * - :doc:`f99`
     - ``dust2``, ``dust_R_V``
     - extinction along single Milky Way sightlines
   * - :doc:`g03`
     - ``dust2``
     - extinction along sightlines in the SMC and LMC

How the Calzetti-based curves relate
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Four curves are the Calzetti curve multiplied by a power law of slope
:math:`\delta` (``dust_index``), plus a 2175 Å bump of amplitude :math:`B`:

* :doc:`calzetti`: :math:`\delta = 0`, :math:`B = 0`;
* :doc:`kc13`: :math:`\delta` free, :math:`B = 0.85 - 1.9\,\delta` tied to it;
* :doc:`salim18`: :math:`\delta` and :math:`B` free;
* :doc:`noll09`: as ``salim18``, with the bump's centre and width free.

The birth-cloud screen does not enter this: it is a separate screen in front
of young stars only. ``DustAttenuation("calzetti")`` and
``DustAttenuation("kc13")`` have the same birth-cloud screen by default and
differ only in the diffuse curve. Even at :math:`\delta = 0`, KC13 is the
Calzetti curve *plus a bump*, not the Calzetti curve.

The screens and options
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 28 34 38

   * - Page
     - Create with
     - Parameters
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

Parameters
----------

Every curve has ``dust2``, the :math:`\tau_V` of the diffuse screen, usually
spatial with ``TopHat(mini=0, maxi=4)``, started at 0.3 rather than on the
bound, and with little or no continuity prior (dust is patchy). Every curve also
has the birth-cloud and AGN screen parameters, ``dust_ratio`` (or ``dust1``),
``dust1_index``, ``dust4`` and ``dust4_index``. Only the curves with a slope
have ``dust_index``, and only some have a bump or :math:`R_V`. Each curve page
lists all of them, with the values that reproduce the curve's original
set-up.

Energy accounting
-----------------

The stage provides ``L_absorbed`` (L☉ per pixel), the luminosity removed from
all the channels it attenuates, and its parts ``L_absorbed_birth``,
``L_absorbed_agn`` and ``L_absorbed_diffuse``, which sum to it. The dust
emission models re-emit one of these. ``L_absorbed`` is integrated over the
model's wavelength grid, so trimming the UV (for example with the emulator's
``wave_range``) loses absorbed energy.

References: `Charlot & Fall (2000)`_; `Salim & Narayanan (2020)`_ for a review
of attenuation curves.
