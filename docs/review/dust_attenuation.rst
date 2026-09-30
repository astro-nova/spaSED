Dust screens: DustAttenuation
=============================

:py:class:`~prospect.spectral.DustAttenuation` applies multiplicative dust
screens to selected channels. For screens with optical depths
:math:`\tau_s(\lambda)=\tau_{V,s} k_s(\lambda)`, transmission is
:math:`\exp[-\sum_s\tau_s(\lambda)]`. Optical depths are dimensionless;
for a V-normalized screen :math:`A_V \simeq 1.086\tau_V` in magnitudes.
These are effective attenuation laws, not a spatial radiative-transfer
calculation. The model does not redistribute scattered light between pixels.

What reddening and a dust curve mean
------------------------------------

Dust removes light by absorption and scattering. The net *attenuation* of an
unresolved stellar population also depends on where stars and dust lie;
it is not simply the extinction curve of one foreground grain mixture.
Young stars behind birth clouds can be more obscured than older stars in
the diffuse medium [CharlotFall2000]_.

``dust2`` controls the amount of diffuse dimming, while ``dust_index``
changes the relative dimming of blue and red wavelengths. A more negative
power-law tilt steepens the UV attenuation. The Calzetti and Reddy laws are
empirical galaxy attenuation curves [Calzetti2000]_ [Reddy2015]_; KC13 lets
the tilt and the 2175 Å bump vary together [KriekConroy2013]_. The bump is a
localized absorption feature, not extra emitted light.

.. figure:: /_static/figures/dust_transmission.svg
   :alt: Four diffuse dust laws remove more short-wavelength light at dust2 equal to 0.5; adding a birth-cloud screen reduces transmission further for young stars.
   :width: 100%

   Curves evaluated by ``curve_tau`` in the library. The right panel uses
   KC13 with index zero, dust2 = 0.5, dust_ratio = 1 and dust1_index = −1.
   Similar red colors can arise from dust, older stars or metallicity;
   broad wavelength coverage helps distinguish them.

Constructor settings
--------------------

.. code-block:: python

   DustAttenuation(curve="kc13", birth="ratio", channel_screens=None,
                   screens=None, energy_balance=None, screen_buckets=None,
                   bucket_order=("birth", "agn", "diffuse"),
                   line_tau_scale=None, name="dust")

``curve``
   Diffuse-screen law: ``"kc13"`` (default, slope plus tied UV bump),
   ``"calzetti"`` (fixed shape), ``"power_law"`` (free exponent),
   ``"reddy"`` (fixed shape), ``"salim18"`` and ``"noll09"`` (a Calzetti
   base with a slope and a free bump), ``"ccm89"`` and ``"f99"`` (Milky Way
   extinction curves with :math:`R_V`), or ``"g03_smc"`` and ``"g03_lmc"``
   (fixed Magellanic Cloud curves). :doc:`emission` gives the formulae of
   the first four. With a power law, slope zero is gray attenuation; it is
   not the KC13 shape at slope zero. A curve's slope becomes the parameter
   ``dust_index``, and each of its other shape parameters becomes
   ``dust_<name>``, for example ``dust_bump`` and ``dust_R_V``
   (:doc:`/tutorial/parameter_reference`).
``birth``
   ``"ratio"`` sets ``dust1 = dust_ratio * dust2``; ``"dust1"`` exposes an
   independent birth-cloud optical depth. The birth screen remains a power
   law in either case.
``channel_screens``
   Dictionary of channel names to tuples of screen names, merged with the
   default mapping in :doc:`emission`. An empty tuple disables attenuation
   for that channel. Unmapped intrinsic channels get diffuse dust with a
   warning; unmapped pre-attenuated channels are skipped. Explicit mappings
   also apply to pre-attenuated channels, so avoid reapplying their dust.
``screens``
   Extra or replacement ``Screen`` objects, keyed by screen name. Defaults
   are ``diffuse``, ``birth`` and ``agn``. See the example below.
``energy_balance``
   ``None`` counts the absorbed light of all channels this stage attenuates.
   A list of channel names restricts that sum, and its split below; it does
   not change which channels are attenuated. This includes lines and can
   include AGN light.
``screen_buckets``, ``bucket_order``
   The absorbed luminosity is also split into birth-cloud, AGN and diffuse
   parts. ``screen_buckets`` assigns each screen to one of these (the
   defaults map ``birth``, ``agn`` and ``diffuse`` to themselves; an unmapped
   custom screen counts as diffuse, with a warning). ``bucket_order`` is the
   order in which light passes the screens when the split is computed:
   birth cloud first, then the AGN screen, then the diffuse medium.
``line_tau_scale``
   ``True`` or a parameter name adds a free factor (default 1) on the
   optical depth seen by *line* channels only. ``None`` (default) adds no
   parameter.
``name``
   Default ``"dust"``, used in quantity keys.

Parameters and useful initial values
-------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 23 12 65

   * - Parameter
     - Default
     - Meaning and example choice
   * - ``dust2``
     - 0
     - Diffuse optical depth at V. Non-negative; start at 0.3 with an
       illustrative 0–4 prior.
   * - ``dust_index``
     - 0
     - Diffuse KC13 tilt or power-law exponent (also the slope of
       ``salim18`` and ``noll09``), only declared for those curves. A −1 to 0.4 interval matches the stock KC13 training domain;
       for a diffuse power law, a declining curve such as −0.7 is a useful
       initial shape rather than the default gray curve.
   * - ``dust_ratio``
     - 1
     - Birth/diffuse optical-depth ratio, only with ``birth="ratio"``.
       Non-negative; start fixed at 1 or explore 0–2. When ``dust2=0`` this
       screen vanishes regardless of the ratio.
   * - ``dust1``
     - 0
     - Independent birth optical depth, only with ``birth="dust1"``.
       Non-negative; an illustrative 0–4 prior and 0.3 initial value.
   * - ``dust1_index``
     - −1
     - Birth-screen wavelength exponent. Start fixed; no code bounds.
   * - ``dust4``
     - 0
     - Extra AGN-disk optical depth at V, added to diffuse attenuation.
       Non-negative; fix at zero initially, or explore 0–4 if nuclear colors
       constrain it. It does not attenuate the torus by default.
   * - ``dust4_index``
     - −0.8
     - Extra AGN-screen wavelength exponent. Start fixed; no code bounds.

These illustrative bounds are not enforced by the stage. Negative optical
depths amplify light and are not physical dust attenuation. For KC13 the
bump strength is tied to slope, :math:`E_b=0.85-1.9\,\mathrm{dust\_index}`;
extending far beyond the stock slope interval can yield unintended curves.
Parameters of unused screens can still be declared: keep them fixed when
their channels are absent. In as-trained emulator mode, the network's own
dust parameters and training domain must also be respected.

Two helpers replace ``dust2`` and the birth-cloud parameter with those of
other codes. ``cf00_dust_derived()`` fits the Charlot & Fall total optical
depth of young stars, ``tau_V_total``, and the diffuse fraction ``mu``, so
that ``dust2 = mu * tau_V_total`` and ``dust1 = (1 - mu) * tau_V_total``; use
it with ``birth="dust1"``. ``bagpipes_dust_derived()`` fits Bagpipes' ``Av``
(magnitudes) and ``eta``, so that ``dust2 = Av / 1.0857`` and
``dust_ratio = eta - 1``: young stars see ``eta`` times the diffuse
attenuation in total. That matches Bagpipes exactly only if the birth screen
uses the same curve as the diffuse one, whereas the default birth screen is a
power law. Both helpers are added to the model like any other component.

Custom screens and energy accounting
-------------------------------------

``Screen(tau, curve="power_law", index=None, params=(), shape={},
f_unobscured=None)`` accepts a parameter name or callable ``tau(p, xp)`` for
the V optical depth. ``index`` is a parameter name, fixed number or ``None``;
``shape`` maps the curve's other shape parameters (such as ``"R_V"`` or
``"bump"``) the same way; ``params`` declares defaults for parameters used by
the screen. A callable must use ``xp`` operations to remain differentiable.
``f_unobscured`` makes the screen non-uniform: a fraction :math:`f` of the
light passes without dust, so the transmission is
:math:`f + (1-f)\,e^{-\tau}` instead of :math:`e^{-\tau}` (Lower et al. 2022). With
:math:`f = 0` this is the uniform screen.

.. code-block:: python

   from prospect.spectral import Screen, Parameter

   dust = DustAttenuation(
       screens={"nuclear": Screen(
           "tau_nuclear", "power_law", -0.8,
           params=(Parameter("tau_nuclear", 0.3),))},
       channel_screens={"agn": ("nuclear",)},
       energy_balance=["stellar_young", "stellar_old", "neb_young", "neb_old"])

This replaces the disk's default screen mapping and restricts host dust
heating to the listed stellar and nebular channels. Choose this accounting
deliberately; omitted AGN absorption will not reappear in ``DustEmission``.
Without an explicit list, absorbed AGN light is included too.

The stage provides ``L_absorbed`` (Lsun per pixel), its parts
``L_absorbed_birth``, ``L_absorbed_agn`` and ``L_absorbed_diffuse``, and
``tau_diffuse`` (an optical-depth callable). Each absorbed luminosity is
evaluated only if a component consumes it; the dust emission models choose
one with their ``energy=`` argument (:doc:`dust_emission`). It integrates continuum over the *model grid* and
adds absorbed line luminosities. Trimming the UV can therefore bias energy
balance; :doc:`dust_emission` normalizes the emitted IR light on its own
template grid but cannot recover missing absorbed input light.
