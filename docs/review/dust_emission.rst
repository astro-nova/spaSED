Infrared dust emission: DustEmission
====================================

:py:class:`~prospect.spectral.DustEmission` re-emits ``L_absorbed`` from
:doc:`dust_attenuation` using Draine & Li (2007) templates. It mixes dust
heated at a single radiation field ``duste_umin`` with a fraction
``duste_gamma`` heated by a power-law distribution extending to
:math:`U=10^6`. ``duste_qpah`` sets the PAH mass percentage. The shape changes
with these parameters; the luminosity is determined by energy balance.

Diffuse self-absorption is included through

.. math::

   L_\nu^{\rm dust} = L_{\rm absorbed}
       \frac{S_\nu e^{-\tau_{\rm diffuse}}}
       {\int S_\nu e^{-\tau_{\rm diffuse}}\,d\nu}.

This is the closed-form re-emission solution described in :doc:`emission`,
not an independent dust-amplitude fit. Energy balance is local to each model
pixel; it assumes absorbed and re-emitted energy belong to that same pixel.

From absorbed starlight to infrared light
------------------------------------------

A large grain can approach thermal equilibrium: absorbed power balances
emitted power, and stronger illumination generally makes it hotter. A very
small grain or PAH molecule can instead be heated strongly by a single
photon, then cool before the next arrives. Its emission cannot be described
by one equilibrium temperature. PAH vibrational features contribute
structured mid-IR emission, while cooler large grains dominate farther into
the infrared [DraineLi2007]_.

This explains the three template controls. ``duste_umin`` changes the
heating of the diffuse dust; ``duste_gamma`` adds a component exposed to a
wider range of stronger fields; ``duste_qpah`` changes the abundance of the
small aromatic grains responsible for PAH features. Increasing one is not
equivalent to increasing total dust luminosity, which is already set by
the energy removed from the other channels.

.. figure:: /_static/figures/dust_emission_shapes.svg
   :alt: At equal absorbed luminosity, increasing Umin shifts the far-infrared peak to shorter wavelengths; changing PAH fraction and gamma alters mid-infrared features and warm emission.
   :width: 100%

   Actual ``DustEmission`` spectra with L_absorbed = 1 Lsun and no diffuse
   self-absorption. Unvaried shape parameters use their defaults. Curves
   use an explicit extended grid; the stock emulator ends at 30 µm.
   In a plot of νLν against log wavelength, integrated area represents
   luminosity, so redistribution of the same energy is easy to see.

Constructor settings
--------------------

.. code-block:: python

   DustEmission(table=None, channel="dust_emission", name="dust_emission")

``table``
   ``None`` loads ``dust_emission_dl07.npz``. A replacement NPZ needs
   ``wave`` (Å), ``qpah``, ``umin`` and ``S`` with shape
   ``(n_qpah, n_umin, 2, n_wave)`` for the single-field and distributed-field
   templates, in the native normalization. Optional ``meta`` holds metadata.
``channel``, ``name``
   Both default to ``"dust_emission"``. The continuum is marked already
   attenuated because self-absorption is included; do not explicitly map it
   to another host screen.

Parameters
----------

.. list-table::
   :header-rows: 1
   :widths: 23 14 20 43

   * - Parameter
     - Default
     - Supported range
     - Interpretation
   * - ``duste_umin``
     - 1
     - 0.1–25
     - Minimum starlight intensity in DL07 radiation-field units; controls
       the cooler dust component. Bilinearly interpolated with PAH fraction.
   * - ``duste_qpah``
     - 4
     - 0.47–4.58
     - PAH mass fraction in **percent**, so 4 means 4%, not 0.04%.
   * - ``duste_gamma``
     - 0.001
     - 0–1
     - Fraction in the distributed-field component, not a luminosity
       fraction or percentage. Default is 0.1% of the mixture weight.

The first two values clamp to the shipped table edges; ``duste_gamma`` is
clipped to [0, 1]. Start with all three fixed at their defaults. A few IR
bands seldom constrain all three per pixel: first test a shared shape
parameter using the relevant band coverage, while checking degeneracy with
torus light. A posterior pressed against a table edge is not evidence for
an extrapolated physical value.

Dependencies and wavelength coverage
-------------------------------------

``L_absorbed`` and ``tau_diffuse`` must be supplied, normally by
``DustAttenuation``. Zero absorbed luminosity gives zero emitted light
regardless of template shape. Do not add this emitter to the stock
as-trained emulator, which already contains dust emission.

The templates start at 1 µm, but the main dust contribution is in the IR;
check predictions rather than assuming all near-IR bands are unaffected.
The normalization uses the full native dust-template grid, while returned
spectra only cover the model grid. Adding this component to the stock
emulator does not extend its 30 µm rest-frame cutoff. Reject filters whose
throughput extends materially beyond the supported observed-frame range;
partial overlap is not a complete band prediction.

``log_dust_mass`` is provided in log10 Msun using the FSPS native-template
normalization and dust-to-hydrogen mass ratio 0.01. It is a derived quantity,
not an extra fitted mass. With no absorbed light its value is the numerical
floor, −30, rather than a measured dust mass. Its interpretation depends on
the assumed heating distribution and energy balance.

Other dust emission models
--------------------------

Four further emitters replace ``DustEmission`` in the same place. Each
normalizes its own shape :math:`S_\nu` to an absorbed luminosity exactly as
above, so the total infrared luminosity is again set by energy balance, and
each computes its spectrum only redward of ``lam_min`` (1 µm by default).

``ModifiedBlackbody(lambda0=None, energy="L_absorbed", self_absorption=False)``
   One temperature, ``dust_temp`` (K, default 35), and emissivity index
   ``dust_beta`` (1.6). Optically thin with ``lambda0=None``; otherwise the
   dust becomes optically thick at ``lambda0`` (µm). Several copies at
   different temperatures need ``rename_params``
   (:doc:`/tutorial/spectral_models`).
``Casey12(lambda0=200.0, energy="L_absorbed", self_absorption=False)``
   The far-IR modified blackbody joined to a mid-IR power law of slope
   ``alpha_mir`` (default 2) at the wavelength given by Casey (2012). It has
   no PAH features, so it describes bands near 8 µm poorly.
``TwoComponentDust(table=None)``
   A MAGPHYS-like model (da Cunha, Charlot & Elbaz 2008). The energy
   absorbed in birth clouds, ``L_absorbed_birth``, heats PAHs
   (``bc_xi_pah``), hot mid-IR dust (``bc_xi_mir``) and warm dust at
   ``bc_temp_warm``; the energy absorbed in the diffuse medium,
   ``L_absorbed_diffuse``, heats mostly cold dust (``ism_xi_cold`` at
   ``ism_temp_cold``). The warm-to-cold balance therefore follows the
   attenuation rather than being a free fraction. It always uses these two
   parts, so energy absorbed by the AGN screen is not re-emitted. The PAH
   shape is taken from the DL07 table, an approximation to MAGPHYS's.
``NDTemplateDust(table, ...)``
   Multilinear interpolation in any template grid registered in the data
   directory; each table axis becomes a parameter ``duste_<axis>``, and
   self-absorption is on by default as in ``DustEmission``.

``DustEmission`` always re-emits the total ``L_absorbed``. For
``ModifiedBlackbody``, ``Casey12`` and ``NDTemplateDust``, ``energy=`` chooses
which absorbed luminosity is re-emitted: ``"L_absorbed"`` (the default) or one of its parts,
``"L_absorbed_birth"``, ``"L_absorbed_diffuse"`` and ``"L_absorbed_agn"``
(:doc:`dust_attenuation`), or a list of them, which is summed. Two models
re-emitting different parts do not count any energy twice; two models
re-emitting the same one do. The parameter defaults and suggested ranges are
in :doc:`/tutorial/parameter_reference`.
