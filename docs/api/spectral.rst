The spectral model
==================

.. py:module:: prospect.spectral

Everything on this page is importable from ``prospect.spectral``. The
components are described in :doc:`/tutorial/spectral_models`, their physics
in :doc:`/review/stellar_emulator` and :doc:`/review/emission`, and the
framework in :doc:`/review/spectral_model`.

The model
---------

.. py:class:: SpectralModel(components, ties=None, param_ties=None, wave=None, backend="numpy")

   A per-pixel spectral model built from components.

   :param list components: Emitters, stages and derived components, with
      unique names.
   :param dict ties: Explicit sources for required quantities, keyed by
      ``"<quantity>"`` or ``"<component>.<quantity>"``; values are
      ``"param:<name>"``, ``"from:<component>"`` or a callable ``f(p, xp)``.
   :param dict param_ties: Parameters that follow others,
      ``{name: other_name}`` or ``{name: f(p, xp)}``; tied parameters are
      removed from the model's parameters.
   :param wave: Rest-frame wavelength grid in Å; by default that of the first
      component that defines one (the emulator).
   :param backend: Default array backend of :py:meth:`evaluate`,
      ``"numpy"`` or ``"jax"``.
   :raises ValueError: for unresolvable quantities, inconsistent parameter
      declarations, duplicate channels or names, or cyclic dependencies.

   .. py:attribute:: wave

      The rest-frame wavelength grid (Å).

   .. py:attribute:: line_wave

      The union line list (Å), sorted.

   .. py:attribute:: parameters
                     tied_parameters

      Ordered dicts of :py:class:`Parameter` declarations.

   .. py:method:: evaluate(params, n_pix=None, xp=None, return_channels=False)

      Evaluate every pixel.

      :param dict params: Parameter values; scalars are shared, arrays of
         ``n_pix`` (or ``n_pix * N``) values are per pixel.
      :param int n_pix: Number of pixels (inferred if omitted).
      :param xp: ``numpy`` or ``jax.numpy``, overriding the backend.
      :param bool return_channels: Also return each channel after all stages.
      :returns: A :py:class:`SpectralOutput`.

   .. py:method:: spectrum(params, n_pix=None, line_sigma_kms=100.0, wave=None)

      Numpy only: the linear :math:`L_\nu` (L☉/Hz) with lines drawn as
      Gaussians of the given width, for plotting. Returns ``(wave, lnu)``.

   .. py:method:: scene_configs(spatial=(), free=None, init=None, extra_shared=None)

      Split the parameters into ``(shared_config, spatial_config)`` for
      :py:class:`~prospect.models.jax_scene_model.JaxSceneModel`.

      :param spatial: Names of parameters that vary per pixel.
      :param dict free: ``{name: prior}`` of parameters to fit.
      :param dict init: ``{name: value}`` of starting or fixed values.
      :param dict extra_shared: Extra shared specifications to merge in.
      :raises KeyError: for unknown or tied names.
      :raises ValueError: for a required parameter without a value, or a
         scene-wide parameter listed as spatial.

   .. py:method:: describe()

      A text summary: evaluation order, channels, quantity links, screens and
      every parameter with its default and users.

   .. py:method:: parameter_table()

      A list of dicts (name, n, shared, default, units, doc, used_by).

   .. py:method:: config_template()

      Prospector-style specifications of every parameter, all fixed at their
      defaults.

   .. py:method:: infer_n_pix(params)

      The number of pixels implied by the sizes of the parameters.

   .. py:method:: get_galaxy_spectrum(**params)
                  get_galaxy_elines()

      The ``sps`` interface of 1D Prospector: rest-frame :math:`L_\nu` and line
      luminosities per solar mass formed.

   .. py:property:: has_lines

      Whether any component produces lines.

.. py:class:: SpectralOutput

   The result of :py:meth:`SpectralModel.evaluate`.

   .. py:attribute:: wave

      Rest-frame wavelengths (Å).

   .. py:attribute:: lnu
                     ln_lnu

      Total continuum :math:`L_\nu` in L☉/Hz, absolute, shape
      ``(n_pix, n_wave)``, and its logarithm.

   .. py:attribute:: line_wave
                     line_lum

      The union line list (Å) and the line luminosities in L☉,
      ``(n_pix, n_lines)`` (None without lines).

   .. py:attribute:: channels

      Per-channel arrays (with ``return_channels``).

   .. py:attribute:: quantities

      All provided quantities, keyed ``"<component>.<quantity>"``.

.. py:function:: as_spectral_model(sps, backend=None)

   Return ``sps`` if it is a :py:class:`SpectralModel`, or wrap a legacy
   emulator basis in one.

Stellar emission
----------------

.. py:class:: SpeculatorContinuum(model_dir=None, inputs=None, n_inputs=14, output_units="ln_maggies_10pc", submodels=SUBMODELS, wave_range=None, mass_param="auto", sfh="continuity_zred", baked_dust_curve="kc13", attenuated=True, channel="stellar", forward=None, wave=None, intrinsic=False, young_split=True, young_table=None, nebular_continuum_table=None, fixed_inputs=None, max_resolution=None, name="stellar")

   The stellar continuum from speculator networks (emitter).

   :param str model_dir: Directory containing the sub-network folders
      (``100_400``, ``400_1100``, ``1100_30000``), each with ``model.pkl``.
   :param inputs: A list of ``EmulatorInput`` mapping parameters to network
      inputs; default ``PROSPECTOR_ALPHA_INPUTS``.
   :param output_units: ``"ln_maggies_10pc"`` (the stock networks),
      ``"ln_Lnu"`` or ``"ln_Llambda"``, per M☉ formed.
   :param wave_range: Keep only rest wavelengths in ``(lo, hi)`` Å.
   :param mass_param: ``"auto"`` (``logmass`` or ``mass``), ``"logmass"`` or
      ``"mass"``.
   :param sfh: ``"continuity_zred"``, a callable ``f(p, xp)`` returning
      ``sfr_young``, or None.
   :param bool attenuated: Whether the network output includes dust.
   :param bool intrinsic: Pin the dust and torus inputs to zero and provide
      the dust-free stars only.
   :param bool young_split: With ``intrinsic``, split into ``stellar_young``
      and ``stellar_old`` at 10 Myr.
   :param dict fixed_inputs: Network inputs pinned to constants.
   :param float max_resolution: Bin the output to bins no narrower than
      :math:`\lambda/R`, folded into the PCA basis.

   Channels: ``stellar``, or ``stellar_young`` and ``stellar_old`` (intrinsic
   with split), or ``stellar_nosplit``. Provides ``mass_formed``,
   ``ln_L5500``, ``ln_L5500_intrinsic``, ``logzsol``, ``sfr_young`` and, in
   intrinsic mode, ``L_bol_star``.

   .. py:method:: from_basis(basis, **kwargs)
      :classmethod:

      Wrap a legacy ``JaxSpeculatorBasis`` with its own forward pass.

.. py:class:: YoungStars(table=None, channel="stellar_young", name="young_stars")

   Stars younger than 10 Myr, :math:`\mathrm{SFR}_{[0,10)} \times Y(\lambda;
   Z_*)`, from an FSPS table (emitter). Requires ``sfr_young`` and
   ``logzsol``; provides ``L_bol_young``.

.. py:class:: ContinuitySFH(nbins=7, agebins="zred", name="continuity_sfh")

   A derived component providing ``sfr_young`` and ``mass_formed`` from
   ``logmass``, ``logsfr_ratios`` and ``zred``, for emitters that do not
   provide them.

Nebular emission
----------------

.. py:class:: NebularLines(table=None, lines=None, exclude=None, gas_logz="gas_logz", gas_logu="gas_logu", gas_logu_default=-2.0, channels=("neb_young", "neb_old"), name="nebular_lines")

   Nebular lines, :math:`L = \mathrm{SFR}_w \times \Lambda_w(Z_*, Z_{\rm gas},
   U)` for the windows 0–10 and 10–20 Myr (emitter). Requires ``sfr_young``
   and ``logzsol``.

   :param lines: Keep only these FSPS line names.
   :param exclude: Drop these line names, e.g. ``["Ly-alpha 1215"]``.
   :param str gas_logz: Name of the gas-metallicity parameter, which can be
      changed to decouple the lines from the emulator's ``gas_logz``.
   :param str gas_logu: Name of the ionisation-parameter parameter.

.. py:class:: NebularContinuum(table=None, gas_logz="gas_logz", gas_logu="gas_logu", gas_logu_default=-2.0, n_components=12, channels=("nebc_young", "nebc_old"), name="nebular_continuum")

   The nebular continuum, from an SVD-compressed FSPS table (emitter). Only
   for stellar emitters that do not already include it.

.. py:class:: NebularTable(path=None)

   A nebular table (``.npz``) with axes ``logzsol``, ``gas_logz``,
   ``gas_logu`` and the two windows.

Dust
----

.. py:class:: DustAttenuation(curve="kc13", birth="ratio", channel_screens=None, screens=None, energy_balance=None, name="dust")

   Attenuation by FSPS-style screens (stage). Provides ``L_absorbed`` and
   ``tau_diffuse``.

   :param curve: The diffuse curve, a key of ``CURVES``: ``"kc13"``,
      ``"calzetti"``, ``"power_law"`` or ``"reddy"``.
   :param birth: ``"ratio"`` (``dust1 = dust_ratio * dust2``) or ``"dust1"``.
   :param dict channel_screens: Overrides of ``DEFAULT_CHANNEL_SCREENS``,
      channel → tuple of screen names.
   :param dict screens: Extra or replacement :py:class:`Screen` definitions.
   :param energy_balance: Channels counted in ``L_absorbed`` (default: all
      attenuated channels).

.. py:class:: Screen(tau, curve="power_law", index=None, params=())

   One attenuating screen: ``tau`` is a parameter name or a callable
   ``f(p, xp)`` for :math:`\tau_V`, ``curve`` a key of ``CURVES``, ``index`` a
   parameter name or constant, and ``params`` extra parameter declarations.

.. py:data:: CURVES

   ``{name: (k(wave, index, xp), uses_index)}`` for the attenuation curves.

.. py:data:: DEFAULT_CHANNEL_SCREENS

   The default channel → screens mapping.

.. py:function:: curve_tau(curve, wave, tau_v, index, xp)

   :math:`\tau(\lambda)` for per-pixel :math:`\tau_V`, shape
   ``(n_pix, n_wave)``.

.. py:class:: DustEmission(table=None, channel="dust_emission", name="dust_emission")

   Draine & Li (2007) dust emission normalised by energy balance, with
   self-absorption in closed form (emitter). Requires ``L_absorbed`` and
   ``tau_diffuse``; provides ``log_dust_mass``. Parameters ``duste_umin``,
   ``duste_qpah``, ``duste_gamma``.

AGN
---

.. py:class:: AGNTorus(normalization="absolute", table=None, channel="agn_torus", name="agn_torus")

   The Nenkova et al. (2008) torus as in FSPS (emitter). ``normalization`` is
   ``"absolute"`` (``log_ltorus``) or ``"fagn"`` (``fagn`` × ``L_bol_star``);
   parameter ``agn_tau``.

.. py:class:: AGNDisk(normalization="absolute", template="temple21", amplitude="linear", channel="agn", name="agn_disk")

   Accretion-disk continuum (emitter). ``normalization`` is ``"absolute"``
   (``log_lagn_5500``) or ``"galaxy_5500"`` (``fagn_bbb``, or
   ``log_fagn_bbb`` with ``amplitude="log"``); ``template`` is
   ``"temple21"`` or ``"powerlaw"`` (``agn_alpha_nu``). Provides
   ``agn_log_l5500``.

.. py:class:: AGNLines(normalization="absolute", lines=None, channel="agn_lines", name="agn_lines")

   AGN narrow lines with the Richardson et al. (2014) ratios (emitter).
   ``normalization`` is ``"absolute"`` (``log_lhbeta_agn``), ``"mass"``
   (``agn_elum``) or ``"disk"`` (``log_hbeta_to_l5500``).

.. py:data:: RICHARDSON14_LINES

   The default line list: ``(FSPS name, vacuum wavelength, ratio to Hβ)``.

IGM
---

.. py:class:: IGMAbsorption(channels=None, name="igm")

   Madau (1995) IGM absorption (stage), scaled by ``igm_factor``; by default
   applied to every channel not flagged as pre-attenuated.

.. py:function:: madau95_tau(wave_rest, zred, xp=numpy)

   The Madau (1995) optical depth at rest wavelengths for a source at
   ``zred``.

Parameters and quantities
-------------------------

.. py:function:: param_quantity(quantity, param, log=False, default=0.0, units="", doc="")

   A derived component that turns a parameter into a quantity, e.g.
   ``param_quantity("sfr_young", "log_sfr_young", log=True)`` with
   ``ties={"sfr_young": "from:log_sfr_young"}``.

.. py:class:: Derived(func, parameters=(), requires=(), outputs_params=(), outputs_quantities=(), name=None)

   A component computing parameters or quantities with ``func(p, q, xp) ->
   dict``.

Star formation history and cosmology
------------------------------------

.. py:function:: zred_to_agebins(zred, nbins, xp=numpy, first_bins=PROSPECTOR_ALPHA_AGEBINS, tbinmax_frac=0.85)

   Prospector-α age bins (log10 yr), shape ``(nbins, 2)``.

.. py:function:: continuity_ln_sfrs(logmass, logsfr_ratios, agebins, xp=numpy, clip=10.0)

   ln SFR (M☉/yr) in every bin of a continuity SFH, vectorised over pixels.

.. py:function:: window_sfrs(ln_sfr_bins, agebins, xp=numpy, windows=YOUNG_WINDOWS_YR)

   Mean SFR in each window from piecewise-constant bin SFRs.

.. py:function:: continuity_sfr_young(logmass, logsfr_ratios, zred, xp=numpy, agebins="zred", first_bins=PROSPECTOR_ALPHA_AGEBINS)

   ``sfr_young``, shape ``(n_pix, 2)``, for a continuity SFH.

.. py:data:: YOUNG_WINDOWS_YR
             PROSPECTOR_ALPHA_AGEBINS

   The windows [0, 10) and [10, 20) Myr, and the first two Prospector-α bins.

.. py:function:: luminosity_distance_mpc(z, xp=numpy, n_steps=101)
                 age_of_universe_yr(z, xp=numpy)

   Flat ΛCDM (WMAP9) luminosity distance and age, written for numpy or JAX.

The emulator's building blocks
------------------------------

.. py:data:: PROSPECTOR_ALPHA_INPUTS

   The 14-input map of the stock networks, as ``EmulatorInput(name, index,
   transform, default, units, doc)`` entries.

.. py:data:: INTRINSIC_FIXED_INPUTS

   The inputs pinned in intrinsic mode: ``dust2 = 0``, ``dust_index = 0``,
   ``dust_ratio = 0``, ``fagn = 1e-5``, ``agn_tau = 20``.

.. py:data:: LN_MAGGIES_10PC_OFFSET

   :math:`\ln(L_\odot/(4\pi(10\,{\rm pc})^2)/3631\,{\rm Jy}) = 29.8117`, the
   offset between the stock networks' output and :math:`\ln L_\nu`.

.. py:function:: load_speculator_weights(filename)

   Read a speculator ``model.pkl`` without TensorFlow.

.. py:function:: speculator_forward(theta, w, xp)

   The network's forward pass for any backend.

Writing components
------------------

.. py:class:: Component(name=None)
              Emitter(name=None)
              Stage(name=None)

   Base classes. A component sets ``parameters``, ``requires``,
   ``optional_requires``, ``provides`` and (emitters) ``channels``, may
   implement ``setup(model)``, and implements ``__call__(p, q, ctx, xp)``
   returning an :py:class:`Output`. ``const(key, xp)`` caches numpy
   constants for the backend. Emitters with line channels implement
   ``line_wavelengths(channel)``.

.. py:class:: Parameter(name, default=None, units="", doc="", n=1, shared=False)

   A parameter declaration; ``default=None`` means required and
   ``default=OPTIONAL`` that it may be absent.

.. py:class:: ChannelInfo(kind, attenuated)

   ``kind`` is ``"continuum"`` or ``"lines"``; ``attenuated`` says whether dust
   is already applied.

.. py:class:: Output(continuum={}, lines={}, quantities={}, params={}, continuum_lin={})

   What a component returns: continuum channels as :math:`\ln L_\nu`
   (``continuum``) or linear :math:`L_\nu` (``continuum_lin``), line channels,
   quantities, and parameter overrides.

.. py:function:: matmul(a, b, xp)

   ``a @ b``, at full float32 precision on JAX.

.. py:function:: backend_const(x, xp)

   Convert a numpy constant for the backend, safely outside traced code.

.. py:data:: OPTIONAL
             LN10
             LN_FLOOR

   The optional-parameter sentinel, :math:`\ln 10`, and the floor of
   log-luminosities (−80).

Building the data tables
------------------------

``prospect.spectral.build_tables`` (python-fsps and ``$SPS_HOME`` required)
builds the shipped tables: ``build_nebular_table``, ``build_young_star_table``,
``build_dust_emission_table``, ``build_torus_table`` and
``compress_nebular_continuum``. The script
``prospector2D/scripts/build_spectral_tables.py`` runs them all:

.. code-block:: bash

   SPS_HOME=/path/to/fsps python scripts/build_spectral_tables.py            # all tables
   SPS_HOME=/path/to/fsps python scripts/build_spectral_tables.py --only dust torus
