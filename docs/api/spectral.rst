The spectral model
==================

.. py:module:: spased.spectral

Everything on this page is importable from ``spased.spectral``. The
components are described in :doc:`/guide/spectral/index`, their physics
in :doc:`/technical/model/stellar_emulator` and :doc:`/technical/model/emission`, and the
framework in :doc:`/technical/model/spectral_model`.
The :doc:`/guide/spectral/index` pages describe constructor options,
parameter ranges and fitting choices for each component.

The model
---------

.. py:class:: ModelComponents(components, ties=None, param_ties=None, wave=None, backend="numpy")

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

   .. py:method:: evaluate(params, n_pix=None, xp=None, return_channels=False, dustfree=False)

      Evaluate every pixel.

      :param dict params: Parameter values; scalars are shared, arrays of
         ``n_pix`` (or ``n_pix * N``) values are per pixel.
      :param int n_pix: Number of pixels (inferred if omitted).
      :param xp: ``numpy`` or ``jax.numpy``, overriding the backend.
      :param bool return_channels: Also return each channel after all stages.
      :param bool dustfree: Also return each channel without dust attenuation
         (``dustfree_channels``): every stage's change is applied as its
         ratio new / old except a stage's with ``attenuates_dust``
         (:py:class:`DustAttenuation`); other stages still apply.
      :returns: A :py:class:`SpectralOutput`.

   .. py:method:: spectrum(params, n_pix=None, line_sigma_kms=100.0, wave=None)

      Numpy only: the linear :math:`L_\nu` (L☉/Hz) with lines drawn as
      Gaussians of the given width, for plotting. Returns ``(wave, lnu)``.

   .. py:method:: scene_configs(spatial=(), free=None, init=None, extra_shared=None)

      Split the parameters into ``(shared_config, spatial_config)`` for
      :py:class:`~spased.models.jax_scene_model.Model`.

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

   The result of :py:meth:`ModelComponents.evaluate`.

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

   .. py:attribute:: dustfree_channels

      Per-channel arrays without dust attenuation, linear (with
      ``dustfree``).

   .. py:attribute:: quantities

      All provided quantities, keyed ``"<component>.<quantity>"``.

.. py:function:: as_spectral_model(sps, backend=None)

   Return ``sps`` if it is a :py:class:`ModelComponents`, or wrap a legacy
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

Stars from FSPS tables
----------------------

.. py:class:: SSPStars(table=None, basis="bins", sfh=None, zinterp="reference", max_resolution=None, t_esc_yr=1e7, mass_param="auto", expect=None, n_t=3000, sps_kwargs=None, agebins=None, zred=None, auto_build=True, name="stellar")

   The stellar continuum as a weighted sum of precomputed FSPS spectra
   (emitter): one dense ``(n_pix, n_cols) @ (n_cols, n_wave)`` product per
   channel. Channels ``stellar_young`` and ``stellar_old`` (split at
   ``t_esc_yr``). Provides ``mass_formed``, ``logzsol``, ``sfr_young``,
   ``L_bol_star``, ``ln_L5500``, ``ln_L5500_intrinsic``, ``mass_surviving``
   and, for ``basis="ssp"``, ``Q_H`` (log10 photons/s).

   :param str table: A table name in ``$SPASED_DATA`` or a path. If omitted,
      the table built with ``sps_kwargs`` (and ``agebins``/``zred`` for
      ``bins``) is looked up in the index and, with ``auto_build``, built.
   :param basis: ``"bins"`` (FSPS spectra of unit mass in fixed age bins,
      exact ``FastStepBasis`` parity, fixed ``zred``) or ``"ssp"`` (every FSPS
      SSP, any SFH, free ``zred`` allowed).
   :param sfh: A :py:class:`BinSFH` for ``bins`` (default
      ``ContinuityBins``) or a :py:class:`ParametricSFH` for ``ssp``.
   :param zinterp: ``"reference"`` (FSPS's ``zcontinuous=1`` rule: linear in
      flux between nodes in log Z, extrapolating outside) or ``"mdf"`` (a
      Gaussian metallicity distribution of width ``logzsol_sigma``).
   :param max_resolution: Average the tables into bins of at least
      :math:`\lambda/R`.
   :param dict expect: Metadata the table must have, e.g. ``{"imf_type": 1}``.

.. py:function:: zinterp_weights(logzsol, nodes, xp)

   FSPS's metallicity interpolation weights, shape ``(n_pix, n_Z)``.

.. py:function:: mdf_weights(logzsol, sigma, nodes, xp)

   Gaussian metallicity-distribution weights on the nodes.

Star formation histories (``spased.spectral.sfh``) are plain objects passed
to :py:class:`SSPStars`, which declares their parameters.

.. py:class:: BinSFH

   Base of bin SFHs: ``fractions(p, agebins, xp)`` returns the mass
   fraction in each bin, shape ``(n_pix, n_bins)``.

.. py:class:: ContinuityBins(nbins=7)

   Continuity SFH, parameter ``logsfr_ratios`` (``nbins - 1`` per pixel).

.. py:class:: DirichletBins(nbins=7)

   Dirichlet SFH, parameter ``z_fraction``, Prospector's
   ``zfrac_to_masses`` transform.

.. py:class:: ParametricSFH

   Base of SFHs on the SSP basis: ``ln_sfr(t_lb, p, t_univ, xp)`` on a
   lookback-time grid, or ``weights(p, t_lb, H, W, t_univ, xp)`` returning the
   mass fraction per SSP age and ``sfr_young`` per unit mass. ``bind(logage)``
   is called by :py:class:`SSPStars`.

.. py:class:: BinnedSFH(agebins="zred", bins=None, nbins=7, first_bins=PROSPECTOR_ALPHA_AGEBINS, n_t=6000)

   A :py:class:`BinSFH` in any age bins on the SSP basis. ``agebins`` is
   ``"zred"`` (the Prospector-α bins of the current redshift), a fixed
   ``(n_bins, 2)`` array of log10-year edges, or a callable ``f(p, xp)``.
   Each bin's mass is spread over the SSPs by exact integration.

   .. py:method:: edges(p, xp)

      The bin edges for parameters ``p``.

.. py:class:: ExponentialSFH()
.. py:class:: DelayedTauSFH()

   :math:`e^{-t/\tau}` and :math:`t e^{-t/\tau}`, parameters ``tage`` and
   ``tau`` (Gyr).

.. py:class:: ConstantSFH()

   Constant since ``tage`` (Gyr) ago.

.. py:class:: BurstSFH()

   One burst ``burst_logage`` (log10 yr) ago.

.. py:class:: DoublePowerLawSFH()

   :math:`[(t/\tau)^\alpha + (t/\tau)^{-\beta}]^{-1}` in time since the Big
   Bang, parameters ``dpl_tau`` (Gyr), ``dpl_alpha``, ``dpl_beta``.

.. py:class:: LogNormalSFH()

   :math:`t^{-1} \exp[-(\ln t - T_0)^2 / 2\tau^2]` in time since the Big
   Bang (Gyr), parameters ``lognorm_t0``, ``lognorm_tau``.

.. py:function:: age_grid_weights(ssp_logage, t_max_yr=None, n_t=3000, windows=YOUNG_WINDOWS_YR)

   Integration matrices of the parametric SFHs on a fine time grid.

.. py:function:: ssp_share(t, ssp_logage)

   Each SSP's share of lookback times ``t`` (linear in log age, FSPS's rule).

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

.. py:class:: DustAttenuation(curve="kc13", birth="ratio", channel_screens=None, screens=None, energy_balance=None, screen_buckets=None, bucket_order=("birth", "agn", "diffuse"), line_tau_scale=None, name="dust")

   Attenuation by FSPS-style screens (stage). Provides ``L_absorbed``, its
   parts ``L_absorbed_birth``, ``L_absorbed_diffuse``, ``L_absorbed_agn``
   (which sum to it; each computed only when used) and ``tau_diffuse``.

   :param curve: The diffuse curve, a key of ``CURVES``: ``"kc13"``,
      ``"calzetti"``, ``"power_law"``, ``"reddy"``, ``"salim18"``,
      ``"noll09"``, ``"ccm89"``, ``"f99"``, ``"g03_smc"``, ``"g03_lmc"`` or
      ``"temple21_qso"`` (QSOGen's quasar extinction curve, for the AGN
      screen: ``Screen("dust4", "temple21_qso")``).
      Its shape parameters become ``dust_index`` or ``dust_<name>``.
   :param dict screen_buckets: Screen → ``L_absorbed_*`` part, for custom
      screens.
   :param tuple bucket_order: The order in which light crosses the screens
      when the absorbed energy is split.
   :param line_tau_scale: ``True`` (parameter ``line_tau_scale``) or a
      parameter name: scales the optical depth of line channels.
   :param birth: ``"ratio"`` (``dust1 = dust_ratio * dust2``) or ``"dust1"``.
   :param dict channel_screens: Overrides of ``DEFAULT_CHANNEL_SCREENS``,
      channel → tuple of screen names.
   :param dict screens: Extra or replacement :py:class:`Screen` definitions.
   :param energy_balance: Channels counted in ``L_absorbed`` (default: all
      attenuated channels).

.. py:class:: Screen(tau, curve="power_law", index=None, params=(), shape={}, f_unobscured=None)

   One attenuating screen: ``tau`` is a parameter name or a callable
   ``f(p, xp)`` for :math:`\tau_V`, ``curve`` a key of ``CURVES``, ``index`` a
   parameter name or constant, ``shape`` the curve's other shape parameters
   (name → parameter name or constant), ``params`` extra parameter
   declarations, and ``f_unobscured`` the fraction of light the screen does
   not cover (transmission :math:`f + (1-f)e^{-\tau}`).

.. py:data:: CURVES

   ``{name: (k(wave, shape, xp), {shape_param: default})}`` for the
   attenuation curves.

.. py:data:: DEFAULT_CHANNEL_SCREENS

   The default channel → screens mapping.

.. py:function:: curve_tau(curve, wave, tau_v, index, xp, shape=None)

   :math:`\tau(\lambda)` for per-pixel :math:`\tau_V`, shape
   ``(n_pix, n_wave)``.

.. py:function:: cf00_dust_derived(tau_v_total="tau_V_total", mu="mu", input="tau_v", name="cf00_mu")

   A derived component: ``dust2 = mu * tau_V_total``,
   ``dust1 = (1 - mu) * tau_V_total`` (use with ``birth="dust1"``).

.. py:function:: bagpipes_dust_derived(type="Calzetti", av="Av", eta="eta", n="n", delta="delta", bump="B", name="bagpipes_dust")

   A derived component mapping Bagpipes' dust parameters: ``dust2 = Av/1.0857``
   and ``dust_ratio = eta - 1`` (young stars see ``eta * Av`` in total), plus
   the slope and bump for ``"CF00"`` and ``"Salim"``. Exact when the birth
   screen uses the diffuse curve.

.. py:class:: DustEmission(table=None, channel="dust_emission", name="dust_emission")

   Draine & Li (2007) dust emission normalised by energy balance, with
   self-absorption in closed form (emitter). Requires ``L_absorbed`` and
   ``tau_diffuse``; provides ``log_dust_mass``. Parameters ``duste_umin``,
   ``duste_qpah``, ``duste_gamma``.

The following models are also energy-balanced: ``energy`` names the
absorbed luminosity they re-emit (one quantity or a tuple, summed), and
``self_absorption=True`` applies the closed-form re-absorption by the diffuse
screen.

.. py:class:: ModifiedBlackbody(lambda0=None, energy="L_absorbed", self_absorption=False, lam_min=1e4, channel="dust_mbb", name="dust_mbb")

   :math:`\nu^\beta B_\nu(T)` (optically thin) or
   :math:`(1 - e^{-(\lambda_0/\lambda)^\beta}) B_\nu(T)` with ``lambda0`` in
   µm. Parameters ``dust_temp`` (K), ``dust_beta``.

.. py:class:: Casey12(lambda0=200.0, energy="L_absorbed", self_absorption=False, lam_min=1e4, channel="dust_casey", name="dust_casey")

   Casey (2012): a modified blackbody plus a mid-IR power law joined at
   :math:`\lambda_c(\alpha, T)`. Parameters ``dust_temp``, ``dust_beta``,
   ``alpha_mir``.

.. py:class:: TwoComponentDust(table=None, lam_min=1e4, channel="dust_2comp", name="dust_2comp")

   MAGPHYS-like (da Cunha et al. 2008): ``L_absorbed_birth`` → PAH, hot
   mid-IR and warm dust; ``L_absorbed_diffuse`` → cold dust with fixed PAH,
   hot and warm shares. Parameters ``bc_xi_pah``, ``bc_xi_mir``,
   ``bc_temp_warm``, ``ism_xi_cold``, ``ism_temp_cold``.

.. py:class:: NDTemplateDust(table, params=None, prefix="duste_", defaults=None, mix_axis=None, mix_param="duste_gamma", energy="L_absorbed", self_absorption=True, channel="dust_emission", name="dust_emission")

   Any ``nd_template`` table, interpolated multilinearly over its axes
   (parameters ``prefix + axis``); ``mix_axis`` names a two-entry axis
   mixed linearly with ``mix_param``.

.. py:function:: ln_planck_nu(wave, T, xp)

   :math:`\ln B_\nu(T)` up to a constant, safe in float32.

AGN
---

.. py:class:: AGNTorus(normalization="absolute", table=None, channel="agn_torus", name="agn_torus")

   The Nenkova et al. (2008) torus as in FSPS (emitter). ``normalization`` is
   ``"absolute"`` (``log_ltorus``), ``"fagn"`` (``fagn`` × ``L_bol_star``) or
   ``"disk"`` (``agn_cf`` × ``agn_lbol_disk``); parameter ``agn_tau``.

.. py:class:: AGNTorusTable(table, normalization="disk", axis_params=None, channel="agn_torus", name="agn_torus")

   A torus from an ``nd_template`` table (e.g. SKIRTOR, built by
   ``builders.agn.build_skirtor_table``), interpolated over its axes
   (parameters ``agn_<axis>``); normalisations as :py:class:`AGNTorus`.

.. py:class:: AGNDisk(normalization="absolute", template="temple21", amplitude="linear", break_wave=5000.0, channel="agn", name="agn_disk")

   Accretion-disk continuum (emitter). ``normalization`` is ``"absolute"``
   (``log_lagn_5500``) or ``"galaxy_5500"`` (``fagn_bbb``, or
   ``log_fagn_bbb`` with ``amplitude="log"``); ``template`` is
   ``"temple21"``, ``"powerlaw"`` (``agn_alpha_nu``) or
   ``"broken_powerlaw"`` (``agn_alpha_lam_blue``, ``agn_alpha_lam_red``,
   :math:`L_\lambda` slopes either side of ``break_wave``). Provides
   ``agn_log_l5500`` and, when used, ``agn_lbol_disk``.

.. py:class:: AGNLines(normalization="absolute", lines=None, channel="agn_lines", name="agn_lines")

   AGN narrow lines with the Richardson et al. (2014) ratios (emitter).
   ``normalization`` is ``"absolute"`` (``log_lhbeta_agn``), ``"mass"``
   (``agn_elum``) or ``"disk"`` (``log_hbeta_to_l5500``).

.. py:data:: RICHARDSON14_LINES

   The default line list: ``(FSPS name, vacuum wavelength, ratio to Hβ)``.

.. py:class:: AGNBroadLines(normalization="disk", lines=None, baldwin=False, baldwin_pivot=10.0, width="agn_blr_fwhm", channel="agn_broad", name="agn_broad")

   Broad lines with fixed ratios (emitter). ``normalization`` is ``"disk"``
   (``log_lhbeta_broad_to_l5500``, requires ``agn_log_l5500``) or
   ``"absolute"`` (``log_lhbeta_broad``); ``baldwin=True`` adds
   ``agn_baldwin_beta``. ``width`` is a shared FWHM parameter (km/s) or a
   fixed value. Channel ``agn_broad`` has the disk's screens by default.

.. py:data:: VANDENBERK01_BROAD_LINES

   ``(name, vacuum wavelength, ratio to broad Hβ)`` from the Vanden Berk et
   al. (2001) composite.

.. py:function:: bl_nl_param(normalization="disk", ratio="log_bl_nl", name="bl_nl")

   A derived component that fits ``log_bl_nl``, the log ratio of broad to
   narrow Hβ, in place of the broad normalisation.

.. py:class:: AGNBalmerContinuum(T_e=15000.0, tau_be=1.0, channel="agn_balmer", name="agn_balmer")

   The Balmer continuum below 3646 Å (Grandi 1982), parameter
   ``log_balmer_to_l5500``.

.. py:class:: AGNFeII(table, width="agn_blr_fwhm", channel="agn_feii", name="agn_feii")

   An Fe II template (built by ``builders.agn.build_feii_template``)
   broadened by ``agn_blr_fwhm``, parameter ``log_lfeii_to_l5500``.

.. py:class:: QSOGenAGN(lines=True, hot_dust=True, narrow_lines=True, line_scaling="ew", M_i=None, emline_type=None, table=None, channel="agn", name="qsogen")

   The QSOGen quasar SED (Temple et al. 2021) in one channel (emitter):
   power law (``agn_alpha_nu_blue``, ``agn_alpha_nu_red``), hot-dust
   blackbody (``agn_tbb``, ``agn_bbnorm``) and the line templates
   (``agn_line_scale``, ``agn_scal_halpha``, ``agn_scal_lya``,
   ``agn_scal_nlr``), amplitude ``log_lagn_5500`` of the pre-line continuum.
   Line type from QSOGen's :math:`M_i(z)` table at the shared ``zred``, or a
   fixed ``M_i``. Zero outside 979.3–30 000 Å (``valid_wave``). Provides
   ``agn_log_l5500`` and ``agn_lbol_disk`` (power law only, analytic). Refuses
   ``AGNDisk`` and, with ``lines=True``, ``AGNBroadLines``, ``AGNFeII``,
   ``AGNBalmerContinuum`` and (unless ``narrow_lines=False``) ``AGNLines``.
   Guide: :doc:`/guide/spectral/agn/qsogen`.

.. py:class:: AGNScatteredLight(source_channels=("agn",), channel="agn_scattered", fraction="log", name="agn_scattered")

   Scattered quasar light (Stepney et al. 2024) (stage): ``10**log_agn_f_scat``
   (or ``agn_f_scat`` with ``fraction="linear"``) times
   the pixel's intrinsic (pre-dust) AGN continuum channels, grey, in channel
   ``agn_scattered``, which no dust screen attenuates by default. Strictly
   co-spatial with the AGN. Must precede every other stage; continuum source
   channels only. Guide: :doc:`/guide/spectral/agn/qsogen`.

.. py:function:: qsogen_table(path=None)

   ``(arrays, meta)`` of the QSOGen table (default: the shipped
   ``spased/sources/agn_data/agn_qsogen_t21.npz``, built by ``builders.agn.build_qsogen_table``).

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

   .. py:method:: rename_params(mapping)

      Expose this component's parameters under new names (``{old: new}``),
      so two copies of a component do not share parameters. ``__call__`` is
      unchanged. Returns the component.

.. py:class:: Parameter(name, default=None, units="", doc="", n=1, shared=False)

   A parameter declaration; ``default=None`` means required and
   ``default=OPTIONAL`` that it may be absent.

.. py:class:: ChannelInfo(kind, attenuated, width=None)

   ``kind`` is ``"continuum"`` or ``"lines"``; ``attenuated`` says whether dust
   is already applied. ``width`` (lines only) is ``None`` (delta functions), a
   fixed FWHM in km/s, or the name of a shared parameter holding it; lines
   with a width are Gaussians in the filter projection.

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

``spased.spectral.build_tables`` (python-fsps and ``$SPS_HOME`` required)
builds the shipped tables: ``build_nebular_table``, ``build_young_star_table``,
``build_dust_emission_table``, ``build_torus_table`` and
``compress_nebular_continuum``. The script
``scripts/build_spectral_tables.py`` runs them all:

.. code-block:: bash

   SPS_HOME=/path/to/fsps python scripts/build_spectral_tables.py            # all tables
   SPS_HOME=/path/to/fsps python scripts/build_spectral_tables.py --only dust torus

``spased.spectral.builders`` builds the larger tables into ``$SPASED_DATA``;
``scripts/build_spased_data.py`` is its command line
(``prospector-alpha``, ``ssp``, ``bins``, ``nebular``, ``verify``, ``feii``,
``skirtor``, ``qsogen``, ``list``, ``reindex``).

``builders.fsps``: ``build_fsps_ssp_grid``, ``build_fsps_bin_basis``,
``build_prospector_alpha_basis``, ``build_fsps_nebular_tables``,
``build_all_prospector_alpha``; ``resolve_ssp_grid``, ``resolve_bin_basis``,
``resolve_nebular`` (find by build parameters, build on a miss); and the
server checks ``verify_bin_basis`` and ``check_node_equivalence``.
``builders.agn``: ``build_feii_template``, ``build_skirtor_table``,
``build_qsogen_table`` (the shipped QSOGen table, from a QSOGen checkout).
``builders.ssp_grid``: ``save_ssp_grid``, an SSP table from another library.

.. py:currentmodule:: spased.spectral.builders.ssp_grid

.. py:function:: save_ssp_grid(name, wave, Z, ages_yr, spec, mass_surviving, *, zsol, imf_type, libraries, spec_units="llam", overwrite=False, meta=None)

   Write an ``fsps_ssp_grid`` table (``$SPASED_DATA/fsps_ssp/<name>.npz``)
   from any population-synthesis library, for
   ``SSPStars(table=name, basis="ssp")``. ``Z`` is the absolute metallicity
   of each SSP set, stored as ``log10(Z / zsol)``; ``ages_yr`` in years
   (ages ≤ 0 are dropped); ``spec`` of shape ``(n_Z, n_age, n_wave)`` per
   M☉ formed, in L☉/Å (``spec_units="llam"``) or L☉/Hz (``"lnu"``);
   ``mass_surviving`` the living-plus-remnant mass per M☉ formed;
   ``imf_type`` in FSPS's codes (1 = Chabrier). ``lbol`` and ``log_qh``
   are computed from the spectra. The table has no ``meta["build"]``, so
   the FSPS look-up by build parameters never picks it. Returns the path.
   Example (BC03): :doc:`/guide/spectral/ssp/index`.

The data directory (``spased.spectral.data``)
-----------------------------------------------

.. py:module:: spased.spectral.data

.. py:function:: data_dir()

   ``$SPASED_DATA``, or ``~/.spased``.

.. py:function:: table_path(kind, name)

   ``<data_dir>/<kind>/<name>.npz``.

.. py:function:: save_table(path, arrays, meta)

   Write a table with its ``meta`` (and a content hash), its ``.json``
   sidecar, and its ``index.json`` entry.

.. py:function:: load_table(path, schema=None, expect=None)

   Read a table; validate it against ``SCHEMAS[schema]`` and require the
   ``meta`` fields in ``expect``.

.. py:function:: find_table(kind, build)

   The table whose ``meta["build"]`` matches ``build`` (floats compared to 8
   significant digits), or ``None``.

.. py:function:: resolve(kind, build, builder, auto_build=True, hint="")

   :py:func:`find_table`, or ``builder()`` on a miss.

.. py:function:: list_tables(kind=None)
.. py:function:: rebuild_index()
.. py:function:: register(path, meta)

   The index: list its entries, rebuild it from the sidecars, or add a table
   written by other means.

.. py:data:: SCHEMAS

   The table layouts (``fsps_ssp_grid``, ``fsps_bin_basis``,
   ``fsps_nebular_ssp``, ``nd_template``, ``line_list``).

Presets (``spased.spectral.presets``)
---------------------------------------

.. py:module:: spased.spectral.presets

.. py:function:: prospector_alpha(zred, backend="fsps_bins", table=None, nebular="auto", speculator_dir=None, max_resolution=500, agn=True, spatial=..., free=None, init=None, expect=None, sps_kwargs=None, auto_build=True)

   The Prospector-α model: ``(ModelComponents, shared_config, spatial_config)``.
   ``backend`` is ``"fsps_bins"`` (FSPS tables) or ``"speculator"``;
   ``nebular`` is ``"auto"`` (FSPS tables for this IMF), ``"shipped"`` or a
   table stem.

