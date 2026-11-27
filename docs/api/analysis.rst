Analysis and plotting
=====================

Tools for looking at a fit: SED plots, summaries of the star formation
history, FSPS component spectra, and an emulator-versus-FSPS report. Their use
is described in :doc:`/guide/results/index` and :doc:`/guide/results/seds`.

``spased.plotting.sed``
-------------------------

.. py:module:: spased.plotting.sed

.. py:function:: plot_scene_sed(sed=None, samples=None, ax=None, residual_ax=None, pad=2.0, label=None, *, best_fit=None, N_samples=None, seed=None, psf_uncorrected=False, apply_psf=None, filters=None, show_filters=True, filter_height=0.15, zred=None, show_lines=True, dynamic_range=1e3)

   Plot a pixel or aperture SED (from
   :py:meth:`~spased.models.jax_scene_model.Model.pixel_sed` or
   :py:meth:`~spased.models.jax_scene_model.Model.aperture_sed`):
   the model spectrum, model and observed photometry, filter curves, line
   markers and a :math:`\chi` residual panel.

   :param sed: One SED, or a dict with the observations and metadata.
   :param samples: SEDs at posterior draws; their 16/50/84 percentiles are
      drawn.
   :param best_fit: An SED drawn as the centre line instead of the median.
   :param N_samples: Number of individual draws to show (None: all, 0: none).
   :param apply_psf: Draw PSF-matched (True) or intrinsic (False) model
      photometry; default: the SED's own setting.
   :param float dynamic_range: The lower flux limit is the spectrum's peak
      divided by this.
   :returns: ``(ax, residual_ax)``; ``residual_ax`` is None without observed
      photometry.

.. py:function:: plot_scene_components(sed=None, ax=None, ratio_ax=None, show_age_bins=True, wave_range=(1e3, 3e5), dynamic_range=1e4, label=None, *, components=None, component_colors=None, samples=None, best_fit=None, N_samples=None, seed=None, residual_ax=None, psf_uncorrected=False, apply_psf=None, show_component_phot=False, filters=None, show_filters=True, filter_height=0.15, zred=None, show_lines=True)

   Plot the physical decomposition from
   :py:meth:`~spased.models.jax_scene_model.Model.component_sed`:
   the total, each component (the spectral model's emitters, or the FSPS
   split), and each age range, with posterior bands if ``samples`` are
   given, the photometry and residuals, and the ln(FSPS/emulator) ratio when
   available.

   :param sed: One ``component_sed`` output, or the list it returns for a
      stack of draws, which is taken as ``samples`` (medians with 16-84%
      ranges).
   :param components: Components to draw besides the total and age ranges:
      component names (``"agn_disk"``), or emitter classes by name
      (``"AGNDisk"``, ``"SpeculatorContinuum"``) or as the class itself,
      which select every emitter of that class; for the FSPS split, its keys
      (``"attenuated"``, ``"agn"``, ...). None: all; ``[]``: none. An unknown
      name raises and lists the available ones.
   :param dict component_colors: Colours overriding the defaults, keyed like
      ``components``.
   :param bool show_age_bins: Draw the age ranges, when the SED has them.

   :returns: ``(ax, ratio_ax)``; ``ratio_ax`` is None without the emulator
      comparison. The residual axes are available as
      ``ax.scene_residual_ax``.

.. py:function:: to_nufnu(ang, maggies, microns=True)

   Convert Å and maggies to (µm or Å) and :math:`\nu f_\nu` in cgs.

.. py:function:: convolve_spec(wave, flux, R, minw=1e3, maxw=5e4, nufnu=False, microns=False, fftsmooth=True)

   Smooth spectra to resolution ``R`` on a log-wavelength grid, for display.

``spased.plotting.sfh``
-------------------------

.. py:module:: spased.plotting.sfh

Vectorised summaries of continuity SFHs over many samples; ``agebins`` are
in log10 yr, as returned by
:py:func:`~spased.spectral.zred_to_agebins`.

.. py:function:: nonpar_recent_sfr(logmass, logsfr_ratios, agebins, sfr_period=0.1, chunksize=None, progress=False)

   The SFR (M☉/yr) averaged over the last ``sfr_period`` Gyr, for each row
   of ``logmass`` ``(n,)`` and ``logsfr_ratios`` ``(n, nbins - 1)``.
   ``chunksize`` bounds memory.

.. py:function:: nonpar_mwa(logmass, logsfr_ratios, agebins, chunksize=None, progress=False)

   The mass-weighted age in Gyr, per row.

``spased.sources.fsps_components``
------------------------------------

.. py:module:: spased.sources.fsps_components

.. py:class:: ProspectorAlphaComponents(nbins=7, duste_umin=1.0, duste_qpah=4.0, duste_gamma=1e-3, gas_logu=-2.0, dust1_index=-1.0, dust_tesc=7.0, **fsps_params)

   An FSPS set-up mirroring the Prospector-α model the emulator was trained
   on (Chabrier IMF, the seven-bin continuity SFH, KC13 dust with a birth
   cloud, DL07, nebular emission, the torus), for component spectra. Needs
   python-fsps. Settings that the emulator does not take as inputs are
   constructor arguments.

   .. py:method:: age_components(params, zred, age_ranges=None)

      Only the age breakdown: ``age_bins``, ``agebins`` and ``mass``, one
      FSPS call per range. This is what ``component_sed`` uses for a
      ModelComponents. Reads ``dust1``, ``dust_ratio`` or ``dust1_fraction``
      for the birth-cloud dust.

   .. py:method:: components(params, zred, nebular=True, age_ranges=None, age_bins=True)

      One pixel's spectrum split into ``total``, ``agn``, ``dust_emission``,
      ``attenuated``, ``intrinsic``, ``dust_absorbed``, ``nebular`` and
      optionally ``age_bins``, rest frame, in maggies at 10 pc per M☉ formed.
      About ``6 + n_age`` FSPS calls.

   .. py:method:: fsps_params(params, zred)

      Translate one pixel's parameters to FSPS parameters, including the
      tabular SFH.

   .. py:property:: wavelengths

      The rest-frame wavelength grid (Å).

.. py:function:: continuity_agebins(zred, nbins=7)

   Prospector-α age bins at ``zred`` (log10 yr), from astropy's WMAP9.

.. py:function:: split_age_ranges(agebins, mass, age_ranges, min_width=1e6)

   Divide a binned SFH among lookback-time ranges; returns the refined bins,
   the mass of each range in them, and the ranges used.

``spased.utils.sed_diagnostics``
----------------------------------

.. py:module:: spased.utils.sed_diagnostics

.. py:function:: diagnose_component_sed(model, theta, sps, components, pixel)

   Print and return a single-pixel report comparing the emulator with FSPS:
   the FSPS switches and libraries, the requested and formed mass, continuum
   ratios by wavelength range, UV dust and AGN fractions, and alternative
   input conventions as hypotheses. Compares predictions only.
