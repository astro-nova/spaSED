Analysis and plotting
=====================

Tools for looking at a fit: SED plots, summaries of the star formation
history, FSPS component spectra, and an emulator-versus-FSPS report. Their use
is described in :doc:`/guide/results/index` and :doc:`/guide/results/seds`.

``spased.plotting.sed``
-------------------------

.. py:module:: spased.plotting.sed

.. py:function:: plot_sed(sed=None, samples=None, ax=None, residual_ax=None, wave_range=None, label=None, *, weights=None, best_fit=None, N_samples=None, seed=None, psf_uncorrected=False, apply_psf=None, filters=None, show_filters=True, bandpass_position="top", bandpass_ax=None, zred=None, show_lines=True, dynamic_range=1e3)

   Plot a pixel or aperture SED (from
   :py:meth:`~spased.models.ScenePrediction.pixel_sed` or
   :py:meth:`~spased.models.ScenePrediction.aperture_sed`):
   the model spectrum, model and observed photometry, filter curves, line
   markers and, when the SED has observed photometry (an aperture SED), a
   :math:`\chi` residual panel. Same look as
   :py:meth:`~spased.observation.observation_set.ObservationSet.plot_sed`:
   observed-frame wavelength in µm (log axis), flux density in µJy, one
   colour and a name label per band, the filter curves in a strip above the
   SED, hanging from the top (``bandpass_position="bottom"``: below
   everything; in ``bandpass_ax`` when ``ax`` is given).

   :param sed: One SED, or a dict with the observations and metadata.
   :param wave_range: Observed-frame limits in µm; default where the filters
      transmit, 10% wider at each end.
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

.. py:function:: plot_sed_breakdown(sed=None, ax=None, residual_ax=None, wave_range=None, dynamic_range=1e4, label=None, *, components=None, component_colors=None, samples=None, weights=None, best_fit=None, N_samples=None, seed=None, psf_uncorrected=False, apply_psf=None, show_component_phot=False, filters=None, show_filters=True, bandpass_position="top", bandpass_ax=None, zred=None, show_lines=True, show_dustfree=None)

   Plot a pixel or aperture SED split into the spectral model's emitters
   (``SSPStars``, ``NebularLines``, ``QSOGenAGN``, ...), which add up to the
   total, with posterior bands if ``samples`` are given, the photometry and
   the residuals; same look as :py:func:`plot_sed`.

   :param sed: One :py:meth:`~spased.models.ScenePrediction.pixel_sed` or
      :py:meth:`~spased.models.ScenePrediction.aperture_sed` output, or a
      list of them (one per draw), taken as ``samples`` (medians with 16-84%
      ranges).
   :param components: Components to draw besides the total: component names
      (``"agn_disk"``), or emitter classes by name (``"AGNDisk"``,
      ``"SSPStars"``) or as the class itself, which select every emitter of
      that class. None: all; ``[]``: none. An unknown name raises and lists
      the available ones.
   :param dict component_colors: Colours overriding the defaults, keyed like
      ``components``.
   :param weights: Posterior weight of each draw (None: equal).
   :param show_dustfree: Draw each component without dust attenuation as a
      dashed line (from ``predict_scene(..., include_dustfree=True)``); None:
      when the SED has them.
   :param wave_range: Observed-frame wavelength limits in µm; default where
      the filters transmit, 10% wider at each end.

   :returns: ``(ax, residual_ax)``; ``residual_ax`` is None without observed
      photometry.

.. py:function:: to_nufnu(ang, maggies, microns=True)

   Convert Å and maggies to (µm or Å) and :math:`\nu f_\nu` in cgs.

.. py:function:: convolve_spec(wave, flux, R, minw=1e3, maxw=5e4, nufnu=False, microns=False, fftsmooth=True)

   Smooth spectra to resolution ``R`` on a log-wavelength grid, for display.

