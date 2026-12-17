Analysis and plotting
=====================

Tools for looking at a fit: SED plots, summaries of the star formation
history and FSPS component spectra. Their use
is described in :doc:`/guide/results/index` and :doc:`/guide/results/seds`.

``spased.plotting``
-------------------

The plotting package is organised by what is drawn; every function returns
its figure (or table) and never changes what it plots:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Module
     - Functions
   * - ``observations``
     - ``plot_observations`` (AB magnitude and S/N per pixel of every band,
       PSF ellipses; ``ObservationSet.plot_thumbnails``), ``plot_psfs``
   * - ``images``
     - ``plot_maps`` (parameter maps), ``plot_model_images`` (data, intrinsic
       and observed model, residuals per band; the results'
       ``plot_thumbnails``)
   * - ``sed``
     - every SED figure (below)
   * - ``samples``
     - ``plot_corner``, ``plot_traces``, ``plot_pairs``, ``plot_stability``
   * - ``diagnostics``
     - ``plot_emulator_histograms``, ``plot_ladder``, ``plot_rounds``
   * - ``tables``
     - ``parameter_table`` (every parameter), ``model_summary`` (what is
       fitted, at a glance)

``spased.plotting.sed``
-------------------------

.. py:module:: spased.plotting.sed

All SED figures share one style (module docstring): bandpasses with band
names on top, flux density [µJy] against wavelength [µm] (rest frame by
default), 16–84% bands shaded in each curve's colour, observed / model
(PSF-matched) / intrinsic photometry as dots / squares / diamonds with their
key in the top left corner, a key of the curves to the right and residuals
with the ±1σ, ±3σ ranges shaded. Panels appear only with their content. The flux
limits come from the attenuated total spectrum in range: the bottom at 1%
of its 10th percentile, the top a little above the highest total drawn;
``ymin`` / ``ymax`` replace either, and a printed note lists the
curves and photometry left outside.

.. py:function:: plot_sed(sed=None, samples=None, ax=None, residual_ax=None, wave_range=None, *, weights=None, best_fit=None, N_samples=0, seed=None, photometry=None, rest_frame=True, zred=None, filters=None, show_bandpasses=True, bandpass_ax=None, show_dustfree=None, xscale="linear", ymin=None, ymax=None, show_lines=False, show_legend=True, show_residuals=True)

   A pixel or aperture SED (from
   :py:meth:`~spased.models.ScenePrediction.pixel_sed` or
   :py:meth:`~spased.models.ScenePrediction.aperture_sed`): the total
   spectrum, the photometry and, with observed and model photometry, the
   residuals. :py:func:`plot_sed_breakdown` without components; same
   parameters.

   :returns: ``(ax, residual_ax)``; ``residual_ax`` is None without
      residuals.

.. py:function:: plot_sed_breakdown(sed=None, ax=None, residual_ax=None, wave_range=None, *, components=None, component_labels=None, component_colors=None, samples=None, weights=None, best_fit=None, N_samples=0, seed=None, photometry=None, show_component_phot=False, rest_frame=True, zred=None, filters=None, show_bandpasses=True, bandpass_ax=None, show_dustfree=None, xscale="linear", ymin=None, ymax=None, show_lines=False, show_legend=True, show_residuals=True)

   The SED split into the spectral model's emitters (``SSPStars``,
   ``NebularLines``, ``QSOGenAGN``, ...), which add up to the total; each
   in a ``gist_earth_r`` colour ranked by its median flux.

   :param sed: One SED, or a list of them (one per draw), taken as
      ``samples``.
   :param samples: SEDs at posterior draws: medians and shaded 16–84% bands
      of every curve, 16–84% ranges of the model photometry and residuals.
   :param weights: Posterior weight of each draw (None: equal).
   :param best_fit: An SED drawn as the centre instead of the median.
   :param N_samples: Number of individual draws of the total to draw (None:
      all).
   :param components: Components to draw besides the total: component names
      (``"agn_disk"``), or emitter classes by name (``"AGNDisk"``) or as the
      class itself. None: all; ``[]``: none.
   :param component_labels: Key labels replacing the class names: a dict
      keyed like ``components``, or a list with one per plotted component (in
      the order of ``components``) or per component of the SED.
   :param component_colors: Colours replacing the brightness ranking, given
      like ``component_labels``.
   :param photometry: Kinds to show among ``"obs"``, ``"model"``
      (PSF-matched) and ``"intrinsic"`` (no PSF); None: all the SED has.
   :param bool rest_frame: Rest-frame wavelengths at the SED's ``zred`` (or
      ``zred``); False: observed frame.
   :param wave_range: Wavelength limits in µm in the plotted frame; default
      the filters' span widened by 3% at each end.
   :param show_dustfree: Each curve without dust, dashed (from
      ``predict_scene(..., include_dustfree=True)``); None: when the SED has
      them.
   :param xscale: ``"linear"`` (default) or ``"log"``.
   :param ymin, ymax: Flux limits [µJy] replacing the default ones.
   :param bool show_legend: Draw the curve labels (right) and photometry labels
      (top left); False: neither.
   :param bool show_residuals: Draw the residual panel (when the SED has observed
      and model photometry); False: SED and bandpasses only.
   :param bool show_bandpasses: Draw the bandpass strip on top (default); False:
      no strip.
   :returns: ``(ax, residual_ax)``; ``residual_ax`` is None without
      residuals.

.. py:function:: plot_observed_sed(wave_aa, flux, sigma, filters, names, zred=None, title=None, xscale="linear", ymin=None, ymax=None, show_legend=True, show_bandpasses=True)

   Observed photometry only (used by ``ObservationSet.plot_sed``); rest
   frame at ``zred``. Returns the figure.

.. py:function:: plot_sed_fit(wave_aa, filters, names, obs_flux, obs_sigma, spectrum_wave=None, spectrum_q=None, phot_q=None, title=None, center_label="posterior median", zred=None, xscale="linear", ymin=None, ymax=None, show_legend=True, show_residuals=True, show_bandpasses=True)

   An SED fit from summaries (16/50/84 rows, or one row for a point model):
   spectrum with its band, model photometry, observed photometry and
   residuals (the pipeline reports). Returns the figure.

.. py:function:: to_nufnu(ang, maggies, microns=True)

   Convert Å and maggies to (µm or Å) and :math:`\nu f_\nu` in cgs.

.. py:function:: convolve_spec(wave, flux, R, minw=1e3, maxw=5e4, nufnu=False, microns=False, fftsmooth=True)

   Smooth spectra to resolution ``R`` on a log-wavelength grid, for display.

