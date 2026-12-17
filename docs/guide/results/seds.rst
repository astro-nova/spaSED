Spectra of pixels and apertures
===============================

A fit is easier to judge, and to explain, by looking at the spectrum of a
region next to its photometry. :py:meth:`~spased.models.Model.predict_scene`
runs the forward model once at a parameter vector and keeps everything it
predicts; the SED of any pixel or aperture is then read from it, and the
plotting helpers in ``spased.plotting.sed`` draw it with its posterior
uncertainty.

The prediction
--------------

.. code-block:: python

   theta = posterior.export()["theta"][-1]          # one posterior state
   pred = model.predict_scene(theta, obs, component_breakdown=True)

It evaluates the full spectral model (never the photometry emulator) at every
model pixel, in the forward model's usual order, and keeps:

* ``pred.spectra``: each model pixel's observed-frame spectrum
  (:math:`f_\nu` in maggies, lines drawn into their wavelength bins), split
  into the emitters of the spectral model (``SSPStars``, ``NebularLines``,
  ``QSOGenAGN``, ...), each after dust and IGM, so that they add up to the
  total;
* ``pred.fine_images``: each band's flux per model pixel, the filter
  projection of those spectra (before the PSF); emission lines enter as in
  the fit (a line with a width integrated against the transmission), not
  through their one-bin drawing in the spectra;
* ``pred.images``: those images through each band's PSF and pixels, i.e. the
  model images the likelihood compares with the data.

Two options change what is kept: ``component_breakdown=True`` also keeps
each emitter's spectra and images (by default only the totals, which use less
memory), and ``include_dustfree=True`` also keeps every spectrum
without dust attenuation (``pred.spectra_dustfree``; spectra only, no images):
the same model with the dust attenuation left out, every other stage (IGM, ...)
still applied, dust emission unchanged, and a channel attenuated by its own
emitter left attenuated.

The SEDs below only sum these arrays, so any number of pixels and apertures
costs one model evaluation. The prediction holds :math:`n_{\rm pix} \times
n_{\rm wave}` single-precision values per component (about 70 MB for 3600
pixels and 5000 wavelengths), so for many posterior draws extract what you
need from each prediction and let it go (see below). It also sets the model's
parameters to ``theta``.

One model pixel
---------------

.. code-block:: python

   sed = pred.pixel_sed((20, 20))
   sed["wavelength"]          # observed frame, Angstrom
   sed["spectrum"]            # the total f_nu in maggies (= sed["total"])
   sed[sed["components"][0]]  # one emitter's spectrum
   sed["phot"]                # the pixel's flux in each band, before the PSF

This is what the model says is physically in that pixel, before the PSF. It
cannot be compared directly with the observed pixel values, because every
observed pixel also contains light that the PSF has spread from its
neighbours, and the observed pixels are generally larger than the model's.

An aperture
-----------

.. code-block:: python

   from photutils.aperture import CircularAperture

   # model-grid pixel coordinates (x, y): model pixel (iy, ix) is at (ix, iy)
   aperture = CircularAperture((20, 20), r=0.3 / model.pixel_grid.pixel_scale)
   ap = pred.aperture_sed(aperture)
   ap["phot_obs"], ap["phot_unc"]     # observed aperture photometry and its uncertainty
   ap["phot_model"]                   # the same aperture on each band's model image
   ap["chi"]                          # (phot_obs - phot_model) / phot_unc
   ap["spectrum"]                     # the model spectrum summed over the aperture
   ap["phot_intrinsic"]               # its band fluxes before the PSF (lines as in the fit)
   ap["dustfree"]                     # with include_dustfree: each spectrum without dust

Every per-band entry of an SED (the photometry, ``masked_fraction``, ...)
follows ``filters`` / ``filter_names``: the order of the observations, which an
``ObservationSet`` keeps by effective wavelength.

Any photutils pixel aperture works (circular, elliptical, rectangular,
annulus, ...), with a single position, in model-grid pixel coordinates. Each
band gets the same aperture on the sky, mapped onto its own pixels (pixel
scale and offset), with photutils' exact pixel-overlap weights. The model
photometry is the aperture sum of each band's model image on its observed
pixels (with the observed mask), so it includes the light the PSF scatters
into the aperture and loses the light scattered out, just as the observed
photometry does. ``ap["spectrum"]`` is the physical spectrum of the model
pixels inside the aperture, with no PSF: for a small aperture in a band with a broad PSF (or a
point source), ``phot_model`` lies below it, and ``phot_model`` is the one to
compare with the data. ``ap["masked_fraction"]`` gives, per band, the
fraction of the aperture on masked pixels; no correction fills them.

Plotting with uncertainties
---------------------------

Every SED figure in spased (these two, ``ObservationSet.plot_sed`` and the
pipeline reports) has the same style, described in :py:mod:`spased.plotting.sed`:
the bandpasses with band names on top, the spectrum in µJy against rest-frame
wavelength in µm (``rest_frame=False`` for the observed frame, ``xscale="log"``
for a log axis), photometry as observed dots, model squares (PSF-matched) and
diamonds (intrinsic, no PSF), a key to the right, and residuals
``(observed - model) / σ_obs`` with the ±1σ and ±3σ ranges shaded.
:py:func:`~spased.plotting.sed.plot_sed` draws the total spectrum;
:py:func:`~spased.plotting.sed.plot_sed_breakdown` adds every emitter, coloured
by brightness:

.. code-block:: python

   from spased.plotting.sed import plot_sed, plot_sed_breakdown

   draws = posterior.export()["theta"][-100:]       # 100 posterior states
   seds = [model.predict_scene(t, obs).aperture_sed(aperture) for t in draws]
   # or compiled and batched (same predictions; batch_size sets device memory):
   # seds = [p.aperture_sed(aperture) for p in model.predict_scenes(draws, obs, batch_size=8)]

   ax, residual_ax = plot_sed(samples=seds)
   ax, residual_ax = plot_sed_breakdown(samples=seds, photometry=("obs", "model"))

With draws, every curve is the pointwise median with its 16–84% band shaded in
its colour, the model photometry carries its 16–84% range as a bar, and so do
the residuals. ``N_samples=k`` also draws ``k`` individual spectra (the
percentiles use all of them either way). With dust-free spectra
(``include_dustfree=True``) each curve is also drawn without dust, dashed
(``show_dustfree``). The shaded band is the uncertainty of the model
prediction, not a new realisation of the observational noise. Use draws
rather than the per-parameter median: the median parameter vector is not a
posterior state, and its prediction can differ from the median prediction
(e.g. when flux is shared among neighbouring pixels under the PSF).

Both photometric uncertainties
------------------------------

``ap["phot_unc"]`` is the uncertainty of the *observed* aperture photometry,
:math:`\sqrt{\sum w^2 \sigma^2}` over the data pixels (independent pixel
noise, error floor included); it is the same in every draw. The uncertainty
of the *model* photometry is its spread over posterior draws.
:py:func:`~spased.models.summarize_seds` returns both:

.. code-block:: python

   from spased.models import summarize_seds

   s = summarize_seds(seds)                      # weights=... for weighted draws
   s["phot_obs"], s["phot_unc"]                  # data and its noise
   s["phot_model_p16"], s["phot_model_p50"], s["phot_model_p84"]
   s["phot_model_std"]                           # model spread (no data noise)
   s["chi"]          # (phot_obs - phot_model_p50) / sqrt(phot_unc^2 + phot_model_std^2)
   s["chi_obs"]      # the same with the observed noise only (the plots' residual panel)

The percentiles are the ones the plots draw; ``phot_intrinsic`` and ``phot``
get the same summaries. ``chi`` treats both uncertainties as independent and
Gaussian; a skewed model spread shows in the percentiles, not in ``phot_model_std``.

The derivation of the PSF-matched aperture photometry is in
:doc:`/technical/results/index`.

.. note::

   Figure to add: an aperture SED and its component split from the
   :doc:`/guide/quickstart` fit.
