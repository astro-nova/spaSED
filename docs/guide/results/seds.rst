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

   theta = fit.export(equal_weight=True, n=1, seed=1)["theta"][0]
   pred = model.predict_scene(theta, obs_list)

It evaluates the full spectral model (never the photometry emulator) at every
model pixel, in the forward model's usual order, and keeps:

* ``pred.spectra``: each model pixel's observed-frame spectrum
  (:math:`f_\nu` in maggies, lines drawn into their wavelength bins), split
  into the emitters of the spectral model (``SSPStars``, ``NebularLines``,
  ``QSOGenAGN``, ...), each after dust and IGM, so that they add up to the
  total;
* ``pred.fine_images``: each band's flux per model pixel, the filter
  projection of those spectra (before the PSF);
* ``pred.images``: those images through each band's PSF and pixels, i.e. the
  model images the likelihood compares with the data.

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

   ap = pred.aperture_sed(pixel=(20, 20), radius=0.3)   # or position=(y, x) in arcsec
   ap["phot_obs"], ap["phot_unc"]     # observed aperture photometry and its uncertainty
   ap["phot_model"]                   # the same aperture on each band's model image
   ap["spectrum"]                     # the model spectrum summed over the aperture
   ap["phot_intrinsic"]               # the filter projection of that spectrum

``radius`` is in arcseconds. The model photometry is the aperture sum of each
band's model image on its observed pixels (exact pixel-area weights, the
observed mask), so it includes the light the PSF scatters into the aperture
and loses the light scattered out, just as the observed photometry does.
``ap["spectrum"]`` is the physical spectrum of the model pixels inside the
circle, with no PSF: for a small aperture in a band with a broad PSF (or a
point source), ``phot_model`` lies below it, and ``phot_model`` is the one to
compare with the data. ``ap["masked_fraction"]`` gives, per band, the
fraction of the aperture on masked pixels; no correction fills them.

Plotting with uncertainties
---------------------------

:py:func:`~spased.plotting.sed.plot_scene_sed` draws a pixel or aperture SED:
the model spectrum with its 16–84% band, model and observed photometry, the
filter curves, the main emission lines, and a panel of :math:`\chi`
residuals. :py:func:`~spased.plotting.sed.plot_scene_components` draws the
same with every emitter:

.. code-block:: python

   from spased.plotting.sed import plot_scene_sed, plot_scene_components

   draws = fit.export(equal_weight=True, n=100, seed=1)["theta"]
   seds = [model.predict_scene(t, obs_list).aperture_sed(pixel=(20, 20), radius=0.3)
           for t in draws]

   ax, residual_ax = plot_scene_sed(samples=seds, N_samples=10)
   ax, residual_ax = plot_scene_components(samples=seds)

The percentiles use all the samples you pass; ``N_samples`` only sets how many
individual draws are drawn. The shaded band is the uncertainty of the model
prediction, not a new realisation of the observational noise. Use draws
rather than the per-parameter median: the median parameter vector is not a
posterior state, and its prediction can differ from the median prediction
(e.g. when flux is shared among neighbouring pixels under the PSF).

The derivation of the PSF-matched aperture photometry is in
:doc:`/technical/results/index`.

.. note::

   Figure to add: an aperture SED and its component split from the
   :doc:`/guide/quickstart` fit.
