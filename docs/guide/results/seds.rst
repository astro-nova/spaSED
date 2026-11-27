Spectra of pixels and apertures
===============================

A fit is easier to judge, and to explain, by looking at the spectrum of a
region next to its photometry. The scene model extracts spectra and
photometry for a single model pixel or for a circular aperture, from any
parameter vector, and the plotting helpers in ``spased.plotting.sed`` draw
them with their posterior uncertainty. All methods return observed-frame
spectra in maggies (:math:`f_\nu`) on the model's wavelength grid, and set the
model's parameters to the vector you pass.

One model pixel
---------------

.. code-block:: python

   sed = model.pixel_sed(ms["best"]["theta_map"], obs_list, sm, pixel=(20, 20))
   sed["wavelength"]          # observed frame, Angstrom
   sed["spectrum"]            # f_nu in maggies, continuum and lines
   sed["phot"]                # the spectrum projected through each filter

This is what the model says is physically in that pixel, before the PSF. It
cannot be compared directly with the observed pixel values, because every
observed pixel also contains light that the PSF has spread from its
neighbours, and the observed pixels are generally larger than the model's.

An aperture
-----------

:py:meth:`~spased.models.jax_scene_model.Model.aperture_sed` gives the
spectrum and photometry of a circular aperture, and the observed photometry
in the same aperture, so that model and data can be compared directly:

.. code-block:: python

   ap = model.aperture_sed(ms["best"]["theta_map"], obs_list, sm, pixel=(20, 20), radius=0.3)
   ap["phot_obs"], ap["phot_unc"]     # observed aperture photometry and its uncertainty
   ap["phot_model"]                   # model photometry, through each band's PSF and pixels
   ap["spectrum"]                     # the model spectrum summed over the aperture
   ap["phot_intrinsic"]               # the filter projection of that spectrum

``pixel`` is the model pixel at the centre and ``radius`` is in arcseconds.
The model photometry sees exactly what the observation sees: the aperture on
each band's image is traced back through the pixel integration and the PSF to
a weight on every model pixel. It therefore includes the light the PSF
scatters into the aperture from outside, and loses the light scattered out,
just as the observed photometry does. ``ap["spectrum"]`` is the physical
spectrum of the model pixels inside the aperture, with no PSF; for a small
aperture in a band with a broad PSF, ``phot_model`` is the one to compare with
the data. ``ap["masked_fraction"]`` gives, per band, the fraction of the
aperture on masked pixels; no correction fills them.

Plotting with uncertainties
---------------------------

:py:func:`~spased.plotting.sed.plot_scene_sed` draws a pixel or aperture SED:
the model spectrum with its 16–84% band, model and observed photometry, the
filter curves, the main emission lines, and a panel of :math:`\chi`
residuals:

.. code-block:: python

   from spased.plotting.sed import plot_scene_sed

   rng = np.random.default_rng(1)
   draws = samples[rng.choice(len(samples), 100, replace=False)]
   seds = [model.aperture_sed(t, obs_list, sm, pixel=(20, 20), radius=0.3) for t in draws]
   best = model.aperture_sed(ms["best"]["theta_map"], obs_list, sm, pixel=(20, 20), radius=0.3)

   ax, residual_ax = plot_scene_sed(samples=seds, best_fit=best, N_samples=10)
   ax.figure.savefig("aperture_sed.pdf", bbox_inches="tight")

The percentiles use all the samples you pass; ``N_samples`` only sets how many
individual draws are drawn. The shaded band is the uncertainty of the model
prediction, not a new realisation of the observational noise.

Splitting the spectrum into components
--------------------------------------

:py:meth:`~spased.models.jax_scene_model.Model.component_sed` splits
the spectrum of a pixel or aperture into the emitters of the spectral model
(stars, nebular lines, dust emission, AGN, ...), each after dust and IGM, so
that they add up to the total:

.. code-block:: python

   from spased.plotting.sed import plot_scene_components

   csed = model.component_sed(ms["best"]["theta_map"], sm, pixel=(20, 20), radius=0.3,
                              observations=obs_list)
   ax, _ = plot_scene_components(best_fit=csed)

Given a stack of posterior draws, ``theta`` of shape ``(n_draws, ndim)``,
``component_sed`` returns one SED per draw (the aperture and PSF weights are
computed once), and the plot shows the posterior median of every component
and of the photometry with its 16-84% range:

.. code-block:: python

   csed = model.component_sed(draws, sm, pixel=(20, 20), radius=0.3,
                              observations=obs_list)
   ax, _ = plot_scene_components(csed)

Use draws rather than the per-parameter median: the median parameter vector
is not a posterior state, and its prediction can differ from the median
prediction (e.g. when flux is shared among neighbouring pixels under the PSF).

With ``age_ranges=[(0, 1e8), (1e8, 1e9), ...]`` and an FSPS model of the stars
(``age_model=ProspectorAlphaComponents()``, needs python-fsps), it also gives
the light of the stars formed in each range of lookback time. Passing
``ProspectorAlphaComponents()`` itself as the components recomputes the
decomposition with FSPS and compares it with the emulator, which is worth
doing for a few pixels of an emulator fit below :math:`z = 0.5`.

The derivation of the PSF-matched aperture photometry is in
:doc:`/technical/results/index`.

.. note::

   Figure to add: an aperture SED and its component split from the
   :doc:`/guide/quickstart` fit.
