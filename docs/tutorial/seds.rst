SEDs and spectra
================

A fit is easier to judge, and to explain, by looking at the spectrum of a
region next to its photometry. The scene model extracts spectra and
photometry for a single model pixel or for a circular aperture, from any
parameter vector (the MAP or a posterior sample), and the plotting helpers in
``prospect.plotting.sed`` draw them with their posterior uncertainty. This page
describes the three extraction methods and the two plotting functions.

The luminosity-to-flux and PSF/pixel-integration conventions are derived in
:doc:`/review/forward_model`. For the physical meaning of spectral components,
see :doc:`/review/spectral_components`.

All three methods return observed-frame spectra in maggies (:math:`f_\nu`)
on the model's full wavelength grid, along with the filters, and update the
model's parameters to the vector you pass.

The spectrum of one model pixel
-------------------------------

:py:meth:`~prospect.models.jax_scene_model.JaxSceneModel.pixel_sed` gives the
spectrum of one model pixel and its synthetic photometry, before the PSF:

.. code-block:: python

   sed = model.pixel_sed(map_result["theta_map"], obs_list, sm, pixel=(20, 20))
   sed["wavelength"]          # observed frame, Angstrom
   sed["spectrum"]            # f_nu in maggies, continuum and lines
   sed["phot"]                # the spectrum projected through each filter

This is what the model says is physically in that pixel. It cannot be
compared directly with the observed pixel values, because every observed
pixel also contains light that the PSF has spread from its neighbours, and
because the observed pixels are generally larger than the model's. Its
photometry agrees with the fine-grid images of
:py:meth:`~prospect.models.jax_scene_model.JaxSceneModel.predict_model_grid`
at that pixel.

With a spectral model that includes emission lines, the lines are drawn into
the model's wavelength bins (each line spread over the single bin that
contains it), so the photometry of the spectrum agrees with the photometry the
fit used.

The spectrum of an aperture
---------------------------

:py:meth:`~prospect.models.jax_scene_model.JaxSceneModel.aperture_sed` gives
the spectrum and photometry of a circular aperture, and the observed
photometry in the same aperture, so that model and data can be compared
directly:

.. code-block:: python

   ap = model.aperture_sed(map_result["theta_map"], obs_list, sm, pixel=(20, 20), radius=0.3)
   ap["phot_obs"], ap["phot_unc"]     # observed aperture photometry and its uncertainty
   ap["phot_model"]                   # model photometry, through each band's PSF and pixels
   ap["spectrum"]                     # the model spectrum summed over the aperture
   ap["phot_intrinsic"]               # the filter projection of that spectrum

``pixel`` is the model pixel at the centre of the aperture and ``radius`` is in
arcseconds. For each band, the aperture is drawn on that band's image (with
fractional coverage of the pixels at its edge, and its mask), and the observed
photometry is the sum of the observed flux inside it. The model photometry is
computed so that it sees exactly what the observation sees: the aperture on
the band's image is traced back through the pixel integration and the PSF to
a weight on every model pixel, and the model spectra are summed with those
weights. The model photometry therefore includes the light the PSF scatters
into the aperture from outside it, and loses the light scattered out,
just as the observed photometry does.

``ap["spectrum"]`` is the physical spectrum of the model pixels inside the
aperture, with no PSF. For an aperture large compared with the PSF, its
photometry (``phot_intrinsic``) and the PSF-matched photometry
(``phot_model``) agree closely; for a small aperture in a band with a broad
PSF they can differ a lot, and ``phot_model`` is the one to compare with the
data. The per-band model spectra behind ``phot_model`` are in
``ap["band_spectra"]``. ``ap["masked_fraction"]`` gives, per band, the fraction
of the aperture that falls on masked pixels. The observed uncertainty assumes
independent image pixels.

With ``apply_psf=False`` the model photometry is simply the intrinsic one, and
a warning reminds you that it then has a different spatial response from the
observed photometry.

Aperture settings and incomplete coverage
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``pixel=(y, x)`` uses zero-based model-grid indices. ``oversample=16``
(default) estimates circular coverage using 16 subpixels per axis; increase
it to check the stability of very small apertures. ``apply_psf=True`` is the
default. The legacy ``psf`` argument is a Boolean alias that overrides it,
not a replacement PSF kernel.

For fractional good-pixel weights :math:`w_i`, the returned observed flux
is :math:`\sum_i w_i d_i` and variance is
:math:`\sum_i w_i^2\sigma_i^2`. A covariance-aware measurement would instead
use :math:`\boldsymbol{w}^{\mathsf T}C\boldsymbol{w}`; the helper does not
estimate that covariance. Error floors already present in ``obs.uncertainty``
enter this sum as independent errors.

No correction fills masked pixels. ``masked_fraction`` measures the masked
fraction of the aperture area *inside each image*, so a small value does not
guarantee the entire circle was observed. A circle crossing the model or
image edge is truncated with a warning; one covering no pixels is rejected.
Compare consistent footprints and check every band's mask before treating
the points as one complete-aperture SED.

``band_spectra[b]`` uses band ``b``'s PSF, mask and pixel integration. Only
its projection through that same filter is ``phot_model[b]``. A single
physical aperture spectrum cannot reproduce every different band response
when PSFs or masks differ substantially. Keep the spectral curve and the
PSF-matched photometric points distinct when interpreting such plots.

Plotting a spectrum with its uncertainty
----------------------------------------

:py:func:`~prospect.plotting.sed.plot_scene_sed` draws a pixel or aperture
SED: the model spectrum, its model photometry, the observed photometry with
error bars, the filter curves, markers for the main emission lines, and a
panel of :math:`\chi` residuals. Given SEDs computed for a set of posterior
samples, it draws the median spectrum with its 16–84% band and a few
individual draws:

.. code-block:: python

   from prospect.plotting.sed import plot_scene_sed

   rng = np.random.default_rng(1)
   samples = result["samples"]
   draws = samples[rng.choice(len(samples), min(100, len(samples)), replace=False)]
   seds = [model.aperture_sed(t, obs_list, sm, pixel=(20, 20), radius=0.3) for t in draws]
   best = model.aperture_sed(map_result["theta_map"], obs_list, sm, pixel=(20, 20), radius=0.3)

   ax, residual_ax = plot_scene_sed(samples=seds, best_fit=best, N_samples=10)

The percentiles always use all the samples you pass; ``N_samples`` only sets
how many individual draws are drawn. Without ``best_fit`` the centre line is
the pointwise median of the spectra. A single SED (``plot_scene_sed(best)``)
is drawn on its own. The function creates its own axes unless you pass
``ax`` (and ``residual_ax``), and returns them for further styling.

Two details are worth knowing when reading these plots. A pointwise median
spectrum need not integrate to the median photometry, because medians do not
commute with integration through a filter. And the spectrum drawn for an
aperture is always the physical sum of the model pixels in it, while the
model photometry is PSF-matched; the two agree for apertures that contain the
PSF's spread.

To plot :math:`\nu f_\nu` in cgs units against microns instead of maggies
against Ångströms, ``prospect.plotting.sed.to_nufnu`` converts a wavelength
and flux pair.

Useful display settings and exporting
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``N_samples=0`` keeps the percentile band while hiding individual draws;
``seed`` makes the displayed draw selection reproducible. ``show_filters``
and ``show_lines`` toggle annotations. ``apply_psf`` selects the photometric
points, not a different extracted spectrum; it cannot reconstruct missing
PSF-matched photometry from an intrinsic-only extraction. ``dynamic_range``
sets the displayed flux range, not a detection threshold.

.. code-block:: python

   ax, residual_ax = plot_scene_sed(
       samples=seds, best_fit=best, N_samples=5, seed=3,
       show_filters=True, show_lines=True)
   ax.figure.savefig("aperture_sed.pdf", bbox_inches="tight")

The axes are logarithmic. Non-positive measurements cannot appear normally
on the main flux axis, so inspect the numerical photometry and residuals
instead of treating an absent point as a masked datum or an upper limit.
The shaded 16–84% band represents uncertainty in the model prediction; it
does not include a new realization of observational noise. Residuals divide
data minus model by the supplied observed uncertainty. Warmup and chain
convergence must be checked before interpreting these bands (:doc:`results`).

Plot annotations do not measure emission-line widths: the scene SED puts
integrated line luminosities into wavelength bins for photometric consistency.
By contrast, ``sm.spectrum(line_sigma_kms=...)`` draws Gaussian lines for
display. Only lines whose component declares a width, such as the AGN broad
lines with ``agn_blr_fwhm`` (:doc:`/review/agn_lines`), have one in the fit;
``sm.spectrum`` draws those at that width and uses ``line_sigma_kms`` for the
rest.

Inspecting the actual modular channels
--------------------------------------

A modular model can expose its emitted channels without FSPS. For a single
parameter vector on the model grid:

.. code-block:: python

   import matplotlib.pyplot as plt

   model.set_parameters(map_result["theta_map"])
   out = sm.evaluate(model.params, n_pix=grid.n_pix, return_channels=True)
   i = 20 * grid.n_x + 20
   fig, ax = plt.subplots()
   for channel, (_, info) in sm.channels.items():
       if info.kind == "continuum":
           ax.loglog(out.wave, np.exp(out.channels[channel][i]), label=channel)
   ax.set(xlabel="Rest wavelength [Angstrom]", ylabel="L_nu [Lsun/Hz]")
   ax.legend()

Continuum channel arrays contain **natural-log Lnu**, while line channel
arrays contain **linear integrated Lsun** on each channel's own line list.
All are after the configured stages. This is a rest-frame, pre-PSF physical
decomposition, not a comparison to observed aperture photometry. It provides
the components actually used in the fit, but cannot split an emulator's
single output further into arbitrary stellar ages. ``component_sed`` below
gives the same split per emitter, in the observed frame and for an aperture.

Splitting the spectrum into physical components
-----------------------------------------------

:py:meth:`~prospect.models.jax_scene_model.JaxSceneModel.component_sed`
splits the spectrum of a pixel or aperture into the emitters of the spectral
model: with the stock set-up, ``SpeculatorContinuum`` (the stars),
``NebularLines``, ``DustEmission``, ``AGNTorus``, and ``AGNDisk`` or
``AGNLines`` if the model has them. Each emitter's spectrum is taken after the
stages (dust attenuation, IGM absorption), with lines drawn into the model's
wavelength bins as in ``pixel_sed``, so the emitters add up to ``total``,
which is the spectrum of ``pixel_sed`` or ``aperture_sed``. This uses the
fitted model itself, so it is as fast as ``aperture_sed``.

The emulator cannot split the star formation history, so the light of the
stars formed in given ranges of lookback time is recomputed with FSPS, at the
parameters of each pixel, when ``age_ranges`` is given. This needs
python-fsps and an FSPS set-up that mirrors the Prospector-α model,
:py:class:`~prospect.sources.fsps_components.ProspectorAlphaComponents`,
passed as ``age_model``:

.. code-block:: python

   from prospect.sources.fsps_components import ProspectorAlphaComponents
   from prospect.plotting.sed import plot_scene_components

   csed = model.component_sed(map_result["theta_map"], sm, pixel=(20, 20), radius=0.3,
                              observations=obs_list,
                              age_ranges=[(0, 1e8), (1e8, 1e9), (1e9, 14e9)],
                              age_model=ProspectorAlphaComponents())
   print(csed["components"])      # e.g. ['stellar', 'nebular_lines', 'dust_emission', 'agn_torus']
   ax, _ = plot_scene_components(best_fit=csed,
                                 components=["SpeculatorContinuum", "NebularLines", "AGNTorus"])

The returned dictionary holds ``total`` and one spectrum per emitter, under
the component's name (``csed["agn_torus"]``); ``components`` lists the names
in model order, and ``component_types`` gives each one's class. With
``observations`` it also holds the photometry of every component
(``component_phot``), through the PSF for an aperture. With ``age_ranges`` it
holds the attenuated light of the stars (and their nebular emission) formed in
each range (``age_bins``, on FSPS's own wavelength grid ``age_wavelength``)
and the mass formed in each (``sfh_mass``). These follow FSPS's dust model,
so their sum only approximates the attenuated stars and nebular emission of
the spectral model.

``components=`` of ``plot_scene_components`` chooses what is drawn besides
the total: component names (``"agn_torus"``), or emitter classes by name
(``"AGNTorus"``) or as the class itself, which select every emitter of that
class. None (the default) draws all of them; ``component_colors`` overrides
their colours, and ``show_age_bins`` toggles the age ranges.

Each pixel costs one FSPS call per age range (0.1–1 s each), so the age
breakdown is meant for a handful of pixels or small apertures. With a
PSF-matched aperture, every model pixel whose light reaches the aperture has
to be computed, which can be many more than the pixels inside it;
``max_pixels`` (default 100) refuses unexpectedly large unions. For a quick
look, a single pixel (``radius=None``) is cheapest.
``plot_scene_components`` accepts ``samples=`` in the same way as
``plot_scene_sed`` for posterior bands.

Comparing the emulator with FSPS
--------------------------------

Passing a ``ProspectorAlphaComponents`` itself as ``components`` instead
recomputes the whole decomposition with FSPS (for the emulator-only model,
whose spectral model is a single network): ``total``, ``attenuated`` (stars
and nebular emission after dust), ``intrinsic`` (the same before dust),
``dust_absorbed``, ``dust_emission``, ``agn``, ``nebular`` and the age
ranges, with ``total = attenuated + dust_emission + agn``. Each pixel then
costs about ``6 + n_age`` FSPS calls.

.. code-block:: python

   comps = ProspectorAlphaComponents()
   csed = model.component_sed(map_result["theta_map"], comps, pixel=(20, 20), radius=0.3,
                              sps=sm, observations=obs_list)
   ax, ratio_ax = plot_scene_components(best_fit=csed)

Passing the spectral model as ``sps=`` also computes the emulator's total over
the same pixels and compares the two. This is worth doing for a few pixels,
especially below :math:`z = 0.5`: a median difference of more than 5% in the
UV, optical or infrared triggers a warning, and usually means the FSPS set-up
does not match the emulator (for example different dust-emission parameters,
which change only the infrared, or a different ``gas_logu``).
``plot_scene_components`` shows the ratio in its lower panel, and
``components=`` selects among the FSPS keys (``"attenuated"``, ``"agn"``, ...).

This is an FSPS reconstruction, not an exact decomposition of every modular
model. In particular, ``ProspectorAlphaComponents`` does not reproduce all
custom attenuation laws, AGN disk choices or independently normalized line
components. Its ``agn`` output is the FSPS torus. Check the physics and
normalization before interpreting a disagreement as an emulator error;
pass the spectral model itself as ``components`` for the actual modular
prediction.

Checking the emulator against FSPS for one pixel
------------------------------------------------

When the FSPS components and the emulator disagree,
:py:func:`~prospect.utils.sed_diagnostics.diagnose_component_sed` prints a
detailed report for a single pixel: the FSPS switches and libraries in use,
the requested and formed mass, the continuum ratios by wavelength range, and
the effect of alternative input conventions. It compares predictions only and
changes nothing.
