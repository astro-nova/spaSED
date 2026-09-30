prospect.plotting
=================

.. automodule:: prospect.plotting.figuremaker
   :members: FigureMaker


prospect.plotting.utils
-----------------------

.. automodule:: prospect.plotting.utils
   :members: sample_prior, sample_posterior

prospect.plotting.sfh
---------------------

.. automodule:: prospect.plotting.sfh
   :members: sfh_quantiles, parametric_sfr, nonpar_recent_sfr, parametric_mwa, nonpar_mwa

prospect.plotting.corner
------------------------

.. automodule:: prospect.plotting.corner
   :members: quantile, marginal, corner


Scene SEDs and physical components
---------------------------------

``plot_scene_sed`` accepts SED dictionaries evaluated at posterior draws.
The central spectrum and photometry are their pointwise medians unless
``best_fit`` is supplied explicitly. The shaded spectral interval and
photometric error bars always span the 16th and 84th percentiles of all
draws. ``N_samples`` limits only the number of individual spectra displayed;
``None`` displays all draws and ``0`` hides the individual spectra.
Passing a dictionary as ``sed`` alongside ``samples`` supplies observation
and display metadata; use ``best_fit=sed`` explicitly to center the plot on
that dictionary's model instead of the posterior median.

For example, using a circular aperture with a 1 arcsec radius::

    from prospect.plotting.sed import plot_scene_sed, plot_scene_components

    draws = [model.aperture_sed(theta, observations, sps,
                                pixel=(iy, ix), radius=1.0,
                                apply_psf=True)
             for theta in theta_draws]
    ax, residual_ax = plot_scene_sed(samples=draws, N_samples=30)

    best = model.aperture_sed(theta_best, observations, sps,
                              pixel=(iy, ix), radius=1.0,
                              apply_psf=True)
    ax, residual_ax = plot_scene_sed(samples=draws, best_fit=best,
                                     N_samples=30)

``aperture_sed`` defaults to ``apply_psf=True``. Each band's model-pixel
spectra are convolved with that band's PSF, resampled onto its observed
grid, and summed over the same unmasked aperture pixels used for the
observed photometry. This includes light scattered into the aperture from
model pixels outside it. Observations retain their measured uncertainties;
the data are not deconvolved.

There is one aperture spectrum per band because the PSFs differ. The plot
uses those spectra and their band-specific photometry; posterior quantiles
are taken across draws separately for each band. ``band_spectra`` stores
the full spectra, while ``phot`` and ``phot_model`` store the corresponding
PSF-applied photometry. ``spectrum_intrinsic`` and ``phot_intrinsic`` remain
available for explicitly requesting a comparison without the PSF.
For display, each PSF-weighted spectrum is shown over its own filter's
transmission range (above 1% of peak throughput). Where filter curves are
unavailable, the full per-band spectra are displayed. Bands are never
averaged together to manufacture a single aperture spectrum.

To avoid convolving a full spatial-spectral cube, extraction maps each
observed aperture back through the spatial projection and sums the
contributing model spectra with these weights. This uses the same PSF and
resampling operator as ``model.predict``. Photometry is projected from the
resulting spectra, avoiding a second whole-scene prediction. Displayed draw
spectra are batched into Matplotlib line collections.

An intrinsic model-pixel SED can be plotted without observations::

    draws = [model.pixel_sed(theta, observations, sps, pixel=(iy, ix))
             for theta in theta_draws]
    ax, _ = plot_scene_sed(samples=draws, N_samples=30,
                            apply_psf=False)

Setting ``apply_psf=False`` selects intrinsic spectra and photometry. If
observed photometry is present, a warning explains the spatial-response
mismatch, but the plot still displays the observations and comparison.
The former ``psf_uncorrected=True`` plotting argument is an alias for this
selection; it no longer hides observations. Plotting defaults to the mode
recorded by extraction. Requesting PSF-applied plots requires dictionaries
with the corresponding per-band spectra; plotting cannot reconstruct the
spatial information from an intrinsic aperture spectrum alone.

The same posterior summaries are available for physical decompositions.
With the fitted ``SpectralModel`` as ``components``, each emitter of the
model gets its own (attenuated) spectrum, and ``components=`` of the plot
selects which are drawn, by component name or emitter class::

    component_draws = [
        model.component_sed(theta, sm, pixel=(iy, ix),
                            radius=1.0, observations=observations,
                            apply_psf=True)
        for theta in theta_draws
    ]
    ax, _ = plot_scene_components(
        samples=component_draws, N_samples=30,
        components=["SpeculatorContinuum", "NebularLines", "AGNDisk"])

Stellar age ranges come from FSPS, since the emulator cannot split the
SFH: pass ``age_ranges=[(0, 1e8), (1e8, 14e9)]`` together with
``age_model=ProspectorAlphaComponents()``; ``show_age_bins`` toggles them
in the plot. A ``ProspectorAlphaComponents`` as ``components`` instead
gives the full FSPS decomposition (for the emulator-only model).

Component aperture extraction applies each band's spatial projection to
every physical component and age bin. ``band_components`` holds the
per-band spectra and ``component_phot`` holds their matched photometry.
An aperture requires ``observations`` by default; a call without a radius
still returns an intrinsic model-pixel decomposition.
An intrinsic comparison uses ``apply_psf=False`` and produces the same
warning when observations are supplied. FSPS evaluations (age ranges,
or the FSPS decomposition) run per pixel; PSF wings can increase the
number of contributing pixels, which is limited by ``max_pixels``.
Limiting displayed draws with ``N_samples`` does not reduce the number of
FSPS evaluations needed to generate their input dictionaries.

Filter transmission curves appear below the SED, colored from blue to red
by effective wavelength. Diagnostic line markers use rest wavelengths
shifted by ``1 + zred`` onto the observed wavelength axis. Filters and
redshift are included in newly generated dictionaries; older dictionaries
can supply them with the ``filters`` and ``zred`` plotting arguments.
The bandpass axis is accessible as ``ax.scene_bandpass_ax``.

.. automodule:: prospect.plotting.sed
   :members: plot_scene_sed, plot_scene_components
