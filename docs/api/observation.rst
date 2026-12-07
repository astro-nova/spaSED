Observations
============

``spased.observation.observation_set``
--------------------------------------

.. py:module:: spased.observation.observation_set

.. py:class:: ObservationSet(sky_center=None, wcs=None, zred=None)

   Every band of one source at its native resolution, without the model
   grid. Prepared on the model grid by :py:meth:`prepare`. ``zred`` is
   metadata (the fit takes the redshift from the model); when set,
   :py:meth:`plot_thumbnails` shows kpc per pixel.

   .. py:method:: add_band(name, image, uncertainty, psf, filter, pixel_scale, flux_unit, zeropoint=None, mask=None, psf_supersampling=1.0, error_floor=None, spatial_offset=(0.0, 0.0), allow_partial_overlap=False)

      Validate and store a band. ``image`` is flux per pixel and
      ``uncertainty`` 1σ in the same units; ``flux_unit`` one of
      ``"counts"``, ``"counts/s"`` (both need the AB ``zeropoint``),
      ``"maggies"``, ``"nanomaggies"``, ``"Jy"``, ``"mJy"``, ``"uJy"``,
      ``"nJy"``. ``mask`` ``True`` = excluded; non-finite data and
      non-positive uncertainties are excluded too (reasons kept). The PSF is
      checked for centring and normalized (original kept). ``error_floor``
      is applied once when prepared. ``spatial_offset`` ``(dy, dx)`` arcsec
      from the common centre.

   .. py:method:: prepare(pixel_grid)

      One :py:class:`~spased.observation.image_observation.ImageObservation`
      per band on the model grid's pixel scale (cached per grid).

   .. py:method:: plot_thumbnails(subplot_size=2, vmin_mags=24.1, vmax_mags=30.9, vmin_snr=0, vmax_snr=99)
                  plot_psfs(filters=None)
                  plot_sed(rest_frame=True, zred=None, aperture=None, freq_axis=False)

      AB magnitude and S/N per pixel of every band (PSF FWHM ellipse from
      second moments, total magnitude, arcsec/pixel and, with ``zred``,
      kpc/pixel; returns the axes); PSFs; observed photometry with bandpasses, in µJy against rest-frame (at ``zred``,
      default the set's ``zred``) or observed-frame wavelength in µm, optionally
      with the frequency on top (a preview before the model footprint is fixed;
      returns the figure).

   .. py:method:: aperture_photometry(name, height=None, width=None, center=(0.0, 0.0))
                  mask(name)
                  to_hdf5(group)
                  from_hdf5(group)

``spased.observation.image_observation``
------------------------------------------

.. py:module:: spased.observation.image_observation

.. py:class:: ImageObservation(flux, uncertainty, mask, filter_name, psf, pixel_scale, model_pixel_scale, psf_supersampling=1.0, zeropoint=None, error_floor=None, noise=None, name=None, spatial_offset=(0.0, 0.0), allow_partial_overlap=False)

   One image in one band: data, uncertainty, mask, filter, PSF and geometry.

   :param flux: 2D image, in maggies (or in counts, with ``zeropoint``).
   :param uncertainty: 2D 1σ uncertainty in the same units.
   :param mask: 2D boolean, ``True`` = bad pixel. Stored inverted. The
      uncertainty before the error floor is kept as ``uncertainty_input``
      (``input_uncertainty()``) so that the floor is applied once.
   :param filter_name: A sedpy filter name, or a ``sedpy.observate.Filter``.
   :param psf: 2D PSF on the image's pixel scale, or supersampled by
      ``psf_supersampling``. Resampled onto the model grid and normalised.
   :param float pixel_scale: Image pixel scale in arcsec.
   :param float model_pixel_scale: The model grid's pixel scale in arcsec.
   :param float psf_supersampling: PSF pixels per image pixel.
   :param float zeropoint: AB zeropoint; if given, ``flux`` and
      ``uncertainty`` are multiplied by :math:`10^{-0.4\,\mathrm{zp}}`.
   :param float error_floor: Fractional floor added in quadrature,
      :math:`\sigma^2 + (f\,|d|)^2`, after the zeropoint conversion.
   :param noise: The image noise model; default and only supported:
      :py:class:`~spased.likelihood.IndependentGaussian`. A plain
      ``NoiseModel`` without outliers or kernels is accepted as the same.
   :param str name: A label (default ``"image-<filter>"``).
   :param spatial_offset: ``(dy, dx)`` of the image centre from the model
      grid centre, in arcsec.
   :param bool allow_partial_overlap: Allow the image and the model to cover
      different footprints.

   .. py:attribute:: flux
                     uncertainty

      The data and uncertainty in maggies, after the zeropoint and error
      floor.

   .. py:attribute:: mask

      ``True`` = good pixel (the inverse of the input).

   .. py:attribute:: psf

      The PSF on the model grid: odd-sized, centred, summing to one.

   .. py:attribute:: filter_name

      The filter's name (``_filter`` holds the sedpy ``Filter``).

   .. py:method:: rectify()

      Check shapes, mask pixels with non-finite values or non-positive
      uncertainties, and check the PSF normalisation. Called by the scene model.

   .. py:property:: ndata

      Number of pixels.

   .. py:property:: ndof

      Number of unmasked pixels.

   .. py:property:: wavelength

      The filter's effective wavelength, as a one-element array.

   .. py:property:: filternames

      ``[filter_name]``.

   .. py:property:: kind

      ``"image"``.

   The object also supports dictionary-style access (``obs["flux"]``,
   ``obs.get(...)``) for compatibility with Prospector's 1D observations.
