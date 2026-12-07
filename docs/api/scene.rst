The scene model
===============

The model grid, the scene model, and the helpers that prepare starting values
and geometry. A :doc:`parametric point source </guide/initialization/point_source>`
can supply a spatial field from shared source parameters.

``spased.models.pixel_grid``
------------------------------

.. py:module:: spased.models.pixel_grid

.. py:class:: PixelGrid(n_x, n_y, pixel_scale, center=(0.0, 0.0))

   The fine grid on which the scene is modelled.

   :param int n_x: Number of pixels along x.
   :param int n_y: Number of pixels along y.
   :param float pixel_scale: Pixel size in arcsec.
   :param center: Physical ``(y, x)`` coordinate of the grid midpoint.

   .. py:attribute:: n_x
                     n_y
                     n_pix
                     pixel_scale
                     center

      The grid's size, number of pixels, pixel scale and centre.

   .. py:property:: shape

      ``(n_y, n_x)``.

   .. py:property:: extent

      Physical ``(height, width)`` of the footprint, in arcsec.

   .. py:method:: rebin_factor(obs_pixel_scale)

      The integer ratio of an observation's pixel scale to the model's; raises
      if the ratio is not an integer or is below one. Informational only: the
      forward model resamples with exact overlaps and needs no integer ratio.

   .. py:method:: rebinned_shape(obs_pixel_scale)

      The shape of the smallest centred grid at ``obs_pixel_scale`` that
      covers the model footprint.

``spased.models.parameter_layout``
------------------------------------

.. py:module:: spased.models.parameter_layout

.. py:class:: ParameterLayout(shared_config, spatial_config, grid_shape)

   The scene's parameters in their field shapes (shared ``(N,)``, spatial
   ``(n_y, n_x)`` or ``(n_y, n_x, N)``) and the flat vector ``theta`` of the
   free ones. ``theta`` holds the free parameters in declaration order,
   shared first, each field in C order (pixel-major, components last): the
   same order as the earlier ``ProspectorParams``-based model. Immutable;
   ``Model.layout`` is one.

   .. py:attribute:: grid_shape
                     n_pix
                     ndim
                     names
                     shared_names
                     spatial_names
                     free_names
                     theta_index
                     n_per_pixel

      Structure: the grid, the length of ``theta``, the parameter names, the
      ``{name: slice}`` of the free ones, and ``{name: N}`` of the spatial ones.

   .. py:method:: spec(name)

      The :py:class:`ParameterSpec` (``scope``, ``n``, ``shape``, ``free``,
      ``init``, ``prior``, ``units``, ``index``) of a parameter. ``prior`` is
      the configured prior, with any per-pixel parameters reshaped to the
      field so it broadcasts.

   .. py:method:: unpack(theta, xp=None)

      ``{name: field}`` for every parameter: free ones from ``theta``, fixed
      ones from ``init``. ``xp=numpy`` returns host copies; the default
      (``jax.numpy``) is traceable.

   .. py:method:: pack(params)

      The flat ``theta`` of the free parameters in ``params``.

   .. py:method:: bounds()
                  field_bounds(name)
                  prior_scales()
                  field_scale(name)

      Prior support and the half-width of the central 68% prior interval,
      flat over ``theta`` or field-shaped for one parameter.

   .. py:method:: build_log_prior()

      JAX ``theta -> sum of the parameter log-priors``, each evaluated on the
      field-shaped value.

   .. py:method:: pixel_blocks()
                  shared_indices()

      Index tables of the per-pixel preconditioning blocks and of the free
      shared parameters.

   .. py:method:: locate(i)
                  labels()

      Where flat index ``i`` lives, ``(name, (iy, ix) or None, component or
      None)``, and one label per entry of ``theta``.

``spased.models.jax_scene_model``
-----------------------------------

.. py:module:: spased.models.jax_scene_model

.. py:class:: Model(components, params, pixel_grid, spatial_priors=None, emulator=None, extra_shared=None, verbose=True, trim_wavelengths=True)

   The scene model: spectral components, parameters, grid and spatial
   priors; the differentiable forward model, the log-posterior used by the
   samplers, and the extraction of spectra.

   :param ModelComponents components: the per-pixel spectral model.
   :param dict params: group names under ``shared``, ``spatial`` and optionally
      ``parametric`` (see :doc:`/guide/initialization/point_source`), or supply
      the flat form ``{name: {"spatial", "free", "init", "prior"}}`` (see
      :py:meth:`~spased.spectral.ModelComponents.scene_configs`). Fixed
      ``init`` values are the model's values; free ones are provisional
      starting values (finite, inside the prior) until the initialization
      stage replaces them. ``init`` and the prior's parameters may be maps of
      shape ``(n_y, n_x)`` / ``(n_y, n_x, N)``.
   :param PixelGrid pixel_grid: The model grid.
   :param spatial_priors: a spatial prior, a list or a
      :py:class:`~spased.priors.SpatialPriorSet`; validated here (each acts on
      free spatial maps, at most one per parameter).
   :param emulator: an already-built photometry emulator, or None (the
      pipeline's ``prepare_model`` builds, loads or validates one).
   :param dict extra_shared: shared-config entries outside the spectral model
      (e.g. :py:func:`~spased.priors.radial_center_config`).
   :param verbose: Default output level of the fitting functions the model is
      passed to (0 silent, 1 short, 2 full); their ``verbose=None`` uses it.

   Attributes: ``components``, ``spatial_priors``, ``emulator``, ``layout``
   (the :py:class:`~spased.models.parameter_layout.ParameterLayout`),
   ``params`` (current values in field shape: ``(N,)`` shared,
   ``(n_y, n_x[, N])`` spatial), ``theta``, ``theta_index``, ``ndim``,
   ``free_params``, ``fixed_params``, ``set_parameters(theta)`` and
   ``theta_labels()``. ``fingerprint()`` is a content hash of the model's
   definition (used to detect changed inputs).

   .. py:classmethod:: from_configs(shared_config, spatial_config, pixel_grid, components=None, spatial_priors=None, emulator=None, verbose=True, trim_wavelengths=True)

      A model from prepared Prospector-style configs (``N``, ``isfree``,
      ``init``, ``prior``), e.g. from ``presets``.

   .. py:method:: prepare_obs(observations, sps)

      Validate the observations against the grid and cache the constants of
      the forward model: PSFs, overlap matrices, filter weights (or filter
      curves, for a free redshift) and the luminosity distance. Called
      automatically by every method that needs it; the cache is rebuilt when
      its inputs change.

      :raises ValueError: for mismatched pixel scales or footprints, an image
         finer than the grid, a spatial ``zred``, or a filter with no
         wavelength coverage.

   .. py:method:: predict(theta, observations, sps=None, **extras)

      Model images for a parameter vector, on each observation's pixel grid,
      after PSF convolution and resampling. Updates the model's parameters.

      :returns: ``(images, 1.0)``, with ``images`` a list of JAX arrays in the
         order of ``observations``.

   .. py:method:: predict_model_grid(theta, observations, sps=None, **extras)

      As :py:meth:`predict`, but returns one ``(n_y, n_x)`` image per band on
      the model grid, without PSF or resampling.

   .. py:method:: build_log_posterior_fn(observations, sps, spatial_priors=None, barrier_k=None, mass_chol=None, u_ref=None, include_transform_jacobian=True)

      Build the log-posterior as a pure JAX function of the sampler's
      coordinates.

      :param spatial_priors: A :py:class:`~spased.priors.SpatialPriorSet`.
      :param mass_chol: ``(n_pix, k, k)`` Cholesky factors of per-pixel mass
         blocks; applies ``u = L^{-T} w`` per pixel. The block layout (all
         spatial values, or only single-component parameters) is detected
         from ``k``.
      :param u_ref: Re-centre on this point in bare unconstrained coordinates,
         or ``"init"`` for the model's current parameters; the data term is
         then evaluated in delta-chi-squared form.
      :param bool include_transform_jacobian: Include the bijection's
         log-Jacobian (True for sampling, False for the physical-space MAP).
      :returns: ``(log_posterior_fn, constrain_fn, unconstrain_fn)``.
         ``log_posterior_fn`` carries ``lnp_offset``, ``chi2_ref`` and
         ``u_ref`` attributes. ``constrain_fn`` maps sampler coordinates to
         physical parameters and ``unconstrain_fn`` the reverse; both carry
         ``u_to_z`` and ``z_to_u``, which map between bare unconstrained and
         sampler coordinates.
      :raises TypeError: for unsupported noise models or ``depends_on``.

      ``barrier_k`` is ignored and kept only for backward compatibility.

   .. py:method:: get_pixel_map(param_name)

      The current values of a spatial parameter as ``(n_y, n_x)``, or
      ``(n_y, n_x, N)``.

   .. py:method:: predict_scene(theta, observations, sps=None, component_breakdown=True, include_dustfree=False, chunk_size=256)

      Everything the model predicts at ``theta``, computed once: the full
      spectral model (never the photometry emulator) at every model pixel,
      each pixel's observed-frame spectrum per emitting component, its band
      fluxes (filter projection) and those images through each band's PSF
      and pixels. Sets the model's parameters to ``theta``.

      :param theta: One parameter vector ``(ndim,)``; predict draws one at a
         time.
      :param observations: The :py:class:`~spased.observation.ObservationSet`
         (prepared on the model grid here).
      :param sps: Default the model's own components; a legacy emulator
         basis gives the total only.
      :param bool component_breakdown: Keep each emitting component's spectra
         and images (default); False keeps only the totals.
      :param bool include_dustfree: Also keep every spectrum without dust
         attenuation (``spectra_dustfree``, spectra only): other stages (IGM,
         ...) still applied, dust emission unchanged. Needs a
         ModelComponents; doubles the memory of the spectra.
      :param int chunk_size: Model pixels evaluated together.
      :returns: A :py:class:`~spased.models.ScenePrediction`.

.. py:class:: spased.models.ScenePrediction

   The prediction of :py:meth:`Model.predict_scene`. Attributes:
   ``theta``, ``zred``, ``wavelength`` (observed frame, Å), ``components``
   and ``component_types`` (emitter names in model order and their classes),
   ``spectra`` (name -> ``(n_pix, n_wave)`` float32, maggies),
   ``spectra_dustfree`` (the same without dust attenuation, or None),
   ``fine_images`` (``"total"`` and each component -> ``(n_band, n_y, n_x)``),
   ``images`` (``"total"`` and each component -> each band's image on its
   observed pixels), ``filters``, ``filter_names``, ``filter_wavelength``.

   .. py:method:: pixel_sed(pixel)

      One model pixel, before the PSF.

      :param pixel: Model-grid index ``(iy, ix)``.
      :returns: A dict with ``wavelength`` (Å), ``spectrum`` = ``total`` and
         one spectrum per name in ``components`` (maggies, lines drawn into
         their wavelength bins), ``phot`` = ``phot_intrinsic`` and
         ``component_phot`` (the pixel's band fluxes), ``zred``, ``filters``,
         ``filter_names``, ``filter_wavelength``, ``pixel``, ``sed_kind`` and
         ``apply_psf`` (False); with dust-free spectra, ``dustfree``
         (``"total"`` and each component -> spectrum without dust
         attenuation).

   .. py:method:: aperture_sed(aperture, apply_psf=True)

      An aperture, with the observed photometry in the same aperture.

      :param aperture: A photutils pixel aperture (circular, elliptical,
         rectangular, annulus, ...) with one position, in model-grid pixel
         coordinates ``(x, y)`` (model pixel ``(iy, ix)`` is at ``(ix, iy)``);
         each band gets the same aperture on the sky, on its own pixels, with
         exact overlap weights.
      :param bool apply_psf: Model photometry from each band's model image on
         its observed pixels (default), which matches the observed
         photometry; False uses the intrinsic photometry (with a warning).
      :returns: The keys of :py:meth:`pixel_sed` (spectra summed over the
         model pixels in the circle, no PSF), plus ``phot_obs``,
         ``phot_unc`` (:math:`\sqrt{\sum w^2\sigma^2}`), ``masked_fraction``,
         ``phot_intrinsic`` and, with the PSF, ``phot_model`` (= ``phot``),
         and ``aperture``, ``aperture_label``, ``position`` (the centre,
         ``(y, x)`` arcsec), ``n_pixels``.

.. py:function:: rebin_to_pixel_scale(image, psf, new_pixel_scale, pixel_scale, renormalize_psf=True, psf_odd=True)

   Rebin an image and its PSF to a new pixel scale, on the host: exact
   overlaps for the image, interpolation onto a centred odd grid for the PSF.

   :returns: ``(image_out, psf_out, new_pixel_scale)`` as numpy arrays and a
      float. The output footprint covers the input, padded to whole pixels.

``spased.models.initialization``
----------------------------------

.. py:module:: spased.models.initialization

.. py:function:: initialize_logmass_from_image(observation, pixel_grid, band, zred, ml_ratio=None, logmass_floor=5.0, verbose=1)

   A starting ``logmass`` map from one image: a Sérsic fit for the shape, the
   image's total flux and a mass-to-light ratio for the total mass. The image
   must be in maggies. Prints its intermediate results.

   :param observation: An :py:class:`~spased.observation.image_observation.ImageObservation`.
   :param pixel_grid: The :py:class:`~spased.models.pixel_grid.PixelGrid`.
   :param str band: Rest-frame band traced by the image, a key of
      :py:data:`DEFAULT_ML_RATIOS`; ignored if ``ml_ratio`` is given.
   :param float zred: Redshift, for the distance modulus.
   :param float ml_ratio: Mass-to-light ratio in M☉/L☉.
   :param float logmass_floor: Minimum ``logmass`` per pixel.
   :returns: ``(logmass_map, logmass_flat, sersic_params)``: the
      ``(n_y, n_x)`` map, the same flattened in row-major order, and the
      Sérsic parameters on the observation grid.

.. py:function:: fit_sersic_2d(image, mask=None, x0_init=None, y0_init=None)

   Bounded least-squares fit of a 2D Sérsic profile.

   :param mask: ``True`` = good pixel (the internal convention).
   :returns: ``(params, model_image)``, with ``params`` holding ``I_e``,
      ``r_e``, ``n``, ``x0``, ``y0``, ``ellip`` and ``theta``.

.. py:function:: sersic_2d(coords, I_e, r_e, n, x0, y0, ellip, theta)

   Evaluate a 2D Sérsic profile on ``coords = (y, x)`` pixel grids.

.. py:data:: DEFAULT_ML_RATIOS

   Mass-to-light ratios (Chabrier IMF, Bell et al. 2003) for the rest-frame
   bands ``u, g, r, i, z, J, H, K``: 2.0, 1.8, 1.5, 1.2, 1.0, 0.8, 0.6, 0.5.

``spased.models.image_geometry``
----------------------------------

.. py:module:: spased.models.image_geometry

Host-side (numpy) geometry for aligned grids of integrated fluxes.

.. py:function:: centered_edges(n, pixel_scale, center=0.0)

   The ``n + 1`` pixel edges of a grid centred on ``center``.

.. py:function:: overlap_matrix_1d(n_in, n_out, input_scale=1.0, output_scale=None, input_center=0.0, output_center=0.0)

   The ``(n_out, n_in)`` matrix of physical overlaps divided by the input
   pixel size; covered columns sum to one.

.. py:function:: resample_flux(image, input_scale, output_scale, output_shape=None, input_center=(0.0, 0.0), output_center=None)

   Area-resample an integrated-flux image, ``Wy @ image @ Wx.T``.

.. py:function:: resample_psf(psf, input_scale, output_scale, normalize=True)

   Interpolate a centred PSF onto an odd grid at a new pixel scale (cubic
   spline at physical pixel centres, negatives clipped), normalised to unit
   sum by default. Warns when an even PSF narrower than about one pixel needs
   a half-pixel interpolation.

.. py:function:: covering_size(n_in, input_scale, output_scale, odd=False)

   The smallest number of output pixels whose centred footprint covers the
   input.

.. py:function:: pixel_center(index, n, pixel_scale, center=0.0)

   Physical coordinate of the centre of a pixel.

.. py:function:: observation_to_model_pixel(position, observation, pixel_grid)

   Map a fractional ``(y, x)`` pixel position on an observed image to
   model-grid pixel coordinates, using the observation's ``pixel_scale`` and
   ``spatial_offset``. Used to centre a ``RadialDecayPrior`` on a measured
   peak.
