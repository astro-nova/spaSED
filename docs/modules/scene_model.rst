``prospect.models.scene_model``
===============================

The NumPy forward model:
:py:class:`~prospect.models.scene_model.SceneModel`. Used with
:py:mod:`emcee` and :py:mod:`dynesty`; a readable reference
implementation for the JAX version.

Inherits from
:py:class:`~prospect.models.parameters.ProspectorParams`, so it plugs
directly into :py:func:`~prospect.fitting.fitting.lnprobfn` and
the existing prior machinery.

.. currentmodule:: prospect.models.scene_model

SceneModel
----------

.. autoclass:: SceneModel
   :no-members:

**Purpose.** Maps a parameter vector :math:`\theta` to a list of
predicted images, one per filter, via the forward-model pipeline of
:doc:`../algorithm/forward_model`.

**Construction.** Two parameter-spec dictionaries are required:

* ``shared_config`` — parameters that apply to the whole scene
  (e.g. ``zred``).
* ``spatial_config`` — parameters that vary per pixel. Each spec's
  ``N`` is the *per-pixel* count. The constructor expands each spec
  to ``n_pix * N`` by tiling ``init``, ``init_disp``, and the prior
  bounds.

The combined configuration is handed to
:py:class:`~prospect.models.parameters.ProspectorParams.__init__` with
the theta ordering :math:`[\theta_s; \theta_p]` (shared then spatial).

See :doc:`../algorithm/parameter_system` for the full discussion.

Public methods
^^^^^^^^^^^^^^

.. automethod:: SceneModel.predict

The forward model. Steps:

1. ``set_parameters(theta)`` — writes :math:`\theta` into
   ``self.params`` using the ``ProspectorParams`` machinery.
2. ``_build_pixel_params`` + ``sps.update(...)`` — pushes shared scalars
   and spatial vectors into the speculator source.
3. ``sps._build_theta_batch`` + ``sps.log_spectrum_batch`` — the batched
   neural-emulator forward pass, producing a
   :math:`(n_{\text{pix}}, n_\lambda)` rest-frame log-luminosity.
4. Exponentiate and apply ``_compute_flux_norms`` (mass, distance,
   :math:`(1+z)`) to get :math:`F_\lambda` in erg s⁻¹ cm⁻² Å⁻¹.
5. For each observation, call ``_predict_image``.

Returns ``(predictions, 1.0)``. The trailing ``1.0`` is the "surviving
mass fraction" expected by the Prospector interface; speculator does
not track mass loss, so it is fixed at 1.

.. automethod:: SceneModel.get_pixel_map

Utility to reshape a spatial parameter's flat vector back to a 2-D
(or 3-D for multi-component) map. This is the inverse of the tiling
done by the constructor.

Private methods (documented for completeness)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``_expand_prior(prior, n_total)`` (staticmethod)
   Takes a scalar prior and returns a new prior where every entry in
   ``prior.params`` has been tiled to length ``n_total``. This makes
   the prior evaluate element-wise when compared against a
   spatial-parameter vector.

``_build_pixel_params()``
   Collects the current ``self.params`` dictionary in the form
   speculator expects: shared parameters as scalars, spatial
   parameters as their full flattened vectors. Passed to ``sps.update``.

``_get_shared_param(name, default)``
   Returns a shared parameter's value as a Python scalar, with a
   default. Only used for ``zred`` and ``lumdist``.

``_compute_flux_norms()``
   Converts per-pixel rest-frame luminosity density to observed-frame
   flux density. Implements Equation :eq:`fluxnorm` from
   :doc:`../algorithm/sed_emulator`. Honours ``logmass`` in preference
   to ``mass`` when present.

``_predict_image(obs, flambda_batch, obs_wave)``
   The per-observation tail of the forward model: filter projection,
   reshape to :math:`(n_y, n_x)`, PSF convolution, flux-conserving
   rebinning. Returns a 2-D model image matching ``obs.flux.shape``.

``_filter_project_batch(obs, flambda_batch, obs_wave)``
   Projects all pixel spectra through one filter by looking up (or
   computing and caching) the integration weights for that filter.

``_compute_filter_weights(filt, obs_wave)`` (staticmethod)
   Constructs the normalised integration weights
   :math:`w_k = T(\lambda_k)\, \lambda_k\, \Delta\lambda_k /
   \mathrm{ABzp}` (see :eq:`fweights`). Called once per filter.

``_rebin(model_image, output_shape)``
   Flux-conserving bilinear resize from the model grid to the
   observation grid. Returns ``model_image`` unchanged if shapes
   already match.

Caching
^^^^^^^

``SceneModel`` caches the filter integration weights in a dict keyed
by ``obs.filter_name``. Because the weights depend on the observed
wavelength grid — which in turn depends on ``zred`` — the cache is
valid as long as ``zred`` is fixed. If redshift is a *free* parameter
in the sampler, the cache should be invalidated between calls; in
practice, redshift is usually tightly constrained from the bands and
the initial ``zred`` is a good enough reference grid for the
trapezoidal weights. See the discussion in
:doc:`../algorithm/filter_projection`.
