Common errors
=============

``Model and observation footprints differ``
   An image does not cover exactly the model grid's footprint. Check the image
   shape, its pixel scale and ``spatial_offset``; for a deliberate halo or crop,
   pass ``allow_partial_overlap=True`` (:doc:`/guide/observations/images`).
``Observation model_pixel_scale differs from PixelGrid``
   The observation was built with a ``model_pixel_scale`` that is not the
   grid's; pass ``model_pixel_scale=grid.pixel_scale``.
``The model grid must be at least as fine as each observation``
   An image has smaller pixels than the model grid. Use a finer grid, or rebin
   the image (:doc:`/guide/observations/rebinning`).
``Filter ... has no SPS wavelength coverage``
   The redshifted filter curve lies outside the model's wavelength grid, for
   example a band beyond 30 µm × (1 + z) with the emulator.
``JaxSceneModel does not support 'depends_on'``
   Use ``param_ties`` in the spectral model instead
   (:doc:`/guide/spectral/linking`).
``Unsupported JAX prior type``
   Only the prior classes listed in :doc:`/guide/initialization/parameters`
   can be used.
``... tied through param_ties; they follow other parameters and cannot be set``
   A tied parameter appears in the parameter configuration; remove it.
``No default for required parameters [...]; pass them in init=``
   A parameter without a default (such as ``logzsol``, or ``dust2`` for the
   emulator as trained) was neither fixed nor freed.
``Component '...' requires quantity '...'``
   A component needs a physical quantity that no other component provides, for
   example ``AGNTorus("fagn")`` without an intrinsic stellar component. Add a
   provider, use another normalisation, or tie the quantity
   (:doc:`/guide/spectral/linking`).
``The scene likelihood supports only independent Gaussian image noise``
   The likelihood is an independent Gaussian per pixel; outlier and covariance
   noise models are not supported. Mask outliers instead, and inflate the
   uncertainties for correlated noise.
``zred must be a shared scalar parameter``
   Redshift cannot vary per pixel.
A table is not found and python-fsps is not installed
   The error message gives the ``build_spased_data.py`` command to run on a
   machine with FSPS (:doc:`/guide/installation/data`).
