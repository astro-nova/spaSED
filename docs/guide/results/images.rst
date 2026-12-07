Model images and residuals
==========================

:py:meth:`~spased.models.jax_scene_model.Model.predict` returns the
model image of every band for a parameter vector, on each image's own pixel
grid, after the PSF convolution and pixel integration:

.. code-block:: python

   model_images, _ = model.predict(theta, obs, sm)
   bands = obs.prepare(model.pixel_grid)      # each band on the model grid (error floor applied)
   for o, im in zip(bands, model_images):
       chi = np.where(o.mask, (o.flux - np.asarray(im)) / o.uncertainty, np.nan)
       print(f"{o.filter_name:20s} rms chi = {np.sqrt(np.nanmean(chi**2)):.2f}")

The :math:`\chi` maps are the most direct check of a fit. Coherent structure
in them usually means something specific:

* a ring or a dipole around a bright nucleus: a PSF that is too narrow, too
  wide or off-centre;
* a gradient across the image: a background or alignment problem;
* a residual with the shape of the galaxy in one band only: a zeropoint or
  filter issue.

:py:meth:`~spased.models.jax_scene_model.Model.predict_model_grid`
returns the images on the fine model grid, before the PSF and pixel
integration: the model's view of what is physically there in each band.

.. code-block:: python

   fine_images, _ = model.predict_model_grid(theta, obs, sm)   # one (ny, nx) per band

A data / model / residual figure
--------------------------------

Share the flux scale of the first two panels and use a symmetric residual
scale:

.. code-block:: python

   import matplotlib.pyplot as plt

   b = 0
   o, prediction = bands[b], np.asarray(model_images[b])
   good = o.mask                               # True = good pixel on the prepared band
   vmin, vmax = np.percentile(o.flux[good], [1, 99])
   chi = np.where(good, (o.flux - prediction) / o.uncertainty, np.nan)
   fig, axes = plt.subplots(1, 3, figsize=(10, 3), layout="constrained")
   for ax, arr, title in zip(axes[:2], [obs.flux, prediction], ["Data", "Model"]):
       im = ax.imshow(np.where(good, arr, np.nan), origin="lower", vmin=vmin, vmax=vmax)
       ax.set_title(title)
   fig.colorbar(im, ax=list(axes[:2]), label="maggies / observed pixel")
   residual = axes[2].imshow(chi, origin="lower", cmap="RdBu_r", vmin=-5, vmax=5)
   axes[2].set_title("(Data - model) / uncertainty")
   fig.colorbar(residual, ax=axes[2], label="standardized residual")

The axes are observed pixel indices, not sky coordinates; use common angular
extents when comparing bands with different pixel scales.

To see how well the posterior as a whole reproduces the data, compute the
images for a few dozen random samples and look at the spread; both methods
accept any parameter vector.

.. note::

   Figure to add: data, model and residuals in every band of the
   :doc:`/guide/quickstart` fit.
