The model grid
==============

A :py:class:`~spased.models.pixel_grid.PixelGrid` defines the field that is
fitted and the resolution of the parameter maps:

.. code-block:: python

   grid = PixelGrid(n_x=40, n_y=40, pixel_scale=0.05)   # a 2" x 2" field
   print(grid.shape, grid.extent)                        # (40, 40), (2.0, 2.0) arcsec

Every model pixel carries its own set of spatial parameters, so the grid
decides both the resolution of the maps and the size of the problem. A few
things guide the choice:

* **Sample the sharpest PSF.** The model pixels should be no larger than about
  half the FWHM of the sharpest PSF among your bands, so that the model can
  represent everything the best image resolves. For HST WFC3/IR (FWHM of about
  0.18") a grid of 0.06–0.09" is reasonable; for ground-based seeing of 0.7",
  a grid of about 0.3" is plenty.
* **Do not go much finer than that.** The number of free parameters grows with
  the number of model pixels, and so does the cost of each gradient. A grid
  finer than the data can constrain gives maps whose pixel-to-pixel structure
  is set by the spatial priors rather than by the data.
* **The model grid must be at least as fine as every image.** Model pixels are
  integrated into each image's pixels, never the other way round, and an image
  finer than the model grid is rejected.
* **Leave some room around the galaxy.** The PSF convolution assumes there is
  no emission outside the model grid, so light near the edge of the grid is
  convolved as if the surroundings were empty. A margin of about one PSF width
  around the region with appreciable flux avoids an edge effect.

The grid is centred on ``center=(y, x)``, which is ``(0, 0)`` by default. Only
positions relative to this centre matter, and all images are placed relative
to it (:doc:`images`).
