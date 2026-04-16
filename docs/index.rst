Prospector 2D
=============

**Prospector 2D** is a framework for *spatially-resolved* spectral energy
distribution (SED) fitting. It extends the
`Prospector <https://github.com/bd-j/prospector>`_ code
(Johnson et al. 2021) from one SED per galaxy to one SED per pixel,
recovering 2D maps of stellar population parameters — stellar mass,
dust attenuation, metallicity, star formation history, and AGN
contribution — while respecting the native angular resolution and PSF of
every input image.

Unlike pixel-by-pixel tools that first degrade every image to the worst
common resolution, Prospector 2D fits a *single* forward model. The model
lives on a fine pixel grid that is convolved, in each filter, with that
band's PSF and then resampled to that band's pixel scale before being
compared to data. This keeps information from high-resolution bands
(e.g., HST, JWST) intact when fitting jointly with coarser bands
(e.g., Spitzer, WISE).

This portal documents the **algorithm** and the **implementation**
with enough mathematical and software detail to be cited in a methods
paper. Each module section lists the purpose of every public function,
its arguments, and the design rationale behind numerical or
architectural choices.

Two back-ends are provided:

* **NumPy** — used with emcee and dynesty; suitable for small model grids
  (:math:`\lesssim 10 \times 10`) and as a readable reference implementation.
* **JAX** — fully differentiable; used with BlackJAX NUTS for large grids
  (:math:`\gtrsim 10 \times 10`), where gradient-based sampling is
  essential to converge in a reasonable number of likelihood evaluations.

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   overview
   installation
   usage

.. toctree::
   :maxdepth: 2
   :caption: Algorithm

   algorithm/index
   algorithm/forward_model
   algorithm/sed_emulator
   algorithm/filter_projection
   algorithm/psf_convolution
   algorithm/resampling
   algorithm/parameter_system
   algorithm/priors
   algorithm/likelihood
   algorithm/sampling
   algorithm/initialization

.. toctree::
   :maxdepth: 2
   :caption: Modules

   modules/index
   modules/pixel_grid
   modules/image_observation
   modules/scene_model
   modules/jax_scene_model
   modules/speculator_basis
   modules/jax_speculator_basis
   modules/spatial_priors
   modules/initialization
   modules/likelihood
   modules/jax_sampling

.. toctree::
   :maxdepth: 1
   :caption: Reference

   design_choices
   glossary

Indices
-------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
