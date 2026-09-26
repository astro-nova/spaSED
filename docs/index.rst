Prospector 2D
=============

Prospector 2D is a framework for spatially resolved fitting of spectral energy
distributions. It extends `Prospector <https://github.com/bd-j/prospector>`_
(Johnson et al. 2021) from one spectrum per galaxy to one spectrum per pixel,
and fits every pixel of a set of multi-wavelength images at the same time. The
result is a set of posterior maps of stellar mass, star formation history,
metallicity, dust and AGN emission across the galaxy.

The method is built around a single forward model of the galaxy. The model
lives on a fine pixel grid, where each pixel has its own spectrum. For every
photometric band, that spectrum is projected through the filter, the resulting
image is convolved with the band's own PSF, and it is then integrated over the
band's own pixels before being compared with the data. Images with very
different resolutions (for example HST at 0.05"/pix alongside Spitzer at
0.6"/pix) can therefore be fitted together without degrading any of them to a
common resolution. Neighbouring pixels are linked through spatial priors, and
the whole posterior is differentiable, which is what makes it possible to
explore tens of thousands of parameters with gradient-based sampling.

How this documentation is organised
-----------------------------------

The documentation has three parts, written for different readers.

:doc:`tutorial/index`
   A step-by-step guide to using the library: preparing the images, choosing a
   spectral model and its parameters, setting spatial priors, running the fit,
   and exploring the results, including maps, model images and the fitted
   spectra of pixels and apertures. Start here if you want to fit your own
   data.

:doc:`review/index`
   A detailed description of how every part of the library works: the forward
   model and its geometry, the stellar emulator and each emission mechanism,
   the likelihood and priors, the optimiser, the mass-matrix estimators and
   reparameterisations, the sampler, and the numerical-precision measures that
   let it run in single precision. It is written as source material for a
   methods paper, with the equations, the reasoning behind each choice, and
   references.

:doc:`api/index`
   A summary of the public classes and functions, with their signatures,
   arguments and return values, grouped by module.

.. toctree::
   :maxdepth: 2
   :caption: User's tutorial

   tutorial/index

.. toctree::
   :maxdepth: 2
   :caption: Technical review

   review/index

.. toctree::
   :maxdepth: 2
   :caption: API summary

   api/index

.. toctree::
   :maxdepth: 1
   :caption: Reference

   glossary

Indices
-------

* :ref:`genindex`
* :ref:`search`
