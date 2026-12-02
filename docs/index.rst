spaSED
======

spaSED is a JAX-based framework for spatially resolved fitting of spectral
energy distributions. It combines a modular spectral model with joint image
fitting, spatial priors, and gradient-based inference. Originally developed
from `Prospector <https://github.com/bd-j/prospector>`_
(`Johnson et al. 2021 <Johnson et al. (2021)_>`_), it retains Prospector-derived
code and conventions and supports Prospector-α model configurations.
It fits every pixel of a set of multi-wavelength images at the same time. The
result is a set of posterior maps of stellar mass, star formation history,
metallicity, dust and AGN emission across the galaxy.

For your first fit, follow the :doc:`guide/fitting/index` from integrated
colours to resolved maps. If you already have a starting scene and want to
follow replicas between temperatures, see :doc:`guide/fitting/nrpt`.

How this documentation is organised
-----------------------------------

:doc:`User guide <guide/introduction>`
   A walkthrough of one fit, from installation to posterior maps, explaining
   each choice as it comes up. Start with the :doc:`guide/quickstart`, then
   read the sections as you need them.

:doc:`tutorials/index`
   Worked use cases in notebook form: AGN hosts, mid-infrared data, fits with
   the emulator, and more.

:doc:`technical/index`
   How every part of the library works, in the same order as the guide: the
   equations, the conventions and their verification, the numerical choices,
   and references.

:doc:`api/index`
   The public classes and functions, with their signatures, arguments and
   return values.

.. toctree::
   :maxdepth: 2
   :caption: User guide

   guide/introduction
   guide/installation/index
   guide/quickstart
   guide/observations/index
   guide/spectral/index
   guide/spectral/builder
   guide/spatial_priors/index
   guide/initialization/index
   guide/fitting/index
   guide/results/index
   guide/tips/index

.. toctree::
   :maxdepth: 1
   :caption: Tutorials

   tutorials/index

.. toctree::
   :maxdepth: 2
   :caption: Technical summary

   technical/index

.. toctree::
   :maxdepth: 2
   :caption: API reference

   api/index

.. toctree::
   :maxdepth: 1
   :caption: Reference

   glossary

Indices
-------

* :ref:`genindex`
* :ref:`search`
