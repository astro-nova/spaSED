spaSED
======

spaSED is a framework for spatially resolved fitting of spectral energy
distributions. It extends `Prospector <https://github.com/bd-j/prospector>`_
(`Johnson et al. 2021 <Johnson et al. (2021)_>`_) from one spectrum per galaxy to one spectrum per pixel,
and fits every pixel of a set of multi-wavelength images at the same time. The
result is a set of posterior maps of stellar mass, star formation history,
metallicity, dust and AGN emission across the galaxy.

.. note::

   Placeholder for the example figure: input images in several bands at
   different resolutions, the recovered maps, and the residuals (from the
   quickstart fit).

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
