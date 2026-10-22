Introduction
============

What spaSED does
----------------

spaSED fits all pixels of a set of multi-wavelength images at once. The galaxy
is described on a fine *model grid*, and every model pixel has its own
spectrum, computed from its own stellar mass, star formation history,
metallicity, dust and, if needed, AGN emission. For every photometric band,
the spectra are projected through the filter, the resulting image is
convolved with that band's own PSF, and it is integrated over that band's own
pixels before being compared with the data. Images with very different
resolutions (for example HST at 0.05"/pix alongside Spitzer at 0.6"/pix) are
therefore fitted together without degrading any of them to a common
resolution.

Neighbouring pixels are linked through *spatial priors*, so that faint
pixels borrow information from their neighbours. The whole posterior is
differentiable, which is what makes it possible to sample tens of thousands
of parameters with a gradient-based sampler. The result is a set of
posterior maps, with uncertainties, of every fitted property.

.. note::

   Placeholder for the example figure (from the :doc:`quickstart` fit):
   input images, recovered maps, residuals.

When to use it
--------------

spaSED is meant for resolved galaxies observed in several bands, especially
when the bands differ in resolution: HST or JWST with ground-based or
Spitzer imaging, Euclid with ground-based optical data, Roman with CASTOR.
It gives maps of stellar population properties with posterior uncertainties
that account for the PSF of every band.

For a single integrated SED, use `Prospector
<https://github.com/bd-j/prospector>`_ directly. spaSED was originally developed from
Prospector and retains code for its prior distributions and legacy 1D models,
along with parameter and physical conventions. Its current scene model,
modular spectral model, image likelihood, and JAX inference pipeline are
spaSED implementations. Prospector-α is one supported spectral configuration.
spaSED is imported as ``spased`` and can be installed alongside Prospector;
it does not require Prospector to be installed.

The steps of a fit
------------------

This guide walks through a complete fit, from a set of image cutouts to
posterior maps and fitted spectra. Each section covers one step, explains
what it does and why it is needed, and gives a recommendation for every
choice it involves. The sections are in the order in which you would
normally work, and the :doc:`quickstart` shows all of them on one galaxy:

1. **Observations** (:doc:`observations/index`): a model grid, and one image
   per band with its uncertainty, mask, filter and PSF.
2. **A spectral model** (:doc:`spectral/index`): the components that produce
   each pixel's spectrum (stars, nebular emission, dust, AGN, IGM).
3. **Spatial priors** (:doc:`spatial_priors/index`), which link neighbouring
   pixels.
4. **Parameters and starting values** (:doc:`initialization/index`): which
   parameters vary per pixel, which are fitted, their priors and where the fit
   starts.
5. **The fit** (:doc:`fitting/index`): a search for the best fit from several
   starts, the set-up of the sampler, a warm-up, and the production run.
6. **The results** (:doc:`results/index`): maps, derived quantities, model
   images and residuals, and the spectra of pixels and apertures.

Installation comes first (:doc:`installation/index`), and
:doc:`tips/index` collects advice on speed, memory and problems. How each part
works is described, in the same order, in the :doc:`/technical/index`.

Conventions used throughout
---------------------------

A few conventions hold everywhere in the library:

* **Fluxes are in maggies** (1 maggie = 3631 Jy, so that
  :math:`m_{\rm AB} = -2.5 \log_{10} f`). Images in counts are converted with
  a ``zeropoint``.
* **Masks use** ``True`` **for bad pixels** when you pass them in. Internally
  the mask is inverted, so ``obs.mask`` is ``True`` for good pixels.
* **Pixel scales and offsets are in arcseconds**, and positions are ``(y, x)``
  pairs.
* **Logarithmic parameters are base 10** unless their name says otherwise:
  ``logmass``, ``logzsol``, ``gas_logz``, ``logsfr_ratios``.
* **Parameter maps are stored pixel by pixel in row-major order**, so a
  spatial parameter's slice of the parameter vector reshapes directly to
  ``(n_y, n_x)``, or ``(n_y, n_x, N)`` for a parameter with ``N`` values per
  pixel.
* **Precomputed tables live in** ``$SPASED_DATA`` (``~/.spased`` by default)
  and are found by the parameters they were built with
  (:doc:`installation/data`).

The examples in this guide assume these imports and helpers:

.. code-block:: python

   import numpy as np
   from spased.priors import TopHat, ClippedNormal, ContinuityPrior, RadialDecayPrior
   from spased.models import Model, PixelGrid, initialize_logmass_from_image
   from spased.observation import ImageObservation
   from spased.spectral import (ModelComponents, SSPStars, DelayedTauSFH, age_of_universe_yr,
                                SpeculatorContinuum, presets,
                                NebularLines, NebularContinuum, DustAttenuation,
                                DustEmission, AGNTorus, AGNDisk, AGNLines, AGNBroadLines)
   from spased.fitting import (run_multistart_optimize, prepare_sampling, run_jax_nuts,
                               compare_chains, profile_forward_model, diagnose_posterior)

   MODEL_DIR = "/path/to/speculator/trained_models/prospector_alpha"   # emulator only

Most suggested priors are top-hats (``TopHat(mini=..., maxi=...)``), which
suit the many parameters that have physical limits, training ranges or table
edges.
