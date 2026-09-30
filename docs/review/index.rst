Technical review
================

This part of the documentation describes how Prospector 2D works, one
subsystem at a time: what each part computes, how it is implemented, and why
it was built that way. It is written as source material for a methods paper,
so it gives the equations, the conventions and their verification, the
reasoning behind numerical choices, and references. The user-facing view of
the same material is the :doc:`/tutorial/index`, and the
:doc:`/api/index` lists the functions involved.

.. toctree::
   :maxdepth: 2

   forward_model
   spectral_model
   stellar_emulator
   emission
   spectral_components
   references
   likelihood_priors
   optimization
   preconditioning
   sampling
   precision
   initialization
   validation
   design_summary

The problem
-----------

We observe a galaxy in :math:`N_b` photometric bands. Band :math:`b` is an
image :math:`d_b` with per-pixel uncertainties :math:`\sigma_b`, a mask, a
filter curve :math:`T_b(\lambda)` and a PSF :math:`P_b`, on its own pixel grid.
The bands may differ in pixel scale by an order of magnitude and in PSF width
by more. We want the posterior distribution of the stellar population
properties of every part of the galaxy.

Prospector 2D describes the galaxy on a single *model grid* of
:math:`n_{\rm pix} = n_y \times n_x` pixels, finer than every image. Each model
pixel :math:`i` has its own set of *spatial* parameters :math:`\theta_i`
(stellar mass, star formation history, metallicity, dust, AGN), and a few
*shared* parameters :math:`\theta_s` (redshift, the slope of the dust curve)
are common to the whole galaxy. Every pixel has a spectrum, computed by a
modular spectral model from its parameters. For each band, the spectra are
projected through the filter to form a model image on the fine grid, the
image is convolved with the band's PSF, and it is integrated over the band's
pixels. The prediction for band :math:`b` is therefore

.. math::
   :label: review-forward

   \hat d_b(\theta) = W_{y,b}\,\bigl[\,I_b(\theta) \star P_b\,\bigr]\,W_{x,b}^{\mathsf T},
   \qquad
   [I_b(\theta)]_i = \int F_{\nu,i}(\lambda;\,\theta_i, \theta_s)\,
   \frac{T_b(\lambda)\,d\lambda}{\lambda} \Big/ \int \frac{T_b(\lambda)\,d\lambda}{\lambda} ,

where :math:`F_{\nu,i}` is the observed-frame flux density of model pixel
:math:`i` in maggies, :math:`\star` is a 2D convolution on the model grid, and
:math:`W_{y,b}, W_{x,b}` are exact, flux-conserving pixel-overlap matrices
(:doc:`forward_model`).

The posterior combines an independent Gaussian likelihood over the unmasked
image pixels, the priors on individual parameters, and spatial priors
:math:`p_{\rm sp}` that link neighbouring pixels (:doc:`likelihood_priors`):

.. math::
   :label: review-posterior

   \ln p(\theta \mid d) = -\frac{1}{2}\sum_b \sum_{j \in \mathcal{M}_b}
   \frac{\bigl(\hat d_{b,j}(\theta) - d_{b,j}\bigr)^2}{\sigma_{b,j}^2}
   + \sum_k \ln p_k(\theta_k) + \ln p_{\rm sp}(\theta) + \text{const} .

A typical fit has 9 spatial parameters per pixel on a grid of
:math:`10^3`–:math:`10^4` pixels, so the posterior has
:math:`10^4`–:math:`10^5` dimensions. It is explored with the No-U-Turn
Sampler, which needs the gradient of equation :eq:`review-posterior`. The whole
model is therefore written in JAX, so that the gradient is exact and cheap,
and much of the design is about making gradient-based sampling efficient and
numerically reliable at this dimension: a smooth mapping of bounded
parameters onto an unconstrained space, a MAP optimisation, a per-pixel
preconditioner estimated at the MAP, a whitening transform for the spatial
prior, and a set of measures that make single-precision arithmetic accurate
enough for Hamiltonian Monte Carlo.

How the pages fit together
--------------------------

The pages follow the path of a fit.

* :doc:`forward_model` describes equation :eq:`review-forward`: the parameter
  layout, the normalisation of the spectra to fluxes, the filter projection
  of continuum and lines, the PSF preparation and convolution, the exact
  resampling, and the structure of the model that later pages exploit.
* :doc:`spectral_model` describes the component system that computes each
  pixel's spectrum: emitters, stages and derived components, the quantities
  that link them, and how the model is assembled and evaluated.
* :doc:`stellar_emulator` describes the stellar population: the speculator
  emulator, its verified conventions, the continuity star formation history,
  and the intrinsic mode with its split into young and old stars.
* :doc:`emission` describes the other physics: nebular lines and continuum,
  dust attenuation, dust emission with energy balance, the AGN torus, disk and
  lines, and IGM absorption, with the data tables behind them.
* :doc:`likelihood_priors` describes the likelihood, the parameter priors and
  the transformation to unconstrained coordinates, and the spatial priors.
* :doc:`spectral_components` provides one reference page per component,
  including constructor options, parameter meanings, supported ranges,
  starting choices, dependencies and limitations.
* :doc:`optimization` describes how the MAP is found, and why the
  log-posterior is re-centred during the optimisation.
* :doc:`preconditioning` describes the geometry of the posterior and the tools
  that reshape it: diagonal and block mass-matrix estimators, the exact and
  fast Gauss–Newton block estimators, the per-pixel Cholesky
  reparameterisation, the DCT whitening of the GMRF prior, and the diagnostic
  that measures how well they work.
* :doc:`sampling` describes NUTS as used here: the sampling coordinates,
  warmup and adaptation, production sampling, and the diagnostics it reports.
* :doc:`precision` describes why single-precision Hamiltonian Monte Carlo
  normally fails for this kind of problem and the three measures that make it
  work.
* :doc:`initialization` describes the construction of the starting mass map.
* :doc:`validation` summarises the tests, the comparisons with FSPS, and the
  known limitations.
* :doc:`design_summary` collects the design decisions in one list, with an
  outline for a methods section and the references.

Notation
--------

.. list-table::
   :widths: 22 78

   * - :math:`i, j`
     - Model pixels (:math:`1 \dots n_{\rm pix}`), flattened in row-major order.
   * - :math:`b`
     - Bands (one image each).
   * - :math:`\theta`
     - The free parameters in physical units; :math:`\theta_i` those of pixel
       :math:`i`, :math:`\theta_s` the shared ones.
   * - :math:`u`
     - The same parameters mapped to unconstrained coordinates by smooth
       bijections, :math:`\theta = g(u)` (:doc:`likelihood_priors`).
   * - :math:`s`
     - The coordinates the sampler works in, after the optional
       reparameterisations: :math:`u = u_{\rm ref} + \mathcal{W}(\mathcal{B}\,s)`
       (:doc:`preconditioning`).
   * - :math:`k`
     - The number of spatial parameter values per pixel (the size of the
       per-pixel blocks).
   * - :math:`\lambda, \lambda_{\rm obs}`
     - Rest-frame and observed wavelength, :math:`\lambda_{\rm obs} = (1+z)\lambda`.
       Where :math:`\lambda` also denotes the GMRF smoothing strength, the
       context makes the meaning clear.
   * - :math:`L_\nu`
     - Rest-frame luminosity density in L☉/Hz, absolute (mass applied).
   * - :math:`F_\nu`
     - Observed flux density in maggies (1 maggie = 3631 Jy).
   * - :math:`T_b(\lambda)`
     - Filter transmission, in the photon-counting convention of sedpy.
   * - :math:`d_L(z)`
     - Luminosity distance (flat ΛCDM with WMAP9 parameters).
   * - :math:`H`
     - The Hessian of the negative log-posterior, in whichever coordinates are
       under discussion.
