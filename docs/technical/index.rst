Technical summary
=================

This part describes how spaSED works, in the same order as the
:doc:`user guide </guide/introduction>`: what each part computes, how it is implemented, and why
it was built that way. It gives the equations, the conventions and their
verification, the reasoning behind numerical choices, and references, and is
written as source material for a methods paper. The :doc:`/api/index` lists
the functions involved.

.. toctree::
   :maxdepth: 2

   observations/index
   model/index
   spatial_priors/index
   initialization/index
   fitting/index
   results/index
   precision
   design/index

The problem
-----------

We observe a galaxy in :math:`N_b` photometric bands. Band :math:`b` is an
image :math:`d_b` with per-pixel uncertainties :math:`\sigma_b`, a mask, a
filter curve :math:`T_b(\lambda)` and a PSF :math:`P_b`, on its own pixel grid.
The bands may differ in pixel scale by an order of magnitude and in PSF width
by more. We want the posterior distribution of the stellar population
properties of every part of the galaxy.

spaSED describes the galaxy on a single *model grid* of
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
(:doc:`/technical/observations/forward_model`).

The posterior combines an independent Gaussian likelihood over the unmasked
image pixels, the priors on individual parameters, and spatial priors
:math:`p_{\rm sp}` that link neighbouring pixels (:doc:`/technical/model/spatial_model`):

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

* :doc:`observations/index` describes equation :eq:`review-forward` and the
  likelihood: the filter projection of continuum and lines, the PSF
  preparation and convolution, the exact resampling, and the error floor.
* :doc:`model/index` defines the spatial model (the grid, the parameter
  layout and the assembled log-posterior) and the spectral model: the
  component system, the stellar emulator and the emission mechanisms with the
  data tables behind them. The user-facing description of each component is
  in :doc:`/guide/spectral/index`.
* :doc:`spatial_priors/index` describes the GMRF and radial AGN priors.
* :doc:`initialization/index` describes the parameter priors, the
  transformation to unconstrained coordinates, and the starting mass map.
* :doc:`fitting/index` describes the optimisation and sampling: JAX and
  automatic differentiation, the MAP and its multi-start search, why NUTS,
  the preconditioning that makes it efficient at this dimension, and the
  warm-up, slice moves and production runs.
* :doc:`results/index` describes the PSF-matched extraction of pixel and
  aperture spectra and the chain diagnostics.
* :doc:`precision` describes why single-precision Hamiltonian Monte Carlo
  normally fails for this kind of problem and the measures that make it work.
* :doc:`design/index` collects the design decisions, the validation and the
  references.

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
       bijections, :math:`\theta = g(u)` (:doc:`/technical/initialization/priors`).
   * - :math:`s`
     - The coordinates the sampler works in, after the optional
       reparameterisations: :math:`u = u_{\rm ref} + \mathcal{W}(\mathcal{B}\,s)`
       (:doc:`/technical/fitting/preconditioning`).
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
