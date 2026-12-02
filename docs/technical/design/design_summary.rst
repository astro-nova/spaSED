Summary of the design
=====================

This page gathers the main design decisions of spaSED in one list, each
with a pointer to the page that develops it, followed by an outline for a
methods section, the quantities a paper should report, and the references
cited across the technical summary.

Design decisions
----------------

The forward model
~~~~~~~~~~~~~~~~~

* **One fine model grid, seen by every band through its own PSF and pixels.**
  No image is degraded to a common resolution, so the sharpest bands keep
  their information when fitted with the coarsest. (:doc:`/technical/observations/forward_model`)
* **Exact, flux-conserving resampling** by separable pixel-overlap matrices,
  for any ratio of pixel scales and any offset, with footprint checks that
  refuse silent flux loss. (:doc:`/technical/observations/forward_model`)
* **PSFs interpolated onto odd, centred support** on the model grid and
  normalised, so the convolution has no half-pixel shift. (:doc:`/technical/observations/forward_model`)
* **Photometry in sedpy's photon-counting convention**, as one matrix product
  for the continuum of all pixels and bands, and delta functions for emission
  lines; the flux normalisation is applied after the product, keeping it in
  well-scaled units. (:doc:`/technical/observations/forward_model`)
* **A differentiable redshift**, with filter weights recomputed inside the
  model when it is free. (:doc:`/technical/observations/forward_model`)

The spectral model
~~~~~~~~~~~~~~~~~~

* **Emulate only the stellar templates.** Dust, dust emission, nebular
  emission and AGN come from exact tables and analytic modules with their own
  parameters. (:doc:`/technical/model/spectral_model`)
* **Components linked by named physical quantities**, resolved once when the
  model is built, with explicit ties to override any link.
  (:doc:`/technical/model/spectral_model`)
* **One code path for numpy and JAX**, with full-precision matrix products.
  (:doc:`/technical/model/spectral_model`)
* **Emulator conventions verified against FSPS**: output
  :math:`\ln L_\nu + 29.81` for 1 M☉ at 10 pc, metallicities in log10.
  (:doc:`/technical/model/stellar_emulator`)
* **An intrinsic mode with an exact split at 10 Myr**, so birth-cloud dust
  reaches only the young stars, and network errors land in the old part.
  (:doc:`/technical/model/stellar_emulator`)
* **Output binning folded into the PCA basis** (``max_resolution``), a free
  speed-up of several times for photometry. (:doc:`/technical/model/stellar_emulator`)
* **Nebular emission tied to the SFH** of the last 20 Myr and the stellar
  metallicity, through FSPS/Cloudy tables integrated per unit SFR.
  (:doc:`/technical/model/emission`)
* **Dust emission by energy balance in closed form**, including
  self-absorption, exact and differentiable. (:doc:`/technical/model/emission`)

The posterior
~~~~~~~~~~~~~

* **An independent Gaussian likelihood** with an optional fractional error
  floor representing the emulator's accuracy, and the constant normalisation
  omitted. (:doc:`/technical/observations/likelihood`)
* **Full, normalised densities for an allow-list of priors**, with unknown
  priors refused rather than treated as flat. (:doc:`/technical/initialization/priors`)
* **Smooth bijections to an unconstrained space** chosen from each prior's
  bounds, with the Jacobian included for sampling and excluded for the MAP.
  (:doc:`/technical/initialization/priors`)
* **A first-order GMRF smoothness prior** with a per-parameter precision
  chosen from the plausible step between neighbours, and a radial prior that
  keeps AGN emission nuclear. (:doc:`/technical/spatial_priors/index`)

Inference
~~~~~~~~~

* **An integrated fit seeds the spatial fit.** Project the best integrated
  sample onto the grid, then refine the amplitudes against the images.
  (:doc:`/guide/fitting/index`)
* **Replica exchange connects the reference and the posterior.** The
  six-stage fit estimates region weights after discovery. The development
  NRPT driver records the cold chain and replica origins.
  (:doc:`/technical/fitting/replica_exchange`)

Local optimisation and NUTS
~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **MAP by L-BFGS-B on exact gradients, with staged re-centring**, so that the
  stopping rule becomes effectively absolute near the mode.
  (:doc:`/technical/fitting/optimization`)
* **A per-pixel block preconditioner** from the exact Gauss–Newton curvature
  at the MAP, computed at the cost of one backward pass per band by
  factorising the curvature into a per-pixel SED gradient and a fixed spatial
  response. (:doc:`/technical/fitting/preconditioning`)
* **The blocks applied as a per-pixel Cholesky reparameterisation**, since the
  sampler accepts only diagonal or dense mass matrices. (:doc:`/technical/fitting/preconditioning`)
* **An exact DCT whitening of the GMRF prior** (a non-centred
  parameterisation), optional per parameter. (:doc:`/technical/fitting/preconditioning`)
* **A curvature-based diagnostic of the preconditioned geometry**, predicting
  the NUTS tree depth before sampling. (:doc:`/technical/fitting/preconditioning`)
* **NUTS with step-size adaptation on top of the preconditioner**, warmup and
  production separable, and tree-depth saturation reported.
  (:doc:`/technical/fitting/sampling`)
* **Single-precision sampling** made reliable by full-precision matrix
  products, re-centring with a delta-:math:`\chi^2` data term, and an error
  floor that bounds the signal-to-noise. (:doc:`/technical/precision`)

An outline for a methods section
--------------------------------

A methods section can follow the path of the technical summary:

1. **Data preparation.** Units (maggies, zeropoints), masks, the error floor
   and its justification, PSFs and their supersampling, the model grid and its
   relation to the sharpest PSF, and the footprint of each band.
2. **The forward model.** Equation :eq:`review-forward`: per-pixel spectra, the
   flux normalisation, the photon-counting filter projection of continuum and
   lines, the PSF convolution on the model grid and the exact resampling to
   each band.
3. **The spectral model.** The emulator (Alsing et al. 2020) of Prospector-α,
   its intrinsic mode and the young/old split, and the modules used, with their
   free and fixed parameters and their ties.
4. **Priors.** The parameter priors and their ranges, the GMRF strengths with
   the neighbour step each implies, and the radial AGN prior if used.
5. **Inference.** Describe how the integrated fit supplied the starting
   scene, which amplitudes were refined and which sampler you used. For
   replica exchange, give the reference, metric, local moves, ladder size,
   frozen production length and evidence of mixing. For a six-stage fit,
   report how the region probabilities and their uncertainties were obtained.
6. **Numerical precision.** A sentence on the float32 measures, which a
   referee familiar with HMC may otherwise ask about.

For a local NUTS fit, a compact description would be "We sample the posterior
with NUTS (Hoffman & Gelman 2014) as implemented in BlackJAX, in coordinates
that combine smooth bijections to an unconstrained space, a per-pixel
block-diagonal preconditioner given by the Cholesky factors of the exact
Gauss–Newton curvature at the MAP, an optional DCT-based non-centred
parameterisation of the GMRF prior, and an affine re-centring on the MAP with
the likelihood evaluated in delta-:math:`\chi^2` form. All transforms have
constant Jacobians and leave the posterior unchanged."

Numbers to report
-----------------

* The grid size and model pixel scale, and the pixel scale and PSF FWHM of
  each band.
* The error floor, and the maximum signal-to-noise per pixel after the floor.
* The spectral components, the free parameters (spatial or shared) and their
  priors, the fixed values, and the ties.
* The GMRF strength of each parameter, and the radial prior scale.
* The number of free parameters.
* The optimiser's stages and final gain; the preconditioner, ``n_jittered``,
  and the condition number and implied depth from the diagnostic.
* The warmup and production lengths, the target acceptance, the maximum tree
  depth, the adapted step size, the mean number of leapfrog steps, the
  tree-depth saturation, the divergences, the number of chains, R-hat and the
  effective sample size.
* The wall-clock times and the hardware, and the precision used.

References
----------

The annotated :doc:`references` provides links to the original spectral
physics papers and explains which parts of each model are implemented here.

* Alsing, J., Peiris, H., Leja, J., et al. 2020, *ApJS*, 249, 5. SPECULATOR:
  Emulating Stellar Population Synthesis for Fast and Accurate Galaxy Spectra
  and Photometry.
* Bell, E. F., McIntosh, D. H., Katz, N., & Weinberg, M. D. 2003, *ApJS*, 149,
  289. The Optical and Near-Infrared Properties of Galaxies. I.
* Beskos, A., Pillai, N., Roberts, G., Sanz-Serna, J.-M., & Stuart, A. 2013,
  *Bernoulli*, 19, 1501. Optimal tuning of the hybrid Monte Carlo algorithm.
* Byler, N., Dalcanton, J. J., Conroy, C., & Johnson, B. D. 2017, *ApJ*, 840,
  44. Nebular Continuum and Line Emission in Stellar Population Synthesis
  Models.
* Calzetti, D., Armus, L., Bohlin, R. C., et al. 2000, *ApJ*, 533, 682.
* Chabrier, G. 2003, *PASP*, 115, 763.
* Charlot, S., & Fall, S. M. 2000, *ApJ*, 539, 718.
* Ciotti, L., & Bertin, G. 1999, *A&A*, 352, 447.
* Conroy, C., Gunn, J. E., & White, M. 2009, *ApJ*, 699, 486; Conroy, C., &
  Gunn, J. E. 2010, *ApJ*, 712, 833 (FSPS).
* Draine, B. T., & Li, A. 2007, *ApJ*, 657, 810.
* Hoffman, M. D., & Gelman, A. 2014, *JMLR*, 15, 1593. The No-U-Turn Sampler.
* Hutchinson, M. F. 1989, *Commun. Stat. Simul. Comput.*, 18, 1059.
* Johnson, B. D., Leja, J., Conroy, C., & Speagle, J. S. 2021, *ApJS*, 254, 22.
  Stellar Population Inference with Prospector.
* Kennicutt, R. C. 1998, *ARA&A*, 36, 189.
* Kriek, M., & Conroy, C. 2013, *ApJL*, 775, L16.
* Leja, J., Johnson, B. D., Conroy, C., van Dokkum, P. G., & Byler, N. 2017,
  *ApJ*, 837, 170.
* Leja, J., Carnall, A. C., Johnson, B. D., Conroy, C., & Speagle, J. S. 2019,
  *ApJ*, 876, 3. How to Measure Galaxy Star Formation Histories. II.
* Madau, P. 1995, *ApJ*, 441, 18.
* Neal, R. M. 2011, in *Handbook of Markov Chain Monte Carlo*, ch. 5. MCMC
  using Hamiltonian dynamics.
* Nenkova, M., Sirocky, M. M., Nikutta, R., Ivezić, Ž., & Elitzur, M. 2008,
  *ApJ*, 685, 160.
* Papaspiliopoulos, O., Roberts, G. O., & Sköld, M. 2007, *Statist. Sci.*, 22,
  59. A General Framework for the Parametrization of Hierarchical Models.
* Reddy, N. A., Kriek, M., Shapley, A. E., et al. 2015, *ApJ*, 806, 259.
* Richardson, C. T., Allen, J. T., Baldwin, J. A., Hewett, P. C., & Ferland,
  G. J. 2014, *MNRAS*, 437, 2376.
* Rue, H., & Held, L. 2005, *Gaussian Markov Random Fields: Theory and
  Applications*, Chapman & Hall/CRC.
* Temple, M. J., Hewett, P. C., & Banerji, M. 2021, *MNRAS*, 508, 737.
* Wang, B., de Graaff, A., Davies, R. L., et al. 2025, *ApJ*, 984, 121
  (`Wang et al. (2025)`_; arXiv:2403.02304, first posted in 2024), the joint Prospector
  galaxy/AGN model.
