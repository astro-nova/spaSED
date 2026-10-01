Glossary
========

.. glossary::

   aperture SED
      The spectrum and photometry of a circular region, with the model
      photometry computed through each band's PSF and pixels so that it
      matches the observed aperture photometry. See :doc:`/guide/results/seds`.

   bijection
      A smooth, invertible map between a bounded parameter and an unbounded
      coordinate (sigmoid for two bounds, exponential for one, identity for
      none), so that the optimiser and the sampler work on
      :math:`\mathbb{R}^n`. See :doc:`/technical/initialization/priors`.

   bin basis
      A table of FSPS's own spectrum of one solar mass formed in each of a
      fixed set of age bins, split at 10 Myr. Summed with the bin masses it
      reproduces Prospector's continuity and Dirichlet SFHs exactly; one
      table per set of bins and redshift. See :doc:`/guide/spectral/index`.

   block mass matrix
      A mass matrix made of one small dense block per model pixel, capturing
      the correlations between that pixel's parameters. Applied through the
      per-pixel Cholesky reparameterisation (``mass_chol``). See
      :doc:`/technical/fitting/preconditioning`.

   centring
      Writing the sampler's coordinates and the log-posterior relative to a
      reference point (the MAP), with the data term in delta-:math:`\chi^2`
      form. A numerical device that keeps float32 accurate; the posterior is
      unchanged. See :doc:`/technical/precision`.

   channel
      A named piece of a spectrum produced by an emitter, either a continuum
      (``stellar_young``, ``dust_emission``, ...) or a set of lines
      (``neb_young``, ``agn_lines``, ...), flagged as intrinsic or already
      attenuated. See :doc:`/technical/model/spectral_model`.

   component
      A building block of a spectral model: an emitter (produces light), a
      stage (modifies it, such as dust) or a derived component (computes
      parameters or quantities). See :doc:`/technical/model/spectral_model`.

   continuity SFH
      The non-parametric star formation history of Prospector-α: seven bins in
      lookback time, parameterised by the log10 ratios of the SFRs of
      adjacent bins (``logsfr_ratios``). See :doc:`/technical/model/stellar_emulator`.

   data directory
      ``$SPASED_DATA`` (``~/.spased`` by default): the precomputed tables,
      each with a ``.json`` record of how it was built, listed in
      ``index.json``. Components find tables by their build parameters and
      build missing ones when FSPS is available. See
      :doc:`/guide/spectral/index`.

   divergence
      A NUTS trajectory whose energy error became very large, a sign that the
      step size is too large for some region of the posterior.

   energy balance
      Normalising the dust emission to the luminosity the dust absorbs, so
      that the infrared luminosity adds no free parameter. See
      :doc:`/technical/model/emission`.

   error floor
      A fractional systematic uncertainty added in quadrature to every pixel,
      representing the accuracy of the emulator. See
      :doc:`/guide/observations/index`.

   forward model
      The map from parameters to predicted images: per-pixel spectra, filter
      projection, PSF convolution and resampling. See
      :doc:`/technical/observations/forward_model`.

   Gauss–Newton curvature
      The approximation :math:`J^{\mathsf T}\Sigma^{-1}J` of the Hessian of a
      Gaussian likelihood, exact up to terms proportional to the residuals and
      positive semi-definite. See :doc:`/technical/fitting/preconditioning`.

   GMRF
      Gaussian Markov random field: the smoothness prior that penalises
      squared differences between neighbouring pixels with a precision
      :math:`\lambda`. See :doc:`/guide/spatial_priors/index`.

   HMC, NUTS
      Hamiltonian Monte Carlo and the No-U-Turn Sampler, gradient-based MCMC
      methods that simulate a particle moving on the negative log-posterior.
      See :doc:`/technical/fitting/sampling`.

   Hutchinson estimator
      Estimating the diagonal (or diagonal blocks) of a matrix from products
      with random :math:`\pm1` vectors, :math:`\mathbb{E}[v \odot Hv] =
      \operatorname{diag}(H)`.

   intrinsic mode
      Using the stellar emulator for the dust-free stars only, with dust, dust
      emission and the AGN from separate modules. See
      :doc:`/technical/model/stellar_emulator`.

   logmass
      :math:`\log_{10}` of the stellar mass formed in a model pixel, in M☉.

   maggie
      A linear flux unit, 3631 Jy, such that :math:`m_{\rm AB} = -2.5
      \log_{10}(f/\text{maggie})`. All fluxes in spaSED are in maggies.

   MAP
      The maximum a posteriori point, found by
      :py:func:`~spased.fitting.jax_sampling.run_jax_optimize`.

   mass matrix
      The matrix defining the kinetic energy in HMC; a good one approximates
      the posterior's Hessian, so that one step size suits every direction.
      The code usually speaks of its inverse (IMM).

   model grid
      The fine pixel grid (:py:class:`~spased.models.pixel_grid.PixelGrid`)
      on which the scene is modelled, finer than every image.

   photon-counting convention
      Filter photometry as the transmission-weighted average of
      :math:`F_\nu` with weights :math:`T(\lambda)\,d\lambda/\lambda`, as in
      sedpy.

   preset
      A named model configuration, such as
      :py:func:`~spased.spectral.presets.prospector_alpha`, returning the
      spectral model and the scene configuration together.

   Prospector-α
      The physical model of Leja et al. (2017, 2019) that the stock emulator
      was trained on: FSPS with MIST and C3K, a Chabrier IMF, the continuity
      SFH, KC13 dust with a birth cloud, DL07 dust emission and a Nenkova
      torus.

   quantity
      A physical intermediate product that one component provides and another
      requires, such as ``sfr_young`` or ``L_absorbed``. See
      :doc:`/technical/model/spectral_model`.

   shared and spatial parameters
      Shared parameters have one value for the whole galaxy (``zred``);
      spatial parameters have one value per model pixel (``logmass``). See
      :doc:`/guide/initialization/parameters`.

   spatial prior
      A log-density over whole parameter maps that links pixels, such as the
      :term:`GMRF` or the radial AGN prior; a subclass of
      :py:class:`~spased.priors.SpatialPrior`. See
      :doc:`/guide/spatial_priors/index`.

   speculator
      The neural-network emulator of Alsing et al. (2020); its stock networks
      emulate Prospector-α.

   SSP table
      A table of every FSPS single stellar population (one age, one
      metallicity, no dust) used by :py:class:`~spased.spectral.SSPStars`
      with ``basis="ssp"``; any star formation history is a weighted sum of
      its columns. It depends only on the FSPS set-up (isochrones, spectral
      library, IMF).

   tree-depth saturation
      The fraction of NUTS trajectories that reach the maximum number of
      leapfrog steps, a sign that the sampler is crawling rather than mixing.

   whitening
      A change of variables, here by the 2D discrete cosine transform, under
      which the GMRF prior becomes a unit Gaussian. See
      :doc:`/technical/fitting/preconditioning`.

   young/old split
      The division of the emulator's dust-free spectrum at 10 Myr, using exact
      FSPS tables for the young stars, so that birth-cloud dust applies to the
      young stars only. See :doc:`/technical/model/stellar_emulator`.
