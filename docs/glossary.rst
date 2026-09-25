Glossary
========

.. glossary::

   ABzp
       AB zero-point integral of a filter,
       :math:`\int T(\lambda)\,\lambda\,F_\lambda^{\mathrm{AB}}\,d\lambda`.
       In ``sedpy``, it is ``filt.ab_zero_counts``. Dividing the
       filter-projected flux integral by ABzp converts to maggies.

   bijection
       A smooth, invertible map between the constrained parameter
       space :math:`\Theta` and the unconstrained Euclidean space
       :math:`\mathbb{R}^n` that NUTS samples in. Prospector 2D uses
       sigmoid, exponential, and negative-exponential bijections per
       parameter.

   BlackJAX
       A library of MCMC / VI algorithms implemented in JAX, used
       here for the window-adapted NUTS sampler.

   divergence
       A sampling step where the Hamiltonian trajectory accumulates
       excessive numerical error. A handful of divergences is usually
       harmless; more than ~1% of samples is a signal to reduce step
       size or reparametrise.

   filter projection
       The operation of integrating a spectrum through a filter
       transmission curve to produce a photometric flux. In the
       photon-counting convention,
       :math:`m_b \propto \int T_b(\lambda)\,\lambda\,F_\lambda\,d\lambda`.

   forward model
       The mapping from parameters :math:`\theta` to predicted data
       :math:`\hat d(\theta)`. In Prospector 2D, the forward model is
       the pipeline described in :doc:`algorithm/forward_model`.

   GMRF
       Gaussian Markov Random Field. A local, sparse Gaussian prior on
       a lattice, typically parametrised by the graph Laplacian.

   HMC / NUTS
       Hamiltonian Monte Carlo / No-U-Turn Sampler. Gradient-based
       MCMC that uses the gradient of the log-posterior to propose
       long, informed trajectories through parameter space.

   JAX
       A NumPy-compatible array library with automatic
       differentiation and JIT compilation. Used to implement the
       differentiable forward model that feeds NUTS.

   logmass
       :math:`\log_{10}(M_\star / M_\odot)` per pixel, the preferred
       free parameter for stellar mass. See
       :doc:`algorithm/sed_emulator`.

   M/L (Upsilon)
       Mass-to-light ratio :math:`\Upsilon_\star = M_\star / L_\star`,
       in solar units.

   maggie
       A linear flux unit equal to 3631 Jy, defined so that
       :math:`m_{\mathrm{AB}} = -2.5 \log_{10}(\text{flux [maggies]})`.
       All fluxes in Prospector 2D are in maggies.

   PixelGrid
       The class describing the fine model spatial grid
       (:py:class:`~prospect.models.pixel_grid.PixelGrid`).

   Prospector-α
       The default SPS model used by Prospector for galaxy SEDs:
       non-parametric SFH, 2-component dust, AGN, nebular emission.
       Speculator emulates this model.

   PSF
       Point spread function. The response of an instrument to a
       point source; convolution with the PSF degrades a model image
       to match the resolution of an observation.

   shared / spatial parameters
       Shared parameters apply to the whole scene (e.g. redshift).
       Spatial parameters vary per model pixel (e.g. mass, dust).
       See :doc:`algorithm/parameter_system`.

   speculator
       The neural emulator of the Prospector-α SPS model. Wrapped by
       :py:class:`~prospect.sources.speculator_basis.SpeculatorBasis`
       (NumPy) and
       :py:class:`~prospect.sources.jax_speculator_basis.JaxSpeculatorBasis`
       (JAX).

   theta / theta vector
       The free-parameter vector in the order defined by
       :py:attr:`~prospect.models.parameters.ProspectorParams.theta_index`.
       Shared parameters come first, then spatial parameters flattened
       in row-major order.

   trapezoidal weights
       The :math:`\Delta\lambda` array used to turn an ``np.interp``-ed
       transmission into a discrete integration kernel. Each interior
       point gets half of its left neighbour interval plus half of its
       right.

   window adaptation
       The two-phase warmup protocol used by BlackJAX to tune step
       size (via dual averaging) and diagonal mass matrix (via
       sample covariance in sliding windows).
