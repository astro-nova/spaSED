Design Choices, Consolidated
============================

This page collects the design decisions that are motivated in context
in the algorithm and module pages, for easy reference when writing up
the method. Each bullet is cross-linked to the discussion that
develops it.

Architecture
------------

* **Layer on top of Prospector, don't fork it.**
  Scene models inherit from
  :py:class:`~prospect.models.parameters.ProspectorParams`, the 2-D
  ``ImageObservation`` exposes the same ``flux``/``uncertainty``/
  ``mask``/``wavelength``/``kind`` attributes as 1-D observations, and
  the existing
  :py:class:`~prospect.likelihood.noise_model.NoiseModel` is reused.
  Upshot: the Prospector fitting loop, priors, and samplers all work
  unchanged. See :doc:`overview`.

* **Two parallel back-ends, not a JAX-only code.**
  A readable NumPy reference implementation is preserved for
  small-grid work and for debugging; the JAX version is the workhorse
  for NUTS on large grids. Both back-ends sit behind the same
  abstract API (``predict(theta, observations, sps)``). See
  :doc:`algorithm/forward_model`.

Forward Model
-------------

* **Fine model grid + per-band PSF + rebin.**
  The model lives on one fine pixel grid; each observation sees it
  convolved with its own PSF and resampled to its own scale. No
  observation is degraded. See :doc:`algorithm/forward_model` and
  :doc:`algorithm/psf_convolution`.

* **Flux-conserving bilinear rebinning.**
  ``resize`` + an explicit :math:`n_{\text{in}}/n_{\text{out}}`
  multiplier, rather than integer-ratio block sums, because arbitrary
  pixel-scale ratios must be supported and the alternative introduces
  a sub-pixel phase error. See :doc:`algorithm/resampling`.

* **Per-pixel SED evaluation is a single batched matmul.**
  Speculator is wrapped so that all :math:`n_{\text{pix}}` parameter
  vectors go through the neural network in one forward pass. The JAX
  path additionally stacks all filter weights into a single matrix and
  replaces the N-filter loop by one matmul. See
  :doc:`algorithm/sed_emulator` and
  :doc:`algorithm/filter_projection`.

* **Pre-compute and cache filter integration weights.**
  Weights :math:`T_b \lambda\,d\lambda/\mathrm{ABzp}_b` depend only on
  the (shared) observed wavelength grid; they are computed once per
  filter. See :doc:`algorithm/filter_projection`.

* **Log-space flux normalisation (JAX path).**
  Spectra span :math:`\sim 10^{30}` dynamic range; carrying them in
  log form and only exponentiating at the filter projection step
  (with a safe clip) keeps float32 well-behaved. See
  :doc:`algorithm/sed_emulator`.

* **:math:`1/(1+z)` factor on** :math:`F_\lambda`.
  Classical source of bugs: the correct redshift factor for
  :math:`F_\lambda` is :math:`1/(1+z)` (not :math:`(1+z)`), because the
  observed-frame :math:`d\lambda` stretches relative to the rest
  frame. See :doc:`algorithm/sed_emulator`.

Parameters
----------

* **Shared / spatial split with automatic expansion.**
  The scene-model constructor takes two dictionaries; spatial specs
  are broadcast over :math:`n_{\text{pix}}` (or
  :math:`n_{\text{pix}} \cdot N_{\text{sub}}` for multi-component
  parameters) so that the user writes a scalar spec and the framework
  handles the bookkeeping. See :doc:`algorithm/parameter_system`.

* **``logmass`` instead of ``mass``.**
  Log space is what the emulator already emits, what the sampler
  benefits from (well-scaled gradients), and what matches the
  physically natural prior range. Linear mass is supported but not
  recommended for NUTS. See :doc:`algorithm/sed_emulator`.

* **Floors on ``fagn`` and ``agn_tau``.**
  Speculator was trained above numerical floors in the log of these
  parameters. The default param map clamps to keep the emulator
  in-distribution. See :doc:`algorithm/sed_emulator`.

Priors
------

* **Per-element priors expanded element-wise.**
  Each spatial parameter's prior is deep-copied and vectorised so
  that ``len(prior) == n_pix * N_sub``. See
  :doc:`algorithm/parameter_system` and
  :doc:`algorithm/priors`.

* **First-order GMRF smoothing.**
  Sparse, local, :math:`\mathcal{O}(n_{\text{pix}})` to evaluate, and
  differentiable. Strongly preferred over a dense GP prior at the
  grid sizes we care about. See :doc:`algorithm/priors`.

* **Radial AGN prior.**
  AGN is nuclear; the radial prior penalises it away from the grid
  centre with a configurable scale radius. See
  :doc:`algorithm/priors`.

Likelihood
----------

* **Diagonal Gaussian over unmasked pixels.**
  Pixel-to-pixel correlations are absorbed into the model via PSF
  convolution, leaving (to good approximation) independent noise. See
  :doc:`algorithm/likelihood`.

* **Mask convention: user-input ``True`` = bad, stored ``True`` = good.**
  Matches FITS mask conventions on input and Prospector conventions
  internally. The inversion happens in the ``ImageObservation``
  constructor.

* **Safe-variance handling in JAX.**
  Masked pixels use a unit variance and a zeroed residual, so that
  ``jnp.where`` cleanly avoids division-by-zero inside an
  autodiff-compatible computation. See :doc:`algorithm/likelihood`.

Sampling
--------

* **Unconstrained reparametrization with four bijection cases.**
  Sigmoid on doubly-bounded, exp / neg-exp on singly-bounded,
  identity otherwise. Per-dimension type codes vectorised with
  ``jnp.where``; log-Jacobian added to the log-posterior. See
  :doc:`algorithm/sampling`.

* **Window-adapted NUTS.**
  Dual-averaging step size + diagonal mass matrix, via BlackJAX. The
  two-stage (``warmup_only`` then ``warmup_result``) workflow lets
  users run multiple production chains without redoing adaptation.
  See :doc:`algorithm/sampling`.

* **NumPy back-end reserved for small grids.**
  emcee and dynesty scale poorly above ~100 free parameters. The
  NumPy scene model exists to serve them; serious production runs
  use the JAX back-end.

Initialisation
--------------

* **Sersic-based logmass map.**
  ``initialize_logmass_from_image`` fits a Sersic profile to a
  reference band, derives a total mass from total flux × distance
  modulus × default M/L, and distributes it over pixels via the
  normalised Sersic. See :doc:`algorithm/initialization`.

* **Use the observation's total flux, not the Sersic integral.**
  Protects the initial total mass against Sersic-fit biases in bands
  with morphological complexity.

Software Choices
----------------

* **scikit-image ``rescale`` and ``resize`` for PSF / image
  resampling.** Well-tested, supports anti-aliasing, and produces the
  same bilinear kernel that ``jax.image.resize`` gives — so the NumPy
  and JAX back-ends are numerically comparable.

* **``scipy.signal.fftconvolve`` / ``jax.scipy.signal.fftconvolve``
  with mode='same'.** FFT convolution is fast for typical PSF sizes
  and the ``same`` mode preserves shapes for downstream rebinning.

* **No photulator in the 2-D path.** Shared redshift + shared filter
  set make the :math:`F_\lambda \to m` integral a single matmul; the
  photulator shortcut is not worth the training-set constraint for
  the scene model. See :doc:`algorithm/filter_projection`.

Testing
-------

* **Unit tests cover the individual stages**: filter projection
  against ``sedpy.ab_mag``, PSF normalisation, flux-conserving
  resize, and the numpy/JAX parity (identical predictions for the
  same theta). See ``prospector2D/tests/``.

* **JAX tests are skipped if JAX is not installed**, so the core
  tests run in a minimal environment.
