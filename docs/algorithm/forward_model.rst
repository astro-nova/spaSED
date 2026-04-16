The Forward Model
=================

The forward model maps a parameter vector :math:`\theta` to a list of
predicted images :math:`\hat{d}_b`, one per filter/observation
:math:`b`. The prediction for a single observation is

.. math::
   :label: forward

   \hat{d}_b \;=\; \mathcal{R}_b \Bigl[\,
   \bigl( \mathbf{I}_b(\theta) \bigr) \, \star \, \mathrm{PSF}_b
   \,\Bigr] ,

where

* :math:`\mathbf{I}_b(\theta)` is the :math:`n_y \times n_x` **model
  image** in filter :math:`b` on the fine model grid, in maggies;
* :math:`\mathrm{PSF}_b` is the filter's point-spread function, rescaled
  to the model pixel scale;
* :math:`\star` is the 2-D convolution; and
* :math:`\mathcal{R}_b` is a flux-conserving resampling from the model
  grid to the observation grid.

The model image itself is

.. math::
   :label: modelimage

   \bigl[\mathbf{I}_b(\theta)\bigr]_i \;=\;
   \frac{1}{\mathrm{ABzp}_b} \int T_b(\lambda) \, \lambda \,
     F_{\lambda, i}(\theta) \, d\lambda ,

for model pixel :math:`i` (flattened row-major). :math:`F_{\lambda, i}`
is the observed-frame flux density produced by SED evaluation at the
per-pixel parameter values, and :math:`\mathrm{ABzp}_b` is the AB
zero-point integral that converts physical flux to maggies.

Pipeline Stages
---------------

A single call to ``predict(theta, observations, sps)`` executes the
following stages; each is documented in its own page.

1. **Parameter unpacking.**
   ``set_parameters(theta)`` maps the free-parameter vector into the
   ``params`` dictionary, obeying the shared/spatial ordering.
   See :doc:`parameter_system`.

2. **Batched SED evaluation.**
   All :math:`n_{\text{pix}}` pixels are pushed through the speculator
   neural emulator in one batched forward pass, producing a
   :math:`(n_{\text{pix}}, n_\lambda)` matrix of rest-frame spectra.
   See :doc:`sed_emulator`.

3. **Per-pixel flux normalization.**
   Rest-frame :math:`L_\lambda` is converted to observed-frame
   :math:`F_\lambda` using stellar mass, luminosity distance, and a
   :math:`1/(1+z)` factor that corrects from per-rest-frame-Å to
   per-observed-frame-Å. See :doc:`sed_emulator`.

4. **Filter projection.**
   Each filter is applied as a single dot product:
   :math:`F_\lambda \cdot w_b`, where the weights
   :math:`w_b = T_b \lambda\, d\lambda / \mathrm{ABzp}_b` are computed
   once per observation and cached. The JAX path stacks all weight
   vectors into a single :math:`(n_\lambda, N_{\text{filt}})` matrix
   and performs one matmul to produce per-pixel photometry in every
   filter simultaneously. See :doc:`filter_projection`.

5. **PSF convolution.**
   The model image is convolved with the PSF on the fine grid using
   ``fftconvolve`` (NumPy) or ``jax.scipy.signal.fftconvolve`` (JAX).
   See :doc:`psf_convolution`.

6. **Flux-conserving resampling.**
   The convolved image is resized from the model grid to the observation
   grid using bilinear interpolation with an explicit
   :math:`n_{\text{in}}/n_{\text{out}}` rescaling that conserves total
   flux. See :doc:`resampling`.

The returned list has one 2-D array per observation, shaped like the
observation's ``flux`` array, and can be compared to data through the
existing :py:mod:`~prospect.likelihood.noise_model`.

Why a Fine Model Grid?
----------------------

All observations share one fine model grid because it is the *smallest*
grid on which we can realistically represent the true surface-brightness
distribution before it is degraded by any filter's PSF. The rule of
thumb is:

* **Model pixel scale ≲ half the FWHM of the narrowest PSF** (Nyquist).
* Each **observation's pixel scale must be an integer multiple** (or a
  close multiple) of the model pixel scale, so that
  flux-conserving rebinning has a well-defined target shape.

On that grid, the PSF convolution is exact up to the model's own
resolution, and the rebinning step is a small, bounded-error operation.
This is the key difference from "match to worst resolution": every band
sees the same *model* but through its *own* PSF, so no photometric
information is thrown away at the input stage.

Why Separate NumPy and JAX Back-ends?
-------------------------------------

The two back-ends implement **identical** math but serve different
sampling regimes:

* **NumPy** (:py:class:`~prospect.models.scene_model.SceneModel`) is a
  readable reference implementation used with gradient-free samplers
  (emcee, dynesty). The per-filter loop is explicit and the filter
  projection is cached per observation. It's fast enough for small
  grids (:math:`\lesssim 10 \times 10`) where ensemble / nested
  samplers remain viable.

* **JAX** (:py:class:`~prospect.models.jax_scene_model.JaxSceneModel`)
  is a pure-JAX reimplementation where every primitive admits a
  gradient. It is used with BlackJAX NUTS, which exploits the gradient
  to achieve near-constant cost per effective sample even at
  :math:`\mathcal{O}(10^3)` dimensions.

The two give the same predictions for a given :math:`\theta` to within
float32 precision, and both inherit from
:py:class:`~prospect.models.parameters.ProspectorParams`, so any
downstream analysis code sees the same interface.

Cost Model
----------

For a single likelihood call, the asymptotic cost is dominated by:

1. **Emulator forward pass**:
   :math:`\mathcal{O}(n_{\text{pix}} \cdot n_{\text{hidden}}^2)` —
   three sub-models, each a small MLP; batched.
2. **Filter projection**:
   :math:`\mathcal{O}(n_{\text{pix}} \cdot n_\lambda \cdot
   N_{\text{filt}})` — a single matmul in JAX.
3. **PSF convolution**:
   :math:`\mathcal{O}(N_{\text{filt}} \cdot n_y n_x \log(n_y n_x))` via
   FFT.
4. **Resampling**:
   :math:`\mathcal{O}(N_{\text{filt}} \cdot n_y n_x)`.

For a 20×20 grid with 4 filters, a JIT-compiled JAX call on a modern
GPU takes a few milliseconds. The gradient has comparable cost.

Where to Go Next
----------------

* :doc:`sed_emulator` — how speculator is wired into the per-pixel loop
  and why we work in log-space.
* :doc:`filter_projection` — the cached integration weights and the
  stacked-matmul batching strategy.
* :doc:`psf_convolution` — PSF preparation and same-size FFT
  convolution.
* :doc:`resampling` — the flux-conserving bilinear resize and its
  alternatives.
