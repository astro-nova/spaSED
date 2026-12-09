JAX and automatic differentiation
=================================

.. note::

   Draft. Outline of what this page should cover; the points are settled,
   the text is not.

Everything the fit evaluates, the spectral model, the forward model, the
likelihood and the priors, is written as pure functions of the parameter
vector in `JAX <https://docs.jax.dev>`_. Three properties of JAX are used:

* **Exact gradients by automatic differentiation.** Reverse-mode
  differentiation (``jax.grad``) gives the gradient of the log-posterior with
  respect to all :math:`n_{\rm dim}` parameters for a small, constant multiple
  of the cost of one evaluation, independent of :math:`n_{\rm dim}`. Finite
  differences would need :math:`n_{\rm dim}+1` evaluations, about
  :math:`10^4` for a typical grid, and would be too noisy in single precision.
  Both the optimiser (L-BFGS-B) and the sampler (NUTS) depend on this gradient.
* **Compilation** (``jax.jit``). The log-posterior is traced once into an XLA
  program that fuses the elementwise operations and runs on the GPU. Python
  control flow on parameter values is therefore not allowed inside the model;
  components and spatial priors use ``xp`` (numpy or jax.numpy) operations and
  ``where`` selections instead (:doc:`/technical/model/spectral_model`).
* **Forward- and reverse-mode products.** Hessian-vector products
  (``jax.jvp`` of ``jax.grad``) and vector-Jacobian products of the linear
  PSF/resampling operators are used by the preconditioner estimators and the
  aperture extraction, without forming any matrix
  (:doc:`preconditioning`, :doc:`/technical/results/index`).

To cover:

* Cost of value + gradient relative to the value alone, measured on the
  stock models (table in :doc:`/guide/tips/speed`).
* Memory: reverse mode stores the intermediate arrays of the forward pass;
  every continuum channel is an :math:`n_{\rm pix}\times n_\lambda` array, which
  is what limits the grid size on a GPU.
* One code path for numpy and JAX in the spectral model.
* Precision: float32 by default and why (:doc:`/technical/precision`).
