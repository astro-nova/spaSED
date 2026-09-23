fitting and likelihood (dispatch and the 1D path)
=================================================

.. py:module:: prospect.fitting.fitting

This page covers the glue: the ``fit_model`` dispatcher, and the
numpy likelihood machinery (``lnprobfn``, the noise models) that serves
the *1D* Prospector path. The 2D JAX posterior does not go through any
of the likelihood classes here — it computes its chi-squared directly
inside
:py:meth:`~prospect.models.jax_scene_model.JaxSceneModel.build_log_posterior_fn`
from each observation's ``uncertainty`` and ``mask``.

.. py:function:: fit_model(observations, model, sps, lnprobfn=lnprobfn, optimize=False, emcee=False, nested_sampler="", jax_hmc=False, **kwargs)

   The single dispatch entry point. It first calls ``obs.rectify()``
   on every observation, then routes:

   * ``optimize=True`` — runs :py:func:`run_minimize` (scipy, numpy
     path) and sets the model state to the best fit; runs before any
     sampler.
   * ``jax_hmc=True`` — calls
     :py:func:`~prospect.fitting.jax_sampling.run_jax_nuts`
     with all remaining ``**kwargs`` forwarded verbatim, stores the
     ``(result, duration)`` tuple in ``output["sampling"]`` and returns
     immediately (any ``emcee``/``nested_sampler`` request is skipped;
     the ``lnprobfn`` argument is ignored on this path).
   * ``emcee=True`` or ``nested_sampler="dynesty"`` (a string, not a
     boolean) — the 1D samplers, for upstream ``SpecModel``-style
     models via :py:func:`lnprobfn`. These do not work with the 2D
     scene model.

   Returns ``{"optimization": ..., "sampling": ...}``. For 2D work,
   calling ``run_jax_optimize`` / ``run_jax_nuts`` directly (as in the
   :doc:`quickstart </usage>`) is usually clearer than going through
   ``fit_model`` — the dispatcher exists mainly for compatibility with
   1D Prospector scripts.

.. py:function:: lnprobfn(theta, model=None, observations=None, sps=None, residuals=False, nested=False, negative=False, verbose=False)

   The classic numpy log posterior: prior product, then
   ``model.predict``, then per-observation likelihoods through each
   observation's noise model. Non-differentiable; used by the 1D
   emcee/dynesty/scipy paths only. With ``residuals=True`` it returns
   the concatenated chi vector (for least-squares optimization)
   instead of a scalar.

The 1D likelihood machinery
---------------------------

.. py:module:: prospect.likelihood

``compute_lnlike(pred, obs, vectors={})`` evaluates ``obs.noise.lnlike``
(falling back to a basic diagonal noise model if the attached one
fails), and ``compute_chi(pred, obs)`` returns the masked chi vector
``(pred - obs.flux) / obs.uncertainty`` (sign: model minus data). The
noise-model classes in ``prospect.likelihood.noise_model`` —
``NoiseModel`` (diagonal, with an optional outlier mixture),
``NoiseModel1D`` and ``NoiseModelCov`` (kernel-built diagonal or dense
covariances), ``NoiseModelKDE`` — are upstream 1D Prospector
functionality. For 2D fits their settings (outlier fractions, kernels)
have no effect.

.. note::

   The base ``NoiseModel.lnlikelihood`` currently computes
   :math:`-\tfrac12[\ln(2\pi)\sum \delta^2/\sigma^2 + \sum\ln\sigma^2]`
   — the chi-squared term is scaled by :math:`\ln 2\pi \approx 1.84`
   rather than 1, which is not the textbook Gaussian and changes the
   effective likelihood sharpness on the 1D path. The 2D JAX
   likelihood is unaffected (it never calls this code). Flagged here so
   the 1D behavior is not mistaken for the documented Gaussian form.
