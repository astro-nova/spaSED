Finding the MAP
===============

The first stage of a fit is a maximum a posteriori (MAP) optimisation,
:py:func:`~spased.fitting.jax_sampling.run_jax_optimize`. The MAP serves
three purposes: it is the point where the per-pixel mass matrix is estimated
(:doc:`preconditioning`), it is the reference point around which the sampler's
coordinates and the likelihood are centred (:doc:`/technical/precision`), and it is the
starting point of the chain, which then has no long burn-in to travel. This
page describes the objective, the optimiser, and the staged re-centring that
lets the optimiser actually reach the mode.

The objective
-------------

The optimiser moves in the unconstrained coordinates :math:`u` of
:doc:`/technical/initialization/priors`, where no bounds need to be enforced, but maximises
the posterior density in the *physical* coordinates, that is equation
:eq:`logpost-u` without the Jacobian term. The two objectives have different
maxima whenever a bijection is nonlinear, and the physical one is the
conventional MAP. The value and gradient of the objective are computed together
by JAX (``value_and_grad``), compiled once per stage, and passed to
``scipy.optimize.minimize``, with L-BFGS-B as the default method. L-BFGS-B
builds a low-rank approximation of the inverse Hessian from recent gradients,
which suits a high-dimensional, correlated objective whose Hessian cannot be
stored; methods that need Hessian-vector products (``trust-ncg``,
``Newton-CG``) also work but use more memory. The objective is evaluated in
the model's working precision and converted to double precision for scipy.

Why the optimiser is re-centred
-------------------------------

L-BFGS-B stops when the relative decrease of the objective in an iteration
falls below a tolerance,

.. math::

   \frac{f_k - f_{k+1}}{\max(|f_k|, |f_{k+1}|, 1)} \le \texttt{ftol},

with ``ftol`` set by ``tol``. For a raw log-posterior of magnitude
:math:`|f| \sim 10^6`, which is typical for :math:`10^5`–:math:`10^6` image
pixels, a tolerance of :math:`10^{-4}` stops the optimiser once an iteration
gains less than about 100 in log-posterior. Along the sloppy directions of the
posterior, where progress per iteration is slow, the optimiser can then stop
thousands of units short of the mode, and the chain "finds a better point"
during sampling. Lowering ``tol`` does not help much in single precision,
because a float32 number of magnitude :math:`10^6` cannot resolve changes of
order one anyway.

Both problems disappear if the objective is written relative to a reference
point close to the mode. With ``center=True`` (the default), each stage builds
the log-posterior centred on a reference point :math:`u_{\rm ref}`: the
coordinates become offsets from it, and the data term is evaluated in the
delta-:math:`\chi^2` form of :doc:`/technical/precision`, with the constant values of all
terms at the reference subtracted. Near the reference the objective is of
order one, the relative tolerance becomes effectively absolute, and small
improvements remain resolvable in float32.

The first stage is centred on the starting point (``model.theta``). Each later
stage re-centres on the best point of the previous one and restarts the
optimiser there, at the origin of its new coordinates, for at most
``n_recenter`` further stages. Each stage recompiles the objective, since the
reference constants change. The ladder stops as soon as a stage improves the
log-posterior by less than ``recenter_min_gain`` (default 1). The gains
decrease roughly geometrically, since each stage's effective tolerance scales
with the depth of the descent that remains, so a generous ``n_recenter`` costs
only the stages that still pay. For the purposes of sampling, gains much
smaller than :math:`\sqrt{n_{\rm dim}}`, the typical spread of the
log-posterior over the posterior, are irrelevant.

What is returned
----------------

The result holds the MAP in physical units (``theta_map``) and in the *bare*
unconstrained coordinates (``u_map``), independent of the centring, which is
what the mass-matrix estimators and the preconditioning diagnostic take. The
reported ``log_posterior`` is the absolute value at the MAP (the centred value
plus the stage's offset), so it can be compared between runs. The history of
the objective across stages, the convergence flag and message of the final
stage, and the numbers of iterations and function evaluations summed over
stages are returned for inspection. ``scipy_result.x`` lives in the final
stage's centred coordinates and should not be used as the MAP.

After the optimisation, the MAP is set as the model's current parameters, so
that the sampler centres on it. The sampler's chain then starts at the MAP,
which in high dimensions is not a typical point of the posterior (the typical
set lies at a distance of order :math:`\sqrt{n_{\rm dim}}` standard deviations
from the mode); warmup moves the chain into the typical set while it adapts
the step size.
