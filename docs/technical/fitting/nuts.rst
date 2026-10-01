Why NUTS: gradient-based sampling in many dimensions
====================================================

.. note::

   Draft. The argument is standard (Neal 2011; Hoffman & Gelman 2014;
   Betancourt 2017); the page states it for this problem and links to the
   pages where each limitation is addressed.

A fit has :math:`10^4`–:math:`10^5` free parameters. This page explains why
the sampler is the No-U-Turn Sampler (NUTS), a variant of Hamiltonian Monte
Carlo (HMC), rather than a random-walk Metropolis–Hastings, ensemble or nested
sampler, and what limits its efficiency.

Random-walk Metropolis–Hastings
-------------------------------

Metropolis–Hastings proposes a new point :math:`\theta' = \theta + \epsilon\,z`
with :math:`z` drawn from a fixed distribution, and accepts it with
probability :math:`\min[1, p(\theta')/p(\theta)]`. In :math:`d` dimensions a
random proposal moves away from the region of high probability in almost
every direction, so the step must shrink as :math:`\epsilon \propto d^{-1/2}`
to keep a useful acceptance rate (the optimal rate for a Gaussian target is
0.234; Roberts, Gelman & Gilks 1997). The chain then diffuses: crossing the
posterior takes of order :math:`d` steps, so the cost of one independent
sample grows in proportion to :math:`d` evaluations, :math:`10^4`–:math:`10^5`
here, and much faster when the posterior is correlated.

Hamiltonian Monte Carlo
-----------------------

HMC uses the gradient of the log-posterior to propose distant points that are
still accepted with high probability. It adds a momentum :math:`p` to every
parameter and simulates the motion of a particle with potential energy
:math:`-\ln p(\theta \mid d)` for a number of leapfrog steps of size
:math:`\epsilon`. Each step costs one gradient. The simulated motion follows
the shape of the posterior, so a trajectory can cross it in one proposal, and
the leapfrog integrator nearly conserves the total energy, so the acceptance
probability stays high. For a Gaussian target the step size needs to shrink
only as :math:`d^{-1/4}`, so the number of gradient evaluations per
independent sample grows as :math:`d^{1/4}`, compared with :math:`d`
log-posterior evaluations for the random walk (Neal 2011).
The gradient itself is cheap: reverse-mode differentiation gives it for a
small multiple of the cost of the log-posterior (:doc:`jax`).

The No-U-Turn Sampler
---------------------

HMC needs a trajectory length. Too short and the chain diffuses like a random
walk; too long and the trajectory turns back on itself and wastes gradients.
NUTS (Hoffman & Gelman 2014) chooses the length for every iteration: it
doubles the trajectory, forwards or backwards in time at random, until the
two ends start moving towards each other (the U-turn criterion), and then
samples a point from the whole trajectory. ``max_tree_depth`` caps the
number of doublings, so a trajectory has at most :math:`2^{d_{\max}}-1`
leapfrog steps (1023 at the default depth of 10). The step size is tuned
during warm-up by dual averaging to reach a target mean acceptance
probability (``target_acceptance=0.8``).

What limits NUTS here
---------------------

* **The condition number.** The step size is limited by the narrowest
  direction of the posterior and the trajectory length by the widest. The
  number of leapfrog steps per independent sample therefore grows with their
  ratio, the square root of the condition number of the Hessian in the
  sampler's coordinates. In a galaxy fit that ratio is very large without
  preconditioning: parameters within a pixel are strongly correlated, bright
  pixels are constrained far better than faint ones, and smooth patterns over
  many pixels are held only by the spatial prior. The preconditioning in
  :doc:`preconditioning` reduces the condition number to about 100; a
  saturated tree depth is the symptom when it is not enough.
* **Separate posterior regions.** Trajectories follow the posterior density
  and do not cross regions of very low probability, so a chain stays in the
  region where it started. Regions are found by the multi-start search
  (:doc:`multistart`) and sampled separately (:doc:`sampling`).
* **Arithmetic precision.** The acceptance test compares energies that are
  sums over :math:`10^5` pixels; in single precision their rounding error can
  be comparable to the energy changes the test is meant to measure
  (:doc:`/technical/precision`).
* **Slow collective directions.** Smooth patterns over many pixels, such as
  the age of the whole outskirts, are explored slowly even with a good
  preconditioner; collective slice moves complement NUTS for these
  (:doc:`sampling`).

Other samplers
--------------

Ensemble samplers (emcee) move walkers along lines through other walkers;
they need many more walkers than dimensions to explore the space and their
efficiency falls rapidly beyond a few tens of dimensions. Nested samplers
(dynesty) compute the evidence by shrinking a prior volume, which requires a
number of live points and likelihood evaluations that grows steeply with
dimension. Both are kept for the 1D Prospector models, where they work well,
but do not apply to the scene model.

References
----------

* Neal, R. M. (2011), *MCMC using Hamiltonian dynamics*, in Handbook of
  Markov Chain Monte Carlo, ch. 5.
* Hoffman, M. D. & Gelman, A. (2014), *The No-U-Turn Sampler*, JMLR 15, 1593.
* Betancourt, M. (2017), *A conceptual introduction to Hamiltonian Monte
  Carlo*, arXiv:1701.02434.
* Roberts, G. O., Gelman, A. & Gilks, W. R. (1997), *Weak convergence and
  optimal scaling of random walk Metropolis algorithms*, Ann. Appl. Probab. 7,
  110.
