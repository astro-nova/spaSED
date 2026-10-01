Optimisation and sampling
=========================

A fit has four stages (:doc:`/guide/fitting/index`): a MAP search from
several starts, the construction of the sampler's coordinates at a reference
point, a warm-up per start, and production runs in each posterior region.
These pages describe the methods behind each stage. The first explains why
the model is written in JAX; the next two cover the optimisation; the last
three cover the sampler, why it was chosen, and the preconditioning that
makes it efficient at :math:`10^4`–:math:`10^5` dimensions.

.. toctree::
   :maxdepth: 2

   jax
   optimization
   multistart
   nuts
   preconditioning
   sampling
