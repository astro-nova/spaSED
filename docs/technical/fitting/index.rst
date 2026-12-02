Optimisation and sampling
=========================

The :doc:`six-stage fit </guide/fitting/index>` prepares the images,
fits their integrated light, initialises the resolved scene and then uses
replica exchange for warmup, exploration and sampling. Start with
:doc:`replica_exchange` for the ladder, the metrics and the physical-coordinate
NRPT workflow. The remaining pages explain the JAX implementation and the
optimisation, preconditioning and local NUTS tools available for diagnostics.

.. toctree::
   :maxdepth: 2

   replica_exchange
   jax
   optimization
   multistart
   nuts
   preconditioning
   sampling
