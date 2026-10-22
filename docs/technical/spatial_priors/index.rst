Spatial priors
==============

Each spatial prior is a subclass of :py:class:`~spased.priors.SpatialPrior`
in its own module of :py:mod:`spased.priors` (``continuity_prior``,
``radial_prior``). Spatial priors are functions of the whole parameter vector, evaluated on the
physical :math:`\theta`, so that their scales have direct physical meaning.
Several can be combined in a
:py:class:`~spased.priors.SpatialPriorSet`, which adds their
log-densities; the loop over priors is unrolled when the function is traced,
so it adds no run-time overhead.

.. toctree::
   :maxdepth: 1

   gmrf
   radial_agn
