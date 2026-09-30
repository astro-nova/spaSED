"""Priors: per-parameter distributions and spatial priors over parameter maps.

Modules
-------
distributions     1D prior distributions (``TopHat``, ``Normal``, ``ClippedNormal``,
                  ``LogUniform``, ``StudentT``, ...), used in every parameter config
parameter_prior   JAX log-prior of the whole parameter vector (built from the configs)
beta              Prospector-beta population priors (import explicitly; needs astropy)
base              ``SpatialPrior`` (the interface) and ``SpatialPriorSet`` (their sum)
gmrf_prior        ``GMRFPrior`` smoothing prior and the GMRF whitening helpers
agn_prior         ``RadialAGNPrior`` and ``agn_center_config``

Adding a spatial prior: subclass :class:`SpatialPrior` in a new
``<name>_prior.py``, implement ``log_prior``, and export it here.

The old locations (``prospect.models.priors``, ``.priors_beta``, ``.jax_priors``,
``.spatial_priors``) still import, and results pickled with them still load.
"""

from .distributions import *
from .base import *

try:                     # the spatial priors and the parameter log-prior need JAX
    from .gmrf_prior import *
    from .agn_prior import *
    from .parameter_prior import build_log_prior, build_parameter_log_prior
except ImportError:      # pragma: no cover
    pass
