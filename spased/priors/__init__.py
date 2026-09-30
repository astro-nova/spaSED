"""Priors: per-parameter distributions and spatial priors over parameter maps.

Modules
-------
distributions     1D prior distributions (``TopHat``, ``Normal``, ``ClippedNormal``,
                  ``LogUniform``, ``StudentT``, ...), used in every parameter config
parameter_prior   JAX densities of the 1D distributions (``build_log_prior``)
scales            ``prior_half_width``: the prior width that makes GMRF smoothing
                  and MAP coordinates dimensionless
beta              Prospector-beta population priors (import explicitly; needs astropy)
base              ``SpatialPrior`` (the interface) and ``SpatialPriorSet`` (their sum)
gmrf_prior        ``GMRFPrior`` smoothing prior and the GMRF whitening helpers
agn_prior         ``RadialAGNPrior`` and ``agn_center_config``

Adding a spatial prior: subclass :class:`SpatialPrior` in a new
``<name>_prior.py``, implement ``log_prior(params, layout)`` (``params`` maps
each parameter to its field-shaped value, e.g. ``(n_y, n_x)`` maps), and export
it here.

The old locations (``spased.models.priors``, ``.priors_beta``, ``.jax_priors``,
``.spatial_priors``) still import, and results pickled with them still load.
"""

from .distributions import *
from .base import *
from .scales import *

try:                     # the spatial priors and the parameter log-prior need JAX
    from .gmrf_prior import *
    from .agn_prior import *
    from .parameter_prior import build_log_prior, build_parameter_log_prior
except ImportError:      # pragma: no cover
    pass
