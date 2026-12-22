"""Priors: per-parameter distributions and spatial priors over parameter maps.

Modules
-------
distributions     1D prior distributions (``TopHat``, ``Normal``, ``ClippedNormal``,
                  ``ClippedStudentT``, ``LogUniform``, ...), used in every parameter config
parameter_prior   JAX densities of the 1D distributions (``build_log_prior``)
scales            ``prior_half_width``: the prior width that makes MAP coordinates
                  dimensionless
beta              Prospector-beta population priors (import explicitly; needs astropy)
base              ``SpatialPrior`` (the interface) and ``SpatialPriorSet`` (their sum)
continuity_prior  ``ContinuityPrior`` (neighbour differences with physical-unit widths)
                  and the DCT helpers of its Laplacian
radial_prior      ``RadialDecayPrior`` and ``radial_center_config``

Adding a spatial prior: subclass :class:`SpatialPrior` in a new
``<name>_prior.py``, implement ``log_prior(params, layout)`` (``params`` maps
each parameter to its field-shaped value, e.g. ``(n_y, n_x)`` maps) and
``parameter_names()`` (the maps it acts on), and export it here.
"""

from .distributions import *
from .base import *
from .scales import *

try:                     # the spatial priors and the parameter log-prior need JAX
    from .continuity_prior import *
    from .radial_prior import *
    from .parameter_prior import build_log_prior, build_parameter_log_prior
except ImportError:      # pragma: no cover
    pass
