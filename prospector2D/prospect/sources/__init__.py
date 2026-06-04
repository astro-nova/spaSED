from .galaxy_basis import *
from .agnssp_basis import *

# The 2D speculator basis is JAX-only (the numpy backend was removed).
try:
    from .jax_speculator_basis import *
except ImportError:
    pass

__all__ = ["CSPSpecBasis", "SSPBasis",
           "FastStepBasis", "AGNSSPBasis",
           "JaxSpeculatorBasis"]
