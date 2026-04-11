from .galaxy_basis import *
from .agnssp_basis import *

try:
    from .speculator_basis import *
except ImportError:
    pass

try:
    from .jax_speculator_basis import *
except ImportError:
    pass

__all__ = ["CSPSpecBasis", "SSPBasis",
           "FastStepBasis", "AGNSSPBasis",
           "SpeculatorBasis",
           "JaxSpeculatorBasis"]
