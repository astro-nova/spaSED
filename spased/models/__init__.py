"""This module includes objects that store parameter specfications and
efficiently convert between parameter dictionaries and parameter vectors
necessary for fitting algorithms.  There are submodules for parameter priors,
common parameter transformations, and pre-defined sets of parameter
specifications.
"""


from .parameters import ProspectorParams
from .sedmodel import SpecModel, HyperSpecModel, AGNSpecModel, AGNPolySpecModel
from .pixel_grid import PixelGrid
from .parameter_layout import ParameterLayout
from .initialization import (initialize_logmass_from_image, fit_sersic_2d,
                             DEFAULT_ML_RATIOS)

# The 2D scene model is JAX-only (the numpy/emcee backend was removed). The
# import is guarded so the rest of the models package still imports when JAX
# is unavailable.
try:
    from .jax_scene_model import JaxSceneModel
    from .photometry_emulator import (PhotometryEmulator, build_photometry_emulator,
                                      validate_photometry_emulator,
                                      emulator_log_weights)
    from .amplitude_map import build_amplitude_map
except ImportError:
    pass


__all__ = ["ProspectorParams",
           "SpecModel",
           "HyperSpecModel",
           "AGNSpecModel",
           "AGNPolySpecModel",
           "PixelGrid",
           "ParameterLayout",
           "JaxSceneModel",
           "PhotometryEmulator",
           "build_photometry_emulator",
           "validate_photometry_emulator", "emulator_log_weights",
           "build_amplitude_map",
           "initialize_logmass_from_image",
           "fit_sersic_2d",
           "DEFAULT_ML_RATIOS",
           ]

