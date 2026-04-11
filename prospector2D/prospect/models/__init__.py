"""This module includes objects that store parameter specfications and
efficiently convert between parameter dictionaries and parameter vectors
necessary for fitting algorithms.  There are submodules for parameter priors,
common parameter transformations, and pre-defined sets of parameter
specifications.
"""


from .parameters import ProspectorParams
from .sedmodel import SpecModel, HyperSpecModel, AGNSpecModel, AGNPolySpecModel
from .pixel_grid import PixelGrid
from .scene_model import SceneModel
from .initialization import (initialize_logmass_from_image, fit_sersic_2d,
                             DEFAULT_ML_RATIOS)

try:
    from .jax_scene_model import JaxSceneModel
except ImportError:
    pass


__all__ = ["ProspectorParams",
           "SpecModel",
           "HyperSpecModel",
           "AGNSpecModel",
           "AGNPolySpecModel",
           "PixelGrid",
           "SceneModel",
           "JaxSceneModel",
           "initialize_logmass_from_image",
           "fit_sersic_2d",
           "DEFAULT_ML_RATIOS",
           ]

