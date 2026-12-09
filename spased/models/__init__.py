"""The scene model: parameter layout, model pixel grid, the JAX forward model
and posterior (:class:`Model`), the per-run photometry emulator, the
amplitude-map sampling coordinate and image-based initialization. Priors
live in :mod:`spased.priors`.
"""

from .pixel_grid import PixelGrid
from .parameter_layout import ParameterLayout
from .initialization import (initialize_logmass_from_image, fit_sersic_2d,
                             DEFAULT_ML_RATIOS)
from .jax_scene_model import Model
from .scene_prediction import ScenePrediction, summarize_seds
from .photometry_emulator import (PhotometryEmulator, build_photometry_emulator,
                                  validate_photometry_emulator, emulator_log_weights)
from .amplitude_map import build_amplitude_map
from .source_profiles import PointSource


__all__ = ["PixelGrid",
           "ParameterLayout",
           "Model",
           "ScenePrediction", "summarize_seds",
           "PhotometryEmulator",
           "build_photometry_emulator",
           "validate_photometry_emulator", "emulator_log_weights",
           "build_amplitude_map",
           "PointSource",
           "initialize_logmass_from_image",
           "fit_sersic_2d",
           "DEFAULT_ML_RATIOS",
           ]
