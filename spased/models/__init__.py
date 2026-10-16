"""The scene model: parameter layout, model pixel grid, the JAX forward model
and posterior (:class:`JaxSceneModel`), the per-run photometry emulator, the
amplitude-map sampling coordinate and image-based initialization.
``spased.models.priors`` (and ``priors_beta``, ``jax_priors``,
``spatial_priors``) are shims for :mod:`spased.priors`.
"""

from .pixel_grid import PixelGrid
from .parameter_layout import ParameterLayout
from .initialization import (initialize_logmass_from_image, fit_sersic_2d,
                             DEFAULT_ML_RATIOS)
from .jax_scene_model import JaxSceneModel
from .photometry_emulator import (PhotometryEmulator, build_photometry_emulator,
                                  validate_photometry_emulator, emulator_log_weights)
from .amplitude_map import build_amplitude_map


__all__ = ["PixelGrid",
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
