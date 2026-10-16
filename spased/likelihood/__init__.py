"""The scene likelihood's image noise model. ``NoiseModel`` stays importable
so that pickled observations carrying the old default noise object load."""
from .noise_model import NoiseModel
from .image_noise import IndependentGaussian, image_noise

__all__ = ["IndependentGaussian", "image_noise", "NoiseModel"]
