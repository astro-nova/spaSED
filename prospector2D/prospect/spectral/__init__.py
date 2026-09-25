"""Modular per-pixel spectral models.

Build a model from components (emitters, stages, derived quantities)::

    from prospect.spectral import (SpectralModel, SpeculatorContinuum,
                                   NebularLines, AGNDisk, AGNLines,
                                   DustAttenuation)
    sm = SpectralModel([SpeculatorContinuum(model_dir),
                        NebularLines(), AGNDisk(), AGNLines(),
                        DustAttenuation("kc13")])
    print(sm.describe())

or use the emulator for the dust-free stars only and model the rest::

    sm = SpectralModel([SpeculatorContinuum(model_dir, intrinsic=True),
                        NebularLines(), DustAttenuation("kc13"),
                        DustEmission(), AGNTorus("fagn")])

See ``MODULAR_SPECTRAL_MODEL.md`` at the repository root for conventions.
"""

from .base import *
from .cosmology import *
from .sfh import *
from .attenuation import *
from .igm import *
from .speculator import *

try:
    from .nebular import *
except ImportError:      # pragma: no cover
    pass

try:
    from .agn import *
except ImportError:      # pragma: no cover
    pass

from .young import *
from .dust_emission import *


def as_spectral_model(sps, backend=None):
    """Return ``sps`` if it is a SpectralModel, else wrap a legacy speculator basis."""
    if isinstance(sps, SpectralModel):
        return sps
    if hasattr(sps, "log_spectrum_batch") and hasattr(sps, "_param_map"):
        cached = getattr(sps, "_as_spectral_model", None)
        if cached is None:
            if backend is None:
                backend = "jax" if type(sps).__name__.startswith("Jax") else "numpy"
            cached = SpectralModel([SpeculatorContinuum.from_basis(sps)], backend=backend)
            sps._as_spectral_model = cached
        return cached
    raise TypeError(f"Cannot build a SpectralModel from {type(sps).__name__}")
