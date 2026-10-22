"""Modular per-pixel spectral models.

Build a model from components (emitters, stages, derived quantities)::

    from spased.spectral import (ModelComponents, SpeculatorContinuum,
                                 NebularLines, AGNDisk, AGNLines,
                                 DustAttenuation)
    sm = ModelComponents([SpeculatorContinuum(model_dir),
                        NebularLines(), AGNDisk(), AGNLines(),
                        DustAttenuation("kc13")])
    print(sm.describe())

or use the emulator for the dust-free stars only and model the rest::

    sm = ModelComponents([SpeculatorContinuum(model_dir, intrinsic=True),
                        NebularLines(), DustAttenuation("kc13"),
                        DustEmission(), AGNTorus("fagn")])

or exact FSPS stellar spectra from precomputed tables, with a chosen SFH::

    sm = ModelComponents([SSPStars(basis="bins", zred=0.3),       # found or built
                        NebularLines(), NebularContinuum(),
                        DustAttenuation("salim18"), Casey12()])
    sm = ModelComponents([SSPStars(basis="ssp", sfh=DelayedTauSFH()), ...])

or a named configuration: ``presets.prospector_alpha(zred)``.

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
from .data import (data_dir, table_path, save_table, load_table, SCHEMAS, validate,
                   SchemaError, MetaMismatchError)
from .ssp import *
from . import presets


def as_spectral_model(sps, backend=None):
    """Return ``sps`` if it is a ModelComponents, else wrap a legacy speculator basis."""
    if is_model_components(sps):
        return sps
    if hasattr(sps, "log_spectrum_batch") and hasattr(sps, "_param_map"):
        cached = getattr(sps, "_as_spectral_model", None)
        if cached is None:
            if backend is None:
                backend = "jax" if type(sps).__name__.startswith("Jax") else "numpy"
            cached = ModelComponents([SpeculatorContinuum.from_basis(sps)], backend=backend)
            sps._as_spectral_model = cached
        return cached
    raise TypeError(f"Cannot build a ModelComponents from {type(sps).__name__}")
