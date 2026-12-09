"""Modular per-pixel spectral models.

Build a model from components (emitters, stages, derived quantities)::

    from spased.spectral import (ModelComponents, SSPStars, DelayedTauSFH,
                                 NebularLines, NebularContinuum, AGNDisk, AGNLines,
                                 DustAttenuation, Casey12)
    sm = ModelComponents([SSPStars(basis="ssp", sfh=DelayedTauSFH()),
                        NebularLines(), NebularContinuum(), AGNDisk(), AGNLines(),
                        DustAttenuation("kc13"), Casey12()])
    print(sm.describe())

Stellar spectra are exact FSPS spectra from precomputed tables, with a chosen
SFH (``basis="ssp"``) or on fixed age bins (``basis="bins"``)::

    sm = ModelComponents([SSPStars(basis="bins", zred=0.3),       # found or built
                        NebularLines(), NebularContinuum(),
                        DustAttenuation("salim18"), Casey12()])

or a named configuration: ``presets.prospector_alpha(zred)``.

See ``MODULAR_SPECTRAL_MODEL.md`` at the repository root for conventions.
"""

from .base import *
from .sfh import *
from .attenuation import *
from .igm import *

try:
    from .nebular import *
except ImportError:      # pragma: no cover
    pass

try:
    from .agn import *
except ImportError:      # pragma: no cover
    pass

from .dust_emission import *
from .data import (data_dir, table_path, save_table, load_table, SCHEMAS, validate,
                   SchemaError, MetaMismatchError)
from .ssp import *
from . import presets
