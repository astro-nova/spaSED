"""Inference machinery shared by the samplers of the fitting workflow.

- :mod:`.target`: the tempered target (reference q, ratio V, prior box, collective directions, metric parts,
  summaries, named quantities, identity); :func:`scene_target` for a scene model.
- :mod:`.physical_kernel`: reflective HMC in physical coordinates; :mod:`.scalable_metric`: its structured metric.
- :mod:`.tuning`: Buchholz et al.'s pilot rule; :mod:`.ladder`: temperature ladders, round trips, fronts;
  :mod:`.autocorr`: autocorrelation times and effective sample sizes.
- :mod:`.nrpt`: non-reversible parallel tempering (the workflow's sampler); :mod:`.records`: per-sweep records
  outside the checkpoint.
- :mod:`.backends`: the interface between the workflow and a sampler; :mod:`.samples`: the
  sampler-independent :class:`SampleSet`.

The modules that need JAX import it themselves; ``autocorr``, ``ladder``, ``tuning``, ``records``, ``samples`` and
``errors`` are numpy only. Experiments stay in :mod:`spased.dev` (whose ``nrpt_physical``, ``physical_kernel`` and
``scalable_metric`` are the development copies of the modules here).
"""

from .errors import SamplerStop
from .samples import SampleSet
from .backends import SamplerBackend, NRPTBackend, get_backend, register_backend, BACKENDS

__all__ = ["SamplerStop", "SampleSet", "SamplerBackend", "NRPTBackend", "get_backend", "register_backend",
           "BACKENDS"]
