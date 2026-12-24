"""
config.py -- the three layers of a fit's configuration.

- :class:`ScienceConfig`: what is fitted and reported, made in the notebook (the analysis, the integrated
  photometry's error floor and one-zone priors, the physical quantities and maps to report). The observations,
  model, priors and image error floors are ordinary Python objects, not configuration.
- :class:`InferenceConfig`: every numerical choice of the methods, from the packaged, commented
  ``spased/config/inference.default.yaml`` (optionally overridden by a user file): emulator build and validation,
  integrated nested sampling, initialization, the sampler (``sampler.method`` and its section, e.g.
  ``sampler.nrpt``) and the seed. Unknown keys, wrong types and conflicting values are refused before any
  computation.
- :class:`ExecutionConfig`: where and with which resources (work directory, wall-time allowances, checkpoint and
  storage cadence, device memory options). Never part of a result's identity: changing it never starts a new
  revision.
- :class:`FitConfig`: the three together, passed to the stage functions.

Results record the resolved layers (``science.resolved.yaml``, ``inference.resolved.yaml``,
``execution.resolved.yaml``); later calls with ``config=None`` inherit them.

Configurations saved before 2026-12-17 (``PipelineConfig`` = ``BasicConfig`` + ``SamplingConfig``) are converted
on load (:meth:`FitConfig.from_legacy`): their emulator, integrated and initialization sections are the same, so
saved stage 1-3 results keep their identity.
"""

import copy
import dataclasses
import os
from importlib import resources

import numpy as np

__all__ = ["ScienceConfig", "InferenceConfig", "ExecutionConfig", "FitConfig", "DEFAULT_INFERENCE_FILE"]

DEFAULT_INFERENCE_FILE = "inference.default.yaml"

# keys whose value may be null although the default is not
_NULLABLE = {("integrated", "maxcall"), ("sampler", "nrpt", "n_production"),
             ("sampler", "nrpt", "max_collisions")}
# values restricted to a set of choices
_CHOICES = {("emulator", "build", "stellar"): ("auto", "basis", "axes"),
            ("initialization", "seed_selection"): ("posterior_representatives",),
            ("sampler", "nrpt", "kind"): ("m1", "b0", "m2"),
            ("sampler", "nrpt", "step_rule"): ("buchholz", "dual_averaging"),
            ("sampler", "nrpt", "coordinates"): ("declared", "physical"),
            ("sampler", "nrpt", "production"): ("chains", "ladder"),
            ("sampler", "nrpt", "step_limit"): ("none", "pilot_divergence")}


def _yaml():
    try:
        import yaml
    except ImportError as err:        # pragma: no cover
        raise ImportError("the configuration needs PyYAML (pip install pyyaml)") from err
    return yaml


def _default_text():
    return resources.files("spased.config").joinpath(DEFAULT_INFERENCE_FILE).read_text()


def _check(user, default, path=()):
    """Refuse keys missing from the default schema and type mismatches."""
    for key, value in user.items():
        where = ".".join(path + (str(key),))
        if key not in default:
            raise KeyError(f"inference config: unknown key {where!r} (see InferenceConfig.write_default for the "
                           "documented keys)")
        ref = default[key]
        if isinstance(ref, dict):
            if not isinstance(value, dict):
                raise TypeError(f"inference config: {where!r} must be a section (mapping)")
            _check(value, ref, path + (str(key),))
            continue
        if value is None:
            if ref is not None and path + (key,) not in _NULLABLE:
                raise TypeError(f"inference config: {where!r} cannot be null")
            continue
        if ref is None:
            continue
        if ref == "auto":
            ok = isinstance(value, (str, bool, int, float))
        else:
            ok = (isinstance(value, bool) == isinstance(ref, bool)
                  and (isinstance(value, type(ref))
                       or (isinstance(ref, float) and isinstance(value, int))
                       or (isinstance(ref, (list, tuple)) and isinstance(value, (list, tuple)))))
        if not ok:
            raise TypeError(f"inference config: {where!r} = {value!r} has the wrong type (default {ref!r})")
        choices = _CHOICES.get(path + (key,))
        if choices is not None and value not in choices:
            raise ValueError(f"inference config: {where!r} must be one of {choices}, got {value!r}")


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _diff(a, b, path=()):
    out = []
    for k in sorted(set(a) | set(b)):
        va, vb = a.get(k), b.get(k)
        if isinstance(va, dict) and isinstance(vb, dict):
            out += _diff(va, vb, path + (k,))
        elif va != vb:
            out.append(".".join(path + (k,)))
    return out


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return repr(x)


class InferenceConfig:
    """Every numerical choice of the methods (``inference.default.yaml``) and the seed.

    Use :meth:`load_default`, :meth:`load` (a user YAML overriding the default) or :meth:`from_dict`; access a
    section as ``config["sampler"]``.
    """

    def __init__(self, data=None, seed=0, source="default"):
        default = _yaml().safe_load(_default_text())
        data = dict(data or {})
        _check(data, default)
        self._data = _merge(default, data)
        self.seed = int(seed)
        self.source = source
        self._validate_consistency()

    @classmethod
    def load_default(cls, seed=0):
        return cls({}, seed=seed, source="default")

    @classmethod
    def load(cls, path, seed=None):
        """A user YAML overriding the default, or a file written by :meth:`save`. ``seed``: default the file's, else 0."""
        with open(path) as f:
            data = _yaml().safe_load(f) or {}
        saved = data.pop("seed", 0)
        return cls(data, seed=saved if seed is None else seed, source=os.path.abspath(path))

    @classmethod
    def from_dict(cls, data, seed=0, source="dict"):
        return cls(dict(data), seed=seed, source=source)

    @staticmethod
    def write_default(path):
        """Copy the commented default file to ``path`` for editing."""
        with open(path, "w") as f:
            f.write(_default_text())
        return path

    def _validate_consistency(self):
        from ..inference.backends import BACKENDS
        method = self._data["sampler"]["method"]
        if method not in BACKENDS:
            raise ValueError(f"inference config: sampler.method {method!r} is not an available sampler "
                             f"({sorted(BACKENDS)})")
        if method not in self._data["sampler"]:
            raise ValueError(f"inference config: no 'sampler.{method}' section for the chosen sampler")
        if self.seed < 0:
            raise ValueError("inference config: seed must be >= 0")

    def __getitem__(self, section):
        return self._data[section]

    @property
    def method(self):
        return self._data["sampler"]["method"]

    def sampler_section(self):
        """The chosen sampler's settings section (a copy)."""
        return copy.deepcopy(self._data["sampler"][self.method])

    def resolved(self):
        return copy.deepcopy(self._data)

    def save(self, path):
        with open(path, "w") as f:
            f.write(f"# resolved inference settings (source: {self.source}); seed {self.seed}\n")
            _yaml().safe_dump({"seed": self.seed, **self._data}, f, sort_keys=False)

    def differences(self, other):
        o = other.resolved() if isinstance(other, InferenceConfig) else other
        return _diff(self._data, o)

    def __repr__(self):
        return f"InferenceConfig(source={self.source!r}, sampler={self.method!r}, seed={self.seed})"


@dataclasses.dataclass
class ScienceConfig:
    """What is fitted and reported.

    Parameters
    ----------
    analysis : {"image", "integrated_only"}
        ``"integrated_only"`` ends with a valid one-zone posterior at stage 2.
    integrated_error_floor : float
        Fractional error floor of the integrated photometry (applied once to the propagated uncertainty of the
        sums; separate from the image floors set per band).
    integrated_prior_mapping : dict, optional
        ``{name: prior}``: one-zone priors on totals (e.g. on the total ``logmass``). Parameters not listed use
        their per-pixel scalar prior for the one-zone value, recorded as that approximation.
    report_quantities : list, optional
        One to five :class:`~spased.fitting.quantities.Quantity` (or names of built-in ones). Recorded at every
        sweep by the sampler (fixed for a run when its warmup starts) and shown in traces, tables and corner
        plots. None: supported defaults, with their definitions printed once.
    report_fields : list of str, optional
        Up to four spatial parameters for the default map page.
    """

    analysis: str = "image"
    integrated_error_floor: float = 0.02
    integrated_prior_mapping: dict = None
    report_quantities: list = None
    report_fields: list = None

    def __post_init__(self):
        if self.analysis not in ("image", "integrated_only"):
            raise ValueError("ScienceConfig.analysis must be 'image' or 'integrated_only'")
        f = float(self.integrated_error_floor)
        if not (np.isfinite(f) and f >= 0):
            raise ValueError("ScienceConfig.integrated_error_floor must be a non-negative fraction")
        if self.report_quantities is not None and not 1 <= len(self.report_quantities) <= 5:
            raise ValueError("ScienceConfig.report_quantities: choose one to five quantities")
        if self.report_fields is not None and len(self.report_fields) > 4:
            raise ValueError("ScienceConfig.report_fields: at most four fields on the map page")
        if self.integrated_prior_mapping is not None and not isinstance(self.integrated_prior_mapping, dict):
            raise TypeError("ScienceConfig.integrated_prior_mapping must be a dict {name: prior}")

    def record(self):
        out = {}
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            if f.name == "integrated_prior_mapping" and v is not None:
                v = {k: f"{type(p).__name__}({getattr(p, 'params', {})})" for k, p in v.items()}
            elif f.name == "report_quantities" and v is not None:
                v = [getattr(q, "name", q) for q in v]
            out[f.name] = v
        return out


@dataclasses.dataclass
class ExecutionConfig:
    """Where and with which resources; never part of a result's identity.

    Parameters
    ----------
    workdir : str
        Directory of every stage output (created if missing).
    max_call_minutes : float, optional
        Wall-time allowance of one stage call; the stage stops resumably.
    max_total_hours : float, optional
        Allowance of the whole fit (all stage calls). A resource limit, not a guarantee of convergence.
    checkpoint_every : int
        Production sweeps between sampler checkpoints (I/O cadence; the records are flushed with them).
    keep_every : int
        Production sweeps between the stored beta = 1 states, of every chain (per-sweep traces of the quantities are kept for
        every sweep regardless).
    snapshot_every : int, optional
        Production sweeps between snapshots of every temperature (None: at round ends, the freeze and the end).
    record_warmup : bool
        Per-sweep records of the warmup rounds (traces of the adaptation).
    resident : bool
        Keep every metric slot of the sampler on the device (faster) or copy them per batch (less memory).
    """

    workdir: str = "spased_fit"
    max_call_minutes: float = None
    max_total_hours: float = None
    checkpoint_every: int = 50
    keep_every: int = 10
    snapshot_every: int = None
    record_warmup: bool = True
    resident: bool = True

    def __post_init__(self):
        for name in ("max_call_minutes", "max_total_hours"):
            v = getattr(self, name)
            if v is not None and not (np.isfinite(v) and v > 0):
                raise ValueError(f"ExecutionConfig.{name} must be positive (or None)")
        for name in ("checkpoint_every", "keep_every"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"ExecutionConfig.{name} must be >= 1")

    def record(self):
        return dataclasses.asdict(self)


@dataclasses.dataclass
class FitConfig:
    """The science, inference and execution settings of a fit."""

    science: ScienceConfig = None
    inference: InferenceConfig = None
    execution: ExecutionConfig = None

    def __post_init__(self):
        self.science = self.science if self.science is not None else ScienceConfig()
        self.inference = self.inference if self.inference is not None else InferenceConfig.load_default()
        self.execution = self.execution if self.execution is not None else ExecutionConfig()
        for name, cls in (("science", ScienceConfig), ("inference", InferenceConfig),
                          ("execution", ExecutionConfig)):
            if not isinstance(getattr(self, name), cls):
                raise TypeError(f"FitConfig.{name} must be a {cls.__name__}")

    @property
    def workdir(self):
        return self.execution.workdir

    @property
    def seed(self):
        return self.inference.seed

    def save(self, directory):
        """Write ``science.resolved.yaml``, ``inference.resolved.yaml`` and ``execution.resolved.yaml``."""
        os.makedirs(directory, exist_ok=True)
        for name, rec in (("science", self.science.record()), ("execution", self.execution.record())):
            with open(os.path.join(directory, f"{name}.resolved.yaml"), "w") as fh:
                fh.write(f"# evaluated {name} settings (from the notebook; a record, not an input)\n")
                _yaml().safe_dump(_plain(rec), fh, sort_keys=False)
        self.inference.save(os.path.join(directory, "inference.resolved.yaml"))

    @classmethod
    def from_legacy(cls, old):
        """A ``PipelineConfig`` saved before 2026-12-17 (``basic`` + ``sampling``) as a FitConfig: the science and
        execution choices of ``basic``, and the emulator, integrated, initialization and reporting sections of
        ``sampling`` with the old seed (the old sampler sections have no counterpart and are dropped)."""
        b = old.basic
        science = ScienceConfig(analysis=b.analysis, integrated_error_floor=b.integrated_error_floor,
                                integrated_prior_mapping=b.integrated_prior_mapping,
                                report_quantities=b.report_quantities, report_fields=b.report_fields)
        execution = ExecutionConfig(workdir=b.workdir, max_call_minutes=b.max_call_minutes,
                                    max_total_hours=b.max_total_hours)
        data = old.sampling._data
        default = _yaml().safe_load(_default_text())
        keep = {k: data[k] for k in ("emulator", "integrated", "initialization", "reporting")
                if k in data and k in default}
        keep["reporting"] = {k: v for k, v in keep.get("reporting", {}).items() if k in default["reporting"]}
        inference = InferenceConfig(keep, seed=int(b.seed), source=f"converted from {old.sampling.source}")
        return cls(science, inference, execution)
