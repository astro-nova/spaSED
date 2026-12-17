"""
FROZEN COPY (2026-12-17) of the old six-stage pipeline (stages 4-6: warmup / explore / sample on the
regional replica-exchange engine), kept so its tests and stored workdirs stay usable. Not maintained; the
workflow is spased.fitting (prepare_model, fit_integrated, initialize_model, warmup, fit).

config.py -- the two configuration layers of the pipeline.

- :class:`BasicConfig`: the user-facing choices made in the notebook (work
  directory, integrated error floor and one-zone prior mapping, amplitude
  refinement, run limits, seed, the physical quantities and fields to
  report). The scientific model, observations and priors are ordinary Python
  objects built in the notebook, not configuration.
- :class:`SamplingConfig`: every numerical choice, from the packaged,
  commented ``spased/config/sampling.default.yaml`` (optionally overridden
  by a user ``sampling.yaml``). Unknown keys, wrong types and conflicting
  values are refused before any computation.
- :class:`PipelineConfig`: the two together, passed to the stage functions.

The stage functions save the evaluated basic settings and the resolved
sampling settings with every result (``basic.resolved.yaml``,
``sampling.resolved.yaml``); later calls with ``config=None`` inherit them.
"""

import copy
import dataclasses
import os
from importlib import resources

import numpy as np

__all__ = ["SamplingConfig", "BasicConfig", "PipelineConfig", "DEFAULT_SAMPLING_FILE"]

DEFAULT_SAMPLING_FILE = "sampling.default.yaml"

# keys whose value may be null although the default is not (and vice versa)
_NULLABLE = {("integrated", "maxcall")}
# values restricted to a set of choices
_CHOICES = {("kernel", "local_kernel"): ("hmc",),
            ("kernel", "reference"): ("auto", "prior"),
            ("kernel", "metric"): ("fixed", "diag", "lowrank"),
            ("emulator", "build", "stellar"): ("auto", "basis", "axes"),
            ("initialization", "seed_selection"): ("posterior_representatives",),
            ("storage", "save_every_step"): (True,),
            ("storage", "compression"): ("lossless",),
            ("preconditioners", "curvature"): ("gauss-newton", "exact")}


def _yaml():
    try:
        import yaml
    except ImportError as err:        # pragma: no cover
        raise ImportError("the sampling configuration needs PyYAML (pip install pyyaml)") from err
    return yaml


def _default_text():
    return resources.files("spased.dev.regional").joinpath(DEFAULT_SAMPLING_FILE).read_text()


def _check(user, default, path=()):
    """Refuse keys missing from the default schema and type mismatches."""
    for key, value in user.items():
        where = ".".join(path + (str(key),))
        if key not in default:
            raise KeyError(f"sampling config: unknown key {where!r} (see "
                           f"SamplingConfig.write_default for the documented keys)")
        ref = default[key]
        if isinstance(ref, dict):
            if not isinstance(value, dict):
                raise TypeError(f"sampling config: {where!r} must be a section (mapping)")
            _check(value, ref, path + (str(key),))
            continue
        if value is None:
            if ref is not None and path + (key,) not in _NULLABLE:
                raise TypeError(f"sampling config: {where!r} cannot be null")
            continue
        if ref is None:
            continue
        if ref == "auto":
            # "auto" or an explicit value (a count, or on/off)
            ok = isinstance(value, (str, bool, int, float))
        else:
            ok = (isinstance(value, bool) == isinstance(ref, bool)
                  and (isinstance(value, type(ref))
                       or (isinstance(ref, float) and isinstance(value, int))
                       or (isinstance(ref, (list, tuple))
                           and isinstance(value, (list, tuple)))))
        if not ok:
            raise TypeError(f"sampling config: {where!r} = {value!r} has the wrong type "
                            f"(default {ref!r})")
        choices = _CHOICES.get(path + (key,))
        if choices is not None and value not in choices:
            raise ValueError(f"sampling config: {where!r} must be one of {choices}, got {value!r}")


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _diff(a, b, path=()):
    """Dotted keys whose values differ between two resolved configs."""
    out = []
    for k in sorted(set(a) | set(b)):
        va, vb = a.get(k), b.get(k)
        if isinstance(va, dict) and isinstance(vb, dict):
            out += _diff(va, vb, path + (k,))
        elif va != vb:
            out.append(".".join(path + (k,)))
    return out


class SamplingConfig:
    """Every numerical choice of the pipeline (see ``sampling.default.yaml``).

    Use :meth:`load_default` or :meth:`load`; access a section as
    ``config["warmup"]``.
    """

    def __init__(self, data, source="default"):
        default = _yaml().safe_load(_default_text())
        _check(data, default)
        self._data = _merge(default, data)
        self.source = source
        self._validate_consistency()

    @classmethod
    def load_default(cls):
        """The packaged default."""
        return cls({}, source="default")

    @classmethod
    def load(cls, path):
        """A user file: its values override the packaged default."""
        with open(path) as f:
            data = _yaml().safe_load(f) or {}
        return cls(data, source=os.path.abspath(path))

    @classmethod
    def from_dict(cls, data, source="dict"):
        return cls(dict(data), source=source)

    @staticmethod
    def write_default(path):
        """Copy the commented default file to ``path`` for editing."""
        with open(path, "w") as f:
            f.write(_default_text())
        return path

    def _validate_consistency(self):
        d = self._data
        k = d["kernel"]
        if not (k["min_replicas"] >= 3 and k["max_replicas"] >= k["min_replicas"]):
            raise ValueError("sampling config: need 3 <= kernel.min_replicas <= kernel.max_replicas")
        if not 0 < k["target_rejection"] < 1:
            raise ValueError("sampling config: kernel.target_rejection must lie in (0, 1)")
        s = d["sampling"]
        if s["max_settle"] < s["min_settle"]:
            raise ValueError("sampling config: sampling.max_settle < sampling.min_settle")
        e = d["exploration"]
        if e["disc_burn"] >= e["n_disc"]:
            raise ValueError("sampling config: exploration.disc_burn must be below n_disc")
        if not all(0 < f < 1 for f in e["disc_fractions"]):
            raise ValueError("sampling config: exploration.disc_fractions must lie in (0, 1)")
        if not all(b > 0 for b in d["preconditioners"]["betas"]) or \
                max(d["preconditioners"]["betas"]) != 1.0:
            raise ValueError("sampling config: preconditioners.betas must be positive and "
                             "include 1.0")
        if any(int(n) <= 0 for n in d["warmup"]["rounds"]):
            raise ValueError("sampling config: warmup.rounds must be positive sweep counts")

    def __getitem__(self, section):
        return self._data[section]

    def resolved(self):
        """A deep copy of every effective value."""
        return copy.deepcopy(self._data)

    def save(self, path):
        """Write the resolved settings (YAML)."""
        with open(path, "w") as f:
            f.write(f"# resolved sampling settings (source: {self.source})\n")
            _yaml().safe_dump(self._data, f, sort_keys=False)

    def differences(self, other):
        """Dotted keys whose values differ from ``other`` (a SamplingConfig or dict)."""
        o = other.resolved() if isinstance(other, SamplingConfig) else other
        return _diff(self._data, o)

    def __repr__(self):
        return f"SamplingConfig(source={self.source!r})"

    # ---- settings handed to the numerical routines ----------------------------
    def production_settings(self):
        """Keyword arguments of the replica-exchange driver in the production
        configuration (kernel, ladder, warmup and preconditioner bands)."""
        k = dict(self._data["kernel"])
        w = self._data["warmup"]
        k.update(warmup_rounds=tuple(int(n) for n in w["rounds"]),
                 step_adapt_sweeps=int(w["step_adapt_sweeps"]),
                 precondition_betas=tuple(float(b) for b in self._data["preconditioners"]["betas"]),
                 checkpoint_every=int(self._data["storage"]["checkpoint_every"]))
        return k

    def preconditioner_settings(self):
        p = dict(self._data["preconditioners"])
        return {"betas": tuple(float(b) for b in p["betas"]), "patch": int(p["patch"]),
                "shared_block": p["shared_block"], "amplitude": p["amplitude"],
                "curvature": p["curvature"]}

    def engine_settings(self, seed=0):
        """The flat settings of the exploration / probability engine."""
        e, s, u = self._data["exploration"], self._data["sampling"], self._data["uncertainty"]
        out = {k: v for k, v in e.items() if k != "splitting"}
        out.update(e["splitting"])
        out.update(s)
        out.update(block=u["block"], n_boot=u["n_boot"], seed=int(seed))
        out["disc_fractions"] = tuple(out["disc_fractions"])
        return out


@dataclasses.dataclass
class BasicConfig:
    """The user-facing choices of a pipeline run, made in the notebook.

    Parameters
    ----------
    workdir : str
        Directory of every stage output (created if missing).
    analysis : {"image", "integrated_only"}
        ``"integrated_only"`` ends with a valid one-zone posterior at stage 2.
    integrated_error_floor : float
        Fractional error floor of the integrated photometry (applied once to
        the propagated uncertainty of the sums; separate from the image
        floors set per band).
    integrated_prior_mapping : dict, optional
        ``{name: prior}``: one-zone priors on totals, e.g. on the total
        ``logmass``. Parameters not listed use their per-pixel scalar prior
        for the one-zone value, recorded as that approximation (a one-zone
        prior on a total is not the prior induced by per-pixel amplitudes).
    refine_amplitudes : bool
        Fit the free spatial amplitude maps of every start before warmup
        (default). ``False`` keeps supplied maps exactly.
    max_call_minutes : float, optional
        Wall-time allowance of one stage call; the stage stops resumably.
    max_total_hours : float, optional
        Allowance of the whole run (all stage calls). A resource limit, not
        a guarantee of convergence.
    seed : int
        Random seed of every stage.
    report_quantities : list, optional
        Three to five :class:`~spased.fitting.quantities.Quantity` (or names
        of built-in ones) for traces and corner plots. None: supported
        defaults, with their definitions printed once.
    report_fields : list of str, optional
        Up to four spatial parameters for the default map page.
    """

    workdir: str = "spased_fit"
    analysis: str = "image"
    integrated_error_floor: float = 0.02
    integrated_prior_mapping: dict = None
    refine_amplitudes: bool = True
    max_call_minutes: float = None
    max_total_hours: float = None
    seed: int = 0
    report_quantities: list = None
    report_fields: list = None

    def __post_init__(self):
        if self.analysis not in ("image", "integrated_only"):
            raise ValueError("BasicConfig.analysis must be 'image' or 'integrated_only'")
        f = float(self.integrated_error_floor)
        if not (np.isfinite(f) and f >= 0):
            raise ValueError("BasicConfig.integrated_error_floor must be a non-negative fraction")
        for name in ("max_call_minutes", "max_total_hours"):
            v = getattr(self, name)
            if v is not None and not (np.isfinite(v) and v > 0):
                raise ValueError(f"BasicConfig.{name} must be positive (or None)")
        if self.report_quantities is not None and not 1 <= len(self.report_quantities) <= 5:
            raise ValueError("BasicConfig.report_quantities: choose one to five quantities "
                             "(three to five recommended)")
        if self.report_fields is not None and len(self.report_fields) > 4:
            raise ValueError("BasicConfig.report_fields: at most four fields on the map page")
        if self.integrated_prior_mapping is not None and not isinstance(
                self.integrated_prior_mapping, dict):
            raise TypeError("BasicConfig.integrated_prior_mapping must be a dict {name: prior}")

    def record(self):
        """A plain, serializable description of the evaluated settings."""
        out = {}
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            if f.name == "integrated_prior_mapping" and v is not None:
                v = {k: f"{type(p).__name__}({getattr(p, 'params', {})})" for k, p in v.items()}
            elif f.name == "report_quantities" and v is not None:
                v = [getattr(q, "name", q) for q in v]
            out[f.name] = v
        return out

    def save(self, path):
        with open(path, "w") as fh:
            fh.write("# evaluated basic settings (from the notebook; a record, not an input)\n")
            _yaml().safe_dump(_plain(self.record()), fh, sort_keys=False)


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


@dataclasses.dataclass
class PipelineConfig:
    """The basic notebook settings and the detailed sampling settings."""

    basic: BasicConfig
    sampling: SamplingConfig = None

    def __post_init__(self):
        if not isinstance(self.basic, BasicConfig):
            raise TypeError("PipelineConfig.basic must be a BasicConfig")
        if self.sampling is None:
            self.sampling = SamplingConfig.load_default()
        if not isinstance(self.sampling, SamplingConfig):
            raise TypeError("PipelineConfig.sampling must be a SamplingConfig")

    def save(self, directory):
        """Write ``basic.resolved.yaml`` and ``sampling.resolved.yaml``."""
        os.makedirs(directory, exist_ok=True)
        self.basic.save(os.path.join(directory, "basic.resolved.yaml"))
        self.sampling.save(os.path.join(directory, "sampling.resolved.yaml"))
