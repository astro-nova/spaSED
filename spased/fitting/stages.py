"""
stages.py -- the public calls of the fitting workflow.

::

    prepared   = prepare_model(obs_set, model=model, emulator="build", config=config)   # 1: data, model, checks
    integrated = fit_integrated(prepared)                    # 2: one-zone fit (source=None to skip)
    initial    = initialize_model(prepared, integrated)      # 3: starting state(s)
    adapted    = warmup(initial)                             # 4: the sampler adapts and freezes; inspect it
    posterior  = fit(adapted)                                # 5: production and what it supports

Each call returns a :class:`~spased.fitting.results.Result` with a ``report()``, saves its outputs in the work
directory and is resumable:

- calling a finished stage with the same inputs reads its saved result;
- calling an unfinished stage (a time limit) continues it;
- changed inputs (data, model, priors, initial values, the configuration sections the stage depends on) start a
  new revision from that stage; earlier outputs move to ``revisions/`` rather than being deleted, and the change is
  named. Execution settings (``ExecutionConfig``) and report choices never start a revision.
- ``rerun=True`` redoes a stage with unchanged inputs (earlier outputs to ``revisions/``);
- ``fit(adapted, n_production=...)`` with more sweeps than a finished fit continues the same frozen chain.

Stages 4-5 belong to a *run* (``run="main"``): ``warmup(initial, start=k, run="second")`` adapts another run from
another start (or the same start with another seed in its configuration) alongside, and
:func:`~spased.fitting.results.compare_runs` compares the fits. The sampler is ``InferenceConfig`` ``sampler.method``
(a :class:`~spased.inference.backends.SamplerBackend`); this interface does not depend on it.
"""

import json
import os
import shutil
import time
import warnings

import numpy as np

from .config import FitConfig, ExecutionConfig
from .results import (ModelResult, IntegratedResult, InitializationResult, OptimizationResult, WarmupResult,
                      FitResult, load_result, run_dir, STAGE_TITLES, N_STAGES, _restart_path,
                      _stage_path, _assess)
from ..utils.fingerprint import fingerprint, observations_fingerprint

__all__ = ["prepare_model", "fit_integrated", "initialize_model", "optimize_model", "warmup", "fit", "load_result"]

# files of the six-stage pipeline before 2026-12-17 (archived with stage 1-3 revisions)
_LEGACY_FILES = ("04_warmup.h5", "05_exploration.h5", "06_sampling.h5", "restart/04_warmup.result.pkl",
                 "restart/05_exploration.result.pkl", "restart/06_sampling.result.pkl", "restart/engine")


# ---------------------------------------------------------------------------
# bookkeeping: budgets, revisions, compatibility
# ---------------------------------------------------------------------------

def _time_record(workdir):
    """``restart/time_used.json`` as ``{"by_stage": {key: seconds}}`` (keys "1".."3", "4:<run>", "5:<run>")."""
    path = os.path.join(workdir, "restart", "time_used.json")
    try:
        with open(path) as f:
            rec = json.load(f)
    except (OSError, ValueError):
        rec = {}
    by = {str(k): float(v) for k, v in (rec.get("by_stage") or {}).items()}
    if not by and float(rec.get("seconds", 0.0)) > 0:
        by["before per-stage records"] = float(rec["seconds"])
    return path, by


def _write_time_record(path, by):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"seconds": float(sum(by.values())), "by_stage": by}, f)


def _stage_key(stage, run=None):
    return str(stage) if stage < 4 else f"{stage}:{run}"


class _Budget:
    """The wall-time allowance of a stage call: ``max_call_minutes`` per call and what remains of
    ``max_total_hours`` over the fit (recorded per stage in ``restart/time_used.json``; the time of archived stages
    leaves the total)."""

    def __init__(self, workdir, execution, stage, run=None):
        self.workdir = workdir
        self.t0 = time.time()
        self.stage, self.run = stage, run
        used = self.used()
        lim = []
        if execution.max_call_minutes is not None:
            lim.append(60.0 * float(execution.max_call_minutes))
        if execution.max_total_hours is not None:
            lim.append(3600.0 * float(execution.max_total_hours) - used)
        self.limit = min(lim) if lim else None
        if self.limit is not None and self.limit <= 0:
            raise RuntimeError(f"the fit's total allowance (max_total_hours={execution.max_total_hours}) is used up "
                               f"({used / 3600:.1f} h); raise it in ExecutionConfig to continue")
        print(f"{self._label()}" + ("" if self.limit is None else
                                    f" · allowance for this call {self.limit / 60:.0f} min"))

    def _label(self):
        return (f"{self.stage}/{N_STAGES} {STAGE_TITLES[self.stage]}"
                + (f" (run {self.run!r})" if self.stage >= 4 else ""))

    def used(self):
        return float(sum(_time_record(self.workdir)[1].values()))

    def remaining(self):
        return None if self.limit is None else max(self.limit - (time.time() - self.t0), 1.0)

    def close(self):
        dt = time.time() - self.t0
        path, by = _time_record(self.workdir)
        k = _stage_key(self.stage, self.run)
        by[k] = by.get(k, 0.0) + dt
        _write_time_record(path, by)
        print(f"{self._label()}: elapsed this call {dt / 60:.1f} min · total {sum(by.values()) / 3600:.2f} h")
        return dt


def _config(config, previous, workdir=None):
    if config is not None:
        if not isinstance(config, FitConfig):
            raise TypeError("config must be a FitConfig (ScienceConfig + InferenceConfig + ExecutionConfig)")
        return config
    if previous is not None:
        return previous.config
    return FitConfig(execution=ExecutionConfig(workdir=workdir or "spased_fit"))


def _revision_dir(workdir):
    base = os.path.join(workdir, "revisions", time.strftime("rev_%Y%m%d_%H%M%S"))
    dest, k = base, 1
    while os.path.exists(dest):
        k += 1
        dest = f"{base}_{k}"
    return dest


def _note(dest, text):
    os.makedirs(dest, exist_ok=True)
    with open(os.path.join(dest, "REVISION.txt"), "a") as f:
        f.write(f"{time.ctime()}: {text}\n")


def _drop_time(workdir, keys, dest):
    path, by = _time_record(workdir)
    gone = {k: by.pop(k) for k in list(by) if keys(k)}
    if gone:
        _write_time_record(path, by)
        _note(dest, "time of the archived stages removed from the fit's total: "
              + ", ".join(f"{k} {v / 60:.1f} min" for k, v in gone.items()))


def _archive(workdir, stages, note=""):
    """Move the outputs of ``stages`` (1-3) to ``revisions/<time>/``, with every run (they depend on stages 1-3)
    and the files of the six-stage pipeline before 2026-12-17."""
    dest = _revision_dir(workdir)
    moved = []
    for st in stages:
        if st >= 4:
            continue
        for p in (_stage_path(workdir, st), _restart_path(workdir, st)):
            if os.path.exists(p):
                os.makedirs(dest, exist_ok=True)
                shutil.move(p, os.path.join(dest, os.path.basename(p)))
                moved.append(os.path.basename(p))
    runs = os.path.join(workdir, "runs")
    if os.path.isdir(runs):
        os.makedirs(dest, exist_ok=True)
        shutil.move(runs, os.path.join(dest, "runs"))
        moved.append("runs/")
    for rel in _LEGACY_FILES:
        p = os.path.join(workdir, rel)
        if os.path.exists(p):
            os.makedirs(os.path.dirname(os.path.join(dest, rel)), exist_ok=True)
            shutil.move(p, os.path.join(dest, rel))
            moved.append(rel)
    if moved:
        _note(dest, f"moved {moved}. {note}")
    archived = {str(s) for s in stages}
    _drop_time(workdir, lambda k: k in archived or k.split(":")[0] in ("4", "5", "6")
               or (k == "before per-stage records" and "1" in archived), dest)
    print(f"[revision] {note} Earlier outputs moved to {os.path.relpath(dest, workdir)}: {', '.join(moved) or 'none'}")
    return dest


def _archive_run(workdir, run, note=""):
    """Move a run (both of its stages) to ``revisions/<time>/runs/<run>``."""
    src = run_dir(workdir, run)
    dest = _revision_dir(workdir)
    if os.path.isdir(src):
        os.makedirs(os.path.join(dest, "runs"), exist_ok=True)
        shutil.move(src, os.path.join(dest, "runs", str(run)))
        _note(dest, f"moved runs/{run}. {note}")
    _drop_time(workdir, lambda k: k in (f"4:{run}", f"5:{run}"), dest)
    print(f"[revision] {note} Run {run!r} moved to {os.path.relpath(dest, workdir)}")
    return dest


def _saved(workdir, stage, run=None):
    try:
        return load_result(workdir, stage, run=run or "main")
    except FileNotFoundError:
        return None


def _parameter_order(result):
    """The free parameters of a saved stage-1 result in ``theta`` order (the fingerprint of the model sorts them)."""
    return list(result._model.layout.free_names)


def _reuse(workdir, stage, inputs, label):
    """The saved result of ``stage`` (1-3) when its inputs match (finished or resumable), else None after
    archiving it and every later stage."""
    old = _saved(workdir, stage)
    if old is None:
        return None
    if old.inputs.get("fingerprint") == inputs["fingerprint"]:
        return old
    a, b = old.inputs.get("parts"), inputs.get("parts")
    if a and b:
        if stage == 1:                            # not among the parts saved before 2026-12-23
            a = {"parameter order": fingerprint(_parameter_order(old)), **a}
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        label = f"{label}: changed {', '.join(diff[:12])}{' ...' if len(diff) > 12 else ''}"
    _archive(workdir, range(stage, 4), note=f"Stage {stage} inputs changed ({label}); a new revision starts here.")
    return None


def _same_emulator(old_inputs, choice, settings_fp):
    """Whether the emulator ``choice`` is the one a saved stage-1 result used (by contents or build settings)."""
    old = old_inputs.get("emulator_content")
    if old is None:
        return False
    if choice == "none":
        return old == "none"
    if old == "none":
        return False
    if choice == "build":
        return old_inputs.get("emulator_build_settings") == settings_fp
    import pickle
    from ..utils.fingerprint import emulator_fingerprint
    try:
        with open(choice, "rb") as f:
            return emulator_fingerprint(pickle.load(f)) == old
    except (OSError, pickle.UnpicklingError, EOFError):
        return False


def _section(cfg, *names):
    out = {}
    for n in names:
        v = cfg.inference.resolved()
        for p in n.split("."):
            v = v[p]
        out[n] = v
    return out


def _stage1_parts(model, observations, choice, cfg):
    """Per-part hashes of stage 1's inputs, so a changed input can be named."""
    from ..utils.fingerprint import _layout_contents, components_fingerprint
    g = model.pixel_grid
    lc = _layout_contents(model.layout)
    parts = {f"parameter {n}": fingerprint(v) for n, v in lc.items() if n not in ("grid", "derived")}
    if "derived" in lc:
        parts["derived fields"] = fingerprint(lc["derived"])
    parts.update({"grid": fingerprint(tuple(model.layout.grid_shape), g.n_y, g.n_x, float(g.pixel_scale),
                                      tuple(getattr(g, "center", (0.0, 0.0)))),
                  "components": components_fingerprint(getattr(model, "components", None)),
                  "spatial priors": fingerprint(getattr(model, "spatial_priors", None)),
                  "wavelength trimming": fingerprint(bool(getattr(model, "trim_wavelengths", True))),
                  "emulator choice": fingerprint(choice),
                  "emulator settings": fingerprint(_section(cfg, "emulator")),
                  "integrated error floor": fingerprint(cfg.science.integrated_error_floor),
                  "parameter order": fingerprint(list(model.layout.free_names))})
    for o in observations:
        parts[f"band {o.filter_name}"] = observations_fingerprint([o])
    return parts


def _model_inputs_fingerprint(model, observations):
    emu = getattr(model, "emulator", None)
    model.emulator = None
    try:
        fm = model.fingerprint()
    finally:
        model.emulator = emu
    return fingerprint(fm, observations_fingerprint(observations))


def _check_previous(previous, cls, what):
    if not isinstance(previous, cls):
        raise TypeError(f"{what} needs the {cls.__name__} of the previous stage")
    if not previous.execution_finished:
        raise RuntimeError(f"the previous stage ({type(previous).__name__}) has not finished: call it again to "
                           "continue it first")


# ---------------------------------------------------------------------------
# stage 1
# ---------------------------------------------------------------------------

def _emulator_compat(model, observations):
    """What a photometry emulator's tables depend on: fixed values, free set and bounds, components, filters."""
    from ..utils.fingerprint import _layout_contents, components_fingerprint
    lay = _layout_contents(model.layout)
    return fingerprint(lay, components_fingerprint(model.components),
                       [(np.asarray(o._filter.wavelength), np.asarray(o._filter.transmission))
                        for o in observations])


def _validate_model_values(model):
    lo, hi = (np.asarray(x, float) for x in model.layout.bounds())
    th = np.asarray(model.theta, float)
    bad = ~np.isfinite(th) | (th < lo) | (th > hi)
    if bad.any():
        labels = model.theta_labels()
        raise ValueError("free parameter init values must be finite and inside their priors: "
                         + ", ".join(labels[i] for i in np.flatnonzero(bad)[:8]))
    for name in model.layout.names:
        if not model.layout.is_free(name):
            v = np.asarray(model.layout.spec(name).init, float)
            if not np.all(np.isfinite(v)):
                raise ValueError(f"fixed parameter {name!r} has non-finite values")


def _preflight(model, cfg):
    """Checks a sampler needs before any GPU time, from the model alone (numpy): the exact reference the tempered
    sampler starts from (refused with the reason when the prior structure has none)."""
    from ..inference.target import scene_reference
    from .prior_draws import _as_prior_set
    sec = cfg.inference.sampler_section()
    out = {"sampler": cfg.inference.method, "free values": int(model.ndim)}
    try:
        _, _, desc = scene_reference(model, _as_prior_set(model.spatial_priors), sec.get("tempered_continuity") or ())
        out["reference"] = desc
        out["reference_ok"] = True
    except (NotImplementedError, ValueError) as err:
        out["reference"] = f"NOT AVAILABLE: {err}"
        out["reference_ok"] = False
    if sec.get("coordinates") == "declared":       # a prior that reaches zero cannot be sampled in its logarithm
        from ..inference.target import scene_log_coordinates
        try:
            log = scene_log_coordinates(model, model.components)
            out["sampled in their logarithm"] = ", ".join(log["names"]) if log else "none"
        except ValueError as err:
            out["reference"], out["reference_ok"] = f"NOT AVAILABLE: {err}", False
    return out


def prepare_model(observations, *, model, emulator, workdir=None, config=None, rerun=False):
    """Stage 1: validate and save the data, the model and the emulator, and check what the sampler will need.

    Parameters
    ----------
    observations : ObservationSet
        The native bands (prepared on the model grid here).
    model : Model
        Spectral components, parameters, grid and spatial priors.
    emulator : "build", "none" or a path
        ``"build"``: tabulate a per-run photometry emulator (``emulator.build``); a path: a saved emulator, checked
        against the model's components, fixed values, bounds and filters; ``"none"``: the full spectral model.
    workdir : str, optional
        Directory of every output (default ``config.execution.workdir``).
    config : FitConfig, optional
    rerun : bool
        Recompute even when the inputs match the saved result (every stage's earlier outputs go to
        ``revisions/``).

    Returns
    -------
    ModelResult
    """
    from ..observation.observation_set import ObservationSet
    from .integrated import integrated_photometry
    if workdir is None:
        if config is None:
            raise ValueError("prepare_model: give workdir= or a config with ExecutionConfig(workdir=...)")
        workdir = config.execution.workdir
    os.makedirs(os.path.join(workdir, "restart"), exist_ok=True)
    previous = _saved(workdir, 1)
    cfg = _config(config, previous, workdir)
    if config is None and previous is not None:
        print(f"[1/{N_STAGES}] settings: the ones saved in {workdir} by the previous run (pass config= to change "
              "them)")
    if os.path.abspath(cfg.execution.workdir) != os.path.abspath(workdir):
        cfg.execution.workdir = workdir
    budget = _Budget(workdir, cfg.execution, 1)
    obs_set = observations if isinstance(observations, ObservationSet) else None
    prepared = observations.prepare(model.pixel_grid) if obs_set is not None else list(observations)
    if model.components is None:
        raise ValueError("prepare_model: the model needs its spectral components (Model(...))")
    _validate_model_values(model)
    choice = emulator if isinstance(emulator, str) and emulator in ("build", "none") \
        else os.path.abspath(str(emulator))
    model_fp = _model_inputs_fingerprint(model, prepared)
    settings_fp = fingerprint(_section(cfg, "emulator"))
    order = list(model.layout.free_names)         # what the entries of every saved theta mean
    without_order = fingerprint(model_fp, choice, _section(cfg, "emulator"), cfg.science.integrated_error_floor)
    inputs = {"fingerprint": fingerprint(without_order, order),
              "emulator_choice": choice,
              "base": fingerprint(model_fp, cfg.science.integrated_error_floor),
              "emulator_build_settings": settings_fp if choice == "build" else None,
              "parts": _stage1_parts(model, prepared, choice, cfg)}
    if rerun:
        _archive(workdir, range(1, 4), note="Rerun of stage 1 requested.")
    elif previous is None or _parameter_order(previous) != order:
        pass                                      # a stored theta would be read with the wrong parameters
    elif previous.inputs.get("fingerprint") == without_order:
        inputs["fingerprint"] = without_order     # saved before 2026-12-23, same order: it and its runs keep their identity
    elif (previous.inputs.get("fingerprint") != inputs["fingerprint"]
          and previous.inputs.get("base") == inputs["base"]
          and _same_emulator(previous.inputs, choice, settings_fp)):
        print(f"[1/{N_STAGES}] the emulator is given differently but is the same (contents / build settings): "
              "the saved stage-1 result is kept")
        inputs["fingerprint"] = previous.inputs["fingerprint"]
    old = _reuse(workdir, 1, inputs, "data, model or emulator choice")
    if old is not None and old.execution_finished:
        model.emulator = old._model.emulator
        old._model, old._observations, old._obs_set = model, prepared, obs_set or old._obs_set
        old.config = cfg
        old.preflight = _preflight(model, cfg)
        if cfg.science.analysis == "image":
            old.check("sampler reference", bool(old.preflight["reference_ok"]), old.preflight["reference"])
        print(f"[1/{N_STAGES}] the saved stage-1 result matches these inputs: loaded (no recomputation)")
        budget.close()
        return old
    t0 = time.time()
    emu_info = {"mode": "none" if choice == "none" else ("build" if choice == "build" else "load")}
    if choice == "none":
        model.emulator = None
    elif choice == "build":
        from ..models.photometry_emulator import build_photometry_emulator
        model.emulator = None
        emu = build_photometry_emulator(model, prepared, model.components, verbose=bool(model.verbose),
                                        **cfg.inference["emulator"]["build"])
        emu.meta = dict(getattr(emu, "meta", None) or {})
        emu.meta["spased_compat"] = _emulator_compat(model, prepared)
        emu.meta["build_settings"] = settings_fp
        path = os.path.join(workdir, "restart", "emulator.pkl")
        import pickle
        with open(path, "wb") as f:
            pickle.dump(emu, f)
        emu_info["path"] = path
        model.emulator = emu
    else:
        import pickle
        with open(choice, "rb") as f:
            emu = pickle.load(f)
        compat = (getattr(emu, "meta", None) or {}).get("spased_compat")
        if compat is not None and compat != _emulator_compat(model, prepared):
            raise ValueError("the saved emulator was built for different components, fixed values, prior bounds or "
                             "filters: rebuild it (emulator='build')")
        if compat is None:
            print(f"[1/{N_STAGES}] note: this emulator predates compatibility records; checked against bands, "
                  "redshift, free parameters and bounds only")
        emu_info["path"] = choice
        inputs["emulator_build_settings"] = (getattr(emu, "meta", None) or {}).get("build_settings")
        model.emulator = emu
    from ..utils.fingerprint import emulator_fingerprint
    inputs["emulator_content"] = emulator_fingerprint(model.emulator)
    if model.emulator is not None:
        from ..models.photometry_emulator import validate_photometry_emulator
        model.prepare_obs(prepared, model.components)
        v = cfg.inference["emulator"]["validation"]
        val = validate_photometry_emulator(model.emulator, model, prepared, model.components,
                                           n_random=int(v["n_random"]), seed=int(cfg.seed) + 1, verbose=False)
        emu_info["validation"] = val
        emu_info["band_names"] = list(model.emulator.band_names)
        emu_info["seconds"] = time.time() - t0
    integ, info = integrated_photometry(prepared, model, cfg.science.integrated_error_floor)
    res = ModelResult(workdir, cfg, obs_set, prepared, model, info, emu_info, preflight=_preflight(model, cfg),
                      inputs=inputs, timing={"seconds": time.time() - t0})
    rnd = (emu_info.get("validation") or {}).get("random")
    failing = []
    if rnd is not None:
        v = cfg.inference["emulator"]["validation"]
        ref, emu_f, sig = (np.asarray(rnd[k], float) for k in ("reference", "emulated", "band_noise"))
        for b, name in enumerate(emu_info["band_names"]):
            meas = ref[:, b] >= sig[b]
            faint = ref[:, b] < 10 * sig[b]
            p_rel = np.percentile(np.abs(emu_f[meas, b] / ref[meas, b] - 1), 95) if meas.any() else 0.0
            p_noise = (np.percentile(np.abs(emu_f[faint, b] - ref[faint, b]) / sig[b], 95) if faint.any() else 0.0)
            if p_rel > v["max_p95_relative"] or p_noise > v["max_p95_noise_scaled"]:
                failing.append(f"{name} (p95 {100 * p_rel:.2g}%, {p_noise:.2g} sigma)")
        res.check("emulator accuracy", not failing, "all bands within the requirement" if not failing else
                  f"failing bands: {', '.join(failing)}")
    else:
        res.check("emulator accuracy", True, "no emulator: the full spectral model is fitted")
    outside = [b["band"] for b in info["bands"] if b["masked_share"] >= 0.999]
    res.check("footprint coverage", not outside, "every band covers the model footprint" if not outside else
              f"bands with no unmasked pixels in the footprint: {outside}")
    if cfg.science.analysis == "image":
        res.check("sampler reference", bool(res.preflight["reference_ok"]), res.preflight["reference"])
    if res.checks_passed:
        res.assessment = _assess("ready to continue", "data, model and emulator validated; the sampler's reference "
                                 "is available.", "fit_integrated(prepared) (or source=None to skip).")
    else:
        bad = [f"{k}: {c['reason']}" for k, c in res.checks.items() if c["status"] == "failed"]
        only_ref = all(k == "sampler reference" for k, c in res.checks.items() if c["status"] == "failed")
        res.assessment = _assess("cannot continue" if not only_ref else "more work needed", "; ".join(bad),
                                 "the sampler cannot start from this prior structure (the integrated fit still "
                                 "can); see the reason above." if only_ref else
                                 "rebuild the emulator with finer settings (InferenceConfig emulator.build), use "
                                 "emulator='none', or fix the data/footprint.")
    res.timing["seconds"] = time.time() - t0
    res.save()
    budget.close()
    return res


# ---------------------------------------------------------------------------
# stage 2
# ---------------------------------------------------------------------------

def fit_integrated(model_result, *, source="fit", config=None, rerun=False, use_emulator=False):
    """Stage 2: the integrated (one-zone) fit, a compatible saved one, or an explicit skip.

    ``source``: ``"fit"`` (nested sampling of the one-zone posterior), a path to a saved ``02_integrated`` result
    of the same data, aperture, model and priors, or None (skip: stage 3 then needs ``method="custom"`` or
    ``"configured"``). ``use_emulator``: fit the one-zone model with the scene's emulator when compatible (default
    False: the full spectral model). ``rerun``: recompute even when the inputs match."""
    _check_previous(model_result, ModelResult, "fit_integrated")
    blocking = {k: c for k, c in model_result.checks.items() if c["status"] == "failed" and k != "sampler reference"}
    if blocking:
        raise RuntimeError("stage 1 did not pass its checks: " + model_result.assessment["reason"])
    cfg = _config(config, model_result)
    workdir = model_result.workdir
    budget = _Budget(workdir, cfg.execution, 2)
    mapping = cfg.science.integrated_prior_mapping
    src = source if source in ("fit", None) else os.path.abspath(str(source))
    inputs = {"fingerprint": fingerprint(model_result.inputs["fingerprint"], _section(cfg, "integrated"), mapping,
                                         cfg.science.integrated_error_floor, cfg.seed, src,
                                         *(("use_emulator",) if use_emulator else ())),
              "model": model_result.inputs["fingerprint"]}
    if rerun:
        _archive(workdir, range(2, 4), note="Rerun of stage 2 requested.")
    old = _reuse(workdir, 2, inputs, "integrated settings, priors or source")
    if old is not None and old.execution_finished:
        old.config = cfg
        old._model_result = model_result
        print(f"[2/{N_STAGES}] the saved stage-2 result matches these inputs: loaded")
        budget.close()
        return old
    if source is None:
        res = IntegratedResult(workdir, cfg, model_result, status="skipped", inputs=inputs, source="skipped")
        res.check("integrated fit", None, "skipped explicitly")
        res.assessment = _assess("ready to continue", "integrated fit skipped explicitly.",
                                 "initialize_model(prepared, method='custom' or 'configured').")
        res.save()
        budget.close()
        return res
    if source != "fit":
        path = src
        wd = os.path.dirname(path) if path.endswith(".h5") else os.path.dirname(os.path.dirname(path))
        other = load_result(wd, 2)
        if other.skipped or other.inputs.get("model") != model_result.inputs["fingerprint"]:
            raise ValueError("the saved integrated result does not match these data, aperture, model, priors and "
                             "parameter order (or was skipped)")
        other.workdir, other._model_result, other.config, other.inputs = (workdir, model_result, cfg, inputs)
        other.source = path
        other.save()
        budget.close()
        return other
    from .integrated import (integrated_photometry, one_zone_model, one_zone_emulator, check_nested_support,
                             run_nested, equal_weight_indices)
    from .results import _total_spectrum
    model = model_result.model
    obs1, info = integrated_photometry(model_result.observations, model, cfg.science.integrated_error_floor)
    model1, approx = one_zone_model(model, model.components, mapping)
    problems = check_nested_support(model1)
    if problems:
        res = IntegratedResult(workdir, cfg, model_result, status="failed", inputs=inputs)
        res.check("nested support", False, "; ".join(problems))
        res.assessment = _assess("cannot continue", "nested sampling is not supported for this one-zone model: "
                                 + "; ".join(problems), "give supported one-zone priors (integrated_prior_mapping) "
                                 "or skip the integrated fit (source=None) and start from custom values.")
        res.save()
        budget.close()
        return res
    if use_emulator:
        emu1, reason = one_zone_emulator(model, model1, obs1)
    else:
        emu1, reason = None, "the full spectral model (use_emulator=False)"
    model1.emulator = emu1
    ic = cfg.inference["integrated"]
    t0 = time.time()
    nested = run_nested(model1, obs1, model.components, nlive=ic["nlive"], dlogz=ic["dlogz"], maxcall=ic["maxcall"],
                        bound=ic["bound"], sample=ic["sample"], seed=cfg.seed, time_budget=budget.remaining(),
                        verbose=bool(model.verbose))
    idx = equal_weight_indices(nested, int(ic["n_report_draws"]), seed=cfg.seed)
    specs, phots = [], []
    for i in idx:
        th = nested["samples"][i]
        wave, spec = _total_spectrum(model1, obs1, model.components, th)
        pred, _ = model1.predict(th, obs1, sps=model.components)
        specs.append(spec)
        phots.append([float(np.asarray(p).ravel()[0]) for p in pred])
    from ..utils.stats import weighted_quantile
    sq = weighted_quantile(np.asarray(specs), [0.16, 0.5, 0.84])
    pq = weighted_quantile(np.asarray(phots), [0.16, 0.5, 0.84])
    f_obs = np.array([b["flux"] for b in info["bands"]])
    s_obs = np.array([b["sigma_floored"] for b in info["bands"]])
    chi2 = float(np.sum(((f_obs - pq[1]) / s_obs) ** 2))
    rd = {"indices": idx, "wave": wave, "spectrum_q": sq, "phot_q": pq, "phot_draws": phots, "chi2_median": chi2}
    status = "finished" if nested["stop"]["met"] else "stopped"
    res = IntegratedResult(workdir, cfg, model_result, nested=nested, model1=model1, observations1=obs1,
                           approximation=approx, forward_model=reason, report_draws=rd, source="fit", status=status,
                           inputs=inputs, timing={"seconds": time.time() - t0})
    res.check("stopping requirement", nested["stop"]["met"],
              f"remaining dlogz {nested['stop']['dlogz_achieved']:.3g} vs {nested['stop']['dlogz_requested']:g} "
              f"({nested['stop']['reason']})")
    n_b = len(f_obs)
    res.check("photometric agreement", None if chi2 <= 4 * n_b else False,
              f"chi^2 of the median photometry {chi2:.1f} over {n_b} bands"
              + ("" if chi2 <= 4 * n_b else ": a conspicuous mismatch; inspect the SED"))
    nxt = ("integrated-only analysis: this one-zone posterior is the result."
           if cfg.science.analysis == "integrated_only" else "initialize_model(prepared, integrated).")
    if status == "finished":
        res.assessment = _assess("ready to continue", "nested sampling met its stopping requirement.", nxt)
    else:
        res.assessment = _assess("more work needed", f"nested sampling stopped at a limit "
                                 f"({nested['stop']['reason']}).", "call fit_integrated again with a larger allowance "
                                 "(it restarts from the beginning with the same seed).")
    res.save()
    budget.close()
    return res


# ---------------------------------------------------------------------------
# stage 3
# ---------------------------------------------------------------------------

def _custom_theta(model, values):
    """A complete start from a dictionary of free values (validated, never clipped or resampled)."""
    lay = model.layout
    if not isinstance(values, dict):
        raise TypeError("init_values: a dict {parameter: value} (or a list of such dicts)")
    unknown = [k for k in values if k not in lay]
    fixed = [k for k in values if k in lay and not lay.is_free(k)]
    if unknown:
        raise ValueError(f"init_values: {unknown} are not model parameters")
    if fixed:
        raise ValueError(f"init_values: {fixed} are fixed or tied; their values cannot be overridden")
    missing = [n for n in lay.free_names if n not in values]
    if missing:
        raise ValueError(f"init_values: missing free parameters {missing} (the initializer does not fill missing "
                         "values)")
    params = {k: np.array(v, float, copy=True) for k, v in model.params.items()}
    for name in lay.free_names:
        spec = lay.spec(name)
        v = np.asarray(values[name], float)
        if spec.spatial:
            if v.shape != tuple(spec.shape):
                raise ValueError(f"init_values[{name!r}]: shape {v.shape}; the model grid needs {tuple(spec.shape)} "
                                 "(no resampling is done)")
        else:
            if v.size != spec.size:
                raise ValueError(f"init_values[{name!r}]: {v.size} values; {name!r} has {spec.size}")
            v = v.reshape(spec.shape)
        if not np.all(np.isfinite(v)):
            raise ValueError(f"init_values[{name!r}]: non-finite values")
        lo, hi = (np.asarray(b, float).reshape(spec.shape) for b in lay.field_bounds(name))
        if np.any((v < lo) | (v > hi)):
            raise ValueError(f"init_values[{name!r}]: values outside the prior [{lo.min():.4g}, {hi.max():.4g}] "
                             f"(in {spec.units or 'its units'})")
        params[name] = v
    return np.asarray(lay.pack(params), float)


def _apply_init_map(model, theta, custom_init_map):
    """``theta`` with the entries of ``custom_init_map`` replaced, validated like ``init_values``."""
    lay = model.layout
    params = {k: np.array(v, float, copy=True) for k, v in lay.unpack(np.asarray(theta, float), xp=np).items()}
    for name, val in custom_init_map.items():
        spec = lay.spec(name)
        v = np.asarray(val, float)
        if spec.spatial and v.size == 1:
            v = np.full(spec.shape, float(v.ravel()[0]))
        elif spec.spatial and v.shape != tuple(spec.shape):
            raise ValueError(f"custom_init_map[{name!r}]: shape {v.shape}; the model grid needs {tuple(spec.shape)} "
                             "or one value (no resampling is done)")
        elif not spec.spatial:
            if v.size != spec.size:
                raise ValueError(f"custom_init_map[{name!r}]: {v.size} values; {name!r} has {spec.size}")
            v = v.reshape(spec.shape)
        if not np.all(np.isfinite(v)):
            raise ValueError(f"custom_init_map[{name!r}]: non-finite values")
        lo, hi = (np.asarray(b, float).reshape(spec.shape) for b in lay.field_bounds(name))
        if np.any((v < lo) | (v > hi)):
            raise ValueError(f"custom_init_map[{name!r}]: values outside the prior [{lo.min():.4g}, {hi.max():.4g}] "
                             f"(in {spec.units or 'its units'})")
        params[name] = v
    return np.asarray(lay.pack(params), float)


def _configured_values(model, method, integrated_result, custom_init_map):
    """``{name: init value}`` of the free parameters that start at their configured ``init``: all of them for
    ``method="configured"``, those without a one-zone value (a parametric source's centre or shape) for a start
    lifted from the integrated fit, none for custom values. Parameters in ``custom_init_map`` are left out."""
    lay = model.layout
    names = [n for n in lay.free_names if n not in (custom_init_map or ())]
    if method == "custom":
        names = []
    elif method != "configured":
        lay1 = integrated_result.model1.layout
        lifted = {*lay1.names, *lay1.derived_names, *(s.luminosity for s in lay.derived)}
        names = [n for n in names if n not in lifted]
    init = np.asarray(model.initial_theta, float)
    return {n: init[model.theta_index[n]] for n in names}


def initialize_model(model_result, integrated_result=None, *, method="dynesty_best_fit", init_values=None,
                     custom_init_map=None, refine="all", refine_fields=None, config=None, rerun=False):
    """Stage 3: the starting state(s) of the sampler, with their provenance.

    Methods
    -------
    ``"dynesty_best_fit"`` (default)
        The saved integrated sample with the highest finite likelihood, lifted to the grid (shared values and
        uniform non-amplitude fields; amplitudes total / n_pix; a parametric source's total from the one-zone field,
        its centre at the configured value).
    ``"dynesty_dispersed"``
        Deprecated (2026-12-22): ``initialization.n_seeds`` draws of the integrated fit, each lifted and refined. Their
        spread is that of the total light, not of the maps, and the sampler takes one start.
    ``"custom"``
        ``init_values``: a complete dict of free values (spatial ones as ``(n_y, n_x[, N])`` arrays), or a list.
    ``"configured"``
        The model's ``init`` values.

    ``custom_init_map``: free parameters whose values replace those of every start before refinement (spatial ones
    as arrays or one value), e.g. ``{"log_lagn_5500": agn_map}``.

    ``refine``: ``"all"`` (default): ``"amplitudes"``, then every free parameter optimized together
    (``initialization.optimize_maxiter`` / ``optimize_tol``); ``"amplitudes"``: every start's free spatial amplitude
    maps and parametric sources' parameters are fitted to the images with all priors, everything else held
    (``refine_fields`` narrows it, e.g. ``["logmass"]``); ``"joint"``: the same plus every free shared (galaxy-wide)
    parameter; ``False``: supplied values kept exactly.

    Every start is validated (shapes, finite values, prior support). The original and adjusted states are saved;
    ``InitializationResult.starts`` holds them all (ordered by log posterior), ``best_start`` the highest.
    """
    from .integrated import lift, select_best_fit, select_representatives, fit_amplitudes
    _check_previous(model_result, ModelResult, "initialize_model")
    cfg = _config(config, integrated_result if integrated_result is not None else model_result)
    if cfg.science.analysis == "integrated_only":
        raise RuntimeError("analysis='integrated_only': the fit ends with the integrated result")
    methods = ("dynesty_best_fit", "dynesty_dispersed", "custom", "configured")
    if method not in methods:
        raise ValueError(f"method must be one of {methods}")
    if refine not in ("all", "amplitudes", "joint", False):
        raise ValueError("refine: 'all', 'amplitudes', 'joint' or False")
    if method == "dynesty_dispersed":
        warnings.warn("initialize_model: method='dynesty_dispersed' is deprecated and will be removed; use the default "
                      "'dynesty_best_fit', or method='custom' with several init_values", FutureWarning, stacklevel=2)
    if method.startswith("dynesty"):
        if integrated_result is None or integrated_result.skipped:
            raise ValueError(f"method={method!r} needs a fitted or loaded integrated result")
        _check_previous(integrated_result, IntegratedResult, "initialize_model")
    if method == "custom" and init_values is None:
        raise ValueError("method='custom' needs init_values")
    if custom_init_map is not None:
        if method == "custom":
            raise ValueError("custom_init_map: with method='custom', put the values in init_values")
        if not isinstance(custom_init_map, dict) or not custom_init_map:
            raise TypeError("custom_init_map: a non-empty dict {free parameter: value or map}")
        lay_ = model_result.model.layout
        bad = [k for k in custom_init_map if k not in lay_ or not lay_.is_free(k)]
        if bad:
            raise ValueError(f"custom_init_map: {bad} are not free model parameters")
    workdir = model_result.workdir
    budget = _Budget(workdir, cfg.execution, 3)
    model = model_result.model
    ic = cfg.inference["initialization"]
    do_refine = refine is not False
    vals = init_values if init_values is None or isinstance(init_values, list) else [init_values]
    extra = []                                    # only when used: earlier stage-3 results keep their fingerprint
    if custom_init_map is not None:
        extra.append({k: np.asarray(v, float) for k, v in sorted(custom_init_map.items())})
    if refine_fields is not None:
        extra.append(("refine_fields", sorted(refine_fields)))
    if refine in ("joint", "all"):
        extra.append(("refine", refine))
    without_init = fingerprint(
        model_result.inputs["fingerprint"],
        None if integrated_result is None else integrated_result.inputs["fingerprint"],
        method, vals, do_refine, _section(cfg, "initialization"), cfg.seed, *extra)
    configured = _configured_values(model, method, integrated_result, custom_init_map)
    inputs = {"fingerprint": fingerprint(without_init, configured) if configured else without_init}
    if rerun:
        _archive(workdir, range(3, 4), note="Rerun of stage 3 requested.")
    elif configured:                              # a result saved before 2026-12-23 keeps its identity if it started there
        previous = _saved(workdir, 3)
        if previous is not None and previous.inputs.get("fingerprint") == without_init and all(
                np.allclose(previous.original[:, model.theta_index[n]], v, rtol=1e-6, atol=1e-9)
                for n, v in configured.items()):
            inputs["fingerprint"] = without_init
    old = _reuse(workdir, 3, inputs, "method, starting values or refinement")
    if old is not None and old.execution_finished:
        old.config, old._model_result = cfg, model_result
        print(f"[3/{N_STAGES}] the saved stage-3 result matches these inputs: loaded")
        budget.close()
        return old
    selection = {"method": method, "refine": refine if refine else "none"}
    if method == "dynesty_best_fit":
        k = select_best_fit(integrated_result.nested)
        ids = [k]
        selection.update(sample_ids=ids, criterion="highest finite log-likelihood of the saved nested samples",
                         log_likelihood=[float(integrated_result.nested["logl"][k])])
    elif method == "dynesty_dispersed":
        ids = select_representatives(integrated_result.nested, int(ic["n_seeds"]), seed=cfg.seed).tolist()
        selection.update(sample_ids=ids, requested=int(ic["n_seeds"]), actual=len(ids),
                         criterion="k-means representatives of the weighted integrated posterior (not distinct "
                                   "solutions, not weights)")
        integrated_result._cache["selected_seed_rows"] = ids
    if method.startswith("dynesty"):
        originals = [lift(model, integrated_result.model1, integrated_result.nested["samples"][k], model.components,
                          skip=tuple(custom_init_map or ())) for k in ids]
    elif method == "custom":
        originals = [_custom_theta(model, v) for v in vals]
        selection.update(n_supplied=len(vals))
    else:
        th = np.array(model.initial_theta, float)
        _validate_model_values(model)
        originals = [th]
    for th in originals:                          # lift() keeps the model's current values, which an earlier call has moved
        for n, v in configured.items():
            th[model.theta_index[n]] = v
    if custom_init_map is not None:
        originals = [_apply_init_map(model, th, custom_init_map) for th in originals]
        selection.update(custom_init_map=sorted(custom_init_map))
    originals = np.asarray(originals)
    t0 = time.time()
    if do_refine:
        adjusted, lnps, outcomes = fit_amplitudes(
            model, model_result.observations, model.components, originals, spatial_priors=model.spatial_priors,
            maxiter=int(ic["lift_maxiter"]), tol=float(ic["lift_tol"]), margin=float(ic["bound_margin"]),
            progress=bool(model.verbose), fields=refine_fields, shared=(refine == "joint"))
        lnp0 = np.array([o["lnp_before"] for o in outcomes])
        if refine == "all":
            adjusted, lnps = _optimize_starts(model, model_result.observations, adjusted, outcomes, ic)
    else:
        from .integrated import nudge_inside
        lo, hi = (np.asarray(x, float) for x in model.layout.bounds())
        adjusted, outcomes = [], []
        for th in originals:
            a, moved = nudge_inside(th, lo, hi, float(ic["bound_margin"]))
            adjusted.append(a)
            outcomes.append({"fields": [], "moved_inside": moved.tolist(), "success": True,
                             "message": "refinement disabled", "nit": 0, "nfev": 0, "capped": False, "seconds": 0.0})
        adjusted = np.asarray(adjusted)
        lp, _, _ = model.build_log_posterior_fn(model_result.observations, model.components,
                                                spatial_priors=model.spatial_priors)
        import jax
        import jax.numpy as jnp
        from ..utils.jax_dtype import float_dtype
        f = jax.jit(lp.physical)
        off = float(lp.physical.lnp_offset)
        lnps = np.array([float(f(jnp.asarray(a, float_dtype()))) + off for a in adjusted])
        lnp0 = lnps.copy()
        for o, l in zip(outcomes, lnps):
            o.update(lnp_before=float(l), lnp_after=float(l))
    order = np.argsort(lnps)                       # by log posterior, highest last
    res = InitializationResult(workdir, cfg, model_result, method, originals[order], adjusted[order],
                               [outcomes[i] for i in order], selection, do_refine, lnp_before=lnp0[order],
                               lnp_after=np.asarray(lnps)[order], inputs=inputs,
                               timing={"seconds": time.time() - t0})
    model.set_parameters(res.best_start)
    failed = [k for k, o in enumerate(res.outcomes) if do_refine and (not o["success"] or o["capped"])]
    res.check("refinement", not failed if do_refine else None,
              ("every start converged" if not failed else f"start(s) {failed} did not converge or hit the iteration "
               "limit") if do_refine else "disabled (supplied values kept)")
    if failed:
        res.assessment = _assess("more work needed", f"refinement of start(s) {failed} did not converge (usable "
                                 "output saved).", "inspect initial.report(); raise initialization.lift_maxiter or "
                                 "continue with warmup(initial) if the maps look reasonable.")
    else:
        res.assessment = _assess("ready to continue", f"{len(res.adjusted)} validated start(s).", "warmup(initial).")
    res.save()
    budget.close()
    return res


def _optimize_starts(model, observations, thetas, outcomes, ic):
    """Every free parameter of each start optimized with all priors, after the amplitude fit that ``outcomes`` record
    (updated in place). A start keeps its amplitude fit if this does not improve it. Returns ``(thetas, lnps)``."""
    import jax
    import jax.numpy as jnp
    from .integrated import nudge_inside
    from .jax_sampling import run_jax_optimize
    from ..utils.jax_dtype import float_dtype
    lp, _, _ = model.build_log_posterior_fn(observations, model.components, spatial_priors=model.spatial_priors)
    f, offset = jax.jit(lp.physical), float(lp.physical.lnp_offset)
    lo, hi = (np.asarray(x, float) for x in model.layout.bounds())
    maxiter, thetas = int(ic["optimize_maxiter"]), np.array(thetas, float)
    for k, rec in enumerate(outcomes):
        t0 = time.time()
        model.set_parameters(thetas[k])
        out, _ = run_jax_optimize(observations, model, model.components, spatial_priors=model.spatial_priors,
                                  maxiter=maxiter, tol=float(ic["optimize_tol"]), verbose=False)
        th, moved = nudge_inside(np.clip(out["theta_map"], lo, hi), lo, hi, float(ic["bound_margin"]))
        lnp = float(f(jnp.asarray(th, float_dtype()))) + offset
        better = lnp > rec["lnp_after"]
        if better:
            thetas[k] = th
            # scipy's own verdict: float32 gradients do not reach the optimizer's absolute gradient test
            rec.update(lnp_after=lnp, moved_inside=moved.tolist(), success=bool(out["scipy_success"]),
                       capped=int(out["scipy_result"].nit) >= maxiter)
        rec.update(fields=sorted(model.layout.free_names), nit=rec["nit"] + int(out["n_iter"]),
                   nfev=rec["nfev"] + int(out["n_fev"]), seconds=rec["seconds"] + time.time() - t0,
                   message=f"amplitudes: {rec['message']}; all parameters: {out['message']}"
                           + ("" if better else " (no improvement: the amplitude fit is kept)"))
    return thetas, np.array([rec["lnp_after"] for rec in outcomes])


def optimize_model(initialization_result, *, config=None, jacobian=False):
    """Optional full-model optimization from the initialization's best start (all free parameters, priors
    included): a point estimate (:class:`OptimizationResult`), never posterior samples."""
    from .jax_sampling import run_jax_optimize
    _check_previous(initialization_result, InitializationResult, "optimize_model")
    cfg = _config(config, initialization_result)
    mr = initialization_result.model_result
    model = mr.model
    model.set_parameters(initialization_result.best_start)
    ic = cfg.inference["initialization"]
    out = run_jax_optimize(mr.observations, model, model.components, spatial_priors=model.spatial_priors,
                           maxiter=int(ic["optimize_maxiter"]), tol=float(ic["optimize_tol"]), jacobian=jacobian,
                           verbose=model.verbose)
    model.set_parameters(initialization_result.best_start)
    res = OptimizationResult(mr.workdir, cfg, mr, out["theta_map"],
                             "sampler-coordinate density" if jacobian else "log posterior",
                             f"success={out['success']} ({out.get('n_iter')} iterations)",
                             float(out["log_posterior"]))
    res.save()
    return res


# ---------------------------------------------------------------------------
# stages 4-5: the sampler
# ---------------------------------------------------------------------------

def _recorded_quantities(model, names, cfg):
    """The Quantity objects of ``names`` (a run's recorded quantities): from the configured report quantities
    when they are there (custom Quantity objects), else resolved by name."""
    from .quantities import resolve_quantities
    configured = {q.name: q for q in resolve_quantities(model, cfg.science.report_quantities, verbose=False)}
    out = []
    for n in names:
        if n in configured:
            out.append(configured[n])
            continue
        try:
            out.extend(resolve_quantities(model, [n], verbose=False))
        except ValueError:
            raise ValueError(f"this run records the quantity {n!r}; give it in ScienceConfig.report_quantities "
                             "(a custom Quantity cannot be rebuilt from its name)") from None
    return out


def _sampler(cfg, execution=None):
    from ..inference.backends import get_backend
    b = get_backend(cfg.inference.method)
    sec = cfg.inference.sampler_section()
    return b, sec, b.settings(sec, execution or cfg.execution, cfg.seed)


def _reuse_run(workdir, stage, run, inputs, label):
    old = _saved(workdir, stage, run)
    if old is None:
        return None
    if old.inputs.get("fingerprint") == inputs["fingerprint"]:
        return old
    a, b = old.inputs.get("parts"), inputs.get("parts")
    if a and b:
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        label = f"{label}: changed {', '.join(diff)}"
    _archive_run(workdir, run, note=f"Run {run!r} inputs changed ({label}); the run starts again.")
    return None


def _target(backend, sec, init_result, quantities, model):
    """The run's target: centred on the initialization's best start (its identity), recording ``quantities``."""
    mr = init_result.model_result
    obs = mr.observation_set if mr.observation_set is not None else mr.observations
    return backend.target(model, obs, init_result.best_start, quantities, sec, verbose=model.verbose)


def warmup(initialization_result, *, start="best", run="main", config=None, rerun=False):
    """Stage 4: adapt the sampler from one start until its settings are frozen, so the adaptation can be inspected
    before production (``adapted.report()``).

    ``start``: "best" (the initialization's highest-posterior start) or an index into ``initial.starts``.
    ``run``: the run's name; several runs (other starts, or another seed in ``InferenceConfig``) live side by side
    in ``workdir/runs/<run>``. The sampler and its settings are ``InferenceConfig`` ``sampler``; the quantities the
    run records per sweep are ``ScienceConfig.report_quantities`` (fixed for the run from here). Resumable: a
    stopped warmup continues when called again. ``rerun=True`` starts the run again (the old one goes to
    ``revisions/``)."""
    from .quantities import resolve_quantities
    _check_previous(initialization_result, InitializationResult, "warmup")
    cfg = _config(config, initialization_result)
    if cfg.science.analysis == "integrated_only":
        raise RuntimeError("analysis='integrated_only': the fit ends with the integrated result")
    workdir = initialization_result.workdir
    mr = initialization_result.model_result
    model = mr.model
    backend, sec, settings = _sampler(cfg)
    theta0, k = initialization_result.start(start)
    begun = None if rerun or cfg.science.report_quantities else _saved(workdir, 4, run)
    if begun is not None:                         # default quantities: those this run began with
        qs = _recorded_quantities(model, begun.quantity_names, cfg)
    else:
        qs = [q for q in resolve_quantities(model, cfg.science.report_quantities, verbose=False) if q.recorded(model)]
    qnames = [q.name for q in qs]
    target_sec = {key: sec.get(key) for key in getattr(backend, "TARGET_KEYS", ())}
    ident = backend.identity(settings)
    parts = {"initialization": initialization_result.inputs["fingerprint"],
             "sampler": fingerprint(backend.name, ident), "target settings": fingerprint(target_sec),
             "start": str(k), "recorded quantities": ",".join(qnames)}
    inputs = {"fingerprint": fingerprint(*[parts[p] for p in sorted(parts)]), "parts": parts,
              "identity": {"method": backend.name, **{kk: v for kk, v in ident.items()}}}
    budget = _Budget(workdir, cfg.execution, 4, run)
    if rerun:
        _archive_run(workdir, run, note=f"Rerun of run {run!r} requested.")
    old = _reuse_run(workdir, 4, run, inputs, "start, sampler or recorded quantities")
    if old is not None and old.execution_finished:
        old.config, old._model_result = cfg, mr
        print(f"[4/{N_STAGES}] run {run!r}: the saved warmup matches these inputs: loaded")
        budget.close()
        return old
    rd = run_dir(workdir, run)
    target = _target(backend, sec, initialization_result, qs, model)
    out = backend.warmup(target, settings, theta0, rd, time_budget=budget.remaining(), verbose=model.verbose)
    st = out["state"]
    frozen = out["status"] == "frozen"
    if frozen:
        backend.mark_frozen(rd)
    summary = backend.warmup_summary(st)
    cost = {}
    rounds = summary.get("rounds", [])
    if frozen and rounds and rounds[-1].get("sweeps"):
        per = 60.0 * rounds[-1]["minutes"] / rounds[-1]["sweeps"]
        cost = {"seconds per sweep (last round, measured)": per}
        n_prod = backend.production_cost(settings, int(summary.get("N") or 0))
        if n_prod:
            cost[f"projected production [h] for {backend.length(settings)} sweeps at that cost"] = per * n_prod / 3600.0
    res = WarmupResult(workdir, cfg, mr, run, backend.name, k, theta0, qnames, summary,
                       np.asarray(st["theta"][-1], float), cost, status="finished" if frozen else "stopped",
                       inputs=inputs, timing={"seconds": time.time() - budget.t0})
    last = [r for r in rounds if not r.get("pilot_only")]
    if frozen:
        res.check("adaptation", True, f"ladder, metrics and step distributions frozen ({summary.get('N')} rungs)")
        if last:
            r = last[-1]
            res.check("numerical reliability", None,
                      f"last full round: energy divergences {r.get('energy_divergence') or 0:.2%}, cap rejections "
                      f"{r.get('cap_rejection') or 0:.2%} of transitions (no threshold: read them with the traces)")
        res.assessment = _assess("ready to continue", f"warmup frozen: {summary.get('N')} rungs"
                                 + (f", Lambda {summary['Lambda']:.2f}" if summary.get("Lambda") is not None else "")
                                 + ".", "adapted.report() to inspect the adaptation; then fit(adapted).")
    else:
        res.check("adaptation", None, f"stopped ({out['status']})")
        res.assessment = _assess("more work needed", f"warmup stopped ({out['status']}); saved and resumable.",
                                 "call warmup(initial) again with the same run.")
    res.save()
    budget.close()
    return res


def _posterior_emulator_check(model_result, thetas, cfg):
    """The emulator against the full model on posterior states drawn from the kept ones."""
    from ..models.photometry_emulator import validate_photometry_emulator
    model = model_result.model
    emu = getattr(model, "emulator", None)
    if emu is None or len(thetas) == 0:
        return None
    v = cfg.inference["emulator"]["validation"]
    rng = np.random.default_rng(int(cfg.seed) + 7)
    k = min(int(v["n_posterior_states"]), len(thetas))
    idx = rng.choice(len(thetas), k, replace=False)
    val = validate_photometry_emulator(emu, model, model_result.observations, model.components,
                                       thetas=np.asarray(thetas)[idx], n_random=0, verbose=False)
    rows = val["thetas"]
    max_ds = np.max(np.stack([r["max_dsigma"] for r in rows]), axis=0)
    dl = np.array([r["dlnL"] for r in rows])
    return {"n_states": int(k), "max_dsigma": max_ds, "dlnL": dl, "max_abs_dlnL": float(np.max(np.abs(dl))),
            "passed": bool(np.max(np.abs(dl)) <= float(v["max_posterior_dlnL"])),
            "definition": "per band: max over states of max |image(emu) - image(full)| / sigma; dlnL = "
                          "ln L(emulator) - ln L(full) on the good pixels"}


def fit(warmup_result, *, n_production=None, config=None, rerun=False):
    """Stage 5: production with the frozen sampler, and what it supports quantity by quantity.

    ``n_production``: production sweeps (default ``sampler.<method>.n_production``, else the sampler's default).
    Calling again with more sweeps than a finished fit continues the same chain (the frozen production is
    extendable; nothing is repeated). The sampler's method settings must be those of the warmup (a change needs a
    new warmup); execution settings may change. ``rerun=True`` restarts production from the freeze (the earlier
    production goes to ``revisions/``).

    Returns a :class:`FitResult`: ``report()`` starts with the overall status and the per-quantity table (median,
    16-84%, effective sample size, resolved or not); ``samples()``, ``export()``, the plots."""
    from .quantities import resolve_quantities
    from .assessment import quantity_assessment, unresolved
    _check_previous(warmup_result, WarmupResult, "fit")
    cfg = _config(config, warmup_result)
    workdir, run = warmup_result.workdir, warmup_result.run
    mr = warmup_result.model_result
    model = mr.model
    backend, sec, settings = _sampler(cfg)
    if backend.name != warmup_result.method or {"method": backend.name, **backend.identity(settings)} != \
            warmup_result.inputs.get("identity"):
        raise ValueError("fit: the sampler or its method settings differ from the warmup's (a change needs a new "
                         "warmup: warmup(initial, rerun=True) or another run=); execution settings may change")
    saved = _saved(workdir, 5, run)
    done = int((saved.production or {}).get("sweeps", 0)) if saved is not None else 0
    want = n_production if n_production is not None else sec.get("n_production")
    settings = backend.with_length(settings, want, at_least=done if not rerun else 0)
    n_req = backend.length(settings)
    inputs = {"fingerprint": fingerprint(warmup_result.inputs["fingerprint"], "fit")}
    budget = _Budget(workdir, cfg.execution, 5, run)
    rd = run_dir(workdir, run)
    if rerun:
        dest = _revision_dir(workdir)
        backend.archive_production(rd, os.path.join(dest, "runs", str(run)))
        for p in (_stage_path(workdir, 5, run=run), _restart_path(workdir, 5, run)):
            if os.path.exists(p):
                os.makedirs(os.path.join(dest, "runs", str(run)), exist_ok=True)
                shutil.move(p, os.path.join(dest, "runs", str(run), os.path.basename(p)))
        _note(dest, f"production of run {run!r} archived; it restarts from the freeze")
        _drop_time(workdir, lambda key: key == f"5:{run}", dest)
        saved = None
    elif saved is not None and saved.inputs.get("fingerprint") == inputs["fingerprint"] and \
            saved.execution_finished and done >= n_req:
        saved.config, saved._model_result = cfg, mr
        print(f"[5/{N_STAGES}] run {run!r}: the saved fit has {done} production sweeps (requested {n_req}): loaded")
        budget.close()
        return saved
    qs = _recorded_quantities(model, warmup_result.quantity_names, cfg)
    target = _target(backend, sec, _init_of(warmup_result), qs, model)
    out = backend.sample(target, settings, warmup_result.start, rd, time_budget=budget.remaining(),
                         verbose=model.verbose)
    st = out["state"]
    finished = out["status"] == "done"
    ss = backend.sample_set(st)
    report_qs = qs + [q for q in resolve_quantities(model, cfg.science.report_quantities, verbose=False)
                      if q.name not in {x.name for x in qs}]
    rows = quantity_assessment(ss, report_qs, model) if ss is not None else []
    diag = backend.diagnostics(st) if ss is not None else {}
    emu_check = _posterior_emulator_check(mr, ss.theta, cfg) if (finished and ss is not None) else None
    production = {"sweeps": 0 if ss is None else ss.n_sweeps, "requested": n_req,
                  "temperatures": diag.get("temperatures"), "hours": float(out.get("seconds", st["seconds"])) / 3600.0,
                  "status": out["status"]}
    if diag.get("chains"):
        production.update(chains=diag["chains"]["n_chains"], exploration_sweeps=diag["production_sweeps"])
    res = FitResult(workdir, cfg, mr, run, backend.name, warmup_result.quantity_names, rows, diag, emu_check,
                    production, status="finished" if finished else "stopped", inputs=inputs,
                    timing={"seconds": time.time() - budget.t0}, sample_digest=None if ss is None else ss.digest())
    bad = unresolved(rows)
    if not finished:
        res.check("production", None, f"stopped ({out['status']})")
        res.assessment = _assess("more work needed", f"production stopped ({out['status']}) after "
                                 f"{production['sweeps']} of {n_req} sweeps; saved and resumable.",
                                 "call fit(adapted) again (it continues).")
    else:
        res.check("production", True, f"{production['sweeps']} sweeps with the frozen settings")
        res.check("correlation times", not bad, "every reported quantity resolved" if not bad else
                  f"unresolved: {', '.join(bad)} (their effective sample sizes are upper bounds)")
        if emu_check is not None:
            res.check("posterior emulator check", emu_check["passed"],
                      f"max |d ln L| {emu_check['max_abs_dlnL']:.3g} nats on {emu_check['n_states']} posterior states")
        if res.checks_passed:
            res.assessment = _assess("ready to continue", "posterior samples; every reported quantity's correlation "
                                     "time is resolved.", "posterior.report(); posterior.export().")
        else:
            why = "; ".join(f"{n}: {c['reason']}" for n, c in res.checks.items() if c["status"] == "failed")
            res.assessment = _assess("more work needed", why,
                                     f"extend production (fit(adapted, n_production={2 * n_req})), or adapt another "
                                     "run from another start (warmup(initial, start=k, run='second')) and "
                                     "compare_runs; quantities marked resolved can already be read.")
    res.save()
    budget.close()
    return res


def _init_of(warmup_result):
    """The initialization result a warmup was made from (reloaded from the work directory)."""
    init = warmup_result._cache.get("initialization")
    if init is None:
        init = load_result(warmup_result.workdir, 3)
        init._model_result = warmup_result.model_result
        warmup_result._cache["initialization"] = init
    return init
