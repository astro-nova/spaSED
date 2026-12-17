"""
FROZEN COPY (2026-12-17) of the old six-stage pipeline (stages 4-6: warmup / explore / sample on the
regional replica-exchange engine), kept so its tests and stored workdirs stay usable. Not maintained; the
workflow is spased.fitting (prepare_model, fit_integrated, initialize_model, warmup, fit).

stages.py -- the six public stage calls of the fitting pipeline.

::

    prepared   = prepare_model(obs, model=model, workdir=..., emulator="build", config=config)
    integrated = fit_integrated(prepared, source="fit")      # path to load, None to skip
    initial    = initialize_model(prepared, integrated)       # best fit + amplitude refinement
    adapted    = warmup(initial)
    discovery  = explore(adapted)
    fit        = sample(discovery)

Each call returns a :class:`~spased.dev.regional.results.Result` with a
``report()``, saves its outputs in the work directory (``01_model.h5`` ...
``06_sampling.h5`` plus ``restart/``), and is resumable:

- calling a finished stage with the same inputs reads its saved result;
- calling an unfinished stage (a time or disk limit) continues it;
- changed inputs (data, model, priors, initial values, configuration
  sections the stage depends on) start a new revision from that stage;
  earlier outputs are moved to ``revisions/`` rather than deleted, and the
  change is reported. Changed discovery rules re-run only the discovery
  analysis of stage 5 on the stored exploration runs; changed probability
  rules re-run stage 6. Changed plotting selections only re-render.
- ``rerun=True`` redoes a stage with unchanged inputs from the previous
  stage's saved output; its outputs and those of every later stage go to
  ``revisions/`` as above. Stage 4 starts a new engine; stage 5 restarts from
  the frozen end of warmup; stage 6 from the engine state and exploration
  ladder recorded at the end of stage 5.

``config=None`` inherits the configuration saved with the previous stage.
The numerical method underneath is the global replica-exchange sampler
(:mod:`spased.dev.regional.engine`); this interface does not change it.
"""

import json
import os
import shutil
import time

import numpy as np

from .config import PipelineConfig, BasicConfig
from .results import (ModelResult, IntegratedResult, InitializationResult, OptimizationResult,
                      WarmupResult, ExplorationResult, FitResult, load_result, STAGE_FILES,
                      STAGE_TITLES, _restart_path, _stage_path, _assess)
from ...utils.fingerprint import fingerprint, observations_fingerprint

__all__ = ["prepare_model", "fit_integrated", "initialize_model", "warmup", "explore", "sample",
           "optimize_model", "load_result"]


# ---------------------------------------------------------------------------
# bookkeeping: budgets, revisions, compatibility
# ---------------------------------------------------------------------------

def _time_record(workdir):
    """``restart/time_used.json`` as ``{"by_stage": {stage: seconds}}`` (2026-11-23). An older file with only a
    total keeps it as ``"before per-stage records"`` until stage 1 is archived."""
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


class _Budget:
    """The wall-time allowance of a stage call: ``max_call_minutes`` per call
    and what remains of ``max_total_hours`` over the run (recorded per stage in
    ``restart/time_used.json``; the time of stages archived by a revision is
    removed from the total, so it counts the work behind the current results)."""

    def __init__(self, workdir, basic, stage):
        self.path = os.path.join(workdir, "restart", "time_used.json")
        self.t0 = time.time()
        self.stage = stage
        used = self.used()
        lim = []
        if basic.max_call_minutes is not None:
            lim.append(60.0 * float(basic.max_call_minutes))
        if basic.max_total_hours is not None:
            lim.append(3600.0 * float(basic.max_total_hours) - used)
        self.limit = min(lim) if lim else None
        if self.limit is not None and self.limit <= 0:
            raise RuntimeError(f"the run's total allowance (max_total_hours="
                               f"{basic.max_total_hours}) is used up ({used / 3600:.1f} h); raise "
                               "it in BasicConfig to continue")
        title = STAGE_TITLES[stage]
        print(f"{stage}/6 {title}" + ("" if self.limit is None else
                                      f" · allowance for this call {self.limit / 60:.0f} min"))

    def used(self):
        return float(sum(_time_record(os.path.dirname(os.path.dirname(self.path)))[1].values()))

    def remaining(self):
        return None if self.limit is None else max(self.limit - (time.time() - self.t0), 1.0)

    def close(self):
        dt = time.time() - self.t0
        path, by = _time_record(os.path.dirname(os.path.dirname(self.path)))
        by[str(self.stage)] = by.get(str(self.stage), 0.0) + dt
        _write_time_record(path, by)
        total = float(sum(by.values()))
        print(f"{self.stage}/6 {STAGE_TITLES[self.stage]}: elapsed this call {dt / 60:.1f} min · "
              f"total {total / 3600:.2f} h")
        return dt


def _config(config, previous, workdir=None):
    if config is not None:
        if not isinstance(config, PipelineConfig):
            raise TypeError("config must be a PipelineConfig (BasicConfig + SamplingConfig)")
        return config
    if previous is not None:
        return previous.config
    return PipelineConfig(BasicConfig(workdir=workdir or "spased_fit"))


def _archive(workdir, stages, copy=False, note=""):
    """Move (or copy) the outputs of ``stages`` to ``revisions/<time>/``."""
    base = os.path.join(workdir, "revisions", time.strftime("rev_%Y%m%d_%H%M%S"))
    dest, k = base, 1
    while os.path.exists(dest):              # two revisions within one second
        k += 1
        dest = f"{base}_{k}"
    moved = []
    for st in stages:
        for p in (_stage_path(workdir, st), _restart_path(workdir, st)):
            if os.path.exists(p):
                os.makedirs(dest, exist_ok=True)
                target = os.path.join(dest, os.path.basename(p))
                (shutil.copy2 if copy else shutil.move)(p, target)
                moved.append(os.path.basename(p))
    if any(s >= 4 for s in stages) and not copy:
        eng = os.path.join(workdir, "restart", "engine")
        if os.path.isdir(eng):
            os.makedirs(dest, exist_ok=True)
            if 4 in stages:
                # a new warmup: the engine starts over
                shutil.move(eng, os.path.join(dest, "engine"))
                moved.append("restart/engine")
            else:
                # exploration restarts from the engine's stored warmup end: the engine
                # stays, the revision keeps a copy of its state
                shutil.copytree(eng, os.path.join(dest, "engine"))
                moved.append("restart/engine (copied)")
    if moved:
        with open(os.path.join(dest, "REVISION.txt"), "a") as f:
            f.write(f"{time.ctime()}: {'copied' if copy else 'moved'} {moved}. {note}\n")
    if not copy:                                  # the archived stages' time leaves the run's total
        path, by = _time_record(workdir)
        gone = {k: by.pop(k) for k in list(by)
                if k in {str(st) for st in stages} or (k == "before per-stage records" and 1 in stages)}
        if gone:
            _write_time_record(path, by)
            os.makedirs(dest, exist_ok=True)
            with open(os.path.join(dest, "REVISION.txt"), "a") as f:
                f.write(f"{time.ctime()}: time of the archived stages removed from the run's total: "
                        + ", ".join(f"{k} {v / 60:.1f} min" for k, v in gone.items()) + "\n")
        print(f"[revision] {note} Earlier outputs {'copied' if copy else 'moved'} to "
              f"{os.path.relpath(dest, workdir)}: {', '.join(moved)}")
    return dest


def _rerun(workdir, stage):
    """``rerun=True`` of stages 1-4: archive ``stage`` and every later stage
    (stage 4 also moves the engine, so warmup starts over)."""
    _archive(workdir, range(stage, 7), note=f"Rerun of stage {stage} requested.")


def _saved(workdir, stage):
    try:
        return load_result(workdir, stage)
    except FileNotFoundError:
        return None


def _reuse(workdir, stage, inputs, label):
    """The saved result of ``stage`` when its inputs match (finished or
    resumable), else None after archiving it and the later stages."""
    old = _saved(workdir, stage)
    if old is None:
        return None
    if old.inputs.get("fingerprint") == inputs["fingerprint"]:
        return old
    a, b = old.inputs.get("parts"), inputs.get("parts")
    if a and b:                                   # name what changed (results saved since 2026-11-23)
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        label = f"{label}: changed {', '.join(diff[:12])}{' ...' if len(diff) > 12 else ''}"
    _archive(workdir, range(stage, 7),
             note=f"Stage {stage} inputs changed ({label}); a new revision starts here.")
    return None


def _same_emulator(old_inputs, choice, settings_fp):
    """Whether the emulator ``choice`` is the one a saved stage-1 result used (its data and model already
    match): "none" for none; "build" for an emulator built with the same settings; a path for an emulator with
    the same contents. Results saved before 2026-11-24 lack these records (False: a new revision)."""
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
    from ...utils.fingerprint import emulator_fingerprint
    try:
        with open(choice, "rb") as f:
            return emulator_fingerprint(pickle.load(f)) == old
    except (OSError, pickle.UnpicklingError, EOFError):
        return False


def _stage1_parts(model, observations, choice, cfg):
    """Per-part hashes of stage 1's inputs, so a changed input can be named (not part of the reuse decision,
    which stays the combined fingerprint): each parameter's layout entry (prior, free / fixed, fixed value),
    grid, components, spatial priors, wavelength trimming, each band's data, the emulator choice and settings,
    the integrated error floor."""
    from ...utils.fingerprint import _layout_contents, components_fingerprint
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
                  "integrated error floor": fingerprint(cfg.basic.integrated_error_floor)})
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


def _section(cfg, *names):
    out = {}
    for n in names:
        path = n.split(".")
        v = cfg.sampling.resolved()
        for p in path:
            v = v[p]
        out[n] = v
    return out


def _check_previous(previous, cls, what):
    if not isinstance(previous, cls):
        raise TypeError(f"{what} needs the {cls.__name__} of the previous stage")
    if not previous.execution_finished:
        raise RuntimeError(f"the previous stage ({type(previous).__name__}) has not finished: "
                           "call it again to continue it first")


# ---------------------------------------------------------------------------
# stage 1
# ---------------------------------------------------------------------------

def _emulator_compat(model, observations):
    """What a photometry emulator's tables depend on: fixed values, free set
    and bounds, components and filters."""
    from ...utils.fingerprint import _layout_contents, components_fingerprint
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


def prepare_model(observations, *, model, workdir, emulator, config=None, rerun=False):
    """Stage 1: validate and save the data, the model and the emulator.

    Parameters
    ----------
    observations : ObservationSet or list of ImageObservation
        The native bands (an ObservationSet is prepared on the model grid
        here).
    model : Model
        Spectral components, parameters, grid and spatial priors.
    workdir : str
        Directory of every stage output.
    emulator : "build", "none" or a path
        ``"build"``: tabulate a per-run photometry emulator (settings
        ``emulator.build``); a path: a saved emulator, checked against the
        model's components, fixed values, bounds and filters; ``"none"``:
        fit the full spectral model.
    config : PipelineConfig, optional
    rerun : bool
        Recompute even when the inputs match the saved result; every
        stage's earlier outputs go to ``revisions/``.

    Returns
    -------
    ModelResult
    """
    from ...observation.observation_set import ObservationSet
    from ...fitting.integrated import integrated_photometry
    os.makedirs(os.path.join(workdir, "restart"), exist_ok=True)
    previous = _saved(workdir, 1)
    cfg = _config(config, previous, workdir)
    if config is None and previous is not None:
        print(f"[1/6] settings: the ones saved in {workdir} by the previous run "
              "(pass config= to change them)")
    if os.path.abspath(cfg.basic.workdir) != os.path.abspath(workdir):
        cfg.basic.workdir = workdir
    budget = _Budget(workdir, cfg.basic, 1)
    obs_set = observations if isinstance(observations, ObservationSet) else None
    prepared = (observations.prepare(model.pixel_grid) if obs_set is not None
                else list(observations))
    if model.components is None:
        raise ValueError("prepare_model: the model needs its spectral components (Model(...))")
    _validate_model_values(model)
    choice = emulator if isinstance(emulator, str) and emulator in ("build", "none") \
        else os.path.abspath(str(emulator))
    model_fp = _model_inputs_fingerprint(model, prepared)
    settings_fp = fingerprint(_section(cfg, "emulator"))
    inputs = {"fingerprint": fingerprint(model_fp, choice, _section(cfg, "emulator"),
                                         cfg.basic.integrated_error_floor),
              "emulator_choice": choice,
              # the emulator by its contents (2026-11-24): "build" and a path to the same emulator are one input
              "base": fingerprint(model_fp, cfg.basic.integrated_error_floor),
              "emulator_build_settings": settings_fp if choice == "build" else None,
              "parts": _stage1_parts(model, prepared, choice, cfg)}
    if rerun:
        _rerun(workdir, 1)
    elif (previous is not None and previous.inputs.get("fingerprint") != inputs["fingerprint"]
          and previous.inputs.get("base") == inputs["base"]
          and _same_emulator(previous.inputs, choice, settings_fp)):
        print("[1/6] the emulator is given differently but is the same (contents / build settings): the saved "
              "stage-1 result is kept")
        inputs["fingerprint"] = previous.inputs["fingerprint"]
    old = _reuse(workdir, 1, inputs, "data, model or emulator choice")
    if old is not None and old.execution_finished:
        model.emulator = old._model.emulator
        old._model, old._observations, old._obs_set = model, prepared, obs_set or old._obs_set
        old.config = cfg
        print("[1/6] the saved stage-1 result matches these inputs: loaded (no recomputation)")
        budget.close()
        return old
    t0 = time.time()
    emu_info = {"mode": "none" if choice == "none" else ("build" if choice == "build" else "load")}
    if choice == "none":
        model.emulator = None
    elif choice == "build":
        from ...models.photometry_emulator import build_photometry_emulator
        model.emulator = None
        emu = build_photometry_emulator(model, prepared, model.components,
                                        verbose=bool(model.verbose),
                                        **cfg.sampling["emulator"]["build"])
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
            raise ValueError("the saved emulator was built for different components, fixed "
                             "values, prior bounds or filters: rebuild it (emulator='build')")
        if compat is None:
            print("[1/6] note: this emulator predates compatibility records; checked against "
                  "bands, redshift, free parameters and bounds only")
        emu_info["path"] = choice
        inputs["emulator_build_settings"] = (getattr(emu, "meta", None) or {}).get("build_settings")
        model.emulator = emu
    from ...utils.fingerprint import emulator_fingerprint
    inputs["emulator_content"] = emulator_fingerprint(model.emulator)          # "none" without an emulator
    if model.emulator is not None:
        from ...models.photometry_emulator import validate_photometry_emulator
        model.prepare_obs(prepared, model.components)      # bands, redshift, bounds checks
        v = cfg.sampling["emulator"]["validation"]
        val = validate_photometry_emulator(model.emulator, model, prepared, model.components,
                                           n_random=int(v["n_random"]), seed=int(cfg.basic.seed) + 1,
                                           verbose=False)
        emu_info["validation"] = val
        emu_info["band_names"] = list(model.emulator.band_names)
        emu_info["seconds"] = time.time() - t0
    integ, info = integrated_photometry(prepared, model, cfg.basic.integrated_error_floor)
    res = ModelResult(workdir, cfg, obs_set, prepared, model, info, emu_info, inputs=inputs,
                      timing={"seconds": time.time() - t0})
    # checks
    rnd = (emu_info.get("validation") or {}).get("random")
    failing = []
    if rnd is not None:
        v = cfg.sampling["emulator"]["validation"]
        ref, emu_f, sig = (np.asarray(rnd[k], float) for k in ("reference", "emulated",
                                                                "band_noise"))
        for b, name in enumerate(emu_info["band_names"]):
            meas = ref[:, b] >= sig[b]
            faint = ref[:, b] < 10 * sig[b]
            p_rel = (np.percentile(np.abs(emu_f[meas, b] / ref[meas, b] - 1), 95)
                     if meas.any() else 0.0)
            p_noise = (np.percentile(np.abs(emu_f[faint, b] - ref[faint, b]) / sig[b], 95)
                       if faint.any() else 0.0)
            if p_rel > v["max_p95_relative"] or p_noise > v["max_p95_noise_scaled"]:
                failing.append(f"{name} (p95 {100 * p_rel:.2g}%, {p_noise:.2g} sigma)")
        res.check("emulator accuracy", not failing,
                  "all bands within the requirement" if not failing else
                  f"failing bands: {', '.join(failing)}")
    else:
        res.check("emulator accuracy", True, "no emulator: the full spectral model is fitted")
    outside = [b["band"] for b in info["bands"] if b["masked_share"] >= 0.999]
    res.check("footprint coverage", not outside,
              "every band covers the model footprint" if not outside else
              f"bands with no unmasked pixels in the footprint: {outside}")
    if res.checks_passed:
        res.assessment = _assess("ready to continue", "data, model and emulator validated.",
                                 "fit_integrated(prepared) (or source=None to skip).")
    else:
        bad = [f"{k}: {c['reason']}" for k, c in res.checks.items() if c["status"] == "failed"]
        res.assessment = _assess("cannot continue", "; ".join(bad),
                                 "rebuild the emulator with finer settings (sampling.yaml "
                                 "emulator.build), use emulator='none', or fix the data/footprint.")
    res.timing["seconds"] = time.time() - t0
    res.save()
    budget.close()
    return res


# ---------------------------------------------------------------------------
# stage 2
# ---------------------------------------------------------------------------

def fit_integrated(model_result, *, source="fit", config=None, rerun=False, use_emulator=False):
    """Stage 2: the integrated (one-zone) fit, a compatible saved one, or an
    explicit skip.

    Parameters
    ----------
    model_result : ModelResult
    source : "fit", a path, or None
        ``"fit"``: nested sampling of the one-zone posterior; a path to a
        saved ``02_integrated`` result (``.h5`` or its restart pickle) of
        the same data, aperture, model and priors; ``None``: skip (stage 3
        then needs ``method="custom"`` or ``"configured"``).
    use_emulator : bool
        Fit the one-zone model with the scene's photometry emulator when it is
        compatible (default False: the full spectral model, exact; for one
        pixel the emulator is rarely faster, and its conditional terms
        evaluate the exact model on their whole grid per call). The choice and
        its reason are recorded in the result's ``forward_model``.
    rerun : bool
        Recompute even when the inputs match the saved result (stages 2-6
        go to ``revisions/``).
    """
    _check_previous(model_result, ModelResult, "fit_integrated")
    if not model_result.checks_passed:
        raise RuntimeError("stage 1 did not pass its checks: "
                           + model_result.assessment["reason"])
    cfg = _config(config, model_result)
    workdir = model_result.workdir
    budget = _Budget(workdir, cfg.basic, 2)
    mapping = cfg.basic.integrated_prior_mapping
    src = source if source in ("fit", None) else os.path.abspath(str(source))
    inputs = {"fingerprint": fingerprint(model_result.inputs["fingerprint"],
                                         _section(cfg, "integrated"), mapping,
                                         cfg.basic.integrated_error_floor, cfg.basic.seed,
                                         src, *(("use_emulator",) if use_emulator else ())),
              "model": model_result.inputs["fingerprint"]}
    if rerun:
        _rerun(workdir, 2)
    old = _reuse(workdir, 2, inputs, "integrated settings, priors or source")
    if old is not None and old.execution_finished:
        old.config = cfg
        old._model_result = model_result
        print("[2/6] the saved stage-2 result matches these inputs: loaded")
        budget.close()
        return old
    if source is None:
        res = IntegratedResult(workdir, cfg, model_result, status="skipped", inputs=inputs,
                               source="skipped")
        res.check("integrated fit", None, "skipped explicitly")
        res.assessment = _assess("ready to continue", "integrated fit skipped explicitly.",
                                 "initialize_model(prepared, method='custom' or 'configured').")
        res.save()
        budget.close()
        return res
    if source != "fit":
        from .results import load_result as _lr
        path = src
        if path.endswith(".h5"):
            wd = os.path.dirname(path)
        else:
            wd = os.path.dirname(os.path.dirname(path))
        other = _lr(wd, 2)
        if other.skipped or other.inputs.get("model") != model_result.inputs["fingerprint"]:
            raise ValueError("the saved integrated result does not match these data, aperture, "
                             "model, priors and parameter order (or was skipped)")
        other.workdir, other._model_result, other.config, other.inputs = (workdir, model_result,
                                                                           cfg, inputs)
        other.source = path
        other.save()
        budget.close()
        return other
    from ...fitting.integrated import (integrated_photometry, one_zone_model, one_zone_emulator,
                             check_nested_support, run_nested, equal_weight_indices)
    from .results import _total_spectrum, _assess as _a
    model = model_result.model
    obs1, info = integrated_photometry(model_result.observations, model,
                                       cfg.basic.integrated_error_floor)
    model1, approx = one_zone_model(model, model.components, mapping)
    problems = check_nested_support(model1)
    if problems:
        res = IntegratedResult(workdir, cfg, model_result, status="failed", inputs=inputs)
        res.check("nested support", False, "; ".join(problems))
        res.assessment = _a("cannot continue", "nested sampling is not supported for this "
                            "one-zone model: " + "; ".join(problems),
                            "give supported one-zone priors (integrated_prior_mapping) or skip "
                            "the integrated fit (source=None) and start from custom values.")
        res.save()
        budget.close()
        return res
    if use_emulator:
        emu1, reason = one_zone_emulator(model, model1, obs1)
    else:
        emu1, reason = None, "the full spectral model (use_emulator=False)"
    model1.emulator = emu1
    ic = cfg.sampling["integrated"]
    t0 = time.time()
    nested = run_nested(model1, obs1, model.components, nlive=ic["nlive"], dlogz=ic["dlogz"],
                        maxcall=ic["maxcall"], bound=ic["bound"], sample=ic["sample"],
                        seed=cfg.basic.seed, time_budget=budget.remaining(),
                        verbose=bool(model.verbose))
    # report draws: an equal-weight resample, spectra and photometry per draw
    idx = equal_weight_indices(nested, int(ic["n_report_draws"]), seed=cfg.basic.seed)
    specs, phots = [], []
    for i in idx:
        th = nested["samples"][i]
        wave, spec = _total_spectrum(model1, obs1, model.components, th)
        pred, _ = model1.predict(th, obs1, sps=model.components)
        specs.append(spec)
        phots.append([float(np.asarray(p).ravel()[0]) for p in pred])
    from ...utils.stats import weighted_quantile
    sq = weighted_quantile(np.asarray(specs), [0.16, 0.5, 0.84])
    pq = weighted_quantile(np.asarray(phots), [0.16, 0.5, 0.84])
    f_obs = np.array([b["flux"] for b in info["bands"]])
    s_obs = np.array([b["sigma_floored"] for b in info["bands"]])
    chi2 = float(np.sum(((f_obs - pq[1]) / s_obs) ** 2))
    rd = {"indices": idx, "wave": wave, "spectrum_q": sq, "phot_q": pq, "phot_draws": phots,
          "chi2_median": chi2}
    status = "finished" if nested["stop"]["met"] else "stopped"
    res = IntegratedResult(workdir, cfg, model_result, nested=nested, model1=model1,
                           observations1=obs1, approximation=approx, forward_model=reason,
                           report_draws=rd, source="fit", status=status, inputs=inputs,
                           timing={"seconds": time.time() - t0})
    res.check("stopping requirement", nested["stop"]["met"],
              f"remaining dlogz {nested['stop']['dlogz_achieved']:.3g} vs "
              f"{nested['stop']['dlogz_requested']:g} ({nested['stop']['reason']})")
    n_b = len(f_obs)
    res.check("photometric agreement", None if chi2 <= 4 * n_b else False,
              f"chi^2 of the median photometry {chi2:.1f} over {n_b} bands"
              + ("" if chi2 <= 4 * n_b else ": a conspicuous mismatch; inspect the SED"))
    if cfg.basic.analysis == "integrated_only":
        nxt = "integrated-only analysis: this one-zone posterior is the result."
    else:
        nxt = "initialize_model(prepared, integrated)."
    if status == "finished":
        res.assessment = _assess("ready to continue",
                                 "nested sampling met its stopping requirement.", nxt)
    else:
        res.assessment = _assess("more work needed",
                                 f"nested sampling stopped at a limit ({nested['stop']['reason']}).",
                                 "call fit_integrated again with a larger allowance (it restarts "
                                 "from the beginning with the same seed).")
    res.save()
    budget.close()
    return res


# ---------------------------------------------------------------------------
# stage 3
# ---------------------------------------------------------------------------

def _custom_theta(model, values):
    """A complete start from a dictionary of free values (validated, never
    clipped or resampled)."""
    lay = model.layout
    if not isinstance(values, dict):
        raise TypeError("init_values: a dict {parameter: value} (or a list of such dicts)")
    unknown = [k for k in values if k not in lay]
    fixed = [k for k in values if k in lay and not lay.is_free(k)]
    if unknown:
        raise ValueError(f"init_values: {unknown} are not model parameters")
    if fixed:
        raise ValueError(f"init_values: {fixed} are fixed or tied; their values cannot be "
                         "overridden")
    missing = [n for n in lay.free_names if n not in values]
    if missing:
        raise ValueError(f"init_values: missing free parameters {missing} (the initializer does "
                         "not fill missing values)")
    params = {k: np.array(v, float, copy=True) for k, v in model.params.items()}
    for name in lay.free_names:
        spec = lay.spec(name)
        v = np.asarray(values[name], float)
        if spec.spatial:
            if v.shape != tuple(spec.shape):
                raise ValueError(f"init_values[{name!r}]: shape {v.shape}; the model grid needs "
                                 f"{tuple(spec.shape)} (no resampling is done)")
        else:
            if v.size != spec.size:
                raise ValueError(f"init_values[{name!r}]: {v.size} values; {name!r} has "
                                 f"{spec.size}")
            v = v.reshape(spec.shape)
        if not np.all(np.isfinite(v)):
            raise ValueError(f"init_values[{name!r}]: non-finite values")
        lo, hi = (np.asarray(b, float).reshape(spec.shape) for b in lay.field_bounds(name))
        if np.any((v < lo) | (v > hi)):
            raise ValueError(f"init_values[{name!r}]: values outside the prior "
                             f"[{lo.min():.4g}, {hi.max():.4g}] (in {spec.units or 'its units'})")
        params[name] = v
    return np.asarray(lay.pack(params), float)


def _apply_init_map(model, theta, custom_init_map):
    """``theta`` with the entries of ``custom_init_map`` replaced (spatial ones as ``(n_y, n_x[, N])``
    arrays or one value for the whole map; shared ones as values), validated like ``init_values``."""
    lay = model.layout
    params = {k: np.array(v, float, copy=True) for k, v in lay.unpack(np.asarray(theta, float),
                                                                       xp=np).items()}
    for name, val in custom_init_map.items():
        spec = lay.spec(name)
        v = np.asarray(val, float)
        if spec.spatial and v.size == 1:
            v = np.full(spec.shape, float(v.ravel()[0]))
        elif spec.spatial and v.shape != tuple(spec.shape):
            raise ValueError(f"custom_init_map[{name!r}]: shape {v.shape}; the model grid needs "
                             f"{tuple(spec.shape)} or one value (no resampling is done)")
        elif not spec.spatial:
            if v.size != spec.size:
                raise ValueError(f"custom_init_map[{name!r}]: {v.size} values; {name!r} has "
                                 f"{spec.size}")
            v = v.reshape(spec.shape)
        if not np.all(np.isfinite(v)):
            raise ValueError(f"custom_init_map[{name!r}]: non-finite values")
        lo, hi = (np.asarray(b, float).reshape(spec.shape) for b in lay.field_bounds(name))
        if np.any((v < lo) | (v > hi)):
            raise ValueError(f"custom_init_map[{name!r}]: values outside the prior "
                             f"[{lo.min():.4g}, {hi.max():.4g}] (in {spec.units or 'its units'})")
        params[name] = v
    return np.asarray(lay.pack(params), float)


def initialize_model(model_result, integrated_result=None, *, method="dynesty_best_fit",
                     init_values=None, custom_init_map=None, refine_fields=None, config=None,
                     rerun=False):
    """Stage 3: the starting state(s) of the sampler.

    Methods
    -------
    ``"dynesty_best_fit"`` (default)
        The saved integrated sample with the highest finite likelihood,
        lifted to the grid (shared values and uniform non-amplitude fields;
        amplitudes total / n_pix; a parametric source's total from the
        one-zone field, its centre at the configured value) and, with
        ``refine_amplitudes``, its free spatial amplitude maps and the
        parametric sources' free parameters fitted to the images with all
        priors (everything else held).
    ``"dynesty_dispersed"``
        ``initialization.n_seeds`` representative joint draws, each lifted
        and refined separately.
    ``"custom"``
        ``init_values``: a complete dict of free values (spatial ones as
        ``(n_y, n_x[, N])`` arrays), or a list of such dicts.
    ``"configured"``
        The model's ``init`` values.

    ``custom_init_map`` (with ``"dynesty_*"`` or ``"configured"``): a dict of
    free parameters whose values replace those of every start before
    refinement (spatial ones as ``(n_y, n_x[, N])`` arrays or one value for the
    whole map; shared ones as values), e.g. ``{"log_lagn_5500": agn_map}`` to
    place the AGN light instead of the lifted total / n_pix. These parameters
    are not lifted from the integrated sample (so its value for them can lie
    outside the per-pixel prior). Amplitude entries are still refined with
    ``refine_amplitudes``.

    ``refine_fields``: what the refinement adjusts (default: all free spatial
    amplitude maps and every free parameter of a parametric source, e.g.
    ``log_lagn_5500_total``, ``_yc``, ``_xc``), e.g. ``["logmass"]`` to keep
    the AGN fixed while the stellar mass map is fitted.

    Every start is validated (shapes, finite values, prior support) before
    refinement; ``BasicConfig.refine_amplitudes=False`` keeps supplied
    values exactly. The original and adjusted states are both saved.

    ``rerun=True`` recomputes even when the inputs match the saved result
    (stages 3-6 go to ``revisions/``).
    """
    from ...fitting.integrated import lift, select_best_fit, select_representatives, fit_amplitudes
    _check_previous(model_result, ModelResult, "initialize_model")
    cfg = _config(config, integrated_result if integrated_result is not None else model_result)
    if cfg.basic.analysis == "integrated_only":
        raise RuntimeError("analysis='integrated_only': the run ends with the integrated fit")
    methods = ("dynesty_best_fit", "dynesty_dispersed", "custom", "configured")
    if method not in methods:
        raise ValueError(f"method must be one of {methods}")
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
    budget = _Budget(workdir, cfg.basic, 3)
    model = model_result.model
    ic = cfg.sampling["initialization"]
    refine = bool(cfg.basic.refine_amplitudes)
    vals = init_values if init_values is None or isinstance(init_values, list) else [init_values]
    extra = []                                    # only when used: older stage-3 results keep their fingerprint
    if custom_init_map is not None:
        extra.append({k: np.asarray(v, float) for k, v in sorted(custom_init_map.items())})
    if refine_fields is not None:
        extra.append(("refine_fields", sorted(refine_fields)))
    inputs = {"fingerprint": fingerprint(
        model_result.inputs["fingerprint"],
        None if integrated_result is None else integrated_result.inputs["fingerprint"],
        method, vals, refine, _section(cfg, "initialization"), cfg.basic.seed, *extra)}
    if rerun:
        _rerun(workdir, 3)
    old = _reuse(workdir, 3, inputs, "method, initial values or refinement")
    if old is not None and old.execution_finished:
        old.config, old._model_result = cfg, model_result
        print("[3/6] the saved stage-3 result matches these inputs: loaded")
        budget.close()
        return old
    selection = {"method": method}
    if method == "dynesty_best_fit":
        k = select_best_fit(integrated_result.nested)
        ids = [k]
        selection.update(sample_ids=ids, criterion="highest finite log-likelihood of the saved "
                                                   "nested samples",
                         log_likelihood=[float(integrated_result.nested["logl"][k])])
    elif method == "dynesty_dispersed":
        ids = select_representatives(integrated_result.nested, int(ic["n_seeds"]),
                                     seed=cfg.basic.seed).tolist()
        selection.update(sample_ids=ids, requested=int(ic["n_seeds"]), actual=len(ids),
                         criterion="k-means representatives of the weighted integrated "
                                   "posterior (not distinct solutions, not weights)")
        integrated_result._cache["selected_seed_rows"] = ids
    if method.startswith("dynesty"):
        originals = [lift(model, integrated_result.model1, integrated_result.nested["samples"][k],
                          model.components, skip=tuple(custom_init_map or ())) for k in ids]
    elif method == "custom":
        originals = [_custom_theta(model, v) for v in vals]
        selection.update(n_supplied=len(vals))
    else:
        th = np.asarray(model.initial_theta, float)
        _validate_model_values(model)
        originals = [th]
    if custom_init_map is not None:
        originals = [_apply_init_map(model, th, custom_init_map) for th in originals]
        selection.update(custom_init_map=sorted(custom_init_map))
    originals = np.asarray(originals)
    t0 = time.time()
    if refine:
        adjusted, lnps, outcomes = fit_amplitudes(
            model, model_result.observations, model.components, originals,
            spatial_priors=model.spatial_priors, maxiter=int(ic["lift_maxiter"]),
            tol=float(ic["lift_tol"]), margin=float(ic["bound_margin"]),
            progress=bool(model.verbose), fields=refine_fields)
        lnp0 = np.array([o["lnp_before"] for o in outcomes])
    else:
        from ...fitting.integrated import nudge_inside
        lo, hi = (np.asarray(x, float) for x in model.layout.bounds())
        adjusted, outcomes = [], []
        for th in originals:
            a, moved = nudge_inside(th, lo, hi, float(ic["bound_margin"]))
            adjusted.append(a)
            outcomes.append({"fields": [], "moved_inside": moved.tolist(), "success": True,
                             "message": "refinement disabled", "nit": 0, "nfev": 0,
                             "capped": False, "seconds": 0.0})
        adjusted = np.asarray(adjusted)
        lp, _, _ = model.build_log_posterior_fn(model_result.observations, model.components,
                                                spatial_priors=model.spatial_priors)
        import jax
        import jax.numpy as jnp
        from ...utils.jax_dtype import float_dtype
        f = jax.jit(lp.physical)
        off = float(lp.physical.lnp_offset)
        lnps = np.array([float(f(jnp.asarray(a, float_dtype()))) + off for a in adjusted])
        lnp0 = lnps.copy()
        for o, l in zip(outcomes, lnps):
            o.update(lnp_before=float(l), lnp_after=float(l))
    order = np.argsort(lnps)                       # highest last (coldest replicas)
    res = InitializationResult(workdir, cfg, model_result, method, originals[order],
                               adjusted[order], [outcomes[i] for i in order], selection, refine,
                               lnp_before=lnp0[order], lnp_after=np.asarray(lnps)[order],
                               inputs=inputs, timing={"seconds": time.time() - t0})
    model.set_parameters(res.adjusted[-1])
    failed = [k for k, o in enumerate(res.outcomes) if refine and (not o["success"] or o["capped"])]
    res.check("amplitude refinement", not failed if refine else None,
              ("every start converged" if not failed else
               f"start(s) {failed} did not converge or hit the iteration limit")
              if refine else "disabled (supplied values kept)")
    if failed:
        res.assessment = _assess("more work needed", f"amplitude refinement of start(s) {failed} "
                                 "did not converge (usable output saved).",
                                 "inspect initial.report(); raise initialization.lift_maxiter or "
                                 "continue with warmup(initial) if the maps look reasonable.")
    else:
        res.assessment = _assess("ready to continue", f"{len(res.adjusted)} validated start(s).",
                                 "warmup(initial).")
    res.save()
    budget.close()
    return res


def optimize_model(initialization_result, *, config=None, jacobian=False):
    """Optional full-model optimization from the initialization's best start
    (all free parameters, priors included). Returns an
    :class:`OptimizationResult`: a point estimate with its objective and
    termination reason, never posterior samples. Not part of the default
    initialization."""
    from ...fitting.jax_sampling import run_jax_optimize
    _check_previous(initialization_result, InitializationResult, "optimize_model")
    cfg = _config(config, initialization_result)
    mr = initialization_result.model_result
    model = mr.model
    model.set_parameters(initialization_result.starts[-1])
    ic = cfg.sampling["initialization"]
    out = run_jax_optimize(mr.observations, model, model.components,
                           spatial_priors=model.spatial_priors,
                           maxiter=int(ic["optimize_maxiter"]), tol=float(ic["optimize_tol"]),
                           jacobian=jacobian, verbose=model.verbose)
    model.set_parameters(initialization_result.starts[-1])
    res = OptimizationResult(mr.workdir, cfg, mr, out["theta_map"],
                             "sampler-coordinate density" if jacobian else "log posterior",
                             f"success={out['success']} ({out.get('n_iter')} iterations)",
                             float(out["log_posterior"]))
    res.save()
    return res


# ---------------------------------------------------------------------------
# stages 4-6: the engine
# ---------------------------------------------------------------------------

def _engine(result, cfg, budget, init=None):
    from .engine import Engine
    mr = result.model_result
    model = mr.model
    workdir = result.workdir
    files = {"warmup": _stage_path(workdir, 4), "exploration": _stage_path(workdir, 5),
             "sampling": _stage_path(workdir, 6)}
    st = cfg.sampling["storage"]
    eng = Engine(mr.observations, model, model.components, model.spatial_priors,
                 os.path.join(workdir, "restart", "engine"), files,
                 cfg.sampling.engine_settings(seed=cfg.basic.seed),
                 cfg.sampling.production_settings(), init=init,
                 storage={"flush_every": st["flush_every"], "min_free_gb": st["min_free_gb"]},
                 time_budget=budget.remaining(), verbose=model.verbose)
    eng.ST.setdefault("preconditioner_settings", cfg.sampling.preconditioner_settings())
    return eng


def warmup(initialization_result, *, config=None, rerun=False):
    """Stage 4: adapt the sampler (preconditioner bands, ladder, step sizes,
    metric, integration times) from the initialization's starts, freeze it,
    and project the cost of exploration.

    One temperature ladder from the start(s) (used cyclically by the colder
    replicas; hotter ones start from exact prior draws). Every completed
    sweep of every temperature is saved in ``04_warmup.h5``.

    ``rerun=True`` starts a new warmup with a new engine even when the
    inputs match (stages 4-6 and the engine go to ``revisions/``).
    """
    from .jax_pt import project_pt_cost
    from .engine import _load
    from ...fitting.storage import estimate_bytes
    _check_previous(initialization_result, InitializationResult, "warmup")
    cfg = _config(config, initialization_result)
    workdir = initialization_result.workdir
    budget = _Budget(workdir, cfg.basic, 4)
    starts = initialization_result.starts
    inputs = {"fingerprint": fingerprint(initialization_result.inputs["fingerprint"],
                                         _section(cfg, "kernel", "preconditioners", "warmup",
                                                  "storage.checkpoint_every"), cfg.basic.seed)}
    if rerun:
        _rerun(workdir, 4)
    old = _reuse(workdir, 4, inputs, "starts, kernel, ladder or warmup settings")
    if old is not None and old.execution_finished:
        old.config, old._model_result = cfg, initialization_result.model_result
        print("[4/6] the saved stage-4 result matches these inputs: loaded")
        budget.close()
        return old
    state = os.path.join(workdir, "restart", "engine", "pipeline_state.pkl")
    if old is None and os.path.exists(state):
        # an engine without a saved stage-4 result (e.g. the kernel died): resume it when it
        # was started from these inputs, else keep it as a revision
        from .engine import _load
        if _load(state).get("inputs_stage4") != inputs["fingerprint"]:
            _archive(workdir, [4, 5, 6], note="A new warmup starts (the stored engine belongs "
                                              "to other inputs).")
    init = {"seeds": np.asarray(starts, float),
            "log_posterior": initialization_result.lnp_after,
            "theta_ref": np.asarray(starts[-1], float).copy()}
    eng = _engine(initialization_result, cfg, budget, init=init)
    if "inputs_stage4" not in eng.ST:
        eng.ST["inputs_stage4"] = inputs["fingerprint"]
        eng.save()
    est = eng.run(until="warmup")
    files = [_stage_path(workdir, 4)]
    finished = est["status"] == "finished"
    summary, cost = {"finished": finished}, {}
    if finished:
        res_w = _load(eng.path("warmup_end.pkl"))
        eps = np.asarray(res_w["step_size"], float)
        summary.update(step_size_beta1=float(eps[-1]),
                       step_size_range=[float(eps[1:].min()), float(eps[1:].max())],
                       n_replicas=int(len(res_w["betas"])),
                       Lambda=[float(r["Lambda"]) for r in res_w["rounds"] if r.get("respaced")])
        from ...fitting.storage import read_last_segment_failures
        try:
            fin = read_last_segment_failures(files, "explore", "warmup")
            missing = None if fin is not None else "no warmup segment in the stage file"
        except (OSError, KeyError) as err:
            fin, missing = None, f"the stage file could not be read ({err})"
        if fin is not None:
            summary.update(failures_final=fin["failures"], attempts_final=fin["attempts"],
                           final_interval_sweeps=list(fin["sweeps"]))
        else:
            summary["failures_final_missing"] = missing
        tm = res_w.get("timing", {})
        try:
            proj = project_pt_cost(res_w, verbose=False) or {}
        except (KeyError, ValueError, IndexError) as err:     # projection needs ladder rounds
            proj = {"note": f"no projection ({err})"}
        sec = float(proj.get("sec_per_sweep", np.nan))
        S = eng.S
        n_lanes = len(S["disc_fractions"]) + 1
        lane_frac = n_lanes * S["n_disc_lanes"] / max(len(res_w["betas"]), 1)
        base = sec * (S["n_explore"] + S["n_disc"] * lane_frac)
        heat = sec * S["n_disc"] * (n_lanes - 1) * S["n_heat_lanes"] / max(len(res_w["betas"]), 1)
        cost = {"preparation (preconditioners) [min]": eng.ST.get("preparation_seconds", 0) / 60,
                "compilation [min]": tm.get("compile", 0.0) / 60,
                "warmup sweeps [min]": tm.get("warmup", 0.0) / 60,
                "measured minutes per 100 ladder sweeps": 100 * sec / 60,
                "projected exploration [h] (1 candidate)": base / 3600,
                "projected exploration [h] (3 candidates)": (base + 3 * heat) / 3600,
                "projected exploration disk [GB] (uncompressed, 1 candidate)": estimate_bytes(
                    len(res_w["betas"]), initialization_result.model.ndim,
                    S["n_explore"] + S["n_disc"] * lane_frac,
                    len(res_w.get("summary_names", []))) / 1e9,
                "assumptions": (f"{S['n_explore']} ladder sweeps at the measured cost; "
                                f"{n_lanes} x {S['n_disc_lanes']} discovery lanes for "
                                f"{S['n_disc']} sweeps costing their share of the ladder; heating "
                                f"lanes ({S['n_heat_lanes']} per candidate and hotter rung) for "
                                "1 or 3 candidates; restricted probability runs (stage 6) not "
                                "included. Not a time to convergence. Disk: every sweep of every "
                                "temperature, before lossless compression.")}
    res = WarmupResult(workdir, cfg, initialization_result.model_result, files, summary, cost,
                       status="finished" if finished else "stopped", inputs=inputs,
                       timing={"seconds": time.time() - budget.t0})
    if finished and "failures_final" not in summary:
        # no evidence is not a pass
        res.check("numerical failures", None, "final adaptation interval not available: "
                  f"{summary['failures_final_missing']}")
        res.assessment = _assess("more work needed", "adaptation finished, but the record of "
                                 "its final interval is missing, so numerical failures could "
                                 "not be checked.", f"check the stage-4 file ({files[0]}).")
    elif finished:
        frac = summary["failures_final"] / max(summary["attempts_final"], 1)
        ok = frac <= cfg.sampling["warmup"]["failure_fraction_max"]
        res.check("numerical failures", ok,
                  f"{summary['failures_final']} of {summary['attempts_final']} "
                  "local moves in the final adaptation interval")
        res.assessment = (_assess("ready to continue", "adaptation finished and frozen.",
                                  "explore(adapted).") if ok else
                          _assess("more work needed", f"numerical failures remain in "
                                  f"{100 * frac:.1f}% of the final adaptation interval.",
                                  "inspect the traces; longer warmup rounds or a smaller "
                                  "target step (sampling.yaml) before exploring."))
    else:
        res.check("adaptation", None, f"stopped ({est.get('reason')})")
        res.assessment = _assess("more work needed", f"warmup stopped ({est.get('reason')}); "
                                 "saved and resumable.", "call warmup(initial) again.")
    res.save()
    budget.close()
    return res


def _engine_settings_change(eng, cfg):
    new = cfg.sampling.engine_settings(seed=cfg.basic.seed)
    old = eng.S
    return {k for k in new if old.get(k) != new[k]}, new


_DISCOVER_KEYS = {"msm_lag", "tica_lag", "n_micro", "gap_min", "min_component_share"}
_SPLIT_KEYS = _DISCOVER_KEYS | {"n_cross", "dwell", "acc_min"}
_RUN5_KEYS = {"n_explore", "disc_fractions", "n_disc_lanes", "n_disc", "disc_burn",
              "n_heat_lanes", "min_candidate_lanes", "pool_stride"}
_UNCERTAINTY_KEYS = {"block", "n_boot"}


def explore(warmup_result, *, config=None, rerun=False):
    """Stage 5: exploration ladder production, fixed-temperature discovery
    lanes, candidate solutions (kinetic sets), heating and confirmation
    lanes, the merge tree and frozen region definitions with held-out
    validation. Relative probabilities are not determined here.

    ``rerun=True`` restarts exploration from the frozen end of warmup even
    when the inputs match (stages 5-6 go to ``revisions/``, which also keeps
    a copy of the engine state)."""
    from .engine import _load, _n_rec
    _check_previous(warmup_result, WarmupResult, "explore")
    cfg = _config(config, warmup_result)
    workdir = warmup_result.workdir
    budget = _Budget(workdir, cfg.basic, 5)
    inputs = {"fingerprint": fingerprint(warmup_result.inputs["fingerprint"],
                                         _section(cfg, "exploration"))}
    old = _saved(workdir, 5)
    eng = _engine(warmup_result, cfg, budget)
    changed, new = _engine_settings_change(eng, cfg)
    changed5 = changed & (_SPLIT_KEYS | _RUN5_KEYS)
    if old is not None and old.inputs.get("fingerprint") == inputs["fingerprint"] \
            and old.execution_finished and not changed5 and not rerun:
        old.config, old._model_result = cfg, warmup_result.model_result
        print("[5/6] the saved stage-5 result matches these inputs: loaded")
        budget.close()
        return old
    if rerun or changed5 & _RUN5_KEYS:
        why = ("Rerun of stage 5 requested" if rerun else
               f"Exploration run settings changed ({sorted(changed5 & _RUN5_KEYS)})")
        _archive(workdir, [5, 6], note=f"{why}: exploration restarts from the end of warmup.")
        _reset_to_warmup_end(eng)
        eng.S.update(new)
        eng.save()
    elif changed5:
        _archive(workdir, [5, 6], copy=True,
                 note=f"Discovery rules changed ({sorted(changed5)}): the discovery analysis "
                      "reruns on the stored exploration runs.")
        from .engine import _STAGES
        # the narrowest step the changed rules affect (stored lanes are reused)
        step = ("discover" if changed5 & _DISCOVER_KEYS else
                "heat" if changed5 & {"n_cross", "dwell"} else "freeze")
        if _STAGES.index(eng.ST["stage"]) >= _STAGES.index(step):
            eng.restart(step, {k: new[k] for k in changed5})
        else:
            eng.S.update({k: new[k] for k in changed5})
            eng.save()
    est = eng.run(until="exploration")
    files = [_stage_path(workdir, k) for k in (4, 5)]
    finished = est["status"] == "finished"
    if finished:
        _save_exploration_end(eng, workdir)
    cand, readiness, part = {"labels": [], "pool_refs": {"run": np.zeros(0, str),
                                                         "prod_index": np.zeros(0, int),
                                                         "slot": np.zeros(0, int)},
                             "pool_label": np.zeros(0, int), "representatives": {}}, {}, {}
    if finished:
        cand, readiness, part = _candidates(eng)
    res = ExplorationResult(workdir, cfg, warmup_result.model_result, files, cand, part,
                            readiness, status="finished" if finished else "stopped",
                            inputs=inputs, timing={"seconds": time.time() - budget.t0})
    if not finished:
        res.check("exploration", None, f"stopped ({est.get('reason')})")
        res.assessment = _assess("more work needed", f"exploration stopped "
                                 f"({est.get('reason')}); saved and resumable.",
                                 "call explore(adapted) again.")
    elif readiness.get("unresolved"):
        res.check("candidate validation", False, readiness["unresolved"])
        res.assessment = _assess("cannot continue", "unresolved: " + readiness["unresolved"],
                                 "probabilities cannot be computed for this partition; inspect "
                                 "the candidates (report) and the discovery rules in "
                                 "sampling.yaml (exploration.splitting).")
    else:
        res.check("candidate validation", True if not readiness.get("unchecked") else None,
                  "every split validated on held-out lanes" if not readiness.get("unchecked")
                  else f"lacking independent checks: {readiness['unchecked']}")
        res.assessment = _assess("ready to continue",
                                 f"{readiness['n_candidates']} candidate(s); frozen regions "
                                 f"defined ({readiness.get('n_regions', 1)}).",
                                 "sample(discovery) computes their probabilities.")
    res.save()
    budget.close()
    return res


def _reset_to_warmup_end(eng):
    """Exploration restarts from the frozen warmup state."""
    from .engine import _load, _save
    src = eng.path("warmup_end.pkl")
    if not os.path.exists(src):
        raise RuntimeError("no stored warmup end state: rerun warmup")
    _save(eng.path("explore.pkl"), _load(src))
    for k in ("discovery", "heat", "confirm", "partition", "parts", "dominance", "checks",
              "freeze_row", "log"):
        eng.ST.pop(k, None)
    eng.ST["log"] = []
    eng.ST["stage"] = "explore"
    for f in ("pipeline_result.pkl",) + _EXPLORATION_END:
        if os.path.exists(eng.path(f)):
            os.remove(eng.path(f))


# the engine state and exploration-ladder checkpoint stage 5 hands to stage 6
_EXPLORATION_END = ("exploration_end_state.pkl", "exploration_end_ladder.pkl")


def _ladder_in_stage6(workdir):
    """True when the stage-6 file holds exploration-ladder sweeps."""
    p = _stage_path(workdir, 6)
    if not os.path.exists(p):
        return False
    from ...fitting.storage import _h5py
    with _h5py().File(p, "r") as f:
        return "runs/explore" in f


def _save_exploration_end(eng, workdir, only_if_missing=False):
    """Record the state stage 5 leaves (sample(rerun=True) restarts from it).
    Only while stage 6 has not changed the engine (no parts, no combined
    result); a discovery-rules rerun of stage 5 after stage 6 records again."""
    import copy
    st_path, ladder_path = (eng.path(f) for f in _EXPLORATION_END)
    if only_if_missing and os.path.exists(st_path):
        return
    if "parts" in eng.ST or os.path.exists(eng.path("pipeline_result.pkl")) \
            or eng.ST["stage"] not in ("estimate", "combine", "done"):
        return
    from .engine import _save
    shutil.copy2(eng.path("explore.pkl"), ladder_path)
    _save(st_path, {"state": copy.deepcopy(eng.ST),
                    "ladder_in_stage6": _ladder_in_stage6(workdir)})


def _reset_to_exploration_end(eng):
    """Stage 6 restarts from the state stage 5 left: the engine state and the
    exploration ladder as they were then (accounting kept: GPU seconds, the
    run registry and the restart log)."""
    from .engine import _load, _save
    st_path, ladder_path = (eng.path(f) for f in _EXPLORATION_END)
    if not os.path.exists(st_path):
        raise RuntimeError("sample(rerun=True): this run has no stored end of exploration (it "
                           "predates the record); explore(..., rerun=True) reruns stage 5, "
                           "after which stage 6 can be rerun")
    snap = _load(st_path)
    if snap["ladder_in_stage6"]:
        raise RuntimeError("sample(rerun=True): stage 5's result uses exploration-ladder sweeps "
                           "stored in the stage-6 file (stage 5 was rerun with changed "
                           "discovery rules after stage 6 had started); explore(..., rerun=True) "
                           "reruns stage 5 from the end of warmup")
    cur = eng.ST
    st = snap["state"]
    st["seconds"] = cur.get("seconds", st.get("seconds", 0.0))
    st["runs"] = {**st.get("runs", {}), **cur.get("runs", {})}
    st["restarts"] = list(cur.get("restarts", [])) + [{"stage": "exploration end",
                                                        "settings": {}, "time": time.time()}]
    eng.ST = st
    eng.S = st["settings"]
    shutil.copy2(ladder_path, eng.path("explore.pkl"))
    # ladder sweeps written after stage 5 (a one-set extend_prod continues the ladder in the
    # stage-5 file) go, as when the driver resumes from this checkpoint
    from ...fitting.storage import _truncate
    n_done = int(_load(ladder_path)["state"]["sweep"])
    for p in eng.run_files():
        if os.path.exists(p):
            _truncate(p, "explore", n_done)
    if os.path.exists(eng.path("pipeline_result.pkl")):
        os.remove(eng.path("pipeline_result.pkl"))
    _save(eng.state_path, eng.ST)


def _candidates(eng):
    """Candidate labels, pooled beta = 1 lane states (references) with
    labels, representatives and the readiness record."""
    from .engine import _load
    from string import ascii_uppercase
    S, D, P = eng.S, eng.ST["discovery"], eng.ST["partition"]
    n_sets = int(P["kinetic"][-1]["n_sets"])
    labels = [ascii_uppercase[k % 26] for k in range(n_sets)]
    dres = _load(eng.path(D["file"]))
    burn = int(S["disc_burn"])
    V = np.asarray(dres["V"], float)
    sw = np.arange(burn, len(V), max(1, int(S["pool_stride"])))
    cols = np.flatnonzero(np.asarray(D["lane_slot"]) == D["slots"][-1])
    lab_top = np.asarray(P["leaf_labels_top"])
    run, pi, sl, lab, vv = [], [], [], [], []
    for j, c in enumerate(cols):
        for t in sw:
            k = int(lab_top[t - burn, j])
            if k < 0:
                continue
            run.append(eng.run_name(D["file"]))
            pi.append(int(t))
            sl.append(int(c) + 1)
            lab.append(k)
            vv.append(V[t, c + 1])
    run, pi, sl, lab, vv = (np.asarray(x) for x in (run, pi, sl, lab, vv))
    reps = {}
    for k in range(n_sets):
        m = np.flatnonzero(lab == k)
        if m.size:
            i = m[np.argmax(vv[m])]
            reps[labels[k]] = {"ref": {"run": str(run[i]), "prod_index": int(pi[i]),
                                       "slot": int(sl[i])},
                               "rule": "the candidate's pooled beta = 1 lane state with the "
                                       "highest likelihood"}
    merged = sorted(P.get("collapsed", {}))
    unresolved = P.get("incomplete") or P.get("unvalidated")
    lanes = P["kinetic"][-1].get("lanes_per_set", [])
    conf = eng.ST.get("confirm") or {}
    unchecked = [labels[k] for k, n in enumerate(lanes)
                 if n < S["min_candidate_lanes"] and not conf]
    readiness = {"n_candidates": n_sets, "merged": [f"node {m}" for m in merged],
                 "unresolved": unresolved, "unchecked": unchecked,
                 "n_regions": len(P.get("leaves", [0])), "single": bool(P.get("single"))}
    cand = {"labels": labels, "pool_refs": {"run": run, "prod_index": pi, "slot": sl},
            "pool_label": lab, "representatives": reps}
    return cand, readiness, eng.partition_summary()


def sample(exploration_result, *, config=None, extend_prod=None, rerun=False):
    """Stage 6: region probabilities (restricted calculations where the
    exploration ladder falls short), the combined weighted posterior or an
    explicit conditional result, stability across sampling windows,
    finite-sampling errors and the posterior emulator check.

    ``extend_prod``: explicitly extend a finished calculation by this many
    fresh production sweeps per settled part (the previous result is kept
    under ``revisions/``).

    ``rerun=True``: redo stage 6 even when the inputs match, from the state
    stage 5 left (its engine state and exploration-ladder checkpoint); every
    stage-6 output goes to ``revisions/``.
    """
    _check_previous(exploration_result, ExplorationResult, "sample")
    if rerun and extend_prod:
        raise ValueError("sample: give either rerun=True or extend_prod, not both")
    if exploration_result.assessment and \
            exploration_result.assessment["decision"] == "cannot continue":
        raise RuntimeError("stage 5 cannot continue: " + exploration_result.assessment["reason"])
    cfg = _config(config, exploration_result)
    workdir = exploration_result.workdir
    budget = _Budget(workdir, cfg.basic, 6)
    inputs = {"fingerprint": fingerprint(exploration_result.inputs["fingerprint"],
                                         _section(cfg, "sampling", "uncertainty"))}
    old = _saved(workdir, 6)
    eng = _engine(exploration_result, cfg, budget)
    changed, new = _engine_settings_change(eng, cfg)
    changed6 = changed - _SPLIT_KEYS - _RUN5_KEYS
    if old is not None and old.inputs.get("fingerprint") == inputs["fingerprint"] \
            and old.execution_finished and not extend_prod and not changed6 and not rerun:
        old.config, old._model_result = cfg, exploration_result.model_result
        print("[6/6] the saved stage-6 result matches these inputs: loaded")
        budget.close()
        return old
    _save_exploration_end(eng, workdir, only_if_missing=True)    # runs from before the record
    if rerun:
        _archive(workdir, [6], note="Rerun of stage 6 requested: it restarts from the end of "
                                    "exploration.")
        _reset_to_exploration_end(eng)
        # stage-6 settings from the configuration (also undoes extend_prod increments)
        changed, new = _engine_settings_change(eng, cfg)
        eng.S.update({k: new[k] for k in changed - _SPLIT_KEYS - _RUN5_KEYS})
        eng.save()
    elif changed6 - _UNCERTAINTY_KEYS and "parts" in eng.ST:
        _archive(workdir, [6], copy=True, note=f"Probability rules changed "
                                               f"({sorted(changed6)}): stage 6 reruns.")
        eng.restart("estimate", {k: new[k] for k in changed6})
    elif changed6:
        eng.S.update({k: new[k] for k in changed6})
        if eng.ST["stage"] == "done" and os.path.exists(eng.path("pipeline_result.pkl")):
            eng.ST["stage"] = "combine"
        eng.save()
    if extend_prod:
        _archive(workdir, [6], copy=True, note=f"Explicit extension by {int(extend_prod)} "
                                               "production sweeps per settled part.")
        eng.S["n_prod"] = int(eng.S["n_prod"]) + int(extend_prod)
        for k, p in eng.ST.get("parts", {}).items():
            if p.get("phase") == "done" and p.get("source") in ("ladder", "runs") \
                    and not p.get("skipped") and not p.get("unresolved"):
                p["phase"] = "prod"
                if p.get("runs") and p["source"] == "runs":
                    p["runs"]["phase"] = "prod"
        if eng.ST.get("partition", {}).get("single"):
            eng.S["n_explore"] = int(eng.S["n_explore"]) + int(extend_prod)
            eng.ST["stage"] = "explore"
        elif "parts" in eng.ST:
            eng.ST["stage"] = "estimate"
        if os.path.exists(eng.path("pipeline_result.pkl")):
            os.remove(eng.path("pipeline_result.pkl"))
        eng.save()
    est = eng.run(until="sampling")
    files = [_stage_path(workdir, k) for k in (4, 5, 6)]
    finished = est["status"] == "finished"
    combined = est.get("result") or {}
    windows, emu_check = None, None
    if finished and combined.get("sample_refs") is not None:
        n_w = int(cfg.sampling["uncertainty"]["n_windows"])
        windows = eng.window_estimates([(i + 1) / n_w for i in range(n_w)])
        emu_check = _posterior_emulator_check(exploration_result.model_result, combined, files,
                                              cfg)
    res = FitResult(workdir, cfg, exploration_result.model_result, files, combined, windows,
                    emu_check, status="finished" if finished else "stopped", inputs=inputs,
                    timing={"seconds": time.time() - budget.t0})
    if not finished:
        res.check("sampling", None, f"stopped ({est.get('reason')})")
        res.assessment = _assess("more work needed", f"sampling stopped ({est.get('reason')}); "
                                 "saved and resumable.", "call sample(discovery) again.")
    elif not combined.get("complete"):
        why = combined.get("reason") or combined.get("unresolved_reasons") or \
            combined.get("unresolved")
        res.check("region probabilities", False, f"unresolved: {why}")
        res.assessment = _assess("more work needed", f"relative probabilities unresolved ({why}); "
                                 "only conditional results are available (not a global "
                                 "posterior).", "inspect fit.report(); more sampling or revised "
                                 "rules in sampling.yaml.")
    else:
        warn = combined.get("warnings") or {}
        res.check("region probabilities", True, "computed with bootstrap uncertainty")
        res.check("sampling warnings", None if warn else True,
                  f"{warn}" if warn else "none recorded")
        if emu_check is not None:
            res.check("posterior emulator check", emu_check["passed"],
                      f"max |d ln L| {emu_check['max_abs_dlnL']:.3g} nats on "
                      f"{emu_check['n_states']} posterior states")
        decision = "ready to continue" if res.checks_passed else "more work needed"
        res.assessment = _assess(decision,
                                 "weighted posterior computed" + ("" if res.checks_passed else
                                                                  "; some checks failed or "
                                                                  "remain unassessed (report)"),
                                 "fit.report(); fit.plot_corner(...); fit.export(...)." if
                                 res.checks_passed else
                                 "address the listed checks before using the results for "
                                 "science.")
    res.save()
    budget.close()
    return res


def _posterior_emulator_check(model_result, combined, files, cfg):
    """The emulator against the full model on weighted posterior states."""
    from ...fitting.storage import read_refs
    from ...models.photometry_emulator import validate_photometry_emulator
    model = model_result.model
    emu = getattr(model, "emulator", None)
    if emu is None:
        return None
    v = cfg.sampling["emulator"]["validation"]
    refs = combined["sample_refs"]
    w = np.asarray(combined["sample_weight"], float)
    rng = np.random.default_rng(int(cfg.basic.seed) + 7)
    k = min(int(v["n_posterior_states"]), len(w))
    idx = rng.choice(len(w), k, replace=False, p=w / w.sum())
    th = read_refs(files, {kk: np.asarray(vv)[idx] for kk, vv in refs.items()})
    val = validate_photometry_emulator(emu, model, model_result.observations, model.components,
                                       thetas=th, n_random=0, verbose=False)
    rows = val["thetas"]
    max_ds = np.max(np.stack([r["max_dsigma"] for r in rows]), axis=0)
    dl = np.array([r["dlnL"] for r in rows])
    return {"n_states": int(k), "max_dsigma": max_ds, "dlnL": dl,
            "max_abs_dlnL": float(np.max(np.abs(dl))),
            "passed": bool(np.max(np.abs(dl)) <= float(v["max_posterior_dlnL"])),
            "definition": "per band: max over states of max |image(emu) - image(full)| / sigma; "
                          "dlnL = ln L(emulator) - ln L(full) on the good pixels"}
