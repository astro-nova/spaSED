"""
results.py -- the results of the fitting workflow.

Every stage returns a subclass of :class:`Result`::

    Result
    ├── ModelResult           (1, prepare_model)
    ├── IntegratedResult      (2, fit_integrated)
    ├── InitializationResult  (3, initialize_model)
    ├── OptimizationResult    (optional full-model optimization)
    ├── WarmupResult          (4, warmup: the sampler adapted and frozen)
    └── FitResult             (5, fit: posterior samples and what they support)

The parent owns the shared references (prepared model and observations), the configuration, status, saving and
loading, and the shared plots; these check what the result holds: a single state gives point estimates only,
posterior samples give credible intervals and corner plots, an integrated result offers its one-zone parameters
only. Reports are read-only and can be regenerated after restarting Jupyter.

Each result distinguishes *execution finished* (``status``) from *scientific checks passed* (``checks``) and ends
its report with one line: **ready to continue**, **more work needed** or **cannot continue**, the reason and the
next action. A :class:`FitResult` also assesses each named quantity separately (:mod:`.assessment`): a fit can
support some quantities and leave others unresolved.

Stages 4-5 belong to a *run* (``run="main"`` by default; several runs from different starts or seeds live side by
side in ``workdir/runs/<run>/``); :func:`compare_runs` compares them without pooling.
"""

import os
import pickle
import time
import types

import numpy as np

from .storage import write_tree
from ..utils.stats import weighted_quantile, normalize_weights

__all__ = ["Result", "ModelResult", "IntegratedResult", "InitializationResult", "OptimizationResult",
           "WarmupResult", "FitResult", "load_result", "compare_runs", "STAGE_FILES", "N_STAGES"]

N_STAGES = 5
STAGE_FILES = {1: "01_model", 2: "02_integrated", 3: "03_initialization", 4: "04_warmup", 5: "05_fit"}
STAGE_TITLES = {1: "Model and data", 2: "Integrated SED", 3: "Initialization", 4: "Warmup", 5: "Fit"}
_RUN_RESULT = {4: "warmup.result.pkl", 5: "fit.result.pkl"}


def _versions():
    out = {}
    for mod in ("spased", "numpy", "jax", "dynesty", "h5py"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "?")
        except Exception:          # version metadata only
            out[mod] = None
    return out


def run_dir(workdir, run):
    """The directory of a run's stages 4-5 (sampler checkpoint, records, results)."""
    return os.path.join(workdir, "runs", str(run))


def _stage_path(workdir, stage, ext=".h5", run=None):
    if stage >= 4:
        return os.path.join(run_dir(workdir, run or "main"), STAGE_FILES[stage] + ext)
    return os.path.join(workdir, STAGE_FILES[stage] + ext)


def _restart_path(workdir, stage, run=None):
    if stage >= 4:
        return os.path.join(run_dir(workdir, run or "main"), _RUN_RESULT[stage])
    return os.path.join(workdir, "restart", STAGE_FILES[stage] + ".result.pkl")


def _unpicklable_path(obj, path="result", depth=0, seen=None):
    """Attribute/key path of the innermost object that fails to pickle (for the error message of
    ``Result.save``), or None."""
    seen = set() if seen is None else seen
    if id(obj) in seen or depth > 12:
        return None
    seen.add(id(obj))
    try:
        pickle.dumps(obj)
        return None
    except Exception:
        pass
    if isinstance(obj, (types.ModuleType, type, types.FunctionType)):
        children = []
    elif isinstance(obj, dict):
        children = [(f"{path}[{k!r}]", v) for k, v in obj.items()]
    elif isinstance(obj, (list, tuple, set, frozenset)):
        children = [(f"{path}[{i}]", v) for i, v in enumerate(obj)]
    else:
        try:
            state = obj.__getstate__() if hasattr(obj, "__getstate__") else vars(obj)
        except Exception:
            state = getattr(obj, "__dict__", None)
        if isinstance(state, tuple):
            state = state[0]
        children = ([(f"{path}.{k}", v) for k, v in state.items()] if isinstance(state, dict) else [])
    for p, v in children:
        found = _unpicklable_path(v, p, depth + 1, seen)
        if found:
            return found
    return f"{path} ({type(obj).__module__}.{type(obj).__qualname__})"


class _Unpickler(pickle.Unpickler):
    """Results saved before 2026-12-17 hold a ``PipelineConfig`` of the old ``spased.fitting.config``; it lives in
    :mod:`spased.dev.regional.config` now and is converted to a :class:`~spased.fitting.config.FitConfig` on load."""

    def find_class(self, module, name):
        if module == "spased.fitting.config" and name in ("PipelineConfig", "BasicConfig", "SamplingConfig"):
            module = "spased.dev.regional.config"
        return super().find_class(module, name)


def _upgrade_config(res):
    from .config import FitConfig
    cfg = getattr(res, "config", None)
    if cfg is not None and not isinstance(cfg, FitConfig) and hasattr(cfg, "basic"):
        res.config = FitConfig.from_legacy(cfg)
    return res


def load_result(workdir, stage, run="main"):
    """The saved result of ``stage`` (1-5; stages 4-5 of ``run``) in ``workdir`` (its model and observations are
    restored from the stage-1 files). ``workdir`` may also be a revision folder (``workdir/revisions/rev_*``)."""
    p = _restart_path(workdir, stage, run)
    if not os.path.exists(p) and stage < 4:
        p = os.path.join(workdir, STAGE_FILES[stage] + ".result.pkl")       # a revision folder
    if not os.path.exists(p):
        raise FileNotFoundError(f"no saved stage-{stage} result in {workdir!r}"
                                + (f" (run {run!r})" if stage >= 4 else ""))
    with open(p, "rb") as f:
        res = _Unpickler(f).load()
    res.workdir = workdir
    return _upgrade_config(res)


# ---------------------------------------------------------------------------
# predictions shared by the reports
# ---------------------------------------------------------------------------

def _predictor(model, observations, sps, intrinsic=False):
    """A compiled ``theta -> [band images]`` on the observation grids (or, with ``intrinsic``, the band images on
    the model grid before the PSF)."""
    import jax
    import jax.numpy as jnp
    from ..models.jax_scene_model import jax_predict, _compute_filter_fluxes
    from ..utils.jax_dtype import float_dtype
    model.prepare_obs(observations, sps)
    od, cfm, lay = model._obs_data_cache, model._combined_filter_matrix, model.layout
    if intrinsic:
        ny, nx = lay.grid_shape

        def g(th):
            phot = _compute_filter_fluxes(th, sps, lay, cfm)
            return tuple(phot[:, i].reshape(ny, nx) for i in range(len(od)))
        f = jax.jit(g)
    else:
        f = jax.jit(lambda th: tuple(jax_predict(th, sps, od, lay, cfm)))

    def predict(theta):
        return [np.asarray(x, float) for x in f(jnp.asarray(theta, float_dtype()))]
    return predict


def _chi2(observations, images):
    """Total image chi^2 over the used pixels and their number."""
    c, n = 0.0, 0
    for o, m in zip(observations, images):
        good = np.asarray(o.good, bool)
        r = (np.asarray(o.flux) - m) / np.asarray(o.uncertainty)
        c += float(np.sum(r[good] ** 2))
        n += int(good.sum())
    return c, n


def _footprint_phot(model, observations, images):
    """Model photometry in the integrated footprint (same weights and mask as the observed integrated
    photometry)."""
    from .integrated import footprint_weights
    out = []
    for o, img in zip(observations, images):
        f = footprint_weights(o, model)
        out.append(float(np.sum(f * np.where(np.asarray(o.good, bool), img, 0.0))))
    return np.asarray(out)


def _total_spectrum(model, observations, sps, theta):
    """Observed-frame wavelength [AA] and the summed f_nu [maggies] of every model pixel."""
    model.prepare_obs(observations, sps)
    n = model.layout.n_pix
    return model._weighted_spectrum(np.asarray(theta), sps, np.arange(n), np.ones(n))


def _grid_extent(model):
    from ..plotting._common import _extent
    g = model.pixel_grid
    return _extent(g.shape, g.pixel_scale, getattr(g, "center", (0.0, 0.0)))


def _assess(decision, reason, next_action):
    return {"decision": decision, "reason": reason, "next": next_action}


def _table(rows, index):
    try:
        import pandas as pd
        return pd.DataFrame(rows).set_index(index)
    except ImportError:          # pragma: no cover
        return rows


# ---------------------------------------------------------------------------
# the parent class
# ---------------------------------------------------------------------------

class Result:
    """Parent of every stage result.

    Attributes
    ----------
    stage : int
    status : {"finished", "stopped", "skipped", "failed"}
        Execution status (``"stopped"``: a limit was reached; calling the stage again continues it).
    checks : dict
        ``{name: {"status": "passed" | "failed" | "unassessed", "reason"}}``: the scientific checks, separate from
        the execution status.
    assessment : dict
        ``decision`` (ready to continue / more work needed / cannot continue), ``reason`` and ``next`` action.
    config : FitConfig
    inputs : dict
        Fingerprints of the inputs this result depends on.
    """

    stage = 0
    state_kind = None               # "point", "one_zone", "exploratory", "posterior" or None

    def __init__(self, workdir, config, model_result=None, status="finished", checks=None, assessment=None,
                 timing=None, inputs=None, run=None):
        self.workdir = workdir
        self.config = config
        self._model_result = model_result
        self.status = status
        self.checks = dict(checks or {})
        self.assessment = assessment
        self.timing = dict(timing or {})
        self.inputs = dict(inputs or {})
        self.run = run
        self.created = time.time()
        self.software = _versions()
        self._cache = {}

    # ---- status ---------------------------------------------------------------
    @property
    def execution_finished(self):
        return self.status in ("finished", "skipped")

    @property
    def checks_passed(self):
        """True when every check passed, False if one failed, None if some could not be assessed."""
        st = [c["status"] for c in self.checks.values()]
        if any(s == "failed" for s in st):
            return False
        if any(s != "passed" for s in st):
            return None
        return True

    def check(self, name, passed, reason):
        self.checks[name] = {"status": ("unassessed" if passed is None else "passed" if passed else "failed"),
                             "reason": reason}

    def _title(self):
        run = getattr(self, "run", None)
        return (f"{self.stage}/{N_STAGES} {STAGE_TITLES.get(self.stage, '')}"
                + (f", run {run!r}" if run and self.stage >= 4 else ""))

    def print_assessment(self):
        a = self.assessment or _assess("more work needed", "no assessment recorded", "")
        print(f"[{self._title()}] {a['decision'].upper()}: {a['reason']}"
              + (f" Next: {a['next']}" if a.get("next") else ""))

    def __repr__(self):
        a = self.assessment or {}
        return f"{type(self).__name__}({self._title()}, {self.status}, {a.get('decision', 'unassessed')})"

    # ---- shared references ------------------------------------------------------
    @property
    def model_result(self):
        if self._model_result is None:
            if isinstance(self, ModelResult):
                return self
            self._model_result = load_result(self.workdir, 1)
        return self._model_result

    @property
    def model(self):
        return self.model_result._model

    @property
    def observations(self):
        """The model-grid observations (one per band)."""
        return self.model_result._observations

    @property
    def observation_set(self):
        return self.model_result._obs_set

    @property
    def components(self):
        return self.model.components

    @property
    def spatial_priors(self):
        return self.model.spatial_priors

    def _predict(self, intrinsic=False):
        mr = self.model_result
        key = "predict_intrinsic" if intrinsic else "predict"
        if key not in mr._cache:
            mr._cache[key] = _predictor(self.model, self.observations, self.components, intrinsic)
        return mr._cache[key]

    # ---- persistence --------------------------------------------------------------
    @property
    def path(self):
        return _stage_path(self.workdir, self.stage, run=getattr(self, "run", None))

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_model_result"] = None
        state["_cache"] = {}
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.__dict__.setdefault("run", None)
        self._cache = {}

    def _h5_tree(self):
        """Arrays and metadata written to the stage's HDF5 file (subclasses add)."""
        a = self.assessment or {}
        cfg = self.config
        return {"stage": self.stage, "type": type(self).__name__, "status": self.status, "run": str(self.run),
                "assessment": dict(a), "checks": {k: dict(v) for k, v in self.checks.items()},
                "timing": dict(self.timing), "inputs": dict(self.inputs),
                "created": self.created, "software": dict(self.software),
                "config": {"science": cfg.science.record(), "inference": {"seed": cfg.seed, **cfg.inference.resolved()},
                           "execution": cfg.execution.record()}}

    def save(self):
        """Write the stage's HDF5 record (group ``result``) and the restart pickle; the resolved settings go to
        ``science.resolved.yaml``, ``inference.resolved.yaml`` and ``execution.resolved.yaml``."""
        import h5py
        p = _restart_path(self.workdir, self.stage, getattr(self, "run", None))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with h5py.File(self.path, "a") as f:
            if "result" in f:
                del f["result"]
            write_tree(f.create_group("result"), self._h5_tree())
        tmp = p + ".tmp"
        try:
            with open(tmp, "wb") as fh:
                pickle.dump(self, fh)
        except Exception as err:
            where = _unpicklable_path(self)
            msg = f"{err} (restart pickle of stage {self.stage}" + (f"; at {where}" if where else "") + ")"
            try:
                wrapped = type(err)(msg)
            except Exception:
                wrapped = RuntimeError(msg)
            raise wrapped from err
        os.replace(tmp, p)
        self.config.save(self.workdir)

    # ---- states for the shared plots ----------------------------------------------
    def _states(self, state=None):
        """``(thetas (n, ndim), weights (n,) or None, kind, label)`` of the states this result can show, or None."""
        return None

    def _need(self, kinds, what):
        st = self._states()
        if st is None or st[2] not in kinds:
            have = "no model states" if st is None else f"{st[2]} states"
            need = {"posterior": "posterior samples (stage 5, fit)", "exploratory": "exploratory samples",
                    "one_zone": "an integrated posterior (stage 2)", "point": "a model state"}
            raise ValueError(f"{what} needs {' or '.join(need[k] for k in kinds)}; this {type(self).__name__} "
                             f"has {have}")
        return st

    def plot_maps(self, fields=None, state=None):
        """Spatial maps of the selected fields: values for a point state, median and half the 16-84% width for
        samples (labelled as such)."""
        from ..plotting.images import plot_maps
        th, w, kind, label = self._need(("point", "posterior", "exploratory"), "plot_maps")
        if state is not None and hasattr(self, "_states_named"):
            th, w, kind, label = self._states_named(state)
        model = self.model
        lay = model.layout
        derived = getattr(lay, "derived_names", ())
        default = ([n for n in lay.spatial_names if n in model.theta_index]
                   + [n for n in lay.spatial_names if n in derived])[:4]
        if fields:
            fields = list(fields)
            bad = [n for n in fields if n not in lay.spatial_names]
            if bad:
                raise ValueError(f"{bad} not spatial parameters of this model; spatial: {list(lay.spatial_names)}")
        else:
            fields = list(self.config.science.report_fields or default)
            bad = [n for n in fields if n not in lay.spatial_names]
            if bad:
                print(f"[maps] ScienceConfig.report_fields {bad} are not spatial parameters of this model (spatial: "
                      f"{list(lay.spatial_names)}); default fields shown")
                fields = default
        if not fields:
            print("[maps] this model has no spatial fields: no map page")
            return None
        maps = []
        n_y, n_x = lay.grid_shape
        for name in fields:
            spec = lay.spec(name)
            idx = (model.theta_index[name] if name in model.theta_index else None)
            units = f" [{spec.units}]" if spec.units else ""
            for c in range(spec.n):
                tag = name if spec.n == 1 else f"{name}[{c}]"
                if idx is None and name in getattr(lay, "derived_names", ()):
                    from .quantities import batch_fields
                    from ..models.source_profiles import W_FLOOR
                    bf = batch_fields(model, np.atleast_2d(np.asarray(th, float)))
                    vals = bf[name].reshape(-1, n_y, n_x, spec.n)[..., c]
                    tot = np.asarray(bf[lay.derived_source(name).luminosity], float).reshape(-1, 1, 1)
                    vals = np.where(vals <= tot + np.log10(W_FLOOR) + 1e-3, np.nan, vals)
                elif idx is None:
                    vals = np.asarray(spec.init, float).reshape(n_y, n_x, spec.n)[..., c][None]
                else:
                    vals = np.asarray(th, float)[:, idx].reshape(-1, n_y, n_x, spec.n)[..., c]
                if kind == "point" or len(vals) == 1:
                    maps.append((f"{tag}{units}", vals[-1], None))
                else:
                    q = weighted_quantile(vals.reshape(len(vals), -1), [0.16, 0.5, 0.84], w)
                    maps.append((f"{tag}{units}: median", q[1].reshape(n_y, n_x), None))
                    maps.append((f"{tag}: ½(84%−16%)", (0.5 * (q[2] - q[0])).reshape(n_y, n_x), "cividis"))
        return plot_maps(maps, extent=_grid_extent(model), title=label)

    def plot_thumbnails(self, filters=None, state=None, seed=None):
        """Per band: data, intrinsic model (model grid, before the PSF), model on the observed pixels plus one
        noise draw (``seed``), and ``(data - model) / sigma`` (:func:`spased.plotting.images.plot_model_images`).
        Samples use the median of the predicted images of draws resampled by weight
        (``reporting.n_prediction_draws``; not the image of marginal medians), and add their spread to sigma."""
        from ..plotting.images import plot_model_images
        th, w, kind, label = self._need(("point", "posterior", "exploratory"), "plot_thumbnails")
        if state is not None and hasattr(self, "_states_named"):
            th, w, kind, label = self._states_named(state)
        obs = self.observations
        rep = self.config.inference["reporting"]
        idx = self._draw_indices(len(th), w, rep["n_prediction_draws"])
        pred, pred_int = self._predict(), self._predict(intrinsic=True)
        imgs = [pred(th[i]) for i in idx]
        imgs_int = [pred_int(th[i]) for i in idx]
        preds = [np.stack([im[b] for im in imgs]) for b in range(len(obs))]
        preds_int = [np.stack([im[b] for im in imgs_int]) for b in range(len(obs))]
        source = self.observation_set if self.observation_set is not None else obs
        return plot_model_images(source, preds, preds_int, bands=filters, residual_range=rep["residual_range"],
                                 seed=self.config.seed if seed is None else seed,
                                 title=label + (f" — median of {len(idx)} draws" if len(idx) > 1 else ""))

    def _draw_indices(self, n, w, k):
        """``min(k, n)`` draws with replacement, probability = weight (so the draws are equally weighted)."""
        k = int(k)
        if n <= 1:
            return np.arange(n)
        p = normalize_weights(w, n)
        rng = np.random.default_rng(int(self.config.seed))
        return rng.choice(n, size=min(k, n), replace=True, p=p)

    def plot_sed(self, state=None):
        """The footprint SED: observed integrated photometry (stage-1 inputs), the model spectrum summed over all
        model pixels and the model photometry in the same footprint and mask; a point state gives one curve,
        samples a 16-84% band."""
        from ..plotting.sed import plot_sed_fit
        th, w, kind, label = self._need(("point", "posterior", "exploratory"), "plot_sed")
        if state is not None and hasattr(self, "_states_named"):
            th, w, kind, label = self._states_named(state)
        mr = self.model_result
        obs = self.observations
        idx = self._draw_indices(len(th), w, self.config.inference["reporting"]["n_sed_draws"])
        pred = self._predict()
        specs, phots = [], []
        for i in idx:
            wave, spec = _total_spectrum(self.model, obs, self.components, th[i])
            specs.append(spec)
            phots.append(_footprint_phot(self.model, obs, pred(th[i])))
        specs, phots = np.asarray(specs), np.asarray(phots)
        if len(idx) > 1:
            sq = weighted_quantile(specs, [0.16, 0.5, 0.84], None)
            pq = weighted_quantile(phots, [0.16, 0.5, 0.84], None)
        else:
            sq, pq = specs[:1], phots[:1]
        ip = mr.integrated
        return plot_sed_fit(mr.band_wave, mr.filters, mr.band_names, [b["flux"] for b in ip["bands"]],
                            [b["sigma_floored"] for b in ip["bands"]], spectrum_wave=wave, spectrum_q=sq,
                            phot_q=pq, title=f"{label}: model footprint SED",
                            center_label="median" if len(idx) > 1 else "model")

    def _quantity_values(self, quantities=None):
        from .quantities import resolve_quantities, evaluate_quantities
        th, w, kind, label = self._states()
        qs = resolve_quantities(self.model, quantities or self.config.science.report_quantities, verbose=False)
        return qs, evaluate_quantities(self.model, qs, th), w, kind, label

    def plot_corner(self, parameters=None, pixel=None, quantities=None):
        """Weighted corner plot of the selected physical quantities, or of ``parameters`` in one model ``pixel``
        (``(y, x)``). Needs samples."""
        from ..plotting.samples import plot_corner
        th, w, kind, label = self._need(("posterior", "exploratory"), "plot_corner")
        if parameters is None:
            qs, X, w, kind, label = self._quantity_values(quantities)
            return plot_corner(X, [q.label for q in qs], w, title=label,
                               max_points=self.config.inference["reporting"]["max_corner_points"])
        X, labels = self._pixel_values(th, parameters, pixel)
        return plot_corner(X, labels, w, title=f"{label}: pixel {pixel}")

    def _pixel_values(self, th, parameters, pixel):
        model = self.model
        lay = model.layout
        n_y, n_x = lay.grid_shape
        cols, labels = [], []
        for name in parameters:
            if name not in model.theta_index:
                raise ValueError(f"{name!r} is not a fitted parameter")
            spec = lay.spec(name)
            v = np.asarray(th)[:, model.theta_index[name]]
            if spec.spatial:
                if pixel is None:
                    raise ValueError(f"{name!r} is spatial: give pixel=(y, x)")
                v = v.reshape(-1, n_y, n_x, spec.n)[:, int(pixel[0]), int(pixel[1]), :]
            for c in range(v.shape[1]):
                cols.append(v[:, c])
                labels.append(name if v.shape[1] == 1 else f"{name}[{c}]")
        return np.stack(cols, axis=1), labels

    def plot_spatial_corner(self, parameter, pixel, neighbors):
        """One parameter at ``pixel`` and its ``neighbors`` (``[(y, x), ...]``), with the same sample index in every
        pixel so spatial correlations are kept."""
        from ..plotting.samples import plot_corner
        th, w, kind, label = self._need(("posterior", "exploratory"), "plot_spatial_corner")
        model = self.model
        if parameter not in model.layout.spatial_names:
            raise ValueError(f"{parameter!r} is not a spatial parameter")
        n_y, n_x = model.layout.grid_shape
        spec = model.layout.spec(parameter)
        v = np.asarray(th)[:, model.theta_index[parameter]].reshape(-1, n_y, n_x, spec.n)[..., 0]
        pix = [tuple(pixel)] + [tuple(p) for p in neighbors]
        X = np.stack([v[:, int(y), int(x)] for y, x in pix], axis=1)
        return plot_corner(X, [f"{parameter} {p}" for p in pix], w,
                           title=f"{label}: {parameter} at neighbouring pixels (same draws)")

    def report(self):
        raise NotImplementedError


# ---------------------------------------------------------------------------
# stage 1
# ---------------------------------------------------------------------------

class ModelResult(Result):
    """Stage 1: the prepared data, model and emulator, and the pre-run checks (no fit yet)."""

    stage = 1

    def __init__(self, workdir, config, obs_set, observations, model, integrated, emulator_info, preflight=None,
                 **kw):
        super().__init__(workdir, config, **kw)
        self._obs_set = obs_set
        self._observations = observations
        self._model = model
        self.integrated = integrated
        self.emulator_info = emulator_info
        self.preflight = dict(preflight or {})
        self.band_names = [getattr(o, "name", o.filter_name) for o in observations]
        self.filters = [o._filter for o in observations]
        self.band_wave = np.array([f.wave_effective for f in self.filters])

    def __setstate__(self, state):
        super().__setstate__(state)
        self.__dict__.setdefault("preflight", {})

    def __getstate__(self):
        state = super().__getstate__()
        state["_model_result"] = None
        return state

    @property
    def model_result(self):
        return self

    def model_summary(self):
        """What is fitted, at a glance (:func:`spased.plotting.tables.model_summary`)."""
        from ..plotting.tables import model_summary
        return model_summary(self._model)

    def _h5_tree(self):
        t = super()._h5_tree()
        m = self._model
        g = m.pixel_grid
        t["grid"] = {"n_y": g.n_y, "n_x": g.n_x, "pixel_scale_arcsec": g.pixel_scale,
                     "center": list(getattr(g, "center", (0.0, 0.0)))}
        t["parameters"] = {}
        for name in m.layout.names:
            spec = m.layout.spec(name)
            t["parameters"][name] = {"scope": spec.scope, "n": spec.n, "free": spec.free, "units": spec.units,
                                     "init": np.asarray(spec.init, float),
                                     "prior": repr(getattr(spec.prior, "params", None)) if spec.prior is not None
                                     else "", "prior_type": type(spec.prior).__name__}
        t["parameter_order"] = list(m.layout.free_names)
        t["spatial_priors"] = repr([vars(p) for p in (m.spatial_priors.priors if m.spatial_priors else [])])
        t["components"] = repr(m.components)
        t["wave_support"] = repr(getattr(m, "wave_support", []))
        t["evaluated_parameter_settings"] = repr(getattr(m, "param_settings", None))
        t["preflight"] = {k: (v if isinstance(v, (str, int, float, bool)) else repr(v))
                          for k, v in self.preflight.items()}
        ip = self.integrated
        t["integrated_photometry"] = {
            "band": [b["band"] for b in ip["bands"]], "flux_maggies": [b["flux"] for b in ip["bands"]],
            "sigma_maggies": [b["sigma"] for b in ip["bands"]],
            "sigma_floored_maggies": [b["sigma_floored"] for b in ip["bands"]],
            "masked_share": [b["masked_share"] for b in ip["bands"]],
            "outside_share": [b["outside_share"] for b in ip["bands"]],
            "error_floor": ip["error_floor"], "aperture": dict(ip["aperture"])}
        for k, b in enumerate(ip["bands"]):
            t["integrated_photometry"][f"weights_{k:02d}"] = b["weights"]
        ei = dict(self.emulator_info)
        val = ei.pop("validation", None) or {}
        rnd = val.get("random") or {}
        t["emulator"] = {k: v for k, v in ei.items() if k != "object"}
        if rnd:
            t["emulator"]["validation"] = {
                "reference_maggies": rnd.get("reference"), "emulated_maggies": rnd.get("emulated"),
                "band_noise": rnd.get("band_noise"), "seed": rnd.get("seed"), "definitions": rnd.get("definitions"),
                "states": {k: v for k, v in (rnd.get("states") or {}).items()}}
        return t

    def save(self):
        import h5py
        super().save()
        with h5py.File(self.path, "a") as f:
            if "observations" in f:
                del f["observations"]
            g = f.create_group("observations")
            if self._obs_set is not None:
                self._obs_set.to_hdf5(g)
            for k, o in enumerate(self._observations):
                b = g.create_group(f"model_grid_{k:02d}")
                b.attrs["name"] = str(getattr(o, "name", o.filter_name))
                for key, arr in (("flux_maggies", o.flux), ("uncertainty_maggies", o.uncertainty),
                                 ("uncertainty_before_floor", o.input_uncertainty()),
                                 ("excluded", np.asarray(o.mask, bool)), ("psf_model_grid", o.psf),
                                 ("filter_wavelength", o._filter.wavelength),
                                 ("filter_transmission", o._filter.transmission)):
                    b.create_dataset(key, data=np.asarray(arr), compression="gzip")
                b.attrs["pixel_scale"] = o.pixel_scale
                b.attrs["model_pixel_scale"] = o.model_pixel_scale
                b.attrs["spatial_offset"] = np.asarray(getattr(o, "spatial_offset", (0, 0)), float)
                b.attrs["error_floor"] = float(o.error_floor or 0.0)

    def report(self):
        """The model at a glance, the band mosaic, the observed integrated SED (stage-2 inputs) with bandpasses,
        the emulator's accuracy by band, the parameter table and the pre-run checks."""
        from ..plotting import plot_observations, plot_observed_sed, plot_emulator_histograms, parameter_table, show
        m = self._model
        g = m.pixel_grid
        ip = self.integrated
        lay = m.layout
        z = lay.spec("zred") if "zred" in lay else None
        print(f"[{self._title()}] redshift: "
              + ("free" if z is not None and z.free else
                 f"fixed at {float(np.ravel(z.init)[0]) if z is not None else 0.0:g}")
              + f"; model grid {g.n_y} x {g.n_x} at {g.pixel_scale:g}\"/pix "
              f"({g.n_y * g.pixel_scale:.3g}\" x {g.n_x * g.pixel_scale:.3g}\"); {len(self._observations)} bands; "
              f"{m.ndim} free values")
        show(self.model_summary())
        for rec in getattr(m, "wave_support", None) or []:
            lo, hi = rec["valid_wave"]
            print(f"   {rec['component']} emits nothing outside rest {lo:.1f}-{hi:.0f} AA; band {rec['band']} sees "
                  f"rest {rec['band_rest_wave'][0]:.0f}-{rec['band_rest_wave'][1]:.0f} AA at z = {rec['zred']:g} "
                  f"({100 * rec['response_outside']:.3g}% of its response outside)")
        pf = self.preflight
        if pf:
            print(f"   sampler ({pf.get('sampler')}): reference {pf.get('reference', 'not checked')}")
        figs = []
        if self._obs_set is not None:
            figs.append(plot_observations(self._obs_set)[0, 0].figure)
        figs.append(plot_observed_sed(
            self.band_wave, [b["flux"] for b in ip["bands"]], [b["sigma_floored"] for b in ip["bands"]],
            self.filters, self.band_names,
            title=f"Integrated photometry over the model footprint (stage-2 input; error floor "
                  f"{ip['error_floor']:g} applied once)"))
        ei = self.emulator_info
        if ei.get("mode") == "none":
            print("   emulator: none (the full spectral model is fitted)")
        else:
            rnd = (ei.get("validation") or {}).get("random")
            if rnd and "reference" in rnd:
                req = self.config.inference["emulator"]["validation"]
                fig, _ = plot_emulator_histograms(rnd, ei.get("band_names", self.band_names),
                                                  req["max_p95_relative"], req["max_p95_noise_scaled"])
                figs.append(fig)
                print("   emulator agreement with the full spectral calculation of this package (not the "
                      "uncertainty of the stellar-population physics); states uniform over the prior box")
        show(parameter_table(m))
        self.print_assessment()
        return figs


# ---------------------------------------------------------------------------
# stage 2
# ---------------------------------------------------------------------------

class IntegratedResult(Result):
    """Stage 2: the one-zone (integrated-light) posterior, or a recorded skip."""

    stage = 2
    state_kind = "one_zone"

    def __init__(self, workdir, config, model_result, nested=None, model1=None, observations1=None,
                 approximation=None, forward_model=None, report_draws=None, source="fit", **kw):
        super().__init__(workdir, config, model_result=model_result, **kw)
        self.nested = nested
        self.model1 = model1
        self.observations1 = observations1
        self.approximation = approximation or {}
        self.forward_model = forward_model
        self.report_draws = report_draws or {}
        self.source = source

    @property
    def skipped(self):
        return self.nested is None

    @property
    def weights(self):
        from .integrated import posterior_weights
        return None if self.skipped else posterior_weights(self.nested)

    @property
    def best_index(self):
        from .integrated import select_best_fit
        return None if self.skipped else select_best_fit(self.nested)

    def _states(self, state=None):
        if self.skipped:
            return None
        return np.asarray(self.nested["samples"]), self.weights, "one_zone", "integrated (one-zone) posterior"

    def _h5_tree(self):
        t = super()._h5_tree()
        t["source"] = str(self.source)
        if self.skipped:
            t["skipped"] = True
            return t
        nz = dict(self.nested)
        t["nested"] = {k: v for k, v in nz.items() if k not in ("stop",)}
        t["nested"]["stop"] = dict(nz["stop"])
        t["parameter_order"] = list(self.model1.layout.free_names)
        t["approximation"] = dict(self.approximation)
        t["forward_model"] = str(self.forward_model)
        t["best_fit_index"] = int(self.best_index)
        t["equal_weight_view"] = {"indices": self.report_draws.get("indices"),
                                  "method": "systematic resampling of the posterior weights"}
        t["report_draws"] = {k: v for k, v in self.report_draws.items() if k != "indices"}
        return t

    def plot_maps(self, fields=None, state=None):
        raise ValueError("an integrated (one-zone) result has no spatial maps; use the initialization (stage 3) or "
                         "later results")

    def plot_thumbnails(self, filters=None, state=None, seed=None):
        raise ValueError("an integrated (one-zone) result predicts integrated photometry, not images; use the "
                         "initialization (stage 3) or later results")

    def plot_spatial_corner(self, parameter, pixel, neighbors):
        raise ValueError("a one-zone result has no spatial-pixel uncertainty")

    def plot_corner(self, parameters=None, pixel=None, quantities=None):
        """Weighted corner plot of the one-zone posterior: the selected physical quantities, or one-zone
        ``parameters`` (no ``pixel``)."""
        from ..plotting.samples import plot_corner
        if self.skipped:
            raise ValueError("the integrated fit was skipped: no posterior to plot")
        if pixel is not None:
            raise ValueError("a one-zone result has one zone, not model pixels")
        th, w = np.asarray(self.nested["samples"]), self.weights
        lay = self.model1.layout
        if parameters is None:
            from .quantities import resolve_quantities, evaluate_quantities
            qs = resolve_quantities(self.model1, quantities or self.config.science.report_quantities,
                                    verbose=False)
            X = evaluate_quantities(self.model1, qs, th)
            pr = [self._prior_range(q) for q in qs]
            return plot_corner(X, [q.label for q in qs], w, prior_ranges=pr,
                               markers=self._markers(X, self.best_index), title="integrated (one-zone) posterior")
        cols, labels, pr = [], [], []
        lo, hi = lay.bounds()
        for name in parameters:
            idx = np.arange(self.model1.ndim)[self.model1.theta_index[name]]
            for c, i in enumerate(idx):
                cols.append(th[:, i])
                labels.append(name if len(idx) == 1 else f"{name}[{c}]")
                pr.append((lo[i], hi[i]))
        return plot_corner(np.stack(cols, 1), labels, w, prior_ranges=pr, title="integrated (one-zone) posterior")

    def _markers(self, X, best):
        m = {"maximum-likelihood sample": X[best]}
        sel = self._cache.get("selected_seed_rows")
        if sel is not None and len(sel):
            m["selected starts"] = X[np.asarray(sel, int)]
        return m

    def _prior_range(self, q):
        lay = self.model1.layout
        names = [r for r in q.requires if r in self.model1.theta_index]
        if len(names) == 1 or (q.name == "log_mass_formed" and "logmass" in names):
            n = "logmass" if q.name == "log_mass_formed" else names[0]
            idx = np.arange(self.model1.ndim)[self.model1.theta_index[n]]
            lo, hi = lay.bounds()
            return (float(lo[idx].min()), float(hi[idx].max()))
        return None

    def report(self):
        """Fitted SED with residuals, weighted corner plot of the selected quantities with prior limits, and the
        completion line."""
        from ..plotting.sed import plot_sed_fit
        if self.skipped:
            print(f"[{self._title()}] skipped explicitly (no integrated samples or fit exist); stage 3 needs "
                  "method='custom' or 'configured'")
            self.print_assessment()
            return []
        mr = self.model_result
        rd = self.report_draws
        ip = mr.integrated
        figs = [plot_sed_fit(mr.band_wave, mr.filters, mr.band_names, [b["flux"] for b in ip["bands"]],
                             [b["sigma_floored"] for b in ip["bands"]], spectrum_wave=rd["wave"],
                             spectrum_q=rd["spectrum_q"], phot_q=rd["phot_q"],
                             title=f"Integrated SED: posterior median spectrum and 16–84% band "
                                   f"({len(rd['indices'])} weighted draws; photometry from each draw)")]
        figs.append(self.plot_corner())
        st = self.nested["stop"]
        chi2 = rd.get("chi2_median")
        print(f"[{self._title()}] "
              + ("stopping requirement met" if st["met"] else f"stopped at a limit ({st['reason']})")
              + f": remaining dlogz {st['dlogz_achieved']:.3g} (requirement {st['dlogz_requested']:g}); "
              f"{st['ncall']} likelihood evaluations, {st['seconds'] / 60:.1f} min; ln Z = "
              f"{self.nested['logz'][-1]:.2f} ± {self.nested['logzerr'][-1]:.2f}; forward model: {self.forward_model}"
              + (f"; chi² of the median photometry {chi2:.1f} over {len(mr.band_names)} bands (not a reduced chi²)"
                 if chi2 is not None else ""))
        for name, a in self.approximation.items():
            print(f"   one-zone prior of {name}: {a['prior']} ({a['source']})")
        print("   The integrated fit is a model check and a source of starting values; its evidence does not weight "
              "spatial solutions.")
        self.print_assessment()
        return figs


# ---------------------------------------------------------------------------
# stage 3
# ---------------------------------------------------------------------------

class InitializationResult(Result):
    """Stage 3: the starting state(s), before and after refinement, with their provenance. Starts are ordered by
    their log posterior after refinement (ascending): ``best_start`` is the highest."""

    stage = 3
    state_kind = "point"

    def __init__(self, workdir, config, model_result, method, original, adjusted, outcomes, selection, refined,
                 lnp_before=None, lnp_after=None, **kw):
        super().__init__(workdir, config, model_result=model_result, **kw)
        self.method = method
        self.original = np.atleast_2d(np.asarray(original, float))
        self.adjusted = np.atleast_2d(np.asarray(adjusted, float))
        self.outcomes = list(outcomes)
        self.selection = dict(selection)
        self.refined = bool(refined)
        self.lnp_before = None if lnp_before is None else np.asarray(lnp_before, float)
        self.lnp_after = None if lnp_after is None else np.asarray(lnp_after, float)

    @property
    def starts(self):
        """Every start ``(n_starts, ndim)`` (after refinement), ordered by log posterior, highest last."""
        return self.adjusted

    @property
    def best_index(self):
        """Index into :attr:`starts` of the highest-posterior start."""
        if self.lnp_after is None or not np.isfinite(self.lnp_after).any():
            return len(self.adjusted) - 1
        return int(np.nanargmax(self.lnp_after))

    @property
    def best_start(self):
        return self.adjusted[self.best_index]

    def start(self, which="best"):
        """The start ``which`` ("best" or an index into :attr:`starts`) and its index."""
        if isinstance(which, str):
            if which != "best":
                raise ValueError("start: 'best' or an index into the initialization's starts")
            k = self.best_index
        else:
            k = int(which)
            if not -len(self.adjusted) <= k < len(self.adjusted):
                raise ValueError(f"start {k}: the initialization has {len(self.adjusted)} start(s)")
            k %= len(self.adjusted)
        return self.adjusted[k], k

    def _states(self, state=None):
        return self._states_named(state)

    def _states_named(self, state=None):
        if state in (None, "adjusted", "after_refinement"):
            lab = ("refined initialization (best start)" if self.refined
                   else "initialization (supplied values, no refinement; best start)")
            return self.best_start[None], None, "point", lab
        if state == "before_refinement":
            return self.original[self.best_index][None], None, "point", "initialization before refinement"
        if isinstance(state, (int, np.integer)):
            th, k = self.start(int(state))
            return th[None], None, "point", f"start {k}"
        raise ValueError("state must be 'adjusted', 'before_refinement' or a start index")

    def _h5_tree(self):
        t = super()._h5_tree()
        t["method"] = self.method
        t["refine_amplitudes"] = self.refined
        t["parameter_order"] = list(self.model.layout.free_names)
        t["original_states"] = self.original
        t["adjusted_states"] = self.adjusted
        t["lnp_before"] = self.lnp_before
        t["lnp_after"] = self.lnp_after
        t["selection"] = dict(self.selection)
        t["outcomes"] = {f"start_{k}": dict(o) for k, o in enumerate(self.outcomes)}
        return t

    def report(self):
        """Refined maps, the best start against the data, the footprint SED, and every start's refinement
        outcome."""
        figs = [self.plot_maps(), self.plot_thumbnails(), self.plot_sed()]
        sel = self.selection
        print(f"[{self._title()}] method {self.method!r}; {len(self.adjusted)} start(s), best: start "
              f"{self.best_index}" + (f"; integrated sample {sel.get('sample_ids')} ({sel.get('criterion')})"
                                      if sel.get("sample_ids") is not None else ""))
        for k, o in enumerate(self.outcomes):
            if not self.refined:
                print(f"   start {k}: no refinement (supplied values kept)")
                continue
            print(f"   start {k}: refinement of {', '.join(o['fields']) or 'no fields'}: "
                  + ("converged" if o["success"] and not o["capped"] else
                     "ITERATION LIMIT REACHED" if o["capped"] else "DID NOT CONVERGE")
                  + f" ({o['message']}; {o['nit']} iterations, {o['seconds']:.0f} s); "
                  f"ln P {o['lnp_before']:.1f} -> {o['lnp_after']:.1f}"
                  + (f"; {len(o['moved_inside'])} value(s) moved just inside a prior bound"
                     if o["moved_inside"] else ""))
        print("   Starting values, not posterior constraints: no uncertainties at this stage.")
        self.print_assessment()
        return figs


class OptimizationResult(Result):
    """An optional full-model optimization (a point estimate, never posterior samples)."""

    stage = 3
    state_kind = "point"

    def __init__(self, workdir, config, model_result, theta, objective, termination, lnp, **kw):
        super().__init__(workdir, config, model_result=model_result, **kw)
        self.theta = np.asarray(theta, float)
        self.objective = objective
        self.termination = termination
        self.lnp = lnp

    @property
    def path(self):
        return os.path.join(self.workdir, "03b_optimization.h5")

    def _states(self, state=None):
        return self.theta[None], None, "point", f"optimum of {self.objective}"

    def _h5_tree(self):
        t = super()._h5_tree()
        t.update(theta=self.theta, objective=self.objective, termination=self.termination, lnp=self.lnp)
        return t

    def save(self):
        import h5py
        with h5py.File(self.path, "a") as f:
            if "result" in f:
                del f["result"]
            write_tree(f.create_group("result"), self._h5_tree())

    def report(self):
        figs = [self.plot_maps(), self.plot_thumbnails()]
        print(f"[optimization] objective: {self.objective}; termination: {self.termination}; ln P = {self.lnp:.2f}. "
              "A point estimate: no posterior corner plot.")
        return figs


# ---------------------------------------------------------------------------
# stage 4: warmup
# ---------------------------------------------------------------------------

class WarmupResult(Result):
    """Stage 4: the sampler adapted from one start and frozen (ladder, metrics, step distributions), with what
    the adaptation looked like, so it can be inspected before production.

    Attributes: ``method`` (the sampler), ``run``, ``start_index`` / ``start`` (the start used), ``quantity_names``
    (the quantities the run records), ``summary`` (the sampler's warmup summary: rounds, ladder, traces) and
    ``final_state`` (the beta = 1 state at the freeze)."""

    stage = 4
    state_kind = "point"

    def __init__(self, workdir, config, model_result, run, method, start_index, start, quantity_names, summary,
                 final_state, cost, **kw):
        super().__init__(workdir, config, model_result=model_result, run=run, **kw)
        self.method = method
        self.start_index = start_index
        self.start = np.asarray(start, float)
        self.quantity_names = list(quantity_names)
        self.summary = dict(summary or {})
        self.final_state = None if final_state is None else np.asarray(final_state, float)
        self.cost = dict(cost or {})

    @property
    def frozen(self):
        return bool(self.summary.get("frozen"))

    def _states(self, state=None):
        if self.final_state is None:
            return None
        return (self.final_state[None], None, "point",
                f"beta = 1 state at the end of warmup ({self.method}, run {self.run!r})")

    def _h5_tree(self):
        t = super()._h5_tree()
        s = self.summary
        t["method"] = self.method
        t["start_index"] = int(self.start_index)
        t["start"] = self.start
        t["quantity_names"] = list(self.quantity_names)
        t["final_state"] = self.final_state if self.final_state is not None else np.zeros(0)
        t["summary"] = {"rounds": repr(s.get("rounds")), "frozen": bool(s.get("frozen")), "N": s.get("N"),
                        "betas": np.asarray(s.get("betas", [])), "Lambda": s.get("Lambda"),
                        "hours": s.get("hours")}
        t["cost"] = dict(self.cost)
        return t

    def rounds_table(self):
        """The adaptation rounds: rungs, Lambda, median local acceptance, energy divergences and cap rejections,
        minutes."""
        rows = []
        for r in self.summary.get("rounds", []):
            rows.append({"round": r["round"], "rungs N": r["N"], "next N": r.get("N_next"),
                         "Lambda": r.get("Lambda"), "median acceptance": r.get("acceptance_median"),
                         "energy divergences": r.get("energy_divergence"), "cap rejections": r.get("cap_rejection"),
                         "minutes": r.get("minutes"), "metric builds [min]": r.get("build_minutes"),
                         "metric fallbacks": r.get("metric_fallbacks"),
                         "note": "frozen here (pilot half)" if r.get("pilot_only") else ""})
        return _table(rows, "round")

    def plot_traces(self, quantities=None):
        """The beta = 1 traces of the recorded quantities and summaries through every warmup round (dotted lines:
        round boundaries, where ladder, metrics and steps change). Adaptation, not posterior constraints."""
        from ..plotting.samples import plot_traces
        tr = self.summary.get("warmup_traces") or {}
        names = list(quantities or self.quantity_names) + ["V"]
        names = [n for n in names if n in tr]
        if not names:
            print("[warmup] no per-sweep warmup records (ExecutionConfig.record_warmup=False)")
            return None
        n = len(tr[names[0]])
        lens = self.summary.get("warmup_round_lengths") or []
        marks = list(np.cumsum(lens)[:-1]) if lens else None
        return plot_traces(np.arange(n), np.stack([tr[k] for k in names], 1), names, marks=marks,
                           xlabel="warmup sweep", title=f"Warmup at beta = 1 ({self.method}, run {self.run!r}): "
                                                         "adaptation, not posterior constraints")

    def plot_ladder(self):
        """The rungs and Lambda per round, and the last full round's ladder with its pair rejection and local
        acceptance (the frozen ladder was respaced from these)."""
        from ..plotting.diagnostics import plot_ladder, plot_rounds
        rounds = self.summary.get("rounds", [])
        last = self.summary.get("last_round") or {}
        figs = [plot_rounds(rounds, title="Warmup rounds")]
        if last:
            figs.append(plot_ladder(last["betas"], last["rejection"], last["local_acceptance"],
                                    title=f"Round {last['round']}: ladder, pair rejection and acceptance (the "
                                          f"frozen ladder of {self.summary.get('N')} rungs was respaced from it)"))
        return figs

    def report(self):
        """The adaptation: rounds table, traces of the quantities at beta = 1 through warmup, the ladder, the
        beta = 1 state at the freeze (maps, images, SED), the measured cost, and the assessment."""
        from ..plotting import show
        s = self.summary
        print(f"[{self._title()}] sampler {self.method}; start {self.start_index}; "
              + (f"frozen: N {s.get('N')} rungs" if self.frozen else "NOT frozen yet (stopped; call warmup again)")
              + (f", Lambda {s['Lambda']:.2f} (last full round)" if s.get("Lambda") is not None else "")
              + f"; {s.get('hours', 0.0):.2f} h of sampler time")
        show(self.rounds_table())
        figs = [self.plot_traces()] + self.plot_ladder()
        if self.final_state is not None:
            figs += [self.plot_maps(), self.plot_thumbnails(), self.plot_sed()]
        if self.cost:
            print("   cost: " + "; ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}"
                                          for k, v in self.cost.items()))
        print("   Warmup readiness (whether the adaptation had settled before the freeze) is not assessed "
              "automatically: read the traces above (a trend into the last round means the frozen settings were "
              "learned from states still relaxing).")
        self.print_assessment()
        return [f for f in figs if f is not None]


# ---------------------------------------------------------------------------
# stage 5: fit
# ---------------------------------------------------------------------------

class FitResult(Result):
    """Stage 5: posterior samples of one run and what they support, quantity by quantity.

    ``samples()`` gives the :class:`~spased.inference.samples.SampleSet` (read from the run's records);
    ``quantity_table()`` the per-quantity assessment (median, 16-84%, effective sample size, resolved or not);
    ``export()`` arrays for papers; ``report()`` all of it with maps, images, the SED and the sampler's own
    diagnostics."""

    stage = 5
    state_kind = "posterior"

    def __init__(self, workdir, config, model_result, run, method, quantity_names, rows, diagnostics,
                 emulator_check, production, sample_digest=None, **kw):
        super().__init__(workdir, config, model_result=model_result, run=run, **kw)
        self.sample_digest = sample_digest
        self.method = method
        self.quantity_names = list(quantity_names)
        self.rows = list(rows)
        self.diagnostics = dict(diagnostics or {})
        self.emulator_check = emulator_check
        self.production = dict(production or {})

    # ---- samples --------------------------------------------------------------
    def samples(self):
        """The posterior states this result describes (:class:`~spased.inference.samples.SampleSet`), read once from the
        run's records: the first ``production["sweeps"]`` sweeps, also when the run was extended since. An error when
        the records are incomplete or the run was restarted since; None without the run's files."""
        if "samples" not in self._cache:
            from ..inference.backends import get_backend
            b = get_backend(self.method)
            st = b.state(run_dir(self.workdir, self.run))
            s = None if st is None else b.sample_set(st)
            n = int(self.production.get("sweeps") or 0)
            if st is not None and n:
                have = 0 if s is None else s.n_sweeps
                where = run_dir(self.workdir, self.run)
                if have < n:
                    raise RuntimeError(f"run {self.run!r}: this result describes {n} production sweeps, {where} holds {have}. "
                                       "If the folder was copied, copy its records file (*.records.h5) too; if the run was "
                                       "restarted, its earlier files are in revisions/")
                s = s.first(n)
                old = getattr(self, "sample_digest", None)          # results saved before 2026-12-23 have none
                if old is not None and s.digest() != old:
                    raise RuntimeError(f"run {self.run!r} was restarted since this result was made: {where} holds another "
                                       "chain. The earlier files are in revisions/ (load_result on that folder)")
            self._cache["samples"] = s
        return self._cache["samples"]

    def _states(self, state=None):
        s = self.samples()
        if s is None or not len(s):
            return None
        bad = [r["quantity"] for r in self.rows if not r["resolved"] and r["quantity"] != "V"]
        return (np.asarray(s.theta, float), s.weight, "posterior",
                f"{self.method} posterior, run {self.run!r}"
                + (f" (UNRESOLVED: {', '.join(bad)})" if bad else ""))

    def quantity_table(self):
        """Per quantity: median and 16-84% interval, effective sample size, the largest autocorrelation time in
        sweeps, resolved or not (and why), and where the values come from."""
        rows = []
        for r in self.rows:
            rows.append({"quantity": r["quantity"], "units": r["units"], "median": r["median"], "16%": r["q16"],
                         "84%": r["q84"], "ESS": r["ess"], "tau [sweeps]": r["tau_sweeps"],
                         "assessment": "resolved" if r["resolved"] else f"UNRESOLVED: {r['reason']}",
                         "values from": r["source"]})
        return _table(rows, "quantity")

    def export(self, quantities=None, equal_weight=False, n=None, seed=0):
        """Posterior samples for a paper table or another package: ``{"theta", "weight", "sweep",
        "parameter_order", "quantities", "provenance"}``. ``equal_weight``: a resample of ``n`` draws (weights
        only; equal-weight samples are returned as they are)."""
        from .quantities import resolve_quantities, evaluate_quantities
        s = self.samples()
        if s is None:
            raise ValueError("export: no samples")
        th = np.asarray(s.theta)
        out = {"theta": th, "weight": s.weight, "sweep": s.sweep,
               "parameter_order": list(self.model.layout.free_names), "provenance": dict(s.provenance),
               "assessment": {r["quantity"]: ("resolved" if r["resolved"] else "unresolved") for r in self.rows}}
        if quantities is not None:
            qs = resolve_quantities(self.model, quantities, verbose=False)
            out["quantities"] = {q.name: v for q, v in zip(qs, evaluate_quantities(self.model, qs, th).T)}
        if equal_weight and s.weight is not None:
            rng = np.random.default_rng(seed)
            n = int(n or len(th))
            idx = rng.choice(len(th), n, replace=True, p=normalize_weights(s.weight, len(th)))
            out["theta"], out["sweep"], out["weight"] = th[idx], s.sweep[idx], np.full(n, 1.0 / n)
            if "quantities" in out:
                out["quantities"] = {k: v[idx] for k, v in out["quantities"].items()}
            out["draw_index"] = idx
        return out

    def plot_traces(self, quantities=None):
        """Production traces at beta = 1 of the recorded quantities and V (every sweep)."""
        from ..plotting.samples import plot_traces
        s = self.samples()
        names = [n for n in list(quantities or self.quantity_names) + ["V"] if s is not None and n in s.traces]
        if not names:
            return None
        return plot_traces(s.trace_sweep, np.stack([s.traces[k] for k in names], 1), names, series=s.trace_chain,
                           xlabel="production sweep", title=f"Production at beta = 1 ({self.method}, run {self.run!r})")

    def _h5_tree(self):
        t = super()._h5_tree()
        t["method"] = self.method
        t["quantity_names"] = list(self.quantity_names)
        t["assessment_by_quantity"] = {r["quantity"]: {k: v for k, v in r.items() if k != "quantity"}
                                       for r in self.rows}
        t["production"] = dict(self.production)
        t["emulator_posterior_check"] = repr(self.emulator_check)
        t["records"] = {"note": "states and per-sweep traces are in the run's sampler records "
                                f"(runs/{self.run}/); FitResult.samples() reads them"}
        return t

    def report(self):
        """The overall status line, the per-quantity table, the corner plot, the median and uncertainty maps,
        posterior-predicted images and SED, production traces, the sampler's diagnostics, and the assessment."""
        from ..plotting import show
        p = self.production
        bad = [r["quantity"] for r in self.rows if not r["resolved"] and r["quantity"] != "V"]
        head = ("SAMPLING FINISHED" if self.execution_finished else "SAMPLING STOPPED (resumable)")
        print(f"[{self._title()}] {head} — {p.get('sweeps', '?')} production sweeps"
              + (f" of {p['chains']} chains, after {p.get('exploration_sweeps')} exploring sweeps" if p.get("chains") else "")
              + (f" across {p.get('temperatures')} temperatures" if p.get("temperatures") else "")
              + f", {p.get('hours', 0.0):.2f} h in all; "
              + (f"{len(bad)} of {len([r for r in self.rows if r['quantity'] != 'V'])} quantities unresolved "
                 f"({', '.join(bad)})" if bad else "every reported quantity resolved"))
        show(self.quantity_table())
        print("   16–84%: the posterior interval; ESS from the largest autocorrelation-time estimate; "
              "'unresolved': the estimators' window is shorter than the correlation they measure (the ESS is then "
              "an upper bound). How many effective samples a science question needs is your call.")
        figs = []
        if self._states() is not None:
            figs.append(self.plot_corner())
            figs += [self.plot_maps(), self.plot_thumbnails(), self.plot_sed()]
        figs.append(self.plot_traces())
        d = self.diagnostics
        if d:
            print(f"   sampler: round trips {d.get('round_trips')}, Lambda {d.get('Lambda', np.nan):.2f}, energy "
                  f"divergences {d.get('energy_div', np.nan):.2%}, cap rejections {d.get('cap', np.nan):.2%}"
                  + (f"; {int(np.sum(np.asarray(d['origin_final']) == 0))} rungs still descend from the start"
                     if d.get("origin_final") is not None else ""))
        if d.get("chains"):
            c = d["chains"]
            print(f"   chains at beta = 1: {c['n_chains']} x {c['sweeps']} sweeps, {c['hours']:.2f} h; acceptance {c['acceptance']:.2f} "
                  f"(lowest chain {c['acceptance_lowest']:.2f}), energy divergences {c['energy_div']:.2%}, cap rejections {c['cap']:.2%}")
        ec = self.emulator_check
        if ec is not None:
            print(f"   emulator on {ec['n_states']} posterior states: worst |Δ|/σ per band "
                  f"{np.round(ec['max_dsigma'], 3).tolist()}; |Δ ln L| max {ec['max_abs_dlnL']:.3g} "
                  f"({'within' if ec['passed'] else 'BEYOND'} the requirement)")
        self.print_assessment()
        return [f for f in figs if f is not None]


def compare_runs(fits, quantities=None):
    """Independent runs side by side, quantity by quantity: each run's median [16, 84] and ESS, and for every run
    after the first the shift of its median from the first run's in units of the first run's half-width ``d``,
    with its rough Monte Carlo standard deviation ``1.25 sqrt(1/ESS_1 + 1/ESS_k)``. The runs are never pooled:
    agreement does not prove completeness, disagreement does not establish distinct modes."""
    if len(fits) < 2:
        raise ValueError("compare_runs: give at least two FitResults")
    names = list(quantities or fits[0].quantity_names) + ["V"]
    rows = []
    base = {r["quantity"]: r for r in fits[0].rows}
    for name in names:
        if name not in base:
            continue
        b = base[name]
        hw = 0.5 * (b["q84"] - b["q16"])
        row = {"quantity": name, f"{fits[0].run}": f"{b['median']:.4g} [{b['q16']:.4g}, {b['q84']:.4g}]",
               f"{fits[0].run} ESS": b["ess"]}
        for f in fits[1:]:
            r = {x["quantity"]: x for x in f.rows}.get(name)
            if r is None:
                continue
            d = (r["median"] - b["median"]) / hw if hw > 0 else np.nan
            row[f"{f.run}"] = f"{r['median']:.4g} [{r['q16']:.4g}, {r['q84']:.4g}]"
            row[f"{f.run} ESS"] = r["ess"]
            row[f"{f.run} d"] = d
            row[f"{f.run} MC sd of d"] = 1.25 * np.sqrt(1.0 / b["ess"] + 1.0 / r["ess"]) if (
                b["ess"] and r["ess"]) else np.nan
        rows.append(row)
    return _table(rows, "quantity")
