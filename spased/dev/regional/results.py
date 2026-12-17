"""
FROZEN COPY (2026-12-17) of the old six-stage pipeline (stages 4-6: warmup / explore / sample on the
regional replica-exchange engine), kept so its tests and stored workdirs stay usable. Not maintained; the
workflow is spased.fitting (prepare_model, fit_integrated, initialize_model, warmup, fit).

results.py -- the results of the six pipeline stages.

Every stage returns a subclass of :class:`Result`::

    Result
    ├── ModelResult           (stage 1, prepare_model)
    ├── IntegratedResult      (stage 2, fit_integrated)
    ├── InitializationResult  (stage 3, initialize_model)
    ├── OptimizationResult    (optional full-model optimization)
    ├── WarmupResult          (stage 4, warmup)
    ├── ExplorationResult     (stage 5, explore)
    └── FitResult             (stage 6, sample)

The parent owns the shared references (prepared model and observations),
configuration, status, saving and loading, and the shared plotting methods;
these check what the result holds: a single state gives point estimates
only, eligible weighted posterior samples give credible intervals and corner
plots, exploration samples are labelled exploratory/conditional, and an
integrated result offers its one-zone parameters only. Reports are
read-only and can be regenerated after restarting Jupyter.

Each result distinguishes *execution finished* (``status``) from
*scientific checks passed* (``checks``) and ends its report with one line:
**ready to continue**, **more work needed** or **cannot continue**, the
reason and the next action.
"""

import os
import pickle
import time
import types

import numpy as np

from ...fitting.storage import write_tree, read_refs, read_top
from ...utils.stats import weighted_quantile, normalize_weights

__all__ = ["Result", "ModelResult", "IntegratedResult", "InitializationResult",
           "OptimizationResult", "WarmupResult", "ExplorationResult", "FitResult",
           "load_result", "STAGE_FILES"]

STAGE_FILES = {1: "01_model", 2: "02_integrated", 3: "03_initialization", 4: "04_warmup",
               5: "05_exploration", 6: "06_sampling"}
STAGE_TITLES = {1: "Model and data", 2: "Integrated SED", 3: "Spatial initialization",
                4: "Warmup", 5: "Exploration", 6: "Sampling & results"}


def _versions():
    out = {}
    for mod in ("spased", "numpy", "jax", "dynesty", "h5py"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "?")
        except Exception:          # version metadata only
            out[mod] = None
    return out


def _stage_path(workdir, stage, ext=".h5"):
    return os.path.join(workdir, STAGE_FILES[stage] + ext)


def _restart_path(workdir, stage):
    return os.path.join(workdir, "restart", STAGE_FILES[stage] + ".result.pkl")


def _unpicklable_path(obj, path="result", depth=0, seen=None):
    """Attribute/key path of the innermost object that fails to pickle (for the
    error message of ``Result.save``), or None."""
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
        children = []                       # a leaf: report it, don't search inside
    elif isinstance(obj, dict):
        children = [(f"{path}[{k!r}]", v) for k, v in obj.items()]
    elif isinstance(obj, (list, tuple, set, frozenset)):
        children = [(f"{path}[{i}]", v) for i, v in enumerate(obj)]
    else:
        try:
            state = obj.__getstate__() if hasattr(obj, "__getstate__") else vars(obj)
        except Exception:
            state = getattr(obj, "__dict__", None)
        if isinstance(state, tuple):        # (dict, slots) form
            state = state[0]
        children = ([(f"{path}.{k}", v) for k, v in state.items()]
                    if isinstance(state, dict) else [])
    for p, v in children:
        found = _unpicklable_path(v, p, depth + 1, seen)
        if found:
            return found
    return f"{path} ({type(obj).__module__}.{type(obj).__qualname__})"


def load_result(workdir, stage):
    """The saved result of ``stage`` (1-6) in ``workdir`` (its model and
    observations are restored from the stage-1 files). ``workdir`` may also
    be a revision folder (``workdir/revisions/rev_*``), which keeps the
    result files at its top level."""
    p = _restart_path(workdir, stage)
    if not os.path.exists(p):
        p = os.path.join(workdir, STAGE_FILES[stage] + ".result.pkl")       # a revision folder
    if not os.path.exists(p):
        raise FileNotFoundError(f"no saved stage-{stage} result in {workdir!r}")
    with open(p, "rb") as f:
        res = _RegionalUnpickler(f).load()
    res.workdir = workdir
    return res


class _RegionalUnpickler(pickle.Unpickler):
    """Results saved before 2026-12-17 name the classes of spased.fitting.{results, config}; they live here now."""

    def find_class(self, module, name):
        if module in ("spased.fitting.results", "spased.fitting.config"):
            module = "spased.dev.regional." + module.rsplit(".", 1)[1]
        return super().find_class(module, name)


# ---------------------------------------------------------------------------
# predictions shared by the reports
# ---------------------------------------------------------------------------

def _predictor(model, observations, sps, intrinsic=False):
    """A compiled ``theta -> [band images]`` on the observation grids (or, with
    ``intrinsic``, the band images on the model grid before the PSF)."""
    import jax
    import jax.numpy as jnp
    from ...models.jax_scene_model import jax_predict, _compute_filter_fluxes
    from ...utils.jax_dtype import float_dtype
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
    """Model photometry in the integrated footprint (same weights and mask as
    the observed integrated photometry)."""
    from ...fitting.integrated import footprint_weights
    out = []
    for o, img in zip(observations, images):
        f = footprint_weights(o, model)
        out.append(float(np.sum(f * np.where(np.asarray(o.good, bool), img, 0.0))))
    return np.asarray(out)


def _total_spectrum(model, observations, sps, theta):
    """Observed-frame wavelength [AA] and the summed f_nu [maggies] of every
    model pixel (the intrinsic footprint spectrum)."""
    model.prepare_obs(observations, sps)
    n = model.layout.n_pix
    return model._weighted_spectrum(np.asarray(theta), sps, np.arange(n), np.ones(n))


def _grid_extent(model):
    from ...plotting._common import _extent
    g = model.pixel_grid
    return _extent(g.shape, g.pixel_scale, getattr(g, "center", (0.0, 0.0)))


def _assess(decision, reason, next_action):
    return {"decision": decision, "reason": reason, "next": next_action}


# ---------------------------------------------------------------------------
# the parent class
# ---------------------------------------------------------------------------

class Result:
    """Parent of every stage result.

    Attributes
    ----------
    stage : int
    status : {"finished", "stopped", "skipped", "failed"}
        Execution status (``"stopped"``: a limit was reached; calling the
        stage again continues it).
    checks : dict
        ``{name: {"status": "passed" | "failed" | "unassessed", "reason"}}``:
        the scientific checks, separate from the execution status.
    assessment : dict
        ``decision`` (ready to continue / more work needed / cannot continue),
        ``reason`` and ``next`` action.
    config : PipelineConfig
    inputs : dict
        Fingerprints of the inputs this result depends on.
    """

    stage = 0
    state_kind = None               # "point", "one_zone", "exploratory", "posterior" or None

    def __init__(self, workdir, config, model_result=None, status="finished", checks=None,
                 assessment=None, timing=None, inputs=None):
        self.workdir = workdir
        self.config = config
        self._model_result = model_result
        self.status = status
        self.checks = dict(checks or {})
        self.assessment = assessment
        self.timing = dict(timing or {})
        self.inputs = dict(inputs or {})
        self.created = time.time()
        self.software = _versions()
        self._cache = {}

    # ---- status ---------------------------------------------------------------
    @property
    def execution_finished(self):
        return self.status in ("finished", "skipped")

    @property
    def checks_passed(self):
        """True when every check passed, False if one failed, None if some
        could not be assessed."""
        st = [c["status"] for c in self.checks.values()]
        if any(s == "failed" for s in st):
            return False
        if any(s != "passed" for s in st):
            return None
        return True

    def check(self, name, passed, reason):
        self.checks[name] = {"status": ("unassessed" if passed is None else
                                        "passed" if passed else "failed"), "reason": reason}

    def print_assessment(self):
        a = self.assessment or _assess("more work needed", "no assessment recorded", "")
        print(f"[{self.stage}/6 {STAGE_TITLES.get(self.stage, '')}] {a['decision'].upper()}: "
              f"{a['reason']}" + (f" Next: {a['next']}" if a.get("next") else ""))

    def __repr__(self):
        a = self.assessment or {}
        return (f"{type(self).__name__}(stage {self.stage}, {self.status}, "
                f"{a.get('decision', 'unassessed')})")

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
            mr._cache[key] = _predictor(self.model, self.observations, self.components,
                                        intrinsic)
        return mr._cache[key]

    # ---- persistence --------------------------------------------------------------
    @property
    def path(self):
        return _stage_path(self.workdir, self.stage)

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_model_result"] = None
        state["_cache"] = {}
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._cache = {}

    def _h5_tree(self):
        """Arrays and metadata written to the stage's HDF5 file (subclasses add)."""
        a = self.assessment or {}
        return {"stage": self.stage, "type": type(self).__name__, "status": self.status,
                "assessment": dict(a), "checks": {k: dict(v) for k, v in self.checks.items()},
                "timing": dict(self.timing), "inputs": dict(self.inputs),
                "created": self.created, "software": dict(self.software),
                "config": {"basic": self.config.basic.record(),
                           "sampling": self.config.sampling.resolved()}}

    def save(self):
        """Write the stage's HDF5 record (group ``result``) and the restart
        pickle; the resolved settings go to ``basic.resolved.yaml`` and
        ``sampling.resolved.yaml``."""
        import h5py
        os.makedirs(os.path.join(self.workdir, "restart"), exist_ok=True)
        with h5py.File(self.path, "a") as f:
            if "result" in f:
                del f["result"]
            write_tree(f.create_group("result"), self._h5_tree())
        p = _restart_path(self.workdir, self.stage)
        tmp = p + ".tmp"
        try:
            with open(tmp, "wb") as fh:
                pickle.dump(self, fh)
        except Exception as err:
            where = _unpicklable_path(self)
            msg = (f"{err} (restart pickle of stage {self.stage}"
                   + (f"; at {where}" if where else "") + ")")
            try:
                wrapped = type(err)(msg)
            except Exception:
                wrapped = RuntimeError(msg)
            raise wrapped from err
        os.replace(tmp, p)
        self.config.save(self.workdir)

    # ---- states for the shared plots ----------------------------------------------
    def _states(self, state=None):
        """``(thetas (n, ndim), weights (n,) or None, kind, label)`` of the
        states this result can show, or None."""
        return None

    def _need(self, kinds, what):
        st = self._states()
        if st is None or st[2] not in kinds:
            have = "no model states" if st is None else f"{st[2]} states"
            need = {"posterior": "eligible posterior samples (stage 6, sample)",
                    "exploratory": "exploration samples (stage 5)",
                    "one_zone": "an integrated posterior (stage 2)",
                    "point": "a model state"}
            raise ValueError(f"{what} needs {' or '.join(need[k] for k in kinds)}; "
                             f"this {type(self).__name__} has {have}")
        return st

    def plot_maps(self, fields=None, state=None):
        """Spatial maps of the selected fields: values for a point state,
        weighted median and half the 16-84% width for posterior or
        exploratory samples (labelled as such)."""
        from ...plotting.images import plot_maps
        th, w, kind, label = self._need(("point", "posterior", "exploratory"), "plot_maps")
        if state is not None and hasattr(self, "_states_named"):
            th, w, kind, label = self._states_named(state)
        model = self.model
        lay = model.layout
        derived = getattr(lay, "derived_names", ())
        # default: the free spatial fields, then generated ones (a parametric source's map)
        default = ([n for n in lay.spatial_names if n in model.theta_index]
                   + [n for n in lay.spatial_names if n in derived])[:4]
        if fields:
            fields = list(fields)
            bad = [n for n in fields if n not in lay.spatial_names]
            if bad:
                raise ValueError(f"{bad} not spatial parameters of this model; "
                                 f"spatial: {list(lay.spatial_names)}")
        else:
            fields = list(self.config.basic.report_fields or default)
            bad = [n for n in fields if n not in lay.spatial_names]
            if bad:       # a setting (possibly saved with an earlier model) must not stop the report
                print(f"[maps] BasicConfig.report_fields {bad} are not spatial parameters of this "
                      f"model (spatial: {list(lay.spatial_names)}); default fields shown")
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
                    from ...fitting.quantities import batch_fields       # generated per state (a parametric source)
                    from ...models.source_profiles import W_FLOOR
                    bf = batch_fields(model, np.atleast_2d(np.asarray(th, float)))
                    vals = bf[name].reshape(-1, n_y, n_x, spec.n)[..., c]
                    # pixels the source does not reach carry the numerical floor (1e-30 of its total): blank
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
                    maps.append((f"{tag}: ½(84%−16%)", (0.5 * (q[2] - q[0])).reshape(n_y, n_x),
                                 "cividis"))
        return plot_maps(maps, extent=_grid_extent(model), title=label)

    def plot_thumbnails(self, filters=None, state=None, seed=None):
        """Per band: data, intrinsic model (model grid, before the PSF), model on
        the observed pixels plus one noise draw (``seed``), and
        ``(data - model) / sigma`` (:func:`spased.plotting.images.plot_model_images`).
        Posterior and exploratory results use the median of the predicted images
        of draws resampled by weight (``reporting.n_prediction_draws``; not the
        image of marginal medians), and add their spread to ``sigma``."""
        from ...plotting.images import plot_model_images as plot_image_mosaic
        th, w, kind, label = self._need(("point", "posterior", "exploratory"), "plot_thumbnails")
        if state is not None and hasattr(self, "_states_named"):
            th, w, kind, label = self._states_named(state)
        obs = self.observations
        idx = self._draw_indices(len(th), w,
                                 self.config.sampling["reporting"]["n_prediction_draws"])
        # the draws are already resampled by weight: equally weighted
        pred, pred_int = self._predict(), self._predict(intrinsic=True)
        imgs = [pred(th[i]) for i in idx]
        imgs_int = [pred_int(th[i]) for i in idx]
        preds = [np.stack([im[b] for im in imgs]) for b in range(len(obs))]
        preds_int = [np.stack([im[b] for im in imgs_int]) for b in range(len(obs))]
        source = self.observation_set if self.observation_set is not None else obs
        return plot_image_mosaic(source, preds, preds_int, bands=filters,
                                 residual_range=self.config.sampling["reporting"]["residual_range"],
                                 seed=self.config.basic.seed if seed is None else seed,
                                 title=label + (f" — median of {len(idx)} draws"
                                                if len(idx) > 1 else ""))

    def _draw_indices(self, n, w, k):
        """``min(k, n)`` draws with replacement, probability = weight (so the
        draws are equally weighted)."""
        k = int(k)
        if n <= 1:
            return np.arange(n)
        p = normalize_weights(w, n)
        rng = np.random.default_rng(int(self.config.basic.seed))
        return rng.choice(n, size=min(k, n), replace=True, p=p)

    def plot_sed(self, state=None):
        """The footprint SED: observed integrated photometry (stage-1
        inputs), the model spectrum summed over all model pixels and the
        model photometry in the same footprint and mask; a point state gives
        one curve, samples a weighted 16-84% band."""
        from ...plotting.sed import plot_sed_fit
        th, w, kind, label = self._need(("point", "posterior", "exploratory"), "plot_sed")
        if state is not None and hasattr(self, "_states_named"):
            th, w, kind, label = self._states_named(state)
        mr = self.model_result
        obs = self.observations
        idx = self._draw_indices(len(th), w, self.config.sampling["reporting"]["n_sed_draws"])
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
        return plot_sed_fit(mr.band_wave, mr.filters, mr.band_names,
                            [b["flux"] for b in ip["bands"]],
                            [b["sigma_floored"] for b in ip["bands"]],
                            spectrum_wave=wave, spectrum_q=sq, phot_q=pq,
                            title=f"{label}: model footprint SED",
                            center_label="median" if len(idx) > 1 else "model")

    def _quantity_values(self, quantities=None):
        from ...fitting.quantities import resolve_quantities, evaluate_quantities
        th, w, kind, label = self._states()
        qs = resolve_quantities(self.model, quantities or self.config.basic.report_quantities,
                                verbose=False)
        return qs, evaluate_quantities(self.model, qs, th), w, kind, label

    def plot_corner(self, parameters=None, pixel=None, quantities=None):
        """Weighted corner plot of the selected physical quantities, or of
        ``parameters`` in one model ``pixel`` (``(y, x)``). Needs eligible
        posterior samples (exploration samples are labelled exploratory)."""
        from ...plotting.samples import plot_corner
        th, w, kind, label = self._need(("posterior", "exploratory"), "plot_corner")
        if parameters is None:
            qs, X, w, kind, label = self._quantity_values(quantities)
            return plot_corner(X, [q.label for q in qs], w, title=label)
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
        """One parameter at ``pixel`` and its ``neighbors`` (``[(y, x), ...]``),
        with the same sample index in every pixel so spatial correlations are
        kept. Needs eligible spatial posterior samples."""
        from ...plotting.samples import plot_corner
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
    """Stage 1: the prepared data, model and emulator (no fit yet)."""

    stage = 1

    def __init__(self, workdir, config, obs_set, observations, model, integrated,
                 emulator_info, **kw):
        super().__init__(workdir, config, **kw)
        self._obs_set = obs_set
        self._observations = observations
        self._model = model
        self.integrated = integrated
        self.emulator_info = emulator_info
        self.band_names = [getattr(o, "name", o.filter_name) for o in observations]
        self.filters = [o._filter for o in observations]
        self.band_wave = np.array([f.wave_effective for f in self.filters])

    def __getstate__(self):
        state = super().__getstate__()
        state["_model_result"] = None
        return state

    @property
    def model_result(self):
        return self

    def _h5_tree(self):
        t = super()._h5_tree()
        m = self._model
        g = m.pixel_grid
        t["grid"] = {"n_y": g.n_y, "n_x": g.n_x, "pixel_scale_arcsec": g.pixel_scale,
                     "center": list(getattr(g, "center", (0.0, 0.0)))}
        t["parameters"] = {}
        for name in m.layout.names:
            spec = m.layout.spec(name)
            t["parameters"][name] = {"scope": spec.scope, "n": spec.n, "free": spec.free,
                                     "units": spec.units, "init": np.asarray(spec.init, float),
                                     "prior": repr(getattr(spec.prior, "params", None))
                                     if spec.prior is not None else "",
                                     "prior_type": type(spec.prior).__name__}
        t["parameter_order"] = list(m.layout.free_names)
        t["spatial_priors"] = repr([vars(p) for p in (m.spatial_priors.priors
                                                      if m.spatial_priors else [])])
        t["components"] = repr(m.components)
        t["wave_support"] = repr(getattr(m, "wave_support", []))
        t["evaluated_parameter_settings"] = repr(getattr(m, "param_settings", None))
        ip = self.integrated
        t["integrated_photometry"] = {
            "band": [b["band"] for b in ip["bands"]],
            "flux_maggies": [b["flux"] for b in ip["bands"]],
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
                "band_noise": rnd.get("band_noise"), "seed": rnd.get("seed"),
                "definitions": rnd.get("definitions"),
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
                                 ("excluded", np.asarray(o.mask, bool)),
                                 ("psf_model_grid", o.psf),
                                 ("filter_wavelength", o._filter.wavelength),
                                 ("filter_transmission", o._filter.transmission)):
                    b.create_dataset(key, data=np.asarray(arr), compression="gzip")
                b.attrs["pixel_scale"] = o.pixel_scale
                b.attrs["model_pixel_scale"] = o.model_pixel_scale
                b.attrs["spatial_offset"] = np.asarray(getattr(o, "spatial_offset", (0, 0)), float)
                b.attrs["error_floor"] = float(o.error_floor or 0.0)

    def report(self):
        """Band mosaic (images, S/N, masks, footprint), the observed
        integrated SED (stage-2 inputs) with bandpasses, the emulator's
        accuracy by band, and the model choices."""
        from ...plotting.observations import plot_observations as plot_thumbnails
        from ...plotting.sed import plot_observed_sed
        from ...plotting.diagnostics import plot_emulator_histograms
        from ...plotting.tables import parameter_table as model_table
        from ...plotting._common import show
        m = self._model
        g = m.pixel_grid
        ip = self.integrated
        lay = m.layout
        free_sh = [n for n in lay.shared_names if lay.is_free(n)]
        free_sp = [n for n in lay.spatial_names if lay.is_free(n)]
        z = lay.spec("zred") if "zred" in lay else None
        print(f"[1/6 {STAGE_TITLES[1]}] redshift: "
              + ("free" if z is not None and z.free else
                 f"fixed at {float(np.ravel(z.init)[0]) if z is not None else 0.0:g}")
              + f"; model grid {g.n_y} x {g.n_x} at {g.pixel_scale:g}\"/pix "
              f"({g.n_y * g.pixel_scale:.3g}\" x {g.n_x * g.pixel_scale:.3g}\"); "
              f"{len(self._observations)} bands; fitted: {len(free_sh)} shared "
              f"({', '.join(free_sh)}), {len(free_sp)} spatial fields ({', '.join(free_sp)}); "
              f"{m.ndim} free values")
        for rec in getattr(m, "wave_support", None) or []:
            lo, hi = rec["valid_wave"]
            print(f"[1/6] {rec['component']} emits nothing outside rest {lo:.1f}-{hi:.0f} AA; "
                  f"band {rec['band']} sees rest {rec['band_rest_wave'][0]:.0f}-"
                  f"{rec['band_rest_wave'][1]:.0f} AA at z = {rec['zred']:g} "
                  f"({100 * rec['response_outside']:.3g}% of its response outside)")
        figs = []
        if self._obs_set is not None:
            figs.append(plot_thumbnails(self._obs_set)[0, 0].figure)
        figs.append(plot_observed_sed(
            self.band_wave, [b["flux"] for b in ip["bands"]],
            [b["sigma_floored"] for b in ip["bands"]], self.filters, self.band_names,
            title=f"Integrated photometry over the model footprint (stage-2 input; "
                  f"error floor {ip['error_floor']:g} applied once)"))
        ei = self.emulator_info
        if ei.get("mode") == "none":
            print("[1/6] emulator: none (the full spectral model is fitted)")
        else:
            rnd = (ei.get("validation") or {}).get("random")
            if rnd and "reference" in rnd:
                req = self.config.sampling["emulator"]["validation"]
                fig, _ = plot_emulator_histograms(rnd, ei.get("band_names", self.band_names),
                                                  req["max_p95_relative"],
                                                  req["max_p95_noise_scaled"])
                figs.append(fig)
                print("[1/6] emulator agreement with the full spectral calculation of this "
                      "package (not the uncertainty of the stellar-population physics); "
                      "states uniform over the prior box")
        show(model_table(m))
        self.print_assessment()
        return figs


# ---------------------------------------------------------------------------
# stage 2
# ---------------------------------------------------------------------------

class IntegratedResult(Result):
    """Stage 2: the one-zone (integrated-light) posterior, or a recorded skip."""

    stage = 2
    state_kind = "one_zone"

    def __init__(self, workdir, config, model_result, nested=None, model1=None,
                 observations1=None, approximation=None, forward_model=None, report_draws=None,
                 source="fit", **kw):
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
        from ...fitting.integrated import posterior_weights
        return None if self.skipped else posterior_weights(self.nested)

    @property
    def best_index(self):
        from ...fitting.integrated import select_best_fit
        return None if self.skipped else select_best_fit(self.nested)

    def _states(self, state=None):
        if self.skipped:
            return None
        return (np.asarray(self.nested["samples"]), self.weights, "one_zone",
                "integrated (one-zone) posterior")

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
        raise ValueError("an integrated (one-zone) result has no spatial maps; use the "
                         "initialization (stage 3) or later results")

    def plot_thumbnails(self, filters=None, state=None, seed=None):
        raise ValueError("an integrated (one-zone) result predicts integrated photometry, not "
                         "images; use the initialization (stage 3) or later results")

    def plot_spatial_corner(self, parameter, pixel, neighbors):
        raise ValueError("a one-zone result has no spatial-pixel uncertainty")

    def plot_corner(self, parameters=None, pixel=None, quantities=None):
        """Weighted corner plot of the one-zone posterior: the selected
        physical quantities, or one-zone ``parameters`` (no ``pixel``)."""
        from ...plotting.samples import plot_corner
        if self.skipped:
            raise ValueError("the integrated fit was skipped: no posterior to plot")
        if pixel is not None:
            raise ValueError("a one-zone result has one zone, not model pixels")
        th, w = np.asarray(self.nested["samples"]), self.weights
        lay = self.model1.layout
        if parameters is None:
            from ...fitting.quantities import resolve_quantities, evaluate_quantities
            qs = resolve_quantities(self.model1, quantities or self.config.basic.report_quantities,
                                    verbose=False)
            X = evaluate_quantities(self.model1, qs, th)
            pr = [self._prior_range(q) for q in qs]
            bi = self.best_index
            return plot_corner(X, [q.label for q in qs], w, prior_ranges=pr,
                               markers=self._markers(X, bi),
                               title="integrated (one-zone) posterior")
        cols, labels, pr = [], [], []
        lo, hi = lay.bounds()
        for name in parameters:
            idx = np.arange(self.model1.ndim)[self.model1.theta_index[name]]
            for c, i in enumerate(idx):
                cols.append(th[:, i])
                labels.append(name if len(idx) == 1 else f"{name}[{c}]")
                pr.append((lo[i], hi[i]))
        return plot_corner(np.stack(cols, 1), labels, w, prior_ranges=pr,
                           title="integrated (one-zone) posterior")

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
        """Fitted SED with residuals, weighted corner plot of the selected
        quantities with prior limits, and the completion line."""
        from ...plotting.sed import plot_sed_fit
        if self.skipped:
            print("[2/6 Integrated SED] skipped explicitly (no integrated samples or fit exist); "
                  "stage 3 needs method='custom' or 'configured'")
            self.print_assessment()
            return []
        mr = self.model_result
        rd = self.report_draws
        ip = mr.integrated
        figs = [plot_sed_fit(mr.band_wave, mr.filters, mr.band_names,
                             [b["flux"] for b in ip["bands"]],
                             [b["sigma_floored"] for b in ip["bands"]],
                             spectrum_wave=rd["wave"], spectrum_q=rd["spectrum_q"],
                             phot_q=rd["phot_q"],
                             title=f"Integrated SED: posterior median spectrum and 16–84% band "
                                   f"({len(rd['indices'])} weighted draws; photometry from each "
                                   "draw)")]
        figs.append(self.plot_corner())
        st = self.nested["stop"]
        chi2 = rd.get("chi2_median")
        print(f"[2/6 Integrated SED] "
              + ("stopping requirement met" if st["met"] else
                 f"stopped at a limit ({st['reason']})")
              + f": remaining dlogz {st['dlogz_achieved']:.3g} (requirement "
              f"{st['dlogz_requested']:g}); {st['ncall']} likelihood evaluations, "
              f"{st['seconds'] / 60:.1f} min; ln Z = {self.nested['logz'][-1]:.2f} ± "
              f"{self.nested['logzerr'][-1]:.2f}; forward model: {self.forward_model}"
              + (f"; chi² of the median photometry {chi2:.1f} over {len(mr.band_names)} bands "
                 "(not a reduced chi²)" if chi2 is not None else ""))
        for name, a in self.approximation.items():
            print(f"   one-zone prior of {name}: {a['prior']} ({a['source']})")
        print("   The integrated fit is a model check and a source of starting values; its "
              "evidence does not weight spatial solutions.")
        self.print_assessment()
        return figs


# ---------------------------------------------------------------------------
# stage 3
# ---------------------------------------------------------------------------

class InitializationResult(Result):
    """Stage 3: the starting state(s), before and after amplitude refinement."""

    stage = 3
    state_kind = "point"

    def __init__(self, workdir, config, model_result, method, original, adjusted, outcomes,
                 selection, refined, lnp_before=None, lnp_after=None, **kw):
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
        """The starting states warmup consumes (highest posterior last)."""
        return self.adjusted

    def _states(self, state=None):
        return self._states_named(state)

    def _states_named(self, state=None):
        if state in (None, "adjusted", "after_refinement"):
            lab = ("amplitude-adjusted initialization" if self.refined
                   else "initialization (supplied values, no refinement)")
            return self.adjusted[-1:], None, "point", lab
        if state == "before_refinement":
            return self.original[-1:], None, "point", "initialization before amplitude refinement"
        raise ValueError("state must be 'adjusted' or 'before_refinement'")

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
        """Adjusted maps (amplitudes and selected unchanged fields), the
        starting model against the data, the footprint SED, and the
        refinement outcome."""
        figs = [self.plot_maps(), self.plot_thumbnails(), self.plot_sed()]
        sel = self.selection
        print(f"[3/6 {STAGE_TITLES[3]}] method {self.method!r}; {len(self.adjusted)} start(s)"
              + (f"; integrated sample {sel.get('sample_ids')} ({sel.get('criterion')})"
                 if sel.get("sample_ids") is not None else ""))
        for k, o in enumerate(self.outcomes):
            if not self.refined:
                print(f"   start {k}: no refinement (supplied values kept)")
                continue
            print(f"   start {k}: amplitude refinement of {', '.join(o['fields']) or 'no fields'}: "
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
    """An optional full-model optimization (a point estimate, never posterior
    samples)."""

    stage = 3
    state_kind = "point"

    def __init__(self, workdir, config, model_result, theta, objective, termination, lnp,
                 **kw):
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
        t.update(theta=self.theta, objective=self.objective, termination=self.termination,
                 lnp=self.lnp)
        return t

    def save(self):
        import h5py
        with h5py.File(self.path, "a") as f:
            if "result" in f:
                del f["result"]
            write_tree(f.create_group("result"), self._h5_tree())

    def report(self):
        figs = [self.plot_maps(), self.plot_thumbnails()]
        print(f"[optimization] objective: {self.objective}; termination: {self.termination}; "
              f"ln P = {self.lnp:.2f}. A point estimate: no posterior corner plot.")
        return figs


# ---------------------------------------------------------------------------
# stage 4
# ---------------------------------------------------------------------------

class WarmupResult(Result):
    """Stage 4: the adapted (frozen) sampler and the cost projection."""

    stage = 4

    def __init__(self, workdir, config, model_result, files, summary, cost, **kw):
        super().__init__(workdir, config, model_result=model_result, **kw)
        self.files = list(files)
        self.summary_info = dict(summary)
        self.cost = dict(cost)

    def _states(self, state=None):
        segs = self._cache.get("top")
        if segs is None:
            return None
        th = np.concatenate([s["theta"] for s in segs])
        return th[-1:], None, "point", "final ordinary-likelihood (beta = 1) warmup state"

    def _top(self):
        if "top" not in self._cache:
            self._cache["top"] = read_top(self.files, "explore", phase="warmup")
        return self._cache["top"]

    def summary(self, include=None):
        """Numerical detail (not needed for interpretation): with
        ``include="step_size"`` the beta = 1 step size and its range across
        temperatures (sampler coordinates; no astrophysical scale and no
        quality threshold)."""
        s = self.summary_info
        if include == "step_size":
            return {"beta1_step_size": s.get("step_size_beta1"),
                    "range_across_temperatures": s.get("step_size_range"),
                    "units": "sampler coordinates (no astrophysical unit)"}
        return dict(s)

    def _h5_tree(self):
        t = super()._h5_tree()
        t["summary"] = dict(self.summary_info)
        t["cost"] = dict(self.cost)
        t["sample_store"] = {"files": [os.path.basename(f) for f in self.files], "run": "explore",
                             "phase": "warmup",
                             "layout": "runs/explore/seg_k: theta (n, N, ndim), V, S, identity, "
                                       "acceptance, divergent (n, N); sweep, prod_index, time"}
        return t

    def report(self):
        """Traces of the selected quantities at the ordinary likelihood with
        a χ²/pixel panel, numerical failures, and the cost table."""
        from ...plotting.samples import plot_traces
        from ...plotting._common import show
        from ...fitting.quantities import resolve_quantities, evaluate_quantities
        segs = self._top()
        if not segs:
            print("[4/6 Warmup] no completed warmup sweeps yet")
            self.print_assessment()
            return []
        th = np.concatenate([s["theta"] for s in segs])
        x = np.concatenate([s["sweep"] for s in segs]) + 1
        fails = np.concatenate([s["divergent"] for s in segs]).astype(bool)
        marks = [int(s["sweep"][0]) + 1 for s in segs[1:]]
        qs = resolve_quantities(self.model, self.config.basic.report_quantities, verbose=True)
        Y = evaluate_quantities(self.model, qs, th)
        n_chi = min(len(th), 200)
        pick = np.unique(np.linspace(0, len(th) - 1, n_chi).round().astype(int))
        pred = self._predict()
        chi = np.full(len(th), np.nan)
        for i in pick:
            c, n = _chi2(self.observations, pred(th[i]))
            chi[i] = c / max(n, 1)
        ok = np.isfinite(chi)
        fig = plot_traces(x, Y, [q.label for q in qs],
                          chi2_per_pixel=(x[ok], chi[ok]) if ok.any() else None,
                          failures=fails, marks=marks,
                          title="Warmup at the ordinary likelihood (beta = 1 slot): traces are "
                                "not posterior constraints; dotted: adaptation changes")
        s = self.summary_info
        fail_text = (f"{s['failures_final']} of {s['attempts_final']} attempted local moves "
                     "(numerical integration failures, not rejected astrophysical models)"
                     if "failures_final" in s else
                     f"not available ({s.get('failures_final_missing', 'no record')})")
        print(f"[4/6 Warmup] adaptation {'finished' if s.get('finished') else 'NOT finished'}; "
              f"numerical failures in the final adaptation interval: {fail_text}")
        try:
            import pandas as pd
            show(pd.DataFrame([{"item": k, "value": v} for k, v in self.cost.items()
                               if k != "assumptions"]).set_index("item"))
        except ImportError:          # pragma: no cover
            print(self.cost)
        print("   projection assumptions: " + self.cost.get("assumptions", ""))
        self.print_assessment()
        return [fig]


# ---------------------------------------------------------------------------
# stage 5
# ---------------------------------------------------------------------------

def _letters(n):
    import string
    return [string.ascii_uppercase[i % 26] + ("" if i < 26 else str(i // 26)) for i in range(n)]


class ExplorationResult(Result):
    """Stage 5: candidate solutions and their validation (relative
    probabilities not yet determined)."""

    stage = 5
    state_kind = "exploratory"

    def __init__(self, workdir, config, model_result, files, candidates, partition, readiness,
                 **kw):
        super().__init__(workdir, config, model_result=model_result, **kw)
        self.files = list(files)
        self.candidates = candidates          # {"labels", "pool_refs", "pool_label", "representatives"}
        self.partition = partition
        self.readiness = readiness

    def _pool(self):
        if "pool" not in self._cache:
            refs = self.candidates["pool_refs"]
            self._cache["pool"] = read_refs(self.files, refs) if len(refs["run"]) else None
        return self._cache["pool"]

    def _states(self, state=None):
        th = self._pool()
        if th is None:
            return None
        return th, None, "exploratory", "exploration: relative probabilities not yet determined"

    def _states_named(self, state=None):
        if state is None:
            return self._states()
        reps = self.candidates["representatives"]
        if state not in reps:
            raise ValueError(f"state must be a candidate label {sorted(reps)}")
        th = read_refs(self.files, {k: np.asarray([v]) for k, v in reps[state]["ref"].items()})
        return th, None, "point", (f"candidate {state}: representative sampled state "
                                   f"({reps[state]['rule']})")

    def plot_maps(self, fields=None, state=None, region=None):
        return super().plot_maps(fields, state=state if region is None else region)

    def plot_sed(self, state=None, region=None):
        return super().plot_sed(state=state if region is None else region)

    def _h5_tree(self):
        t = super()._h5_tree()
        c = self.candidates
        t["candidates"] = {"labels": list(c["labels"]),
                           "pool_refs": {k: np.asarray(v).astype(str) if k == "run" else
                                         np.asarray(v) for k, v in c["pool_refs"].items()},
                           "pool_label": np.asarray(c["pool_label"]),
                           "representatives": {k: {"ref": {kk: (str(vv) if kk == "run" else int(vv))
                                                           for kk, vv in v["ref"].items()},
                                                   "rule": v["rule"]}
                                               for k, v in c["representatives"].items()}}
        t["partition"] = repr(self.partition)
        t["readiness"] = dict(self.readiness)
        t["sample_store"] = {"files": [os.path.basename(f) for f in self.files],
                             "runs": ["explore", "discovery", "heat", "confirm"]}
        return t

    def report(self):
        """Pair plot of the selected quantities by candidate, ordinary-
        likelihood traces, and per candidate its representative maps, SED and
        image residuals."""
        from ...plotting.samples import plot_pairs
        from ...plotting.samples import plot_traces
        from ...fitting.quantities import resolve_quantities, evaluate_quantities
        figs = []
        th = self._pool()
        qs = resolve_quantities(self.model, self.config.basic.report_quantities, verbose=False)
        labels = self.candidates["labels"]
        if th is not None:
            Y = evaluate_quantities(self.model, qs, th)
            figs.append(plot_pairs(Y, [q.label for q in qs], np.asarray(self.candidates["pool_label"]),
                                   group_names=dict(enumerate(labels)),
                                   title="Exploration: relative probabilities not yet "
                                         "determined (occupancy is not a probability)"))
        segs = read_top(self.files, "explore", phase="production")
        if segs:
            tt = np.concatenate([s["theta"] for s in segs])
            x = np.concatenate([s["prod_index"] for s in segs])
            figs.append(plot_traces(x, evaluate_quantities(self.model, qs, tt),
                                    [q.label for q in qs],
                                    xlabel="exploration ladder production sweep",
                                    title="Exploration ladder, ordinary likelihood (beta = 1)"))
        if len(labels) > 1:
            for lab in labels:
                if lab in self.candidates["representatives"]:
                    figs.append(self.plot_maps(state=lab))
                    figs.append(self.plot_sed(state=lab))
                    figs.append(self.plot_thumbnails(state=lab))
        elif labels:
            lab = labels[0]
            if lab in self.candidates["representatives"]:
                figs += [self.plot_maps(state=lab), self.plot_thumbnails(state=lab)]
        r = self.readiness
        print(f"[5/6 {STAGE_TITLES[5]}] {r['n_candidates']} candidate solution(s) at beta = 1"
              + (f"; not reliably distinguished: {r['merged']}" if r.get("merged") else "")
              + (f"; unresolved: {r['unresolved']}" if r.get("unresolved") else "")
              + (f"; lacking independent checks: {r['unchecked']}" if r.get("unchecked") else "")
              + ". Finding these candidates does not prove that all solutions were found.")
        self.print_assessment()
        return figs


# ---------------------------------------------------------------------------
# stage 6
# ---------------------------------------------------------------------------

def _autocorr_time(x):
    """Integrated autocorrelation time with Geyer's initial monotone sequence;
    NaN when not estimable."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 10 or np.std(x) == 0:
        return np.nan
    x = x - x.mean()
    f = np.fft.rfft(x, n=2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf = acf / acf[0]
    pairs = acf[:-1:2] + acf[1::2] if n > 2 else acf[:1]
    pos = np.flatnonzero(pairs <= 0)
    m = pos[0] if pos.size else len(pairs)
    p = np.minimum.accumulate(pairs[:m])
    return float(max(1.0, -1.0 + 2.0 * np.sum(p)))


class FitResult(Result):
    """Stage 6: weighted posterior samples (references into the sample
    store), region probabilities and the final assessment."""

    stage = 6
    state_kind = "posterior"

    def __init__(self, workdir, config, model_result, files, combined, windows, emulator_check,
                 **kw):
        super().__init__(workdir, config, model_result=model_result, **kw)
        self.files = list(files)
        self.combined = combined
        self.windows = windows
        self.emulator_check = emulator_check

    @property
    def complete(self):
        return bool(self.combined.get("complete"))

    @property
    def sample_refs(self):
        return self.combined.get("sample_refs")

    def samples(self):
        """Eligible posterior samples ``(n, ndim)`` (physical theta, in the
        model's parameter order), read from the stage files; when the
        probabilities are unresolved, the conditional samples of each frozen
        region (``combined["conditional_leaf"]``) instead."""
        if "samples" not in self._cache:
            refs = self.sample_refs if self.complete else self.combined.get("conditional_refs")
            self._cache["samples"] = (None if refs is None or not len(refs["run"])
                                      else read_refs(self.files, refs))
        return self._cache["samples"]

    @property
    def sample_weight(self):
        sw = self.combined.get("sample_weight")
        return None if sw is None else np.asarray(sw, float)

    def _states(self, state=None):
        th = self.samples()
        if th is None:
            return None
        if self.complete:
            return th, self.sample_weight, "posterior", "posterior (weighted)"
        return th, None, "exploratory", ("CONDITIONAL samples: relative probabilities "
                                         "unresolved (not a global posterior)")

    def export(self, quantities=None, equal_weight=False, n=None, seed=0):
        """Eligible samples for a corner plot or paper table: ``{"theta",
        "weight", "leaf", "quantities", "complete"}`` (never heated or warmup
        states). Unresolved results export the conditional samples of each
        frozen region (``leaf``) with ``weight`` None: they are not a global
        posterior. ``equal_weight``: a derived resample of ``n`` draws (one
        index array applied to every per-draw field, ``weight`` uniform,
        ``draw_index`` the rows drawn), recording how it was drawn; refused
        for unresolved results, which have no weights between regions."""
        from ...fitting.quantities import resolve_quantities, evaluate_quantities
        th = self.samples()
        if th is None:
            raise ValueError("export: no eligible samples")
        if self.complete:
            w, leaf = self.sample_weight, np.asarray(self.combined["sample_leaf"])
        else:
            w, leaf = None, np.asarray(self.combined["conditional_leaf"])
        out = {"theta": th, "weight": w, "leaf": leaf, "complete": self.complete,
               "parameter_order": list(self.model.layout.free_names)}
        if quantities is not None:
            qs = resolve_quantities(self.model, quantities, verbose=False)
            out["quantities"] = {q.name: v for q, v in
                                 zip(qs, evaluate_quantities(self.model, qs, th).T)}
        if equal_weight:
            if not self.complete:
                raise ValueError("export(equal_weight=True): the region probabilities are "
                                 "unresolved, so the conditional samples have no weights to "
                                 "resample by (export without equal_weight)")
            rng = np.random.default_rng(seed)
            n = int(n or len(th))
            idx = rng.choice(len(th), n, replace=True, p=normalize_weights(w, len(th)))
            out["theta"], out["leaf"] = th[idx], leaf[idx]
            out["weight"] = np.full(n, 1.0 / n)
            if "quantities" in out:
                out["quantities"] = {k: v[idx] for k, v in out["quantities"].items()}
            out["draw_index"] = idx
            out["derived"] = (f"equal-weight resample of {n} draws with replacement, "
                              f"probabilities = sample weights, seed {seed}")
        return out

    def _h5_tree(self):
        t = super()._h5_tree()
        c = self.combined
        refs = c.get("sample_refs") or {}
        t["final"] = {"complete": bool(c.get("complete")),
                      "weights": repr(c.get("weights")),
                      "weight_quantiles": repr(c.get("weight_quantiles")),
                      "log_z": repr(c.get("log_z")),
                      "unresolved": repr(c.get("unresolved")),
                      "sample_refs": {k: (np.asarray(v).astype(str) if k == "run" else
                                          np.asarray(v)) for k, v in refs.items()},
                      "sample_leaf": np.asarray(c.get("sample_leaf", [])),
                      "sample_weight": np.asarray(c.get("sample_weight") if c.get("sample_weight")
                                                  is not None else []),
                      "eligible": np.ones(len(refs.get("run", [])), bool),
                      "single_set_shortcut": bool(c.get("single_set_shortcut", False)),
                      "warnings": repr(c.get("warnings"))}
        t["windows"] = repr([None if w is None else {"fraction": w["fraction"],
                                                     "weights": w["weights"]}
                             for w in (self.windows or [])])
        t["emulator_posterior_check"] = repr(self.emulator_check)
        t["sample_store"] = {"files": [os.path.basename(f) for f in self.files],
                             "note": "final samples are references (run, production sweep, "
                                     "slot) into the per-sweep records"}
        return t

    def _block_bootstrap_median_error(self, X, w, leaf, B=200, block=50, seed=0):
        """Finite-sampling error of the weighted medians: moving-block
        bootstrap of each region's time-ordered samples, region weights from
        the spread of their bootstrap log evidences (normal approximation)."""
        rng = np.random.default_rng(seed)
        leaves = np.unique(leaf)
        sd_lz = self.combined.get("log_z_boot_sd") or {}
        lz = self.combined.get("log_z") or {l: 0.0 for l in leaves}
        meds = []
        for _ in range(B):
            rows, ww = [], []
            z = np.array([lz.get(l, 0.0) + rng.normal() * sd_lz.get(l, 0.0) for l in leaves])
            p = np.exp(z - z.max())
            p /= p.sum()
            for li, l in enumerate(leaves):
                idx = np.flatnonzero(leaf == l)
                n = len(idx)
                if n == 0:
                    continue
                b = max(1, min(block, n))
                starts = rng.integers(0, max(n - b + 1, 1), int(np.ceil(n / b)))
                pick = (starts[:, None] + np.arange(b)[None, :]).ravel()[:n]
                rows.append(idx[pick])
                ww.append(np.full(n, p[li] / n))
            rows, ww = np.concatenate(rows), np.concatenate(ww)
            meds.append(weighted_quantile(X[rows], [0.5], ww)[0])
        return np.std(meds, axis=0)

    def report(self):
        """Weighted corner plot and table of the selected quantities, median
        and uncertainty maps, posterior-predicted images and SED, stability
        across windows (and region probabilities against sampling time), and
        the final assessment."""
        from ...plotting.samples import plot_corner
        from ...plotting.samples import plot_stability
        from ...plotting._common import show
        from ...fitting.quantities import resolve_quantities, evaluate_quantities
        figs = []
        st = self._states()
        if st is None:
            print("[6/6 Sampling & results] no eligible samples")
            self.print_assessment()
            return figs
        th, w, kind, label = st
        qs = resolve_quantities(self.model, self.config.basic.report_quantities, verbose=True)
        X = evaluate_quantities(self.model, qs, th)
        if not self.complete:
            from ...plotting.samples import plot_pairs
            figs.append(plot_pairs(X, [q.label for q in qs],
                                   np.asarray(self.combined["conditional_leaf"]),
                                   title="CONDITIONAL results per frozen region: relative "
                                         "probabilities unresolved (not a global posterior)"))
            self._final_lines(len(th))
            self.print_assessment()
            return figs
        leaf = np.asarray(self.combined["sample_leaf"])
        figs.append(plot_corner(X, [q.label for q in qs], w, title=label))
        u = self.config.sampling["uncertainty"]
        err = self._block_bootstrap_median_error(X, w, leaf, B=int(u["n_boot"]),
                                                 block=int(u["block"]),
                                                 seed=int(self.config.basic.seed))
        q = weighted_quantile(X, [0.16, 0.5, 0.84], w)
        rows = []
        for j, qq in enumerate(qs):
            ess = []
            for l in np.unique(leaf):
                xl = X[leaf == l, j]
                tau = _autocorr_time(xl)
                ess.append((l, len(xl) / tau if np.isfinite(tau) and len(xl) >= u["ess_min_samples"]
                            and tau < len(xl) / 50 else None))
            rows.append({"quantity": qq.name, "units": qq.units, "median": q[1, j],
                         "16%": q[0, j], "84%": q[2, j],
                         "finite-sampling error of the median (estimate)": err[j],
                         "ESS per region (autocorrelation, Geyer)":
                             "; ".join(f"{l}: {'not yet measurable' if e is None else f'{e:.0f}'}"
                                       for l, e in ess)})
        try:
            import pandas as pd
            show(pd.DataFrame(rows).set_index("quantity"))
        except ImportError:          # pragma: no cover
            print(rows)
        print("   16–84%: astrophysical credible interval; the finite-sampling error of the "
              "median is separate (moving-block bootstrap of time-ordered samples with region "
              "weights resampled from their bootstrap log-evidence spread; method under "
              "validation).")
        figs.append(self.plot_maps())
        figs.append(self.plot_thumbnails())
        figs.append(self.plot_sed())
        figs.append(self._stability_figure(qs, plot_stability))
        self._final_lines(len(th))
        self.print_assessment()
        return figs

    def _stability_figure(self, qs, plot_stability):
        from ...fitting.quantities import evaluate_quantities
        wins = [x for x in (self.windows or []) if x is not None and x.get("sample_refs")]
        if not wins:
            return None
        meds, errs, cents, probs = [], [], [], []
        leaves = sorted({l for x in wins for l in (x.get("weights") or {})})
        for x in wins:
            th = read_refs(self.files, x["sample_refs"])
            Xw = evaluate_quantities(self.model, qs, th)
            ww = np.asarray(x["sample_weight"], float)
            meds.append(weighted_quantile(Xw, [0.5], ww)[0])
            q = weighted_quantile(Xw, [0.16, 0.84], ww)
            errs.append(0.5 * (q[1] - q[0]) / np.sqrt(max(len(Xw) / 50.0, 1.0)))
            cents.append(x["fraction"])
            probs.append([(x.get("weights") or {}).get(l, np.nan) for l in leaves])
        prob = None
        if len(leaves) > 1:
            lo = [[(x.get("weight_quantiles") or {}).get(l, [np.nan] * 3)[0] for l in leaves]
                  for x in wins]
            hi = [[(x.get("weight_quantiles") or {}).get(l, [np.nan] * 3)[2] for l in leaves]
                  for x in wins]
            prob = {"t": cents, "p": probs, "lo": lo, "hi": hi,
                    "names": [f"region {l}" for l in leaves]}
        return plot_stability(cents, meds, errs, [q.label for q in qs], probability=prob,
                              title="Stability: each window recomputes the complete combination "
                                    "(cumulative fractions of the final windows); error bars "
                                    "are rough (interval width / sqrt(n/50))")

    def _final_lines(self, n):
        c = self.combined
        print(f"[6/6 Sampling & results] saved eligible posterior steps: {n} (repeated states "
              "kept); weights: "
              + (", ".join(f"region {l}: {v:.3f} [{c['weight_quantiles'][l][0]:.3f}, "
                           f"{c['weight_quantiles'][l][2]:.3f}]"
                           for l, v in (c.get("weights") or {}).items())
                 if c.get("complete") else "UNRESOLVED (conditional results only)"))
        if c.get("single_set_shortcut"):
            print("   one candidate at beta = 1: the exploration ladder's beta = 1 stream is the "
                  "sample (the current single-set rule)")
        if c.get("warnings"):
            print(f"   warnings: {c['warnings']}")
        ec = self.emulator_check
        if ec is not None:
            print(f"   emulator on {ec['n_states']} posterior states: worst |Δ|/σ per band "
                  f"{np.round(ec['max_dsigma'], 3).tolist()}; |Δ ln L| max {ec['max_abs_dlnL']:.3g}"
                  f" ({'within' if ec['passed'] else 'BEYOND'} the requirement); results describe "
                  "the emulator approximation of the reference model")
