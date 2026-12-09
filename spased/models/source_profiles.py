"""Parametric sources rendered as derived per-pixel maps (design: todo/parametric_agn.md).

A parametric source (e.g. an AGN) has a total luminosity, a centre and possibly shape parameters, all shared
scene parameters. Its light is distributed over the model grid as fractions ``w_i`` (intrinsic, before the PSF),
and the per-pixel spectral input it replaces (e.g. ``log_lagn_5500``) is generated from them,

    field_i = log10 L_total + log10 w_i,

so the map is derived, never sampled: only the shared parameters are. Everything downstream (the per-pixel spectral
model or photometry emulator with each pixel's own dust, PSF, resampling, likelihood) is unchanged.

Discretization, one rule for every profile: the profile is represented by quadrature points in its own frame
(offsets from the centre with fractions summing to 1; a point source is one point), and each point is deposited on
the grid with **quadratic B-spline weights** (3 x 3 pixels; "TSC" in particle-mesh codes). Per point and axis the
weights are non-negative and sum to 1 (flux conserved; weight falling off the grid is lost, not renormalized), their
centroid is the point's exact position, their variance is 1/4 px^2 at every position (no pull towards pixel
centres; bilinear weights vary from 0 to 1/4), and they are continuously differentiable in the position. The cost is
a constant extra spread of sigma = 0.5 model pixel.

Coordinates are model-grid pixel coordinates ``(y, x)``, 0-based, pixel centres at integers (as
:class:`~spased.priors.RadialDecayPrior`; :func:`~spased.models.image_geometry.observation_to_model_pixel` converts a
position measured on an observed image).

Use (a point-source AGN): give it in the ``"parametric"`` section of the model's params; the source's own
parameters become shared scene parameters named ``<field>_<parameter>``::

    params = {
        "shared": {...}, "spatial": {...},
        "parametric": {"log_lagn_5500": {
            "model": "point",                       # or PointSource / PointSource()
            "model_params": {
                "total": {"free": True, "init": 12.0, "prior": TopHat(3, 14)},
                "yc": {"free": True, "init": yc, "prior": TopHat(yc - 15, yc + 15)},
                "xc": {"free": True, "init": xc, "prior": TopHat(xc - 15, xc + 15)}}}}}
    model = Model(sm, params, grid, spatial_priors=...)       # scene parameters log_lagn_5500_total, _yc, _xc
"""

import copy

import numpy as np

__all__ = ["ProfileSource", "PointSource", "bspline2_weights", "W_FLOOR", "PROFILES", "profile_source",
           "parametric_configs"]

# Fractions below this enter the log as this value: the pixel then carries 1e-30 of the source's luminosity,
# below float32 resolution of any sum it enters (relative 6e-8), and the field stays finite (no log 0 / -inf
# reaching the spectral model). Numerical guard, not a modelling choice.
W_FLOOR = 1e-30


def bspline2_weights(c, n, xp=np):
    """Quadratic B-spline weights of positions ``c`` (shape ``(k,)``) on ``n`` pixel centres ``0 .. n-1``:
    ``(k, n)``. ``B(t) = 3/4 - t^2`` for ``|t| <= 1/2``, ``(3/2 - |t|)^2 / 2`` for ``1/2 < |t| < 3/2``, else 0, with
    ``t`` the distance from the pixel centre. Elementwise only (no matmul, so no reduced-precision GPU path)."""
    c = xp.asarray(c)
    t = xp.arange(n, dtype=c.dtype)[None, :] - c.reshape(-1, 1)
    a = xp.abs(t)
    inner = 0.75 - t * t
    outer = 0.5 * (1.5 - a) ** 2
    return xp.where(a <= 0.5, inner, xp.where(a < 1.5, outer, xp.zeros_like(t)))


class ProfileSource:
    """A parametric source generating one per-pixel field (base class; subclasses define :meth:`points` and may
    add shape parameters to :attr:`parameters`).

    Parameters
    ----------
    field : str
        The per-pixel spectral input this source generates (a log10 luminosity map, e.g. ``"log_lagn_5500"``): a
        single-component spatial parameter, fixed in the layout (generated, never sampled).
    names : dict, optional
        Scene names of the source's parameters (:attr:`parameters`), default ``<field>_<parameter>``. They are
        shared scalar scene parameters, free or fixed.

    The parameters: ``total`` (log10 of the field's luminosity summed over the plane, light deposited off the grid
    included), ``yc`` and ``xc`` (the centre in model pixels, 0-based, pixel centres at integers).
    """

    parameters = ("total", "yc", "xc")
    units = {"total": "log10 (sum of 10**field)", "yc": "model pixels", "xc": "model pixels"}

    def __init__(self, field="log_lagn_5500", names=None):
        self.field = str(field)
        names = dict(names or {})
        unknown = sorted(set(names) - set(self.parameters))
        if unknown:
            raise KeyError(f"{type(self).__name__}: {unknown} are not its parameters {self.parameters}")
        self.names = {q: str(names.get(q, f"{self.field}_{q}")) for q in self.parameters}

    def bind(self, field):
        """A copy of this source generating ``field`` (its parameters renamed ``<field>_<parameter>``)."""
        out = copy.copy(self)
        ProfileSource.__init__(out, field)
        return out

    @property
    def luminosity(self):
        return self.names["total"]

    @property
    def center(self):
        return (self.names["yc"], self.names["xc"])

    # ------------------------------------------------------------------
    def input_names(self):
        """Scene names of the shared parameters this source reads (total, centre, shape)."""
        return tuple(self.names[q] for q in self.parameters)

    def points(self, params, xp):
        """Quadrature points of the profile: ``(dy, dx, f)``, offsets from the centre in model pixels and
        fractions summing to 1, each of shape ``(k,)``."""
        raise NotImplementedError

    def value(self, params, q, xp, dtype):
        """The scalar value of the source's parameter ``q`` (e.g. ``"xc"``)."""
        return xp.asarray(params[self.names[q]], dtype=dtype).reshape(())

    def fractions(self, params, grid_shape, xp=np):
        """Fractions ``w`` of the total per pixel, ``(n_y, n_x)``."""
        dtype = xp.asarray(params[self.luminosity]).dtype
        n_y, n_x = grid_shape
        yc, xc = self.value(params, "yc", xp, dtype), self.value(params, "xc", xp, dtype)
        dy, dx, f = self.points(params, xp)
        wy = bspline2_weights(yc + xp.asarray(dy, dtype=dtype), n_y, xp)          # (k, n_y)
        wx = bspline2_weights(xc + xp.asarray(dx, dtype=dtype), n_x, xp)          # (k, n_x)
        f = xp.asarray(f, dtype=dtype)
        return xp.sum(f[:, None, None] * wy[:, :, None] * wx[:, None, :], axis=0)

    def field_values(self, params, grid_shape, xp=np):
        """The generated field ``log10 L_total + log10 max(w, W_FLOOR)``, ``(n_y, n_x)``."""
        w = self.fractions(params, grid_shape, xp)
        log_l = xp.asarray(params[self.luminosity], dtype=w.dtype).reshape(())
        return log_l + xp.log10(xp.maximum(w, xp.asarray(W_FLOOR, dtype=w.dtype)))

    # ------------------------------------------------------------------
    def validate(self, specs):
        """Check against the layout's ``{name: ParameterSpec}``: the field a fixed single-component spatial
        parameter, every input a shared scalar parameter."""
        f = specs.get(self.field)
        if f is None:
            raise ValueError(f"{type(self).__name__}: field {self.field!r} is not a model parameter (configure it "
                             "as a fixed spatial parameter; its init is unused)")
        if not f.spatial or f.n != 1:
            raise ValueError(f"{type(self).__name__}: field {self.field!r} must be a single-component spatial "
                             "parameter")
        if f.free:
            raise ValueError(f"{type(self).__name__}: field {self.field!r} is generated from the source's "
                             "parameters; configure it fixed (its init is unused), not free")
        for n in self.input_names():
            s = specs.get(n)
            if s is None:
                raise ValueError(f"{type(self).__name__}: parameter {n!r} is not in the model (give it in "
                                 "params['parametric'][field]['model_params'])")
            if s.spatial or s.size != 1:
                raise ValueError(f"{type(self).__name__}: parameter {n!r} must be a shared scalar")
        if self.field in self.input_names():
            raise ValueError(f"{type(self).__name__}: the field {self.field!r} cannot be one of its own inputs")

    def describe(self):
        return (f"{type(self).__name__}: {self.field} from "
                + ", ".join(f"{q} = {n}" for q, n in self.names.items()))

    def __repr__(self):
        return self.describe()


class PointSource(ProfileSource):
    """A point source: all its light at the centre, deposited with quadratic B-spline weights (3 x 3 pixels;
    exact centroid, variance 1/4 px^2 per axis at every position, continuously differentiable in the centre)."""

    def points(self, params, xp):
        z = xp.zeros(1)
        return z, z, xp.ones(1)


# ---------------------------------------------------------------------------
# the "parametric" section of a model's params
# ---------------------------------------------------------------------------

PROFILES = {"point": PointSource, "point_source": PointSource, "pointsource": PointSource}

_SETTING_KEYS = ("free", "init", "prior", "units")


def profile_source(model):
    """A :class:`ProfileSource` (unbound) from a name (``"point"``; case-insensitive, also the class name), a
    subclass or an instance."""
    if isinstance(model, ProfileSource):
        return model
    if isinstance(model, type) and issubclass(model, ProfileSource):
        return model()
    if isinstance(model, str):
        cls = PROFILES.get(model.lower().replace("-", "_"))
        if cls is None:
            raise KeyError(f"unknown parametric model {model!r}; known: {sorted(PROFILES)}")
        return cls()
    raise TypeError(f"parametric model: a name, a ProfileSource subclass or instance, got {type(model).__name__}")


def parametric_configs(parametric):
    """Sources and shared-config entries of a model's ``"parametric"`` section.

    ``parametric``: ``{field: {"model": name | class | instance, "model_params": {parameter: settings}}}`` with
    settings as for shared parameters (``free``, ``init``, ``prior``; free by default when a prior is given; a
    free parameter without ``init`` starts at its prior's midpoint; ``units`` optional). Every parameter of the
    profile must be given.

    Returns ``(sources, shared_entries)``: the bound sources and Prospector-style entries
    ``{"<field>_<parameter>": {"N": 1, "isfree", "init", "prior", "units"}}``.
    """
    if not isinstance(parametric, dict):
        raise TypeError("params['parametric'] must be a dict {field: {'model': ..., 'model_params': {...}}}")
    sources, entries = [], {}
    for field, spec in parametric.items():
        if not isinstance(spec, dict) or set(spec) - {"model", "model_params"} or "model" not in spec:
            raise KeyError(f"params['parametric'][{field!r}]: a dict with 'model' and 'model_params', got "
                           f"{sorted(spec) if isinstance(spec, dict) else type(spec).__name__}")
        src = profile_source(spec["model"]).bind(field)
        mp = dict(spec.get("model_params") or {})
        missing = [q for q in src.parameters if q not in mp]
        unknown = sorted(set(mp) - set(src.parameters))
        if missing or unknown:
            raise KeyError(f"params['parametric'][{field!r}]['model_params']: {type(src).__name__} takes "
                           f"{list(src.parameters)}" + (f"; missing {missing}" if missing else "")
                           + (f"; unknown {unknown}" if unknown else ""))
        for q in src.parameters:
            st = mp[q]
            where = f"params['parametric'][{field!r}]['model_params'][{q!r}]"
            if not isinstance(st, dict):
                raise TypeError(f"{where}: a dict with keys {_SETTING_KEYS}")
            bad = sorted(set(st) - set(_SETTING_KEYS))
            if bad:
                raise KeyError(f"{where}: unknown keys {bad} (a source's parameters are shared scalars; allowed "
                               f"{_SETTING_KEYS})")
            prior = st.get("prior")
            free = bool(st.get("free", prior is not None))
            if free and prior is None:
                raise ValueError(f"{where}: free but no prior")
            if st.get("init") is not None:
                init = float(np.asarray(st["init"], float).reshape(-1)[0]) if np.size(st["init"]) == 1 else None
                if init is None:
                    raise ValueError(f"{where}: init must be one value")
            elif free:
                lo, hi = prior.bounds()
                init = 0.5 * (float(np.ravel(lo)[0]) + float(np.ravel(hi)[0]))
                if not np.isfinite(init):
                    raise ValueError(f"{where}: give an init (the prior has no finite midpoint)")
            else:
                raise ValueError(f"{where}: a fixed parameter needs an init")
            entry = {"N": 1, "isfree": free, "init": np.array([init]),
                     "units": st.get("units", src.units.get(q, ""))}
            if free:
                entry["prior"] = prior
            entries[src.names[q]] = entry
        sources.append(src)
    return sources, entries

