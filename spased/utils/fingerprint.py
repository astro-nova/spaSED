"""Content fingerprints of models, observations and settings.

A fingerprint is a SHA-1 hash of the *contents* that define a calculation
(arrays by their bytes, objects by their class and attributes), so an
in-place change (new fluxes, another mask, a different prior or fixed value)
gives a new value while an untouched setup keeps its value across calls.
They decide whether a compiled sampler target can be reused and whether a
saved stage result belongs to the current setup. Computed when a stage or
sampler call starts, never per sampler step.
"""

import hashlib
import types

import numpy as np

__all__ = ["fingerprint", "model_fingerprint", "observations_fingerprint",
           "observation_set_fingerprint", "emulator_fingerprint", "components_fingerprint"]

_MAX_DEPTH = 6

# Attributes of spectral components that are caches or back-references, not
# content: backend copies of constants, the last 1D evaluation, the name index
# of ModelComponents (its components are hashed themselves) and a stage's
# reference to the model it belongs to.
_COMPONENT_CACHES = frozenset({"_consts", "_last_1d", "_by_name", "_model",
                               "_fingerprint_cache"})


def _callable_name(obj):
    """A function by its module and qualified name (its repr holds a memory
    address, which differs between sessions)."""
    return (f"{getattr(obj, '__module__', '')}."
            f"{getattr(obj, '__qualname__', type(obj).__qualname__)}")


def _update(h, obj, depth=0, seen=None, private=False):
    seen = set() if seen is None else seen
    if obj is None or isinstance(obj, (bool, int, float, str, complex, np.generic)):
        h.update(repr(obj).encode())
        return
    if isinstance(obj, (bytes, bytearray)):
        h.update(bytes(obj))
        return
    if isinstance(obj, types.ModuleType):          # e.g. a backend namespace (numpy, jax.numpy)
        h.update(obj.__name__.encode())
        return
    if callable(obj) and not hasattr(obj, "__dict__"):
        h.update(_callable_name(obj).encode())
        return
    try:
        arr = np.asarray(obj)
        if arr.dtype != object:
            arr = np.ascontiguousarray(arr)
            h.update(str((arr.shape, arr.dtype.str)).encode())
            h.update(arr.tobytes())
            return
    except Exception:
        pass
    if id(obj) in seen or depth > (2 * _MAX_DEPTH if private else _MAX_DEPTH):
        h.update(type(obj).__name__.encode())
        return
    # ``seen`` holds the objects on the current path only (cycle guard): the temporary
    # attribute dicts below are freed after use, and a later object reusing a freed id
    # must still be hashed by content
    seen.add(id(obj))
    try:
        _update_contents(h, obj, depth, seen, private)
    finally:
        seen.discard(id(obj))


def _update_contents(h, obj, depth, seen, private=False):
    if isinstance(obj, dict):
        for k in sorted(obj, key=repr):
            h.update(repr(k).encode())
            _update(h, obj[k], depth + 1, seen, private)
        return
    if isinstance(obj, (list, tuple, set, frozenset)):
        items = sorted(obj, key=repr) if isinstance(obj, (set, frozenset)) else obj
        h.update(f"{type(obj).__name__}{len(items)}".encode())
        for v in items:
            _update(h, v, depth + 1, seen, private)
        return
    h.update(f"{type(obj).__module__}.{type(obj).__qualname__}".encode())
    state = getattr(obj, "__dict__", None)
    if state is not None:
        # caches, compiled functions and device copies are not content; with
        # ``private`` (spectral components, whose tables and derived settings
        # live in private attributes) only the known caches are left out
        if private:
            keep = {k: v for k, v in state.items()
                    if k not in _COMPONENT_CACHES and not callable(v)}
        else:
            keep = {k: v for k, v in state.items()
                    if not k.startswith("_") and not callable(v)}
        # settings a class declares as not part of its content (e.g. Parameter.coordinate)
        for k in getattr(type(obj), "_not_content", ()):
            keep.pop(k, None)
        _update(h, keep, depth + 1, seen, private)
    else:
        h.update(repr(obj).encode())


def fingerprint(*objs):
    """Hex SHA-1 of the contents of ``objs``."""
    h = hashlib.sha1()
    for o in objs:
        _update(h, o)
    return h.hexdigest()


def emulator_fingerprint(emu):
    """Content hash of a photometry emulator (terms, tables, bands, redshift,
    covered box); computed once per emulator object and cached on it."""
    if emu is None:
        return "none"
    cached = getattr(emu, "_fingerprint_cache", None)
    if cached is not None:
        return cached
    h = hashlib.sha1()
    _update(h, {"bands": list(getattr(emu, "band_names", [])),
                "zred": getattr(emu, "zred", None),
                "covered": getattr(emu, "covered", None),
                "meta": getattr(emu, "meta", None)})
    for t in getattr(emu, "terms", []):
        _update(h, {k: v for k, v in t.items() if k != "table"})
        if "table" in t:
            _update(h, np.asarray(t["table"]))
    value = h.hexdigest()
    try:
        emu._fingerprint_cache = value
    except AttributeError:
        pass
    return value


def components_fingerprint(components):
    """Content hash of a spectral model (:class:`~spased.spectral.base.ModelComponents`
    or a legacy basis): its description plus every setting, wavelength grid and
    input table its components hold, private attributes included (tables and
    derived arrays live there; ``describe()`` lists only the parameters, so
    e.g. two ``AGNDisk`` break wavelengths gave one repr). Backend caches and
    back-references (``_COMPONENT_CACHES``) and callables are left out; a
    callable tie is identified by its qualified name."""
    if components is None:
        return fingerprint(None)
    h = hashlib.sha1()
    h.update(repr(components).encode())
    subs = getattr(components, "components", None)
    if isinstance(subs, (list, tuple)):
        # the container without its list (each component below, depth counted from it)
        _update(h, {k: v for k, v in vars(components).items()
                    if k != "components" and k not in _COMPONENT_CACHES and not callable(v)},
                0, None, True)
        for c in subs:
            _update(h, c, 0, None, True)
    else:
        _update(h, components, 0, None, True)
    return h.hexdigest()


def _layout_contents(layout):
    out = {"grid": tuple(layout.grid_shape)}
    for name in layout.names:
        spec = layout.spec(name)
        out[name] = {"scope": spec.scope, "n": spec.n, "free": spec.free,
                     "init": None if spec.free else np.asarray(spec.init),
                     "prior": spec.prior, "units": spec.units}
    if getattr(layout, "derived", ()):
        out["derived"] = list(layout.derived)
    return out


def model_fingerprint(model, include_state=False):
    """Content hash of a scene model's definition: parameter layout (fixed
    values, free/fixed, priors), grid, spectral components, spatial priors
    and emulator. ``include_state``: also the current free values (the
    sampler's reference point)."""
    g = model.pixel_grid
    parts = [_layout_contents(model.layout),
             (g.n_y, g.n_x, float(g.pixel_scale), tuple(getattr(g, "center", (0.0, 0.0)))),
             components_fingerprint(getattr(model, "components", None)),
             getattr(model, "spatial_priors", None),
             emulator_fingerprint(getattr(model, "emulator", None)),
             bool(getattr(model, "trim_wavelengths", True))]
    if include_state:
        parts.append(np.asarray(model.theta, dtype=np.float64))
    return fingerprint(*parts)


def observations_fingerprint(observations):
    """Content hash of model-grid observations: fluxes, uncertainties, masks,
    PSFs, filters, scales and offsets."""
    parts = []
    for o in observations:
        # "mask" hashes the good pixels, as before 2026-12-09 when ImageObservation.mask
        # meant True = good, so that existing stage records keep their fingerprints
        parts.append({"flux": np.asarray(o.flux), "unc": np.asarray(o.uncertainty),
                      "mask": np.asarray(o.good), "psf": np.asarray(o.psf),
                      "wave": np.asarray(o._filter.wavelength),
                      "trans": np.asarray(o._filter.transmission),
                      "scales": (o.pixel_scale, o.model_pixel_scale),
                      "offset": tuple(getattr(o, "spatial_offset", (0.0, 0.0))),
                      "partial": bool(getattr(o, "allow_partial_overlap", False))})
    return fingerprint(parts)


def observation_set_fingerprint(obs_set):
    """Content hash of an :class:`~spased.observation.ObservationSet`."""
    parts = []
    for b in obs_set.bands:
        parts.append({k: (np.asarray(v.wavelength), np.asarray(v.transmission))
                      if k == "filter" else v for k, v in b.items()
                      if k not in ("notes", "psf_shape")})
    return fingerprint(parts)
