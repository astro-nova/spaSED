"""Field-shaped parameters of a 2D scene model and their flat layout.

A scene parameter is either **shared** (one value, or a length-``N`` vector,
for the whole scene) or **spatial** (a map over the model grid, with ``N``
components per pixel). :class:`ParameterLayout` stores every parameter in
its natural *field* shape,

=================  =====================================
shared             ``(N,)``
spatial, N == 1    ``(n_y, n_x)``
spatial, N > 1     ``(n_y, n_x, N)``
=================  =====================================

and confines flattening to one place, the flat vector ``theta`` of the free
parameters that the samplers, optimizers and preconditioners work on.

Flat order (the storage contract)
---------------------------------
Free parameters appear in declaration order, shared ones first, then the
spatial ones. Each occupies a contiguous block holding its field in C order:
for a spatial parameter that is pixel-major (row-major over the grid) with
the components last, i.e. ``theta[index].reshape(n_y, n_x[, N])``. This is
exactly the order the ``ProspectorParams``-based scene model produced from
its per-pixel tiled configuration, so theta vectors, samples, ``mass_chol``
blocks and stored warmup results from before this module stay valid.

Priors are not tiled per pixel. A prior whose parameters are scalars (or
one value per component) broadcasts over the field; a spatially varying
prior may give its parameters one value per pixel, as a grid.
"""

from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np


__all__ = ["ParameterLayout", "ParameterSpec", "pixel_block_indices",
           "free_shared_indices"]


_SCOPES = ("shared", "spatial")


@dataclass(frozen=True, eq=False)
class ParameterSpec:
    """One scene parameter.

    Attributes
    ----------
    name : str
    scope : {"shared", "spatial"}
    n : int
        Components: the vector length of a shared parameter, the number per
        pixel of a spatial one.
    shape : tuple of int
        Field shape (see the module docstring).
    free : bool
    init : ndarray
        Initial (free) or fixed value, field-shaped and read-only.
    prior : Prior or None
        The configured prior, with any per-pixel parameters reshaped to the
        field so that it broadcasts against a field-shaped value.
    units : str
    index : slice or None
        Position in the flat ``theta`` (free parameters only).
    """

    name: str
    scope: str
    n: int
    shape: tuple
    free: bool
    init: np.ndarray = field(repr=False)
    prior: object = None
    units: str = ""
    index: slice = None

    @property
    def spatial(self):
        return self.scope == "spatial"

    @property
    def size(self):
        return int(np.prod(self.shape))


def _field_shape(scope, n, grid_shape):
    if scope == "shared":
        return (n,)
    return tuple(grid_shape) if n == 1 else (*grid_shape, n)


def _as_field(value, name, n, shape, what):
    """Broadcast ``value`` to the field ``shape``.

    Accepts a scalar, one value per component (``n``) or a full field (any
    array with ``prod(shape)`` elements, taken in C order).
    """
    v = np.asarray(value, dtype=float)
    size = int(np.prod(shape))
    if v.size == 1:
        out = np.full(shape, float(v.reshape(())))
    elif v.size == n:
        out = np.broadcast_to(v.reshape(n), shape).copy()
    elif v.size == size:
        out = v.reshape(shape).copy()
    else:
        raise ValueError(
            f"{name!r}: {what} has {v.size} values; expected 1, {n} (one per "
            f"component) or {size} (the full {shape} field)")
    return out


def _field_prior(prior, name, n, shape):
    """Copy of ``prior`` whose parameters broadcast against the field ``shape``.

    Scalar and per-component parameters are left to broadcast; parameters
    with one value per pixel (per pixel and component) become grids.
    """
    if prior is None:
        return None
    prior = deepcopy(prior)
    size = int(np.prod(shape))
    for key in getattr(prior, "prior_params", ()):
        if key not in prior.params:
            continue
        v = np.asarray(prior.params[key])
        if v.size <= 1:
            continue
        if v.size == n:
            prior.params[key] = v.reshape(n)
        elif v.size == size:
            prior.params[key] = v.reshape(shape)
        elif len(shape) == 3 and v.size == size // n:
            # One value per pixel, shared by the components.
            prior.params[key] = v.reshape(*shape[:2], 1)
        else:
            raise ValueError(
                f"{name!r}: prior parameter {key!r} has {v.size} values; "
                f"expected 1, {n} (one per component) or {size} (the full "
                f"{shape} field)")
    return prior


def pixel_block_indices(spatial_names, n_per_pixel, theta_index, n_pix):
    """The ``(n_pix, n_block)`` index table for per-pixel block transforms.

    Single source of truth for the per-pixel block layout, shared by the
    ``mass_chol`` transform and the block-IMM estimators. Free spatial
    parameters in declaration order; a multi-component parameter contributes
    its components in order. For pixel ``i`` and block column ``k``
    corresponding to ``(name, c)``, the flat index is
    ``theta_index[name].start + i * n_per_pixel[name] + c``.

    Returns
    -------
    indices : ndarray of shape ``(n_pix, n_block)`` and dtype int32
    layout : list of (name, component_index) of length n_block
    """
    cols = []
    layout = []
    for name in spatial_names:
        if name not in theta_index:
            continue
        npp = n_per_pixel[name]
        start = int(theta_index[name].start)
        for c in range(npp):
            cols.append(start + np.arange(n_pix, dtype=np.int32) * npp + c)
            layout.append((name, c))
    indices = (np.stack(cols, axis=1) if cols else
               np.empty((n_pix, 0), dtype=np.int32))
    return indices, layout


def free_shared_indices(shared_names, theta_index):
    """Flat ``theta`` indices of the free shared parameters.

    Single source of truth for the shared axis of the ``shared_coupling``
    transform and its estimators.

    Returns
    -------
    indices : ndarray of shape ``(n_shared,)`` and dtype int32
        Declaration order; multi-component params contribute their components
        in order. Fixed shared params are omitted.
    layout : list of (name, component_index) of length n_shared
    """
    indices, layout = [], []
    for name in shared_names:
        if name not in theta_index:
            continue
        inds = theta_index[name]
        for c, i in enumerate(range(inds.start, inds.stop)):
            indices.append(i)
            layout.append((name, c))
    return np.asarray(indices, dtype=np.int32), layout


class ParameterLayout:
    """Field shapes, priors and the flat ``theta`` layout of a scene.

    Immutable after construction. ``Model`` builds one from its two
    configuration dicts; the forward model, the log-posterior, the spatial
    priors and the preconditioners all read their parameter bookkeeping from
    it.

    Parameters
    ----------
    shared_config, spatial_config : dict
        ``{name: spec}`` with Prospector-style specs: ``N`` (components;
        default 1), ``isfree`` (default False), ``init``, ``prior`` (required
        when free), ``units``. A spatial ``init`` or prior parameter may be a
        scalar, one value per component, or one value per pixel (a grid of
        shape ``(n_y, n_x)`` or ``(n_y, n_x, N)``, or the same values
        flattened in C order). ``depends_on`` is not supported: tie
        parameters in the spectral model instead.
    grid_shape : (int, int)
        ``(n_y, n_x)`` of the model grid.
    derived : list, optional
        Sources that generate spatial fields from shared parameters
        (:mod:`spased.models.source_profiles`, e.g. a point-source AGN
        generating ``log_lagn_5500``). Each generated field is configured as a
        fixed spatial parameter (its ``init`` is unused); :meth:`unpack` and
        :meth:`initial_params` return the generated values, so every consumer
        of the parameters sees them. Not in ``theta``.
    """

    def __init__(self, shared_config, spatial_config, grid_shape, derived=None):
        n_y, n_x = (int(v) for v in grid_shape)
        if n_y < 1 or n_x < 1:
            raise ValueError(f"grid_shape must be positive, got {grid_shape}")
        self._grid_shape = (n_y, n_x)
        both = set(shared_config) & set(spatial_config)
        if both:
            raise ValueError(f"Parameters {sorted(both)} are both shared and "
                             "spatial")

        specs = {}
        count = 0
        for scope, config in zip(_SCOPES, (shared_config, spatial_config)):
            for name, entry in config.items():
                if entry.get("depends_on") is not None:
                    raise TypeError(
                        f"Model does not support 'depends_on' "
                        f"(parameter {name!r}). Tie it in the spectral model "
                        "instead, e.g. ModelComponents([...], param_ties="
                        "{'gas_logz': 'logzsol'}), and leave it out of the "
                        "config.")
                n = int(entry.get("N", 1))
                if n < 1:
                    raise ValueError(f"{name!r}: N must be >= 1, got {n}")
                shape = _field_shape(scope, n, self._grid_shape)
                if "init" not in entry and scope == "shared":
                    raise KeyError(f"Shared parameter {name!r} has no 'init'")
                init = _as_field(entry.get("init", 0.0), name, n, shape, "init")
                init.setflags(write=False)
                free = bool(entry.get("isfree", False))
                prior = entry.get("prior")
                if free and prior is None:
                    raise ValueError(f"Free parameter {name!r} has no prior")
                index = None
                if free:
                    size = int(np.prod(shape))
                    index = slice(count, count + size)
                    count += size
                specs[name] = ParameterSpec(
                    name=name, scope=scope, n=n, shape=shape, free=free,
                    init=init, prior=_field_prior(prior, name, n, shape),
                    units=entry.get("units", ""), index=index)
        self._specs = specs
        self._ndim = count
        self._shared = tuple(k for k, s in specs.items() if not s.spatial)
        self._spatial = tuple(k for k, s in specs.items() if s.spatial)
        self._theta_index = {k: s.index for k, s in specs.items() if s.free}
        derived = tuple(derived or ())
        seen = set()
        for src in derived:
            src.validate(specs)
            if src.field in seen:
                raise ValueError(f"field {src.field!r} is generated by more than one source")
            seen.add(src.field)
        bad = [n for src in derived for n in src.input_names() if n in seen]
        if bad:
            raise ValueError(f"derived fields {sorted(set(bad))} cannot be inputs of another source")
        self._derived = derived

    # ------------------------------------------------------------------
    # Structure
    # ------------------------------------------------------------------

    @property
    def grid_shape(self):
        """``(n_y, n_x)`` of the model grid."""
        return self._grid_shape

    @property
    def n_pix(self):
        return self._grid_shape[0] * self._grid_shape[1]

    @property
    def ndim(self):
        """Length of the flat free-parameter vector ``theta``."""
        return self._ndim

    @property
    def names(self):
        """All parameter names, shared first, in declaration order."""
        return self._shared + self._spatial

    @property
    def shared_names(self):
        return self._shared

    @property
    def spatial_names(self):
        return self._spatial

    @property
    def free_names(self):
        return tuple(self._theta_index)

    @property
    def theta_index(self):
        """``{name: slice}`` of the free parameters in ``theta`` (a copy)."""
        return dict(self._theta_index)

    @property
    def derived(self):
        """The sources generating derived fields (a tuple; empty without)."""
        return getattr(self, "_derived", ())

    @property
    def derived_names(self):
        """Names of the generated (derived) spatial fields."""
        return tuple(src.field for src in self.derived)

    def derived_source(self, name):
        """The source generating field ``name``."""
        for src in self.derived:
            if src.field == name:
                return src
        raise KeyError(f"{name!r} is not a derived field")

    def derived_bounds(self, name):
        """``(lo, hi)`` of the source's log10 total luminosity prior: the range
        of a derived log-luminosity field's largest pixel value (a fraction is
        at most 1). Used for reference amplitudes (photometry emulator)."""
        src = self.derived_source(name)
        lo, hi = self.field_bounds(src.luminosity)
        return float(np.min(lo)), float(np.max(hi))

    @property
    def n_per_pixel(self):
        """``{name: N}`` for every spatial parameter (a copy)."""
        return {k: self._specs[k].n for k in self._spatial}

    def __contains__(self, name):
        return name in self._specs

    def __iter__(self):
        return iter(self.names)

    def __len__(self):
        return len(self._specs)

    def spec(self, name):
        """The :class:`ParameterSpec` of ``name``."""
        try:
            return self._specs[name]
        except KeyError:
            raise KeyError(f"{name!r} is not a parameter of this scene") from None

    def is_free(self, name):
        return name in self._theta_index

    def field_shape(self, name):
        return self.spec(name).shape

    def as_field(self, name, value):
        """``value`` broadcast to ``name``'s field shape (as for ``init``)."""
        spec = self.spec(name)
        return _as_field(value, name, spec.n, spec.shape, "value")

    # ------------------------------------------------------------------
    # Packing
    # ------------------------------------------------------------------

    def unpack(self, theta, xp=None):
        """Field-shaped values of every parameter.

        Free parameters come from ``theta``, fixed ones from their ``init``.

        Parameters
        ----------
        theta : array of shape ``(ndim,)``
        xp : module, optional
            ``numpy`` for host arrays (copies, float64). Default
            ``jax.numpy``: traceable, with the fixed values at the working
            float dtype.

        Returns
        -------
        params : dict of str -> array
        """
        if xp is None or xp is not np:
            import jax.numpy as jnp
            from ..utils.jax_dtype import float_dtype
            xp, dtype = jnp, float_dtype()
        else:
            theta = np.asarray(theta, dtype=float)
        if tuple(theta.shape) != (self._ndim,):
            raise ValueError(f"theta has shape {tuple(theta.shape)}, "
                             f"expected ({self._ndim},)")
        out = {}
        for name, spec in self._specs.items():
            if xp is np:
                out[name] = (theta[spec.index].reshape(spec.shape).copy()
                             if spec.free else spec.init.copy())
            elif spec.free:
                out[name] = theta[spec.index].reshape(spec.shape)
            else:
                out[name] = xp.asarray(spec.init, dtype=dtype)
        for src in self.derived:
            out[src.field] = src.field_values(out, self._grid_shape, xp)
        return out

    def pack(self, params):
        """Flat ``theta`` of the free parameters in ``params``.

        Values may be field-shaped or flattened in C order.
        """
        theta = np.empty(self._ndim, dtype=float)
        for name, index in self._theta_index.items():
            if name not in params:
                raise KeyError(f"Free parameter {name!r} is missing")
            value = np.asarray(params[name], dtype=float)
            if value.size != index.stop - index.start:
                raise ValueError(
                    f"{name!r} has {value.size} values, expected "
                    f"{index.stop - index.start} ({self._specs[name].shape})")
            theta[index] = value.reshape(-1)
        return theta

    def initial_params(self):
        """``{name: field}`` of the initial values (writable copies; derived
        fields generated from the initial values of their sources' inputs)."""
        out = {name: spec.init.copy() for name, spec in self._specs.items()}
        for src in self.derived:
            out[src.field] = np.asarray(src.field_values(out, self._grid_shape, np), float)
        return out

    def initial_theta(self):
        return self.pack(self.initial_params())

    def locate(self, i):
        """Where flat index ``i`` lives: ``(name, pixel, component)``.

        ``pixel`` is ``(iy, ix)`` for a spatial parameter, else None;
        ``component`` is None for single-component parameters.
        """
        i = int(i)
        for name, index in self._theta_index.items():
            if index.start <= i < index.stop:
                spec = self._specs[name]
                offset = i - index.start
                if not spec.spatial:
                    return name, None, (offset if spec.n > 1 else None)
                pix, comp = divmod(offset, spec.n)
                return (name, divmod(pix, self._grid_shape[1]),
                        comp if spec.n > 1 else None)
        raise IndexError(f"theta index {i} out of range [0, {self._ndim})")

    def labels(self):
        """One label per ``theta`` entry: ``name``, ``name[c]``,
        ``name[iy,ix]`` or ``name[iy,ix,c]``."""
        out = []
        for name, index in self._theta_index.items():
            spec = self._specs[name]
            if spec.size == 1:
                out.append(name)
                continue
            for pos in np.ndindex(*spec.shape):
                out.append(f"{name}[{','.join(str(p) for p in pos)}]")
        return out

    # ------------------------------------------------------------------
    # Prior-derived quantities (the one authoritative definition)
    # ------------------------------------------------------------------

    def field_bounds(self, name):
        """Prior support ``(lo, hi)`` of ``name``, each field-shaped.

        Priors without bounds (or without a ``bounds`` method) give
        ``(-inf, inf)``.
        """
        spec = self.spec(name)
        lo, hi = -np.inf, np.inf
        if spec.prior is not None:
            try:
                lo, hi = spec.prior.bounds()
            except (NotImplementedError, AttributeError):
                pass
        return (np.broadcast_to(np.asarray(lo, dtype=float), spec.shape).copy(),
                np.broadcast_to(np.asarray(hi, dtype=float), spec.shape).copy())

    def bounds(self):
        """Flat ``(lo, hi)`` prior bounds over ``theta``."""
        lo = np.full(self._ndim, -np.inf)
        hi = np.full(self._ndim, np.inf)
        for name, index in self._theta_index.items():
            flo, fhi = self.field_bounds(name)
            lo[index] = flo.reshape(-1)
            hi[index] = fhi.reshape(-1)
        return lo, hi

    def field_scale(self, name):
        """Half the central 68% prior interval of ``name``, field-shaped."""
        from ..priors.scales import prior_half_width
        spec = self.spec(name)
        if spec.prior is None:
            raise ValueError(f"{name!r} has no prior to set its scale")
        return np.broadcast_to(prior_half_width(spec.prior), spec.shape).copy()

    def prior_scales(self):
        """Flat half-widths of the central 68% prior intervals over ``theta``."""
        scales = np.ones(self._ndim, dtype=float)
        for name, index in self._theta_index.items():
            s = self.field_scale(name).reshape(-1)
            if not np.all(np.isfinite(s) & (s > 0)):
                raise ValueError(f"Prior scale of {name!r} must be finite and "
                                 "positive")
            scales[index] = s
        return scales

    def build_log_prior(self):
        """JAX ``theta -> sum of the parameter log-priors``.

        Each free parameter's prior is evaluated on its field-shaped value
        (priors broadcast; nothing is tiled). Prior parameters are copied
        into JAX arrays now, at the current working dtype.
        """
        import jax.numpy as jnp
        from ..priors.parameter_prior import build_log_prior
        from ..utils.jax_dtype import float_dtype

        terms = [(spec.index, spec.shape, build_log_prior(spec.prior))
                 for spec in self._specs.values() if spec.free]

        def log_prior(theta):
            total = jnp.asarray(0.0, dtype=float_dtype())
            for index, shape, logpdf in terms:
                total = total + jnp.sum(logpdf(theta[index].reshape(shape)))
            return total

        return log_prior

    # ------------------------------------------------------------------
    # Preconditioner index tables
    # ------------------------------------------------------------------

    def pixel_blocks(self):
        """Per-pixel block indices: see :func:`pixel_block_indices`."""
        return pixel_block_indices(self._spatial, self.n_per_pixel,
                                   self._theta_index, self.n_pix)

    def shared_indices(self):
        """Free shared-parameter indices: see :func:`free_shared_indices`."""
        return free_shared_indices(self._shared, self._theta_index)

    # ------------------------------------------------------------------

    def describe(self):
        n_y, n_x = self._grid_shape
        lines = [f"ParameterLayout: {n_y}x{n_x} grid, ndim={self._ndim}"]
        for name, spec in self._specs.items():
            state = (f"free theta[{spec.index.start}:{spec.index.stop}]"
                     if spec.free else "derived" if name in self.derived_names else "fixed")
            prior = "" if spec.prior is None else f" {type(spec.prior).__name__}"
            lines.append(f"  {spec.scope:7s} {name:20s} {str(spec.shape):14s} "
                         f"{state}{prior}")
        lines += [f"  derived: {src.describe()}" for src in self.derived]
        return "\n".join(lines)

    def __repr__(self):
        return self.describe()
