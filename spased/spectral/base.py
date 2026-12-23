"""Core of the modular spectral model.

A :class:`ModelComponents` is an ordered set of *components* that together turn a
parameter dictionary into, for every model pixel, a rest-frame continuum and
a set of emission-line luminosities.  Components come in three kinds:

``emitter``
    Produces named *channels*: continuum channels (``ln L_nu`` in Lsun/Hz on
    the model wavelength grid, shape ``(n_pix, n_wave)``) and/or line channels
    (``L`` in Lsun, shape ``(n_pix, n_lines)``).  Each channel is flagged as
    already attenuated or not.  Examples: an SED emulator, nebular lines, an
    AGN accretion disk.

``stage``
    Transforms existing channels, e.g. dust attenuation or IGM absorption.

``derived``
    Adds parameters and/or quantities computed from other parameters, e.g.
    ``dust1 = dust_ratio * dust2`` or a mapping between parameterisations.

Components talk to each other in two ways:

* **Parameters** are shared by name.  If two components declare ``dust2``
  they see the same (per-pixel) value.
* **Quantities** are physical intermediate products (``sfr_young``,
  ``logzsol``, ``ln_L5500_intrinsic``, ...).  A component lists the
  quantities it ``provides`` and ``requires``; :class:`ModelComponents`
  resolves every requirement once, at construction, in this order:

  1. an explicit tie, ``ties={"sfr_young": ...}``;
  2. the first component that provides it;
  3. a parameter of the same name.

  Anything unresolved raises immediately, naming the component that needs it.
  This is what links e.g. the nebular emission to the SFH of whatever stellar
  emulator is in use, without either knowing about the other.

A parameter can also follow another one, ``param_ties={"gas_logz": "logzsol"}``;
it then stops being a parameter of the model.

Everything numerical is written against an array namespace ``xp`` that is
either :mod:`numpy` or :mod:`jax.numpy`, so the same components serve the
numpy scene model and the jit/grad-able JAX scene model.

Units
-----
continuum : ln L_nu, L_nu in Lsun/Hz, absolute (mass already applied), rest frame
lines     : L in Lsun, rest-frame vacuum wavelengths in Angstrom
"""

from dataclasses import dataclass, field, replace
from collections import OrderedDict

import numpy as np


__all__ = ["Parameter", "OPTIONAL", "Component", "Emitter", "Stage", "is_model_components",
           "Derived", "param_quantity", "ModelComponents", "SpectralOutput",
           "ChannelInfo", "Output",
           "get_xp", "is_jax", "pixel_param", "as_float", "backend_const", "LN10",
           "LN_FLOOR", "SAFE_LOG_FLOOR", "safe_log", "matmul"]

LN10 = float(np.log(10.0))

# Floor for log-luminosities that would otherwise be -inf (float32 safe).
LN_FLOOR = -80.0
# Default floor of safe_log: 1/x^2 stays finite in float32 above it.
SAFE_LOG_FLOOR = 1e-15


def safe_log(x, floor=SAFE_LOG_FLOOR, xp=np):
    """``ln(max(x, floor))`` with finite derivatives of every order.

    Below ``floor`` the value is ``ln(floor)`` and the derivative zero, so value
    and derivative agree. The masked branch is evaluated at ``floor``, not at
    ``x``: ``log(max(x, tiny))`` gives 0 * inf = NaN gradients at ``x = 0`` in
    reverse mode and overflows float32 in second derivatives (``1/x^2``) for
    tiny ``x``. ``floor`` must be negligible in the units of ``x``; ~1e-15 or
    larger keeps second derivatives finite.
    """
    ok = x > floor
    return xp.where(ok, xp.log(xp.where(ok, x, floor)), float(np.log(floor)))


class _Optional:
    """Sentinel default: the parameter may be absent (then it is not in ``p``)."""

    def __repr__(self):
        return "OPTIONAL"

    def __reduce__(self):
        # a singleton compared by identity: pickle/copy resolve to the module's instance
        return "OPTIONAL"


try:            # keep the instance across module reloads (autoreload): other modules
    OPTIONAL    # hold it via ``from .base import OPTIONAL`` and it is compared by identity
except NameError:
    OPTIONAL = _Optional()


def get_xp(backend):
    """Return the array namespace for a backend name or module."""
    if backend is None or backend in ("numpy", "np") or backend is np:
        return np
    if isinstance(backend, str) and backend in ("jax", "jnp"):
        import jax.numpy as jnp
        return jnp
    if hasattr(backend, "asarray"):
        return backend
    raise ValueError(f"Unknown backend {backend!r}; use 'numpy' or 'jax'")


def is_jax(xp):
    return xp is not np


def as_float(x, xp):
    """Convert to the backend's default float type."""
    if xp is np:
        return np.asarray(x, dtype=np.float64)
    return xp.asarray(x, dtype=xp.result_type(float))


def matmul(a, b, xp):
    """``a @ b``; on JAX at full float32 precision.

    On Ampere and newer GPUs JAX otherwise runs float32 matrix products on
    TF32 tensor cores (~1e-3 relative error), which is larger than the noise
    of high-S/N pixels and makes the NUTS energy noisy.
    """
    if xp is np:
        return a @ b
    import jax
    return xp.matmul(a, b, precision=jax.lax.Precision.HIGHEST)


def backend_const(x, xp):
    """Convert a numpy constant for caching; never returns a JAX tracer.

    Inside ``jax.jit`` every jnp operation is staged, so constants that are
    cached across calls must be created under ``ensure_compile_time_eval``.
    """
    if xp is np:
        return np.asarray(x, dtype=np.float64)
    import jax
    with jax.ensure_compile_time_eval():
        return xp.asarray(np.asarray(x), dtype=xp.result_type(float))


@dataclass(frozen=True)
class Parameter:
    """Declaration of a parameter a component reads.

    Parameters
    ----------
    name : str
    default : float, array, None or OPTIONAL
        ``None`` means required; ``OPTIONAL`` means it may be absent.
    units, doc : str
    n : int
        Number of values per pixel (e.g. 6 for ``logsfr_ratios``).
    shared : bool
        Must be one value for the whole scene (e.g. ``zred``).  Returned as a
        scalar (``n == 1``) or ``(n,)`` array instead of per-pixel.
    amplitude : {"", "log10", "linear"}
        Set when the component's output (and everything normalized to it) is
        proportional to ``10**value`` (``"log10"``) or ``value``
        (``"linear"``): an absolute normalization such as ``logmass`` or
        ``log_lagn_5500``. Samplers may use a coordinate adapted to the
        flux level for these parameters (``build_amplitude_map``); ratios to
        another amplitude are not amplitudes.
    coordinate : {"", "log"}
        The variable a sampler should move in: ``"log"`` for a positive scale
        whose fractional changes matter, such as a star formation timescale.
        A hint about geometry only: the prior and the posterior stay those of
        the parameter itself (the sampler includes the Jacobian), values and
        results stay in ``units``, and the prior's lower bound must be above
        zero. Not part of a model's fingerprint.
    """
    name: str
    default: object = None
    units: str = ""
    doc: str = ""
    n: int = 1
    shared: bool = False
    amplitude: str = ""
    coordinate: str = ""

    # fields that describe how to sample a parameter, not what the model is (spased.utils.fingerprint)
    _not_content = ("coordinate",)

    def __post_init__(self):
        if self.coordinate not in ("", "log"):
            raise ValueError(f"Parameter '{self.name}': coordinate={self.coordinate!r} is not supported; "
                             "use \"log\", or leave it out to sample the parameter itself")


@dataclass(frozen=True)
class ChannelInfo:
    """Static description of a channel produced by an emitter.

    Parameters
    ----------
    kind : {"continuum", "lines"}
    attenuated : bool
        True if dust is already applied by the emitter.
    width : None, float or str, optional
        Meaningful only for ``kind="lines"``. Gaussian FWHM of every line in
        this channel, **in km/s** (velocity width). The wavelength width used
        in the filter projection is ``lambda_obs * FWHM_kms / c / (2 sqrt(2
        ln2))``: Doppler broadening is the same fraction of lambda at rest or
        observed wavelength, so a rest-frame FWHM applies unchanged to the
        observed line center.

        * ``None`` (default): delta function, as before.
        * a float: fixed FWHM for every pixel.
        * a str: the name of a **shared** parameter holding the FWHM (km/s),
          declared by the emitter. Read inside the trace (like a free
          ``zred``), so gradients w.r.t. it work. Per-pixel widths are not
          supported -- they would make the line filter matrix per-pixel --
          and :class:`ModelComponents` raises if the name is not a shared
          parameter.

        Lines from channels with *different* width specs are never merged in
        the model's line union, even at the same wavelength -- e.g. a broad
        and a narrow Hbeta channel stay separate entries so their amplitudes
        (and widths) are independent.
    """
    kind: str            # "continuum" or "lines"
    attenuated: bool     # True if dust is already applied by the emitter
    width: object = None


def pixel_param(params, spec, n_pix, xp):
    """Fetch a parameter from a parameter dict and broadcast it per pixel.

    Scalars (or length-``n`` vectors) are treated as shared and broadcast;
    ``n_pix`` (or ``n_pix * n``) sized arrays are treated as spatial.

    Returns
    -------
    value : array of shape ``(n_pix,)`` or ``(n_pix, n)``; scalar or ``(n,)``
        if ``spec.shared``.  ``None`` if the parameter is absent and OPTIONAL.
    """
    val = params.get(spec.name, None)
    if val is None:
        if spec.default is OPTIONAL:
            return None
        if spec.default is None:
            raise KeyError(f"Required parameter '{spec.name}' is missing "
                           f"from the parameter dictionary")
        val = spec.default
    val = as_float(val, xp)
    size = int(np.prod(val.shape)) if val.ndim else 1
    n = spec.n
    if size == 1 and n > 1:
        val = xp.broadcast_to(val.reshape(()), (n,))
        size = n
    if spec.shared:
        if size != n:
            raise ValueError(f"Parameter '{spec.name}' must be shared "
                             f"(size {n}), got size {size}")
        return val.reshape(()) if n == 1 else val.reshape(n)
    if n == 1:
        if size == 1:
            return xp.broadcast_to(val.reshape(()), (n_pix,))
        if size == n_pix:
            return val.reshape(n_pix)
    else:
        if size == n:
            return xp.broadcast_to(val.reshape(1, n), (n_pix, n))
        if size == n_pix * n:
            return val.reshape(n_pix, n)
    raise ValueError(f"Parameter '{spec.name}' has size {size}; expected "
                     f"{n} (shared) or {n_pix * n} (n_pix={n_pix} x {n})")


@dataclass
class Output:
    """What a component returns from ``__call__``.

    ``continuum`` maps channel -> ln L_nu array ``(n_pix, n_wave)``;
    ``continuum_lin`` maps channel -> linear L_nu (use it when the component
    computes linear flux anyway: it saves exp/log passes, which matter for
    gradients); ``lines`` maps channel -> L array ``(n_pix, n_lines_of_channel)``;
    ``quantities`` maps quantity name -> value; ``params`` holds parameter
    overrides visible to later components.
    """
    continuum: dict = field(default_factory=dict)
    lines: dict = field(default_factory=dict)
    quantities: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    continuum_lin: dict = field(default_factory=dict)


class Context:
    """Mutable per-evaluation state passed to every component."""

    def __init__(self, model, n_pix, xp):
        self.model = model
        self.wave = model.wave
        self.n_pix = n_pix
        self.xp = xp
        self.continuum = OrderedDict()   # channel -> ln L_nu or linear L_nu
        self.is_log = {}                 # channel -> True if stored as ln
        self.lines = OrderedDict()       # channel -> L
        self.attenuated = {}             # channel -> bool

    def line_wave(self, channel):
        return self.model.line_waves[channel]

    def lin(self, channel):
        """Linear L_nu of a continuum channel."""
        v = self.continuum[channel]
        if self.is_log[channel]:
            return self.xp.exp(self.xp.clip(v, LN_FLOOR, 87.0))
        return v

    def ln(self, channel):
        """ln L_nu of a continuum channel."""
        v = self.continuum[channel]
        if self.is_log[channel]:
            return v
        return self.xp.log(self.xp.maximum(v, float(np.exp(LN_FLOOR))))


class Component:
    """Base class for all spectral components.

    Subclasses set ``kind`` and fill ``parameters``, ``requires``,
    ``optional_requires`` and ``provides`` (usually in ``__init__``), and
    implement ``__call__(p, q, ctx, xp) -> Output`` where ``p`` is the dict
    of per-pixel parameters and ``q`` the dict of resolved required quantities.
    """
    kind = "component"

    def __init__(self, name=None):
        self.name = name or type(self).__name__
        self.parameters = []
        self.requires = []
        self.optional_requires = []
        self.provides = []
        self._consts = {}
        # original (hardcoded, as read in __call__) parameter name -> current
        # external name; empty until rename_params() is used.
        self._param_rename = {}

    # --- hooks -------------------------------------------------------------
    def wavelength_grid(self):
        """Rest-frame wavelength grid (Angstrom) this component defines, or None."""
        return None

    def setup(self, model):
        """Called once by the ModelComponents after the wavelength grid is set."""
        pass

    def __call__(self, p, q, ctx, xp):
        raise NotImplementedError

    def describe(self):
        return ""

    def rename_params(self, mapping):
        """Expose this component's parameters to the model under new names.

        Parameters are shared *by name*: two instances of the same class
        declaring the same parameter are silently tied together (e.g. two
        ``AGNLines`` both reading ``log_hbeta_to_l5500``). ``rename_params``
        breaks that tie for one instance without touching its code::

            broad = AGNLines(normalization="disk", name="agn_lines_broad")
            broad.rename_params({"log_hbeta_to_l5500": "log_hbeta_broad_to_l5500"})

        ``mapping`` keys are names currently visible on this component --
        either its original (hardcoded) name, or an external name set by an
        earlier ``rename_params`` call. ``__call__`` is completely unaffected:
        it keeps reading ``p['<original name>']``; :class:`ModelComponents`
        builds that alias from the external value before calling it, so
        gradients and everything else work as if the parameter were never
        renamed internally.

        Renaming onto a name another component already declares re-ties the
        two (same rule as any other same-name parameter: it is allowed if
        the declarations agree, and raises if they don't) -- this is how
        intentional sharing across renamed components still works.

        Returns ``self``, for chaining onto the constructor.
        """
        current = {spec.name: spec for spec in self.parameters}
        unknown = set(mapping) - set(current)
        if unknown:
            raise ValueError(
                f"{self.name}: cannot rename unknown parameter(s) {sorted(unknown)}; "
                f"has {sorted(current)}")
        # resolve each mapping key (a *current* name) back to the original,
        # hardcoded name, so repeated renames compose correctly.
        reverse = {cur: orig for orig, cur in self._param_rename.items()}
        resolved = {reverse.get(old, old): new for old, new in mapping.items()}
        self.parameters = [
            replace(spec, name=mapping[spec.name]) if spec.name in mapping else spec
            for spec in self.parameters]
        self._param_rename.update(resolved)
        return self

    # --- helpers -----------------------------------------------------------
    def const(self, key, xp, builder=None):
        """Cache numpy constants converted to the backend of ``xp``."""
        ck = (key, "np" if xp is np else "jax")
        if ck not in self._consts:
            value = builder() if builder is not None else getattr(self, key)
            self._consts[ck] = backend_const(value, xp)
        return self._consts[ck]


class Emitter(Component):
    """A component that produces continuum and/or line channels."""
    kind = "emitter"
    #: dict channel name -> ChannelInfo, set by subclasses
    channels = {}

    def line_wavelengths(self, channel):
        """Rest wavelengths (Angstrom) of the lines of a line channel."""
        raise NotImplementedError


class Stage(Component):
    """A component that transforms existing channels."""
    kind = "stage"
    #: True for dust attenuation: ``evaluate(..., dustfree=True)`` leaves its
    #: change out of the dust-free channels
    attenuates_dust = False


class Derived(Component):
    """Computes parameters/quantities from a function.

    Parameters
    ----------
    func : callable ``f(p, q, xp) -> dict``
        Returns a dict; keys in ``param_names`` become parameter overrides,
        keys in ``quantity_names`` become provided quantities.
    parameters : list of Parameter
        Parameters ``func`` reads.
    requires : list of str
        Quantities ``func`` reads (available in ``q``).
    outputs_params, outputs_quantities : list of str
    """

    kind = "derived"

    def __init__(self, func, parameters=(), requires=(),
                 outputs_params=(), outputs_quantities=(), name=None):
        super().__init__(name=name or getattr(func, "__name__", "derived"))
        self.func = func
        self.parameters = list(parameters)
        self.requires = list(requires)
        self.outputs_params = list(outputs_params)
        self.provides = list(outputs_quantities)

    def __call__(self, p, q, ctx, xp):
        res = self.func(p, q, xp)
        out = Output()
        for k, v in res.items():
            if k in self.outputs_params:
                out.params[k] = v
            elif k in self.provides:
                out.quantities[k] = v
            else:
                raise KeyError(f"{self.name}: output '{k}' not declared")
        return out


def param_quantity(quantity, param, log=False, default=0.0, units="", doc=""):
    """A Derived component that turns a (free) parameter into a quantity.

    Use it to *untie* a quantity from its default provider, e.g. make the
    nebular SFR a free spatial parameter instead of the emulator's SFH::

        ModelComponents([..., param_quantity("sfr_young", "log_sfr_young", log=True)],
                      ties={"sfr_young": "from:log_sfr_young"})

    Parameters
    ----------
    quantity : str   name of the provided quantity
    param : str      parameter name (also the component name)
    log : bool       parameter is log10 of the quantity
    """
    def f(p, q, xp):
        v = p[param]
        return {quantity: 10**v if log else v}
    return Derived(f, parameters=[Parameter(param, default, units, doc)],
                   outputs_quantities=[quantity], name=param)


def _prior_midpoint(prior):
    """Middle of a prior's (finite) bounds, or None."""
    try:
        lo, hi = prior.bounds()
        mid = 0.5 * (np.asarray(lo, dtype=float) + np.asarray(hi, dtype=float))
        return mid if np.all(np.isfinite(mid)) else None
    except Exception:
        return None


_PARAM_KEYS = ("spatial", "free", "prior", "init")


def _param_setting(name, s):
    """Validated ``scene_configs`` settings of one parameter (keys as ``_PARAM_KEYS``)."""
    if not isinstance(s, dict):
        raise TypeError(f"params[{name!r}] must be a dict with keys {_PARAM_KEYS}, "
                        f"got {type(s).__name__}")
    bad = set(s) - set(_PARAM_KEYS)
    if bad:
        raise KeyError(f"params[{name!r}]: unknown keys {sorted(bad)}; "
                       f"allowed: {_PARAM_KEYS}")
    prior = s.get("prior")
    out = {"spatial": bool(s.get("spatial", False)),
           "free": bool(s.get("free", prior is not None)), "prior": prior}
    if out["free"] and prior is None:
        raise ValueError(f"'{name}' is free but has no prior")
    if s.get("init") is not None:
        out["init"] = s["init"]
    return out


@dataclass
class SpectralOutput:
    """Result of :meth:`ModelComponents.evaluate`.

    Attributes
    ----------
    wave : ndarray (n_wave,)
        Rest-frame wavelength grid, Angstrom.
    ln_lnu : array (n_pix, n_wave)
        ln of the total continuum L_nu in Lsun/Hz (absolute).
    lnu : array (n_pix, n_wave)
        The same in linear units (use this for photometry).
    line_wave : ndarray (n_lines,)
        Rest-frame wavelengths of the model line list (union over emitters).
    line_lum : array (n_pix, n_lines) or None
        Total line luminosities in Lsun (after attenuation stages).
    channels : dict
        Per-channel arrays (continuum: ln L_nu, lines: L on channel's own
        line list) after all stages.
    quantities : dict
        All provided quantities, keyed ``"component.quantity"``.
    dustfree_channels : dict
        With ``evaluate(..., dustfree=True)``: every channel after all stages
        except dust attenuation (continuum: linear L_nu, lines: L), else empty.
    """
    wave: np.ndarray
    ln_lnu: object
    lnu: object
    line_wave: np.ndarray
    line_lum: object
    channels: dict
    quantities: dict
    dustfree_channels: dict = field(default_factory=dict)


_KIND_RANK = {"derived": 0, "emitter": 1, "stage": 2}


def is_model_components(obj):
    """``isinstance(obj, ModelComponents)``, robust to module reloading.

    After ``importlib.reload`` / ``%autoreload`` an object built before the
    reload is an instance of the *old* class object, so a plain isinstance
    check against the new one fails; compare class names along the MRO.
    """
    return any(c.__name__ == "ModelComponents" for c in type(obj).__mro__)


class ModelComponents:
    """Composable per-pixel spectral model.

    Parameters
    ----------
    components : list of Component
    ties : dict, optional
        Explicit sources for required quantities.  Values can be
        ``"param:<name>"`` (read a parameter, which becomes declared),
        ``"from:<component name>"`` (use that component's provided value),
        or a callable ``f(p, xp) -> array``.  A key can be qualified as
        ``"<component>.<quantity>"`` to tie only for one consumer.
    param_ties : dict, optional
        Parameters that follow other parameters instead of being set, e.g.
        ``{"gas_logz": "logzsol"}`` (gas-phase metallicity equal to the
        stellar one, in every pixel) or
        ``{"gas_logz": lambda p, xp: p["logzsol"] - 0.2}``.  Values are a
        parameter name or a callable ``f(p, xp)`` returning the per-pixel
        value.  A tied parameter is no longer a parameter of the model: it is
        left out of ``parameters`` and ``scene_configs``, every component that
        reads it sees the tied value, and passing it to :meth:`evaluate`
        raises.  Ties are computed from the parameter values before any
        component runs, in the order given.
    wave : array, optional
        Rest-frame wavelength grid.  Default: the first emitter that defines one.
    backend : "numpy" or "jax"
        Default array backend for :meth:`evaluate`.
    """

    def __init__(self, components, ties=None, param_ties=None, wave=None,
                 backend="numpy"):
        self.components = list(components)
        names = [c.name for c in self.components]
        dup = {n for n in names if names.count(n) > 1}
        if dup:
            raise ValueError(f"Component names must be unique; duplicated: {dup}")
        self._by_name = {c.name: c for c in self.components}
        self.ties = dict(ties or {})
        self.param_ties = OrderedDict(param_ties or {})
        self.xp = get_xp(backend)

        # --- wavelength grid ---
        if wave is None:
            for c in self.components:
                w = c.wavelength_grid()
                if w is not None:
                    wave = w
                    break
        if wave is None:
            raise ValueError("No component defines a wavelength grid; pass wave=")
        self.wave = np.asarray(wave, dtype=np.float64)

        # --- channels ---
        self.channels = OrderedDict()
        for c in self.components:
            for ch, info in getattr(c, "channels", {}).items():
                if ch in self.channels:
                    raise ValueError(f"Channel '{ch}' produced by two components")
                self.channels[ch] = (c.name, info)

        for c in self.components:
            c.setup(self)

        # --- parameters (union); collected before the line union so a
        # str-valued ChannelInfo.width can be checked against it ---
        self._collect_parameters()

        # --- line list (union over line channels) ---
        self.line_waves = OrderedDict()
        for ch, (cname, info) in self.channels.items():
            if info.kind == "lines":
                self.line_waves[ch] = np.asarray(
                    self._by_name[cname].line_wavelengths(ch), dtype=np.float64)
        self._build_line_union()

        # --- quantity resolution ---
        self._resolve_quantities()
        self._order = self._toposort()
        # tell providers which of their quantities are actually used
        for c in self.components:
            c.consumed = set()
        for (cname, qn), src in self._sources.items():
            if src is not None and src[0] == "component":
                self._by_name[src[1]].consumed.add(qn)

        #: True when the grid was trimmed (by a component's ``wave_range`` or
        #: by :meth:`restrict_wave`)
        self.wave_trimmed = any(getattr(c, "wave_trimmed", False)
                                for c in self.components)
        self._refuse_trimmed_far_ir()

    def _refuse_trimmed_far_ir(self):
        """Components that integrate over the far-IR of the model grid (their
        energy normalisation would change) refuse a grid that was trimmed."""
        if not self.wave_trimmed:
            return
        need = [c.name for c in self.components
                if getattr(c, "needs_full_ir", False)]
        if need:
            raise ValueError(
                f"The wavelength grid was trimmed (ends at "
                f"{self.wave.max():.3g} AA), but {need} integrate over the "
                "far-IR of the model grid; use the full grid with these "
                "components")

    def restrict_wave(self, lo, hi):
        """A copy of this model on the rest-frame range ``[lo, hi]`` [AA].

        The grid belongs to the model. A component with spectra tabulated on
        it (e.g. :class:`~spased.spectral.ssp.SSPStars`) defines it and must
        support ``restrict_wave`` (it cuts its tables); a grid given with
        ``wave=`` and defined by no component is sliced here. The range is
        widened to contain 5000-6000 AA (the L5500 normalisations need a
        contiguous grid around 5500 AA). The other components are copied and
        set up again on the new grid. This model is not changed. Raises
        ``NotImplementedError`` if the grid cannot be restricted and
        ``ValueError`` if a component needs the far-IR of the grid.
        """
        import copy
        owner = next((c for c in self.components
                      if c.wavelength_grid() is not None), None)
        wave = None
        if owner is None:
            lo_, hi_ = min(float(lo), 5000.0), max(float(hi), 6000.0)
            wave = self.wave[(self.wave >= lo_) & (self.wave <= hi_)]
        elif (len(owner.wavelength_grid()) != len(self.wave)
                or not np.allclose(owner.wavelength_grid(), self.wave)):
            raise NotImplementedError(
                f"the model grid differs from the one {type(owner).__name__} defines")
        elif not hasattr(owner, "restrict_wave"):
            raise NotImplementedError(
                f"{type(owner).__name__} cannot restrict its wavelength grid")
        comps = []
        for c in self.components:
            if c is owner:
                comps.append(c.restrict_wave(lo, hi))
            else:
                nc = copy.copy(c)
                nc._consts = {}
                comps.append(nc)
        new = ModelComponents(comps, ties=self.ties, param_ties=self.param_ties,
                              wave=wave)
        new.wave_trimmed = True
        new._refuse_trimmed_far_ir()
        new.xp = self.xp
        return new

    def __getstate__(self):
        # the array namespace is a module: pickled by name, imported again on load
        state = dict(self.__dict__)
        state["xp"] = self.xp.__name__
        return state

    def __setstate__(self, state):
        import importlib
        self.__dict__.update(state)
        if isinstance(self.xp, str):
            self.xp = importlib.import_module(self.xp)

    # ------------------------------------------------------------------
    # construction helpers
    # ------------------------------------------------------------------
    def _validate_line_width(self, ch, info):
        """Check a line channel's ``ChannelInfo.width``.

        ``None`` or a float pass through. A str must name a shared parameter
        of this model (per-pixel widths would make the line filter matrix
        per-pixel; see :class:`ChannelInfo`); it is returned under its
        external name if the emitter's parameters were renamed.
        """
        width = info.width
        if width is None or isinstance(width, (int, float)):
            return width
        if isinstance(width, str):
            width = self._by_name[self.channels[ch][0]]._param_rename.get(width, width)
            spec = self.parameters.get(width)
            if spec is None:
                raise ValueError(f"Channel '{ch}': line width parameter {width!r} "
                                 f"is not a parameter of this model")
            if not spec.shared:
                raise ValueError(f"Channel '{ch}': line width parameter {width!r} "
                                 f"must be shared (declared with shared=True); "
                                 f"per-pixel line widths are not supported")
            return width
        raise TypeError(f"Channel '{ch}': width must be None, a float (FWHM km/s) "
                        f"or a shared parameter name, got {width!r}")

    def _build_line_union(self, tol=0.5):
        """Union line list; lines of *different* channels within ``tol`` AA merge.

        Lines within one channel are never merged, so e.g. the full FSPS list
        survives intact and AGN lines map onto its entries. Lines never merge
        across channels with a different ``ChannelInfo.width`` spec either
        (even at the same wavelength), so e.g. a broad and a narrow Hbeta
        channel stay separate union entries with independent amplitudes.
        Sets ``self.line_wave`` and ``self.line_width`` (parallel arrays/lists).
        """
        union = []
        union_width = []
        assign = {}
        for ch, w in self.line_waves.items():
            info = self.channels[ch][1]
            width = self._validate_line_width(ch, info)
            taken = set()
            slots = []
            for lam in w:
                cand = [j for j, u in enumerate(union)
                        if abs(lam - u) < tol and j not in taken
                        and union_width[j] == width]
                if cand:
                    j = min(cand, key=lambda j: abs(lam - union[j]))
                else:
                    union.append(float(lam))
                    union_width.append(width)
                    j = len(union) - 1
                taken.add(j)
                slots.append(j)
            assign[ch] = slots
        order = np.argsort(union, kind="stable")
        rank = np.empty(len(union), dtype=int)
        rank[order] = np.arange(len(union))
        self.line_wave = np.asarray(union, dtype=np.float64)[order]
        self.line_width = [union_width[i] for i in order]
        self._line_maps = {}
        for ch, slots in assign.items():
            m = np.zeros((len(slots), len(self.line_wave)))
            m[np.arange(len(slots)), rank[slots]] = 1.0
            self._line_maps[ch] = m

    def _collect_parameters(self):
        self.parameters = OrderedDict()
        self._param_owners = {}
        extra = []
        for key, src in self.ties.items():
            if isinstance(src, str) and src.startswith("param:"):
                extra.append(Parameter(src[len("param:"):], default=None,
                                       doc=f"tied to quantity '{key}'"))
        for c in self.components:
            for spec in c.parameters:
                self._add_param(spec, c.name)
        for spec in extra:
            self._add_param(spec, "ties")
        self._tie_parameters()
        # parameters computed by a Derived component are not free parameters
        self.derived_parameters = OrderedDict()
        for c in self.components:
            for name in getattr(c, "outputs_params", ()):
                if name in self.parameters:
                    self.derived_parameters[name] = self.parameters.pop(name)

    def _tie_parameters(self):
        """Move ``param_ties`` targets out of the parameter list."""
        self.tied_parameters = OrderedDict()
        for name, src in self.param_ties.items():
            if name not in self.parameters:
                raise ValueError(f"param_ties: '{name}' is not a parameter of this model")
            spec = self.parameters.pop(name)
            if isinstance(src, str):
                if src == name:
                    raise ValueError(f"param_ties: '{name}' is tied to itself")
                sspec = self.parameters.get(src, self.tied_parameters.get(src))
                if sspec is None:
                    raise ValueError(f"param_ties: '{name}' is tied to '{src}', which is "
                                     f"not a parameter of this model (or a tie listed "
                                     f"after it)")
                if sspec.n != spec.n or (spec.shared and not sspec.shared):
                    raise ValueError(f"param_ties: cannot tie '{name}' (n={spec.n}, "
                                     f"shared={spec.shared}) to '{src}' (n={sspec.n}, "
                                     f"shared={sspec.shared})")
            elif not callable(src):
                raise ValueError(f"param_ties: '{name}' must map to a parameter name "
                                 f"or a callable f(p, xp), got {src!r}")
            self.tied_parameters[name] = spec

    def _add_param(self, spec, owner):
        name = spec.name
        if name in self.parameters:
            old = self.parameters[name]
            if old.n != spec.n or old.shared != spec.shared:
                raise ValueError(f"Parameter '{name}' declared inconsistently "
                                 f"by {self._param_owners[name]} and {owner}")
            # required wins over defaults; OPTIONAL loses to anything
            if spec.default is None or old.default is OPTIONAL:
                self.parameters[name] = spec
            self._param_owners[name].append(owner)
        else:
            self.parameters[name] = spec
            self._param_owners[name] = [owner]

    def _resolve_quantities(self):
        self._sources = {}
        providers = OrderedDict()
        for c in self.components:
            for qn in c.provides:
                providers.setdefault(qn, c.name)
        for c in self.components:
            for qn in list(c.requires) + list(c.optional_requires):
                optional = qn not in c.requires
                src = self._find_source(c, qn, providers)
                if src is None and not optional:
                    raise ValueError(
                        f"Component '{c.name}' requires quantity '{qn}', but no "
                        f"component provides it and it is not a parameter. "
                        f"Add a provider, a parameter '{qn}', or "
                        f"ties={{'{qn}': ...}}.")
                self._sources[(c.name, qn)] = src

    def _find_source(self, comp, qn, providers):
        for key in (f"{comp.name}.{qn}", qn):
            if key in self.ties:
                t = self.ties[key]
                if callable(t):
                    return ("callable", t)
                if isinstance(t, str) and t.startswith("param:"):
                    return ("param", t[len("param:"):])
                if isinstance(t, str) and t.startswith("from:"):
                    cname = t[len("from:"):]
                    if cname not in self._by_name or qn not in self._by_name[cname].provides:
                        raise ValueError(f"Tie {key!r}: component '{cname}' "
                                         f"does not provide '{qn}'")
                    return ("component", cname)
                raise ValueError(f"Cannot interpret tie {key!r}: {t!r}")
        if qn in providers and providers[qn] != comp.name:
            return ("component", providers[qn])
        if qn in self.parameters or qn in self.tied_parameters:
            return ("param", qn)
        return None

    def _toposort(self):
        deps = {c.name: set() for c in self.components}
        for (cname, qn), src in self._sources.items():
            if src is not None and src[0] == "component":
                deps[cname].add(src[1])
        pos = {c.name: i for i, c in enumerate(self.components)}
        done, order = set(), []
        remaining = list(self.components)
        while remaining:
            ready = [c for c in remaining if deps[c.name] <= done]
            if not ready:
                raise ValueError("Cyclic quantity dependencies between: "
                                 f"{[c.name for c in remaining]}")
            nxt = min(ready, key=lambda c: (_KIND_RANK.get(c.kind, 1), pos[c.name]))
            order.append(nxt)
            done.add(nxt.name)
            remaining.remove(nxt)
        return order

    # ------------------------------------------------------------------
    # evaluation
    # ------------------------------------------------------------------
    def infer_n_pix(self, params):
        n_pix = 1
        for name, spec in self.parameters.items():
            if spec.shared or name not in params:
                continue
            size = int(np.size(params[name]))
            if size > spec.n:
                n_pix = max(n_pix, size // spec.n)
        return n_pix

    def pixel_params(self, params, n_pix, xp=np):
        """Every declared parameter per pixel, with defaults and ``param_ties`` applied (:func:`pixel_param`)."""
        p = {}
        for name, spec in self.parameters.items():
            v = pixel_param(params, spec, n_pix, xp)
            if v is not None:
                p[name] = v
        for name, src in self.param_ties.items():
            if name in params:
                raise ValueError(
                    f"'{name}' is tied to {src if isinstance(src, str) else 'a function'} "
                    f"(param_ties) and cannot be set; remove it from the parameters")
            v = p[src] if isinstance(src, str) else src(p, xp)
            p[name] = pixel_param({name: v}, self.tied_parameters[name], n_pix, xp)
        return p

    def evaluate(self, params, n_pix=None, xp=None, return_channels=False, dustfree=False):
        """Evaluate the model for every pixel.

        Parameters
        ----------
        params : dict
            Parameter values.  Shared parameters are scalars (or length ``N``),
            spatial ones have ``n_pix`` (or ``n_pix * N``) elements.
        n_pix : int, optional
            Number of pixels; inferred from parameter sizes if omitted.
        xp : module, optional
            Array namespace override (``numpy`` or ``jax.numpy``).
        return_channels : bool
            Also return every channel after all stages.
        dustfree : bool
            Also return every channel without dust attenuation
            (``dustfree_channels``): each stage's change is applied to them
            as its ratio new / old, except a stage's with ``attenuates_dust``
            (:class:`~spased.spectral.attenuation.DustAttenuation`). Other
            stages (IGM, ...) still apply; dust emission is unchanged; a
            channel attenuated by its own emitter stays attenuated.

        Returns
        -------
        SpectralOutput
        """
        xp = self.xp if xp is None else get_xp(xp)
        if n_pix is None:
            n_pix = self.infer_n_pix(params)

        p = self.pixel_params(params, n_pix, xp)
        ctx = Context(self, n_pix, xp)
        provided = {}
        df = {}                                          # dust-free channels (linear)
        for comp in self._order:
            q = {}
            for qn in list(comp.requires) + list(comp.optional_requires):
                src = self._sources.get((comp.name, qn))
                if src is None:
                    continue
                how, what = src
                if how == "component":
                    q[qn] = provided[(what, qn)]
                elif how == "param":
                    q[qn] = p[what]
                else:
                    q[qn] = what(p, xp)
            comp_p = p
            if comp._param_rename:
                comp_p = dict(p)
                for orig, cur in comp._param_rename.items():
                    comp_p[orig] = p[cur]
            out = comp(comp_p, q, ctx, xp)
            if dustfree:
                before_c = {ch: ctx.lin(ch) for ch in (*out.continuum, *out.continuum_lin)
                            if ch in ctx.continuum}
                before_l = {ch: ctx.lines[ch] for ch in out.lines if ch in ctx.lines}
            for k, v in out.params.items():
                spec = self.derived_parameters.get(k)
                p[k] = v if spec is None else pixel_param({k: v}, spec, n_pix, xp)
            for k, v in out.quantities.items():
                provided[(comp.name, k)] = v
            for ch, v in out.continuum.items():
                ctx.continuum[ch] = v
                ctx.is_log[ch] = True
            for ch, v in out.continuum_lin.items():
                ctx.continuum[ch] = v
                ctx.is_log[ch] = False
            for ch, v in out.lines.items():
                ctx.lines[ch] = v
            if dustfree:
                skip = getattr(comp, "attenuates_dust", False)
                for chs, before, now in (((*out.continuum, *out.continuum_lin), before_c, ctx.lin),
                                         (tuple(out.lines), before_l, ctx.lines.__getitem__)):
                    for ch in chs:
                        new = now(ch)
                        if ch not in before:             # a new channel
                            df[ch] = new
                        elif not skip:                   # the stage's factor new / old
                            old = before[ch]
                            safe = xp.where(old != 0, old, 1.0)
                            df[ch] = df[ch] * xp.where(old != 0, new / safe, 1.0)

        # --- sum continuum channels in linear space ---
        # (cheaper than logaddexp, especially for gradients; under jit the
        # log below is dead code if only ``lnu`` is used downstream)
        lnu = None
        for ch in ctx.continuum:
            e = ctx.lin(ch)
            lnu = e if lnu is None else lnu + e
        if lnu is None:
            lnu = xp.full((n_pix, len(self.wave)), float(np.exp(LN_FLOOR)))
        ln_tot = xp.log(lnu)

        # --- map line channels onto the union line list ---
        line_lum = None
        for ch, v in ctx.lines.items():
            contrib = matmul(v, self.const_line_map(ch, xp), xp)
            line_lum = contrib if line_lum is None else line_lum + contrib

        channels = {}
        if return_channels:
            channels.update({ch: ctx.ln(ch) for ch in ctx.continuum})
            channels.update(ctx.lines)
        quantities = {f"{c}.{k}": v for (c, k), v in provided.items()}
        return SpectralOutput(wave=self.wave, ln_lnu=ln_tot, lnu=lnu,
                              line_wave=self.line_wave, line_lum=line_lum,
                              channels=channels, quantities=quantities,
                              dustfree_channels=df)

    def const_line_map(self, ch, xp):
        key = ("_line_map", ch, "np" if xp is np else "jax")
        cache = self.__dict__.setdefault("_consts", {})
        if key not in cache:
            cache[key] = backend_const(self._line_maps[ch], xp)
        return cache[key]

    @property
    def has_lines(self):
        return len(self.line_wave) > 0

    # ------------------------------------------------------------------
    # conveniences
    # ------------------------------------------------------------------
    def spectrum(self, params, n_pix=None, line_sigma_kms=100.0, wave=None):
        """Linear L_nu (Lsun/Hz) with emission lines drawn as Gaussians.

        Numpy only; for plotting and 1D comparisons.  Line flux is spread as
        ``L_line * G(lambda) * lambda^2 / c`` so it integrates to ``L_line``
        over frequency.  Lines from a channel with a declared
        ``ChannelInfo.width`` (FWHM in km/s, fixed or a shared parameter) are
        drawn at that width; every other line uses the flat display sigma
        ``line_sigma_kms`` (km/s, *not* FWHM, as before).

        Returns
        -------
        wave : ndarray (n_wave,)
        lnu : ndarray (n_pix, n_wave)
        """
        from ..sources.constants import lightspeed, ckms
        out = self.evaluate(params, n_pix=n_pix, xp=np)
        w = self.wave if wave is None else np.asarray(wave, dtype=float)
        lnu = np.exp(out.ln_lnu)
        if wave is not None:
            lnu = np.array([np.interp(w, self.wave, row) for row in lnu])
        if out.line_lum is not None and self.has_lines:
            fwhm_to_sigma = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
            sigma_kms = np.full(len(self.line_wave), float(line_sigma_kms))
            for i, width in enumerate(self.line_width):
                if width is None:
                    continue
                fwhm = (float(pixel_param(params, self.parameters[width], 1, np))
                        if isinstance(width, str) else float(width))
                sigma_kms[i] = fwhm * fwhm_to_sigma
            sig = self.line_wave * sigma_kms / ckms
            g = (np.exp(-0.5 * ((w[:, None] - self.line_wave[None, :]) / sig)**2)
                 / (np.sqrt(2 * np.pi) * sig))              # 1/AA
            g = g * (w[:, None]**2 / lightspeed)            # -> 1/Hz
            lnu = lnu + out.line_lum @ g.T
        return w, lnu

    def amplitude_parameters(self):
        """``{name: "log10" | "linear"}``: the parameters some component
        declares as its absolute normalization (``Parameter.amplitude``)."""
        out = OrderedDict()
        for c in self.components:
            for spec in c.parameters:
                if spec.amplitude and spec.name in self.parameters:
                    if out.get(spec.name, spec.amplitude) != spec.amplitude:
                        raise ValueError(f"Parameter '{spec.name}' declared as a "
                                         f"{out[spec.name]} and a {spec.amplitude} "
                                         "amplitude")
                    out[spec.name] = spec.amplitude
        return out

    def sampling_coordinates(self):
        """``{name: "log"}``: the parameters some component asks to be sampled
        in another variable (``Parameter.coordinate``)."""
        return OrderedDict((spec.name, spec.coordinate) for c in self.components
                           for spec in c.parameters
                           if spec.coordinate and spec.name in self.parameters)

    def parameter_table(self):
        """List of dicts describing all parameters (name, n, default, units, owners)."""
        rows = []
        for name, spec in self.parameters.items():
            rows.append(dict(name=name, n=spec.n, shared=spec.shared,
                             default=spec.default, units=spec.units,
                             doc=spec.doc, used_by=list(self._param_owners[name])))
        return rows

    def config_template(self):
        """Prospector-style parameter specs (all fixed at defaults).

        Split the result into ``shared_config`` / ``spatial_config`` and set
        ``isfree`` and priors for the parameters you want to fit.
        """
        cfg = OrderedDict()
        for name, spec in self.parameters.items():
            init = spec.default
            if init is None or init is OPTIONAL:
                init = 0.0
            cfg[name] = {"N": spec.n, "isfree": False,
                         "init": np.atleast_1d(init).astype(float),
                         "units": spec.units}
        return cfg

    def scene_configs(self, params=None, extra_shared=None, *, spatial=(), free=None,
                      init=None):
        """Split all parameters into ``(shared_config, spatial_config)``.

        ``Model(components, params, grid)`` calls this itself; the split
        configs also go into ``Model.from_configs`` (shared first, spatial per
        pixel)::

            T = lambda lo, hi: priors.TopHat(mini=lo, maxi=hi)
            shared, spatial = sm.scene_configs({
                "logmass":    {"spatial": True, "free": True, "prior": T(6, 12),
                               "init": logmass_map},
                "dust2":      {"spatial": True, "free": True, "prior": T(0, 4), "init": 0.3},
                "dust_index": {"free": True, "prior": T(-1, 0.4)},     # shared, fitted
                "zred":       {"init": 0.3},                           # shared, fixed
            })
            model = Model.from_configs(shared, spatial, grid, components=sm)

        Parameters
        ----------
        params : dict name -> dict
            Settings per parameter, all optional:

            ``spatial`` : bool, default False
                One value per pixel; otherwise one value for the whole scene.
            ``free`` : bool, default True if a ``prior`` is given
                Fitted; otherwise fixed at ``init`` or the default.
            ``prior`` : a 1D prior (required if free)
                Its parameters may be ``(n_y, n_x)`` grids for a prior that
                varies over the image.
            ``init`` : float or array
                Starting value (free) or value (fixed); a map for a spatial
                parameter.  A free parameter without ``init`` or a default
                starts at the middle of its prior's bounds.

            Parameters not listed are shared and fixed at their defaults.
        extra_shared : dict, optional
            Additional Prospector-style specs to merge into the shared config
            (e.g. ``lumdist``).
        spatial, free, init : optional
            The same as lists: names that vary per pixel, name -> prior of the
            fitted ones, name -> initial/fixed value.  Not together with ``params``.
        """
        if params is None:
            params = self._params_from_lists(spatial, free or {}, init or {})
        elif spatial or free or init:
            raise TypeError("pass either params or spatial=/free=/init=, not both")
        elif not isinstance(params, dict):
            raise TypeError(f"params must be a dict name -> settings, got "
                            f"{type(params).__name__} (for a list of spatial names use "
                            f"spatial=)")
        settings = {name: _param_setting(name, s) for name, s in params.items()}
        unknown = set(settings) - set(self.parameters)
        tied = unknown & set(self.tied_parameters)
        if tied:
            raise KeyError(f"{sorted(tied)} tied through param_ties; they follow "
                           f"other parameters and cannot be set")
        if unknown:
            raise KeyError(f"Not parameters of this model: {sorted(unknown)} (scene "
                           f"parameters outside the spectral model, e.g. a RadialDecayPrior "
                           f"centre from radial_center_config, go in extra_shared=)")
        shared, spat = OrderedDict(), OrderedDict()
        missing = []
        for name, spec in self.parameters.items():
            st = settings.get(name)
            if spec.default is OPTIONAL and st is None:
                continue
            st = st or {"spatial": False, "free": False}
            if "init" in st:
                val = st["init"]
            elif st["free"] and (spec.default is None or spec.default is OPTIONAL):
                val = _prior_midpoint(st["prior"])
                if val is None:
                    missing.append(name)
                    continue
            elif spec.default is None or spec.default is OPTIONAL:
                missing.append(name)
                continue
            else:
                val = spec.default
            entry = {"N": spec.n, "isfree": st["free"],
                     "init": np.atleast_1d(np.asarray(val, dtype=float)),
                     "units": spec.units}
            if st["free"]:
                entry["prior"] = st["prior"]
            if st["spatial"]:
                if spec.shared:
                    raise ValueError(f"'{name}' must be shared across pixels")
                spat[name] = entry
            else:
                shared[name] = entry
        if missing:
            raise ValueError(f"No default for required parameters {missing}; "
                             f"give them an init")
        shared.update(extra_shared or {})
        return shared, spat

    @staticmethod
    def _params_from_lists(spatial, free, init):
        """``params`` dict equivalent to the ``spatial``/``free``/``init`` lists."""
        params = {}
        for name in list(spatial) + list(free) + list(init):
            s = params.setdefault(name, {"spatial": name in spatial, "free": name in free})
            if name in free:
                s["prior"] = free[name]
            if name in init:
                s["init"] = init[name]
        return params

    def describe(self):
        """Human-readable summary of components, channels, links and parameters."""
        lines = ["ModelComponents", "=" * 13,
                 f"wavelength grid: {len(self.wave)} points, "
                 f"{self.wave.min():.0f}-{self.wave.max():.0f} AA (rest)",
                 f"line list: {len(self.line_wave)} lines", "",
                 "Evaluation order:"]
        for c in self._order:
            lines.append(f"  [{c.kind}] {c.name}")
            chans = getattr(c, "channels", {})
            for ch, info in chans.items():
                lines.append(f"      channel {ch}: {info.kind}, "
                             f"{'pre-attenuated' if info.attenuated else 'intrinsic'}")
            for qn in c.provides:
                lines.append(f"      provides {qn}")
            for qn in list(c.requires) + list(c.optional_requires):
                src = self._sources.get((c.name, qn))
                if src is None:
                    s = "(optional, not available)"
                elif src[0] == "component":
                    s = f"<- {src[1]}"
                elif src[0] == "param":
                    s = f"<- parameter '{src[1]}'"
                else:
                    s = "<- callable tie"
                lines.append(f"      requires {qn} {s}")
            extra = c.describe()
            if extra:
                lines.extend("      " + s for s in extra.splitlines())
        lines += ["", "Parameters (name [n] default units : used by):"]
        for r in self.parameter_table():
            d = "required" if r["default"] is None else r["default"]
            sh = " shared" if r["shared"] else ""
            lines.append(f"  {r['name']:16s} [{r['n']}]{sh} default={d} "
                         f"{r['units']} : {', '.join(r['used_by'])}")
        if self.param_ties:
            lines += ["", "Tied parameters (param_ties):"]
            for name, src in self.param_ties.items():
                s = src if isinstance(src, str) else "callable"
                lines.append(f"  {name:16s} <- {s} : "
                             f"{', '.join(self._param_owners[name])}")
        return "\n".join(lines)

    def __repr__(self):
        return self.describe()

    # ------------------------------------------------------------------
    # 1D Prospector adapter
    # ------------------------------------------------------------------
    def get_galaxy_spectrum(self, **params):
        """Prospector ``sps`` interface: rest-frame L_nu per Msun formed.

        Returns ``(wave, spec, mfrac)`` with ``spec`` in Lsun/Hz per Msun
        formed so that ``SpecModel.flux_norm()`` can apply the mass.
        """
        out = self.evaluate(params, n_pix=1, xp=np)
        mass = self._mass_formed(out, params)
        self._last_1d = (out, mass)
        return self.wave.copy(), np.exp(out.ln_lnu[0]) / mass, 1.0

    def get_galaxy_elines(self):
        """Prospector ``sps`` interface: line wavelengths and Lsun per Msun formed."""
        out, mass = self._last_1d
        if out.line_lum is None:
            return self.line_wave.copy(), np.zeros(len(self.line_wave))
        return self.line_wave.copy(), np.asarray(out.line_lum[0]) / mass

    @staticmethod
    def _mass_formed(out, params):
        for k, v in out.quantities.items():
            if k.endswith(".mass_formed"):
                return float(np.atleast_1d(v)[0])
        if "logmass" in params:
            return float(10**np.atleast_1d(params["logmass"])[0])
        return float(np.sum(params.get("mass", 1.0)))

    @property
    def spectral_resolution(self):
        return 0.0
