"""
quantities.py -- named physical quantities for traces, corner plots and tables.

A :class:`Quantity` has a name, an axis label with units, an explicit
definition and a function of the field-shaped parameters of a batch of
states. The built-in ones state what they measure (mass formed versus
surviving mass, the SFR averaging time, the weighting of a mean), so a
report never labels a fitted SFH timescale as an age or an amplitude as an
SFR. Every fitted parameter stays in the saved output regardless of which
quantities a report shows.

- :func:`stellar_mass_formed`, :func:`mass_weighted_mean`, :func:`pixel_mean`,
  :func:`shared_parameter`, :func:`recent_sfr`, :func:`mass_weighted_age`,
  :func:`light_weighted_age`, :func:`log_luminosity_sum`.

The same definitions serve the samplers' per-sweep records (a target built with ``quantities=``,
:func:`spased.inference.target.scene_target`) and the reports, so a trace and a table never measure different
things. ``pixel_mean("logmass")`` (the mean of the pixels' log masses, the sampler's collective level) and
``log_mass_formed`` (the log of the summed linear masses) are different quantities: never substitute one for the
other.
- :func:`default_quantities`: supported quantities for a model.
- :func:`evaluate_quantities`: ``(n_states, n_quantities)`` for physical
  ``theta`` rows.
"""

import dataclasses
from functools import partial

import numpy as np

__all__ = ["Quantity", "stellar_mass_formed", "mass_weighted_mean", "pixel_mean", "shared_parameter",
           "recent_sfr", "mass_weighted_age", "light_weighted_age", "delayed_tau_sfr", "delayed_tau_mass_weighted_age", "log_luminosity_sum",
           "default_quantities", "resolve_quantities", "evaluate_quantities", "batch_fields"]


@dataclasses.dataclass
class Quantity:
    """A named physical quantity of a scene state.

    Parameters
    ----------
    name : str
    label : str
        Axis label including units.
    units : str
    definition : str
        What exactly is measured (printed once in reports).
    func : callable
        ``func(fields, model) -> (n,)``; ``fields`` maps every parameter to
        a batch of field-shaped values ``(n,) + field shape``.
    requires : tuple of str
        Parameters the quantity needs.
    available : callable, optional
        ``available(model) -> bool``: what it needs beyond ``requires``.
    every_sweep : bool or callable
        Whether samplers record it at every sweep (or ``f(model) -> bool``); otherwise it is evaluated on the saved
        states, for quantities that are slow to compute.

    A quantity in a fit's configuration is saved with the results, so ``func`` must be picklable: a function of a module
    or a ``functools.partial`` of one, not a lambda.
    """

    name: str
    label: str
    units: str
    definition: str
    func: object = dataclasses.field(repr=False)
    requires: tuple = ()
    available: object = dataclasses.field(default=None, repr=False)
    every_sweep: object = dataclasses.field(default=True, repr=False)

    def supported(self, model):
        return all(r in model.layout for r in self.requires) and (self.available is None or bool(self.available(model)))

    def recorded(self, model):
        """Whether a sampler of ``model`` records it at every sweep."""
        return bool(self.every_sweep(model) if callable(self.every_sweep) else self.every_sweep)


def batch_fields(model, thetas):
    """``{name: (n,) + field shape}`` for physical ``thetas`` ``(n, ndim)``
    (fixed parameters broadcast from their configured values; derived fields
    generated per state from their sources' inputs)."""
    thetas = np.atleast_2d(np.asarray(thetas, dtype=float))
    n = len(thetas)
    lay = model.layout
    out = {}
    for name in lay.names:
        spec = lay.spec(name)
        if name in model.theta_index:
            out[name] = thetas[:, model.theta_index[name]].reshape((n,) + tuple(spec.shape))
        else:
            out[name] = np.broadcast_to(np.asarray(spec.init, float),
                                        (n,) + tuple(spec.shape))
    for src in getattr(lay, "derived", ()):
        out[src.field] = np.stack([
            np.asarray(src.field_values({k: v[i] for k, v in out.items()}, lay.grid_shape, np), float)
            for i in range(n)])
    return out


def _pixels(x):
    """A batch of spatial maps ``(n, ny, nx)`` as ``(n, n_pix)``; shared
    ``(n, 1)`` broadcasts."""
    x = np.asarray(x, float)
    return x.reshape(len(x), -1)


def _mass_formed(fields):
    if "logmass" in fields:
        return 10.0 ** _pixels(fields["logmass"])
    return _pixels(fields["mass"])


def _log_mass_formed(fields, model):
    return np.log10(np.sum(_mass_formed(fields), axis=1))


def stellar_mass_formed():
    """log10 of the total stellar mass formed over the model footprint."""
    return Quantity("log_mass_formed", r"$\log_{10} M_{\star,\rm formed}\ [M_\odot]$", "dex Msun",
                    "log10 of the stellar mass formed (the integral of the SFH, not the "
                    "surviving mass), summed over all model pixels", _log_mass_formed, ("logmass",))


def _mass_weighted_mean(fields, model, name):
    x = _pixels(fields[name])
    if x.shape[1] == 1:
        return x[:, 0]
    w = _mass_formed(fields)
    return np.sum(w * x, axis=1) / np.sum(w, axis=1)


def mass_weighted_mean(name, label=None, units="", description=None):
    """Mean of a spatial parameter over the model pixels, weighted by each
    pixel's mass formed (a shared parameter: its value)."""
    desc = description or name
    return Quantity(f"mw_{name}", label or f"{name} (mass-weighted)", units,
                    f"{desc}: mean over model pixels weighted by each pixel's stellar mass "
                    "formed (the value itself when galaxy-wide)", partial(_mass_weighted_mean, name=name),
                    (name, "logmass"))


def _pixel_mean(fields, model, name):
    return _pixels(fields[name]).mean(axis=1)


def pixel_mean(name, label=None, units="", description=None):
    """Plain mean of a spatial parameter over the model pixels (unweighted): e.g. ``pixel_mean("logmass")``, the mean
    of the pixels' log masses, which is the sampler's galaxy-wide level of the map, not the log of the total mass
    (:func:`stellar_mass_formed`)."""
    desc = description or name
    return Quantity(f"mean_{name}", label or f"{name} (mean over pixels)", units,
                    f"{desc}: unweighted mean over the model pixels (for logmass: the mean of log10 pixel masses, not "
                    "log10 of the total mass)", partial(_pixel_mean, name=name), (name,))


def _shared_parameter(fields, model, name):
    return _pixels(fields[name])[:, 0]


def shared_parameter(name, label=None, units="", description=None):
    """A galaxy-wide (shared) parameter as it is fitted."""
    return Quantity(name, label or name, units,
                    description or f"the fitted galaxy-wide parameter {name}", partial(_shared_parameter, name=name), (name,))


def _stars(model):
    """The model's :class:`~spased.spectral.ssp.SSPStars` components."""
    from ..spectral.ssp import SSPStars
    return [c for c in getattr(getattr(model, "components", None), "components", ()) if isinstance(c, SSPStars)]


def _has_ages(model):
    st = _stars(model)
    computed = getattr(getattr(model, "components", None), "derived_parameters", {})   # by a Derived component, not a field
    return bool(st) and not any(s.name in computed for c in st for s in c.parameters) and all(c.basis == "bins" or c.sfh.has_ages for c in st)


def _fast_ages(model):
    """Ages and SFRs from formulas: cheap enough to record at every sweep."""
    return all(c.basis == "bins" or c.sfh.fast_ages for c in _stars(model))


def _over_stars(f, fields, model):
    """``f(component, p) -> (values, weights)`` for every stellar component, ``(n, n_pix * n_components)`` each: the
    fields of a batch of states as per-pixel parameters (one call per value of what all pixels must share, the
    redshift)."""
    n, n_pix = len(next(iter(fields.values()))), model.layout.n_pix
    specs = model.components.parameters
    same = [k for k in fields if k in specs and specs[k].shared]
    key = np.concatenate([np.zeros((n, 1))] + [np.asarray(fields[k], float).reshape(n, -1) for k in same], axis=1)
    _, group = np.unique(key, axis=0, return_inverse=True)
    out = None
    for g in range(group.max() + 1):
        rows = np.flatnonzero(group.reshape(-1) == g)
        p = {}
        for name, x in fields.items():
            if name not in specs:
                continue
            x = np.asarray(x, float)[rows].reshape(len(rows), -1)
            if name in same:
                p[name] = x[0]
            else:
                k = specs[name].n
                p[name] = np.broadcast_to(x[:, None], (len(rows), n_pix, x.shape[1])).reshape(-1) \
                    if x.shape[1] == k else x.reshape(-1)
        m = len(rows) * n_pix
        p = model.components.pixel_params(p, m)
        got = [f(c, p, m) for c in _stars(model)]
        block = [np.concatenate([np.reshape(g[i], (len(rows), n_pix)) for g in got], axis=1) for i in (0, 1)]
        if out is None:
            out = [np.empty((n, b.shape[1])) for b in block]
        for o, b in zip(out, block):
            o[rows] = b
    return out


def _star_mass(c, p, m):
    return c._per_pixel(p, m, lambda q: c._mass(q, np))


def _ln_window_sfr(c, p, m, windows):
    return c._per_pixel(p, m, lambda q: c._ln_window_sfr(q, windows)), np.zeros(m)


def _mass_age(c, p, m):
    return c.mass_weighted_age(p, m), _star_mass(c, p, m)


def _light_age(c, p, m, light, rest_frame):
    age, w = c._per_pixel(p, m, lambda q: c._light_age(q, light, rest_frame))
    return age / 1e9, w


def _recent_sfr(fields, model, average_myr):
    window = np.array([[0.0, average_myr * 1e6]])
    ln, _ = _over_stars(partial(_ln_window_sfr, windows=window), fields, model)
    top = np.max(ln, axis=1, keepdims=True)
    safe = np.where(np.isfinite(top), top, 0.0)
    with np.errstate(divide="ignore"):
        return (safe + np.log(np.sum(np.exp(ln - safe), axis=1, keepdims=True)))[:, 0] / np.log(10.0)


def _mean_age(fields, model, one):
    age, w = _over_stars(one, fields, model)
    return np.sum(w * age, axis=1) / np.sum(w, axis=1)


def recent_sfr(average_myr=100.0):
    """log10 SFR averaged over the last ``average_myr`` Myr, summed over the model pixels, for any SFH (very negative
    long past its peak; ``-inf`` when no stars formed in that time)."""
    return Quantity(f"log_sfr_{int(average_myr)}myr",
                    rf"$\log_{{10}}\,{{\rm SFR}}_{{{int(average_myr)}\,\rm Myr}}\ "
                    r"[M_\odot\,{\rm yr}^{-1}]$", "dex Msun/yr",
                    f"log10 of the star formation rate averaged over the last {average_myr:g} Myr (mass formed in that "
                    "interval / its length), from the model's star formation history, summed over model pixels",
                    partial(_recent_sfr, average_myr=float(average_myr)), available=_has_ages, every_sweep=_fast_ages)


def mass_weighted_age():
    """Mean stellar age weighted by the mass formed, over the galaxy, for any SFH."""
    return Quantity("mw_age", r"$\langle t_\star \rangle_{M,\rm formed}$ [Gyr]", "Gyr",
                    "mean lookback time at which the stars formed, weighted by mass formed (not surviving mass), from "
                    "the model's star formation history, averaged over pixels with their mass formed; not a fitted SFH "
                    "parameter", partial(_mean_age, one=_mass_age), available=_has_ages, every_sweep=_fast_ages)


def light_weighted_age(light, rest_frame=True):
    """Mean stellar age weighted by the stars' light, over the galaxy, for any SFH. ``light``: a wavelength (Angstrom, or
    an astropy length) or a filter (sedpy name or ``Filter``), in the rest frame unless ``rest_frame=False``
    (:meth:`spased.spectral.ssp.SSPStars.light_weighted_age`). Evaluated on the saved samples, not at every sweep."""
    from ..spectral.ssp import light_name
    name = light_name(light)
    frame = "rest frame" if rest_frame else "observed frame"
    return Quantity(f"lw_age_{name}" + ("" if rest_frame else "_obs"),
                    rf"$\langle t_\star \rangle_L$ ({name.replace('_', ' ')}, {frame}) [Gyr]", "Gyr",
                    f"mean lookback time at which the stars formed, weighted by the light they emit now at {name} "
                    f"({frame}), before dust and without nebular emission, over all model pixels",
                    partial(_mean_age, one=partial(_light_age, light=light, rest_frame=bool(rest_frame))),
                    available=_has_ages, every_sweep=False)


#: the earlier names, from when only the delayed-tau SFH had them
delayed_tau_sfr, delayed_tau_mass_weighted_age = recent_sfr, mass_weighted_age


def _log_luminosity_sum(fields, model, name):
    return np.log10(np.sum(10.0 ** _pixels(fields[name]), axis=1))


def log_luminosity_sum(name, label=None, units="", description=None):
    """log10 of the sum over pixels of a log10 luminosity map (e.g. an AGN
    5500 A luminosity)."""
    return Quantity(f"sum_{name}", label or f"log10 sum {name}", units,
                    description or f"log10 of the sum over model pixels of 10**{name}",
                    partial(_log_luminosity_sum, name=name), (name,))


def default_quantities(model, verbose=True):
    """Up to six supported quantities for ``model`` (formed mass,
    recent SFR and mass-weighted age, mass-weighted dust and
    metallicity, an AGN luminosity), with their definitions printed once."""
    lay = model.layout
    cand = []
    if "logmass" in lay:
        cand.append(stellar_mass_formed())
    cand += [recent_sfr(100.0), mass_weighted_age()]
    if "dust2" in lay and lay.is_free("dust2"):
        cand.append(mass_weighted_mean("dust2", r"$\tau_V$ (diffuse, mass-weighted)", "",
                                       "diffuse dust optical depth at 5500 A (dust2)"))
    if "logzsol" in lay and lay.is_free("logzsol"):
        cand.append(mass_weighted_mean("logzsol", r"$\log Z_\star/Z_\odot$ (mass-weighted)",
                                       "dex", "stellar metallicity log10(Z/Zsun)"))
    if "log_lagn_5500" in lay and (lay.is_free("log_lagn_5500")
                                   or "log_lagn_5500" in getattr(lay, "derived_names", ())):
        cand.append(log_luminosity_sum("log_lagn_5500",
                                       r"$\log_{10} L_{\rm AGN}(5500\,{\rm \AA})$", "dex",
                                       "log10 of the AGN disk luminosity at 5500 A "
                                       "(log_lagn_5500 convention of AGNDisk) summed over "
                                       "model pixels"))
    out = [q for q in cand if q.supported(model)]
    if not out:
        out = [shared_parameter(n) for n in lay.free_names if n in lay.shared_names][:5]
    if verbose and out:
        print("[report] quantities (pass ScienceConfig.report_quantities to choose):")
        for q in out:
            print(f"   {q.name}: {q.definition}")
    return out


_BUILTIN = {"log_mass_formed": stellar_mass_formed, "log_sfr_100myr": lambda: recent_sfr(100.0),
            "mw_age": mass_weighted_age,
            "mean_logmass": lambda: pixel_mean("logmass", units="dex Msun")}


def resolve_quantities(model, requested=None, verbose=True):
    """``requested`` (Quantity objects or built-in names) checked against the
    model, or :func:`default_quantities`."""
    if not requested:
        return default_quantities(model, verbose=verbose)
    out = []
    aliases = getattr(model, "quantity_aliases", None) or {}
    omitted = getattr(model, "quantity_omitted", None) or ()
    for q in requested:
        if isinstance(q, str) and q in omitted:
            if verbose:
                print(f"[report] {q}: a parametric source's parameter with no one-zone value; not reported here")
            continue
        if isinstance(q, str) and q not in model.layout and q in aliases:
            # a parametric source's total in the one-zone model: the one pixel holds the whole source
            qs = log_luminosity_sum(aliases[q], label=q, description=f"{q}: the source's total (the one-zone "
                                    f"{aliases[q]})")
            qs.name = q
            out.append(qs)
            continue
        if isinstance(q, str):
            if q in _BUILTIN:
                q = _BUILTIN[q]()
            elif q in model.layout and q in model.layout.shared_names:
                q = shared_parameter(q)
            elif q in model.layout:
                q = mass_weighted_mean(q)
            else:
                raise ValueError(f"unknown quantity {q!r}: pass a Quantity or one of "
                                 f"{sorted(_BUILTIN)} / a model parameter"
                                 + (" (light_weighted_age(light) needs its filter or wavelength)" if q.startswith("lw_age")
                                    else ""))
        if not q.supported(model):
            missing = [r for r in q.requires if r not in model.layout]
            raise ValueError(f"quantity {q.name!r} needs " + (f"parameters {missing} that the model does not have" if missing else
                             "stars (SSPStars) whose SFH defines ln_sfr, or mean_age and ln_window_sfr"))
        out.append(q)
    return out


def evaluate_quantities(model, quantities, thetas, batch=512):
    """``(n, len(quantities))`` values for physical ``thetas`` ``(n, ndim)``."""
    thetas = np.atleast_2d(np.asarray(thetas, dtype=float))
    out = np.empty((len(thetas), len(quantities)))
    for i in range(0, len(thetas), batch):
        fields = batch_fields(model, thetas[i:i + batch])
        for j, q in enumerate(quantities):
            out[i:i + batch, j] = q.func(fields, model)
    return out
