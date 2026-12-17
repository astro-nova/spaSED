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
  :func:`shared_parameter`, :func:`delayed_tau_sfr`,
  :func:`delayed_tau_mass_weighted_age`, :func:`log_luminosity_sum`.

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

import numpy as np

__all__ = ["Quantity", "stellar_mass_formed", "mass_weighted_mean", "pixel_mean", "shared_parameter",
           "delayed_tau_sfr", "delayed_tau_mass_weighted_age", "log_luminosity_sum",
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
    """

    name: str
    label: str
    units: str
    definition: str
    func: object = dataclasses.field(repr=False)
    requires: tuple = ()

    def supported(self, model):
        return all(r in model.layout for r in self.requires)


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


def stellar_mass_formed():
    """log10 of the total stellar mass formed over the model footprint."""
    def f(fields, model):
        return np.log10(np.sum(_mass_formed(fields), axis=1))
    return Quantity("log_mass_formed", r"$\log_{10} M_{\star,\rm formed}\ [M_\odot]$", "dex Msun",
                    "log10 of the stellar mass formed (the integral of the SFH, not the "
                    "surviving mass), summed over all model pixels", f, ("logmass",))


def mass_weighted_mean(name, label=None, units="", description=None):
    """Mean of a spatial parameter over the model pixels, weighted by each
    pixel's mass formed (a shared parameter: its value)."""
    def f(fields, model):
        x = _pixels(fields[name])
        if x.shape[1] == 1:
            return x[:, 0]
        w = _mass_formed(fields)
        return np.sum(w * x, axis=1) / np.sum(w, axis=1)
    desc = description or name
    return Quantity(f"mw_{name}", label or f"{name} (mass-weighted)", units,
                    f"{desc}: mean over model pixels weighted by each pixel's stellar mass "
                    "formed (the value itself when galaxy-wide)", f, (name, "logmass"))


def pixel_mean(name, label=None, units="", description=None):
    """Plain mean of a spatial parameter over the model pixels (unweighted): e.g. ``pixel_mean("logmass")``, the mean
    of the pixels' log masses, which is the sampler's galaxy-wide level of the map, not the log of the total mass
    (:func:`stellar_mass_formed`)."""
    def f(fields, model):
        return _pixels(fields[name]).mean(axis=1)
    desc = description or name
    return Quantity(f"mean_{name}", label or f"{name} (mean over pixels)", units,
                    f"{desc}: unweighted mean over the model pixels (for logmass: the mean of log10 pixel masses, not "
                    "log10 of the total mass)", f, (name,))


def shared_parameter(name, label=None, units="", description=None):
    """A galaxy-wide (shared) parameter as it is fitted."""
    def f(fields, model):
        return _pixels(fields[name])[:, 0]
    return Quantity(name, label or name, units,
                    description or f"the fitted galaxy-wide parameter {name}", f, (name,))


def _delayed_tau_integrals(t, tau):
    """``I(t) = int_0^t s e^{-s/tau} ds`` and ``J(t) = int_0^t s^2 e^{-s/tau} ds``."""
    x = t / tau
    e = np.exp(-x)
    I = tau ** 2 * (1.0 - (1.0 + x) * e)
    J = tau ** 3 * (2.0 - (x * x + 2.0 * x + 2.0) * e)
    return I, J


def _p2(x):
    """P(2, x) = 1 - (1 + x) e^{-x} (the regularized lower incomplete gamma function, a = 2) without
    cancellation: its series below x = 1e-2 (error ~x^7 / 840), the expm1 form above."""
    x = np.asarray(x, dtype=float)
    small = x < 1e-2
    xs = np.where(small, x, 0.0)
    series = xs ** 2 / 2 - xs ** 3 / 3 + xs ** 4 / 8 - xs ** 5 / 30 + xs ** 6 / 144
    xl = np.where(small, 1.0, x)
    return np.where(small, series, -np.expm1(-xl) - xl * np.exp(-xl))


def _ln_recent_fraction(tage, tau, T):
    """ln of the fraction of a delayed-tau SFH's mass formed in the last ``T`` (same units as tage, tau).

    With x = tage / tau, d = T / tau, x_o = x - d: mass(t) ~ tau^2 P(2, t / tau), so the fraction is
    [Q(2, x_o) - Q(2, x)] / P(2, x) with Q(2, y) = (1 + y) e^{-y}, i.e.
    exp(-x_o) [x_o (1 - e^{-d}) + P(2, d)] / P(2, x): every term non-negative, no cancellation, finite in
    log form however far in the past the burst is (2026-11-23: the difference of the two integrals used before
    rounded to 0 for tau << tage - T and gave the 1e-300 floor, log10 SFR = -300)."""
    tage, tau = np.asarray(tage, dtype=float), np.asarray(tau, dtype=float)
    x, d = tage / tau, T / tau
    x_o = np.maximum(x - d, 0.0)
    with np.errstate(divide="ignore"):
        ln_num = -x_o + np.log(x_o * -np.expm1(-d) + _p2(d))
        ln_frac = ln_num - np.log(_p2(x))
    return np.where(x <= d, 0.0, ln_frac)                             # started within the window: all of it


def delayed_tau_sfr(average_myr=100.0):
    """log10 SFR averaged over the last ``average_myr`` Myr for the
    delayed-tau SFH ``SFR ~ t exp(-t/tau)`` started ``tage`` ago, summed over
    the model pixels (exact in log form; very negative when the SFH is long past its peak)."""
    T = float(average_myr) * 1e-3                                      # Gyr

    def f(fields, model):
        M = _mass_formed(fields)
        tage = np.broadcast_to(_pixels(fields["tage"]), M.shape)
        tau = np.broadcast_to(_pixels(fields["tau"]), M.shape)
        with np.errstate(divide="ignore"):
            a = np.log(M) + _ln_recent_fraction(tage, tau, T)          # ln (mass formed in the window) per pixel
        m = np.max(a, axis=1, keepdims=True)
        m_safe = np.where(np.isfinite(m), m, 0.0)
        ln_sum = (m_safe + np.log(np.sum(np.exp(a - m_safe), axis=1, keepdims=True)))[:, 0]
        return ln_sum / np.log(10.0) - np.log10(T * 1e9)               # log10 Msun / yr
    return Quantity(f"log_sfr_{int(average_myr)}myr",
                    rf"$\log_{{10}}\,{{\rm SFR}}_{{{int(average_myr)}\,\rm Myr}}\ "
                    r"[M_\odot\,{\rm yr}^{-1}]$", "dex Msun/yr",
                    f"log10 of the star formation rate averaged over the last {average_myr:g} "
                    "Myr (mass formed in that interval / its length) of the delayed-tau SFH "
                    "SFR ~ t exp(-t/tau) begun tage ago, summed over model pixels",
                    f, ("logmass", "tage", "tau"))


def delayed_tau_mass_weighted_age():
    """Lookback time of star formation weighted by mass formed, for the
    delayed-tau SFH, averaged over pixels with their mass formed."""
    def f(fields, model):
        M = _mass_formed(fields)
        tage = np.broadcast_to(_pixels(fields["tage"]), M.shape)
        tau = np.broadcast_to(_pixels(fields["tau"]), M.shape)
        I, J = _delayed_tau_integrals(tage, tau)
        age = tage - J / np.maximum(I, 1e-300)
        return np.sum(M * age, axis=1) / np.sum(M, axis=1)
    return Quantity("mw_age", r"$\langle t_\star \rangle_{M,\rm formed}$ [Gyr]", "Gyr",
                    "mean lookback time at which the stars formed, weighted by mass formed "
                    "(not surviving mass), for the delayed-tau SFH, averaged over pixels with "
                    "their mass formed; not the fitted SFH parameters tage or tau",
                    f, ("logmass", "tage", "tau"))


def log_luminosity_sum(name, label=None, units="", description=None):
    """log10 of the sum over pixels of a log10 luminosity map (e.g. an AGN
    5500 A luminosity)."""
    def f(fields, model):
        return np.log10(np.sum(10.0 ** _pixels(fields[name]), axis=1))
    return Quantity(f"sum_{name}", label or f"log10 sum {name}", units,
                    description or f"log10 of the sum over model pixels of 10**{name}",
                    f, (name,))


def default_quantities(model, verbose=True):
    """Three to five supported quantities for ``model`` (formed mass,
    SFH-derived ones for a delayed-tau SFH, mass-weighted dust and
    metallicity, an AGN luminosity), with their definitions printed once."""
    lay = model.layout
    cand = []
    if "logmass" in lay:
        cand.append(stellar_mass_formed())
    if all(n in lay for n in ("logmass", "tage", "tau")):
        cand.append(delayed_tau_sfr(100.0))
        cand.append(delayed_tau_mass_weighted_age())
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
    out = [q for q in cand if q.supported(model)][:5]
    if not out:
        out = [shared_parameter(n) for n in lay.free_names if n in lay.shared_names][:5]
    if verbose and out:
        print("[report] quantities (pass ScienceConfig.report_quantities to choose):")
        for q in out:
            print(f"   {q.name}: {q.definition}")
    return out


_BUILTIN = {"log_mass_formed": stellar_mass_formed, "log_sfr_100myr": lambda: delayed_tau_sfr(100.0),
            "mw_age": delayed_tau_mass_weighted_age,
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
                                 f"{sorted(_BUILTIN)} / a model parameter")
        if not q.supported(model):
            raise ValueError(f"quantity {q.name!r} needs parameters {q.requires} that the "
                             "model does not have")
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
