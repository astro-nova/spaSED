"""Flux-level sampling coordinate for amplitude parameters.

A parameter ``x = log10 A`` that a component's output is proportional to
(``Parameter.amplitude``: ``logmass``, ``log_lagn_5500``, ...) has a one-sided
posterior in ``x`` wherever the data constrain that component: flat below the
noise level (prior-dominated), and above it a likelihood curvature that grows
as ``A^2`` (the flux is linear in ``A``). No fixed linear preconditioner
covers both; the leapfrog step is set by whichever pixel currently sits on its
"cliff".

The map replaces the bare bijection coordinate ``v`` of each such entry by

    ``y = v + a``,    ``a = sqrt(beta * I_ln(x))``,

``I_ln`` the Gauss-Newton Fisher information of the images in ``ln A`` (the
component's flux in noise units). Below the noise level ``a << 1`` and
``y ~ v`` (the prior coordinate); above it ``y ~ a``, linear in ``A``, where
the likelihood is quadratic with unit curvature at temperature ``beta``.

``I_ln(x) = 10^(2 (x - x_d)) S(phi) / ln(10)^2`` is computed from the
photometry derivative at a fixed amplitude ``x_d`` with the pixel's other
parameters ``phi`` at their current values (triangular: the Jacobian
determinant is the product of the ``dx/dy`` of the amplitude entries). The
galaxy-wide parameters enter ``S`` either frozen at a reference
(``shared="reference"``: ``S`` depends on one pixel's own parameters; with an
emulator, conditional tables are evaluated once) or at their current values
(``shared="current"``: also triangular, since no galaxy-wide parameter is
mapped; follows e.g. dust4 or a line ratio, at the cost of evaluating the
emulator's conditional tables once more per density evaluation). The map is
an exact change of variables for any ``S``;
``S`` only decides how well it preconditions. Samples, priors and the model
stay in the physical parameters.
"""

import dataclasses

import numpy as np
import jax
import jax.numpy as jnp

from ..utils.jax_dtype import float_dtype as _float_dtype
from ..utils.verbosity import verbosity
from ..utils.observations import image_observations

__all__ = ["build_amplitude_map", "spatial_response", "AMPLITUDE_MAP_FORMAT"]

AMPLITUDE_MAP_FORMAT = "amplitude-1"
LN10 = float(np.log(10.0))
_LN_LN10 = float(np.log(LN10))
# ln a is clipped here: a ~ 1e34 is far beyond any data, and exp stays finite
_ELL_MAX = 80.0
_S_FLOOR = 1e-30
_NEWTON_ITERS = 60


def spatial_response(observations, model, sps, w_chunk=512, dtype=None):
    """Noise-weighted squared spatial response ``(n_pix, n_filters)``.

    ``w[p, f] = sum_d mask_d / sigma_d^2 * (d pred_d / d phot[p, f])^2``: the
    Fisher information of a unit flux change in model pixel ``p``, band ``f``
    (PSF and resampling included). Parameter-independent.
    """
    observations = image_observations(observations, model.pixel_grid)
    from .jax_scene_model import _project_image
    from ..likelihood.image_noise import image_noise
    dtype = dtype or _float_dtype()
    model.prepare_obs(observations, sps)
    n_y, n_x = model.layout.grid_shape
    n_pix = n_y * n_x
    cols = []
    for obs, obs_data in zip(observations, model._obs_data_cache):
        W_img = image_noise(obs).weight_image(obs, dtype)

        def one_probe(p):
            e = jnp.zeros((n_y, n_x), dtype=dtype).at[p // n_x, p % n_x].set(1.0)
            return jnp.sum(W_img * _project_image(e, obs_data) ** 2)

        def chunk(start):
            return jax.vmap(one_probe)(jnp.minimum(start + jnp.arange(w_chunk), n_pix - 1))

        cols.append(jax.lax.map(chunk, jnp.arange(0, n_pix, w_chunk)).reshape(-1)[:n_pix])
    return np.asarray(jnp.stack(cols, axis=1))


def build_amplitude_map(observations, model, sps, beta=1.0, params="auto",
                        reference=None, shared="current", w_chunk=512, verbose=None):
    """Build the flux-level coordinate for the model's amplitude parameters.

    Pass the result as ``model.build_log_posterior_fn(...,
    amplitude_map=amap)`` (and to the preconditioner estimators, which must
    work in the same coordinates).

    Parameters
    ----------
    observations, model, sps :
        The scene. ``sps`` must be a ``ModelComponents`` (its components
        declare the amplitudes).
    beta : float
        Temperature the coordinate is scaled for (the likelihood is
        ``beta``-tempered); one map per preconditioner band.
    params : "auto" or list of str
        ``"auto"``: every free spatial parameter some component declares as
        a ``log10`` amplitude (``ModelComponents.amplitude_parameters``).
        Galaxy-wide or linear amplitudes are skipped (and raise when listed
        explicitly).
    reference : array, optional
        Physical ``theta`` whose galaxy-wide values are frozen in the
        coordinate (default ``model.theta``).
    shared : "current" or "reference"
        Galaxy-wide parameters in the flux scale: at their current values
        (default; the scale follows galaxy-wide attenuation, line ratios,
        SFH; with an emulator its conditional tables are evaluated once per
        density evaluation and shared with the likelihood) or frozen at
        ``reference`` (one pixel's own parameters only). On the AGN host
        "current" moved AGN-related summaries 5-20x faster per minute at a
        displaced state (todo/mcmc_investigation_new.md, 2026-10-04).

    Returns
    -------
    amap : dict
        Picklable: ``names``, ``beta``, ``x_d`` (per name), ``sqrt_w``
        (``(n_pix, n_filters)``), ``shared_values`` and bookkeeping.
    """
    observations = image_observations(observations, model.pixel_grid)
    from ..spectral.base import is_model_components
    verbose = verbosity(verbose, model)
    if not is_model_components(sps):
        raise NotImplementedError("amplitude map: needs a ModelComponents (its components "
                                  "declare which parameters are amplitudes)")
    beta = float(beta)
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be positive")
    if shared not in ("reference", "current"):
        raise ValueError("shared must be 'reference' or 'current'")
    layout = model.layout
    theta_index = layout.theta_index
    declared = sps.amplitude_parameters()
    if params == "auto":
        names, skipped = [], []
        for name, scale in declared.items():
            if name not in theta_index:
                continue
            if scale != "log10" or name not in layout.spatial_names \
                    or layout.spec(name).n != 1:
                skipped.append(name)
            else:
                names.append(name)
    else:
        names, skipped = list(params), []
        for name in names:
            if declared.get(name) != "log10":
                raise ValueError(f"amplitude map: {name!r} is not declared as a log10 "
                                 "amplitude by any component")
            if name not in theta_index:
                raise ValueError(f"amplitude map: {name!r} is not free")
            if name not in layout.spatial_names or layout.spec(name).n != 1:
                raise NotImplementedError(f"amplitude map: {name!r} must be a "
                                          "single-component spatial parameter")
    theta_ref = np.asarray(model.theta if reference is None else reference, dtype=float)
    lo, hi = layout.bounds()
    x_d = {}
    for name in names:
        idx = np.arange(layout.ndim)[theta_index[name]]
        l, h = lo[idx].min(), hi[idx].max()
        x_d[name] = float(0.5 * (l + h)) if np.isfinite(l) and np.isfinite(h) \
            else float(np.median(theta_ref[idx]))
    fields = layout.unpack(theta_ref, xp=np)
    shared_values = {n: np.asarray(fields[n], dtype=float).reshape(-1)
                     for n in layout.shared_names}
    w = spatial_response(observations, model, sps, w_chunk=w_chunk)
    amap = {"format": AMPLITUDE_MAP_FORMAT, "names": names, "beta": beta, "x_d": x_d,
            "sqrt_w": np.sqrt(np.maximum(w, 0.0)).astype(np.float32),
            "shared_values": shared_values, "shared": shared,
            "grid_shape": tuple(layout.grid_shape),
            "n_filters": len(observations)}
    if verbose:
        print(f"Amplitude map (beta = {beta:g}, galaxy-wide parameters: {shared}): "
              f"{', '.join(names) or 'none'}"
              + (f"; not mapped (galaxy-wide, linear or multi-component): "
                 f"{', '.join(skipped)}" if skipped else ""))
    return amap


def _check(amap, layout, n_filters):
    if amap.get("format") != AMPLITUDE_MAP_FORMAT:
        raise ValueError("amplitude_map: unknown format; rebuild it with build_amplitude_map")
    if tuple(amap["grid_shape"]) != tuple(layout.grid_shape) \
            or int(amap["n_filters"]) != n_filters:
        raise ValueError("amplitude_map: built for a different grid or set of observations")
    for name in amap["names"]:
        if name not in layout.theta_index or name not in layout.spatial_names \
                or layout.spec(name).n != 1:
            raise ValueError(f"amplitude_map: {name!r} is not a free single-component "
                             "spatial parameter of this model")


def _freeze_emulator(projection, sps, params, n_pix):
    """The projection with any emulator's conditional tables evaluated once at
    ``params`` (galaxy-wide values frozen), so the coordinate's photometry costs
    table lookups only."""
    emu = getattr(projection, "emulator", None)
    if emu is None or not any(t.get("conditional") for t in emu.terms):
        return projection
    frozen = []
    with jax.ensure_compile_time_eval():
        for t in emu.terms:
            if not t.get("conditional"):
                frozen.append(t)
                continue
            table = np.asarray(emu._conditional_table(t, params, sps, projection))
            shape = tuple(t["conditional"]["grid_shape"])
            padded = tuple(n + (2 if a["kind"] == "cubic" else 0)
                           for n, a in zip(shape, t["axes"]))
            t2 = {k: v for k, v in t.items() if k != "conditional"}
            t2["table"] = table.reshape(padded + table.shape[-2:])
            frozen.append(t2)
    emu2 = type(emu)(frozen, emu.band_names, emu.zred, ssp=emu.ssp,
                     covered=emu.covered, meta=emu.meta)
    return dataclasses.replace(projection, emulator=emu2)


class _EmulatorWithTables:
    """An emulator whose conditional tables were evaluated once (inside one
    density evaluation) and are reused by every ``photometry`` call."""

    def __init__(self, emu, tables):
        self._emu, self._tables = emu, tables

    def __getattr__(self, name):
        return getattr(self._emu, name)

    def photometry(self, params, n_pix, sm=None, projection=None, **kw):
        return self._emu.photometry(params, n_pix, sm=sm, projection=projection,
                                    tables=self._tables, **kw)


def make_amplitude_transform(amap, layout, ttype, lo, hi, width, unpack, photometry,
                             projection, sps, n_filters):
    """Build the coordinate for ``Model.build_log_posterior_fn``.

    ``ttype``, ``lo``, ``hi``, ``width``: the bare bijection per entry (as in
    ``build_log_posterior_fn``); ``unpack(theta) -> params`` and
    ``photometry(params, projection) -> (n_pix, n_filters)`` the scene's own.

    Returns ``constrain_ldj(u, base_constrain, base_ldj_terms, ln_beta=None)
    -> (theta, ldj, projection)`` and ``unconstrain(theta, base_unconstrain,
    ln_beta=None) -> u``. ``ln_beta`` overrides the map's temperature (a
    traced value: maps that differ only in ``beta`` share one function, e.g.
    one compiled kernel for several preconditioner bands).
    ``projection`` is not None with ``shared="current"`` and an emulator with
    conditional terms: the projection whose tables the scale already
    evaluated at ``theta``'s galaxy-wide values, for the likelihood to reuse.
    """
    _check(amap, layout, n_filters)
    dtype = _float_dtype()
    names = list(amap["names"])
    n_pix = layout.n_pix
    idx = np.concatenate([np.arange(layout.ndim)[layout.theta_index[n]] for n in names])
    idx_j = jnp.asarray(idx)
    tt = jnp.asarray(np.asarray(ttype)[idx])
    lo_a = jnp.asarray(np.asarray(lo, dtype=float)[idx], dtype=dtype)
    hi_a = jnp.asarray(np.asarray(hi, dtype=float)[idx], dtype=dtype)
    w_a = jnp.asarray(np.asarray(width, dtype=float)[idx], dtype=dtype)
    log_w_a = jnp.log(w_a)
    xd_fields = {n: jnp.full((n_pix,), amap["x_d"][n], dtype=dtype) for n in names}
    xd_a = jnp.concatenate([xd_fields[n] for n in names])
    sqrt_w = jnp.asarray(amap["sqrt_w"], dtype=dtype)
    ln_beta_default = float(np.log(amap["beta"]))

    current = amap.get("shared", "reference") == "current"
    emu = getattr(projection, "emulator", None)
    share_tables = current and emu is not None and any(t.get("conditional")
                                                       for t in emu.terms)
    if current:
        # galaxy-wide parameters at their current values (none of them is mapped)
        shared, proj_c = {}, projection
    else:
        # galaxy-wide parameters frozen at the reference (concrete values)
        shared = {n: jnp.asarray(v, dtype=dtype) for n, v in amap["shared_values"].items()}
        ref_params = dict(unpack(jnp.asarray(layout.initial_theta(), dtype=dtype)))
        ref_params.update(shared)
        ref_params.update(xd_fields)
        proj_c = _freeze_emulator(projection, sps, ref_params, n_pix)

    def projection_at(theta):
        """With ``shared="current"``: the projection with the emulator's
        conditional tables evaluated once at ``theta``'s galaxy-wide values."""
        if not share_tables:
            return proj_c
        tables = emu.conditional_tables(dict(unpack(theta)), sps, projection)
        return dataclasses.replace(projection, emulator=_EmulatorWithTables(emu, tables))

    def ln_scale(theta, proj_c, ln_b):
        """``C`` per amplitude entry: ``ln a = ln10 (x - x_d) + C``."""
        params = dict(unpack(theta))
        params.update(shared)
        params.update(xd_fields)
        S = []
        for n in names:
            def f(xn, n=n):
                return photometry(dict(params, **{n: xn}), proj_c)
            _, dF = jax.jvp(f, (xd_fields[n],), (jnp.ones((n_pix,), dtype=dtype),))
            S.append(jnp.sum((dF * sqrt_w) ** 2, axis=1))
        S = jnp.concatenate(S)
        ok = S > _S_FLOOR
        ln_S = jnp.where(ok, jnp.log(jnp.where(ok, S, _S_FLOOR)), float(np.log(_S_FLOOR)))
        return 0.5 * (ln_b + ln_S) - _LN_LN10

    # --- the bare bijection on the amplitude entries (as build_log_posterior_fn) ---
    def b(v):
        sig = jax.nn.sigmoid(v)
        return jnp.where(tt == 1, lo_a + w_a * sig,
               jnp.where(tt == 2, lo_a + jnp.exp(jnp.minimum(jnp.where(tt == 2, v, 0.0), _ELL_MAX)),
               jnp.where(tt == 3, hi_a - jnp.exp(jnp.minimum(jnp.where(tt == 3, -v, 0.0), _ELL_MAX)),
                         v)))

    def log_bprime(v):
        return jnp.where(tt == 1, log_w_a - jax.nn.softplus(-v) - jax.nn.softplus(v),
               jnp.where(tt == 2, jnp.minimum(v, _ELL_MAX),
               jnp.where(tt == 3, jnp.minimum(-v, _ELL_MAX), 0.0)))

    def b_inv(x):
        t = jnp.clip((x - lo_a) / w_a, 1e-6, 1.0 - 1e-6)
        return jnp.where(tt == 1, jnp.log(t) - jnp.log1p(-t),
               jnp.where(tt == 2, jnp.log(jnp.maximum(x - lo_a, 1e-30)),
               jnp.where(tt == 3, -jnp.log(jnp.maximum(hi_a - x, 1e-30)), x)))

    def ell(v, C):
        return jnp.minimum(LN10 * (b(v) - xd_a) + C, _ELL_MAX)

    def log_gprime(v, C):
        """``ln g'(v)``, ``g' = 1 + da/dv`` (``a`` is constant where ``ln a``
        is clipped)."""
        raw = LN10 * (b(v) - xd_a) + C
        return jnp.where(raw < _ELL_MAX,
                         jax.nn.softplus(jnp.minimum(raw, _ELL_MAX) + _LN_LN10
                                         + log_bprime(v)), 0.0)

    def newton(y, C):
        """Root of ``g(v) = v + a(v) - y`` (increasing, g' >= 1), safeguarded
        Newton inside the bracket ``[y - a(y), y]``."""
        a_y = jnp.exp(ell(y, C))
        L, U = y - a_y, y
        # linear regime: a(v) ~ y
        x_lin = xd_a + (jnp.log(jnp.maximum(y, 1e-30)) - C) / LN10
        v0 = jnp.where(a_y < 1.0, L, jnp.clip(b_inv(x_lin), L, U))

        def body(_, s):
            v, L, U = s
            g = v + jnp.exp(ell(v, C)) - y
            gp = jnp.exp(log_gprime(v, C))
            L = jnp.where(g < 0, v, L)
            U = jnp.where(g > 0, v, U)
            vn = v - g / gp
            vn = jnp.where((vn <= L) | (vn >= U), 0.5 * (L + U), vn)
            return jnp.where(g == 0, v, vn), L, U

        v, _, _ = jax.lax.fori_loop(0, _NEWTON_ITERS, body, (v0, L, U))
        return v

    @jax.custom_jvp
    def solve_v(y, C):
        return newton(y, C)

    @solve_v.defjvp
    def _solve_jvp(primals, tangents):
        y, C = primals
        dy, dC = tangents
        v = solve_v(y, C)
        raw = LN10 * (b(v) - xd_a) + C
        # g(v, y, C) = v + a(v, C) - y = 0, da/dC = a (0 where ln a is clipped)
        dadC = jnp.where(raw < _ELL_MAX, jnp.exp(jnp.minimum(raw, _ELL_MAX)), 0.0)
        return v, (dy - dadC * dC) / jnp.exp(log_gprime(v, C))

    def constrain_ldj(u, base_constrain, base_ldj_terms, ln_beta=None):
        theta0 = base_constrain(u)
        # galaxy-wide values of theta0 are final (only amplitude entries change)
        proj = projection_at(theta0)
        C = ln_scale(theta0, proj, ln_beta_default if ln_beta is None else ln_beta)
        v = solve_v(u[idx_j], C)
        theta = theta0.at[idx_j].set(b(v))
        # dx/dy = b'(v) / g'(v); base_ldj_terms gives ln b'(v) at the entries
        terms = base_ldj_terms(u.at[idx_j].set(v))
        return (theta, jnp.sum(terms) - jnp.sum(log_gprime(v, C)),
                proj if share_tables else None)

    def unconstrain(theta, base_unconstrain, ln_beta=None):
        u0 = base_unconstrain(theta)
        C = ln_scale(theta, projection_at(theta),
                     ln_beta_default if ln_beta is None else ln_beta)
        x = theta[idx_j]
        a = jnp.exp(jnp.minimum(LN10 * (x - xd_a) + C, _ELL_MAX))
        return u0.at[idx_j].add(a)

    return constrain_ldj, unconstrain, idx
