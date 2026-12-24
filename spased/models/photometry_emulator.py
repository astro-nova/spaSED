"""Per-run photometry emulator for the 2D scene model.

At fixed redshift and filters, a model pixel's band fluxes are a sum of
terms, each an exact amplitude times a smooth function of a few parameters:

    flux = sum_terms  sum_j  a_j(theta) * T_j(axes)

:func:`build_photometry_emulator` finds the terms from the spectral model and
tabulates each ``T_j`` over its own axes with the scene's own forward
photometry (trimmed wavelength grid, filters, redshift, lines, IGM, dust
emission), so it emulates exactly what the fit computes. Evaluating the
tables replaces the spectral model in the forward model
(``model.emulator = emu``); PSF convolution, resampling, priors and the
likelihood stay exact.

Terms:

- **stars** (an ``SSPStars`` emitter with FSPS's metallicity rule): ``a_j`` =
  the mass formed in each SSP age (``basis="ssp"``) or age bin
  (``basis="bins"``), computed exactly from the SFH (any family, continuity
  included); a free metallicity enters exactly by the stellar model's own
  linear-in-flux rule between its nodes (a fixed one is built into the
  tables). The tables only carry the
  parameters the stellar light depends on beyond that (dust, ...). Ages whose
  light depends on different parameters (e.g. birth-cloud dust only below
  the escape time) get separate tables.
- **young**: ``a_j`` = the young-window SFRs; everything driven by them
  (nebular lines and continuum, young-star tables).
- **one term per absolute amplitude parameter** (``log_lagn_5500``,
  ``log_ltorus``, ``log_lhbeta_agn``, ``log_lhbeta_broad``, and any parameter a
  component declares with ``Parameter.amplitude``, e.g. a renamed second AGN
  amplitude): the components
  normalized to it (an AGN disk and the torus or lines normalized to the
  disk, ...).
- Without an ``SSPStars`` emitter: one stellar
  term with amplitude ``logmass``/``mass`` and every parameter the stellar
  light depends on as an axis (feasible for a few parameters only).

Components normalized to the stars (``fagn``, ``galaxy_5500``, mass-normalized
lines) are part of the stellar terms; energy-balance dust emission follows the
term whose light is absorbed. Which parameters each term depends on is
measured, not assumed; the build checks that every term is linear in its
amplitude and refuses otherwise (e.g. broad lines with a Baldwin effect).

Interpolation, per axis: cubic Catmull-Rom in ``ln flux`` on a uniform grid
(in ``ln x`` for positive parameters spanning a decade or more), ghost nodes
extrapolated from inside the box; or linear in *flux* on the nodes at which a
component itself interpolates between table rows (``interpolation_nodes()``:
stellar and nebular metallicity, gas parameters, DL07 ``qpah``/``umin``,
torus axes, ...), subdivided ``z_subdiv`` times.

The emulator is an approximation: check it with
:func:`validate_photometry_emulator` before fitting with it, and weight
draws with :func:`emulator_log_weights` for exact results.
"""

import copy
import time

import numpy as np
import jax
import jax.numpy as jnp

from ..utils.jax_dtype import float_dtype as _float_dtype
from .shared_lookup import saves_reads, shared_flux
from ..utils.observations import image_observations

__all__ = ["PhotometryEmulator", "build_photometry_emulator",
           "validate_photometry_emulator", "emulator_log_weights"]

LN10 = float(np.log(10.0))
# Tables hold y = asinh(F / s_b): linear in the flux F below the per-band scale
# s_b (zero stays zero, errors there are absolute), logarithmic above it
# (relative errors). s_b is set from the data: NOISE_SCALE x the band's smallest
# pixel uncertainty at the term's largest amplitude in the prior box, kept
# within SCALE_RANGE of the band's brightest table flux. With the refinement
# target (~2e-3 in y) the absolute tolerance below s_b is ~0.01 sigma even at
# the largest amplitude; above it the error is relative.
TABLE_FORMAT = "asinh-1"
NOISE_SCALE = 5.0
SCALE_RANGE = (1e-12, 1e-2)
# Parameters the photometry is proportional to (scale of the parameter).
AMPLITUDE_PARAMS = {"logmass": "log10", "mass": "linear",
                    "log_lagn_5500": "log10", "log_ltorus": "log10",
                    "log_lhbeta_agn": "log10", "log_lhbeta_broad": "log10"}
_STELLAR_AMPS = ("logmass", "mass")


def _amplitude_scales(sm):
    """``{name: "log10" | "linear"}``: :data:`AMPLITUDE_PARAMS` plus every parameter a
    component declares as its absolute normalization (``Parameter.amplitude``), e.g. the
    amplitude of a second AGN component renamed with ``rename_params``. The built-in
    names keep their order first, so models without such parameters get the same terms."""
    out = dict(AMPLITUDE_PARAMS)
    declared = sm.amplitude_parameters() if hasattr(sm, "amplitude_parameters") else {}
    for n, s in declared.items():
        if out.get(n, s) != s:
            raise ValueError(f"photometry emulator: {n!r} is declared a {s} amplitude, "
                             f"expected {out[n]}")
        out[n] = s
    return out


def _limited_slope(a, b, xp=jnp):
    """Node slope from the secants ``a`` (left) and ``b`` (right): the
    centred (Catmull-Rom) slope, zero at a local extremum and at most 3x the
    smaller secant (Fritsch & Carlson 1980; Hyman 1983)."""
    c = 0.5 * (a + b)
    cap = 3.0 * xp.minimum(xp.abs(a), xp.abs(b))
    return xp.where(a * b > 0, xp.sign(c) * xp.minimum(xp.abs(c), cap), 0.0)


def _limited_hermite(y0, y1, y2, y3, t, xp=jnp):
    """Cubic between ``y1`` and ``y2`` at fraction ``t``, from the stencil
    ``y0..y3``. Identical to Catmull-Rom where the data are smooth and
    monotone; never leaves ``[min(y1, y2), max(y1, y2)]`` (no overshoot next
    to a step, e.g. a band dropping to zero). No divisions: finite first and
    second derivatives in the table values."""
    m1 = _limited_slope(y1 - y0, y2 - y1, xp)
    m2 = _limited_slope(y2 - y1, y3 - y2, xp)
    t2 = t * t
    t3 = t2 * t
    return ((2 * t3 - 3 * t2 + 1) * y1 + (t3 - 2 * t2 + t) * m1
            + (3 * t2 - 2 * t3) * y2 + (t3 - t2) * m2)


def _band_noise(observations):
    """Smallest positive pixel uncertainty per band (maggies; NaN if none)."""
    out = []
    for o in observations:
        sig = np.asarray(getattr(o, "uncertainty", np.nan), dtype=float)
        good = ~np.asarray(getattr(o, "mask", np.zeros(np.shape(sig), bool)), dtype=bool)
        v = sig[good & np.isfinite(sig) & (sig > 0)] if sig.ndim else np.zeros(0)
        out.append(float(v.min()) if v.size else np.nan)
    return np.asarray(out)


def _flux_scale(F, sigma, amp_max):
    """Per-band asinh scale ``s_b`` for a table of fluxes ``F`` (..., n_band) in
    table units, whose amplitude reaches ``amp_max`` table units in the prior
    box: ``NOISE_SCALE * sigma_b / amp_max``, kept within ``SCALE_RANGE`` of the
    band's brightest table flux (relative fallback without noise)."""
    n_band = np.shape(F)[-1]
    fmax = np.max(np.abs(np.asarray(F, dtype=float)).reshape(-1, n_band), axis=0)
    sigma = np.broadcast_to(np.asarray(sigma, dtype=float), (n_band,))
    s = NOISE_SCALE * sigma / max(float(amp_max), 1e-300)
    lo, hi = SCALE_RANGE[0] * fmax, SCALE_RANGE[1] * fmax
    s = np.where(np.isfinite(s) & (s > 0), s, 1e-8 * fmax)
    s = np.where(fmax > 0, np.clip(s, lo, hi), np.where(np.isfinite(s) & (s > 0), s, 1.0))
    return s.astype(np.float64)


def _is_a(obj, name):
    return any(c.__name__ == name for c in type(obj).__mro__)


def _axis_label(a):
    return a["name"] + ("" if a["n_per_pixel"] == 1 else f"_{a['component']}")


# ---------------------------------------------------------------------------
# the emulator
# ---------------------------------------------------------------------------

class PhotometryEmulator:
    """Sum of tabulated terms, each an exact amplitude times interpolated flux.

    Built by :func:`build_photometry_emulator`; holds NumPy arrays, plain
    values and (for stellar basis terms) a light copy of the ``SSPStars``
    emitter that computes the SFH weights; picklable. Attach with
    ``model.emulator = emu``.

    Attributes
    ----------
    terms : list of dict
        ``name``, ``amp`` (``{"kind": "param", "name", "scale", "ref"}``,
        ``{"kind": "basis", "index"}`` or ``{"kind": "sfr_young"}``),
        ``axes`` (per axis: ``name``, ``component``, ``n_per_pixel``,
        ``kind`` cubic/linear, ``transform`` log/lin, ``nodes`` in transformed
        units, ``extrapolate``), ``table`` (padded axes..., n_j, n_band;
        ``asinh(F / flux_scale)`` with ``F`` the flux per unit amplitude) and
        ``flux_scale`` (n_band,).
    covered : dict
        Free parameter -> prior bounds at build time; every free parameter of
        the model must be here (an axis, an amplitude, consumed by the SFH
        weights, or measured to have no effect on the photometry).
    band_names : list of str
    zred : float
    """

    shared_lookup = True        # False: every axis per pixel, to compare (scripts/bench_fast_emulator.py)

    def __init__(self, terms, band_names, zred, ssp=None, covered=None, meta=None):
        self.terms = terms
        self.band_names = list(band_names)
        self.zred = float(zred)
        self.ssp = ssp
        self.covered = dict(covered or {})
        self.meta = dict(meta or {})
        self._dev = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_dev"] = None
        return state

    @property
    def n_band(self):
        return len(self.band_names)

    @property
    def inputs(self):
        """All table axes (unique by parameter and component)."""
        seen, out = set(), []
        for t in self.terms:
            for a in t["axes"]:
                key = (a["name"], a["component"])
                if key not in seen:
                    seen.add(key)
                    out.append(a)
        return out

    @property
    def nbytes(self):
        return int(sum(t["table"].nbytes for t in self.terms if t.get("table") is not None))

    def describe(self):
        lines = [f"PhotometryEmulator: {self.n_band} bands at z = {self.zred:g}, "
                 f"{len(self.terms)} terms, tables {self.nbytes / 1e6:.0f} MB"]
        for t in self.terms:
            amp = t["amp"]
            if amp["kind"] == "param":
                what = f"x {amp['name']}"
            elif amp["kind"] == "basis":
                what = f"x {len(amp['index'])} stellar basis elements"
            else:
                what = "x young-window SFRs"
            axes = ", ".join(
                f"{_axis_label(a)} [{a['kind']}{', stretched' if a['transform'] == 'logoff' else ''}"
                f", {len(a['nodes'])}]" for a in t["axes"]) or "none"
            if t.get("conditional"):
                sh = ", ".join(n if npp == 1 else f"{n}_{c}"
                               for n, c, npp in t["conditional"]["shared"])
                n_grid = int(np.prod(t["conditional"]["grid_shape"]))
                acc = t.get("accuracy")
                ref = ("" if acc is None else
                       f"; refined {' -> '.join(f'{n}' for n, _ in acc['history'])} points, "
                       f"p99 error {acc['p99_error']:.1e} at random points (relative "
                       "above the noise scale, absolute below)")
                lines.append(f"  {t['name']}: {what}; per-pixel axes {axes}; recomputed "
                             f"from the exact model at every evaluation on {n_grid} grid "
                             f"points (exact in the shared {sh}){ref}")
            else:
                lines.append(f"  {t['name']}: {what}; axes {axes}")
        return "\n".join(lines)

    def __repr__(self):
        return self.describe()

    def check_model(self, layout, theta_index, within=False):
        """Raise if the model's parameters do not match this emulator.

        ``within=False`` (the scene model): every free parameter's prior box
        equals its box at build (a changed prior means a stale emulator).
        ``within=True`` (another model evaluated with these tables, e.g. the
        one-zone model of the integrated fit): each box lies inside the
        built one, and amplitudes (exact factors, no table range) may have
        any box."""
        for t in self.terms:
            for a in t["axes"]:
                if a["name"] not in layout:
                    raise ValueError(f"emulator input {a['name']!r} is not a model parameter")
        missing = [n for n in theta_index if n not in self.covered]
        if missing:
            raise ValueError(f"free parameters {missing} were not free when the emulator "
                             "was built; rebuild it for this configuration")
        amp_names = set(AMPLITUDE_PARAMS) | {t["amp"]["name"] for t in self.terms
                                             if t["amp"]["kind"] == "param"}
        lo, hi = layout.bounds()
        for name, (blo, bhi) in self.covered.items():
            if name not in theta_index:
                continue
            idx = np.arange(len(lo))[theta_index[name]]
            l, h = float(lo[idx].min()), float(hi[idx].max())
            if within:
                if name in amp_names:
                    continue
                tol = 1e-9 * max(1.0, abs(bhi - blo))
                if l < blo - tol or h > bhi + tol:
                    raise ValueError(f"the box of {name!r} [{l:g}, {h:g}] is not inside the emulator's "
                                     f"[{blo:g}, {bhi:g}]")
            elif not np.allclose(l, blo, equal_nan=True) or not np.allclose(h, bhi, equal_nan=True):
                raise ValueError(f"prior bounds of {name!r} changed since the emulator "
                                 "was built; rebuild it")

    # ------------------------------------------------------------------
    def _device(self):
        if self._dev is None:
            if any("flux_scale" not in t for t in self.terms):
                raise ValueError("this photometry emulator was built by an older version "
                                 "(ln-flux tables); rebuild it with "
                                 "build_photometry_emulator")
            # cast in numpy and place eagerly: the first call may come from inside a
            # jit trace, and a cached tracer would leak into later calls
            dtype = np.dtype(_float_dtype())
            dev = []
            with jax.ensure_compile_time_eval():
                for t in self.terms:
                    d = len(t["axes"])
                    if t.get("conditional"):
                        shape = tuple(len(a["nodes"]) + (2 if a["kind"] == "cubic" else 0)
                                      for a in t["axes"])
                        table = None
                    else:
                        shape = t["table"].shape[:d]
                        table = jax.device_put(np.asarray(
                            t["table"].reshape((-1,) + t["table"].shape[d:]), dtype=dtype))
                    strides = np.cumprod((list(shape[1:d]) + [1])[::-1])[::-1] if d else []
                    dev.append({
                        "table": table,
                        "strides": [int(s) for s in strides],
                        "nodes": [jax.device_put(np.asarray(a["nodes"], dtype=dtype))
                                  for a in t["axes"]],
                        "scale": jax.device_put(np.asarray(t["flux_scale"], dtype=dtype)),
                    })
            self._dev = dev
        return self._dev

    @staticmethod
    def _values(params, name, width, n_pix):
        """``(n_pix, width)`` per-pixel values of ``name`` (spatial or shared)."""
        v = jnp.asarray(params[name]).reshape(-1)
        if v.size == n_pix * width:
            return v.reshape(n_pix, width)
        if v.size == width:
            return jnp.broadcast_to(v.reshape(1, width), (n_pix, width))
        raise ValueError(f"emulator: {name!r} has {v.size} values; expected "
                         f"{width} or {n_pix * width}")

    def _axis_values(self, axes, params, n_pix):
        cols = [self._values(params, a["name"], a["n_per_pixel"], n_pix)[:, a["component"]]
                for a in axes]
        if not cols:
            return jnp.zeros((n_pix, 0), dtype=_float_dtype())
        return jnp.stack(cols, axis=1)

    @classmethod
    def _axis_columns(cls, axes, params, n_pix):
        """One array per axis: ``(n_pix,)`` for a map, ``(1,)`` for a shared parameter."""
        cols = []
        for a in axes:
            width = a["n_per_pixel"]
            n = 1 if jnp.size(params[a["name"]]) == width else n_pix
            cols.append(cls._values(params, a["name"], width, n)[:, a["component"]])
        return cols

    def _ssp_params(self, params, n_pix):
        from ..spectral.base import pixel_param
        reverse = {cur: orig for orig, cur in self.ssp._param_rename.items()}
        p = {}
        for spec in self.ssp.parameters:
            v = pixel_param(params, spec, n_pix, jnp)
            if v is not None:
                p[reverse.get(spec.name, spec.name)] = v
        return p

    def _amplitudes(self, term, params, n_pix, cache):
        amp = term["amp"]
        dtype = _float_dtype()
        if amp["kind"] == "param":
            v = self._values(params, amp["name"], 1, n_pix).astype(dtype)
            if amp["scale"] == "log10":
                return jnp.exp((v - amp["ref"]) * LN10)
            return v / amp["ref"]
        if "basis" not in cache:
            m, sfr = self.ssp.basis_amplitudes(self._ssp_params(params, n_pix), jnp)
            cache["basis"] = (m.astype(dtype), sfr.astype(dtype))
        m, sfr = cache["basis"]
        if amp["kind"] == "basis":
            return m[:, np.asarray(amp["index"])]
        return sfr

    def _conditional_table(self, t, params, sm, projection):
        """A conditional term's table at the current shared values: the exact
        photometry on the grid of its per-pixel axes (differentiable in the
        shared parameters), as ``(n_grid_padded, 1, n_band)`` values of
        ``asinh(F / flux_scale)``."""
        import dataclasses
        from .jax_scene_model import _spectral_model_fluxes
        c = t["conditional"]
        dtype = _float_dtype()
        shape = tuple(c["grid_shape"])
        n_grid = int(np.prod(shape))
        grid = jnp.asarray(c["grid_points"], dtype=dtype)          # (n_grid, d)
        p = {}
        for name, v in params.items():
            if name in c["spatial_base"]:
                b = np.asarray(c["spatial_base"][name], dtype=float).reshape(-1)
                p[name] = jnp.broadcast_to(jnp.asarray(b, dtype=dtype),
                                           (n_grid, b.size)).reshape(-1)
            else:
                p[name] = v                                          # shared: current value
        for d, a in enumerate(t["axes"]):
            npp = a["n_per_pixel"]
            cur = p[a["name"]].reshape(n_grid, npp)
            p[a["name"]] = cur.at[:, a["component"]].set(grid[:, d]).reshape(-1)
        for name, val in c["amp_values"].items():
            if name in c["spatial_base"]:
                p[name] = jnp.full((n_grid,), val, dtype=dtype)
            else:
                p[name] = jnp.full(np.shape(params[name]), val, dtype=dtype)
        proj = dataclasses.replace(projection, emulator=None)
        F = _spectral_model_fluxes(p, sm, proj, n_grid)              # (n_grid, n_band)
        # asinh(F / s): zero flux is zero, and its derivatives are bounded by
        # 1/s (ln F had a 1/F^2 second derivative that overflowed float32)
        inv_s = jnp.asarray(1.0 / np.asarray(t["flux_scale"], dtype=float), dtype=dtype)
        y = jnp.arcsinh(jnp.maximum(F, 0.0) * inv_s)
        table = y.reshape(shape + (F.shape[-1],))
        for d, a in enumerate(t["axes"]):
            if a["kind"] == "cubic":
                table = _pad_cubic(table, d, xp=jnp)
        return table.reshape((-1, 1, F.shape[-1]))

    def conditional_tables(self, params, sm, projection):
        """``{term index: table}`` of the conditional terms at the shared
        values in ``params`` (to evaluate them once and pass them to several
        ``photometry`` calls with ``tables=``)."""
        return {i: self._conditional_table(t, params, sm, projection)
                for i, t in enumerate(self.terms) if t.get("conditional")}

    def photometry(self, params, n_pix, sm=None, projection=None,
                   chunk_elements=1 << 24, tables=None):
        """Band fluxes ``(n_pix, n_band)`` in maggies from a scene params dict.

        ``sm`` and ``projection`` (the scene's spectral model and filter
        projection) are needed by conditional terms, which recompute their
        table from the exact model at the current shared parameters, unless
        ``tables`` (from ``conditional_tables`` at the same shared values)
        supplies them.

        Shared parameters are looked up once per scene where that saves
        table reads (:mod:`.shared_lookup`; the same numbers).
        """
        dev_all = self._device()
        cache = {}
        total = None
        for i, (t, dev) in enumerate(zip(self.terms, dev_all)):
            if t.get("conditional"):
                if tables is not None:
                    dev = dict(dev, table=tables[i])
                elif sm is None or projection is None:
                    raise ValueError("emulator: conditional terms need sm= and projection=")
                else:
                    dev = dict(dev, table=self._conditional_table(t, params, sm, projection))
            A = self._amplitudes(t, params, n_pix, cache)
            cols = None
            if self.shared_lookup and not t.get("conditional"):
                cols = self._axis_columns(t["axes"], params, n_pix)
            if cols and saves_reads(t["axes"], cols, int(np.prod(dev["table"].shape[-2:])), chunk_elements):
                f = shared_flux(dev, t["axes"], cols, A)
            else:
                x = self._axis_values(t["axes"], params, n_pix)
                f = _term_flux(dev, t["axes"], x, A, chunk_elements)
            total = f if total is None else total + f
        return total

    def ln_flux_unit(self, x):
        """Single-term emulators only: ``ln`` flux per unit amplitude at axis
        values ``x (n, d)`` (kept for inspection)."""
        if len(self.terms) != 1 or self.terms[0]["table"].shape[-2] != 1:
            raise ValueError("ln_flux_unit needs a single-term, single-element emulator")
        t, dev = self.terms[0], self._device()[0]
        A = jnp.ones((x.shape[0], 1), dtype=_float_dtype())
        return jnp.log(_term_flux(dev, t["axes"], x, A, 1 << 24))


def _term_flux(dev, axes, x, A, chunk_elements):
    """``sum_j A_j F_j(x)`` ``(n, n_band)`` for one term, ``F = s sinh(y)``."""
    n = x.shape[0]
    table = dev["table"]                       # (prod axes, n_j, n_band)
    n_j, n_band = table.shape[-2], table.shape[-1]
    d = len(axes)
    if d == 0:
        return A @ (dev["scale"] * jnp.sinh(table[0]))
    stencil = int(np.prod([4 if a["kind"] == "cubic" else 2 for a in axes]))
    per_pixel = stencil * n_j * n_band
    chunk = int(max(1, min(n, chunk_elements // max(per_pixel, 1))))

    def one(xs):
        xc, Ac = xs
        vals = _gather(dev, axes, xc)          # (c, n_j, n_band) linear flux
        return jnp.einsum("cj,cjb->cb", Ac, vals,
                          precision=jax.lax.Precision.HIGHEST)

    if chunk >= n:
        return one((x, A))
    n_chunks = -(-n // chunk)
    pad = n_chunks * chunk - n
    xp_ = jnp.concatenate([x, jnp.repeat(x[-1:], pad, axis=0)]) if pad else x
    Ap = jnp.concatenate([A, jnp.zeros((pad, A.shape[1]), A.dtype)]) if pad else A
    out = jax.lax.map(jax.checkpoint(one),
                      (xp_.reshape(n_chunks, chunk, -1), Ap.reshape(n_chunks, chunk, -1)))
    return out.reshape(n_chunks * chunk, n_band)[:n]


def _gather(dev, axes, x):
    """Interpolated per-element flux ``(n, n_j, n_band)`` at axis values ``x``."""
    dtype = _float_dtype()
    n = x.shape[0]
    table = dev["table"]
    n_j, n_band = table.shape[-2], table.shape[-1]
    d = len(axes)
    idx_parts, w_parts, kinds = [], [], []
    for k, a in enumerate(axes):
        xv = x[:, k].astype(dtype)
        if a["transform"] == "log":
            xv = jnp.log(jnp.maximum(xv, 1e-30))
        elif a["transform"] == "logoff":
            xv = jnp.log(jnp.maximum(xv + a["offset"], 1e-30))
        nodes = dev["nodes"][k]
        m = nodes.shape[0]
        if a["kind"] == "cubic":
            h = nodes[1] - nodes[0]
            p = jnp.clip((xv - nodes[0]) / h, 0.0, m - 1.0)
            i = jnp.clip(jnp.floor(p).astype(jnp.int32), 0, m - 2)
            w = p - i                                     # (n,) fraction in the cell
            # padded table: node j sits at j + 1; stencil i-1..i+2 -> i..i+3
            ii = i[:, None] + jnp.arange(4)[None, :]
        else:
            i = jnp.clip(jnp.searchsorted(nodes, xv, side="right") - 1, 0, m - 2)
            t = (xv - nodes[i]) / (nodes[i + 1] - nodes[i])
            if not a.get("extrapolate", False):
                t = jnp.clip(t, 0.0, 1.0)
            w = jnp.stack([1 - t, t], axis=-1)            # (n, 2)
            ii = i[:, None] + jnp.arange(2)[None, :]
        idx_parts.append(ii * dev["strides"][k])
        w_parts.append(w)
        kinds.append(a["kind"])
    flat = jnp.zeros((n,) + (1,) * d, dtype=jnp.int32)
    for k, ii in enumerate(idx_parts):
        shape = [n] + [1] * d
        shape[k + 1] = ii.shape[1]
        flat = flat + ii.reshape(shape)
    vals = table[flat]                                     # (n, s..., n_j, n_band)
    # cubic axes: slope-limited cubic in y = asinh(F / s), one axis at a time
    for k in range(d):
        if kinds[k] == "cubic":
            shape = [n] + [1] * (d + 2)
            t = w_parts[k].reshape(shape)
            y = [jax.lax.slice_in_dim(vals, q, q + 1, axis=k + 1) for q in range(4)]
            vals = _limited_hermite(y[0], y[1], y[2], y[3], t)
    f = dev["scale"] * jnp.sinh(vals)
    # linear axes: interpolate in flux (as the model does)
    for k in range(d):
        if kinds[k] == "linear":
            shape = [n] + [1] * d + [1, 1]
            shape[k + 1] = 2
            f = jnp.sum(f * w_parts[k].reshape(shape), axis=k + 1, keepdims=True)
    return f.reshape(n, n_j, n_band)


# ---------------------------------------------------------------------------
# building
# ---------------------------------------------------------------------------

def _pad_cubic(table, axis, xp=np):
    """Ghost nodes at both ends of ``axis`` by cubic extrapolation."""
    t = xp.moveaxis(table, axis, 0)
    if t.shape[0] < 4:
        first = 2 * t[0] - t[1]
        last = 2 * t[-1] - t[-2]
    else:
        first = 4 * t[0] - 6 * t[1] + 4 * t[2] - t[3]
        last = 4 * t[-1] - 6 * t[-2] + 4 * t[-3] - t[-4]
    return xp.moveaxis(xp.concatenate([first[None], t, last[None]], axis=0), 0, axis)


def _rename(comp, nodes):
    ren = getattr(comp, "_param_rename", {}) or {}
    return {ren.get(k, k): np.asarray(v, dtype=float) for k, v in nodes.items()}


def _component_breakpoints(sm):
    out = {}
    for c in sm.components:
        fn = getattr(c, "interpolation_nodes", None)
        if fn is None:
            continue
        for name, nodes in _rename(c, fn()).items():
            out[name] = np.unique(np.concatenate([out.get(name, np.zeros(0)), nodes]))
    return out


def _candidates(model, sm, exclude):
    """Free parameters that may be table axes, one entry per component."""
    layout = model.layout
    lo, hi = layout.bounds()
    all_idx = np.arange(model.ndim)
    cands, covered = [], {}
    for name, index in model.theta_index.items():
        idx = all_idx[index].reshape(-1)
        covered[name] = (float(lo[idx].min()), float(hi[idx].max()))
        if name in exclude:
            continue
        if name == "zred":
            raise NotImplementedError("photometry emulator: zred must be fixed")
        spec = sm.parameters.get(name) if hasattr(sm, "parameters") else None
        spec_shared = bool(spec is not None and getattr(spec, "shared", False))
        spatial = name in layout.spatial_names
        npp = int(layout.n_per_pixel[name]) if spatial else idx.size
        comp = np.arange(idx.size) % npp if spatial else np.arange(idx.size)
        for c in range(npp):
            sel = idx[comp == c]
            a, b = float(lo[sel].min()), float(hi[sel].max())
            if not (np.isfinite(a) and np.isfinite(b) and b > a):
                raise ValueError(f"photometry emulator: {name} needs finite prior bounds")
            cands.append({"name": name, "component": c, "n_per_pixel": npp,
                          "lo": a, "hi": b, "scope": "spatial" if spatial else "shared",
                          "spec_shared": spec_shared})
    for name in layout.names:
        if name in model.theta_index or name not in layout.spatial_names or name in exclude:
            continue
        v = np.asarray(model.params[name], dtype=float)
        if np.ptp(v) > 0:
            raise NotImplementedError(
                f"photometry emulator: fixed spatial {name!r} varies across "
                "pixels; free it or make it constant")
    return cands, covered


def _make_axis(c, n_cubic, breakpoints, z_subdiv):
    a = {k: c[k] for k in ("name", "component", "n_per_pixel")}
    lo, hi = c["lo"], c["hi"]
    bp = breakpoints.get(c["name"])
    if bp is not None and np.any((bp > lo) & (bp < hi)):
        knots = np.unique(np.concatenate([[lo, hi], bp[(bp > lo) & (bp < hi)]]))
        nodes = np.unique(np.concatenate([
            np.linspace(k0, k1, int(z_subdiv) + 1) for k0, k1 in zip(knots[:-1], knots[1:])]))
        a.update(kind="linear", transform="lin", nodes=nodes, extrapolate=False)
        return a
    log = lo > 0 and hi / lo >= 10.0
    t0, t1 = (np.log(lo), np.log(hi)) if log else (lo, hi)
    a.update(kind="cubic", transform="log" if log else "lin",
             nodes=np.linspace(t0, t1, int(n_cubic)), extrapolate=False)
    return a


def _physical(a, nodes):
    if a["transform"] == "log":
        return np.exp(nodes)
    if a["transform"] == "logoff":
        return np.exp(nodes) - a["offset"]
    return np.asarray(nodes, dtype=float)


def _stretched(a, frac):
    """A cubic ``lin`` axis re-spaced uniformly in ``ln(x - lo + x0)``,
    ``x0 = frac * (hi - lo)``: nodes packed toward the low end (same count)."""
    t = np.asarray(a["nodes"], dtype=float)
    lo, hi = float(t[0]), float(t[-1])
    x0 = frac * (hi - lo)
    off = x0 - lo
    nodes = np.linspace(np.log(lo + off), np.log(hi + off), len(t))
    return dict(a, transform="logoff", offset=float(off), nodes=nodes)


def _table_bytes(axes, n_j, n_band):
    return 4 * n_j * n_band * int(np.prod(
        [len(a["nodes"]) + (2 if a["kind"] == "cubic" else 0) for a in axes] or [1]))


def build_photometry_emulator(model, observations, sm, n_nodes=32, breakpoints="auto",
                              z_subdiv=4, batch_size=8192, max_table_mb=512,
                              n_probe=4, dependence_tol=1e-5, stellar="auto",
                              max_auto_axes=4, max_pixel_axes=3, n_nodes_conditional=24,
                              z_subdiv_conditional=2, target_error=2e-3,
                              max_conditional_points=2048, verbose=True):
    """Tabulate the scene's per-pixel photometry as a sum of exact-amplitude terms.

    Parameters
    ----------
    model : Model
        At its current ``theta`` (fixed parameters and the box come from it).
    observations : ObservationSet or list of ImageObservation
        Define the bands (order and filters) and their projection.
    sm : ModelComponents
    n_nodes : int
        Nodes per cubic axis (default 32); reduced per term (not below 12)
        when a table would exceed ``max_table_mb``.
    breakpoints : "auto", dict or None
        Parameter -> nodes for linear-in-flux axes. ``"auto"``: every
        component's ``interpolation_nodes()``; a dict adds to them.
    batch_size : int
        Pixels per call of the forward photometry.
    n_probe, dependence_tol :
        Random points and relative flux change used to decide which
        parameters each term depends on (5% steps of the prior box).
    stellar : {"auto", "basis", "axes"}
        How the stellar light is emulated (with an ``SSPStars`` emitter).
        ``"basis"``: exact SFH weights per SSP age / bin times tables over the
        remaining parameters (any SFH; costs an SFH integral and ~n_age table
        lookups per pixel). ``"axes"``: one table with the SFH parameters as
        axes, mass as the amplitude (fast; only for a few parameters).
        ``"auto"`` (default): ``"axes"`` if the stellar light depends on at
        most ``max_auto_axes`` parameters besides mass, or on at most
        ``max_pixel_axes`` per-pixel ones (the shared ones are then handled
        by a conditional term), else ``"basis"``.
    max_pixel_axes, n_nodes_conditional, z_subdiv_conditional :
        A term that depends on more than ``max_auto_axes`` parameters, some
        of them shared (one value per galaxy, e.g. SFH or attenuation-curve
        parameters, line ratios, a broad-line width), becomes *conditional*:
        its table spans only its per-pixel parameters (at most
        ``max_pixel_axes``; ``n_nodes_conditional`` nodes per cubic axis,
        ``z_subdiv_conditional`` subdivisions between breakpoints) and is
        recomputed from the exact model at the current shared values in
        every evaluation (exact and differentiable in the shared
        parameters; costs the exact model on the grid's points instead of
        on every pixel).
    target_error, max_conditional_points :
        Conditional grids are refined automatically: the spacing of whichever
        per-pixel axis helps most is halved until the 99th-percentile
        |Delta ln flux| against the exact model (random shared and per-pixel
        values, bands carrying >= 1e-6 of the brightest band) is below
        ``target_error``, or the grid would exceed ``max_conditional_points``.

    Returns
    -------
    emu : PhotometryEmulator
    """
    observations = image_observations(observations, model.pixel_grid)
    from .jax_scene_model import _spectral_model_fluxes, _unpack_scene_params

    t0 = time.time()
    saved = getattr(model, "emulator", None)
    model.emulator = None
    try:
        model.prepare_obs(observations, sm)
        projection = model._combined_filter_matrix
    finally:
        model.emulator = saved
    layout = model.layout
    sm_eval = projection.fit_sps if getattr(projection, "fit_sps", None) is not None else sm
    dtype = _float_dtype()
    B = int(batch_size)
    n_band = len(observations)
    rng = np.random.default_rng(0)

    # --- amplitudes and the stellar basis ---------------------------------
    amp_scale = _amplitude_scales(sm)
    amps = [n for n in amp_scale if n in layout]
    stellar_amp = next((n for n in _STELLAR_AMPS if n in layout), None)
    ssp = next((c for c in sm_eval.components if _is_a(c, "SSPStars")
                and getattr(c, "zinterp", None) == "reference"), None)
    if stellar not in ("auto", "basis", "axes"):
        raise ValueError("stellar must be 'auto', 'basis' or 'axes'")
    basis_possible = ssp is not None and stellar_amp is not None
    if stellar == "basis" and not basis_possible:
        raise ValueError("stellar='basis' needs an SSPStars emitter (zinterp='reference') "
                         "and a logmass or mass parameter")
    # Reference amplitudes from the upper part of each prior box (the same rule
    # for every model): tables are built per unit amplitude at the reference,
    # and at faint amplitudes components can hit the spectral model's
    # log-luminosity floor, where they stop scaling (e.g. an AGN map initialized
    # at the radial prior's "off" value).
    # A derived amplitude field (a parametric source, e.g. a point-source AGN) takes the box of its source's
    # log10 total: its pixel values are at most the total.
    derived = set(getattr(layout, "derived_names", ()))
    refs, offs = {}, {}
    lo_all, hi_all = layout.bounds()
    for n in amps:
        v = np.asarray(model.params[n], dtype=float).reshape(-1)
        a = b = np.nan
        if n in model.theta_index:
            idx = np.arange(model.ndim)[model.theta_index[n]]
            a, b = float(lo_all[idx].min()), float(hi_all[idx].max())
        elif n in derived:
            if amp_scale[n] != "log10":
                raise NotImplementedError(f"photometry emulator: derived amplitude {n!r} must be log10")
            a, b = layout.derived_bounds(n)
        if amp_scale[n] == "log10":
            refs[n] = (b - 0.1 * (b - a) if np.isfinite(a) and np.isfinite(b)
                       else float(np.max(v)))
            offs[n] = refs[n] - 40.0
        else:
            refs[n] = (0.9 * b if np.isfinite(b) and b > 0
                       else float(np.max(v)) if np.max(v) > 0 else 1.0)
            offs[n] = refs[n] * 1e-30
    # number of basis elements and windows from one evaluation of the weights
    base = _unpack_scene_params(jnp.asarray(model.theta, dtype=dtype), layout)
    n_x = n_win = 1
    z_name = None
    if basis_possible:
        lean = _lean_ssp(ssp)
        emu_probe = PhotometryEmulator([], [], 0.0, ssp=lean)
        m0, s0 = lean.basis_amplitudes(emu_probe._ssp_params(base, layout.n_pix), jnp)
        n_x, n_win = int(m0.shape[1]), int(s0.shape[1])
        z_name = ssp._param_rename.get("logzsol", "logzsol")

    # asinh scales: the data's noise per band and each term's largest amplitude
    sigma_b = _band_noise(observations)
    amp_hi = {}
    for n in amps:
        hi_n = np.nan
        if n in model.theta_index:
            hi_n = float(hi_all[np.arange(model.ndim)[model.theta_index[n]]].max())
        elif n in derived:
            hi_n = layout.derived_bounds(n)[1]
        amp_hi[n] = hi_n

    def amp_max(spec):
        """The term's largest amplitude in the prior box, in table units."""
        if spec["kind"] == "param":
            n, h = spec["on"], amp_hi[spec["on"]]
            if not np.isfinite(h):
                return 1.0
            return (10.0 ** (h - refs[n]) if amp_scale[n] == "log10"
                    else max(h / refs[n], 1.0))
        h = amp_hi.get(stellar_amp, np.nan)
        m_max = (10.0 ** h if amp_scale.get(stellar_amp) == "log10" else h) \
            if np.isfinite(h) else 1e13
        return m_max if spec["kind"] == "basis" else m_max / 1e6    # SFR <= M / 1 Myr

    exclude = set(amps)
    cands, covered = _candidates(model, sm, exclude)
    # a derived amplitude field is covered over its source's total box: the one-zone model of the integrated fit
    # samples the field itself (one pixel = the whole source), with that prior
    for n in amps:
        if n in derived:
            covered[n] = layout.derived_bounds(n)
    bps = {} if breakpoints is None else _component_breakpoints(sm_eval)
    for k, v in (breakpoints.items() if isinstance(breakpoints, dict) else []):
        bps[k] = np.unique(np.concatenate([bps.get(k, np.zeros(0)), np.asarray(v, float)]))
    n_c = len(cands)

    # --- one batched evaluator --------------------------------------------
    ss_k = [k for k, c in enumerate(cands) if c["spec_shared"]]

    def batch_params(X, amp_vals, S):
        p = {}
        for name, v in base.items():
            if name in layout.spatial_names:
                npp = int(layout.n_per_pixel[name])
                p[name] = jnp.broadcast_to(v.reshape(-1, npp)[0], (B, npp)).reshape(-1)
            else:
                p[name] = v
        groups = {}
        for k, c in enumerate(cands):
            groups.setdefault(c["name"], []).append((c["component"], k))
        for name, comps in groups.items():
            npp = cands[comps[0][1]]["n_per_pixel"]
            if cands[comps[0][1]]["spec_shared"]:
                # one value per evaluation (the spectral model requires it)
                vals = [None] * npp
                for c, k in comps:
                    vals[c] = S[ss_k.index(k)]
                p[name] = jnp.stack(vals)
                continue
            cols = [None] * npp
            for c, k in comps:
                cols[c] = X[:, k]
            p[name] = jnp.stack(cols, axis=1).reshape(-1) if npp > 1 else cols[0]
        for k, n in enumerate(amps):
            p[n] = amp_vals[:, k]
        return p

    def _phot_impl(X, amp_vals, m, sfr, S, use_override):
        if use_override:
            ssp._emulator_override = (m, sfr)
        try:
            return _spectral_model_fluxes(batch_params(X, amp_vals, S), sm, projection, B)
        finally:
            if use_override:
                ssp._emulator_override = None

    _phot = jax.jit(_phot_impl, static_argnums=5)
    mode = {"basis": False}          # set below; read at every evaluation

    nx_, nw_ = n_x, n_win

    def evaluate(X, amp_vals, m, sfr, desc=None):
        """Rows of (X, amplitude values, basis mass, sfr) -> flux (rows, n_band).

        Rows are evaluated in groups of equal spectral-shared values (one value
        per evaluation of the spectral model)."""
        X = np.asarray(X, dtype=float)
        if not ss_k:
            return _evaluate_rows(X, amp_vals, m, sfr, np.zeros(0), desc)
        keys, inv = np.unique(X[:, ss_k], axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        out = np.empty((len(X), n_band))
        for g, key in enumerate(keys):
            sel = np.flatnonzero(inv == g)
            out[sel] = _evaluate_rows(X[sel], np.asarray(amp_vals)[sel], np.asarray(m)[sel],
                                      np.asarray(sfr)[sel], key,
                                      desc if g == 0 and len(keys) == 1 else None)
        return out

    def _evaluate_rows(X, amp_vals, m, sfr, S, desc=None):
        n = len(X)
        out = np.empty((n, n_band))
        S_j = jnp.asarray(np.asarray(S, dtype=float), dtype=dtype)
        bar = None
        if verbose and desc:
            try:
                from ..utils.progress import tqdm
                bar = tqdm(total=n, desc=desc, unit="pt")
            except ImportError:
                print(f"{desc}: {n} points")
        for s in range(0, n, B):
            e = min(s + B, n)
            sl = slice(s, e)

            def padded(a):
                a = np.asarray(a[sl], dtype=float)
                if len(a) < B:
                    a = np.concatenate([a, np.repeat(a[-1:], B - len(a), axis=0)])
                return jnp.asarray(a, dtype=dtype)

            out[s:e] = np.asarray(_phot(padded(X), padded(amp_vals), padded(m),
                                        padded(sfr), S_j, mode["basis"]),
                                  dtype=np.float64)[:e - s]
            if bar is not None:
                bar.update(e - s)
        if bar is not None:
            bar.close()
        return out

    base_np = {k: np.asarray(v) for k, v in base.items()}

    def base_X(n):
        row = np.array([np.asarray(base_np[c["name"]]).reshape(-1, c["n_per_pixel"])[0, c["component"]]
                        if c["name"] in layout.spatial_names
                        else np.asarray(base_np[c["name"]]).reshape(-1)[c["component"]]
                        for c in cands])
        return np.repeat(row[None], n, axis=0)

    def random_X(n):
        return np.stack([rng.uniform(c["lo"], c["hi"], n) for c in cands], axis=1) \
            if n_c else np.zeros((n, 0))

    def amp_rows(n, on=None):
        """Amplitude values: ``on`` at its reference, every other one off."""
        a = np.array([refs[k] if k == on else offs[k] for k in amps])
        return np.repeat(a[None], n, axis=0) if amps else np.zeros((n, 0))

    def overrides(spec, j, n):
        m = np.zeros((n, nx_))
        sfr = np.zeros((n, nw_))
        if spec["kind"] == "basis":
            m[np.arange(n), j] = 1.0
        elif spec["kind"] == "sfr_young":
            sfr[np.arange(n), j] = 1.0
        return m, sfr

    def term_candidates(spec):
        if spec["kind"] == "basis":
            return [k for k, c in enumerate(cands) if c["name"] != z_name]
        return list(range(n_c))

    def probe(spec):
        """Which candidates each element of a term depends on: (ks, dep, Xr), or
        None if the term emits nothing."""
        ks = term_candidates(spec)
        n_j = spec["n_j"]
        if verbose:
            print(f"[emulator] term {spec['name']}: probing which of "
                  f"{len(ks)} parameters its light depends on ({n_j} element(s))")
        # dependence probe: random points, each candidate shifted by 5% of its box
        Xr = random_X(n_probe)
        if spec["kind"] == "basis":
            zc = [k for k, c in enumerate(cands) if c["name"] == z_name]
            nodes = ssp._nodes
            for k in zc:
                Xr[:, k] = nodes[len(nodes) // 2]
        rows_X, rows_j, rows_k = [], [], []
        for j in range(n_j):
            for pnt in range(n_probe):
                for k in [-1] + ks:
                    x = Xr[pnt].copy()
                    if k >= 0:
                        c = cands[k]
                        step = 0.05 * (c["hi"] - c["lo"])
                        x[k] = x[k] + step if x[k] + step <= c["hi"] else x[k] - step
                    rows_X.append(x)
                    rows_j.append(j)
                    rows_k.append(k)
        rows_X = np.asarray(rows_X, dtype=float).reshape(len(rows_j), n_c)
        rows_j = np.asarray(rows_j)
        rows_k = np.asarray(rows_k)
        m, sfr = overrides(spec, rows_j, len(rows_j))
        F = evaluate(rows_X, amp_rows(len(rows_j), spec["on"]), m, sfr)
        per = 1 + len(ks)
        F = F.reshape(n_j, n_probe, per, n_band)
        # the "off" amplitudes are finite: subtract what every other term leaks
        # (the rows do not depend on j)
        n_rows = n_probe * per
        F_off = evaluate(rows_X[:n_rows], amp_rows(n_rows, None), np.zeros((n_rows, nx_)),
                         np.zeros((n_rows, nw_))).reshape(1, n_probe, per, n_band)
        if not (np.all(np.isfinite(F)) and np.all(np.isfinite(F_off))):
            raise FloatingPointError(f"photometry emulator: non-finite photometry "
                                     f"probing term {spec['name']}")
        F = F - F_off
        ref = F[:, :, :1]
        scale = np.max(np.abs(ref), axis=3, keepdims=True)
        if np.max(scale) <= 1e-3 * np.max(np.abs(F_off)):
            return None                                # e.g. no young-driven emission
        rel = np.abs(F[:, :, 1:] - ref) / (np.abs(ref) + 1e-6 * scale + 1e-300)
        return ks, np.max(rel, axis=(1, 3)) > dependence_tol, Xr   # dep: (n_j, len(ks))

    # --- stellar mode, then the terms -------------------------------------
    stars_axes = {"name": "stars", "kind": "param", "n_j": 1, "on": stellar_amp,
                  "scale": amp_scale.get(stellar_amp)}
    if basis_possible and stellar == "basis":
        mode["basis"] = True
    elif basis_possible and stellar == "auto":
        pr = probe(stars_axes)
        deps = [] if pr is None else [k for k, d in zip(pr[0], pr[1][0]) if d]
        n_dep = len(deps)
        n_pix_dep = sum(cands[k]["scope"] == "spatial" for k in deps)
        mode["basis"] = n_dep > int(max_auto_axes) and n_pix_dep > int(max_pixel_axes)
        if verbose:
            how = ("exact SFH weights x per-age tables" if mode["basis"] else
                   "one table with the SFH parameters as axes" if n_dep <= int(max_auto_axes)
                   else "a table over the per-pixel parameters, recomputed at the shared ones")
            print(f"[emulator] stellar light depends on {n_dep} parameters besides mass "
                  f"({n_pix_dep} per pixel): {how}")
    basis_mode = mode["basis"]
    specs = []
    if basis_mode:
        specs.append({"name": "stars", "kind": "basis", "n_j": n_x, "on": None})
        specs.append({"name": "young", "kind": "sfr_young", "n_j": n_win, "on": None})
    elif stellar_amp is not None:
        specs.append(stars_axes)
    for n in amps:
        if n not in _STELLAR_AMPS:
            specs.append({"name": n, "kind": "param", "n_j": 1, "on": n,
                          "scale": amp_scale[n]})

    terms = []
    for spec in specs:
        pr = probe(spec)
        if pr is None:
            continue
        ks, dep, Xr = pr
        n_j = spec["n_j"]
        # linearity in the amplitude
        _check_linear(spec, evaluate, random_X, amp_rows, overrides, refs, offs,
                      amps, n_j, rng, Xr if spec["kind"] == "basis" else None)
        # group basis elements by the parameters their light depends on
        groups = {}
        for j in range(n_j):
            groups.setdefault(tuple(np.asarray(ks)[dep[j]]), []).append(j)
        for g, (axes_k, js) in enumerate(groups.items()):
            name = spec["name"] if len(groups) == 1 else f"{spec['name']}[{g}]"
            shared_k = [k for k in axes_k if cands[k]["scope"] == "shared"]
            pixel_k = [k for k in axes_k if cands[k]["scope"] == "spatial"]
            fits = (len(axes_k) <= int(max_auto_axes) and _table_bytes(
                [_make_axis(cands[k], 12, bps, z_subdiv) for k in axes_k],
                len(js), n_band) <= max_table_mb * 1e6)
            if spec["kind"] == "param" and shared_k and not fits:
                if len(pixel_k) > int(max_pixel_axes):
                    raise NotImplementedError(
                        f"photometry emulator: term {name} depends on {len(pixel_k)} "
                        f"per-pixel parameters ({', '.join(cands[k]['name'] for k in pixel_k)}) "
                        f"besides the shared ones; at most {max_pixel_axes} supported")
                term = _build_conditional_term(
                    name, spec, pixel_k, shared_k, cands, bps, n_nodes_conditional,
                    z_subdiv_conditional, refs, offs, amps, base_np, layout, evaluate,
                    base_X, amp_rows, overrides, rng, sigma_b, amp_max(spec),
                    target_error=target_error, max_points=max_conditional_points,
                    verbose=verbose)
            else:
                term = _build_term(name, spec, js, axes_k, cands, bps, n_nodes, z_subdiv,
                                   max_table_mb, n_band, ssp if basis_mode else None, z_name
                                   if basis_mode else None, refs, evaluate, base_X,
                                   amp_rows, overrides, sigma_b, amp_max(spec), verbose)
            terms.append(term)

    if not terms:
        raise NotImplementedError("photometry emulator: no terms (no amplitude parameter)")
    zred = float(np.asarray(layout.spec("zred").init).reshape(-1)[0]) if "zred" in layout else 0.0
    emu = PhotometryEmulator(
        terms, [getattr(o, "filter_name", f"band{k}") for k, o in enumerate(observations)],
        zred, ssp=_lean_ssp(ssp) if basis_mode else None, covered=covered,
        meta={"build_seconds": time.time() - t0, "basis_mode": basis_mode,
              "wave_points": int(len(sm_eval.wave)), "table_format": TABLE_FORMAT,
              "band_noise": sigma_b})
    if verbose:
        print(f"[emulator] {emu.describe()}\n[emulator] built in "
              f"{emu.meta['build_seconds']:.1f} s")
    return emu


def _lean_ssp(ssp):
    """A copy of the SSPStars emitter without its spectral basis (SFH weights only)."""
    lean = copy.copy(ssp)
    for k in ("_basis_a", "_basis_b", "_basis_young", "_basis_old", "_mass_tab",
              "_lbol_tab", "_qh_rel"):
        if hasattr(lean, k):
            setattr(lean, k, None)
    lean._consts = {}
    lean._emulator_override = None
    return lean


def _refined(a):
    """The axis with its node spacing halved (midpoints inserted; uniform stays uniform)."""
    nodes = np.asarray(a["nodes"], dtype=float)
    mid = 0.5 * (nodes[1:] + nodes[:-1])
    return dict(a, nodes=np.sort(np.concatenate([nodes, mid])))


def _grid_of(axes):
    shape = tuple(len(a["nodes"]) for a in axes)
    n_grid = int(np.prod(shape)) if shape else 1
    ijk = np.unravel_index(np.arange(n_grid), shape) if shape else ()
    grid = (np.stack([_physical(a, a["nodes"])[ijk[d]] for d, a in enumerate(axes)], axis=1)
            if axes else np.zeros((1, 0)))
    return shape, grid


def _interp_grid(axes, Y, x, scale):
    """Interpolate a table ``Y = asinh(F / scale)`` of shape ``shape + (n_band,)``
    (unpadded) at physical ``x``: flux ``(n, n_band)``."""
    dtype = _float_dtype()
    d = len(axes)
    for k, a in enumerate(axes):
        if a["kind"] == "cubic":
            Y = _pad_cubic(Y, k)
    shape = Y.shape[:d]
    strides = np.cumprod((list(shape[1:d]) + [1])[::-1])[::-1] if d else []
    dev = {"table": jnp.asarray(Y.reshape((-1, 1, Y.shape[-1])), dtype=dtype),
           "strides": [int(v) for v in strides],
           "nodes": [jnp.asarray(a["nodes"], dtype=dtype) for a in axes],
           "scale": jnp.asarray(scale, dtype=dtype)}
    if d == 0:
        return (np.asarray(scale) * np.sinh(np.asarray(Y).reshape(1, -1))).repeat(len(x), axis=0)
    return np.asarray(_gather(dev, axes, jnp.asarray(x, dtype=dtype)))[:, 0, :]


def _build_conditional_term(name, spec, pixel_k, shared_k, cands, bps, n_cubic,
                            z_subdiv, refs, offs, amps, base_np, layout, evaluate,
                            base_X, amp_rows, overrides, rng, sigma_b, amp_max,
                            target_error=2e-3, max_points=2048, n_shared_draws=8,
                            n_test=256, verbose=False):
    """A term whose table over its per-pixel axes is recomputed from the exact
    model at the current shared parameters in every evaluation.

    The grid is refined by one rule: measure the term's error against the exact
    model at random points (random shared values, random per-pixel values, every
    band) as ``|asinh(F_emu / s) - asinh(F / s)|`` -- relative error above the
    band's noise scale ``s``, absolute (in units of ``s``) below it -- and
    halve the spacing of whichever axis reduces its 99th percentile most, until
    it is below ``target_error`` or the grid would exceed ``max_points``.
    """
    col = {(c["name"], c["component"]): k for k, c in enumerate(cands)}
    axes = [_make_axis(cands[k], n_cubic, bps, z_subdiv) for k in pixel_k]

    def zero_overrides(n):
        m, sfr = overrides(spec, np.zeros(n, int), n)
        return m * 0, sfr * 0

    def rows(points, draw):
        X = base_X(len(points))
        for d, k in enumerate(pixel_k):
            X[:, k] = points[:, d]
        for k, v in draw.items():
            X[:, k] = v
        return X

    def exact(points, draw):
        m, sfr = zero_overrides(len(points))
        return evaluate(rows(points, draw), amp_rows(len(points), spec["on"]), m, sfr)

    draws = [{k: rng.uniform(cands[k]["lo"], cands[k]["hi"]) for k in shared_k}
             for _ in range(int(n_shared_draws))]
    tests = [np.stack([rng.uniform(cands[k]["lo"], cands[k]["hi"], int(n_test))
                       for k in pixel_k], axis=1) if pixel_k else np.zeros((int(n_test), 0))
             for _ in draws]
    truth = [exact(tp, dr) for tp, dr in zip(tests, draws)]
    # the asinh scale, fixed at build: from the exact fluxes at the base shared
    # values on the initial grid
    _, grid0 = _grid_of(axes)
    scale = _flux_scale(exact(grid0, {}), sigma_b, amp_max)

    def error(axes_):
        shape, grid = _grid_of(axes_)
        errs = []
        for dr, tp, Ft in zip(draws, tests, truth):
            Fg = exact(grid, dr)
            Y = np.arcsinh(np.maximum(Fg, 0.0) / scale).reshape(shape + (Fg.shape[-1],))
            Fe = _interp_grid(axes_, Y, tp, scale)
            e = np.abs(np.arcsinh(Fe / scale) - np.arcsinh(np.maximum(Ft, 0.0) / scale))
            if not np.all(np.isfinite(e)):
                raise FloatingPointError(f"photometry emulator: non-finite flux while "
                                         f"refining {name}")
            errs.append(e)
        return float(np.max(np.percentile(np.concatenate(errs), 99, axis=0)))

    err = error(axes)
    history = [(int(np.prod([len(a["nodes"]) for a in axes] or [1])), err)]
    # coordinate choice by measured error (same rule everywhere): a cubic axis
    # may be re-spaced in ln(x - lo + x0), packing nodes where ln flux bends
    for d, a in enumerate(list(axes)):
        if a["kind"] != "cubic" or a["transform"] != "lin":
            continue
        for frac in (0.01, 0.03, 0.1):
            trial = list(axes)
            trial[d] = _stretched(a, frac)
            e = error(trial)
            if e < 0.9 * err:
                err, axes = e, trial
    history[0] = (history[0][0], err)
    while err > target_error and axes:
        best = None
        for d in range(len(axes)):
            trial = list(axes)
            trial[d] = _refined(axes[d])
            if int(np.prod([len(a["nodes"]) for a in trial])) > int(max_points):
                continue
            e = error(trial)
            if best is None or e < best[0]:
                best = (e, trial)
        if best is None or best[0] >= 0.95 * err:
            break
        err, axes = best
        history.append((int(np.prod([len(a["nodes"]) for a in axes])), err))
    if verbose:
        steps = " -> ".join(f"{n} pts: {e:.1e}" for n, e in history)
        flag = "" if err <= target_error else f" (target {target_error:g} not reached)"
        print(f"[emulator] {name}: grid refinement, p99 error {steps}{flag}")

    shape, grid = _grid_of(axes)
    X = base_X(len(grid))
    for d, k in enumerate(pixel_k):
        X[:, k] = grid[:, d]
    m, sfr = zero_overrides(len(grid))
    F = evaluate(X, amp_rows(len(grid), spec["on"]), m, sfr)
    if not np.all(np.isfinite(F)):
        raise FloatingPointError(f"photometry emulator: non-finite photometry in {name}")
    spatial_base = {n: np.asarray(base_np[n]).reshape(-1, int(layout.n_per_pixel[n]))[0]
                    for n in layout.spatial_names}
    amp_values = {n: (refs[n] if n == spec["on"] else offs[n]) for n in amps}
    for a in axes:
        a["nodes"] = np.asarray(a["nodes"], dtype=float)
    return {"name": name,
            "amp": {"kind": "param", "name": spec["on"],
                    "scale": spec["scale"], "ref": refs[spec["on"]]},
            "axes": axes, "table": None, "flux_scale": scale,
            "accuracy": {"p99_error": err, "history": history},
            "conditional": {"shared": [(cands[k]["name"], cands[k]["component"],
                                        cands[k]["n_per_pixel"]) for k in shared_k],
                            "spatial_base": spatial_base, "amp_values": amp_values,
                            "grid_shape": shape, "grid_points": grid}}


def _check_linear(spec, evaluate, random_X, amp_rows, overrides, refs, offs, amps,
                  n_j, rng, Xb):
    """The term's photometry must be linear in its amplitude(s)."""
    n = 8
    X = random_X(n) if Xb is None else np.repeat(Xb[:1], n, axis=0)
    m0, s0 = overrides(spec, np.zeros(n, int), n)
    m0, s0 = m0 * 0, s0 * 0
    F_off = evaluate(X, amp_rows(n, None), m0, s0)     # leak of the other terms
    if spec["kind"] == "param":
        a0 = amp_rows(n, spec["on"])
        a1 = a0.copy()
        k = amps.index(spec["on"])
        if spec["scale"] == "log10":
            a1[:, k] += 1.0
            expect = 10.0
        else:
            a1[:, k] *= 2.0
            expect = 2.0
        F0 = evaluate(X, a0, m0, s0) - F_off
        F1 = evaluate(X, a1, m0, s0) - F_off
        # relative to each row's brightest band: a band the term does not emit
        # into (e.g. blueward of the Lyman limit) must not decide the test
        floor = 1e-6 * np.max(np.abs(F0), axis=1, keepdims=True)
        rel = np.abs(F1 - expect * F0) / (expect * (np.abs(F0) + floor) + 1e-300)
        dev = np.max(rel)
        detail = (f"; per band max deviation {np.round(np.max(rel, axis=0), 4).tolist()}, "
                  f"median term flux per band {np.median(np.abs(F0), axis=0).tolist()}")
    else:
        ja = rng.integers(0, n_j, n)
        jb = (ja + 1 + rng.integers(0, max(n_j - 1, 1), n)) % n_j
        ma, sa = overrides(spec, ja, n)
        mb, sb = overrides(spec, jb, n)
        a0 = amp_rows(n, None)
        Fa = evaluate(X, a0, ma, sa) - F_off
        Fb = evaluate(X, a0, mb, sb) - F_off
        Fab = evaluate(X, a0, ma + mb, sa + sb) - F_off
        tot = np.abs(Fa) + np.abs(Fb)
        floor = 1e-6 * np.max(tot, axis=1, keepdims=True)
        rel = np.abs(Fab - Fa - Fb) / (tot + floor + 1e-300)
        dev = np.max(rel)
        detail = f"; per band max deviation {np.round(np.max(rel, axis=0), 4).tolist()}"
    if not np.isfinite(dev) or dev > 1e-3:
        what = spec["on"] if spec["kind"] == "param" else spec["name"]
        raise NotImplementedError(
            f"photometry emulator: the photometry is not linear in {what} (relative "
            f"deviation {dev:.1e}{detail}); e.g. AGN broad lines with a Baldwin effect. "
            "Not emulated.")


def _build_term(name, spec, js, axes_k, cands, bps, n_nodes, z_subdiv, max_table_mb,
                n_band, ssp, z_name, refs, evaluate, base_X, amp_rows, overrides,
                sigma_b, amp_max, verbose):
    n_j = len(js)
    axes_c = [cands[k] for k in axes_k]
    z_axis = None
    zc = next((c for c in cands if c["name"] == z_name), None)
    if spec["kind"] == "basis" and zc is not None:
        # free metallicity: an axis on the stellar model's own nodes (linear in flux,
        # FSPS's rule, so exact). A fixed metallicity needs no axis: every row below
        # is evaluated at the model's fixed value (base_X / the unpacked theta).
        nodes = np.asarray(ssp._nodes, dtype=float)
        i0 = max(int(np.searchsorted(nodes, zc["lo"], side="right")) - 1, 0)
        i1 = min(int(np.searchsorted(nodes, zc["hi"], side="left")), len(nodes) - 1)
        i0 = min(i0, len(nodes) - 2)
        i1 = max(i1, i0 + 1)
        nodes = nodes[i0:i1 + 1]
        z_axis = {"name": z_name, "component": 0, "n_per_pixel": 1, "kind": "linear",
                  "transform": "lin", "nodes": nodes, "extrapolate": True}
    n_cubic = int(n_nodes)
    while True:
        axes = ([z_axis] if z_axis is not None else []) + [
            _make_axis(c, n_cubic, bps, z_subdiv) for c in axes_c]
        size = _table_bytes(axes, n_j, n_band)
        if size <= max_table_mb * 1e6 or n_cubic <= 12 or not any(
                a["kind"] == "cubic" for a in axes):
            break
        n_cubic = max(12, int(n_cubic * 0.8))
    if size > max_table_mb * 1e6:
        raise NotImplementedError(
            f"photometry emulator: term {name} needs a {size / 1e6:.0f} MB table "
            f"({', '.join(_axis_label(a) for a in axes)} x {n_j} elements); "
            "fix some parameters, or raise max_table_mb")
    shape = tuple(len(a["nodes"]) for a in axes)
    n_grid = int(np.prod(shape)) if shape else 1
    # rows: every grid point x every basis element
    ijk = np.unravel_index(np.arange(n_grid), shape) if shape else ()
    X = base_X(n_grid * n_j)
    col = {}
    for k, c in enumerate(cands):
        col[(c["name"], c["component"])] = k
    phys = [_physical(a, a["nodes"]) for a in axes]
    for d_, a in enumerate(axes):
        X[:, col[(a["name"], a["component"])]] = np.repeat(phys[d_][ijk[d_]], n_j)
    j_rows = np.tile(np.asarray(js), n_grid)
    m, sfr = overrides(spec, j_rows, len(j_rows))
    F = evaluate(X, amp_rows(len(j_rows), spec["on"]), m, sfr,
                 desc=f"[emulator] {name}: {n_grid} grid points x {n_j}")
    if not np.all(np.isfinite(F)):
        raise FloatingPointError(f"photometry emulator: non-finite photometry in {name}")
    F = np.maximum(F, 0.0)
    scale = _flux_scale(F, sigma_b, amp_max)
    table = np.arcsinh(F / scale).reshape(shape + (n_j, n_band))
    for d_, a in enumerate(axes):
        if a["kind"] == "cubic":
            table = _pad_cubic(table, d_)
    if spec["kind"] == "basis":
        amp = {"kind": "basis", "index": np.asarray(js, dtype=np.int32)}
    elif spec["kind"] == "sfr_young":
        amp = {"kind": "sfr_young"}
    else:
        amp = {"kind": "param", "name": spec["on"], "scale": spec["scale"],
               "ref": refs[spec["on"]]}
    for a in axes:
        a["nodes"] = np.asarray(a["nodes"], dtype=float)
    return {"name": name, "amp": amp, "axes": axes,
            "table": table.astype(np.float32), "flux_scale": scale}


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------

def validate_photometry_emulator(emu, model, observations, sm, thetas=None,
                                 n_random=20000, keep_points=True, seed=1, verbose=True):
    """Accuracy of the emulator against the full forward model.

    1. Random pixels with every free parameter uniform over its prior box
       (SFH, metallicity, dust, AGN, ...; amplitudes too; a parametric
       source's generated field per pixel over its total's box), every band:
       ``|Delta flux| / sigma_b`` where the exact flux is below ``10 sigma_b``
       (dark and faint bands; ``sigma_b`` the band's smallest pixel
       uncertainty; ``dsigma_median/p99/max``, ``faint_fraction``), and
       ``|Delta ln flux|`` where it is at least ``sigma_b`` (``median``,
       ``p99``, ``max``; ``measurable_fraction``). Absolute errors of fluxes
       far above the noise (e.g. amplitudes near the top of the prior box) are
       covered by the relative error.
       A non-finite prediction fails the validation (``FloatingPointError``).
    2. For each parameter vector in ``thetas``: predicted images with and
       without the emulator, ``max |Delta| / sigma`` per band, and the
       log-likelihood difference ``lnL_emu - lnL_full`` (good pixels only).

    Returns a dict with ``random`` (per-band statistics; absent for
    ``n_random=0``) and ``thetas`` (per-vector ``max_dsigma`` per band,
    ``dlnL``, per band ``dlnL_band`` and the full model's ``chi2_full_band``).
    With ``keep_points`` (default), ``random`` also keeps every validation
    point: ``reference`` and ``emulated`` fluxes ``(n, n_band)`` [maggies],
    ``states`` (the drawn parameter values), ``seed`` and the error
    definitions, so the per-band error distributions can be plotted and
    reproduced.
    """
    observations = image_observations(observations, model.pixel_grid)
    from .jax_scene_model import _spectral_model_fluxes, _unpack_scene_params

    out = {}
    saved = getattr(model, "emulator", None)
    model.emulator = None
    try:
        model.prepare_obs(observations, sm)
        projection = model._combined_filter_matrix
        layout = model.layout
        base = _unpack_scene_params(jnp.asarray(model.theta, dtype=_float_dtype()), layout)
        n = int(n_random)
        sigma_b = _band_noise(observations)
        rng = np.random.default_rng(int(seed))
        lo, hi = layout.bounds()
        all_idx = np.arange(model.ndim)
        # galaxy-wide parameters (shared in the scene or in the spectral
        # model) take one value per evaluation, as in a fit: drawn once per
        # chunk of pixels
        spec_shared = {nm for nm in model.theta_index
                       if nm not in layout.spatial_names
                       or getattr(sm.parameters.get(nm), "shared", False)}
        chunk = max(1, n if not spec_shared else min(n, 512))
        n = (n // chunk) * chunk
        drawn = {}
        for name in model.theta_index:
            idx = all_idx[model.theta_index[name]].reshape(-1)
            spatial = name in layout.spatial_names
            npp = int(layout.n_per_pixel[name]) if spatial else idx.size
            comp = np.arange(idx.size) % npp if spatial else np.arange(idx.size)
            cols = []
            for c in range(npp):
                sel = idx[comp == c]
                a, b = float(lo[sel].min()), float(hi[sel].max())
                if name in spec_shared:
                    v = np.repeat(rng.uniform(a, b, n // chunk), chunk)
                else:
                    v = rng.uniform(a, b, n)
                cols.append(v)
            drawn[name] = np.stack(cols, axis=1)
        # a parametric source's generated field (e.g. a point-source AGN's log_lagn_5500) is not free: its
        # per-pixel values are drawn over the source's total box, so the term is exercised from faint to the
        # brightest pixel the prior allows (the source's own parameters do not enter the per-pixel photometry)
        for name in getattr(layout, "derived_names", ()):
            a, b = layout.derived_bounds(name)
            drawn[name] = rng.uniform(a, b, n)[:, None]

        def chunk_params(s):
            p = {}
            for name, v in base.items():
                if name in drawn:
                    X = drawn[name][s:s + chunk]
                    p[name] = jnp.asarray(X[0] if name in spec_shared else X.reshape(-1),
                                          dtype=_float_dtype())
                elif name in layout.spatial_names:
                    npp = int(layout.n_per_pixel[name])
                    p[name] = jnp.broadcast_to(v.reshape(-1, npp)[0], (chunk, npp)).reshape(-1)
                else:
                    p[name] = v
            return p

        if n > 0:
            f_full = jax.jit(lambda q: _spectral_model_fluxes(q, sm, projection, chunk))
            f_emu = jax.jit(lambda q: emu.photometry(q, chunk, sm=sm, projection=projection))
            full, approx = [], []
            for s0 in range(0, n, chunk):
                q = chunk_params(s0)
                full.append(np.asarray(f_full(q), dtype=float))
                approx.append(np.asarray(f_emu(q), dtype=float))
            full, approx = np.concatenate(full), np.concatenate(approx)
            bad = ~np.isfinite(approx)
            if bad.any():
                raise FloatingPointError(
                    "photometry emulator: non-finite predictions at random points, per band "
                    + str(dict(zip(emu.band_names, bad.sum(axis=0).tolist()))))
            if not np.all(np.isfinite(full)):
                raise FloatingPointError("validate_photometry_emulator: the exact model "
                                         "gave non-finite photometry at random points")
            sig = np.where(np.isfinite(sigma_b) & (sigma_b > 0), sigma_b, np.nan)
            # absolute errors where they matter: fluxes up to 10 sigma (dark and
            # faint bands, false emission); brighter fluxes by relative error
            faint = full < 10 * sig
            dsig = np.where(faint, np.abs(approx - full) / sig, np.nan)
            measurable = full >= sig
            with np.errstate(divide="ignore", invalid="ignore"):
                rel = np.abs(np.log(np.maximum(approx, 1e-300)) - np.log(np.maximum(full, 1e-300)))
            rel = np.where(measurable, rel, np.nan)
            # points where no band is faint have no absolute error to rank
            worst = int(np.argmax(np.max(np.where(np.isfinite(dsig), dsig, -np.inf), axis=1)))

            def stats(e, q):
                import warnings
                with warnings.catch_warnings(), np.errstate(all="ignore"):
                    warnings.simplefilter("ignore", RuntimeWarning)   # empty selections -> NaN
                    if q == "median":
                        return np.nanmedian(e, axis=0)
                    if q == "p99":
                        return np.nanpercentile(e, 99, axis=0)
                    return np.nanmax(e, axis=0)

            out["random"] = {"median": stats(rel, "median"), "p99": stats(rel, "p99"),
                             "max": stats(rel, "max"),
                             "dsigma_median": stats(dsig, "median"),
                             "dsigma_p99": stats(dsig, "p99"),
                             "dsigma_max": stats(dsig, "max"),
                             "measurable_fraction": measurable.mean(axis=0),
                             "faint_fraction": faint.mean(axis=0),
                             "band_noise": sigma_b,
                             "worst_point": {k: np.round(v[worst], 4)
                                             for k, v in drawn.items()}}
            if keep_points:
                out["random"].update(
                    reference=full.astype(np.float64), emulated=approx.astype(np.float64),
                    states={k: np.asarray(v, np.float32) for k, v in drawn.items()},
                    seed=int(seed), n=int(n),
                    definitions={"percent": "100 (emulated - reference) / reference where "
                                            "the reference flux >= 1 sigma of the band "
                                            "(summary statistics above: |d ln F|)",
                                 "noise_scaled": "(emulated - reference) / sigma where the "
                                                 "reference flux < 10 sigma",
                                 "sigma": "the band's smallest pixel uncertainty",
                                 "states": "every free parameter uniform over its prior box; "
                                           "galaxy-wide parameters drawn once per chunk of "
                                           "pixels"})
            if verbose:
                wp = {k: (float(v[0]) if v.size == 1 else v.tolist())
                      for k, v in out["random"]["worst_point"].items()}
                print(f"[emulator] random points over the prior box, every band: |Delta flux| "
                      f"in units of the band's smallest pixel sigma where the flux is "
                      f"< 10 sigma, and |Delta ln flux| where it is >= sigma (largest "
                      f"absolute error at {wp}):")
                r = out["random"]
                for b, name in enumerate(emu.band_names):
                    print(f"   {name:>12s}  F < 10 sigma ({100 * r['faint_fraction'][b]:.0f}%): "
                          f"|dF|/sigma p99 {r['dsigma_p99'][b]:.1e} max {r['dsigma_max'][b]:.1e};"
                          f"  F >= sigma ({100 * r['measurable_fraction'][b]:.0f}%): |d ln F| "
                          f"p99 {r['p99'][b]:.1e} max {r['max'][b]:.1e}")

        out["thetas"] = []
        for th in ([] if thetas is None else thetas):
            model.emulator = None
            full_img, _ = model.predict(np.asarray(th), observations, sps=sm)
            model.emulator = emu
            emu_img, _ = model.predict(np.asarray(th), observations, sps=sm)
            model.emulator = None
            dsig, dlnl_b, chi2_b, n_good = [], [], [], 0
            for o, a, b in zip(observations, full_img, emu_img):
                a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
                good = ~np.asarray(getattr(o, "mask", np.zeros_like(a, bool)), dtype=bool)
                sig = np.asarray(o.uncertainty, dtype=float)
                flux = np.asarray(o.flux, dtype=float)
                if not np.all(np.isfinite(b[good])):
                    raise FloatingPointError(
                        f"photometry emulator: non-finite predicted image "
                        f"({getattr(o, 'filter_name', '?')}) at theta {len(out['thetas'])}")
                with np.errstate(invalid="ignore", divide="ignore"):
                    z = np.where(good, np.abs(b - a) / sig, 0.0)
                    ra, rb = (a - flux) / sig, (b - flux) / sig
                    dlnl_b.append(-0.5 * float(np.nansum(np.where(good, rb**2 - ra**2, 0.0))))
                    chi2_b.append(float(np.nansum(np.where(good, ra**2, 0.0))))
                dsig.append(float(np.nanmax(z)))
                n_good += int(good.sum())
            dlnl = float(np.sum(dlnl_b))
            out["thetas"].append({"max_dsigma": np.asarray(dsig), "dlnL": dlnl,
                                  "dlnL_band": np.asarray(dlnl_b),
                                  "chi2_full_band": np.asarray(chi2_b), "n_good": n_good})
            if verbose:
                print(f"[emulator] theta {len(out['thetas']) - 1}: dlnL {dlnl:+.3f} "
                      f"(full-model chi2 {np.sum(chi2_b):.4g} over {n_good} pixels)")
                for name, v, d, c in zip(emu.band_names, dsig, dlnl_b, chi2_b):
                    print(f"   {name:>12s}  max |Delta|/sigma {v:.1e}  dlnL {d:+9.3f}  "
                          f"chi2 {c:.4g}")
    finally:
        model.emulator = saved
    return out


def emulator_log_weights(samples, model, observations, sm, emu, batch_size=8,
                         verbose=True):
    """Importance weights from the emulator posterior to the exact one.

    Draws made with ``model.emulator = emu`` target the emulator posterior;
    weighting each draw by ``exp(lnL_exact - lnL_emu)`` (the priors are
    identical) gives exact posterior expectations, e.g. region occupancies.
    Costs one exact and one emulator forward evaluation per draw.

    Parameters
    ----------
    samples : (n, ndim) array, or a ``run_jax_nuts`` result (``samples``)
        or warmup result (``trace``).

    Returns
    -------
    dict
        ``log_weight`` (relative, max 0), ``weight`` (normalized),
        ``ess_fraction`` (Kish ESS / n), ``sd`` (sd of the log weights:
        ~0.1 or less means the emulator posterior is practically exact) and
        ``log_ratio`` (``lnL_exact - lnL_emu`` per draw, up to one constant).
    """
    observations = image_observations(observations, model.pixel_grid)
    if isinstance(samples, dict):
        samples = samples["samples"] if "samples" in samples else samples["trace"]
    samples = np.asarray(samples)
    saved = getattr(model, "emulator", None)
    try:
        model.emulator = None
        lp_exact, _, _ = model.build_log_posterior_fn(observations, sm, u_ref="init")
        model.emulator = emu
        lp_emu, _, _ = model.build_log_posterior_fn(observations, sm, u_ref="init")
    finally:
        model.emulator = saved
        model.prepare_obs(observations, sm)
    # each function closes over its own projection; the centring constants
    # differ by a constant, which cancels in normalized weights
    ll_exact = lp_exact.physical.log_likelihood
    ll_emu = lp_emu.physical.log_likelihood
    diff = jax.jit(jax.vmap(lambda th: ll_exact(th) - ll_emu(th)))
    dtype = _float_dtype()
    n = len(samples)
    out = []
    for i in range(0, n, int(batch_size)):
        chunk = samples[i:i + int(batch_size)]
        pad = int(batch_size) - len(chunk)
        if pad:
            chunk = np.concatenate([chunk, np.repeat(chunk[-1:], pad, axis=0)])
        out.append(np.asarray(diff(jnp.asarray(chunk, dtype=dtype)),
                              dtype=np.float64)[:len(chunk) - pad])
    lw = np.concatenate(out)
    raw = lw.copy()
    sd = float(np.std(lw))
    lw = lw - lw.max()
    w = np.exp(lw)
    w = w / w.sum()
    ess = 1.0 / np.sum(w**2) / n
    if verbose:
        print(f"[emulator] importance weights over {n} draws: sd(log w) = {sd:.3f}, "
              f"ESS = {100 * ess:.0f}%")
    return {"log_weight": lw, "weight": w, "ess_fraction": float(ess), "sd": sd,
            "log_ratio": raw}
