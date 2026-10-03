"""Per-run photometry emulator for the 2D scene model.

At fixed redshift and filters, a model pixel's band fluxes depend only on
that pixel's spectral parameters and scale exactly with its stellar mass.
:func:`build_photometry_emulator` tabulates ``ln flux`` per unit mass on a
grid over the free parameters' prior box, using the scene's own forward
photometry (trimmed wavelength grid, filters, redshift, lines, IGM), so it
emulates exactly what the fit computes. Evaluating the table replaces the
spectral model in the forward model (``model.emulator = emu``); PSF
convolution, resampling, priors and likelihood stay exact.

Interpolation:

- smooth axes (e.g. tage, tau, dust2): cubic Catmull-Rom in ``ln flux`` on a
  uniform grid (in ``ln x`` for positive parameters spanning a decade or
  more); the edges use ghost nodes extrapolated from inside the box, so the
  model is never evaluated outside the prior;
- breakpoint axes (``logzsol`` with FSPS's node interpolation): nodes at the
  model's own interpolation nodes plus subdivisions, linear in *flux*, the
  way the stellar model itself interpolates (exact for that part).

The emulator is an approximation: check it with
:func:`validate_photometry_emulator` (relative flux errors at random points,
image differences in sigma units and log-likelihood differences at given
parameter vectors) before fitting with it.
"""

import time

import numpy as np
import jax
import jax.numpy as jnp

from ..utils.jax_dtype import float_dtype as _float_dtype

__all__ = ["PhotometryEmulator", "build_photometry_emulator",
           "validate_photometry_emulator", "emulator_log_weights"]

LN10 = float(np.log(10.0))
_AMPLITUDES = (("logmass", "log10"), ("mass", "linear"))


def _catmull_rom(t):
    """Weights of nodes i-1, i, i+1, i+2 at fraction ``t`` in [i, i+1]."""
    t2, t3 = t * t, t * t * t
    return jnp.stack([(-t3 + 2 * t2 - t) / 2,
                      (3 * t3 - 5 * t2 + 2) / 2,
                      (-3 * t3 + 4 * t2 + t) / 2,
                      (t3 - t2) / 2], axis=-1)


class PhotometryEmulator:
    """Tabulated ``ln`` band flux per unit mass, interpolated per pixel.

    Built by :func:`build_photometry_emulator`; holds only NumPy arrays and
    plain values (picklable). Attach with ``model.emulator = emu``.

    Attributes
    ----------
    inputs : list of dict
        Per axis: ``name``, ``component``, ``n_per_pixel``, ``scope``
        ("spatial" or "shared"), ``kind`` ("cubic" or "linear"),
        ``transform`` ("log" or "lin"), ``nodes`` (in transformed units).
    amplitude : (str, str)
        The mass parameter and its scale: ("logmass", "log10") or
        ("mass", "linear").
    band_names : list of str
        Filters, in the observations' order.
    zred : float
    """

    def __init__(self, inputs, table, amplitude, amplitude_ref, band_names,
                 zred, meta=None):
        self.inputs = inputs
        self.table = np.asarray(table, dtype=np.float32)   # padded, (..., n_band)
        self.amplitude = tuple(amplitude)
        self.amplitude_ref = float(amplitude_ref)
        self.band_names = list(band_names)
        self.zred = float(zred)
        self.meta = dict(meta or {})
        self._dev = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_dev"] = None
        return state

    @property
    def n_band(self):
        return self.table.shape[-1]

    def describe(self):
        axes = ", ".join(
            f"{a['name']}{'' if a['n_per_pixel'] == 1 else '_' + str(a['component'])}"
            f" [{a['kind']}, {a['transform']}, {len(a['nodes'])} nodes]"
            for a in self.inputs)
        return (f"PhotometryEmulator: {self.n_band} bands at z = {self.zred:g}; "
                f"{axes}; amplitude {self.amplitude[0]}; table "
                f"{self.table.nbytes / 1e6:.0f} MB")

    def __repr__(self):
        return self.describe()

    # ------------------------------------------------------------------
    def _device(self):
        if self._dev is None:
            # cast in numpy and place eagerly: the first call may come from inside a
            # jit trace, and a cached tracer would leak into later calls
            dtype = np.dtype(_float_dtype())
            shape = self.table.shape
            strides = np.cumprod((list(shape[1:-1]) + [1])[::-1])[::-1]
            with jax.ensure_compile_time_eval():
                self._dev = {
                    "table": jax.device_put(np.asarray(
                        self.table.reshape(-1, shape[-1]), dtype=dtype)),
                    "strides": [int(s) for s in strides],
                    "nodes": [jax.device_put(np.asarray(a["nodes"], dtype=dtype))
                              for a in self.inputs],
                }
        return self._dev

    def input_values(self, params, n_pix):
        """Per-pixel physical input values ``(n_pix, d)`` from a scene params dict."""
        cols = []
        for a in self.inputs:
            v = jnp.asarray(params[a["name"]])
            if a["scope"] == "spatial":
                v = v.reshape(n_pix, a["n_per_pixel"])[:, a["component"]]
            else:
                v = jnp.broadcast_to(v.reshape(-1)[a["component"]], (n_pix,))
            cols.append(v)
        return jnp.stack(cols, axis=1)

    def ln_flux_unit(self, x):
        """``ln`` flux per reference amplitude at physical inputs ``x (n, d)``."""
        dev = self._device()
        dtype = _float_dtype()
        n = x.shape[0]
        idx = jnp.zeros((n,), dtype=jnp.int32)
        idx_parts, w_parts, kinds = [], [], []
        for k, a in enumerate(self.inputs):
            xv = x[:, k].astype(dtype)
            if a["transform"] == "log":
                xv = jnp.log(jnp.maximum(xv, 1e-30))
            nodes = dev["nodes"][k]
            m = nodes.shape[0]
            if a["kind"] == "cubic":
                h = nodes[1] - nodes[0]
                p = jnp.clip((xv - nodes[0]) / h, 0.0, m - 1.0)
                i = jnp.clip(jnp.floor(p).astype(jnp.int32), 0, m - 2)
                w = _catmull_rom(p - i)                       # (n, 4)
                # padded table: node j sits at j + 1; stencil i-1..i+2 -> i..i+3
                ii = i[:, None] + jnp.arange(4)[None, :]
            else:
                i = jnp.clip(jnp.searchsorted(nodes, xv, side="right") - 1, 0, m - 2)
                t = jnp.clip((xv - nodes[i]) / (nodes[i + 1] - nodes[i]), 0.0, 1.0)
                w = jnp.stack([1 - t, t], axis=-1)            # (n, 2)
                ii = i[:, None] + jnp.arange(2)[None, :]
            idx_parts.append(ii * dev["strides"][k])
            w_parts.append(w)
            kinds.append(a["kind"])
        d = len(self.inputs)
        # flat indices of the stencil, (n, s_1, ..., s_d)
        flat = jnp.zeros((n,) + (1,) * d, dtype=jnp.int32)
        for k, ii in enumerate(idx_parts):
            shape = [n] + [1] * d
            shape[k + 1] = ii.shape[1]
            flat = flat + ii.reshape(shape)
        vals = dev["table"][flat]                             # (n, s..., n_band)
        # cubic axes: weighted sum of ln flux
        for k in range(d):
            if kinds[k] == "cubic":
                shape = [n] + [1] * d + [1]
                shape[k + 1] = 4
                vals = jnp.sum(vals * w_parts[k].reshape(shape), axis=k + 1,
                               keepdims=True)
        vals = vals.reshape((n,) + tuple(2 if kinds[k] == "linear" else 1
                                          for k in range(d)) + (self.n_band,))
        if any(kd == "linear" for kd in kinds):
            # linear axes: interpolate in flux (as the model does), then log
            vmax = jnp.max(vals, axis=tuple(range(1, d + 1)), keepdims=True)
            f = jnp.exp(vals - vmax)
            for k in range(d):
                if kinds[k] == "linear":
                    shape = [n] + [1] * d + [1]
                    shape[k + 1] = 2
                    f = jnp.sum(f * w_parts[k].reshape(shape), axis=k + 1,
                                keepdims=True)
            vals = jnp.log(jnp.maximum(f, 1e-30)) + vmax
        return vals.reshape(n, self.n_band)

    def photometry(self, params, n_pix):
        """Band fluxes ``(n_pix, n_band)`` in maggies from a scene params dict."""
        x = self.input_values(params, n_pix)
        name, scale = self.amplitude
        amp = jnp.asarray(params[name]).reshape(-1)
        amp = jnp.broadcast_to(amp, (n_pix,)) if amp.size == 1 else amp.reshape(n_pix)
        if scale == "log10":
            ln_amp = (amp - self.amplitude_ref) * LN10
        else:
            ln_amp = jnp.log(jnp.maximum(amp, 1e-30)) - np.log(self.amplitude_ref)
        return jnp.exp(self.ln_flux_unit(x) + ln_amp[:, None])


# ---------------------------------------------------------------------------
# building
# ---------------------------------------------------------------------------

def _zinterp_nodes(sm):
    for c in sm.components:
        if getattr(c, "zinterp", None) == "reference" and hasattr(c, "_nodes"):
            return np.asarray(c._nodes, dtype=float)
    return None


def _scene_inputs(model, sm, amplitude):
    """Emulator axes: every free parameter but the amplitude, per component."""
    layout = model.layout
    lo, hi = layout.bounds()
    all_idx = np.arange(model.ndim)
    inputs = []
    for name, index in model.theta_index.items():
        if name == amplitude:
            continue
        if name == "zred":
            raise NotImplementedError("photometry emulator: zred must be fixed")
        spec = sm.parameters.get(name) if hasattr(sm, "parameters") else None
        scope = "spatial" if name in layout.spatial_names else "shared"
        if spec is not None and getattr(spec, "shared", False):
            raise NotImplementedError(
                f"photometry emulator: {name!r} is a shared parameter of the "
                "spectral model (one value for all pixels); fix it to emulate")
        idx = all_idx[index].reshape(-1)
        npp = int(layout.n_per_pixel[name]) if scope == "spatial" else idx.size
        comp = np.arange(idx.size) % npp if scope == "spatial" else np.arange(idx.size)
        for c in range(npp):
            sel = idx[comp == c]
            inputs.append({"name": name, "component": c, "n_per_pixel": npp,
                           "scope": scope, "lo": float(lo[sel].min()),
                           "hi": float(hi[sel].max())})
    for name in layout.names:
        if name in model.theta_index or name not in layout.spatial_names:
            continue
        v = np.asarray(model.params[name], dtype=float)
        if np.ptp(v) > 0:
            raise NotImplementedError(
                f"photometry emulator: fixed spatial {name!r} varies across "
                "pixels; free it or make it constant")
    return inputs


def _make_axes(inputs, n_nodes, breakpoints, z_subdiv):
    for a in inputs:
        lo, hi = a["lo"], a["hi"]
        if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
            raise ValueError(f"photometry emulator: {a['name']} needs finite bounds")
        bp = breakpoints.get(a["name"])
        if bp is not None:
            bp = np.asarray(bp, dtype=float)
            knots = np.unique(np.concatenate([[lo, hi], bp[(bp > lo) & (bp < hi)]]))
            nodes = np.unique(np.concatenate([
                np.linspace(k0, k1, int(z_subdiv) + 1)
                for k0, k1 in zip(knots[:-1], knots[1:])]))
            a.update(kind="linear", transform="lin", nodes=nodes)
            continue
        log = lo > 0 and hi / lo >= 10.0
        t0, t1 = (np.log(lo), np.log(hi)) if log else (lo, hi)
        a.update(kind="cubic", transform="log" if log else "lin",
                 nodes=np.linspace(t0, t1, int(n_nodes.get(a["name"], n_nodes["default"]))))
    return inputs


def _pad_cubic(table, axis):
    """Ghost nodes at both ends of ``axis`` by cubic extrapolation."""
    t = np.moveaxis(table, axis, 0)
    if t.shape[0] < 4:
        raise ValueError("cubic axes need at least 4 nodes")
    first = 3 * t[0] - 3 * t[1] + t[2]
    last = 3 * t[-1] - 3 * t[-2] + t[-3]
    return np.moveaxis(np.concatenate([first[None], t, last[None]], axis=0), 0, axis)


def build_photometry_emulator(model, observations, sm, n_nodes=32,
                              breakpoints="auto", z_subdiv=4, batch_size=8192,
                              verbose=True):
    """Tabulate the scene's per-pixel photometry over the prior box.

    Parameters
    ----------
    model : JaxSceneModel
    observations : list of ImageObservation
        Define the bands (order and filters) and their projection.
    sm : SpectralModel
    n_nodes : int or dict
        Nodes per cubic axis (default 32), or ``{name: n, "default": n}``.
    breakpoints : "auto", dict or None
        Axes interpolated linearly in flux on the given knots plus
        ``z_subdiv`` subdivisions per interval. ``"auto"``: ``logzsol`` at
        the stellar model's metallicity nodes when it interpolates between
        them (``SSPStars(zinterp="reference")``).
    batch_size : int
        Grid points evaluated per call of the forward photometry.

    Returns
    -------
    emu : PhotometryEmulator
    """
    from .jax_scene_model import _spectral_model_fluxes, _unpack_scene_params

    t0 = time.time()
    if not isinstance(n_nodes, dict):
        n_nodes = {"default": int(n_nodes)}
    n_nodes.setdefault("default", 32)
    saved = getattr(model, "emulator", None)
    model.emulator = None
    try:
        model.prepare_obs(observations, sm)
        projection = model._combined_filter_matrix
    finally:
        model.emulator = saved
    layout = model.layout

    amplitude = next(((nm, sc) for nm, sc in _AMPLITUDES if nm in model.theta_index), None)
    if amplitude is None:
        raise NotImplementedError("photometry emulator: needs a free logmass or mass")
    if breakpoints == "auto":
        zn = _zinterp_nodes(sm)
        breakpoints = {} if zn is None else {"logzsol": zn}
    breakpoints = dict(breakpoints or {})
    inputs = _make_axes(_scene_inputs(model, sm, amplitude[0]), n_nodes,
                        breakpoints, z_subdiv)
    d = len(inputs)
    if d == 0 or d > 5:
        raise NotImplementedError(f"photometry emulator: {d} input axes (supported 1-5)")

    # amplitude reference: a typical value (keeps float32 fluxes O(maggies))
    amp_vals = np.asarray(model.params[amplitude[0]], dtype=float).reshape(-1)
    amp_ref = float(np.median(amp_vals))
    if amplitude[1] == "linear" and amp_ref <= 0:
        amp_ref = 1.0

    base, _ = _unpack_scene_params(jnp.asarray(model.theta, dtype=_float_dtype()), layout)
    dtype = _float_dtype()
    B = int(batch_size)

    def batch_params(X, amp):
        p = {}
        for name, v in base.items():
            if name in layout.spatial_names:
                npp = int(layout.n_per_pixel[name])
                p[name] = jnp.broadcast_to(v.reshape(-1, npp)[0], (B, npp)).reshape(-1)
            else:
                p[name] = v
        groups = {}
        for k, a in enumerate(inputs):
            groups.setdefault(a["name"], []).append((a["component"], k))
        for name, comps in groups.items():
            npp = inputs[comps[0][1]]["n_per_pixel"]
            cols = [None] * npp
            for c, k in comps:
                cols[c] = X[:, k]
            p[name] = jnp.stack(cols, axis=1).reshape(-1) if npp > 1 else cols[0]
        p[amplitude[0]] = jnp.full((B,), amp, dtype=dtype)
        return p

    @jax.jit
    def ln_phot(X, amp):
        return jnp.log(jnp.maximum(
            _spectral_model_fluxes(batch_params(X, amp), sm, projection, B), 1e-38))

    def physical(a, nodes):
        return np.exp(nodes) if a["transform"] == "log" else nodes

    # linearity in the amplitude, at random points
    rng = np.random.default_rng(0)
    Xr = np.stack([physical(a, rng.uniform(a["nodes"][0], a["nodes"][-1], B))
                   for a in inputs], axis=1)
    Xr_j = jnp.asarray(Xr, dtype=dtype)
    if amplitude[1] == "log10":
        l0, l1, expect = (ln_phot(Xr_j, amp_ref), ln_phot(Xr_j, amp_ref + 1.0), LN10)
    else:
        l0, l1, expect = (ln_phot(Xr_j, amp_ref), ln_phot(Xr_j, 2 * amp_ref), np.log(2.0))
    dev = float(np.nanmax(np.abs(np.asarray(l1 - l0) - expect)))
    if not np.isfinite(dev) or dev > 1e-3:
        raise ValueError(f"photometry is not proportional to {amplitude[0]} "
                         f"(max deviation {dev:.2e} in ln flux); emulator not applicable")

    # the grid
    shape = tuple(len(a["nodes"]) for a in inputs)
    n_tot = int(np.prod(shape))
    n_band = len(observations)
    table = np.empty((n_tot, n_band), dtype=np.float32)
    phys_nodes = [physical(a, a["nodes"]) for a in inputs]
    bar = None
    if verbose:
        try:
            from tqdm.auto import tqdm
            bar = tqdm(total=n_tot, desc=f"[emulator] {n_tot} grid points", unit="pt")
        except ImportError:
            print(f"[emulator] evaluating {n_tot} grid points in batches of {B}")
    for s in range(0, n_tot, B):
        flat = np.arange(s, min(s + B, n_tot))
        ijk = np.unravel_index(flat, shape)
        X = np.zeros((B, d))
        X[:len(flat)] = np.stack([phys_nodes[k][ijk[k]] for k in range(d)], axis=1)
        X[len(flat):] = X[0]
        table[flat] = np.asarray(ln_phot(jnp.asarray(X, dtype=dtype), amp_ref))[:len(flat)]
        if bar is not None:
            bar.update(len(flat))
    if bar is not None:
        bar.close()
    if not np.all(np.isfinite(table)):
        raise FloatingPointError("photometry emulator: non-finite model photometry on the grid")
    table = table.reshape(shape + (n_band,))
    for k, a in enumerate(inputs):
        if a["kind"] == "cubic":
            table = _pad_cubic(table, k)
    for a in inputs:
        a.pop("lo"), a.pop("hi")
        a["nodes"] = np.asarray(a["nodes"], dtype=float)

    # float64 from the configuration (base holds the float32 working copy)
    zred = float(np.asarray(layout.spec("zred").init).reshape(-1)[0]) if "zred" in layout else 0.0
    emu = PhotometryEmulator(
        inputs, table, amplitude, amp_ref,
        [getattr(o, "filter_name", f"band{k}") for k, o in enumerate(observations)],
        zred, meta={"build_seconds": time.time() - t0, "n_grid": n_tot,
                    "linearity_dev": dev,
                    "wave_points": int(len(getattr(projection, "fit_sps", None).wave)
                                       if getattr(projection, "fit_sps", None) is not None
                                       else len(sm.wave))})
    if verbose:
        print(f"[emulator] {emu.describe()}; built in {emu.meta['build_seconds']:.1f} s "
              f"({n_tot} grid points)")
    return emu


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------

def validate_photometry_emulator(emu, model, observations, sm, thetas=None,
                                 n_random=20000, verbose=True):
    """Accuracy of the emulator against the full forward model.

    1. Random points, uniform over the input box (in the axes' transformed
       units): ``|Delta ln flux|`` per band (median, 99th percentile, max).
    2. For each parameter vector in ``thetas``: predicted images with and
       without the emulator, ``max |Delta| / sigma`` per band, and the
       log-likelihood difference ``lnL_emu - lnL_full`` (good pixels only).

    Returns a dict with ``random`` (per-band statistics) and ``thetas``
    (per-vector ``max_dsigma`` per band and ``dlnL``).
    """
    from .jax_scene_model import _spectral_model_fluxes, _unpack_scene_params

    out = {}
    saved = getattr(model, "emulator", None)
    model.emulator = None
    try:
        model.prepare_obs(observations, sm)
        projection = model._combined_filter_matrix
        layout = model.layout
        base, _ = _unpack_scene_params(jnp.asarray(model.theta, dtype=_float_dtype()), layout)
        n = int(n_random)
        rng = np.random.default_rng(1)
        X = np.stack([rng.uniform(a["nodes"][0], a["nodes"][-1], n) for a in emu.inputs],
                     axis=1)
        for k, a in enumerate(emu.inputs):
            if a["transform"] == "log":
                X[:, k] = np.exp(X[:, k])
        p = {}
        for name, v in base.items():
            if name in layout.spatial_names:
                npp = int(layout.n_per_pixel[name])
                p[name] = jnp.broadcast_to(v.reshape(-1, npp)[0], (n, npp)).reshape(-1)
            else:
                p[name] = v
        groups = {}
        for k, a in enumerate(emu.inputs):
            groups.setdefault(a["name"], []).append((a["component"], k))
        Xj = jnp.asarray(X, dtype=_float_dtype())
        for name, comps in groups.items():
            npp = emu.inputs[comps[0][1]]["n_per_pixel"]
            cols = [None] * npp
            for c, k in comps:
                cols[c] = Xj[:, k]
            p[name] = jnp.stack(cols, axis=1).reshape(-1) if npp > 1 else cols[0]
        p[emu.amplitude[0]] = jnp.full((n,), emu.amplitude_ref, dtype=_float_dtype())
        full = np.log(np.maximum(np.asarray(
            jax.jit(lambda q: _spectral_model_fluxes(q, sm, projection, n))(p)), 1e-38))
        approx = np.asarray(jax.jit(lambda q: jnp.log(emu.photometry(q, n)))(p))
        err = np.abs(approx - full)
        out["random"] = {"median": np.median(err, axis=0),
                         "p99": np.percentile(err, 99, axis=0),
                         "max": err.max(axis=0),
                         "worst_point": X[np.argmax(err.max(axis=1))]}
        if verbose:
            worst = {a["name"] + ("" if a["n_per_pixel"] == 1 else f"_{a['component']}"):
                     round(float(v), 4) for a, v in zip(emu.inputs, out["random"]["worst_point"])}
            print(f"[emulator] random points, |Delta ln flux| per band (worst at {worst}):")
            for b, name in enumerate(emu.band_names):
                print(f"   {name:>12s}  median {out['random']['median'][b]:.1e}  "
                      f"p99 {out['random']['p99'][b]:.1e}  max {out['random']['max'][b]:.1e}")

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
                good = np.asarray(getattr(o, "mask", np.ones_like(a, bool)), dtype=bool)
                sig = np.asarray(o.uncertainty, dtype=float)
                flux = np.asarray(o.flux, dtype=float)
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
        ``ess_fraction`` (Kish ESS / n) and ``sd`` (sd of the log weights:
        ~0.1 or less means the emulator posterior is practically exact).
    """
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
    sd = float(np.std(lw))
    lw = lw - lw.max()
    w = np.exp(lw)
    w = w / w.sum()
    ess = 1.0 / np.sum(w**2) / n
    if verbose:
        print(f"[emulator] importance weights over {n} draws: sd(log w) = {sd:.3f}, "
              f"ESS = {100 * ess:.0f}%")
    return {"log_weight": lw, "weight": w, "ess_fraction": float(ess), "sd": sd}
