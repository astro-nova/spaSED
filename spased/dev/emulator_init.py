"""
emulator_init.py -- a starting point for the scene fit from the emulator's colour tables (development, 2026-12-22).

A reasonable first guess, not a posterior (design and review: ``todo/emulator_inverse_init.md``). No nested sampling.

1. **Flat start.** Every colour parameter at the middle of its prior; the amplitudes fitted to the images.
2. **Table.** Combinations of the colour parameters spread evenly over the priors, with every emitter's band fluxes from
   the model's photometry emulator.
3. **Look-up.** Around every pixel, the data are compared with the flat model through the real PSFs. That gives the factor
   by which each band must change there. Every table row predicts such factors, with all amplitudes solved together (none
   below zero). Shared parameters take the values that fit all pixels best; maps take each pixel's best row.
4. **Clean-up** by the existing optimizer on the images, with all priors.

An **emitter** is one amplitude parameter (declared with ``Parameter.amplitude``) and all the light proportional to it:
a free map (solved per pixel, any number of them) or a parametric source (one amplitude over the image, any number). Every
other free parameter is a colour parameter. No parameter is named here. A source's position and shape keep their configured
values until the amplitude fits.

Because step 3 works with factors relative to a model seen through each band's own PSF, a galaxy of constant colour gets
constant factors: bands of different sharpness do not create gradients.

    start = emulator_start(model, observations)          # set model.emulator first: much faster
    initial = initialize_model(prepared, method="custom", init_values=start.init_values(), refine=False)
"""

import time
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import jax
import jax.numpy as jnp

from ..utils.jax_dtype import float_dtype as _float_dtype
from ..utils.observations import image_observations

__all__ = ["Start", "emulator_start", "flat_start", "clean_up"]

_HIGHEST = jax.lax.Precision.HIGHEST
_OFF = 30.0                          # dex below: no light in float32 (as source_profiles.W_FLOOR)
_BATCH = 1 << 24                     # largest array of a batch (memory only; the emulator's chunk size)


# ---------------------------------------------------------------------------
# emitters and colour parameters
# ---------------------------------------------------------------------------

@dataclass
class _Emitter:
    name: str                        # the amplitude parameter
    key: str                         # the model's field that carries it (a source's generated field)
    scale: str                       # "log10" | "linear"
    source: object = None

    def times(self, value, factor):
        """The amplitude ``value`` with its light multiplied by ``factor``."""
        return value + np.log10(np.maximum(factor, 10.0 ** -_OFF)) if self.scale == "log10" else value * factor

    def dark(self, value):
        return value - _OFF if self.scale == "log10" else 0.0 * value


class _Scene:
    """The model's emitters and colour parameters, and the light of each emitter for given parameters."""

    def __init__(self, model, sps):
        from ..models.jax_scene_model import _spectral_model_fluxes
        self.layout = lay = model.layout
        declared = {n: k for n, k in sps.amplitude_parameters().items() if n in lay}
        self.maps = [_Emitter(n, n, k) for n, k in declared.items() if lay.is_free(n) and lay.spec(n).spatial]
        self.sources = [_Emitter(s.luminosity, s.field, "log10", s) for s in lay.derived]
        self.emitters = self.maps + self.sources
        if not self.maps:
            raise NotImplementedError("emulator_start: the model has no free amplitude map (a spatial parameter declared "
                                      "with Parameter.amplitude, e.g. logmass)")
        if any(lay.spec(e.name).n != 1 for e in self.maps):
            raise NotImplementedError("emulator_start: amplitude maps with several components are not supported")
        skip = {e.name for e in self.emitters} | {n for s in lay.derived for n in s.input_names()}
        logs = sps.sampling_coordinates() if hasattr(sps, "sampling_coordinates") else {}
        dims = [(n, c, logs.get(n) == "log") for n in lay.free_names if n not in skip for c in range(lay.spec(n).n)]
        self.shared = [d for d in dims if not lay.spec(d[0]).spatial]
        self.local = [d for d in dims if lay.spec(d[0]).spatial]
        proj = model._combined_filter_matrix
        self._flux = lambda params, n: _spectral_model_fluxes(params, sps, proj, n)

    def values(self, dims, u):
        """Physical values of unit-cube points ``u`` ``(n, len(dims))``; parameters declared so are spread in log."""
        out = np.empty(np.shape(u))
        for j, (name, c, log) in enumerate(dims):
            spec = self.layout.spec(name)
            lo, hi = (b.reshape(-1, spec.n)[:, c] for b in self.layout.field_bounds(name))
            lo, hi = lo.min(), hi.max()
            if log and lo > 0 and np.isfinite(hi):
                out[:, j] = lo * (hi / lo) ** u[:, j]
            elif np.isfinite(hi - lo):
                out[:, j] = lo + (hi - lo) * u[:, j]
            else:                                                    # unbounded: spread as the prior itself
                out[:, j] = np.asarray(spec.prior.unit_transform(np.repeat(u[:, j:j + 1], spec.n, 1)), float)[:, c]
        return out

    def light(self, params, n):
        """Band fluxes ``(n_emitter, n, n_band)`` of each emitter alone; ``params`` flat, as the spectral model takes them."""
        dark = {e.key: e.dark(params[e.key]) for e in self.emitters}
        return jnp.stack([self._flux({**params, **dark, e.key: params[e.key]}, n) for e in self.emitters])

    def row_params(self, base, shared, rows):
        """Spectral parameters of ``rows`` at one set of shared values; amplitudes as in ``base`` (one pixel)."""
        m, out = rows.shape[0], {}
        for name in self.layout.names:
            spec = self.layout.spec(name)
            v = jnp.asarray(base[name], _float_dtype()).reshape(-1)
            out[name] = jnp.tile(v[:spec.n], m) if spec.spatial else v
        for j, (name, c, _) in enumerate(self.shared):
            out[name] = out[name].at[c].set(shared[j])
        for j, (name, c, _) in enumerate(self.local):
            out[name] = out[name].reshape(m, -1).at[:, c].set(rows[:, j]).reshape(-1)
        return out


# ---------------------------------------------------------------------------
# small non-negative least squares, elementwise (no batched LAPACK on the GPU)
# ---------------------------------------------------------------------------

def _solve_spd(N, c):
    """``N x = c`` for nested lists of equal-shaped arrays, and where the system is well determined."""
    n = len(c)
    M, v, ok = [list(r) for r in N], list(c), True
    for k in range(n):
        ok = ok & (M[k][k] > 1e-5 * N[k][k])                         # below: collinear to float32 rounding
        for i in range(k + 1, n):
            f = M[i][k] / jnp.where(M[k][k] > 0, M[k][k], 1.0)
            M[i] = [M[i][j] - f * M[k][j] for j in range(n)]
            v[i] = v[i] - f * v[k]
    x = [None] * n
    for k in reversed(range(n)):
        rest = sum((M[k][j] * x[j] for j in range(k + 1, n)), 0.0)
        x[k] = (v[k] - rest) / jnp.where(M[k][k] > 0, M[k][k], 1.0)
    return x, ok


def _nnls(N, c):
    """``(x, gain)`` with every ``x >= 0`` and ``chi^2 = chi^2(x = 0) - gain``: the best subset with a positive solution."""
    J = len(c)
    gain, x = jnp.zeros_like(c[0]), [jnp.zeros_like(c[0])] * J
    for size in range(1, J + 1):
        for S in combinations(range(J), size):
            y, ok = _solve_spd([[N[a][b] for b in S] for a in S], [c[a] for a in S])
            for v in y:
                ok = ok & (v > 0)
            g = sum(c[a] * v for a, v in zip(S, y))
            better = ok & (g > gain)
            gain = jnp.where(better, g, gain)
            new = dict(zip(S, y))
            x = [jnp.where(better, new.get(j, 0.0), x[j]) for j in range(J)]
    return x, gain


# ---------------------------------------------------------------------------
# the look-up
# ---------------------------------------------------------------------------

def _factors(model, observations, fluxes):
    """The data around every pixel as factors of the current model.

    ``fluxes``: each emitter's model-grid images ``(n_emitter, n_pix, n_band)``. In band ``b``, with ``m`` the model seen
    through the PSF, the data near pixel ``i`` are fitted as ``r_ib m``, each datum weighted by its inverse variance and by
    how much of pixel ``i``'s light it receives. Returns ``r``, its approximate inverse variance (neighbours share data, so
    it is not independent between pixels) and the same factors ``R`` for each emitter alone (they sum to 1)."""
    from ..models.jax_scene_model import _project_image
    shape, dtype = model.layout.grid_shape, _float_dtype()
    centre = np.zeros(shape)
    centre[shape[0] // 2, shape[1] // 2] = 1.0
    r, q, R = [], [], []
    for b, (obs, od) in enumerate(zip(observations, model._obs_data_cache)):
        forward = lambda im, od=od: _project_image(im, od)
        _, vjp = jax.vjp(forward, jnp.zeros(shape, dtype))
        A = lambda im: np.asarray(forward(jnp.asarray(im, dtype)), float)
        At = lambda y: np.asarray(vjp(jnp.asarray(y, dtype))[0], float).ravel()
        good = np.asarray(obs.good, bool)
        inv = np.where(good, 1.0 / np.where(good, obs.uncertainty, 1.0), 0.0)
        a = A(centre)
        kappa = np.sum(a ** 2) / np.sum(a)                           # 1 / the data pixels one model pixel's light covers
        unit = float(np.max(fluxes[:, :, b])) or 1.0                 # float32-safe magnitudes
        each = [A(f[:, b].reshape(shape) / unit) * unit * inv for f in fluxes]
        m = sum(each)
        den = At(m ** 2)
        use = den > 1e-6 * den.max()                                 # below: rounding of the float32 transform
        fit = lambda z: np.where(use, At(z * m) / np.where(use, den, 1.0), 0.0)
        r.append(fit(np.where(good, obs.flux, 0.0) * inv))
        q.append(np.where(use, den / kappa, 0.0))
        R.append([fit(e) for e in each])
    return np.stack(r, 1), np.stack(q, 1), np.moveaxis(np.array(R), 0, 2)


def _spread(n, d, seed):
    """``n`` (a power of two) evenly spread points of the unit cube (scrambled Sobol)."""
    if d == 0:
        return np.zeros((1, 0))
    from scipy.stats import qmc
    return np.clip(qmc.Sobol(d, seed=seed).random(n), 0.5 / n, 1 - 0.5 / n)


def _lookup(J, S, r, q, R, limits):
    """``one(rho)`` for the rows of one shared candidate: ``rho`` ``(n_emitter, n_row, n_band)``, each emitter's light over
    its light in the flat model. Pixel ``i`` is ``sum_j x_ij rho_j R_ji + sum_s L_s rho_s R_si``. Returns chi^2 summed over
    pixels, ``L``, each pixel's row and ``x``. ``L`` alternates with the rows, from two starts: the current light, and none."""
    P = r.shape[0]
    E = J + S
    mul = lambda a, b: jnp.matmul(a, b.T, precision=_HIGHEST)
    i = jnp.arange(P)

    def rows(rho, L):
        c = [mul(q * r * R[a], rho[a]) - sum((L[s] * mul(q * R[J + s] * R[a], rho[J + s] * rho[a]) for s in range(S)), 0.0)
             for a in range(J)]
        N = [[mul(q * R[a] * R[b], rho[a] * rho[b]) for b in range(J)] for a in range(J)]
        x, gain = _nnls(N, c)
        chi2 = jnp.sum(q * r * r, 1)[:, None] - gain
        for s in range(S):
            chi2 = chi2 - 2 * L[s] * mul(q * r * R[J + s], rho[J + s])
            for t in range(S):
                chi2 = chi2 + L[s] * L[t] * mul(q * R[J + s] * R[J + t], rho[J + s] * rho[J + t])
        j = jnp.argmin(chi2, 1)
        return jnp.sum(chi2[i, j]), j, jnp.stack([v[i, j] for v in x])

    def scene(rho, L, j, x):
        """The sources' amplitudes at fixed rows, the maps' amplitudes refitted: bounded least squares."""
        V = rho[:, j] * R                                            # (E, P, B)
        on = x > 0
        N = [[jnp.where(on[a] & on[b], jnp.sum(q * V[a] * V[b], 1), 1.0 * (a == b)) for b in range(J)] for a in range(J)]

        def left(v):
            y, ok = _solve_spd(N, [jnp.where(on[a], jnp.sum(q * V[a] * v, 1), 0.0) for a in range(J)])
            return v - sum(jnp.where(on[a] & ok, y[a], 0.0)[:, None] * V[a] for a in range(J))
        W = jnp.stack([left(V[k]) for k in range(J, E)])
        gram, rhs = jnp.einsum("pb,spb,tpb->st", q, W, W), jnp.einsum("pb,spb,pb->s", q, W, r)

        def sweep(_, L):
            for s in range(S):
                d = gram[s, s]
                new = L[s] + (rhs[s] - jnp.sum(gram[s] * L)) / jnp.where(d > 0, d, 1.0)
                L = L.at[s].set(jnp.where(d > 0, jnp.clip(new, limits[s, 0], limits[s, 1]), L[s]))
            return L
        return jax.lax.fori_loop(0, 1 if S == 1 else 100, sweep, L)

    def one(rho):
        if S == 0:
            chi2, j, x = rows(rho, jnp.zeros(0, r.dtype))
            return chi2, jnp.zeros(0, r.dtype), j, x

        def descend(L):
            for _ in range(4):                                       # each step lowers chi^2; a guess needs no more
                _, j, x = rows(rho, L)
                L = scene(rho, L, j, x)
            return (*rows(rho, L), L)
        now, none = descend(jnp.clip(jnp.ones(S, r.dtype), limits[:, 0], limits[:, 1])), descend(limits[:, 0])
        chi2, j, x, L = (jnp.where(now[0] <= none[0], a, b) for a, b in zip(now, none))
        return chi2, L, j, x
    return one


def _invert(model, observations, scene, theta, log2_rows, seed):
    """The look-up from the flat model ``theta``. Returns the new ``theta`` and the shared candidates' scores."""
    lay, dtype = scene.layout, _float_dtype()
    J, S, dS, dP = len(scene.maps), len(scene.sources), len(scene.shared), len(scene.local)
    fields = lay.unpack(theta, xp=np)
    flat = {k: jnp.asarray(v, dtype).reshape(-1) for k, v in fields.items()}
    r, q, R = _factors(model, observations, np.asarray(jax.jit(lambda p: scene.light(p, lay.n_pix))(flat), float))

    # the table: every emitter's light for K shared candidates x M rows, over its light in the flat model
    k = int(round(log2_rows * dS / max(dS + dP, 1)))
    K, M = 2 ** k if dS else 1, 2 ** (log2_rows - k) if dP else 1
    U, V = _spread(K, dS, seed), _spread(M, dP, seed + 1)
    cand, rows = scene.values(scene.shared, U), scene.values(scene.local, V)
    base = {n: np.ravel(v) for n, v in fields.items()}
    for e in scene.emitters:                                         # one pixel's reference amplitude (it cancels)
        base[e.key] = np.full_like(base[e.key], np.max(base[e.key]))
    now = [np.array([[float(np.ravel(fields[n])[c]) for n, c, _ in dims]]).reshape(1, len(dims))
           for dims in (scene.shared, scene.local)]
    table = jax.jit(jax.vmap(lambda s, rw: scene.light(scene.row_params(base, s, rw), rw.shape[0]), in_axes=(0, None)))
    step = max(1, 4096 // M)
    grid = np.arange(int(np.ceil(K / step)) * step) % K              # full batches: compiled once
    light = np.concatenate([np.asarray(table(jnp.asarray(cand[grid[a:a + step]], dtype), jnp.asarray(rows, dtype)), float)
                            for a in range(0, len(grid), step)])[:K]             # (K, E, M, B)
    ref = np.asarray(table(jnp.asarray(now[0], dtype), jnp.asarray(now[1], dtype)), float)[0]        # (E, 1, B)
    rho = np.where(ref > 0, light / np.where(ref > 0, ref, 1.0), 0.0)
    # float32-safe: a map's scale is per row, a source's per candidate (its amplitude is one number)
    scale = np.concatenate([rho[:, :J].mean(3, keepdims=True), np.broadcast_to(
        rho[:, J:].mean((2, 3), keepdims=True), (K, S, M, 1))], 1)
    scale = np.where(scale > 0, scale, 1.0)
    rho = rho / scale

    # rows are a finite distance apart, so no row can fit better than that: the typical colour step to the nearest row,
    # added to the errors, keeps the brightest pixels from deciding by the spacing of the table
    from scipy.spatial import cKDTree
    pick = np.random.default_rng(seed).choice(K * M, min(4096, K * M), replace=False)
    pts = np.concatenate([U[pick // M], V[pick % M]], 1)
    whole = np.concatenate([np.repeat(U, M, 0), np.tile(V, (K, 1))], 1)
    near = cKDTree(whole).query(pts, k=2)[1][:, 1]
    colour = rho[:, 0].reshape(K * M, -1)
    gap = np.median(np.abs(colour[near] - colour[pick]) / np.maximum(colour[pick], 1e-3), 0)
    q = np.where(q > 0, 1.0 / (1.0 / np.where(q > 0, q, 1.0) + (gap * r) ** 2), 0.0)

    lo_hi = []
    for e in scene.sources:
        lo, hi = (float(np.min(b)) for b in lay.field_bounds(e.name)) if lay.is_free(e.name) else (0.0, 0.0)
        at = float(np.ravel(fields[e.name])[0]) if lay.is_free(e.name) else 0.0
        lo_hi.append(10.0 ** np.clip([lo - at, hi - at], -_OFF, _OFF))
    lo_hi = np.array(lo_hi).reshape(S, 2)
    solve = lambda rh, lim: _lookup(J, S, jnp.asarray(r, dtype), jnp.asarray(q, dtype), jnp.asarray(R, dtype), lim)(rh)
    limits = lo_hi[None] * scale[:, J:, 0, :]                        # (K, S, 2)
    score = jax.jit(jax.vmap(lambda a, b: solve(a, b)[0]))
    step = max(1, min(K, _BATCH // (len(r) * max(M, r.shape[1]) * (J + S))))
    grid = np.arange(int(np.ceil(K / step)) * step) % K
    total = np.concatenate([np.asarray(score(jnp.asarray(rho[g], dtype), jnp.asarray(limits[g], dtype)), float)
                            for g in grid.reshape(-1, step)])[:K]
    best = int(np.nanargmin(total))
    _, L, j, x = (np.asarray(v, float) for v in jax.jit(solve)(jnp.asarray(rho[best], dtype),
                                                               jnp.asarray(limits[best], dtype)))
    j = j.astype(int)

    new = {n: np.array(v, float, copy=True) for n, v in fields.items()}
    for d, (name, c, _) in enumerate(scene.shared):
        new[name].reshape(-1)[c] = cand[best, d]
    for d, (name, c, _) in enumerate(scene.local):
        new[name].reshape(lay.n_pix, -1)[:, c] = rows[j, d]
    for a, e in enumerate(scene.maps):
        info = np.sum(q * (rho[best, a, j] * R[a]) ** 2, 1)          # not below its own uncertainty; no data: typical
        f = np.where(info > 0, np.maximum(x[a], 1 / np.sqrt(np.where(info > 0, info, 1.0))), np.nan)
        f = np.where(np.isfinite(f), f, np.nanmedian(f)) / scale[best, a, j, 0]
        new[e.name] = e.times(new[e.name], f.reshape(new[e.name].shape))
    for s, e in enumerate(scene.sources):
        if lay.is_free(e.name):
            new[e.name] = e.times(new[e.name], L[s] / scale[best, J + s, 0, 0])
    lo, hi = lay.bounds()
    return np.clip(lay.pack(new), lo, hi), {"candidates": cand, "score": total, "rows": M, "gap": gap}


# ---------------------------------------------------------------------------
# the start
# ---------------------------------------------------------------------------

@dataclass
class Start:
    """``theta``: the start (physical units, inside the priors). ``flat`` and ``lookup``: the states before it. ``seconds``
    per step, ``search``: the shared candidates and their scores, ``message``: how the clean-up ended."""
    model: object
    theta: np.ndarray
    flat: np.ndarray
    lookup: np.ndarray
    seconds: dict
    search: dict
    message: str

    def init_values(self):
        """The start as ``initialize_model(method="custom", init_values=...)`` takes it."""
        p = self.model.layout.unpack(self.theta, xp=np)
        return {n: p[n] for n in self.model.layout.free_names}


def _inside(model, theta):
    from ..fitting.integrated import nudge_inside
    lo, hi = model.layout.bounds()
    return nudge_inside(np.clip(theta, lo, hi), lo, hi)[0]


def clean_up(model, observations, theta, **optimize):
    """The full-model optimizer from one state: amplitudes first, then every free parameter. Returns ``(theta, message)``."""
    from ..fitting.jax_sampling import run_multistart_optimize
    sps = model.components
    observations = image_observations(observations, model.pixel_grid)
    model.prepare_obs(observations, sps)
    names = [e.name for e in _Scene(model, sps).emitters if model.layout.is_free(e.name)]
    out = run_multistart_optimize(observations, model, sps, starts=[("start", theta)], spatial_priors=model.spatial_priors,
                                  stage1_free=tuple(names), set_best=False, **{"verbose": 0, **optimize})["best"]
    return _inside(model, out["theta_map"]), f"{out['n_iter']} iterations; {out['message']}"


def flat_start(model, observations, **amplitude_fit):
    """Every colour parameter at the middle of its range, the amplitudes fitted to the images with all priors."""
    from ..fitting.integrated import fit_amplitudes
    observations = image_observations(observations, model.pixel_grid)
    model.prepare_obs(observations, model.components)
    scene = _Scene(model, model.components)
    lay = model.layout
    p = lay.initial_params()
    for dims in (scene.shared, scene.local):
        for (name, c, _), v in zip(dims, scene.values(dims, np.full((1, len(dims)), 0.5))[0]):
            p[name].reshape(-1, lay.spec(name).n)[:, c] = v
    for e in scene.maps:
        p[e.name][...] = np.median(lay.spec(e.name).prior.unit_transform(np.full(lay.spec(e.name).shape, 0.5)))
    # equal shares of the observed light, so that the fit starts at the right brightness
    data = np.array([np.sum(np.where(o.good, o.flux, 0.0)) for o in observations])
    p = lay.unpack(lay.pack(p), xp=np)
    light = np.asarray(scene.light({k: jnp.asarray(v, _float_dtype()).reshape(-1) for k, v in p.items()}, lay.n_pix), float)
    for e, f in zip(scene.emitters, light.sum(1)):
        if lay.is_free(e.name):
            p[e.name] = e.times(p[e.name], max(np.median(data / f), 1e-30) / len(scene.emitters))
    theta = _inside(model, lay.pack(p))
    out, _, info = fit_amplitudes(model, observations, model.components, [theta], spatial_priors=model.spatial_priors,
                                  progress=False, **amplitude_fit)
    return out[0], info[0]


def emulator_start(model, observations, log2_rows=16, seed=0, optimize=None):
    """A starting point of the scene fit (module docstring). Returns a :class:`Start`; the model's values are left as they
    were.

    ``log2_rows``: table rows, 2**16 = 65,536 (unconfirmed: 16 values per axis for four colour parameters). ``optimize``:
    options of the clean-up (:func:`~spased.fitting.jax_sampling.run_multistart_optimize`), ``False`` for none. ``seed``:
    another table."""
    observations = image_observations(observations, model.pixel_grid)
    original, seconds, t = np.asarray(model.theta, float).copy(), {}, time.time()

    def lap(name):
        nonlocal t
        seconds[name], t = time.time() - t, time.time()
    try:
        flat, _ = flat_start(model, observations)
        lap("flat start")
        looked, search = _invert(model, observations, _Scene(model, model.components), flat, int(log2_rows), seed)
        looked = _inside(model, looked)
        lap("look-up")
        theta, message = (looked, "no clean-up") if optimize is False else clean_up(model, observations, looked,
                                                                                    **(optimize or {}))
        lap("clean-up")
    finally:
        model.set_parameters(original)
    return Start(model, theta, flat, looked, seconds, search, message)
