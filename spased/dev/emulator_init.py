"""
emulator_init.py -- sampler starts by looking pixels up in a table of model colours (development, 2026-12-22).

Meant to replace stage 3's dispersed starts (``initialize_model(method="dynesty_dispersed")``), which give every pixel
the same stellar population. No nested sampling is used. It finds starting points, not a posterior: scores and optima
are never weights.

1. **Colours on the model grid** (:func:`pixel_colours`). Every band's flux per model pixel, relative to the sharpest
   image and averaged over that band's PSF, through the forward model's own PSF and pixel integration.
2. **Table.** Parameter combinations spread evenly over the priors, with their band fluxes from the model's photometry
   emulator (or the full spectral model when it has none).
3. **Look-up.** For one candidate set of the galaxy-wide values, each pixel takes the row that matches its colours best,
   its brightness solved directly. A parametric source (an AGN) is one more brightness, solved over all pixels. The
   candidate's score is the summed chi^2.
4. **Several solutions.** The best candidates that are local optima are kept apart, and each is searched more finely.
5. **Clean-up** with the existing optimizer on the real images (PSFs, all priors), and grouping of equal solutions.

No parameter is named here. Their roles come from the model's declarations:

=============================  ==========================================================================
free spatial amplitude         the pixel's brightness: solved (exactly one such map is supported)
parametric source              total solved; centre from the sharpest image; other shape parameters kept
any other free shared value    searched: part of a candidate
any other free map             looked up: a column of the table
=============================  ==========================================================================

Use::

    from spased.dev.emulator_init import emulator_starts
    starts = emulator_starts(model, observations)            # model.emulator should be set: much faster
    starts.report(); starts.plot("starts.png")
    initial = initialize_model(prepared, method="custom", init_values=starts.init_values(), refine=False)

``starts.thetas`` is ``(n_solutions, ndim)`` in physical units, best first and strictly inside the priors, so that the
cold temperatures can later be started from different rows of it. ``run_nrpt`` takes a single start today.

Approximations, all repaired by the clean-up: the colours of different bands are averaged over different PSFs;
neighbouring pixels are treated as independent; the continuity prior is ignored until step 5.
"""

import time
from dataclasses import asdict, dataclass, field

import numpy as np
import jax
import jax.numpy as jnp

from ..utils.jax_dtype import float_dtype as _float_dtype
from ..utils.observations import image_observations

__all__ = ["InitSettings", "Starts", "emulator_starts", "pixel_colours"]

_HIGHEST = jax.lax.Precision.HIGHEST
_OFF = 30.0          # dex below the reference: an amplitude this low adds nothing in float32 (as source_profiles.W_FLOOR)


@dataclass
class InitSettings:
    """Search sizes. None is confirmed by the user as a general default; ``report()`` shows how much each finer search
    still improved the score, which says whether they are large enough.

    n_starts : solutions kept through the search. 8: ``initialization.n_seeds`` of ``inference.default.yaml``.
    log2_combinations : table size, 2**20 (about a million: 32 values per axis for four parameters), shared between
        candidates and rows in proportion to the number of parameters each covers.
    n_zoom : finer searches around each solution. The range searched follows from the spacing of the previous one.
    n_alternate : alternations between the source's brightness and the pixels' rows. Each lowers chi^2.
    max_elements : largest array of one batch (memory only); the emulator's own chunk size.
    max_pixels : model evaluations per batch (memory only), a power of two; a 64 x 64 scene.
    """
    n_starts: int = 8
    log2_combinations: int = 20
    n_zoom: int = 2
    n_alternate: int = 4
    max_elements: int = 1 << 24
    max_pixels: int = 4096
    seed: int = 0


# ---------------------------------------------------------------------------
# the parameters' roles
# ---------------------------------------------------------------------------

class _Roles:
    """Which free parameter is solved, searched or looked up, and the model evaluated on table rows."""

    def __init__(self, model, sps):
        from ..fitting.integrated import amplitude_names
        self.layout = lay = model.layout
        amps = amplitude_names(model, sps)
        if len(amps) != 1:
            raise NotImplementedError(
                f"emulator_starts: needs exactly one free spatial amplitude map, this model has {sorted(amps) or 'none'}. "
                "Give a second component's light as a parametric source (params['parametric']), or fix its map.")
        (self.amp, self.amp_scale), = amps.items()
        if len(lay.derived) > 1:
            raise NotImplementedError("emulator_starts: one parametric source at most, this model has "
                                      f"{[s.field for s in lay.derived]}")
        self.source = lay.derived[0] if lay.derived else None
        inputs = self.source.input_names() if self.source is not None else ()
        logs = sps.sampling_coordinates() if hasattr(sps, "sampling_coordinates") else {}
        self.shared, self.maps = [], []                              # (name, component, searched evenly in its logarithm)
        for name in lay.free_names:
            spec = lay.spec(name)
            if name == self.amp or name in inputs:
                continue
            if spec.prior is None:
                raise ValueError(f"emulator_starts: {name!r} is free without a prior, so there is no range to search")
            (self.maps if spec.spatial else self.shared).extend(
                (name, c, logs.get(name) == "log") for c in range(spec.n))
        for name in lay.spatial_names:
            v = lay.spec(name).init.reshape(-1, lay.spec(name).n)
            if not lay.is_free(name) and name not in lay.derived_names and np.any(v != v[0]):
                raise NotImplementedError(f"emulator_starts: the fixed map {name!r} varies between pixels, so one table "
                                          "cannot serve them all")
        self.amp_ref = self._middle(self.amp)
        self.src_ref = self._middle(self.source.luminosity) if self.source is not None else 0.0

    def _middle(self, name):
        """A value inside the prior at which a brightness is evaluated (any would do: fluxes scale exactly)."""
        spec = self.layout.spec(name)
        if not spec.free:
            return float(np.ravel(spec.init)[0])
        return float(np.median(spec.prior.unit_transform(np.full(spec.shape, 0.5))))

    def values(self, dims, u):
        """Physical values ``(n, d)`` of unit-cube points ``u``."""
        out = np.empty(u.shape)
        for j, (name, c, log) in enumerate(dims):
            spec = self.layout.spec(name)
            lo, hi = (b.reshape(-1, spec.n)[:, c] for b in self.layout.field_bounds(name))
            lo, hi = lo.min(), hi.max()
            varies = any(np.ndim(spec.prior.params.get(k, 0.0)) >= 2 for k in getattr(spec.prior, "prior_params", ()))
            if log and lo > 0 and np.isfinite(hi):
                out[:, j] = lo * (hi / lo) ** u[:, j]
            elif not varies:
                out[:, j] = np.asarray(spec.prior.unit_transform(np.repeat(u[:, j:j + 1], spec.n, axis=1)), float)[:, c]
            elif np.isfinite(hi - lo):                               # a prior that varies between pixels: its full range
                out[:, j] = lo + (hi - lo) * u[:, j]
            else:
                raise NotImplementedError(f"emulator_starts: {name!r} has an unbounded prior that varies between pixels")
        return out

    def params(self, shared, rows, amp, src):
        """The spectral model's parameters for ``rows`` ``(m, d)`` at one set of galaxy-wide values."""
        lay, dtype, m = self.layout, _float_dtype(), rows.shape[0]
        col = {(n, c): j for j, (n, c, _) in enumerate(self.maps)}
        sh = {(n, c): j for j, (n, c, _) in enumerate(self.shared)}
        out = {}
        for name in lay.names:
            spec = lay.spec(name)
            if name == self.amp:
                out[name] = jnp.full(m, amp, dtype)
            elif self.source is not None and name == self.source.field:
                out[name] = jnp.full(m, src, dtype)
            elif (name, 0) in col:
                out[name] = jnp.stack([rows[:, col[name, c]] for c in range(spec.n)], axis=1).reshape(-1)
            elif (name, 0) in sh:
                out[name] = jnp.stack([shared[sh[name, c]] for c in range(spec.n)])
            elif spec.spatial:
                v = jnp.asarray(spec.init.reshape(-1, spec.n)[0], dtype)
                out[name] = jnp.broadcast_to(v, (m, spec.n)).reshape(-1)
            else:
                out[name] = jnp.asarray(spec.init.reshape(-1), dtype)
        return out


def _flux_functions(model, sps, roles, chunk):
    """``host(shared, rows)`` and ``source(shared, rows)``: band fluxes ``(m, n_band)`` at the reference brightnesses."""
    from ..models.jax_scene_model import _spectral_model_fluxes
    proj = model._combined_filter_matrix
    amp_off = roles.amp_ref - _OFF if roles.amp_scale == "log10" else 0.0

    def evaluate(shared, rows, amp, src):
        m = rows.shape[0]
        f = lambda r: _spectral_model_fluxes(roles.params(shared, r, amp, src), sps, proj, r.shape[0])
        if m <= chunk:
            return f(rows)
        return jax.lax.map(f, rows.reshape(m // chunk, chunk, -1)).reshape(m, -1)       # sizes are powers of two

    host = lambda s, r: evaluate(s, r, roles.amp_ref, roles.src_ref - _OFF)
    source = lambda s, r: evaluate(s, r, amp_off, roles.src_ref)

    # brightnesses are solved as exact factors: refuse a model in which they are not
    mid = jnp.asarray(roles.values(roles.shared, np.full((1, len(roles.shared)), 0.5))[0], _float_dtype())
    row = jnp.asarray(roles.values(roles.maps, np.full((1, len(roles.maps)), 0.5)), _float_dtype())
    up = roles.amp_ref + 1.0 if roles.amp_scale == "log10" else 10.0 * roles.amp_ref
    pairs = [(roles.amp, host(mid, row), evaluate(mid, row, up, roles.src_ref - _OFF))]
    if roles.source is not None:
        pairs.append((roles.source.luminosity, source(mid, row), evaluate(mid, row, amp_off, roles.src_ref + 1.0)))
    for name, f1, f10 in pairs:
        f1, f10 = np.asarray(f1, float), np.asarray(f10, float)
        if not np.all(np.isfinite(f1)) or f1.max() <= 0:
            raise ValueError(f"emulator_starts: the light of {name!r} is not finite and positive at the prior's middle")
        if np.any(np.abs(f10 - 10 * f1) > 1e-2 * 10 * f1.max()):
            raise NotImplementedError(f"emulator_starts: the photometry is not proportional to {name!r}, so its "
                                      "brightness cannot be solved directly")
    return host, source


# ---------------------------------------------------------------------------
# 1. colours on the model grid
# ---------------------------------------------------------------------------

def pixel_colours(model, observations, sps=None):
    """Every band's flux on the model grid relative to the sharpest image, without PSF-matched images.

    With ``T`` the template (the sharpest image, per model pixel) and ``A_b`` band ``b``'s PSF and pixel integration, the
    data near pixel ``i`` are fitted as ``r_ib x (A_b T)``, each datum weighted by its inverse variance and by how much
    of pixel ``i``'s light it receives. So ``r_ib T_i`` estimates pixel ``i``'s flux. Masked data have no weight.

    Returns a dict: ``template`` ``(n_pix,)`` [maggies per model pixel], ``ratio`` and ``weight`` (inverse variance)
    ``(n_pix, n_band)``, ``source(w)`` (the ratios of an image ``w`` of unit total flux) and ``band``, the template's."""
    from ..models.jax_scene_model import _project_image
    sps = model.components if sps is None else sps
    observations = image_observations(observations, model.pixel_grid)
    model.prepare_obs(observations, sps)
    shape, dtype = model.layout.grid_shape, _float_dtype()

    def operator(od):
        forward = lambda im: _project_image(im, od)
        _, vjp = jax.vjp(forward, jnp.zeros(shape, dtype))
        return (lambda im: np.asarray(forward(jnp.asarray(im, dtype)), float),
                lambda y: np.asarray(vjp(jnp.asarray(y, dtype))[0], float))

    centre = np.zeros(shape)
    centre[shape[0] // 2, shape[1] // 2] = 1.0
    bands = []
    for obs, od in zip(observations, model._obs_data_cache):
        A, At = operator(od)
        good = np.asarray(obs.good, bool) & np.isfinite(obs.flux) & np.isfinite(obs.uncertainty) & (obs.uncertainty > 0)
        y = np.where(good, obs.flux, 0.0)
        sigma = np.where(good, obs.uncertainty, 0.0)
        inv = np.where(good, 1.0 / np.where(good, sigma, 1.0), 0.0)
        a = A(centre)
        kappa = float(np.sum(a ** 2) / np.sum(a))                    # 1 / the data pixels one model pixel's light covers
        area = (obs.pixel_scale / obs.model_pixel_scale) ** 2        # model pixels per data pixel
        # signal to noise squared per resolution element [model pixels]: sharp and deep
        bands.append(dict(A=A, At=At, good=good, y=y, sigma=sigma, inv=inv, kappa=kappa, area=area,
                          sharp=float(np.sum(np.maximum(y * inv, 0.0) ** 2)) * kappa / area))
    k = int(np.argmax([b["sharp"] for b in bands]))
    if not bands[k]["sharp"] > 0:
        raise ValueError("pixel_colours: no band has positive flux in its unmasked pixels")
    b = bands[k]
    unit = np.max(np.abs(b["y"]))                                    # float32-safe magnitudes
    cover = b["At"](b["good"].astype(float))
    seen = cover > 1e-6 * cover.max()                                # below: rounding of the float32 transform
    mean = np.where(seen, b["At"](b["y"] / unit) / np.where(seen, cover, 1.0), 0.0)
    var = (b["sigma"] / unit) ** 2
    noise = np.sqrt(np.maximum(b["kappa"] * b["At"](var), 0.0)) / np.where(seen, cover, 1.0)
    T = np.where(seen, np.maximum(mean, noise), np.nan) * unit / b["area"]       # never below its own noise, so positive
    T = np.where(np.isfinite(T) & (T > 0), T, np.nanmin(np.where(T > 0, T, np.nan)))

    ratio, weight, solve = [], [], []
    for b in bands:
        m = b["A"](T) * b["inv"]                                     # the template's signal to noise in this band
        den = b["At"](m ** 2)
        use = den > 1e-6 * max(den.max(), 1e-300)
        fit = lambda z, b=b, m=m, den=den, use=use: np.where(use, b["At"](z * m) / np.where(use, den, 1.0), 0.0).ravel()
        ratio.append(fit(b["y"] * b["inv"]))
        weight.append(np.where(use, den / b["kappa"], 0.0).ravel())
        solve.append(lambda w, b=b, fit=fit: fit(b["A"](w * T.mean()) * b["inv"]) / T.mean())
    return {"template": T.ravel(), "ratio": np.stack(ratio, 1), "weight": np.stack(weight, 1), "band": k,
            "source": lambda w: np.stack([s(w) for s in solve], 1)}


def _source_position(roles, T, params):
    """The source's centre (model pixels): the template's peak inside the centre's prior, by a 3 x 3 centroid."""
    lay = roles.layout
    ny, nx = lay.grid_shape
    names = roles.source.center
    if not any(lay.is_free(n) for n in names):
        return
    iy, ix = np.mgrid[:ny, :nx]
    inside = np.ones((ny, nx), bool)
    for n, i in zip(names, (iy, ix)):
        lo, hi = ((float(b[0]) for b in lay.field_bounds(n)) if lay.is_free(n) else (float(params[n][0]) - 0.5,
                                                                                     float(params[n][0]) + 0.5))
        inside &= (i >= lo - 0.5) & (i <= hi + 0.5)
    if not inside.any():
        raise ValueError(f"emulator_starts: the prior of {names} holds no model pixel")
    img = T.reshape(ny, nx)
    py, px = np.unravel_index(np.argmax(np.where(inside, img, -np.inf)), (ny, nx))
    box = np.s_[max(py - 1, 0):py + 2, max(px - 1, 0):px + 2]
    w = img[box] - img[box].min()
    for n, i, p in zip(names, (iy, ix), (py, px)):
        if lay.is_free(n):
            lo, hi = (float(b[0]) for b in lay.field_bounds(n))
            params[n] = np.array([np.clip(np.sum(w * i[box]) / w.sum() if w.sum() > 0 else p, lo, hi)])


# ---------------------------------------------------------------------------
# 2-3. the look-up
# ---------------------------------------------------------------------------

def _lookup(host, source, ratio, weight, pattern, src_box, unit, n_alt, chunk):
    """``one(shared, sightline, rows, mask)`` -> ``(chi2, L, row of each pixel, its brightness x)`` and
    ``uniform(shared, sightline, rows, L)`` -> chi^2 of each row when every pixel takes it.

    In units of the template, pixel ``i`` is ``x_i h(row) + L a G_i``: host colours ``h`` (mean 1), the source's colours
    ``a`` (mean 1) and its pattern ``G``. ``x`` (>= 0) has a closed form per row. ``L`` alternates with the rows from two
    starts, no source and as much as the brightest source pixel allows; the lower chi^2 wins."""
    r, q = ratio, weight
    P = r.shape[0]

    def colours(shared, rows):
        H = host(shared, rows)
        s = jnp.mean(H, axis=1)
        return H / jnp.where(s > 0, s, 1.0)[:, None], s

    def gains(D, H):
        num = jnp.matmul(q * D, H.T, precision=_HIGHEST)             # (n_pix, n_row)
        den = jnp.matmul(q, (H ** 2).T, precision=_HIGHEST)
        ok = den > 0
        x = jnp.where(ok, jnp.maximum(num, 0.0) / jnp.where(ok, den, 1.0), 0.0)
        return x * jnp.maximum(num, 0.0), x                          # chi^2 = sum(q D^2) - gain

    def by_chunk(f, H, mask):
        m = H.shape[0]
        n = max(m // chunk, 1)
        return jax.lax.map(f, (H.reshape(n, m // n, -1), mask.reshape(n, m // n)))

    def pick(D, H, mask):
        def best(a):
            g, x = gains(D, a[0])
            g = jnp.where(a[1][None], g, -1.0)
            j = jnp.argmax(g, axis=1)
            i = jnp.arange(P)
            return g[i, j], j, x[i, j]
        g, j, x = by_chunk(best, H, mask)                            # (n_chunk, n_pix)
        c, i = jnp.argmax(g, axis=0), jnp.arange(P)
        return jnp.sum(q * D ** 2) - jnp.sum(g[c, i]), c * (H.shape[0] // g.shape[0]) + j[c, i], x[c, i]

    def source_colours(shared, sight):
        a = source(shared, sight[None])[0]
        s = jnp.mean(a)
        return a / jnp.where(s > 0, s, 1.0), s

    def one(shared, sight, rows, mask):
        H, _ = colours(shared, rows)
        if source is None:
            chi2, j, x = pick(r, H, mask)
            return chi2, jnp.zeros(()), j, x
        a, s = source_colours(shared, sight)
        L_lo, L_hi = s / unit * 10.0 ** src_box                      # the prior's range, in units of the template's mean
        aG = a[None] * pattern
        c = jnp.argmax(jnp.sum(pattern, axis=1))
        fits = (aG[c] > 0) & (q[c] > 0)
        L_max = jnp.min(jnp.where(fits, jnp.maximum(r[c], 0.0) / jnp.where(fits, aG[c], 1.0), jnp.inf))

        def descend(L0):
            def step(L, _):
                _, j, x = pick(r - L * aG, H, mask)
                h, on = H[j], x > 0
                hh = jnp.sum(q * h * h, 1)
                proj = lambda v: jnp.where(on & (hh > 0), jnp.sum(q * h * v, 1) / jnp.where(hh > 0, hh, 1.0), 0.0)[:, None] * h
                g = aG - proj(aG)                                    # what the pixels' own brightness cannot absorb
                den = jnp.sum(q * g * g)
                new = jnp.sum(q * g * (r - proj(r))) / jnp.where(den > 0, den, 1.0)
                return jnp.where(den > 0, jnp.clip(new, L_lo, L_hi), L), None
            L, _ = jax.lax.scan(step, jnp.clip(L0, L_lo, L_hi), None, length=n_alt)
            return (*pick(r - L * aG, H, mask), L)
        lo, hi = descend(jnp.zeros(())), descend(jnp.where(jnp.isfinite(L_max), L_max, 0.0))
        chi2, j, x, L = (jnp.where(lo[0] <= hi[0], p, s) for p, s in zip(lo, hi))
        return chi2, L, j, x

    def uniform(shared, sight, rows, L):
        H, _ = colours(shared, rows)
        D = r if source is None else r - L * source_colours(shared, sight)[0][None] * pattern
        g = by_chunk(lambda a: jnp.sum(gains(D, a[0])[0], axis=0), H, jnp.ones(H.shape[0], bool))
        return jnp.sum(q * D ** 2) - g.reshape(-1)

    return one, uniform, colours, (None if source is None else source_colours)


# ---------------------------------------------------------------------------
# 4. the search
# ---------------------------------------------------------------------------

def _spread(n, d, seed):
    """``n`` (a power of two) evenly spread points of the unit cube (scrambled Sobol), off its faces."""
    if d == 0:
        return np.zeros((1, 0))
    from scipy.stats import qmc
    return np.clip(qmc.Sobol(d, seed=seed).random(n), 0.5 / n, 1 - 0.5 / n)


def _around(centres, half_width, n, seed):
    """``n`` points: the centres, then points spread within ``half_width`` of them (reflected at the cube's faces)."""
    d = centres.shape[1]
    if d == 0 or n <= len(centres):
        return centres[:n]
    k = n - len(centres)
    u = _spread(1 << int(np.ceil(np.log2(max(k, 2)))), d, seed)[:k]
    x = np.abs(centres[np.arange(k) % len(centres)] + half_width * (2 * u - 1))
    return np.concatenate([centres, np.clip(1 - np.abs(1 - x), 1e-6, 1 - 1e-6)])


def _local_optima(u, score, n):
    """Up to ``n`` points, best first, that beat their ``2 d`` nearest neighbours (one on either side per dimension)."""
    if u.shape[1] == 0 or len(u) == 1:
        return np.array([int(np.argmin(score))])
    from scipy.spatial import cKDTree
    tree, order, out = cKDTree(u), np.argsort(score, kind="stable"), []
    k = min(2 * u.shape[1] + 1, len(u))
    for start in range(0, len(order), 4096):
        i = order[start:start + 4096]
        near = tree.query(u[i], k=k)[1]
        out.extend(i[np.isfinite(score[i]) & (score[i] <= score[near].min(axis=1))].tolist())
        if len(out) >= n:
            break
    return np.array(out[:n])


@dataclass
class _Solution:
    chi2: float
    cand: np.ndarray                 # unit-cube position: the galaxy-wide values, then the source's sightline
    rows: np.ndarray                 # (m, d) unit-cube table rows it uses
    pick: np.ndarray                 # each pixel's row
    x: np.ndarray                    # each pixel's brightness, in units of the template and mean host colour
    L: float
    width_c: float = 0.0
    width_r: float = 0.0
    history: list = field(default_factory=list)


def _sightline_dims(roles, source, rng):
    """Columns of the table the source's own light depends on (e.g. dust in front of it): it sees one value of each."""
    if source is None or not roles.maps:
        return []
    d, dtype = len(roles.maps), _float_dtype()
    shared = jnp.asarray(roles.values(roles.shared, np.full((1, len(roles.shared)), 0.5))[0], dtype)
    base = np.repeat(rng.uniform(0.1, 0.9, (1, d)), 8, axis=0)
    f = jax.jit(source)
    out = []
    for j in range(d):
        u = base.copy()
        u[:, j] = np.linspace(0.05, 0.95, 8)
        F = np.asarray(f(shared, jnp.asarray(roles.values(roles.maps, u), dtype)), float)
        if np.any(np.ptp(F, axis=0) > 1e-5 * np.max(F)):             # the emulator's dependence_tol
            out.append(j)
    return out


def _search(roles, host, source, colours, pattern, settings, say):
    s, dtype = settings, _float_dtype()
    P, B = colours["ratio"].shape
    rng = np.random.default_rng(s.seed)
    sight = _sightline_dims(roles, source, rng)
    dS, dP = len(roles.shared), len(roles.maps)
    dC = dS + len(sight)
    p_c = int(round(s.log2_combinations * dC / max(dC + dP, 1)))
    K, M = 2 ** p_c if dC else 1, 2 ** (s.log2_combinations - p_c) if dP else 1
    unit = float(np.mean(colours["template"]))
    box = np.zeros(2)
    if source is not None:
        lum = roles.source.luminosity
        free = roles.layout.is_free(lum)
        box = (np.array([float(b[0]) for b in roles.layout.field_bounds(lum)]) if free
               else np.full(2, roles.src_ref)) - roles.src_ref
        box = np.clip(box, -_OFF, _OFF)                              # an unbounded prior: any brightness float32 can hold
    chunk = max(1, min(s.max_pixels, 2 ** int(np.log2(max(s.max_elements // P, 1)))))
    one, uniform, host_colours, src_colours = _lookup(
        host, source, jnp.asarray(colours["ratio"], dtype), jnp.asarray(colours["weight"], dtype),
        None if pattern is None else jnp.asarray(pattern * unit, dtype), jnp.asarray(box, dtype), unit,
        int(s.n_alternate), chunk)
    batch = max(1, min(K, s.max_pixels // min(M, chunk), s.max_elements // (P * max(min(M, chunk), B))))
    solve = jax.jit(one)
    score = jax.jit(jax.vmap(lambda a, b, r, m: one(a, b, r, m)[0], in_axes=(0, 0, None, None)))
    uniform = jax.jit(uniform)

    def physical(cand):
        """(shared values, the source's sightline row) of candidates ``(n, dC)``; other columns at the prior's middle."""
        row = np.full((len(cand), dP), 0.5)
        row[:, sight] = cand[:, dS:]
        return (jnp.asarray(roles.values(roles.shared, cand[:, :dS]), dtype),
                jnp.asarray(roles.values(roles.maps, row), dtype))

    def scores(cand, rows, mask):
        n = len(cand)
        c = cand[np.arange(int(np.ceil(n / batch)) * batch) % n]     # full batches: compiled once
        S, Z = physical(c)
        out = [np.asarray(score(S[i:i + batch], Z[i:i + batch], rows, mask), float) for i in range(0, len(c), batch)]
        return np.nan_to_num(np.concatenate(out)[:n], nan=np.inf)

    def solution(cand, rows_u, rows, mask):
        S, Z = physical(cand[None])
        chi2, L, j, x = (np.asarray(v, float) for v in solve(S[0], Z[0], rows, mask))
        return _Solution(float(chi2), cand, rows_u, j.astype(int), x, float(L))

    say(f"[init] {P} pixels x {B} bands; {K} candidates over {[d[0] for d in roles.shared] or 'no galaxy-wide values'}"
        + (f" and the source's own {[roles.maps[j][0] for j in sight]}" if sight else "")
        + f"; {M} table rows over {[d[0] for d in roles.maps] or 'no maps'}")

    # the whole prior: candidates that are local optima, then populations that are, each owning the rows nearest to it
    cand = _spread(K, dC, s.seed)
    rows_u = _spread(M, dP, s.seed + 1)
    rows, every = jnp.asarray(roles.values(roles.maps, rows_u), dtype), jnp.ones(len(rows_u), bool)
    total = scores(cand, rows, every)
    if not np.isfinite(total).any():
        raise ValueError("emulator_starts: no candidate gave a finite score")
    found = []
    for i in _local_optima(cand, total, s.n_starts):
        whole = solution(cand[i], rows_u, rows, every)
        S, Z = physical(cand[i][None])
        U = np.nan_to_num(np.asarray(uniform(S[0], Z[0], rows, jnp.asarray(whole.L, dtype)), float), nan=np.inf)
        seeds = _local_optima(rows_u, U, s.n_starts)
        if len(seeds) == 1:
            found.append(whole)
            continue
        from scipy.spatial import cKDTree
        owner = cKDTree(rows_u[seeds]).query(rows_u)[1]
        found.extend(solution(cand[i], rows_u, rows, jnp.asarray(owner == k)) for k in range(len(seeds)))
    found = sorted(found, key=lambda f: f.chi2)[:s.n_starts]

    # finer, around each solution separately, so that none is lost to a better one
    K1 = max(2 ** int(np.log2(max(K // len(found), 1))), 1)
    for f in found:
        f.width_c = K ** (-1.0 / dC) if dC else 0.0
        f.width_r = M ** (-1.0 / dP) if dP else 0.0
        f.history.append(f.chi2)
    for z in range(int(s.n_zoom) if dC + dP else 0):
        for n, f in enumerate(found):
            seed = s.seed + 1000 * (z + 1) + 10 * n
            idx, count = np.unique(f.pick, return_counts=True)
            used = f.rows[idx[np.argsort(-count, kind="stable")][:max(M // 2, 1)]]
            r_u = _around(used, f.width_r, M, seed)
            r = jnp.asarray(roles.values(roles.maps, r_u), dtype)
            c = _around(f.cand[None], f.width_c, K1, seed + 1) if dC else f.cand[None]
            g = solution(c[int(np.argmin(scores(c, r, every)))] if len(c) > 1 else c[0], r_u, r, every)
            if g.chi2 < f.chi2:
                f.chi2, f.cand, f.rows, f.pick, f.x, f.L = g.chi2, g.cand, g.rows, g.pick, g.x, g.L
            f.history.append(f.chi2)
            f.width_c *= 2 * K1 ** (-1.0 / dC) if dC and K1 > 1 else 1.0
            f.width_r *= 2 * (M / len(used)) ** (-1.0 / dP) if dP else 1.0
    found.sort(key=lambda f: f.chi2)
    return found, physical, host_colours, src_colours, sight, unit


def _theta(roles, f, base, T, weight, w, physical, host_colours, src_colours, sight, unit):
    """The scene's ``theta`` of one solution, inside the priors."""
    from ..fitting.integrated import nudge_inside
    lay, dtype = roles.layout, _float_dtype()
    params = {k: np.array(v, float, copy=True) for k, v in base.items()}
    S, Z = physical(f.cand[None])
    for j, (name, c, _) in enumerate(roles.shared):
        params[name].reshape(-1)[c] = float(S[0, j])
    used, inv = np.unique(f.pick, return_inverse=True)
    rows = roles.values(roles.maps, f.rows[used])
    # powers of two for the evaluation, as in the search
    pad = np.resize(np.arange(len(used)), 1 << int(np.ceil(np.log2(len(used)))))
    H, scale = (np.asarray(v, float)[:len(used)] for v in host_colours(S[0], jnp.asarray(rows[pad], dtype)))
    # not below its own uncertainty (at the prior's floor a log brightness has no gradient); pixels without data: typical
    info = np.sum(weight * H[inv] ** 2, axis=1)
    x = np.where(info > 0, np.maximum(f.x, 1.0 / np.sqrt(np.where(info > 0, info, 1.0))), np.nan)
    x = np.where(np.isfinite(x), x, np.nanmedian(x))
    bright = x * T / scale[inv]                                      # brightness relative to the reference
    value = (roles.amp_ref + np.log10(np.maximum(bright, 10.0 ** -_OFF)) if roles.amp_scale == "log10"
             else roles.amp_ref * bright)
    params[roles.amp] = value.reshape(lay.field_shape(roles.amp))
    for j, (name, c, _) in enumerate(roles.maps):
        v = rows[inv, j]
        if j in sight:                                               # the source's light passes these pixels
            v = np.where(w.ravel() > 0, float(Z[0, j]), v)
        params[name].reshape(lay.n_pix, -1)[:, c] = v
    if roles.source is not None and lay.is_free(roles.source.luminosity):
        level = float(src_colours(S[0], Z[0])[1])                    # mean band flux at the reference luminosity
        params[roles.source.luminosity] = np.array(
            [roles.src_ref + np.log10(max(f.L * unit / level, 10.0 ** -_OFF))])
    lo, hi = lay.bounds()
    return nudge_inside(np.clip(lay.pack(params), lo, hi), lo, hi)[0]


# ---------------------------------------------------------------------------
# the result
# ---------------------------------------------------------------------------

@dataclass
class Starts:
    """``thetas`` ``(n, ndim)``: distinct solutions after the clean-up, by log posterior, best first. ``lookup_thetas``:
    the solutions before it. ``chi2`` and ``lookup_chi2``: per solution and band, on the real images, unmasked pixels
    only. ``n_data``: those pixels per band. ``search``: each look-up solution's score after every finer search."""
    model: object
    thetas: np.ndarray
    log_posterior: np.ndarray
    chi2: np.ndarray
    lookup_thetas: np.ndarray
    lookup_chi2: np.ndarray
    n_data: np.ndarray
    band_names: list
    search: list
    seconds: dict
    settings: dict
    messages: list

    def init_values(self):
        """The starts as ``initialize_model(method="custom", init_values=...)`` takes them, best first."""
        lay = self.model.layout
        out = []
        for th in self.thetas:
            p = lay.unpack(th, xp=np)
            out.append({n: p[n] for n in lay.free_names})
        return out

    def report(self):
        n = int(self.n_data.sum())
        lay = self.model.layout
        shared = [k for k in lay.free_names if not lay.spec(k).spatial]
        print(f"[init] {len(self.lookup_thetas)} look-up solutions, chi^2 on the images "
              f"{np.round(self.lookup_chi2.sum(1)).astype(int).tolist()} for {n} data; "
              f"{len(self.thetas)} distinct after the clean-up:")
        for k, th in enumerate(self.thetas):
            p = lay.unpack(th, xp=np)
            print(f"   {k}: chi^2 {self.chi2[k].sum():.0f}, log posterior {self.log_posterior[k]:.1f}"
                  + "".join(f", {s} {np.array2string(p[s].ravel(), precision=3)}" for s in shared))
            print(f"      {self.messages[k]}")
        last = [100 * (1 - h[-1] / h[-2]) for h in self.search if len(h) > 1 and h[-2] > 0]
        if last:
            print(f"   the last finer search lowered the scores by up to {max(last):.1f}% (large: raise n_zoom or "
                  "log2_combinations)")
        print("   " + ", ".join(f"{k} {v:.1f} s" for k, v in self.seconds.items()))
        print("   Starting points only: neither their number nor their log posteriors are weights.")

    def plot(self, path=None):
        """One row per solution: every free map, and chi^2 per datum in each band before and after the clean-up."""
        import matplotlib.pyplot as plt
        lay = self.model.layout
        maps = [(k, c) for k in lay.free_names if lay.spec(k).spatial for c in range(lay.spec(k).n)]
        fields = [lay.unpack(t, xp=np) for t in self.thetas]
        image = lambda p, k, c: p[k].reshape(*lay.grid_shape, -1)[..., c]
        fig, ax = plt.subplots(len(fields), len(maps) + 1, squeeze=False,
                               figsize=(2.9 * (len(maps) + 1), 2.6 * len(fields)), layout="constrained")
        for j, (k, c) in enumerate(maps):
            stack = np.stack([image(p, k, c) for p in fields])
            for i in range(len(fields)):
                m = ax[i, j].imshow(stack[i], origin="lower", vmin=stack.min(), vmax=stack.max())
                ax[i, j].set(xticks=[], yticks=[])
            ax[0, j].set_title(k if lay.spec(k).n == 1 else f"{k}[{c}]")
            fig.colorbar(m, ax=ax[:, j], shrink=0.8, label=lay.spec(k).units or None)
        x = np.arange(len(self.band_names))
        n = np.maximum(self.n_data, 1)
        for i in range(len(fields)):
            a = ax[i, -1]
            a.plot(x, self.lookup_chi2.min(0) / n, "o", mfc="none", color="0.5", label="best look-up")
            a.plot(x, self.chi2[i] / n, "o", color="C0", label="after clean-up")
            a.axhline(1, color="0.7", lw=0.8)
            a.set(yscale="log", ylabel=r"$\chi^2$ / datum", xticks=x)
            a.set_xticklabels(self.band_names if i == len(fields) - 1 else [], rotation=90, fontsize=7)
            ax[i, 0].set_ylabel(f"solution {i}")
        ax[0, -1].legend(fontsize=7)
        if path is not None:
            fig.savefig(path, dpi=150)
        return fig


def _chi2(model, observations, sps, theta):
    images, _ = model.predict(theta, observations, sps=sps)
    return np.array([np.sum(((np.asarray(p, float) - o.flux)[o.good] / o.uncertainty[o.good]) ** 2)
                     for p, o in zip(images, observations)])


def emulator_starts(model, observations, sps=None, settings=None, optimize=None, verbose=True):
    """Starting points of the scene fit from a table of model colours (module docstring). Returns :class:`Starts`.

    ``settings``: :class:`InitSettings`. ``optimize``: options for the clean-up, passed to
    :func:`~spased.fitting.jax_sampling.run_multistart_optimize` (e.g. ``{"maxiter": 500}``), or ``False`` to return the
    look-up solutions as they are. The model's own parameter values are left unchanged."""
    from ..fitting.jax_sampling import run_multistart_optimize
    from ..fitting.integrated import nudge_inside
    s = settings if settings is not None else InitSettings()
    if s.n_starts < 1 or s.log2_combinations < 1 or s.n_zoom < 0 or s.n_alternate < 1:
        raise ValueError("InitSettings: n_starts, log2_combinations and n_alternate >= 1, n_zoom >= 0")
    if s.max_pixels < 1 or s.max_pixels & (s.max_pixels - 1):
        raise ValueError("InitSettings: max_pixels must be a power of two")
    say = print if verbose else (lambda *_: None)
    sps = model.components if sps is None else sps
    observations = image_observations(observations, model.pixel_grid)
    original = np.asarray(model.theta, float).copy()
    seconds, t = {}, time.time()

    def lap(name):
        nonlocal t
        seconds[name], t = time.time() - t, time.time()

    try:
        model.prepare_obs(observations, sps)
        if getattr(model, "emulator", None) is None:
            say("[init] the model has no photometry emulator: the table uses the full spectral model")
        roles = _Roles(model, sps)
        host, source = _flux_functions(model, sps, roles, s.max_pixels)
        colours = pixel_colours(model, observations, sps)
        base = roles.layout.initial_params()
        w = pattern = None
        if roles.source is not None:
            _source_position(roles, colours["template"], base)
            w = np.asarray(roles.source.fractions(base, roles.layout.grid_shape, np), float)
            pattern = colours["source"](w)
        else:
            source = None
        lap("colours")
        found, *tools = _search(roles, host, source, colours, pattern, s, say)
        lookup = np.stack([_theta(roles, f, base, colours["template"], colours["weight"], w, *tools) for f in found])
        lap("table and look-up")
        lookup_chi2 = np.stack([_chi2(model, observations, sps, th) for th in lookup])
        lap("images")
        lo, hi = roles.layout.bounds()
        if optimize is False:
            order = np.argsort(lookup_chi2.sum(1), kind="stable")
            thetas, lnp = lookup[order], np.full(len(order), np.nan)
            messages = ["no clean-up"] * len(order)
        else:
            model.set_parameters(lookup[int(np.argmin(lookup_chi2.sum(1)))])        # defines the grouping's annuli
            first = [roles.amp] + ([roles.source.luminosity] if roles.source is not None else [])
            # merge_connected off: two solutions joined by a shallow path are still two starts
            opts = {"merge_connected": False, "verbose": int(bool(verbose)), **(optimize or {})}
            out = run_multistart_optimize(observations, model, sps, spatial_priors=model.spatial_priors,
                                          starts=[(f"look-up {k}", th) for k, th in enumerate(lookup)],
                                          stage1_free=tuple(first), set_best=False, **opts)
            thetas = np.stack([nudge_inside(np.clip(e["theta_map"], lo, hi), lo, hi)[0] for e in out["distinct"]])
            lnp = np.array([e["log_posterior"] for e in out["distinct"]])
            messages = [f"{e['n_starts']} look-up solution(s) ended here; {e['message']}" for e in out["distinct"]]
        lap("clean-up")
        chi2 = np.stack([_chi2(model, observations, sps, th) for th in thetas])
    finally:
        model.set_parameters(original)
    res = Starts(model, thetas, lnp, chi2, lookup, lookup_chi2, np.array([o.ndof for o in observations]),
                 [getattr(o, "filter_name", f"band {k}") for k, o in enumerate(observations)],
                 [f.history for f in found], seconds, asdict(s), messages)
    if verbose:
        res.report()
    return res
