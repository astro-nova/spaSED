"""
prior_draws.py -- exact independent draws of a scene model's joint prior.

When every free parameter has a Uniform/TopHat, ClippedNormal or ClippedStudentT
prior and the spatial priors are :class:`~spased.priors.ContinuityPrior` and/or
:class:`~spased.priors.RadialDecayPrior` on different parameters, the joint
prior factorizes into independent shared parameters, continuity maps and
radial maps whose pixels are independent truncated normals given the centre.
Continuity maps with a uniform prior are drawn by exact rejection sampling in
the 2D DCT basis (precision ``1 / pixel_sigma^2``), those with a clipped Gaussian
or Student t prior by coupling from the past (:class:`_CoupledMap`). These draws
are the replica-exchange reference ``q`` (the hot end of the ladder).

- :func:`draw_exact_prior`: ``(theta, acceptance)`` for ``n`` draws.
- :func:`_exact_prior_plan`: the plan, or ``(None, reason)`` when exact
  draws do not apply.
- :func:`_as_prior_set`: normalizes ``spatial_priors`` arguments (lists,
  single priors, sets built before a module reload).
"""

import functools

import numpy as np

from ..priors import SpatialPriorSet, ContinuityPrior

__all__ = ["draw_exact_prior"]


def _is_a(obj, cls):
    """``isinstance`` by class name along the MRO.

    Robust to module reloads (e.g. notebook autoreload), after which objects
    built earlier are instances of a previous copy of the class.
    """
    return isinstance(obj, cls) or any(
        c.__name__ == cls.__name__ and c.__module__ == cls.__module__
        for c in type(obj).__mro__)


def _as_prior_set(spatial_priors):
    """A :class:`SpatialPriorSet` (or None), unwrapping a reloaded-class set."""
    if spatial_priors is None or isinstance(spatial_priors, SpatialPriorSet):
        return spatial_priors
    if _is_a(spatial_priors, SpatialPriorSet):
        return SpatialPriorSet(list(spatial_priors.priors))
    return SpatialPriorSet(spatial_priors)


def _continuity_precision(spatial_priors, model):
    """``{name: precision per component}`` of the continuity priors on the
    free spatial maps (:meth:`ContinuityPrior.precision`, ``1 / sigma^2``)."""
    out = {}
    if spatial_priors is None:
        return out
    layout = model.layout
    for p in spatial_priors.priors:
        if _is_a(p, ContinuityPrior):
            for name in p.parameter_names():
                if name in model.theta_index and name in layout.spatial_names:
                    out[name] = out.get(name, 0.0) + p.precision(name, layout)
    return out


def _sample_box_gmrf(n, n_y, n_x, a, b, alpha, rng, max_tries=None):
    """Exact, independent draws of one map from
    ``p(x) ∝ exp(-alpha/2 x^T L x) 1{a <= x_i <= b}``.

    ``L`` is the 4-neighbour grid Laplacian with each edge once (the
    :class:`ContinuityPrior` convention) and ``alpha = 1 / pixel_sigma^2``. Write
    ``x = m 1 + r`` with ``mean(r) = 0``: ``L 1 = 0``, so the energy depends
    on ``r`` only, and ``r`` restricted to the zero-mean subspace is a proper
    Gaussian, diagonal in the orthonormal 2D DCT (eigenvalues
    ``4 sin^2(pi k_y / 2 n_y) + 4 sin^2(pi k_x / 2 n_x)``). Proposing
    ``m ~ U(a, b)`` independently gives a density proportional to the target
    on the slab ``a <= mean(x) <= b``, which contains the box, so accepting
    the maps inside the box is exact rejection sampling. With ``m``
    integrated out: accept ``r`` with probability
    ``max(0, (b - a) - (max r - min r)) / (b - a)``, then draw ``m``
    uniformly on ``[a - min r, b - max r]``. Drawing a feasible ``m`` for
    every ``r`` without that acceptance step would be wrong.

    Returns ``(x, acceptance)`` with ``x`` of shape ``(n, n_y, n_x)``.
    """
    from scipy.fft import idctn
    width = float(b) - float(a)
    if alpha <= 0:
        return rng.uniform(a, b, size=(n, n_y, n_x)), 1.0
    ky = np.arange(n_y)[:, None]
    kx = np.arange(n_x)[None, :]
    mu = (4 * np.sin(np.pi * ky / (2 * n_y)) ** 2
          + 4 * np.sin(np.pi * kx / (2 * n_x)) ** 2)
    scale = np.zeros_like(mu)
    scale[mu > 0] = 1.0 / np.sqrt(alpha * mu[mu > 0])   # constant mode: 0
    max_tries = max_tries or 10000 * n
    out, n_out, tried = [], 0, 0
    while n_out < n:
        m = max(2 * (n - n_out), 64)
        r = idctn(rng.normal(size=(m, n_y, n_x)) * scale, type=2,
                  norm="ortho", axes=(1, 2))
        r_lo, r_hi = r.min(axis=(1, 2)), r.max(axis=(1, 2))
        keep = rng.uniform(size=m) * width < np.maximum(0.0, width - (r_hi - r_lo))
        tried += m
        if keep.any():
            level = rng.uniform(a - r_lo[keep], b - r_hi[keep])
            out.append(r[keep] + level[:, None, None])
            n_out += int(keep.sum())
        if tried >= max_tries and n_out < n:
            raise RuntimeError(
                f"box-continuity rejection: {n_out} of {n} draws after {tried} "
                "proposals; the continuity prior is too weak for the box")
    return np.concatenate(out)[:n], n_out / tried


class _CoupledMap:
    """Exact, independent draws of one map from ``p(x) ∝ prod_i p0(x_i) exp(-alpha/2 x^T L x)`` on ``[a, b]``: any
    pixel prior ``p0`` on a finite range, with continuity (``L``, ``alpha`` as in :func:`_sample_box_gmrf`).

    Coupling from the past (Propp & Wilson 1996). A Gibbs sweep redraws each pixel given its neighbours, by the inverse
    CDF of ``p0(x) exp(-alpha deg/2 (x - m)^2)`` with ``m`` the neighbours' mean. That quantile rises with ``m`` whatever
    ``p0`` is, so two maps updated with the same random numbers keep their order, and every map stays between those that
    started at ``a`` and at ``b``. When these two, started ``T`` sweeps in the past, have met by the present, the
    present map does not depend on the start: it is a draw from ``p``. Otherwise the start moves further back and the
    recent sweeps are repeated with the *same* random numbers (running on until they meet would be biased). Nothing is
    rejected, so the cost per pixel does not grow with the map, unlike rejection at a hard edge.

    Accuracy: the quantiles come from tables, to ~1e-3 of a pixel's conditional width, and the two maps count as met
    within 1e-6 of it."""
    Z = np.linspace(-6.0, 6.0, 401)
    MAX_SWEEPS = 2 ** 15

    def __init__(self, prior, alpha, n_y, n_x):
        from ..priors.scales import prior_pixel_precision
        self.shape, self.alpha = (n_y, n_x), float(alpha)
        self.a, self.b = (float(v) for v in prior.bounds())
        deg = np.zeros((n_y, n_x), int)
        deg[1:] += 1; deg[:-1] += 1; deg[:, 1:] += 1; deg[:, :-1] += 1
        self.deg, colour = deg.reshape(-1), np.add.outer(np.arange(n_y), np.arange(n_x)).reshape(-1) % 2
        # neighbours by index; the last column of a padded state is a zero, for the map's edges
        n = n_y * n_x
        grid = np.pad(np.arange(n).reshape(n_y, n_x), 1, constant_values=n)
        nb = np.stack([grid[:-2, 1:-1], grid[2:, 1:-1], grid[1:-1, :-2], grid[1:-1, 2:]]).reshape(4, -1)
        curv = float(prior_pixel_precision(prior, True))
        self.width = 1.0 / np.sqrt(self.alpha * self.deg.max() + curv)         # a pixel's conditional width
        n_m = int(np.clip(np.ceil(8 * (self.b - self.a) / self.width), 64, 20000)) + 1
        self.m = np.linspace(self.a, self.b, n_m)
        kinds = np.unique(self.deg)
        self.Q = np.stack([self._quantiles(prior, d) for d in kinds])
        row = np.searchsorted(kinds, self.deg)
        self.colours = [(i, nb[:, i], self.deg[i], row[i]) for i in (np.flatnonzero(colour == c) for c in (0, 1))]
        self.start = self._meeting_time()

    def _quantiles(self, prior, d):
        """``(n_m, n_z)``: the conditional quantile at probability ``Phi(z)`` for a neighbour mean ``m``."""
        from scipy.special import ndtr
        coarse = np.linspace(self.a, self.b, 4 * len(self.m) + 1)
        lp0 = np.asarray(prior(coarse), float)
        out = np.empty((len(self.m), len(self.Z)))
        neg = self.Z <= 0
        for k, m in enumerate(self.m):
            lp = lp0 - 0.5 * self.alpha * d * (coarse - m) ** 2
            on = np.flatnonzero(lp > lp.max() - 45.0)
            x = np.linspace(coarse[max(on[0] - 1, 0)], coarse[min(on[-1] + 1, len(coarse) - 1)], 1201)
            lp = np.asarray(prior(x), float) - 0.5 * self.alpha * d * (x - m) ** 2
            f = np.exp(lp - lp.max())
            cell = 0.5 * (f[1:] + f[:-1])
            below = np.concatenate([[0.0], np.cumsum(cell)])
            above = np.concatenate([np.cumsum(cell[::-1])[::-1], [0.0]])
            out[k, neg] = np.interp(ndtr(self.Z[neg]) * below[-1], below, x)
            out[k, ~neg] = np.interp(-ndtr(-self.Z[~neg]) * above[0], -above, x)
        return np.maximum.accumulate(out, axis=0)                              # rounding must not break the order

    def _sweep(self, X, z):
        """One sweep of padded maps ``X (..., n_pix + 1)`` with the normal deviates ``z (n, n_pix)``, in place."""
        fz = (np.clip(z, self.Z[0], self.Z[-1]) - self.Z[0]) / (self.Z[1] - self.Z[0])
        jz = np.minimum(fz.astype(np.intp), len(self.Z) - 2)
        fz = fz - jz
        dm = self.m[1] - self.m[0]
        flat, n_m, n_z = self.Q.reshape(-1), len(self.m), len(self.Z)
        for i, nb, deg, row in self.colours:
            if len(i) == 0:
                continue
            fm = ((X[..., nb[0]] + X[..., nb[1]] + X[..., nb[2]] + X[..., nb[3]]) / np.maximum(deg, 1) - self.a) / dm
            jm = np.clip(fm.astype(np.intp), 0, n_m - 2)
            fm = fm - jm
            at = (row * n_m + jm) * n_z + jz[..., i]
            w = fz[..., i]
            X[..., i] = ((1 - fm) * ((1 - w) * flat[at] + w * flat[at + 1])
                         + fm * ((1 - w) * flat[at + n_z] + w * flat[at + n_z + 1]))

    def _ends(self, n):
        X = np.zeros((2, n, len(self.deg) + 1))
        X[0, :, :-1], X[1, :, :-1] = self.a, self.b
        return X

    def _met(self, X):
        return np.abs(X[1] - X[0]).max() <= 1e-6 * self.width

    def _meeting_time(self):
        """Sweeps after which 16 trial pairs have met: how far back to start. Only the cost depends on it."""
        X, rng = self._ends(16), np.random.default_rng(0)
        for t in range(1, self.MAX_SWEEPS + 1):
            self._sweep(X, rng.standard_normal((16, len(self.deg))))
            if t % 4 == 0 and self._met(X):
                return int(1.25 * t) + 1
        raise RuntimeError(f"exact prior draws: not reached in {self.MAX_SWEEPS} sweeps. The ContinuityPrior's pixel_sigma "
                           f"{self.alpha ** -0.5:.3g} is too narrow for a map whose level is set only by its per-pixel prior")

    def draw(self, n, rng):
        seed, T = int(rng.integers(2 ** 63)), self.start
        while True:
            X = self._ends(n)
            for s in range(T, 0, -1):                                          # sweep s before the present: its own stream
                self._sweep(X, np.random.default_rng((seed, s)).standard_normal((n, len(self.deg))))
            if self._met(X):
                return X.mean(0)[:, :-1].reshape((n,) + self.shape)
            T *= 2
            if T > 4 * self.MAX_SWEEPS:
                raise RuntimeError("exact prior draws: the coupled maps did not meet")


@functools.lru_cache(maxsize=16)
def _coupled_map(cls, params, alpha, n_y, n_x):
    return _CoupledMap(cls(**dict(params)), alpha, n_y, n_x)


def _component_prior(prior, c, n):
    """``(class, ((parameter, value), ...))`` of component ``c`` of ``n``, or None if the prior varies between pixels."""
    out = []
    for k in prior.prior_params:
        v = np.asarray(prior.params[k], float)
        if v.ndim > 1 or v.size not in (1, n):
            return None
        out.append((k, float(v.reshape(-1)[0 if v.size == 1 else c])))
    return type(prior), tuple(out)


def _radial_centers(prior, model, theta):
    """Centre ``(cy, cx)`` per draw, each ``(n,)``, as RadialDecayPrior resolves it."""
    n = theta.shape[0]
    n_y, n_x = model.layout.grid_shape
    if prior.center is None:
        return np.full(n, (n_y - 1) / 2.0), np.full(n, (n_x - 1) / 2.0)
    out = []
    for c in prior.center:
        if not isinstance(c, str):
            out.append(np.full(n, float(c)))
        elif c in model.theta_index:
            out.append(np.asarray(theta[:, model.theta_index[c]]).reshape(n))
        else:
            out.append(np.full(n, float(np.asarray(model.params[c]).reshape(()))))
    return tuple(out)


def _sample_radial(theta, model, prior, name, c, sel, lo, hi, rng):
    """Exact draws of one RadialDecayPrior map given each draw's centre.

    Given the centre, each pixel is ``N(off, r_scale^2 / r_i^2)`` truncated to
    its prior range, independently (a pixel exactly on the centre is uniform).
    With a free centre the prior's per-pixel normalisation makes the
    centre's marginal its own (TopHat) prior, so drawing the centre first
    and then the pixels is exact.
    """
    from scipy.stats import truncnorm
    n_y, n_x = model.layout.grid_shape
    npp = int(model.layout.n_per_pixel[name])
    cy, cx = _radial_centers(prior, model, theta)
    yy, xx = np.mgrid[0:n_y, 0:n_x]
    r2 = ((yy.reshape(-1)[None, :] - cy[:, None]) ** 2
          + (xx.reshape(-1)[None, :] - cx[:, None]) ** 2)
    w = r2 / prior.r_scale ** 2                                  # (n, n_pix)
    off = np.broadcast_to(np.asarray(prior.off_values[name], dtype=float),
                          (n_y, n_x, npp))[..., c].reshape(-1)
    off = np.broadcast_to(off, w.shape)
    lo_b, hi_b = np.broadcast_to(lo, w.shape), np.broadcast_to(hi, w.shape)
    x = rng.uniform(lo_b, hi_b)
    m = w > 0
    sd = 1.0 / np.sqrt(w[m])
    x[m] = truncnorm.rvs((lo_b[m] - off[m]) / sd, (hi_b[m] - off[m]) / sd,
                         loc=off[m], scale=sd, random_state=rng)
    return x


def _exact_prior_plan(model, spatial_priors):
    """Plan for exact prior draws, or ``(None, reason)``.

    Applies when every free parameter has a Uniform/TopHat, ClippedNormal or
    ClippedStudentT prior with finite limits and the spatial priors are
    :class:`ContinuityPrior` and/or :class:`RadialDecayPrior`, with no parameter under
    both (nor under two radial priors). A continuity map needs the same prior in
    every pixel, and a radial map a uniform one. The joint prior is then a product
    of independent shared parameters (including a free AGN centre), independent
    continuity maps, and radial maps whose pixels are independent truncated
    normals given the centre.
    """
    from ..priors.distributions import Uniform, ClippedNormal, ClippedStudentT
    from ..priors.radial_prior import RadialDecayPrior
    radial = {}
    if spatial_priors is not None:
        for p in spatial_priors.priors:
            if _is_a(p, RadialDecayPrior):
                for name in p.param_names:
                    if name in model.layout.spatial_names and name in model.theta_index:
                        if name in radial:
                            return None, f"{name} has two RadialAGNPriors"
                        radial[name] = p
            elif not _is_a(p, ContinuityPrior):
                return None, f"spatial prior {type(p).__name__}"
    precision = _continuity_precision(spatial_priors, model)
    layout = model.layout
    n_y, n_x = layout.grid_shape
    lo, hi = layout.bounds()
    all_idx = np.arange(model.ndim)
    plan = []
    for name, index in model.theta_index.items():
        spec = layout.spec(name)
        flat = _is_a(spec.prior, Uniform)
        if not (flat or _is_a(spec.prior, ClippedNormal) or _is_a(spec.prior, ClippedStudentT)):
            return None, (f"{name} has a {type(spec.prior).__name__} prior; use TopHat, ClippedNormal or ClippedStudentT")
        idx = all_idx[index].reshape(-1)
        if not (np.all(np.isfinite(lo[idx])) and np.all(np.isfinite(hi[idx]))):
            return None, f"{name} has unbounded components (give its prior finite mini and maxi)"
        if name not in layout.spatial_names:
            plan.append(("shared", name, None, idx, lo[idx], hi[idx], 0.0) if flat else
                        ("independent", name, None, idx, None, None, spec))
            continue
        npp = int(layout.n_per_pixel[name])
        idx3 = idx.reshape(n_y, n_x, npp)
        if name in radial:
            if not flat:
                return None, f"{name} has a {type(spec.prior).__name__} prior under a RadialDecayPrior (it needs TopHat)"
            if np.any(np.asarray(precision.get(name, 0.0)) > 0):
                return None, (f"{name} has both a ContinuityPrior and a RadialDecayPrior "
                              "(no exact draws)")
            for c in range(npp):
                sel = idx3[..., c].reshape(-1)
                plan.append(("radial", name, c, sel, lo[sel], hi[sel], radial[name]))
            continue
        prec = np.broadcast_to(np.asarray(precision.get(name, 0.0), dtype=float), (npp,))
        if not flat and not np.any(prec > 0):                      # no continuity: every pixel on its own
            plan.append(("independent", name, None, idx, None, None, spec))
            continue
        for c in range(npp if not flat else 0):
            one = _component_prior(spec.prior, c, npp)
            if one is None:
                return None, f"the {type(spec.prior).__name__} prior of {name} varies between pixels under a ContinuityPrior"
            plan.append(("coupled", name, c, idx3[..., c].reshape(-1), None, None, one + (float(np.ravel(prec)[c]),)))
        if not flat:
            continue
        for c in range(npp):
            sel = idx3[..., c].reshape(-1)
            if np.ptp(lo[sel]) > 0 or np.ptp(hi[sel]) > 0:
                return None, f"{name} bounds vary across pixels"
            plan.append(("spatial", name, c, sel, float(lo[sel[0]]),
                         float(hi[sel[0]]), float(np.ravel(prec)[c])))
    return plan, None


def draw_exact_prior(model, spatial_priors, n, rng):
    """Exact independent prior draws (physical theta ``(n, ndim)``).

    Raises ``ValueError`` if :func:`_exact_prior_plan` does not apply.
    Returns ``(theta, acceptance)`` with the acceptance rate per continuity map (1 where nothing is rejected).
    """
    spatial_priors = _as_prior_set(spatial_priors)
    plan, reason = _exact_prior_plan(model, spatial_priors)
    if plan is None:
        raise ValueError(f"exact prior draws do not apply ({reason})")
    layout = model.layout
    n_y, n_x = layout.grid_shape
    theta = np.full((n, model.ndim), np.nan)
    acceptance = {}
    # shared parameters (incl. a free radial centre) and continuity maps first; the
    # radial maps depend on the centre
    for kind, name, c, idx, a, b, extra in plan:
        if kind == "shared":
            theta[:, idx] = rng.uniform(a, b, size=(n, idx.size))
        elif kind == "independent":
            u = rng.uniform(size=(n,) + tuple(extra.shape))
            theta[:, idx] = np.asarray(extra.prior.unit_transform(u), float).reshape(n, -1)
        elif kind == "coupled":
            cls, params, alpha = extra
            tag = name if layout.n_per_pixel[name] == 1 else f"{name}[{c}]"
            try:
                theta[:, idx] = _coupled_map(cls, params, alpha, n_y, n_x).draw(n, rng).reshape(n, -1)
            except RuntimeError as err:
                raise RuntimeError(f"{tag}: {err}") from None
            acceptance[name if layout.n_per_pixel[name] == 1 else f"{name}_{c}"] = 1.0
        elif kind == "spatial":
            try:
                x, rate = _sample_box_gmrf(n, n_y, n_x, a, b, extra, rng)
            except RuntimeError as err:
                tag = name if layout.n_per_pixel[name] == 1 else f"{name}[{c}]"
                raise RuntimeError(
                    f"{tag}: {err} (prior box [{a:g}, {b:g}], ContinuityPrior pixel_sigma "
                    f"{extra ** -0.5:.4g} on the {n_y}x{n_x} grid: the map's typical range "
                    "exceeds the box)") from None
            theta[:, idx] = x.reshape(n, -1)
            acceptance[name if layout.n_per_pixel[name] == 1 else f"{name}_{c}"] = rate
    for kind, name, c, idx, a, b, extra in plan:
        if kind == "radial":
            theta[:, idx] = _sample_radial(theta, model, extra, name, c, idx, a, b, rng)
    return theta, acceptance
