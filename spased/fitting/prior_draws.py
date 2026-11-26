"""
prior_draws.py -- exact independent draws of a scene model's joint prior.

When every free parameter has a Uniform/TopHat prior and the spatial priors
are :class:`~spased.priors.ContinuityPrior` and/or
:class:`~spased.priors.RadialDecayPrior` on different parameters, the joint
prior factorizes into uniform shared parameters, box-truncated continuity
maps (exact rejection sampling in the 2D DCT basis, precision
``1 / pixel_sigma^2``) and radial maps whose pixels are independent truncated
normals given the centre. These draws are the
replica-exchange reference ``q`` (the hot end of the ladder).

- :func:`draw_exact_prior`: ``(theta, acceptance)`` for ``n`` draws.
- :func:`_exact_prior_plan`: the plan, or ``(None, reason)`` when exact
  draws do not apply.
- :func:`_as_prior_set`: normalizes ``spatial_priors`` arguments (lists,
  single priors, sets built before a module reload).
"""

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

    Applies when every free parameter has a Uniform/TopHat prior and the
    spatial priors are :class:`ContinuityPrior` and/or :class:`RadialDecayPrior`,
    with no parameter under both (nor under two radial priors). A continuity map
    needs the same bounds in every pixel. The joint prior is then a product
    of uniform shared parameters (including a free AGN centre), independent
    box-truncated continuity maps, and radial maps whose pixels are independent
    truncated normals given the centre.
    """
    from ..priors.distributions import Uniform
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
        if not _is_a(spec.prior, Uniform):
            return None, f"{name} has a {type(spec.prior).__name__} prior"
        idx = all_idx[index].reshape(-1)
        if not (np.all(np.isfinite(lo[idx])) and np.all(np.isfinite(hi[idx]))):
            return None, f"{name} has unbounded components"
        if name not in layout.spatial_names:
            plan.append(("shared", name, None, idx, lo[idx], hi[idx], 0.0))
            continue
        npp = int(layout.n_per_pixel[name])
        idx3 = idx.reshape(n_y, n_x, npp)
        if name in radial:
            if np.any(np.asarray(precision.get(name, 0.0)) > 0):
                return None, (f"{name} has both a ContinuityPrior and a RadialDecayPrior "
                              "(no exact draws)")
            for c in range(npp):
                sel = idx3[..., c].reshape(-1)
                plan.append(("radial", name, c, sel, lo[sel], hi[sel], radial[name]))
            continue
        prec = np.broadcast_to(np.asarray(precision.get(name, 0.0), dtype=float), (npp,))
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
    Returns ``(theta, acceptance)`` with the rejection rate per continuity map.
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
