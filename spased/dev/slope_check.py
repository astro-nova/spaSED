"""
slope_check.py -- do these draws follow the posterior? A test from the slope of ln P, within one run (development, 2026-12-25).

For any smooth field u that fades to zero at the walls, draws of the posterior obey

    E[ u . grad ln P + div u ] = 0

(the integral of div(P u) over the box). It needs no truth, no second run and no reference sampler, only gradients at states the run already has. With u = covariance x c the
left side is, for a nearly Gaussian posterior, the posterior mean of the quantity c . w minus the mean of the draws, and it settles much faster than the quantity itself.

A FAILURE MEANS SOMETHING, A PASS DOES NOT PROVE ANYTHING. Four age bins, 18 x 18: the chains in log mass fail by 4 errors, in both halves of the run, those in flux pass. Small quasar
copy with a known answer: exact draws pass, but so do chains that visit the narrow neck at low tau 12-13% of the time instead of 15.8%, and a solution that was never visited cannot show.
"""
import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import t as student

from . import physical_kernel as pk

__all__ = ["slope_check", "map_levels"]


def map_levels(model):
    """``{name: c}``: the galaxy-wide values, each map's mean and its mean over the 16 central pixels, as directions c in the sampled variables."""
    index, (ny, nx), out = np.arange(model.ndim), model.layout.grid_shape, {}
    centre = np.argsort(np.hypot(*(np.mgrid[:ny, :nx] - np.array([(ny - 1) / 2, (nx - 1) / 2])[:, None, None])).ravel(), kind="stable")[:16]

    def mean_of(i):
        c = np.zeros(model.ndim)
        c[i] = 1.0 / len(i)
        return c
    for name in model.theta_index:
        i, spatial = index[model.theta_index[name]], name in model.layout.spatial_names
        i = i.reshape(ny * nx if spatial else 1, -1)
        for j in range(i.shape[1]):
            tag = name + (f"[{j}]" if i.shape[1] > 1 else "")
            out.update({f"{tag}, level": mean_of(i[:, j]), f"{tag}, centre": mean_of(i[centre, j])} if spatial else {tag: mean_of(i[:, j])})
    return out


def slope_check(space, theta, directions, apply, apply_T, beta=1.0, batch=16):
    """``(p, {name: (mean, errors)})``. ``theta`` ``(sweeps, chains, ndim)`` physical states at ``beta`` without their burn-in; ``directions`` ``{name: c (ndim,)}`` in the
    sampled variables; ``apply``, ``apply_T``: a metric of the sampled variables, A A^T near their covariance (the run's own; any metric is valid, a poor one is only noisier).
    ``mean``, in posterior sd: positive if the posterior mean is above the draws'. ``errors``: the same in its own error, from the scatter between chains. ``p``: the chance of a deviation as large as the largest one if the draws follow
    the posterior, corrected for the number of quantities. ``batch``: states per gradient call; 16, as many as the sampler has chains, fits wherever the sampler does."""
    if space["shear"] is not None:
        raise ValueError("slope_check: a space with a shear is not supported")
    n, chains, d = np.shape(theta)
    W = pk._map_to_w(space, np.asarray(theta, np.float64).reshape(-1, d))
    lo, hi, sd = np.asarray(space["lo_w"], np.float64), np.asarray(space["hi_w"], np.float64), W.std(0)
    C = np.stack(list(directions.values()))
    U = np.stack([np.asarray(apply(apply_T(jnp.asarray(c, jnp.float32))), np.float64) for c in C])

    def log_density(w):
        th = pk.to_theta(space, w)
        return space["log_q"](th) + beta * space["V"](th) + pk.log_jacobian(space, w)
    slope, Z = jax.jit(jax.vmap(jax.grad(log_density))), []
    for w in np.array_split(W, -(-len(W) // batch)):
        room, up = np.minimum(w - lo, hi - w) / sd, w - lo < hi - w                       # u fades out within one sd of a wall
        Z.append((np.clip(room, 0, 1) * np.asarray(slope(jnp.asarray(w, jnp.float32)), np.float64) + np.where(room < 1, np.where(up, 1.0, -1.0) / sd, 0.0)) @ U.T)
    per_chain = (np.concatenate(Z) / np.sqrt(np.sum(C * U, axis=1))).reshape(n, chains, -1).mean(0)
    mean, error = per_chain.mean(0), per_chain.std(0, ddof=1) / np.sqrt(chains)
    errors = mean / error
    p = min(1.0, len(C) * 2 * student.sf(np.abs(errors).max(), chains - 1))
    return float(p), {k: (float(m), float(z)) for k, m, z in zip(directions, mean, errors)}
