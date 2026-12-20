"""Experimental fixed-budget replay only. No change to NRPT production.

At each leap choose the original step h or its capped value with odds 1:w.
In metric coordinates w is the larger of the squared kick ||h*g||^2 (unit
momentum variance along the force) and h^2 ||delta g|| / (4 ||delta z||)
from the preceding leap (squared fraction of the quadratic stability limit).
The secant measures a direction, not the largest Hessian eigenvalue. At
either starting endpoint or on a zero-length displacement only the kick is used.

Condition on the discrete choices. Each reflective leap preserves volume and
reverses under momentum flip. The joint proposal flips the final momentum and
reverses the list of choices. Its log Metropolis ratio is -delta_H plus the
sum of log P(choice | reverse history) - log P(choice | forward history).
The next secant in forward order is the previous one in reverse. All needed
gradients come from the leapfrog kicks.
"""

import numpy as np


def selection_ratio(w0, w1, large, xp=np):
    """Log reverse/forward probability of the realised step. Zero reverse support rejects."""
    return (xp.log1p(w0) - xp.log1p(w1)
            + xp.log(xp.where(large, 1., w1)) - xp.log(xp.where(large, 1., w0)))


def path_ratio(forward, end_kicks, secants, large, xp=np):
    """Reconstruct the reverse controller in forward index order, including its initial leap."""
    following = xp.concatenate((secants[1:], xp.zeros_like(secants[:1])))
    reverse = xp.maximum(end_kicks, following)
    return xp.sum(selection_ratio(forward, reverse, large, xp))


def adaptive_path(vg, traj, z, p, small, original, uniforms):
    """One uniform per leap. Return flipped endpoint, energy error and path correction."""
    import jax
    import jax.numpy as jnp

    lp, g = vg(z)
    H0 = -lp + 0.5 * jnp.sum(p * p)
    zero = jnp.zeros((), z.dtype)

    def kick(grad):
        return jnp.sum((original * grad) ** 2)

    def leap(carry, u):
        z, p, lp, g, w, peak, invalid = carry
        large = (original > small) & (u < 1 / (1 + w))
        eps = jnp.where(large, original, small)
        # The shared reflective trajectory already flips momentum. Undo that
        # flip between leaps. Invalid lanes idle for the rest of the budget.
        y, pf, lp1, g1, H1, _, _, ok, _, _ = traj(z, p, lp, g, jnp.where(invalid, 0., eps), 1, 1)
        distance = jnp.linalg.norm(y - z)
        secant = jnp.where(distance > 0, (original / 2)**2 * jnp.linalg.norm(g1 - g) / distance, zero)
        force = kick(g1)
        w1 = jnp.maximum(force, secant)
        invalid = invalid | ~ok | ~jnp.isfinite(w1)
        return (y, -pf, lp1, g1, w1, jnp.maximum(peak, H1 - H0), invalid), (w, force, secant, large)

    w = kick(g)
    initial = (z, p, lp, g, w, zero, ~jnp.isfinite(H0) | ~jnp.isfinite(w))
    (y, p1, lp1, _, _, peak, invalid), history = jax.lax.scan(leap, initial, uniforms)
    forward, forces, secants, large = history
    correction = jnp.where(original > small, path_ratio(forward, forces, secants, large, jnp), zero)
    dH = -lp1 + 0.5 * jnp.sum(p1 * p1) - H0
    invalid |= jnp.isnan(correction) | jnp.isposinf(correction)
    return y, -p1, dH, correction, peak, invalid, large


def make_kernel(space, ops_fn, settings, budget):
    import jax
    import jax.numpy as jnp
    from spased.dev import physical_kernel as pk

    if space.get("shear") is not None:
        raise ValueError("adaptive replay requires an unsheared metric")
    if budget < 1:
        raise ValueError("adaptive replay requires a positive leapfrog budget")

    def one(key, theta, original, small, beta, A, c):
        ops = ops_fn(A)
        _, vg, traj = pk._trajectory_fns(space, ops, c, beta, settings.max_collisions)
        z = ops["solve"](pk.to_w(space, theta) - c)
        # Same momentum and MH uniform as the two single-transition controls.
        kp, ku = jax.random.split(key)
        p = jax.random.normal(kp, z.shape, dtype=z.dtype)
        draws = jax.random.uniform(jax.random.fold_in(key, 2), (budget,), dtype=z.dtype)
        y, _, dH, ratio, peak, invalid, large = adaptive_path(vg, traj, z, p, small, original, draws)
        log_alpha = jnp.where(invalid, -jnp.inf, jnp.minimum(0., ratio - dH))
        take = jnp.log(jax.random.uniform(ku, dtype=z.dtype)) < log_alpha
        end = pk.to_theta(space, jnp.clip(c + ops["apply"](y), space["lo_w"], space["hi_w"]))
        return dict(accepted=take, runaway=invalid | (peak > settings.divergence_threshold),
                    alpha=jnp.exp(log_alpha), log_selection_ratio=ratio, dH=dH,
                    proposal=jnp.where(invalid, theta, jnp.clip(end, space["lo"], space["hi"])),
                    large_steps=large.sum(), switches=(large[1:] != large[:-1]).sum(), invalid=invalid)

    return jax.jit(jax.vmap(one))
