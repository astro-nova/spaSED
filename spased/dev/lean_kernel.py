"""
lean_kernel.py -- the reflective HMC kernel of :mod:`spased.dev.physical_kernel` with fewer metric operations (development, 2026-12-23).

Same transitions as ``make_affine_kernel(..., fill=True)``: same density, momenta, step sizes, reflections, collision cap and random numbers, so
the results agree to rounding. Only the arithmetic differs. The metric's coarse factor is a dense matrix, and reading it is most of a
leapfrog step once the emulator is fast (2026-12-23). Three savings:

- **The velocity is carried.** The kernel needs positions x = c + A z and velocities v = A p, never z itself. Per step: one A^T (the slope), one A
  (the velocity). A reflection off wall i changes p along the row A^T e_i, so v changes along A A^T e_i: one row and one A per reflection, and
  nothing when no chain of the batch hits a wall. The old drift applied both once per step even without a hit, and the density applied A again.
- **No inverse.** z only entered as the starting point of c + A z and in the squared jump, which is the length of the summed drifts.
- **Chains that use the same metric share it.** C chains on U metrics are C / U consecutive chains per metric. One matrix times m vectors
  reads the matrix once; a copy per chain reads it m times. U = 1 for the beta = 1 phase of "explore, then sample".

Momenta are drawn only in steps where a chain ends its trajectory, and V comes from the last accepted point instead of a new evaluation.
Written for the whole batch (no vmap over chains) so that the likelihood sees one batch axis, whatever the grouping. No shear.
"""
import contextlib

import jax
import jax.numpy as jnp
import numpy as np

from . import physical_kernel as pk

__all__ = ["make_lean_kernel", "in_pipeline"]


@contextlib.contextmanager
def in_pipeline():
    """Run the pipeline's sampler (:mod:`spased.inference.nrpt`, hence ``spased.fitting``'s ``warmup`` and ``fit``) with this kernel: the same
    transitions up to float32 rounding, faster where the metric is large. The chains at beta = 1 all have the same metric, which is then read once
    per step instead of once per chain; a ladder keeps one copy per temperature. GTX 1080 Ti, TNG's size (2026-12-24): 48.7 ms per step now, 15.2
    for chains at beta = 1, 30.5 for a ladder.

        with lean_kernel.in_pipeline():
            result = fit(warmup_result)
    """
    from ..inference import nrpt
    from ..inference.scalable_metric import make_structured_ops
    compiled, get = nrpt._compiled, nrpt._Metrics.get

    def _compiled(target, s, space):
        if not s.fill:
            return compiled(target, s, space)
        cap = None if s.max_collisions is None else int(s.max_collisions)
        cache = target.setdefault("_nrpt_compiled", {})
        key = ("lean", float(s.divergence_threshold), cap, str(s.kind), int(s.patch), str(s.coordinates))
        if key not in cache:
            lean = make_lean_kernel(space, make_structured_ops(space["metric_parts"]["structure"], s.kind, int(s.patch)), s.divergence_threshold, cap)
            cache[key] = (lambda keys, theta, eps, L, L_cap, beta, M, c, unused: lean(keys, theta, eps, L, L_cap, beta, M),
                          jax.jit(jax.vmap(target["V_theta"])))
        return cache[key]

    def one_copy(self, slots):
        slots = np.asarray(slots, int)
        return get(self, slots[:1] if np.all(slots == slots[0]) else slots)

    nrpt._compiled, nrpt._Metrics.get = _compiled, one_copy
    try:
        yield
    finally:
        nrpt._compiled, nrpt._Metrics.get = compiled, get


def _grouped(ops_fn, M, n_chains):
    """The metric's operations on ``(n_chains, ...)`` arrays, chain j on metric ``j // (n_chains / U)``."""
    U = jax.tree_util.tree_leaves(M)[0].shape[0]
    if n_chains % U:
        raise ValueError(f"lean kernel: {n_chains} chains cannot be shared equally by {U} metrics")

    def op(name):
        f = jax.vmap(jax.vmap(lambda m, y: ops_fn(m)[name](y), in_axes=(None, 0)))
        return lambda y: (lambda out: out.reshape((n_chains,) + out.shape[2:]))(f(M, y.reshape((U, n_chains // U) + y.shape[1:])))
    return op("apply"), op("apply_T"), op("row")


def _where(mask, new, old):
    """Per chain, ``new`` where ``mask`` else ``old`` (pytrees of ``(n_chains, ...)`` arrays)."""
    return jax.tree_util.tree_map(lambda a, b: jnp.where(mask.reshape(mask.shape + (1,) * (a.ndim - 1)), a, b), new, old)


def _reflecting_drift(x, p, v, time, apply_A, row_A, lo, hi, max_collisions):
    """:func:`physical_kernel.affine_reflect_drift` for a batch, with the velocities ``v = A p`` given and kept up to date. Returns ``(x, p, the
    drift in z, collisions, capped, collisions at zero elapsed time)``."""
    big, chain = jnp.asarray(jnp.inf, x.dtype), jnp.arange(x.shape[0])

    def first_hit(x, v):
        t = jnp.maximum(jnp.minimum(jnp.where(v > 0, (hi - x) / jnp.where(v > 0, v, 1.0), big),
                                    jnp.where(v < 0, (lo - x) / jnp.where(v < 0, v, 1.0), big)), 0.0)
        i = jnp.argmin(t, axis=1)
        return i, t[chain, i]

    def hits(s):
        return (s["t"] < s["left"]) & (True if max_collisions is None else s["n"] <= max_collisions)

    def reflect(s):
        x, p, v, i, t = (s[k] for k in "xpvit")
        vi = v[chain, i]
        row = row_A(i)
        c = (2.0 * vi / jnp.sum(row * row, axis=1))[:, None]                 # row . p = (A p)_i = v_i
        x = (x + t[:, None] * v).at[chain, i].set(jnp.where(vi > 0, hi[chain, i], lo[chain, i]))
        v = v - c * apply_A(row)
        i, t_next = first_hit(x, v)
        new = dict(x=x, p=p - c * row, v=v, dz=s["dz"] + t[:, None] * p, left=s["left"] - t, i=i, t=t_next, n=s["n"] + 1,
                   n0=s["n0"] + (t <= 0))
        return _where(hits(s), new, s)

    i, t = first_hit(x, v)
    zero = jnp.zeros(x.shape[0], jnp.int32)
    s = jax.lax.while_loop(lambda s: jnp.any(hits(s)), reflect, dict(x=x, p=p, v=v, dz=jnp.zeros_like(p), left=time, i=i, t=t, n=zero, n0=zero))
    capped = jnp.zeros(x.shape[0], bool) if max_collisions is None else s["n"] > max_collisions
    left = s["left"][:, None]
    return s["x"] + left * s["v"], s["p"], s["dz"] + left * s["p"], s["n"], capped, s["n0"]


# Palindromic splittings: kicks and drifts of one step of length h = stages x eps, with one gradient per drift. "Blanes, Casas & Sanz-Serna 2014", the methods they
# recommend for HMC: the energy error of a near-Gaussian posterior is several times below leapfrog's at the same number of gradients, but the largest stable step per
# gradient is smaller (1.3 and 1.6 against 2, over the square root of the largest curvature). They pay where the number of parameters limits the step, not stiffness.
_STAGES = {1: ([0.5, 0.5], [1.0]),
           2: ([0.211781, 1 - 2 * 0.211781, 0.211781], [0.5, 0.5]),
           3: ([0.11888010966548, 0.5 - 0.11888010966548, 0.5 - 0.11888010966548, 0.11888010966548], [0.29619504261126, 1 - 2 * 0.29619504261126, 0.29619504261126])}


def make_lean_kernel(space, ops_fn, div_thr=1000.0, max_collisions=None, shift=None, stages=1):
    """``kern(keys, theta, eps, L, L_cap, beta, M)``: C chains (leading axis of keys, theta, eps, L, beta) on the U metrics stacked in ``M``,
    C / U consecutive chains each. ``ops_fn`` as for ``make_affine_kernel``. The metric's centre is not needed. Outputs 0-17 of
    ``make_affine_kernel(..., fill=True)``.

    ``shift``: None or ``{"idx": entries of w, "g": (w, on) -> (len(idx),)}`` for the coordinates ``y = w``, ``y[idx] = w[idx] + g(w, on)``
    (:func:`spased.dev.patch_light.patch_light`). ``g`` must not change when g itself is added to ``w[idx]``: then ``w[idx] = y[idx] - g(y)`` and
    the Jacobian determinant is 1. ``M["shift_on"]`` ``(U, len(idx))``: per metric, 1 for the entries that are shifted; for the others g must be 0
    at every state. The metric is one of y. The box of a shifted entry is a curved surface in y: a trajectory that ends outside is rejected
    (output 11). It may pass outside on the way, where the density is continued by its value on the wall and its slope: any force that depends
    on the position alone keeps the trajectory reversible and volume preserving. The other entries keep their reflecting walls.

    A ``shift`` with ``"forward"``, ``"back"`` and ``"log_det"`` replaces ``g`` by any smooth one-to-one change of the entries ``idx`` that may depend on the other
    parameters (:func:`spased.dev.flux_coordinate.pixel_flux`); with ``on`` = 0 an entry must stay as it is.

    ``stages``: 1 leapfrog; 2 or 3 the multi-stage integrators above. ``eps`` stays the step per gradient and ``L`` the gradients per trajectory, which must be a
    multiple of ``stages`` for every chain (not checked inside the compiled kernel): equal ``eps`` and ``L`` mean equal cost and path length."""
    kicks, drifts = _STAGES[int(stages)]
    inner = [0.5 * k for k in kicks[1:-1]]                                    # a kick between two drifts, half on each side of the shared gradient
    before = jnp.asarray([kicks[0]] + inner)
    after = jnp.asarray(inner + [kicks[-1]])
    drift = jnp.asarray(drifts)
    if space["shear"] is not None:
        raise ValueError("make_lean_kernel: a space with a shear is not supported")
    V, log_q, lo, hi, lo_w, hi_w = (space[k] for k in ("V", "log_q", "lo", "hi", "lo_w", "hi_w"))
    at = None if shift is None else jnp.asarray(shift["idx"], jnp.int32)
    forward = lambda w, on: w if shift is None else w.at[at].add(shift["g"](w, on))
    back = lambda y, on: y if shift is None else y.at[at].add(-shift["g"](y, on))
    log_det = lambda y, on: 0.0
    if shift is not None and "forward" in shift:                           # another change of the entries idx, with its own ln |dw / dy|
        forward, back, log_det = shift["forward"], shift["back"], shift["log_det"]

    def inside(x, a, b):
        return x + jax.lax.stop_gradient(jnp.clip(x, a, b) - x)          # rounding guard; slope 1 also on a wall

    def log_density(y, beta, on):
        with (contextlib.nullcontext if shift is None else shift.get("scope", contextlib.nullcontext))():
            return _log_density(y, beta, on)

    def _log_density(y, beta, on):
        w = back(y, on)
        out = jnp.zeros((), bool) if shift is None else jnp.any((on > 0) & ((w[at] < lo_w[at]) | (w[at] > hi_w[at])))
        w = inside(w, lo_w, hi_w)
        th = inside(pk.to_theta(space, w), lo, hi)
        v = V(th)
        return log_q(th) + beta * v + pk.log_jacobian(space, w) + log_det(y, on), (v, out)

    slope = jax.vmap(jax.value_and_grad(log_density, has_aux=True))
    normal = jax.vmap(lambda key, t, like: jax.random.normal(jax.random.fold_in(key, t), like.shape, dtype=like.dtype))
    kinetic = lambda p: 0.5 * jnp.sum(p * p, axis=1)

    @jax.jit
    def kern(keys, theta, eps, L, L_cap, beta, M):
        n = theta.shape[0]
        apply_A, apply_AT, row_A = _grouped(ops_fn, M, n)
        wall_lo, wall_hi = jnp.broadcast_to(lo_w, theta.shape), jnp.broadcast_to(hi_w, theta.shape)
        on = jnp.zeros((n, 0), theta.dtype)
        if shift is not None:
            on = jnp.repeat(M["shift_on"], n // M["shift_on"].shape[0], axis=0)
            wall_lo = wall_lo.at[:, at].set(jnp.where(on > 0, -jnp.inf, wall_lo[:, at]))
            wall_hi = wall_hi.at[:, at].set(jnp.where(on > 0, jnp.inf, wall_hi[:, at]))

        def state(x):
            (lp, (v, out)), g = slope(x, beta, on)
            return dict(x=x, lp=lp, V=v, g=apply_AT(g)), out

        k_p, k_u = jnp.moveaxis(jax.vmap(jax.random.split)(keys), 1, 0)
        n_tr = jnp.maximum(1, L_cap // L)
        now, _ = state(jax.vmap(lambda th, on: forward(pk.to_w(space, th), on))(theta, on))
        p0 = jax.vmap(lambda key, like: jax.random.normal(key, like.shape, dtype=like.dtype))(k_p, now["x"])
        F, I, B = jnp.zeros(n, p0.dtype), jnp.zeros(n, jnp.int32), jnp.zeros(n, bool)
        carry = dict(now=now, start=now, p=p0, dz=jnp.zeros_like(p0), H0=-now["lp"] + kinetic(p0), err=F, cap=B, out=B, nc=I, nz=I, nmax=I, acc=F, j2=F,
                     esj=F, take=I, ed=I, ncap=I, nout=I, dH=F)

        def leap(i, s):
            t = i // L
            active = t < n_tr
            go = active & ~s["cap"]
            h, j = stages * eps, i % stages                                    # every trajectory starts at a multiple of its length, hence at stage 0
            q = s["p"] + before[j] * h[:, None] * s["now"]["g"]
            x, q, dz, nc, c1, nz = _reflecting_drift(s["now"]["x"], q, apply_A(q), jnp.where(go, drift[j] * h, 0.0), apply_A, row_A, wall_lo,
                                                     wall_hi, max_collisions)
            new, out = state(x)
            q = q + after[j] * h[:, None] * new["g"]
            e = -new["lp"] + kinetic(q) - s["H0"]
            e = jnp.where(jnp.isnan(e), jnp.inf, e)
            now, p, dz, err = _where(go, (new, q, s["dz"] + dz, jnp.maximum(s["err"], e)), (s["now"], s["p"], s["dz"], s["err"]))
            nc = jnp.where(go, nc, 0)
            s = dict(s, now=now, p=p, dz=dz, err=err, cap=s["cap"] | (go & c1), out=jnp.where(go, out, s["out"]), nc=s["nc"] + nc, nz=s["nz"] + jnp.where(go, nz, 0),
                     nmax=jnp.maximum(s["nmax"], nc))
            end = active & ((i + 1) % L == 0)
            return jax.lax.cond(jnp.any(end), lambda s: finish(s, end, t), lambda s: s, s)

        def finish(s, end, t):
            """Chains in ``end``: accept or return to the start of the transition, then a fresh momentum."""
            now, cap, out = s["now"], s["cap"], s["out"]
            dH = -now["lp"] + kinetic(s["p"]) - s["H0"]
            dH = jnp.where(jnp.isnan(dH) | cap | out, jnp.inf, dH)
            a = jnp.exp(jnp.minimum(0.0, -dH))
            u = jax.vmap(lambda key, t: jax.random.uniform(jnp.where(t == 0, key, jax.random.fold_in(key, t)), dtype=p0.dtype))(k_u, t)
            take = jnp.log(u) < -dH
            j2 = jnp.where(cap | out, 0.0, jnp.sum(s["dz"] ** 2, axis=1))
            ed = (s["err"] > div_thr) & ~cap & ~out
            kept, fresh = _where(take, now, s["start"]), normal(k_p, t + 1, p0)
            new = dict(s, now=kept, start=kept, p=fresh, dz=jnp.zeros_like(p0), H0=-kept["lp"] + kinetic(fresh), err=F, cap=B, out=B, acc=s["acc"] + a,
                       j2=s["j2"] + j2, esj=s["esj"] + a * j2, take=s["take"] + take, ed=s["ed"] + ed, ncap=s["ncap"] + cap, nout=s["nout"] + out,
                       dH=jnp.where(t == 0, dH, s["dH"]))
            return _where(end, new, s)

        s = jax.lax.fori_loop(0, L_cap, leap, carry)
        end = jax.vmap(lambda y, on: jnp.clip(pk.to_theta(space, jnp.clip(back(y, on), lo_w, hi_w)), lo, hi))(s["start"]["x"], on)
        nf = n_tr.astype(p0.dtype)
        return (_where(s["take"] > 0, end, theta), s["start"]["V"], s["dH"], s["acc"] / nf, s["j2"] / nf, s["take"] > 0,
                (s["ed"] > 0) | (s["ncap"] > 0) | (s["nout"] > 0), s["nc"], s["nz"], s["nmax"], s["ncap"] > 0, s["nout"] > 0, n_tr, s["take"], s["ed"] > 0, s["esj"] / nf,
                s["ed"], s["ncap"])
    return kern
