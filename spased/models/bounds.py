"""The elementwise bijection between bare unconstrained coordinates ``u`` and
bounded parameters ``theta`` (the prior bounds of the layout).

One definition for the posterior builder (:meth:`Model.build_log_posterior_fn`,
JAX) and the Gauss-Newton curvature estimators
(:mod:`spased.fitting.jax_sampling`, numpy at one point). Per entry, by its
finite bounds:

* none (``UNBOUNDED``): ``theta = u``;
* both (``BOTH``): ``theta = lo + (hi - lo) sigmoid(u)``;
* lower only (``LOWER``): ``theta = lo + exp(u)``;
* upper only (``UPPER``): ``theta = hi - exp(-u)``.

:mod:`spased.models.amplitude_map` takes the same arrays (``ttype``,
``safe_lo``, ``safe_hi``, ``width``) for the amplitude entries it replaces.
"""

import numpy as np

__all__ = ["BoundTransform", "UNBOUNDED", "BOTH", "LOWER", "UPPER"]

UNBOUNDED, BOTH, LOWER, UPPER = 0, 1, 2, 3

# a boundary point has no finite logit: unconstrain() starts this fraction of
# the width inside (|u| ~ 9.2) instead of in the saturated float32 tail
_BOUNDARY_FRACTION = 1e-4
# the numpy derivatives clip their exponents here (float64 overflow guard)
_NP_EXP_CLIP = 50.0


class BoundTransform:
    """The bijection for prior bounds ``lo``, ``hi`` (``-inf`` / ``inf`` for
    no bound).

    Attributes (numpy, one entry per dimension): ``ttype`` (int32 code, see
    the module), ``lo``, ``hi`` (as given), ``safe_lo``, ``safe_hi`` (0 for an
    infinite bound, so unused arms of ``where`` stay finite), ``width``
    (``hi - lo`` where both are finite, else 1).
    """

    def __init__(self, lo, hi):
        lo = np.asarray(lo, dtype=float)
        hi = np.asarray(hi, dtype=float)
        fin_lo, fin_hi = np.isfinite(lo), np.isfinite(hi)
        invalid = fin_lo & fin_hi & (hi <= lo)
        if np.any(invalid):
            raise ValueError(f"Prior upper bound must exceed lower bound at "
                             f"{np.flatnonzero(invalid).tolist()}")
        ttype = np.full(lo.shape, UNBOUNDED, dtype=np.int32)
        ttype[fin_lo & fin_hi] = BOTH
        ttype[fin_lo & ~fin_hi] = LOWER
        ttype[~fin_lo & fin_hi] = UPPER
        self.lo, self.hi, self.ttype = lo, hi, ttype
        self.width = np.where(ttype == BOTH, hi - lo, 1.0)
        self.safe_lo = np.where(fin_lo, lo, 0.0)
        self.safe_hi = np.where(fin_hi, hi, 0.0)

    @classmethod
    def from_layout(cls, layout):
        """The bijection of a :class:`ParameterLayout`'s prior bounds."""
        return cls(*layout.bounds())

    def jax_functions(self, dtype):
        """``(constrain, unconstrain, ldj_terms)`` in JAX at ``dtype``:
        ``constrain(u) -> theta``, ``unconstrain(theta) -> u`` (a boundary
        value starts a fraction ``1e-4`` of the width inside) and
        ``ldj_terms(u)`` = ``log|dtheta_i/du_i|`` per entry."""
        import jax
        import jax.numpy as jnp
        ttype_j = jnp.array(self.ttype)
        lo_j = jnp.array(self.safe_lo, dtype=dtype)
        hi_j = jnp.array(self.safe_hi, dtype=dtype)
        w_j = jnp.array(self.width, dtype=dtype)
        log_w_j = jnp.log(w_j)

        def constrain(u):
            sig_u = jax.nn.sigmoid(u)
            # XLA evaluates both arms of ``where``: keep the inactive
            # exponentials finite (no NaN tangents through unused arms)
            lower_exp = jnp.exp(jnp.where(ttype_j == LOWER, u, 0.0))
            upper_exp = jnp.exp(jnp.where(ttype_j == UPPER, -u, 0.0))
            return jnp.where(ttype_j == BOTH, lo_j + w_j * sig_u,
                   jnp.where(ttype_j == LOWER, lo_j + lower_exp,
                   jnp.where(ttype_j == UPPER, hi_j - upper_exp,
                             u)))

        def unconstrain(theta):
            t = (theta - lo_j) / w_j
            limits = jnp.finfo(theta.dtype)
            t_safe = jnp.clip(t, limits.tiny, 1.0 - limits.eps / 2)
            # A boundary MAP has no finite logit (finfo.tiny gives u ~ -87 in
            # float32, deep in a saturated tail): start a modest distance
            # inside on both sides, without clipping valid near-boundary
            # values. This only chooses a start / reference; constrain() and
            # the log-Jacobian allow every real u.
            t_safe = jnp.where(t <= 0.0, _BOUNDARY_FRACTION,
                               jnp.where(t >= 1.0, 1.0 - _BOUNDARY_FRACTION, t_safe))
            return jnp.where(ttype_j == BOTH, jnp.log(t_safe) - jnp.log1p(-t_safe),
                   jnp.where(ttype_j == LOWER, jnp.log(jnp.maximum(theta - lo_j, 1e-30)),
                   jnp.where(ttype_j == UPPER, -jnp.log(jnp.maximum(hi_j - theta, 1e-30)),
                             theta)))

        def ldj_terms(u):
            # BOTH: log(width) + log sig(u) + log(1 - sig(u))
            #     = log(width) - softplus(-u) - softplus(u); LOWER: u; UPPER: -u
            return jnp.where(ttype_j == BOTH,
                             log_w_j - jax.nn.softplus(-u) - jax.nn.softplus(u),
                   jnp.where(ttype_j == LOWER, u,
                   jnp.where(ttype_j == UPPER, -u,
                             0.0)))

        return constrain, unconstrain, ldj_terms

    def derivatives(self, u):
        """At ``u`` (numpy, float64): ``theta``, ``fprime`` = dtheta/du and
        the diagonal Hessian of ``-log|dtheta/du|`` per entry (the curvature
        the bijection adds in ``u``). Exponents are clipped at 50."""
        u = np.asarray(u, dtype=np.float64)
        theta = u.copy()
        fprime = np.ones_like(u)
        neg_logjac_hess = np.zeros_like(u)
        m = self.ttype == BOTH
        if m.any():
            sig = 1.0 / (1.0 + np.exp(-np.clip(u[m], -_NP_EXP_CLIP, _NP_EXP_CLIP)))
            fprime[m] = self.width[m] * sig * (1.0 - sig)
            neg_logjac_hess[m] = 2.0 * sig * (1.0 - sig)
            theta[m] = self.lo[m] + self.width[m] * sig
        # LOWER / UPPER: -log|J| = -u / u, linear: no curvature
        m = self.ttype == LOWER
        if m.any():
            fprime[m] = np.exp(np.minimum(u[m], _NP_EXP_CLIP))
            theta[m] = self.lo[m] + fprime[m]
        m = self.ttype == UPPER
        if m.any():
            fprime[m] = np.exp(np.minimum(-u[m], _NP_EXP_CLIP))
            theta[m] = self.hi[m] - fprime[m]
        return theta, fprime, neg_logjac_hess
