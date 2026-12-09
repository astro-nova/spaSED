"""models/bounds.py: the one bijection between bare u and bounded theta, used by the posterior
(JAX) and the Gauss-Newton curvature estimators (numpy). Both views must agree, including near and
at the bounds."""

import numpy as np
import pytest

LO = np.array([-np.inf, 0.0, -1.0, -np.inf, 2.0, 0.0])
HI = np.array([np.inf, 1.0, np.inf, 3.0, 2.5, 1.0])
U = np.array([0.7, -6.0, 1.3, -0.4, 4.0, 0.0])


def test_numpy_and_jax_views_agree():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from spased.models.bounds import BoundTransform, UNBOUNDED, BOTH, LOWER, UPPER
    bt = BoundTransform(LO, HI)
    assert list(bt.ttype) == [UNBOUNDED, BOTH, LOWER, UPPER, BOTH, BOTH]
    constrain, unconstrain, ldj_terms = bt.jax_functions(jnp.float32)
    theta, fprime, nlj = bt.derivatives(U)
    u = jnp.asarray(U, dtype=jnp.float32)
    close = dict(rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(constrain(u), theta, **close)
    np.testing.assert_allclose(jnp.diag(jax.jacfwd(constrain)(u)), fprime, **close)
    np.testing.assert_allclose(ldj_terms(u), np.log(fprime), **close)
    hess = jax.hessian(lambda v: -jnp.sum(ldj_terms(v)))(u)
    np.testing.assert_allclose(jnp.diag(hess), nlj, **close)
    np.testing.assert_allclose(unconstrain(constrain(u)), U, rtol=1e-4, atol=1e-4)
    # a value on a bound starts 1e-4 of the width inside, with finite u
    edge = jnp.asarray(np.where(np.isfinite(LO), LO, 0.5), dtype=jnp.float32)
    u_edge = unconstrain(edge)
    assert np.all(np.isfinite(np.asarray(u_edge)))
    np.testing.assert_allclose(constrain(u_edge)[1], 1e-4, rtol=1e-3)
    # no NaN tangents from the unused arms of an unbounded entry
    g = jax.grad(lambda v: jnp.sum(constrain(v)) + jnp.sum(ldj_terms(v)))(u)
    assert np.all(np.isfinite(np.asarray(g)))


def test_invalid_bounds_refused():
    from spased.models.bounds import BoundTransform
    with pytest.raises(ValueError, match="upper bound"):
        BoundTransform([1.0], [0.5])
