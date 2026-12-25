"""The slope identity (spased.dev.slope_check) on a correlated Gaussian cut by a wall. Tolerances and sizes are test parameters."""
import numpy as np
import jax.numpy as jnp

from spased.dev import physical_kernel as pk
from spased.dev.slope_check import slope_check


def test_exact_draws_pass_and_draws_without_a_tail_fail():
    cov = np.array([[1.0, 0.8, 0.0], [0.8, 1.0, 0.3], [0.0, 0.3, 1.0]])
    H = jnp.asarray(np.linalg.inv(cov), jnp.float32)
    lo, hi = np.array([-0.5, -9.0, -9.0]), np.full(3, 9.0)                                   # the first parameter piles up on its wall
    space = pk.make_space(lambda th: jnp.zeros((), th.dtype), lambda th: -0.5 * th @ H @ th, lo, hi, 3)
    x = np.random.default_rng(0).multivariate_normal(np.zeros(3), cov, 60000)
    x = x[x[:, 0] > lo[0]]
    A = jnp.asarray(np.linalg.cholesky(cov), jnp.float32)
    directions = {k: np.eye(3)[k] for k in range(3)}
    check = lambda x: slope_check(space, x[: len(x) // 1600 * 1600].reshape(-1, 16, 3), directions, lambda v: A @ v, lambda v: A.T @ v, batch=4096)
    p, table = check(x)
    assert p > 0.01 and max(abs(m) for m, _ in table.values()) < 0.03, (p, table)
    p, table = check(x[x[:, 1] < 1.5])                                                      # the upper tail of the second parameter is missing: its true mean is higher
    assert p < 1e-6 and table[1][0] > 0.05, (p, table)
