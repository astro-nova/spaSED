"""The JAX slice update used for collective moves, on a known bounded target."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy
pytest.importorskip("blackjax")

from spased.fitting.jax_sampling import _slice_line_update, _slice_sweep


M_T = np.array([0.05, 0.9])                       # near-bound, correlated
Q_T = np.array([[50.0, 35.0], [35.0, 50.0]])
DIRS = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, -1.0]]) / np.array(
    [[1.0], [1.0], [np.sqrt(2)], [np.sqrt(2)]])


def _log_density(th):
    d = th - jnp.asarray(M_T, th.dtype)
    return -0.5 * d @ jnp.asarray(Q_T, th.dtype) @ d


def _exact_moments():
    g = np.linspace(0, 1, 1501)
    g1, g2 = np.meshgrid(g, g, indexing="ij")
    d1, d2 = g1 - M_T[0], g2 - M_T[1]
    p = np.exp(-0.5 * (Q_T[0, 0] * d1**2 + 2 * Q_T[0, 1] * d1 * d2 + Q_T[1, 1] * d2**2))
    p /= p.sum()
    mean = np.array([(p * g1).sum(), (p * g2).sum()])
    var = np.array([(p * g1**2).sum(), (p * g2**2).sum()]) - mean**2
    return mean, var


def test_slice_sweep_samples_bounded_target():
    lo, hi = jnp.zeros(2), jnp.ones(2)
    patterns = jnp.asarray(DIRS, dtype=jnp.float32)

    def step(th, key):
        th, _, _ = _slice_sweep(key, th, patterns, 4, _log_density, lo, hi,
                                jnp.float32(0.1), 8)
        return th, th

    keys = jax.random.split(jax.random.PRNGKey(0), 40000)
    _, draws = jax.lax.scan(jax.jit(step), jnp.array([0.5, 0.5], jnp.float32), keys)
    draws = np.asarray(draws, dtype=np.float64)[2000:]
    assert np.all((draws > 0) & (draws < 1))
    mean, var = _exact_moments()
    batch_err = draws.reshape(50, -1, 2).mean(axis=1).std(axis=0) / np.sqrt(50)
    np.testing.assert_array_less(np.abs(draws.mean(0) - mean), 5 * batch_err + 1e-4)
    np.testing.assert_allclose(draws.var(0), var, rtol=0.05)


def test_slice_update_outside_box_does_nothing():
    lo, hi = jnp.array([0.2, 0.0]), jnp.ones(2)
    th = jnp.array([0.1, 0.5])                    # first coordinate below lo
    new, a = _slice_line_update(jax.random.PRNGKey(1), th, jnp.array([1.0, 0.0]),
                                _log_density, lo, hi, 0.1, 8)
    assert float(a) == 0.0
    np.testing.assert_array_equal(np.asarray(new), np.asarray(th))
    # a direction not touching the out-of-box coordinate still moves
    new, a = _slice_line_update(jax.random.PRNGKey(2), th, jnp.array([0.0, 1.0]),
                                _log_density, lo, hi, 0.1, 8)
    assert float(new[0]) == float(th[0])


def test_slice_sweep_carried_density():
    """The density carried between lines (and returned with ``has_aux``) is the
    density at the end state; the moves are those of the plain sweep."""
    lo, hi = jnp.zeros(2), jnp.ones(2)
    patterns = jnp.asarray(DIRS, dtype=jnp.float32)
    dens_aux = lambda th: (_log_density(th), th[0])
    for seed in range(20):
        key = jax.random.PRNGKey(seed)
        th0 = jnp.array([0.3, 0.6], jnp.float32)
        th_a, a_a, idx_a = _slice_sweep(key, th0, patterns, 4, _log_density, lo, hi,
                                        jnp.float32(0.1), 8)
        th_b, a_b, idx_b, (val, aux) = _slice_sweep(key, th0, patterns, 4, dens_aux, lo, hi,
                                                    jnp.float32(0.1), 8, has_aux=True)
        np.testing.assert_allclose(np.asarray(th_a), np.asarray(th_b), atol=1e-7)
        np.testing.assert_array_equal(np.asarray(idx_a), np.asarray(idx_b))
        np.testing.assert_allclose(float(val), float(_log_density(th_b)), rtol=1e-5, atol=1e-5)
        assert float(aux) == float(th_b[0])


def test_slice_sweep_counts_density_evaluations():
    """``count=True`` returns the number of density calls of the sweep (the
    initial one included) and leaves the moves unchanged."""
    lo, hi = jnp.zeros(2), jnp.ones(2)
    patterns = jnp.asarray(DIRS, dtype=jnp.float32)
    calls = []

    def dens(th):
        jax.debug.callback(lambda: calls.append(1))
        return _log_density(th), th[0]

    run_c = jax.jit(lambda k, t: _slice_sweep(k, t, patterns, 4, dens, lo, hi,
                                              jnp.float32(0.1), 8, has_aux=True, count=True))
    run_p = jax.jit(lambda k, t: _slice_sweep(k, t, patterns, 4, dens, lo, hi,
                                              jnp.float32(0.1), 8, has_aux=True))
    for seed in range(5):
        key = jax.random.PRNGKey(seed)
        th0 = jnp.array([0.3, 0.6], jnp.float32)
        calls.clear()
        th_c, a_c, idx_c, _, n_eval = run_c(key, th0)
        jax.effects_barrier()
        assert int(n_eval) == len(calls) >= 1 + 3 * 4
        th_p, a_p, idx_p, _ = run_p(key, th0)
        np.testing.assert_array_equal(np.asarray(th_c), np.asarray(th_p))
        np.testing.assert_array_equal(np.asarray(idx_c), np.asarray(idx_p))
