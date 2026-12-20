"""Tests of the fixed-budget diagnostic, including the reverse probability of each chosen step."""
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from mock_galaxy import adaptive_replay as ar


def test_selection_flux():
    """Enumerate three-leap paths with changing curvature. Recompute each reverse path independently."""
    def traverse(x, p, choices):
        probability = 1.
        weights, forces, secants = [], [], []
        previous = 0.
        for large in choices:
            w = max(x**6, previous)  # quartic potential x^4/4, original step 1
            weights.append(w)
            probability *= (1. if large else w) / (1 + w)
            old = x
            h = 1. if large else .25
            p -= h * x**3 / 2
            x += h * p
            p -= h * x**3 / 2
            previous = abs((x**3 - old**3) / (x - old)) / 4
            forces.append(x**6)
            secants.append(previous)
        return x, -p, probability, np.array(weights), np.array(forces), np.array(secants)

    total = 0.
    for choices in product((False, True), repeat=3):
        initial = np.exp(-.7**4 / 4 - .8**2 / 2)
        x, p, forward, weights, forces, secants = traverse(.7, -.8, choices)
        xb, pb, reverse, *_ = traverse(x, p, choices[::-1])
        np.testing.assert_allclose([xb, pb], [.7, -.8])
        ratio = ar.path_ratio(weights, forces, secants, np.array(choices))
        np.testing.assert_allclose(np.exp(ratio), reverse / forward)
        total += forward
        final = np.exp(-x**4 / 4 - p**2 / 2)
        np.testing.assert_allclose(initial * forward * min(1., final / initial * np.exp(ratio)),
                                   final * reverse * min(1., initial / final * np.exp(-ratio)))
    np.testing.assert_allclose(total, 1.)
    with np.errstate(divide="ignore"):
        assert np.isneginf(ar.selection_ratio(1., 0., False))


@pytest.mark.parametrize("bound", [np.inf, .2])
def test_reversed_schedule_retraces_path(bound):
    import jax.numpy as jnp
    from spased.dev import physical_kernel as pk
    from test_step_ceiling import _gauss

    space = _gauss([1.], bound)
    z, p = jnp.array([.15], jnp.float32), jnp.array([1.3], jnp.float32)
    _, vg, traj = pk._trajectory_fns(space, pk.dense_ops(jnp.eye(1, dtype=z.dtype)), z * 0, 1., 100)
    # Force a non-palindromic schedule. The first leap crosses the finite wall.
    draws = jnp.array([0., 1., 0., 0., 1.], z.dtype)
    y, pf, dh, log_r, _, bad, choices = ar.adaptive_path(vg, traj, z, p, .03, .12, draws)
    back, pb, dhb, log_b, _, badb, rev = ar.adaptive_path(vg, traj, y, pf, .03, .12, draws[::-1])
    assert not bad and not badb and abs(float(log_r)) > 1e-4
    np.testing.assert_array_equal(choices, draws == 0)
    np.testing.assert_array_equal(rev, choices[::-1])
    np.testing.assert_allclose(back, z, atol=2e-6)
    np.testing.assert_allclose(pb, p, atol=2e-6)
    np.testing.assert_allclose([dhb, log_b], [-dh, -log_r], atol=1e-4)


def test_adaptive_gaussian_stationarity_and_equal_step_control():
    import jax.numpy as jnp
    from spased.dev import physical_kernel as pk
    from test_step_ceiling import _gauss, _batch

    n, budget = 8192, 8
    space = _gauss([1.])
    s = SimpleNamespace(max_collisions=100, divergence_threshold=1000.)
    kernel = ar.make_kernel(space, pk.dense_ops, s, budget)
    keys, A, c = _batch(n, 1, 123)
    x = np.random.default_rng(1).normal(size=(n, 1)).astype(np.float32)
    beta = jnp.ones(n, jnp.float32)
    h = .25 * beta
    ad = kernel(keys, x, beta, h, beta, A, c)
    assert np.any(ad["switches"]) and not np.any(ad["invalid"])
    np.testing.assert_allclose(ad["alpha"], np.exp(np.minimum(0., ad["log_selection_ratio"] - ad["dH"])),
                               atol=1e-6)
    y = np.where(ad["accepted"][:, None], ad["proposal"], x)
    assert abs(y.mean()) < 5 / np.sqrt(n)
    assert abs(y.var() - 1) < 5 * np.sqrt(2 / n)
    same = kernel(keys, x, h, h, beta, A, c)
    control = pk.make_affine_kernel(space, per_chain_metric=True, per_chain_beta=True, return_proposal=True,
                                    max_collisions=100)
    ref = control(keys, x, h, jnp.full(n, budget, jnp.int32), budget, beta, A, c, jnp.zeros(1, jnp.float32))
    assert not np.any(same["switches"]) and not np.any(same["log_selection_ratio"])
    np.testing.assert_allclose(same["proposal"], ref[12], atol=1e-5)
    np.testing.assert_allclose(same["alpha"], ref[3], atol=1e-5)
    np.testing.assert_array_equal(same["accepted"], ref[5])


def test_adaptive_collision_cap_rejects_whole_path():
    import jax.numpy as jnp
    from spased.dev import physical_kernel as pk
    from test_step_ceiling import _gauss, _batch

    keys, A, c = _batch(32, 1, 77)
    s = SimpleNamespace(max_collisions=0, divergence_threshold=1000.)
    kernel = ar.make_kernel(_gauss([1.], .01), pk.dense_ops, s, 4)
    ones = jnp.ones(len(keys), jnp.float32)
    ad = kernel(keys, c, ones, .25 * ones, ones, A, c)
    blocked = np.asarray(ad["invalid"])
    assert blocked.any()
    assert np.all(ad["runaway"][blocked])
    assert not np.any(ad["accepted"][blocked]) and not np.any(ad["alpha"][blocked])
    np.testing.assert_array_equal(ad["proposal"][blocked], c[blocked])
