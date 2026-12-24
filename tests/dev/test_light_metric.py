"""The metric of summed light (spased.dev.light_metric). Tolerances and sizes are test parameters."""
import numpy as np
import jax
import jax.numpy as jnp

from spased.dev import physical_kernel as pk, scalable_metric as sc, smc_mutation as smc
from spased.dev.light_metric import build_light_metric, light_ops


def scene(tmp_path, monkeypatch):
    from toy_scene import make_toy_scene
    model, obs, sm = make_toy_scene(tmp_path, monkeypatch, ["logmass", "dust2"])
    target = smc.scene_target(obs, model, sm, model.spatial_priors, preconditioners="identity", slices=False, verbose=0)
    space = smc._space(target, False, "declared")
    rng, x = np.random.default_rng(0), np.asarray(model.theta, float)
    lo, hi = (np.asarray(space[k], float) for k in ("lo", "hi"))
    states = np.clip(x + 0.02 * (hi - lo) * rng.standard_normal((5, len(x))), lo + 0.05 * (hi - lo), hi - 0.05 * (hi - lo))
    return model, obs, space, states


def average_curvature(space, shift, on, states):
    """Independently, by automatic differentiation in the coordinates y: Gauss-Newton for the data, the continuity prior, 12 / width^2 for shared parameters."""
    st, idx = space["metric_parts"]["structure"], jnp.asarray(shift["idx"])
    pix, shared, d = np.asarray(st["pix_idx"]), np.asarray(st["shared_idx"], int), st["ndim"]
    predicted = lambda th: jnp.ravel(space["metric_parts"]["weighted_predictions"](th))
    width = np.asarray(space["hi_w"], float)[shared] - np.asarray(space["lo_w"], float)[shared]
    H = np.zeros((d, d))
    for th in states:
        w = pk.to_w(space, jnp.asarray(th, jnp.float32))
        y = w.at[idx].add(shift["g"](w, on))
        to_w = lambda y: y.at[idx].add(-shift["g"](y, on))
        J = np.asarray(jax.jacfwd(lambda y: predicted(pk.to_theta(space, to_w(y))))(y), float)
        D = np.asarray(jax.jacfwd(lambda y: pk.to_theta(space, to_w(y)))(y), float)
        q, side = np.asarray(sc._q_at(st, 1.0), float) * np.ones(st["n_b"]), np.arange(st["n_pix"]).reshape(st["n_y"], st["n_x"])
        P = np.zeros((d, d))
        for a, b in zip(np.r_[side[1:].ravel(), side[:, 1:].ravel()], np.r_[side[:-1].ravel(), side[:, :-1].ravel()]):
            for k in range(st["n_b"]):
                e = np.zeros(d)
                e[pix[a, k]], e[pix[b, k]] = 1.0, -1.0
                P += q[k] * np.outer(e, e)
        P[pix.ravel(), pix.ravel()] += np.broadcast_to(np.asarray(st["qd"], float), pix.shape).ravel()
        Dw = np.asarray(jax.jacfwd(to_w)(y), float)
        box = np.zeros((d, d))
        box[shared, shared] = 12.0 / width ** 2
        H += (J.T @ J + D.T @ P @ D + Dw.T @ box @ Dw) / len(states)
    return H


def test_metric_inverts_the_average_curvature_and_its_operations_agree(tmp_path, monkeypatch):
    """With single-pixel cells nothing is approximated: A^T H A = 1. With one cell for the whole map no direction is left far too long, and apply, apply_T and
    row are one matrix."""
    model, obs, space, states = scene(tmp_path, monkeypatch)
    d = model.ndim
    M, shift, report = build_light_metric(space, model, obs, states, patch=2, cell=1)
    H = average_curvature(space, shift, M["shift_on"], states)
    A = sc.materialize(light_ops(report)(M)["apply"], d)
    np.testing.assert_allclose(A.T @ H @ A, np.eye(d), atol=5e-3)
    assert 0 < report["shifted"] <= 1 and report["coarse"] == d
    M, shift, report = build_light_metric(space, model, obs, states, patch=2, cell=3, max_single=2)
    ops = light_ops(report)(M)
    A = sc.materialize(ops["apply"], d)
    assert report["coarse"] < d and sum(report["single"]) == 2
    np.testing.assert_allclose(sc.materialize(ops["apply_T"], d), A.T, atol=1e-6 * np.abs(A).max())
    np.testing.assert_allclose(np.stack([np.asarray(ops["row"](i)) for i in range(d)]), A, atol=1e-6 * np.abs(A).max())
    assert np.linalg.eigvalsh(A.T @ H @ A).max() < 10                                        # nothing much longer than the curvature allows: that would cap the step
