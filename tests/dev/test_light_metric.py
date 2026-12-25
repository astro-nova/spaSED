"""The metric of summed light (spased.dev.light_metric). Tolerances and sizes are test parameters."""
import numpy as np
import pytest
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


def average_curvature(space, shift, on, states, beta):
    """Independently, by automatic differentiation in the coordinates y: Gauss-Newton for the data, the continuity prior, 12 / width^2 for shared parameters."""
    st, idx = space["metric_parts"]["structure"], jnp.asarray(shift["idx"])
    pix, shared, d = np.asarray(st["pix_idx"]), np.asarray(st["shared_idx"], int), st["ndim"]
    predicted = lambda th: jnp.ravel(space["metric_parts"]["weighted_predictions"](th))
    width = np.asarray(space["hi_w"], float)[shared] - np.asarray(space["lo_w"], float)[shared]
    H = np.zeros((d, d))
    for th in states:
        w = pk.to_w(space, jnp.asarray(th, jnp.float32))
        y = shift["forward"](w, on) if "forward" in shift else w.at[idx].add(shift["g"](w, on))
        to_w = (lambda y: shift["back"](y, on)) if "back" in shift else (lambda y: y.at[idx].add(-shift["g"](y, on)))
        J = np.asarray(jax.jacfwd(lambda y: predicted(pk.to_theta(space, to_w(y))))(y), float)
        D = np.asarray(jax.jacfwd(lambda y: pk.to_theta(space, to_w(y)))(y), float)
        q, side = np.asarray(sc._q_at(st, beta), float) * np.ones(st["n_b"]), np.arange(st["n_pix"]).reshape(st["n_y"], st["n_x"])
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
        H += (beta * J.T @ J + D.T @ P @ D + Dw.T @ box @ Dw) / len(states)
    return H


@pytest.mark.parametrize("coordinate, beta", [("light", 1.0), ("flux", 1.0), ("flux", 0.3)])
def test_metric_inverts_the_average_curvature_and_its_operations_agree(tmp_path, monkeypatch, coordinate, beta):
    """With single-pixel cells nothing is approximated: A^T H A = 1. With one cell for the whole map no direction is left far too long, and apply, apply_T and
    row are one matrix."""
    model, obs, space, states = scene(tmp_path, monkeypatch)
    d = model.ndim
    M, shift, report = build_light_metric(space, model, obs, states, patch=2, cell=1, coordinate=coordinate, beta=beta)
    H = average_curvature(space, shift, M["shift_on"], states, beta)
    A = sc.materialize(light_ops(report)(M)["apply"], d)
    np.testing.assert_allclose(A.T @ H @ A, np.eye(d), atol=5e-3)
    assert 0 < report["shifted"] <= 1 and report["coarse"] == d
    M, shift, report = build_light_metric(space, model, obs, states, patch=2, cell=3, max_single=2, coordinate=coordinate, beta=beta)
    ops = light_ops(report)(M)
    A = sc.materialize(ops["apply"], d)
    assert report["coarse"] < d and sum(report["single"]) == 2
    np.testing.assert_allclose(sc.materialize(ops["apply_T"], d), A.T, atol=1e-6 * np.abs(A).max())
    np.testing.assert_allclose(np.stack([np.asarray(ops["row"](i)) for i in range(d)]), A, atol=1e-6 * np.abs(A).max())
    assert np.linalg.eigvalsh(A.T @ H @ A).max() < 10                                        # nothing much longer than the curvature allows: that would cap the step


def test_flux_coordinate_leaves_the_posterior_and_its_unmapped_entries_alone(tmp_path, monkeypatch):
    """There and back, and ln |dw / dy| against automatic differentiation, with one pixel left in log mass; then sampling in it: a bright and a faint pixel whose
    summed flux is measured, against a grid."""
    from spased.dev.flux_coordinate import pixel_flux
    from spased.dev.lean_kernel import make_lean_kernel
    model, obs, space, states = scene(tmp_path, monkeypatch)
    c = pixel_flux(space, obs, model, model.components)
    on = 0.6 * jnp.asarray(np.arange(len(c["idx"])) != 4, jnp.float32)                    # the noise of the temperature beta = 0.36
    w = pk.to_w(space, jnp.asarray(states[0], jnp.float32))
    y = c["forward"](w, on)
    np.testing.assert_allclose(c["back"](y, on), w, atol=2e-5)
    assert float(y[c["idx"][4]]) == float(w[c["idx"][4]])
    assert abs(np.linalg.slogdet(np.asarray(jax.jacfwd(lambda y: c["back"](y, on))(y), float))[1] - float(c["log_det"](y, on))) < 1e-3
    # two log masses on [0, 3] with noise-weighted fluxes 10^m and 0.3 x 10^m; only the sum of the fluxes is measured, 40 +- 1
    lo, hi, ln10, unit = 0.0, 3.0, np.log(10.0), jnp.asarray([1.0, 0.3], jnp.float32)
    V = lambda th: -0.5 * (jnp.sum(unit * 10.0 ** th) - 40.0) ** 2 - 0.5 * ((th[0] - th[1]) / 0.5) ** 2
    toy = pk.make_space(lambda th: jnp.zeros((), th.dtype), V, np.full(2, lo), np.full(2, hi), 2)
    from spased.dev import flux_coordinate as fc
    ln_a = lambda w: ln10 * w + jnp.log(unit)
    shift = dict(idx=np.arange(2), g=None, forward=lambda w, on: ln_a(w) + jnp.exp(ln_a(w)), back=lambda y, on: (fc._solve(y) - jnp.log(unit)) / ln10,
                 log_det=lambda y, on: -jnp.sum(jnp.log(ln10 * (1.0 + jnp.exp(fc._solve(y))))))
    n, rng = 1024, np.random.default_rng(0)
    A = jnp.asarray([[6.0, 0.0], [-5.9, 1.2]], jnp.float32)[None]
    kern = make_lean_kernel(toy, lambda M: {"apply": lambda v: M["A"] @ v, "apply_T": lambda v: v @ M["A"], "row": lambda i: M["A"][i]}, max_collisions=20, shift=shift)
    th = jnp.asarray(np.c_[rng.uniform(1.2, 1.5, n), rng.uniform(1.0, 1.8, n)], jnp.float32)
    for sweep in range(300):
        L = int(rng.integers(2, 12))
        th = kern(jax.random.split(jax.random.PRNGKey(sweep), n), th, jnp.asarray(rng.uniform(0.1, 0.6, n), jnp.float32), jnp.full(n, L), L, jnp.ones(n), {"A": A, "shift_on": jnp.ones((1, 2))})[0]
    x, u = np.asarray(th, float), (np.arange(3000) + 0.5) / 1000
    a, b = np.meshgrid(u, u, indexing="ij")
    p = -0.5 * (10 ** a + 0.3 * 10 ** b - 40.0) ** 2 - 0.5 * ((a - b) / 0.5) ** 2
    p = np.exp(p - p.max())
    p /= p.sum()
    for k, grid in enumerate((a, b)):
        m = np.sum(p * grid)
        sd = np.sqrt(np.sum(p * (grid - m) ** 2))
        assert abs(x[:, k].mean() - m) < 4 * sd / np.sqrt(n) and abs(x[:, k].std() / sd - 1) < 0.12, (k, x[:, k].mean(), m, x[:, k].std(), sd)
