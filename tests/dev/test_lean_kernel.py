"""The leaner kernel (spased.dev.lean_kernel) and the patch-light coordinate (spased.dev.patch_light), 2026-12-23.

The lean kernel must reproduce the present kernel's transitions, filled lanes, wall reflections and shared metrics included. The patch-light
coordinate must leave the posterior alone, also where the prior box is active. Tolerances and run lengths are test parameters."""
import numpy as np
import pytest
import jax
import jax.numpy as jnp

from spased.dev import physical_kernel as pk
from spased.dev.lean_kernel import make_lean_kernel


def ops(M):
    A = M["A"]
    return dict(pk.dense_ops(A), apply_T=lambda v: v @ A)


def test_lean_kernel_reproduces_the_present_kernel():
    """Correlated Gaussian cut by its box (many reflections), log coordinates, three metrics for six chains, 1-4 transitions per call."""
    d, n, rng = 4, 6, np.random.default_rng(0)
    R = rng.standard_normal((d, d))
    P, mu = jnp.asarray(R @ R.T + 4 * np.eye(d), jnp.float32), jnp.full(d, 0.4, jnp.float32)
    space = pk.make_space(lambda th: -th[0], lambda th: -0.5 * (th - mu) @ P @ (th - mu), np.full(d, 0.05), np.ones(d), d, log_idx=[1, 3])
    A = jnp.asarray(np.stack([np.linalg.cholesky(0.4 * (np.eye(d) + 0.5 * k)) for k in range(3)]), jnp.float32)
    c, th = jnp.zeros((3, d), jnp.float32), jnp.asarray(rng.uniform(0.1, 0.9, (n, d)), jnp.float32)
    keys, eps = jax.random.split(jax.random.PRNGKey(2), n), jnp.asarray(rng.uniform(0.2, 0.9, n), jnp.float32)
    L, beta, own = jnp.asarray([12, 6, 5, 4, 3, 12]), jnp.linspace(0.2, 1.0, n), np.repeat(np.arange(3), 2)
    old = pk.make_affine_kernel(space, max_collisions=5, per_chain_metric=True, per_chain_beta=True, fill=True)(
        keys, th, eps, L, 12, beta, A[own], c[own], jnp.zeros(1))
    new = make_lean_kernel(space, ops, max_collisions=5)(keys, th, eps, L, 12, beta, {"A": A})
    assert np.asarray(old[7]).sum() > 20 and np.asarray(old[12]).max() == 4
    for k, (a, b) in enumerate(zip(old, new)):
        if np.asarray(a).dtype.kind in "biu":
            np.testing.assert_array_equal(a, b, err_msg=f"output {k}")
        else:
            np.testing.assert_allclose(a, b, rtol=2e-3, atol=2e-4, err_msg=f"output {k}")


@pytest.mark.parametrize("stages", [2, 3])
def test_multistage_integrators_keep_the_posterior_with_walls(stages):
    """A narrow correlated Gaussian cut by its box (many reflections), lanes of different length that hold several transitions: means, sds and the share next to a wall
    against a grid. On a Gaussian of 300 dimensions without walls the energy error is well below leapfrog's at the same cost."""
    P, mu, n, rng = np.array([[30.0, 24.0], [24.0, 30.0]]), np.array([0.25, 0.6]), 2048, np.random.default_rng(3)
    space = pk.make_space(lambda th: jnp.zeros((), th.dtype), lambda th: -0.5 * (th - mu) @ jnp.asarray(P, th.dtype) @ (th - mu), np.zeros(2), np.ones(2), 2)
    A = jnp.asarray(np.linalg.cholesky(np.linalg.inv(P)), jnp.float32)[None]
    kern, th = make_lean_kernel(space, ops, max_collisions=50, stages=stages), jnp.asarray(rng.uniform(0, 1, (n, 2)), jnp.float32)
    for sweep in range(60):
        L = jnp.asarray(stages * rng.choice([1, 2, 4], n))
        out = kern(jax.random.split(jax.random.PRNGKey(sweep), n), th, jnp.asarray(rng.uniform(0.2, 0.9, n), jnp.float32), L, 4 * stages, jnp.ones(n), {"A": A})
        th = out[0]
    assert np.asarray(out[7]).sum() > n / 2 and np.asarray(out[12]).max() == 4
    x, u = np.asarray(th, float), (np.arange(1000) + 0.5) / 1000
    a, b = np.meshgrid(u, u, indexing="ij")
    d = np.stack([a - mu[0], b - mu[1]], -1)
    p = np.exp(-0.5 * np.einsum("...i,ij,...j", d, P, d))
    p /= p.sum()
    for k, g in enumerate((a, b)):
        m = np.sum(p * g)
        sd = np.sqrt(np.sum(p * (g - m) ** 2))
        assert abs(x[:, k].mean() - m) < 4 * sd / np.sqrt(n) and abs(x[:, k].std() / sd - 1) < 4 / np.sqrt(2 * n)
        near = np.sum(p[g < 0.1])
        assert abs(np.mean(x[:, k] < 0.1) - near) < 4 * np.sqrt(near * (1 - near) / n)
    big = 300
    wide = pk.make_space(lambda th: jnp.zeros((), th.dtype), lambda th: -0.5 * th @ th, np.full(big, -50.0), np.full(big, 50.0), big)
    unit = lambda M: {"apply": lambda v: v, "apply_T": lambda v: v, "row": lambda i: jnp.zeros(big).at[i].set(1.0)}
    start = jnp.asarray(rng.standard_normal((256, big)), jnp.float32)
    error = [float(np.abs(np.asarray(make_lean_kernel(wide, unit, stages=k)(jax.random.split(jax.random.PRNGKey(0), 256), start, jnp.full(256, 0.5), jnp.full(256, 6), 6,
                                                                               jnp.ones(256), {"A": jnp.zeros((1, 1))})[2])).mean()) for k in (1, stages)]
    assert error[1] < 0.6 * error[0]


def test_summed_light_coordinate_keeps_the_posterior_with_active_walls():
    """Three log masses on [0, 1], only their summed mass measured, one of them pulled to its wall: means, sds and the share next to the wall against a
    grid, with the box cutting trajectories."""
    lo, hi, d, n = 0.0, 1.0, 3, 512
    tilt = jnp.asarray([3.0, 0.0, -1.0], jnp.float32)
    V = lambda th: -0.5 * ((jnp.log(jnp.sum(10.0 ** th)) - 2.4) / 0.05) ** 2 + tilt @ th
    space = pk.make_space(lambda th: jnp.zeros((), th.dtype), V, np.full(d, lo), np.full(d, hi), d)
    g = lambda w, on: jnp.full(d, jnp.log10(jnp.mean(10.0 ** (w - jnp.mean(w)))))
    A = jnp.asarray(0.3 * np.eye(d) - 0.09 * np.ones((d, d)), jnp.float32)[None]                 # narrow along the sum
    kern, rng = make_lean_kernel(space, ops, max_collisions=20, shift={"idx": np.arange(d), "g": g}), np.random.default_rng(1)
    th, left_box = jnp.asarray(rng.uniform(0.3, 0.7, (n, d)), jnp.float32), 0.0
    for sweep in range(400):
        L = int(rng.integers(1, 9))
        out = kern(jax.random.split(jax.random.PRNGKey(sweep), n), th, jnp.asarray(rng.uniform(0.2, 0.9, n), jnp.float32), jnp.full(n, L), L,
                   jnp.ones(n), {"A": A, "shift_on": jnp.ones((1, d))})
        th, left_box = out[0], left_box + float(np.mean(out[11])) / 400
    x, u = np.asarray(th, float), (np.arange(120) + 0.5) / 120
    grid = np.stack(np.meshgrid(u, u, u, indexing="ij"), -1).reshape(-1, d)
    p = -0.5 * ((np.log(np.sum(10.0 ** grid, 1)) - 2.4) / 0.05) ** 2 + grid @ np.asarray(tilt)
    p = np.exp(p - p.max())
    p /= p.sum()
    m = p @ grid
    sd = np.sqrt(p @ (grid - m) ** 2)
    assert 0.02 < left_box < 0.9 and x.min() >= lo and x.max() <= hi
    assert np.all(np.abs(x.mean(0) - m) < 4 * sd / np.sqrt(n)), (x.mean(0), m)
    assert np.all(np.abs(x.std(0) / sd - 1) < 0.15), (x.std(0), sd)
    near = p @ (grid[:, 0] > 0.9)
    assert abs(np.mean(x[:, 0] > 0.9) - near) < 4 * np.sqrt(near * (1 - near) / n), (np.mean(x[:, 0] > 0.9), near)


def test_patch_light_map_on_the_toy_scene(tmp_path, monkeypatch):
    """Round trip, unit Jacobian and a carried metric equal to automatic differentiation; patches near the bounds are left alone; reading the emulator
    (here the exact model) once per density changes neither value nor slope."""
    from toy_scene import make_toy_scene
    from spased.dev import patch_light as pl, scalable_metric as sc, smc_mutation as smc
    model, obs, sm = make_toy_scene(tmp_path, monkeypatch, ["logmass", "dust2"])
    target = smc.scene_target(obs, model, sm, model.spatial_priors, preconditioners="identity", slices=False, verbose=0)
    space = smc._space(target, False, "declared")
    st, d = space["metric_parts"]["structure"], model.ndim
    shift = pl.patch_light(space, obs, model, sm, 2)                        # patches of 4, 2, 2 and 1 pixels
    w = pk.to_w(space, jnp.asarray(model.theta, jnp.float32))
    idx, on = jnp.asarray(shift["idx"]), jnp.asarray(shift["cell"] != 1, jnp.float32)          # the second patch is not shifted
    f, b = (lambda w: w.at[idx].add(shift["g"](w, on))), (lambda y: y.at[idx].add(-shift["g"](y, on)))
    np.testing.assert_allclose(b(f(w)), w, atol=2e-5)
    J = np.asarray(jax.jacfwd(f)(w), float)
    assert abs(np.linalg.slogdet(J)[1]) < 1e-4 and np.abs(J - np.eye(d)).max() > 0.05
    np.testing.assert_array_equal(np.asarray(shift["g"](w, on))[shift["cell"] == 1], 0.0)

    base = lambda M: {"apply": lambda z: M["s"] * z, "apply_T": lambda z: M["s"] * z, "row": lambda i: jnp.zeros(d).at[i].set(M["s"])}
    ops = pl.shifted_ops(space, shift, base)
    for sd, shifted in ((0.05, True), (3.0, False)):                        # a wide metric reaches the bounds: ordinary log mass
        M = pl.with_shift(space, shift, base, {"s": jnp.float32(sd)}, w)
        assert bool(np.all(np.asarray(M["shift_on"]) == shifted))
        K = np.asarray(jax.jacfwd(lambda w: w.at[idx].add(shift["g"](w, M["shift_on"])))(w), float) * sd
        v = jnp.asarray(np.random.default_rng(0).standard_normal(d), jnp.float32)
        np.testing.assert_allclose(ops(M)["apply"](v), K @ v, atol=2e-3 * sd)
        np.testing.assert_allclose(ops(M)["apply_T"](v), K.T @ v, atol=2e-3 * sd)
        np.testing.assert_allclose(ops(M)["row"](int(idx[4])), K[int(idx[4])], atol=1e-3 * sd)
    density = lambda y: space["V"](pk.to_theta(space, b(y)))

    def once(y):
        with pl.one_lookup():
            return density(y)
    (v0, g0), (v1, g1) = jax.value_and_grad(density)(f(w)), jax.value_and_grad(once)(f(w))
    np.testing.assert_allclose(v1, v0, atol=1e-3)
    np.testing.assert_allclose(g1, g0, atol=2e-3 * float(jnp.sqrt(jnp.mean(g0 ** 2))) + 1e-3)


def test_in_pipeline_runs_the_same_chains():
    """The pipeline's ladder and its chains at beta = 1 on a small Gaussian grid with the structured metric: the same with and without the lean kernel
    for a few sweeps (later, float32 rounding separates any two chains), the metric read once for all chains, and everything restored afterwards."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
    from inference_targets import linear_grid_target
    from spased.dev import lean_kernel
    from spased.inference import nrpt
    before, copies = (nrpt._compiled, nrpt._Metrics.get), []
    settings = nrpt.NRPTSettings(n_rounds=3, n_chains_initial=5, n_production=16, min_round_sweeps=8, batch_size=4, patch=2, n_reference=64, coordinates="physical")

    def run():
        target = linear_grid_target()
        ladder = lambda **kw: nrpt.run_nrpt(target, settings, init_theta=target["truth"]["mean"], verbose=0, progress=False, **kw)
        return target, np.array(ladder(stop_after_sweeps=4)["theta"]), ladder()

    target, early, st = run()
    with lean_kernel.in_pipeline():
        inner = nrpt._Metrics.get
        nrpt._Metrics.get = lambda self, slots: (lambda out: copies.append((len(slots), out[1].shape[0])) or out)(inner(self, slots))
        _, early_lean, _ = run()
        copies.clear()
        starts = np.asarray(st["theta"])[-4:]
        new = nrpt.run_chains(dict(target, _nrpt_compiled={}), st, starts, 4, verbose=0, progress=False)
        nrpt._Metrics.get = inner
    assert (nrpt._compiled, nrpt._Metrics.get) == before
    assert set(copies) == {(4, 1)}
    old = nrpt.run_chains(target, st, starts, 4, verbose=0, progress=False)
    np.testing.assert_allclose(early_lean, early, atol=2e-3)
    np.testing.assert_allclose(new["theta"], old["theta"], atol=2e-3)
    np.testing.assert_array_equal(new["rec"]["L"], old["rec"]["L"])
