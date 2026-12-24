"""Slides (spased.dev.slides): the flow's inverse and Jacobian, and exact prior draws left as they are, walls and held light included. Sample sizes and tolerances are
test parameters."""
import numpy as np
import jax
import jax.numpy as jnp

from spased.dev import physical_kernel as pk, smc_mutation as smc
from spased.dev.slides import Slides


def scene(tmp_path, monkeypatch):
    from toy_scene import make_toy_scene
    model, obs, sm = make_toy_scene(tmp_path, monkeypatch, ["logmass", "dust2"])
    target = smc.scene_target(obs, model, sm, model.spatial_priors, preconditioners="identity", slices=False, verbose=0)
    return model, obs, target, smc._space(target, False, "declared")


def test_slides_keep_exact_prior_draws(tmp_path, monkeypatch):
    """At beta = 0 the posterior is the prior, with exact draws. After the slides every chain has moved, and means, sds and quantiles are those of new draws."""
    model, obs, target, space = scene(tmp_path, monkeypatch)
    n, rng = 4096, np.random.default_rng(0)
    draw = lambda k: np.asarray(target["sample_reference"](rng, k), np.float32)
    slides = Slides(space, model, obs, beta=0.0)
    report = slides.learn(draw(1000))
    assert list(report) == slides.names and all(after <= before * 1.01 for before, after in report.values())
    start, th, taken = draw(n), None, []
    th = jnp.asarray(start)
    for sweep in range(6):
        th, ok = slides.move(jax.random.split(jax.random.PRNGKey(sweep), n), th, 1)
        taken.append(np.asarray(ok).mean(0))
    assert np.min(np.mean(taken, 0)) > 0.1
    th, new = np.asarray(th, float), draw(n).astype(float)
    assert np.mean(np.any(th != start, axis=1)) > 0.99
    for name in model.theta_index:
        i = np.arange(model.ndim)[model.theta_index[name]].ravel()
        for what, f in (("level", lambda x: x[:, i].mean(1)), ("first", lambda x: x[:, i[0]]), ("scatter", lambda x: x[:, i].std(1))):
            if what == "scatter" and len(i) == 1:
                continue
            a, b = np.sort(f(th)), np.sort(f(new))
            both = np.concatenate([a, b])
            ks = np.max(np.abs(np.searchsorted(a, both, "right") - np.searchsorted(b, both, "right"))) / n
            assert ks < 1.95 / np.sqrt(n / 2), (name, what, ks)              # 1.95: a two-sided KS test at p = 0.001


def test_flow_has_the_stated_inverse_and_jacobian(tmp_path, monkeypatch):
    model, obs, target, space = scene(tmp_path, monkeypatch)
    slides = Slides(space, model, obs, beta=0.0)
    slides.learn(np.asarray(target["sample_reference"](np.random.default_rng(1), 400), np.float32))
    x = slides._forward(pk.to_w(space, jnp.asarray(model.theta, jnp.float32)))
    np.testing.assert_allclose(pk.to_theta(space, slides._back(x)), model.theta, rtol=1e-4, atol=1e-4)
    for s in range(len(slides.names)):
        step = 0.7 * slides.size[s][1]
        y = slides.flow(x, s, step)
        assert float(jnp.max(jnp.abs(y - x))) > 1e-3
        np.testing.assert_allclose(slides.flow(y, s, -step), x, atol=1e-3)
        J = np.asarray(jax.jacfwd(lambda x: slides.flow(x, s, step))(x), float)
        assert abs(np.linalg.slogdet(J)[1] - step * slides.trace[s]) < 1e-2
