"""Clipped Gaussian and Student t priors: the density, the exact draws of a map with continuity, and the two together.

The draws must follow the density the fit uses, a silent error otherwise: checked against direct integration, against
rejection sampling, and by letting the sampler's own kernel act on them at beta = 0."""
import numpy as np
from scipy.integrate import trapezoid
import pytest
import jax
import jax.numpy as jnp
import scipy.stats

from spased import priors
from spased.fitting.prior_draws import _CoupledMap, _exact_prior_plan, draw_exact_prior
from spased.priors import ClippedNormal, ClippedStudentT, ContinuityPrior, TopHat, build_log_prior, prior_pixel_precision
from tests.toy_scene import make_toy_scene

HALF_GAUSS = ClippedNormal(mean=0.0, sigma=0.3, mini=0.0, maxi=2.0)
CLIPPED_T = ClippedStudentT(mean=0.3, scale=0.3, df=3.0, mini=0.0, maxi=8.0)


@pytest.mark.parametrize("par", [dict(mean=0.3, scale=0.3, df=3.0, mini=0.0, maxi=8.0), dict(mean=0.0, scale=0.3, df=1.0, mini=0.0, maxi=8.0),
                                 dict(mean=-5.0, scale=0.5, df=4.0, mini=1.0, maxi=3.0), dict(mean=1.0, scale=0.5, df=2.5, mini=0.0, maxi=np.inf)])
def test_clipped_student_t_density_quantiles_and_jax_agree(par):
    p = ClippedStudentT(**par)
    hi = min(par["maxi"], 4000.0)
    x = par["mini"] + (hi - par["mini"]) * np.linspace(0, 1, 400001) ** 3
    d = np.exp(p(x))
    assert trapezoid(d, x) == pytest.approx(1.0, abs=1e-4)
    free = scipy.stats.t.pdf(x, par["df"], par["mean"], par["scale"])
    np.testing.assert_allclose(d / d[0], free / free[0], rtol=1e-6)
    u = np.array([1e-4, 0.1, 0.5, 0.9, 0.999])
    q = p.unit_transform(u)
    np.testing.assert_allclose(p.inverse_unit_transform(q), u, rtol=1e-6)
    np.testing.assert_allclose(np.interp(q, x, np.concatenate([[0], np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(x))])), u, atol=1e-4)
    f = build_log_prior(p)
    np.testing.assert_allclose(np.asarray(f(jnp.asarray(q, jnp.float32))), p(q), rtol=1e-4, atol=1e-4)
    assert np.isneginf(f(par["mini"] - 0.1)) and p.bounds() == (par["mini"], par["maxi"])


def test_many_degrees_of_freedom_is_the_clipped_gaussian():
    x = np.linspace(0, 2, 50)
    np.testing.assert_allclose(ClippedStudentT(mean=0.2, scale=0.3, df=1e7, mini=0.0, maxi=2.0)(x),
                               ClippedNormal(mean=0.2, sigma=0.3, mini=0.0, maxi=2.0)(x), atol=1e-4)


@pytest.mark.parametrize("prior,width", [(HALF_GAUSS, 0.2), (CLIPPED_T, 0.2), (CLIPPED_T, 3.0),
                                         (ClippedStudentT(mean=0.0, scale=0.1, df=1.0, mini=0.0, maxi=8.0), 1.0)])
def test_coupled_draws_of_two_pixels_match_direct_integration(prior, width):
    """Both pixels' quantiles and their product, against the density on a grid (weak and strong continuity)."""
    x = _CoupledMap(prior, width ** -2, 1, 2).draw(40000, np.random.default_rng(3))[:, 0]
    a, b = prior.bounds()
    g = a + (b - a) * ((np.arange(1500) + 0.5) / 1500) ** 2
    w = g ** 0.5 if a == 0 else np.ones_like(g)                     # dx of the squared spacing, up to a constant
    P = np.exp(prior(g)[:, None] + prior(g)[None] - 0.5 * ((g[:, None] - g[None]) / width) ** 2) * w[:, None] * w[None]
    P /= P.sum()
    cdf = np.cumsum(P.sum(1))
    for q in (0.05, 0.5, 0.95, 0.995):
        cut = np.interp(q, cdf, g + 0.5 * np.gradient(g))
        for k in (0, 1):
            assert abs(np.mean(x[:, k] <= cut) - q) < 4.5 * np.sqrt(q * (1 - q) / len(x)) + 1e-3
    both = np.interp(0.5, cdf, g)
    want = P[np.ix_(g > both, g > both)].sum()
    assert abs(np.mean((x > both).all(1)) - want) < 4.5 * np.sqrt(want * (1 - want) / len(x)) + 2e-3


def test_coupled_draws_of_a_map_match_rejection():
    """A 4 x 3 Gaussian map near its edge: free draws from the dense covariance, kept when no pixel is below 0."""
    n_y, n_x, s, width = 4, 3, 0.3, 0.2
    i = np.arange(n_y * n_x).reshape(n_y, n_x)
    Q = np.eye(i.size) / s ** 2
    for u, v in [*zip(i[1:].ravel(), i[:-1].ravel()), *zip(i[:, 1:].ravel(), i[:, :-1].ravel())]:
        e = np.zeros(i.size); e[u], e[v] = 1, -1
        Q += np.outer(e, e) / width ** 2
    rng = np.random.default_rng(0)
    free = 0.15 + rng.standard_normal((400000, i.size)) @ np.linalg.cholesky(np.linalg.inv(Q)).T
    want = free[(free > 0).all(1)]
    x = _CoupledMap(ClippedNormal(mean=0.15, sigma=s, mini=0.0, maxi=8.0), width ** -2, n_y, n_x).draw(20000, rng).reshape(-1, i.size)
    assert len(want) > 10000
    stats = lambda X: np.concatenate([X, X ** 2, X[:, :1] * X[:, 1:], X[:, :1] * X[:, -1:], X.min(1)[:, None]], axis=1)
    A, B = stats(x), stats(want)
    z = (A.mean(0) - B.mean(0)) / np.sqrt(A.var(0) / len(A) + B.var(0) / len(B))
    assert np.abs(z).max() < 4.5


def test_draws_do_not_depend_on_how_far_back_they_start():
    m = _CoupledMap(CLIPPED_T, 25.0, 5, 6)
    one = m.draw(3, np.random.default_rng(7))
    m.start *= 3
    np.testing.assert_allclose(m.draw(3, np.random.default_rng(7)), one, atol=1e-5)


def scene(tmp_path, monkeypatch, dust):
    model, obs, sm = make_toy_scene(tmp_path, monkeypatch, ["logmass", "dust2"])
    from spased.models import Model
    shared, spatial = sm.scene_configs(
        spatial=["logmass", "dust2"],
        free={"logmass": TopHat(mini=6, maxi=12), "dust2": dust,
              "tau": ClippedStudentT(mean=1.0, scale=1.0, df=3.0, mini=0.1, maxi=10.0)},
        init={"logmass": 9.0, "tage": 3.0, "tau": 1.0, "logzsol": -0.5, "dust2": 0.3, "zred": 0.3})
    model = Model.from_configs(shared, spatial, model.pixel_grid, components=sm, verbose=False)
    model.spatial_priors = priors.SpatialPriorSet([ContinuityPrior(pixel_sigma={"logmass": 1.0, "dust2": 0.2})])
    return model, obs, sm


@pytest.mark.parametrize("dust", [HALF_GAUSS, ClippedStudentT(mean=0.0, scale=0.2, df=2.0, mini=0.0, maxi=2.0)])
def test_the_samplers_kernel_leaves_the_exact_draws_unchanged(tmp_path, monkeypatch, dust):
    """End to end on a scene: the target accepts the priors, its metric knows their curvature, and HMC at beta = 0 on
    the fit's own log prior keeps the distribution of the draws."""
    from spased.dev import smc_mutation as smc
    model, obs, sm = scene(tmp_path, monkeypatch, dust)
    t = smc.scene_target(obs, model, sm, model.spatial_priors, preconditioners="identity", slices=False, verbose=0)
    d = np.arange(model.ndim)[model.theta_index["dust2"]].reshape(-1)
    k = np.arange(model.ndim)[model.theta_index["tau"]].reshape(-1)
    diag = {b["name"]: b["prec"] for b in t["metric_parts"]["diag_prior"]}
    np.testing.assert_allclose(diag["dust2"], float(prior_pixel_precision(dust, True)))
    assert "logmass" not in diag
    n = 4000
    x0 = np.asarray(t["sample_reference"](np.random.default_rng(1), n), np.float32)
    kern = smc._make_reflective_hmc(dict(t, V_theta=lambda th: jnp.zeros((), th.dtype)), 1000.0)     # beta 0: V plays no part
    sig = jnp.asarray(x0.std(0) * 0.5, jnp.float32)
    x, acc = jnp.asarray(x0), []
    for i in range(30):
        out = kern(jax.random.split(jax.random.PRNGKey(i), n), x, jnp.full(n, 0.25, jnp.float32), jnp.full(n, 10), jnp.int32(10),
                   0.0, sig, jnp.asarray(x0.mean(0)), None)
        x = out[0]
        acc.append(float(out[3].mean()))
    x = np.asarray(x)
    assert np.mean(acc) > 0.6 and np.abs(np.corrcoef(x0[:, d].mean(1), x[:, d].mean(1))[0, 1]) < 0.3      # it moved
    f = lambda X: np.stack([X[:, d].mean(1), X[:, d].min(1), X[:, d].max(1), X[:, d[0]], X[:, k[0]],
                            np.abs(np.diff(X[:, d[:2]], axis=1))[:, 0]], 1)
    for a, b in zip(f(x0).T, f(x).T):
        assert scipy.stats.ks_2samp(a, b).pvalue > 1e-4


def test_priors_that_have_no_exact_draws_say_what_to_use(tmp_path, monkeypatch):
    model, _, _ = scene(tmp_path, monkeypatch, HALF_GAUSS)
    for prior, word in ((priors.StudentT(mean=0.3, scale=0.3, df=3.0), "ClippedStudentT"),
                        (ClippedNormal(mean=0.0, sigma=0.3, mini=0.0, maxi=np.inf), "finite"),
                        (ClippedNormal(mean=np.full((3, 3), 0.1), sigma=0.3, mini=0.0, maxi=2.0), "varies between pixels")):
        m, _, _ = scene(tmp_path, monkeypatch, prior)
        plan, why = _exact_prior_plan(m, m.spatial_priors)
        assert plan is None and "dust2" in why and word in why
    th, acc = draw_exact_prior(model, model.spatial_priors, 5, np.random.default_rng(0))
    assert th.shape == (5, model.ndim) and np.isfinite(th).all() and acc["dust2"] == 1.0
