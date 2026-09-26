"""Shared-spatial coupling transform (``shared_coupling``) and its estimator.

Fixtures are tiny PSF-convolved scenes (4x4 model grid, 3x3 PSF, one band
rebinned 2x2) so dense Hessians / Jacobians can be formed explicitly:

- a *linear* Gaussian fixture (monkeypatched photometry, Normal priors,
  identity bijections), where the exact Hessian equals Gauss-Newton + prior;
- a *nonlinear* fixture (legacy-SPS path: exp photometry, sigmoid-bounded
  priors), compared against an explicitly built Gauss-Newton + prior matrix
  (not ``jax.hessian`` of the posterior, which also has residual terms).
"""

from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
pytest.importorskip("blackjax")

import prospect.models.jax_scene_model as scene_module
from prospect.fitting.jax_sampling import (
    _psd_clip,
    _resolve_resume_transforms,
    estimate_gn_block_diag_imm_fast,
)
from prospect.likelihood.noise_model import NoiseModel
from prospect.models import priors
from prospect.models.jax_scene_model import JaxSceneModel, jax_predict
from prospect.models.spatial_priors import GMRFPrior, SpatialPriorSet


N_Y = N_X = 4
N_PIX = N_Y * N_X
PIX = 0.1
WAVES = np.array([4000.0, 5000.0, 6000.0])
PSF = np.array([[0.05, 0.10, 0.05],
                [0.10, 0.40, 0.10],
                [0.05, 0.10, 0.05]])


def _grid():
    return SimpleNamespace(n_y=N_Y, n_x=N_X, n_pix=N_PIX, pixel_scale=PIX,
                           center=(0.0, 0.0))


def _observation(k, scale, shape, sigma):
    lam = WAVES[k]
    obs = SimpleNamespace(
        flux=np.zeros(shape),
        uncertainty=np.full(shape, sigma),
        mask=np.ones(shape, dtype=bool),
        noise=NoiseModel(),
        name=f"band{k}",
        filter_name=f"band{k}",
        # Triangle filter selecting exactly one SPS wavelength.
        _filter=SimpleNamespace(
            wavelength=np.array([lam - 100.0, lam, lam + 100.0]),
            transmission=np.array([0.0, 1.0, 0.0]),
            ab_zero_counts=1.0),
        psf=PSF,
        pixel_scale=scale,
        model_pixel_scale=PIX,
        spatial_offset=(0.0, 0.0),
        allow_partial_overlap=False,
    )
    obs.rectify = lambda: None
    return obs


def _observations(sigma):
    # Two bands on the model grid and one rebinned 2x2: PSF + rebin coupling.
    return [_observation(0, PIX, (N_Y, N_X), sigma),
            _observation(1, PIX, (N_Y, N_X), sigma),
            _observation(2, 2 * PIX, (N_Y // 2, N_X // 2), sigma)]


def _estimate(model, obs, sps, spatial_priors=None, estimation_dtype=None,
              coupling_weights="coherent"):
    return estimate_gn_block_diag_imm_fast(
        obs, model, sps, spatial_priors=spatial_priors, w_chunk=4,
        shared_coupling=True, coupling_weights=coupling_weights,
        estimation_dtype=estimation_dtype, verbose=False)


def _directions(sc, ndim, pixel_block_indices):
    """Dense (ndim, n_shared) matrix of the combined directions e_s - K e_s."""
    n_s = len(sc["shared_indices"])
    V = np.zeros((ndim, n_s))
    V[np.asarray(sc["shared_indices"]), np.arange(n_s)] = 1.0
    V[np.asarray(pixel_block_indices).reshape(-1), :] = -np.asarray(
        sc["K"]).reshape(-1, n_s)
    return V


def _dense_weighted_jacobian(model, obs, sps):
    """sqrt(W) d pred / d u at the model's theta (bare bijection)."""
    _, constrain, unconstrain = model.build_log_posterior_fn(obs, sps)
    u0 = unconstrain(jnp.asarray(model.theta))

    def weighted_predictions(u):
        preds = jax_predict(
            constrain(u), sps, model._obs_data_cache,
            model._shared_param_names, model._spatial_param_names,
            model.theta_index, model.config_dict, N_Y, N_X,
            model._combined_filter_matrix)
        return jnp.concatenate([(p / o.uncertainty).ravel()
                                for p, o in zip(preds, obs)])

    return np.asarray(jax.jacfwd(weighted_predictions)(u0),
                      dtype=np.float64), u0


def _schur(H, s_idx):
    x_idx = np.setdiff1d(np.arange(H.shape[0]), s_idx)
    return (H[np.ix_(s_idx, s_idx)] - H[np.ix_(s_idx, x_idx)]
            @ np.linalg.solve(H[np.ix_(x_idx, x_idx)],
                              H[np.ix_(x_idx, s_idx)]))


# ---------------------------------------------------------------------------
# Linear Gaussian fixture
# ---------------------------------------------------------------------------

class _WaveOnlySPS:
    """Only supplies the wavelength grid; photometry is monkeypatched."""
    wavelengths = WAVES


def _linear_fixture(monkeypatch, eps, sigma_x, sigma_s, seed=0):
    """phot = G x + H s, with H = G K_true + eps * noise (exact ridge at 0)."""
    rng = np.random.default_rng(seed)
    G = rng.normal(size=(N_PIX, 3, 2)) + np.array([1.5, -0.5])
    K_true = rng.normal(size=(N_PIX, 2, 2))
    H = (np.einsum("pfb,pbs->pfs", G, K_true)
         + eps * rng.normal(size=(N_PIX, 3, 2)))

    def linear_phot(theta, sps, shared_names, spatial_names, theta_index,
                    config_dict, combined_filter_matrix, n_pix=None):
        x = jnp.stack([theta[theta_index["a"]], theta[theta_index["b"]]],
                      axis=1)
        s = theta[theta_index["s"]]
        return (jnp.einsum("pfb,pb->pf", jnp.asarray(G, theta.dtype), x)
                + jnp.einsum("pfk,k->pf", jnp.asarray(H, theta.dtype), s))

    monkeypatch.setattr(scene_module, "_compute_filter_fluxes", linear_phot)

    shared = {
        "zred": {"N": 1, "init": 0.0, "isfree": False},
        "s": {"N": 2, "init": np.array([0.1, -0.2]), "isfree": True,
              "prior": priors.Normal(mean=np.zeros(2),
                                     sigma=sigma_s * np.ones(2))},
    }
    spatial = {
        "a": {"N": 1, "init": 0.05, "isfree": True,
              "prior": priors.Normal(mean=0.0, sigma=sigma_x)},
        "b": {"N": 1, "init": -0.1, "isfree": True,
              "prior": priors.Normal(mean=0.0, sigma=sigma_x)},
    }
    model = JaxSceneModel(shared, spatial, _grid(), verbose=False)
    return model, _observations(sigma=0.1), _WaveOnlySPS(), K_true


def _exact_hessian(model, obs, sps, spatial_priors):
    logp, _, unconstrain = model.build_log_posterior_fn(
        obs, sps, spatial_priors=spatial_priors)
    u0 = unconstrain(jnp.asarray(model.theta))
    H = jax.hessian(lambda u: -logp(u))(u0)
    return np.asarray(H, dtype=np.float64), u0


def test_linear_curvature_matches_exact_hessian_projection(monkeypatch):
    """Linear + Gaussian: S equals V^T H V exactly and bounds the Schur
    complement from above (Rayleigh-Ritz), with PSF and GMRF coupling."""
    model, obs, sps, _ = _linear_fixture(monkeypatch, eps=0.3,
                                         sigma_x=1.0, sigma_s=1.0)
    sp = SpatialPriorSet([GMRFPrior(smoothing={"a": 3.0})])
    _, _, info = _estimate(model, obs, sps, spatial_priors=sp)
    sc = info["shared_coupling"]

    H, _ = _exact_hessian(model, obs, sps, sp)
    V = _directions(sc, H.shape[0], info["pixel_block_indices"])
    expected = V.T @ H @ V
    scale = np.abs(expected).max()

    np.testing.assert_allclose(sc["S"], expected, rtol=0, atol=2e-4 * scale)
    assert sc["prior_clipped_eigenvalue_sum"] <= 1e-6 * scale
    S_true = _schur(H, np.asarray(sc["shared_indices"]))
    assert np.linalg.eigvalsh(sc["S"] - S_true).min() >= -2e-4 * scale


@pytest.mark.filterwarnings("ignore:shared_coupling")
def test_exact_cancellation_survives_psf_and_rebinning(monkeypatch):
    """If h_i = G_i k_i per pixel, K recovers k and the combined-direction
    prediction derivative vanishes after PSF convolution and rebinning."""
    model, obs, sps, K_true = _linear_fixture(monkeypatch, eps=0.0,
                                              sigma_x=1e3, sigma_s=1e3)
    _, _, info = _estimate(model, obs, sps)
    sc = info["shared_coupling"]

    np.testing.assert_allclose(sc["K"], K_true, rtol=1e-3, atol=1e-4)
    assert sc["residual_fraction"].max() < 1e-4
    assert np.all(np.diag(sc["S_data"]) < 1e-6 * np.diag(sc["A_conditional"]))

    # Independent of the estimator's own projection code: dense Jacobian.
    J, _ = _dense_weighted_jacobian(model, obs, sps)
    V = _directions(sc, J.shape[1], info["pixel_block_indices"])
    E = V.copy()
    E[np.asarray(info["pixel_block_indices"]).reshape(-1), :] = 0.0
    assert np.abs(J @ V).max() < 1e-4 * np.abs(J @ E).max()


@pytest.mark.parametrize("weights", ["coherent", "diagonal"])
def test_coupling_improves_conditioning_on_ridge(monkeypatch, weights):
    """On a near-degenerate shared/pixel ridge the coupled transform whitens
    the shared block and cuts the condition number (this fixture only).

    The ridge is kept moderate (cond ~1e5 without coupling) so the smallest
    eigenvalue stays well above float32 rounding of the dense Hessian."""
    model, obs, sps, _ = _linear_fixture(monkeypatch, eps=0.2,
                                         sigma_x=10.0, sigma_s=10.0)
    chol, _, info = _estimate(model, obs, sps, coupling_weights=weights)
    sc = info["shared_coupling"]
    H, u0 = _exact_hessian(model, obs, sps, None)

    def transformed_hessian(**kwargs):
        _, constrain, _ = model.build_log_posterior_fn(
            obs, sps, mass_chol=chol, **kwargs)
        z0 = constrain.u_to_z(u0)
        T = np.asarray(jax.jacfwd(constrain.z_to_u)(z0), dtype=np.float64)
        return T.T @ H @ T

    def cond(A):
        ev = np.linalg.eigvalsh(A)
        return ev[-1] / ev[0]

    A_block = transformed_hessian()
    A_coupled = transformed_hessian(shared_coupling=sc)
    s_idx = np.asarray(sc["shared_indices"])
    np.testing.assert_allclose(A_coupled[np.ix_(s_idx, s_idx)],
                               np.eye(len(s_idx)), atol=1e-2)
    assert cond(A_coupled) < 0.1 * cond(A_block)


def test_coupled_transform_round_trip_gradient_and_posterior(monkeypatch):
    model, obs, sps, _ = _linear_fixture(monkeypatch, eps=0.3,
                                         sigma_x=1.0, sigma_s=1.0)
    chol, _, info = _estimate(model, obs, sps)
    sc = info["shared_coupling"]

    base_logp, _, base_unconstrain = model.build_log_posterior_fn(obs, sps)
    logp, constrain, unconstrain = model.build_log_posterior_fn(
        obs, sps, mass_chol=chol, shared_coupling=sc)

    rng = np.random.default_rng(1)
    theta = jnp.asarray(model.theta + 0.1 * rng.normal(size=model.ndim))
    z = unconstrain(theta)
    u = base_unconstrain(theta)
    np.testing.assert_allclose(constrain(z), theta, atol=1e-5)
    np.testing.assert_allclose(constrain.z_to_u(z), u, atol=1e-5)

    # Linear transform with constant Jacobian (omitted): identical density.
    assert float(logp(z)) == pytest.approx(float(base_logp(u)),
                                           rel=1e-5, abs=1e-4)
    T = np.asarray(jax.jacfwd(constrain.z_to_u)(z), dtype=np.float64)
    grad_u = np.asarray(jax.grad(base_logp)(u), dtype=np.float64)
    grad_z = np.asarray(jax.grad(logp)(z), dtype=np.float64)
    np.testing.assert_allclose(grad_z, T.T @ grad_u, rtol=1e-4,
                               atol=1e-4 * np.abs(grad_u).max())

    # Centered: same density up to the reported constant.
    logp_c, _, unconstrain_c = model.build_log_posterior_fn(
        obs, sps, mass_chol=chol, shared_coupling=sc, u_ref="init")
    value = float(logp_c(unconstrain_c(theta))) + logp_c.lnp_offset
    assert value == pytest.approx(float(base_logp(u)), rel=1e-4, abs=1e-3)


def test_coupling_validation(monkeypatch):
    model, obs, sps, _ = _linear_fixture(monkeypatch, eps=0.3,
                                         sigma_x=1.0, sigma_s=1.0)
    chol, _, info = _estimate(model, obs, sps)
    sc = info["shared_coupling"]

    with pytest.raises(ValueError, match="requires mass_chol"):
        model.build_log_posterior_fn(obs, sps, shared_coupling=sc)
    with pytest.raises(ValueError, match="whiten_gmrf"):
        model.build_log_posterior_fn(obs, sps, mass_chol=chol,
                                     shared_coupling=sc,
                                     whiten_gmrf={"a": 2.0})
    with pytest.raises(ValueError, match="shared_indices"):
        model.build_log_posterior_fn(
            obs, sps, mass_chol=chol,
            shared_coupling=dict(sc, shared_indices=np.asarray(
                sc["shared_indices"])[::-1]))
    with pytest.raises(ValueError, match="lower-triangular"):
        model.build_log_posterior_fn(
            obs, sps, mass_chol=chol,
            shared_coupling=dict(sc, L_S=np.asarray(sc["L_S"])
                                 + np.triu(np.ones((2, 2)), 1)))
    with pytest.raises(ValueError, match="block_param_layout"):
        model.build_log_posterior_fn(
            obs, sps, mass_chol=chol,
            shared_coupling=dict(sc, block_param_layout=[("b", 0),
                                                         ("a", 0)]))


def test_resume_reuses_and_validates_stored_transform():
    chol = np.ones((2, 1, 1), dtype=np.float32)
    sc = {"K": np.zeros((2, 1, 1)), "L_S": np.eye(1),
          "shared_indices": np.array([0]), "block_param_layout": [("a", 0)]}
    warm = {"mass_chol": chol, "shared_coupling": sc, "whiten_gmrf": {}}

    whiten, m, c = _resolve_resume_transforms(warm, None, None, None)
    assert whiten is None and m is chol and c is sc
    # Identical copies are accepted.
    _resolve_resume_transforms(warm, False, chol.copy(), dict(sc))

    with pytest.raises(ValueError, match="mass_chol"):
        _resolve_resume_transforms(warm, None, 2 * chol, None)
    with pytest.raises(ValueError, match="shared_coupling"):
        _resolve_resume_transforms(warm, None, None,
                                   dict(sc, K=np.ones((2, 1, 1))))
    with pytest.raises(ValueError, match="whiten_gmrf"):
        _resolve_resume_transforms(warm, {"a": 1.0}, None, None)
    with pytest.raises(ValueError, match="shared_coupling"):
        _resolve_resume_transforms(dict(warm, shared_coupling=None),
                                   None, None, sc)
    # Warmups from before the transform was recorded pass through unchecked.
    assert _resolve_resume_transforms({"u_ref": None}, None, chol,
                                      None)[1] is chol


# ---------------------------------------------------------------------------
# Nonlinear fixture (legacy SPS path: exp photometry, sigmoid bounds)
# ---------------------------------------------------------------------------

C_DUST = np.array([-0.9, -0.5, -0.2])
# Near-exact ridge in log space: age ~ 0.4 dex of mass + 0.8 x dust.
C_AGE = 0.4 * np.log(10.0) + 0.8 * C_DUST + np.array([0.03, -0.02, 0.01])


class _RidgeSPS:
    wavelengths = WAVES

    def build_theta_batch(self, params):
        dust = jnp.asarray(params["dust"])
        age = jnp.broadcast_to(jnp.asarray(params["age"], dust.dtype),
                               dust.shape)
        return jnp.stack([age, dust], axis=1)

    def log_spectrum_batch(self, theta_batch):
        dt = theta_batch.dtype
        return (theta_batch[:, :1] * jnp.asarray(C_AGE, dt)[None, :]
                + theta_batch[:, 1:2] * jnp.asarray(C_DUST, dt)[None, :])


def _nonlinear_fixture():
    rng = np.random.default_rng(2)
    shared = {
        "zred": {"N": 1, "init": 0.0, "isfree": False},
        "age": {"N": 1, "init": 0.2, "isfree": True,
                "prior": priors.TopHat(mini=-1.0, maxi=1.0)},
    }
    spatial = {
        "logmass": {"N": 1, "init": 0.1 + 0.2 * rng.normal(size=N_PIX),
                    "isfree": True,
                    "prior": priors.Normal(mean=0.0, sigma=1.0)},
        "dust": {"N": 1, "init": 0.3 + 0.2 * rng.normal(size=N_PIX),
                 "isfree": True,
                 "prior": priors.TopHat(mini=-1.0, maxi=2.0)},
    }
    model = JaxSceneModel(shared, spatial, _grid(), verbose=False)
    return model, _observations(sigma=0.05), _RidgeSPS()


def test_nonlinear_curvature_matches_gauss_newton_plus_prior():
    model, obs, sps = _nonlinear_fixture()
    sp = SpatialPriorSet([GMRFPrior(smoothing={"logmass": 2.0})])
    _, _, info = _estimate(model, obs, sps, spatial_priors=sp)
    sc = info["shared_coupling"]

    J, u0 = _dense_weighted_jacobian(model, obs, sps)
    logp, _, _ = model.build_log_posterior_fn(obs, sps, spatial_priors=sp)
    H_prior = np.asarray(jax.hessian(lambda u: -logp.log_prior_u(u))(u0),
                         dtype=np.float64)
    V = _directions(sc, J.shape[1], info["pixel_block_indices"])
    JV = J @ V
    S_data = JV.T @ JV
    S_prior, _ = _psd_clip(V.T @ H_prior @ V)
    scale = np.abs(S_data + S_prior).max()

    np.testing.assert_allclose(sc["S_data"], S_data, rtol=0,
                               atol=1e-4 * scale)
    np.testing.assert_allclose(sc["S"], S_data + S_prior, rtol=0,
                               atol=1e-4 * scale)

    # Every prior piece here is convex in u (Normal / GMRF on an identity
    # bijection, flat TopHat + convex sigmoid -log|J|), so the matching
    # Gauss-Newton + prior matrix is PSD and the Rayleigh-Ritz bound holds.
    GN = J.T @ J + H_prior
    assert np.linalg.eigvalsh(H_prior).min() >= -1e-6 * np.abs(H_prior).max()
    S_true = _schur(GN, np.asarray(sc["shared_indices"]))
    assert np.linalg.eigvalsh(sc["S"] - S_true).min() >= -1e-4 * scale


@pytest.mark.filterwarnings("ignore:shared_coupling")
def test_float32_matches_float64_on_small_fixture():
    if not jax.config.x64_enabled:
        pytest.skip("requires JAX x64 mode")
    model, obs, sps = _nonlinear_fixture()
    out = {dt: _estimate(model, obs, sps, estimation_dtype=dt)[2][
        "shared_coupling"] for dt in ("float32", "float64")}

    ev32 = np.linalg.eigvalsh(out["float32"]["S"])
    ev64 = np.linalg.eigvalsh(out["float64"]["S"])
    np.testing.assert_allclose(ev32, ev64, rtol=1e-3)  # incl. the weakest
    np.testing.assert_allclose(out["float32"]["K"], out["float64"]["K"],
                               rtol=1e-3, atol=1e-5)
