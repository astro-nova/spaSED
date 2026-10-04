"""Flux-level sampling coordinate for amplitude parameters (amplitude_map)."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("sedpy")
import jax.numpy as jnp

from spased.spectral import data
from spased.spectral.base import SpectralModel
from spased.spectral.ssp import SSPStars
from spased.spectral.sfh import DelayedTauSFH
from spased.spectral import DustAttenuation

WAVE = np.logspace(2.5, 6, 400)
NODES = np.array([-1.0, -0.5, 0.0])
LOGAGE = np.linspace(5.5, 10.1, 40)
BANDS = ("sdss_g0", "sdss_r0", "sdss_i0")
SNR = 50.0


def _save_ssp(tmp_path, monkeypatch):
    monkeypatch.setenv("SPASED_DATA", str(tmp_path))
    lw = np.log10(WAVE)[None, None, :]
    age = LOGAGE[None, :, None]
    lnu = ((1 + 0.2 * NODES)[:, None, None]
           * np.exp(-(lw - (3.4 + 0.12 * (age - 8.0)))**2 / 0.6)
           * 10**(-0.4 * (age - 8.0))) * 1e-3
    data.save_table(data.table_path("fsps_ssp", "smooth"),
                    dict(wave=WAVE, logzsol=NODES, logage=LOGAGE, lnu=lnu,
                         mass_surviving=np.full((3, 40), 0.8), lbol=np.ones((3, 40)),
                         log_qh=np.full((3, 40), 45.0)),
                    {"schema": {"name": "fsps_ssp_grid", "version": 1}, "imf_type": 1})


def _scene_from(sm, shared, spatial):
    """3x3 grid, delta PSF, data = the model's own images at SNR 50."""
    from spased.models import JaxSceneModel, PixelGrid
    from spased.observation.image_observation import ImageObservation
    psf = np.zeros((3, 3))
    psf[1, 1] = 1.0
    obs = [ImageObservation(np.full((3, 3), 1e-9), np.full((3, 3), 1e-10),
                            np.zeros((3, 3), bool), f, psf, 0.1, 0.1) for f in BANDS]
    model = JaxSceneModel(shared, spatial, PixelGrid(3, 3, 0.1), verbose=False)
    pred, _ = model.predict(model.theta, obs, sps=sm)
    obs = [ImageObservation(np.asarray(p, dtype=float), np.asarray(p, dtype=float) / SNR,
                            np.zeros((3, 3), bool), f, psf, 0.1, 0.1)
           for p, f in zip(pred, BANDS)]
    return model, obs, sm


@pytest.fixture
def scene(tmp_path, monkeypatch):
    from spased.models import priors
    _save_ssp(tmp_path, monkeypatch)
    sm = SpectralModel([SSPStars("smooth", basis="ssp", sfh=DelayedTauSFH()),
                        DustAttenuation("calzetti")])
    shared, spatial = sm.scene_configs(
        spatial=["logmass", "tage", "tau", "logzsol", "dust2"],
        free={"logmass": priors.TopHat(mini=6, maxi=12),
              "tage": priors.TopHat(mini=0.1, maxi=8.0),
              "tau": priors.TopHat(mini=0.1, maxi=10.0),
              "logzsol": priors.TopHat(mini=-1.0, maxi=0.0),
              "dust2": priors.TopHat(mini=0.0, maxi=2.0)},
        init={"logmass": np.linspace(8.5, 9.5, 9), "tage": 3.0, "tau": 1.0,
              "logzsol": -0.5, "dust2": 0.3, "zred": 0.3})
    return _scene_from(sm, shared, spatial)


def _mapped(model, obs, sm, beta=1.0, shared="reference"):
    from spased.models.amplitude_map import build_amplitude_map
    amap = build_amplitude_map(obs, model, sm, beta=beta, shared=shared, verbose=False)
    return amap, model.build_log_posterior_fn(obs, sm, amplitude_map=amap)


def test_declared_amplitudes(scene):
    from spased.spectral.agn import AGNDisk, AGNBroadLines
    _, _, sm = scene
    assert sm.amplitude_parameters()["logmass"] == "log10"
    sm_agn = SpectralModel([AGNDisk(normalization="absolute", template="powerlaw"),
                            AGNBroadLines(normalization="disk")], wave=WAVE)
    # a ratio to another amplitude is not an amplitude
    assert dict(sm_agn.amplitude_parameters()) == {"log_lagn_5500": "log10"}


@pytest.mark.parametrize("shared", ["reference", "current"])
def test_amplitude_map_is_an_exact_change_of_variables(scene, shared):
    """Round trips both ways, the log-Jacobian equals log|det d theta/d u| of
    the whole (triangular) map, gradients stay finite at extreme coordinates."""
    model, obs, sm = scene
    amap, (lp, con, unc) = _mapped(model, obs, sm, shared=shared)
    assert amap["names"] == ["logmass"]
    lo, hi = model.layout.bounds()
    idx = np.arange(model.ndim)[model.layout.theta_index["logmass"]]
    rng = np.random.default_rng(0)
    thetas = lo + (hi - lo) * rng.uniform(0.02, 0.98, size=(4, model.ndim))
    thetas[0] = model.theta
    for th in thetas:
        u = unc(jnp.asarray(th, dtype=jnp.float32))
        back = np.asarray(con(u), dtype=float)
        assert np.all(np.abs(back - th) <= 2e-4 * (hi - lo)), np.abs(back - th).max()
        J = np.asarray(jax.jacfwd(con)(u), dtype=np.float64)
        sign, logdet = np.linalg.slogdet(J)
        assert sign > 0
        assert abs(logdet - float(lp.log_det_jacobian_u(u))) < 1e-2 * max(1.0, abs(logdet))
        assert np.all(np.isfinite(np.asarray(jax.grad(lp)(u))))
        # the implicit (custom_jvp) derivative of the inverse vs finite differences
        d = jnp.asarray(rng.normal(size=model.ndim), dtype=jnp.float32)
        _, jv = jax.jvp(con, (u,), (d,))
        h = 1e-2
        fd = (np.asarray(con(u + h * d), dtype=float)
              - np.asarray(con(u - h * d), dtype=float)) / (2 * h)
        jv = np.asarray(jv, dtype=float)
        assert np.all(np.abs(fd - jv) <= 2e-2 * np.abs(jv).max() + 1e-3), np.abs(fd - jv).max()
    # sampler coordinates far out on either side map inside the box and back.
    # Round trip only where float32 resolves theta from the bounds: y beyond
    # the flux level reachable inside the box (or far below the noise) needs
    # |v| >> 16, where the bare sigmoid saturates too and theta is the bound.
    u = jnp.asarray(rng.normal(scale=2.0, size=model.ndim), dtype=jnp.float32)
    n_checked = 0
    for y in (-40.0, -5.0, 0.0, 5.0, 300.0, 3e4):
        uy = u.at[jnp.asarray(idx)].set(y)
        th = np.asarray(con(uy), dtype=float)
        assert np.all((th >= lo) & (th <= hi))
        assert np.all(np.isfinite(np.asarray(jax.grad(lp)(uy))))
        t = (th[idx] - lo[idx]) / (hi[idx] - lo[idx])
        ok = (t > 1e-3) & (t < 1 - 1e-3)
        back = np.asarray(unc(jnp.asarray(th, dtype=jnp.float32)))[idx]
        np.testing.assert_allclose(back[ok], y, rtol=1e-4, atol=1e-3)
        n_checked += int(ok.sum())
    assert n_checked >= 3 * len(idx)


@pytest.mark.parametrize("beta", [1.0, 0.01])
def test_coordinate_is_the_flux_level_with_unit_curvature(scene, beta):
    """At the data, y - v is each pixel's flux in noise units (sqrt(beta) x
    SNR x sqrt(n_band) here) and the tempered likelihood has curvature ~1
    along y; along the bare logmass coordinate it is 1e2-1e5 times larger."""
    model, obs, sm = scene
    _, (lp, _, unc) = _mapped(model, obs, sm, beta=beta)
    lp_bare, _, unc_bare = model.build_log_posterior_fn(obs, sm)
    th = jnp.asarray(model.theta, dtype=jnp.float32)
    idx = np.arange(model.ndim)[model.layout.theta_index["logmass"]]
    a = np.asarray(unc(th) - unc_bare(th))[idx]
    np.testing.assert_allclose(a, np.sqrt(beta * len(BANDS)) * SNR, rtol=1e-2)

    def curvature(fn, u):
        g = jax.grad(fn)
        return np.array([float(jax.jvp(g, (u,), (jnp.zeros_like(u).at[i].set(1.0),))[1][i])
                         for i in idx])

    c = beta * curvature(lp.log_likelihood, unc(th))
    assert np.all((c < -0.9) & (c > -1.01)), c
    c_bare = beta * curvature(lp_bare.log_likelihood, unc_bare(th))
    assert np.all(c_bare < 100 * c), c_bare


def test_tempered_preconditioners_with_conditional_emulator(tmp_path, monkeypatch):
    """AGN host-like model (galaxy-wide SFH, absolute AGN, broad lines) with a
    conditional emulator: preconditioners are built in the mapped coordinates
    per beta, the sampler density is finite and centred, and the frozen
    emulator tables give the same flux level as the exact model."""
    from spased.models import priors, build_photometry_emulator
    from spased.spectral.agn import AGNDisk, AGNBroadLines
    from spased.fitting import build_tempered_preconditioners
    _save_ssp(tmp_path, monkeypatch)
    sm = SpectralModel([SSPStars("smooth", basis="ssp", sfh=DelayedTauSFH()),
                        AGNDisk(normalization="absolute", template="powerlaw"),
                        AGNBroadLines(normalization="disk"),
                        DustAttenuation("calzetti")])
    shared, spatial = sm.scene_configs(
        spatial=["logmass", "logzsol", "dust2", "log_lagn_5500"],
        free={"logmass": priors.TopHat(mini=6, maxi=12),
              "logzsol": priors.TopHat(mini=-1.0, maxi=0.0),
              "dust2": priors.TopHat(mini=0.0, maxi=2.0),
              "log_lagn_5500": priors.TopHat(mini=4.0, maxi=14.0),
              "tage": priors.TopHat(mini=0.1, maxi=8.0),
              "tau": priors.TopHat(mini=0.1, maxi=10.0),
              "log_lhbeta_broad_to_l5500": priors.TopHat(mini=-3.0, maxi=-1.0)},
        init={"logmass": np.linspace(8.5, 9.5, 9), "logzsol": -0.5, "dust2": 0.3,
              "log_lagn_5500": np.linspace(6.0, 9.0, 9), "tage": 3.0, "tau": 1.0,
              "log_lhbeta_broad_to_l5500": -2.0, "zred": 0.3})
    model, obs, sm = _scene_from(sm, shared, spatial)
    # stars depend on 4 parameters (2 galaxy-wide); max_auto_axes=2 makes
    # their term conditional (a per-pixel table rebuilt at the shared values)
    emu = build_photometry_emulator(model, obs, sm, n_nodes=24, max_auto_axes=2,
                                    stellar="axes", verbose=False)
    assert any(t.get("conditional") for t in emu.terms)

    from spased.models.amplitude_map import build_amplitude_map
    th = jnp.asarray(model.theta, dtype=jnp.float32)
    _, _, unc_bare = model.build_log_posterior_fn(obs, sm)
    for shared in ("reference", "current"):
        amap = build_amplitude_map(obs, model, sm, shared=shared, verbose=False)
        assert amap["names"] == ["logmass", "log_lagn_5500"]
        model.emulator = None
        _, _, unc_exact = model.build_log_posterior_fn(obs, sm, amplitude_map=amap)
        model.emulator = emu
        lp_emu, con_emu, unc_emu = model.build_log_posterior_fn(obs, sm, amplitude_map=amap)
        a_exact = np.asarray(unc_exact(th) - unc_bare(th))
        a_emu = np.asarray(unc_emu(th) - unc_bare(th))
        np.testing.assert_allclose(a_emu, a_exact, rtol=2e-2, atol=1e-3)
        # "current": the likelihood reuses the tables the scale evaluated
        u = unc_emu(th) + 0.1
        ll = float(lp_emu.log_likelihood(u))
        ll_direct = float(lp_emu.physical.log_likelihood(con_emu(u)))
        assert abs(ll - ll_direct) <= 1e-4 * max(1.0, abs(ll_direct)), (ll, ll_direct)
        a, b = lp_emu.log_prior_and_likelihood(u)
        np.testing.assert_allclose([float(a), float(b)],
                                   [float(lp_emu.log_prior(u)), ll], rtol=1e-5, atol=1e-4)
        assert np.all(np.isfinite(np.asarray(jax.grad(lp_emu)(u))))

    pcs = build_tempered_preconditioners(obs, model, sm, betas=(1.0, 0.01), patch=2,
                                         verbose=0)
    assert [p["amplitude_map"]["beta"] for p in pcs] == [1.0, 0.01]
    for pc in pcs:
        lp, con, _ = model.build_log_posterior_fn(
            obs, sm, mass_chol=pc["mass_chol"], shared_coupling=pc["shared_coupling"],
            coarse_correction=pc["coarse_correction"], amplitude_map=pc["amplitude_map"],
            u_ref="init")
        z0 = jnp.zeros(model.ndim, dtype=jnp.float32)
        assert abs(float(lp(z0))) < 1e-2
        np.testing.assert_allclose(np.asarray(con(z0)), model.theta, rtol=1e-4, atol=1e-4)
        assert np.all(np.isfinite(np.asarray(jax.grad(lp)(z0))))
    model.emulator = None


def test_gauss_newton_curvature(scene):
    """``weighted_predictions`` gives J^T W J; at zero residual (the scene's
    data are its own predictions) Gauss-Newton + prior equals the exact
    Hessian, so the two coarse corrections agree; the stored S is
    regularized."""
    from spased.fitting import estimate_gn_block_diag_imm_fast, estimate_coarse_correction
    from spased.fitting.jax_sampling import _gn_matvecs
    model, obs, sm = scene
    lp, _, _ = model.build_log_posterior_fn(obs, sm, u_ref="init")
    like, prior, _ = _gn_matvecs(lp, 1.0)
    z0 = jnp.zeros(model.ndim, dtype=jnp.float32)

    def wp_flat(z):
        return jnp.concatenate([p.ravel() for p in lp.weighted_predictions(z)])

    J = np.asarray(jax.jacfwd(wp_flat)(z0), dtype=np.float64)
    v = np.random.default_rng(1).normal(size=model.ndim)
    gn = np.asarray(like(z0, jnp.asarray(v, dtype=jnp.float32)), dtype=np.float64)
    ref = J.T @ (J @ v)
    assert np.linalg.norm(gn - ref) <= 1e-3 * np.linalg.norm(ref)
    hv = np.asarray(jax.jvp(jax.grad(lambda z: -lp(z)), (z0,),
                            (jnp.asarray(v, dtype=jnp.float32),))[1], dtype=np.float64)
    pv = np.asarray(prior(z0, jnp.asarray(v, dtype=jnp.float32)), dtype=np.float64)
    assert np.linalg.norm(gn + pv - hv) <= 1e-2 * np.linalg.norm(hv)

    mc = estimate_gn_block_diag_imm_fast(obs, model, sm, verbose=False)[0]
    cc_e = estimate_coarse_correction(obs, model, sm, mass_chol=mc, patch=2, verbose=0)
    cc_g = estimate_coarse_correction(obs, model, sm, mass_chol=mc, patch=2,
                                      curvature="gauss-newton", verbose=0)
    assert cc_g["curvature"] == "gauss-newton"
    assert (np.linalg.norm(cc_g["S_raw"] - cc_e["S_raw"])
            <= 2e-2 * np.linalg.norm(cc_e["S_raw"]))
    for cc in (cc_e, cc_g):
        assert np.all(cc["eigenvalues_used"] >= cc["eig_floor"] * (1 - 1e-9))
        np.testing.assert_allclose(np.linalg.eigvalsh(cc["S"]),
                                   np.sort(cc["eigenvalues_used"]), rtol=1e-6, atol=1e-9)
