"""SSPStars and the SFH families on small synthetic FSPS-format tables (no FSPS needed)."""

import numpy as np
import pytest

from spased.spectral import data
from spased.spectral.base import SpectralModel
from spased.spectral.ssp import SSPStars, zinterp_weights, mdf_weights
from spased.spectral.sfh import (ContinuityBins, DirichletBins, ConstantSFH,
                                 DelayedTauSFH, ExponentialSFH, BurstSFH,
                                 DoublePowerLawSFH, LogNormalSFH, BinnedSFH,
                                 age_grid_weights, zred_to_agebins, window_sfrs)
from spased.models.transforms import logsfr_ratios_to_masses, zfrac_to_masses

NODES = np.array([-1.0, -0.5, 0.0])
AGEBINS = np.array([[0.0, 7.4772], [7.4772, 8.5], [8.5, 9.9]])
WAVE = np.logspace(2.5, 6, 120)
LOGAGE = np.linspace(5.5, 10.1, 40)


@pytest.fixture
def tables(tmp_path, monkeypatch):
    monkeypatch.setenv("SPASED_DATA", str(tmp_path))
    rng = np.random.default_rng(1)
    nz, nb, nw = len(NODES), len(AGEBINS), len(WAVE)
    young = rng.uniform(0.5, 2.0, (nz, nb, nw)) * 1e-3
    young[:, 1:] = 0.0                              # only the first bin straddles t_esc
    old = rng.uniform(0.5, 2.0, (nz, nb, nw)) * 1e-3
    data.save_table(data.table_path("fsps_bins", "toy"),
                    dict(wave=WAVE, logzsol=NODES, agebins=AGEBINS, zred=np.float64(0.5),
                         t_esc_yr=np.float64(1e7), lnu_young=young, lnu_old=old,
                         mass_surviving=rng.uniform(0.5, 1.0, (nz, nb)),
                         lbol=rng.uniform(1, 10, (nz, nb))),
                    {"schema": {"name": "fsps_bin_basis", "version": 1}, "imf_type": 1})
    na = len(LOGAGE)
    data.save_table(data.table_path("fsps_ssp", "toy"),
                    dict(wave=WAVE, logzsol=NODES, logage=LOGAGE,
                         lnu=rng.uniform(0.5, 2.0, (nz, na, nw)) * 1e-3,
                         mass_surviving=rng.uniform(0.5, 1.0, (nz, na)),
                         lbol=rng.uniform(1, 10, (nz, na)),
                         log_qh=rng.uniform(40, 47, (nz, na))),
                    {"schema": {"name": "fsps_ssp_grid", "version": 1}, "imf_type": 1})
    return {"young": young, "old": old}


def _channels(sm, params, n_pix):
    out = sm.evaluate(params, n_pix=n_pix, return_channels=True)
    return {k: np.exp(np.asarray(v)) for k, v in out.channels.items()}, out


def test_bins_matches_explicit_sum(tables):
    sm = SpectralModel([SSPStars("toy", basis="bins")])
    r = np.array([[0.3, -0.2], [-1.0, 0.8]])
    logz = np.array([-0.5, -0.2])
    params = dict(logmass=np.array([9.0, 10.0]), logzsol=logz, logsfr_ratios=r.ravel(),
                  zred=0.5)
    ch, out = _channels(sm, params, 2)
    for k in range(2):
        m = logsfr_ratios_to_masses(logmass=params["logmass"][k], logsfr_ratios=r[k],
                                    agebins=AGEBINS)
        w = zinterp_weights(logz[k:k + 1], NODES, np)[0]
        for name, key in (("stellar_young", "young"), ("stellar_old", "old")):
            ref = np.einsum("z,b,zbw->w", w, m, tables[key])
            np.testing.assert_allclose(ch[name][k], ref, rtol=1e-5)
    total = ch["stellar_young"] + ch["stellar_old"]
    np.testing.assert_allclose(np.asarray(out.lnu), total, rtol=1e-5)


def test_zinterp_is_fsps_rule():
    w = zinterp_weights(np.array([-1.0, -0.75, 0.0, 0.25, -1.5]), NODES, np)
    np.testing.assert_allclose(w[0], [1, 0, 0])
    np.testing.assert_allclose(w[1], [0.5, 0.5, 0])
    np.testing.assert_allclose(w[2], [0, 0, 1])
    np.testing.assert_allclose(w[3], [0, -0.5, 1.5])      # extrapolates like ztinterp
    np.testing.assert_allclose(w[4], [2.0, -1.0, 0])
    np.testing.assert_allclose(w.sum(axis=1), 1.0)


def test_mdf_tends_to_node():
    w = mdf_weights(np.array([-0.5]), np.array([1e-3]), NODES, np)
    np.testing.assert_allclose(w[0], [0, 1, 0], atol=1e-12)


def test_dirichlet_matches_prospector():
    sfh = DirichletBins(nbins=3)
    z = np.array([[0.3, 0.7]])
    frac = sfh.fractions({"z_fraction": z}, AGEBINS, np)[0]
    ref = zfrac_to_masses(total_mass=1.0, z_fraction=z[0], agebins=AGEBINS)
    np.testing.assert_allclose(frac, ref, rtol=1e-10)


def test_continuity_fractions_sum_to_one():
    frac = ContinuityBins(3).fractions({"logsfr_ratios": np.array([[1.0, -2.0]])}, AGEBINS, np)
    np.testing.assert_allclose(frac.sum(), 1.0)


def test_bins_zred_mismatch_raises(tables):
    sm = SpectralModel([SSPStars("toy", basis="bins")])
    with pytest.raises(ValueError, match="zred"):
        sm.evaluate(dict(logmass=9.0, logzsol=0.0, logsfr_ratios=[0.0, 0.0], zred=0.7),
                    n_pix=1)


def test_parametric_needs_ssp_basis(tables):
    with pytest.raises(ValueError, match="BinSFH"):
        SSPStars("toy", basis="bins", sfh=DelayedTauSFH())
    with pytest.raises(ValueError, match="ParametricSFH"):
        SSPStars("toy", basis="ssp")


def _brute_age_fractions(sfr, t_max):
    """Mass per SSP age by brute-force integration on a very fine grid."""
    t = np.concatenate([[0.0], np.logspace(3, np.log10(t_max), 200000)])
    s = sfr(t)
    lt = np.log10(np.clip(t, 10**LOGAGE[0], 10**LOGAGE[-1]))
    i = np.clip(np.searchsorted(LOGAGE, lt, side="right") - 1, 0, len(LOGAGE) - 2)
    f = np.clip((lt - LOGAGE[i]) / (LOGAGE[i + 1] - LOGAGE[i]), 0, 1)
    dm = np.zeros_like(t)
    dm[1:] = 0.5 * (s[1:] + s[:-1]) * np.diff(t)   # mass in (t_{k-1}, t_k], assigned to t_k
    out = np.zeros(len(LOGAGE))
    np.add.at(out, i, dm * (1 - f))
    np.add.at(out, i + 1, dm * f)
    return out / out.sum()


@pytest.mark.parametrize("sfh, p, sfr", [
    (ConstantSFH(), {"tage": np.array([2.0])}, lambda t: (t <= 2e9) * 1.0),
    (DelayedTauSFH(), {"tage": np.array([5.0]), "tau": np.array([1.5])},
     lambda t: np.clip(5e9 - t, 0, None) * np.exp(-np.clip(5e9 - t, 0, None) / 1.5e9) * (t <= 5e9)),
    (ExponentialSFH(), {"tage": np.array([3.0]), "tau": np.array([0.5])},
     lambda t: np.exp(-(3e9 - t) / 0.5e9) * (t <= 3e9)),
])
def test_parametric_age_fractions(sfh, p, sfr):
    sfh.bind(LOGAGE)
    t, tw, H, W = age_grid_weights(LOGAGE, n_t=6000)
    frac, sfr_y = sfh.weights(p, t, H, W, 1.3e10, np)
    ref = _brute_age_fractions(sfr, 10**LOGAGE[-1])
    np.testing.assert_allclose(frac.sum(), 1.0, rtol=1e-6)
    np.testing.assert_allclose(frac[0], ref, atol=2e-3)


def test_constant_sfr_young():
    sfh = ConstantSFH()
    sfh.bind(LOGAGE)
    t, tw, H, W = age_grid_weights(LOGAGE)
    _, sfr_y = sfh.weights({"tage": np.array([1.0])}, t, H, W, 1.3e10, np)
    # the step at tage costs ~half a grid interval (0.2% at 1 Gyr) in the normalisation
    np.testing.assert_allclose(sfr_y[0], [1e-9, 1e-9], rtol=5e-3)


def test_burst_weights_at_node():
    sfh = BurstSFH()
    sfh.bind(LOGAGE)
    w, sfr_y = sfh.weights({"burst_logage": np.array([LOGAGE[5], 6.5])}, None, None, None,
                           1.3e10, np)
    assert w[0, 5] == pytest.approx(1.0)
    assert sfr_y[1, 0] == pytest.approx(1e-7)
    np.testing.assert_allclose(w.sum(axis=1), 1.0)


@pytest.mark.parametrize("sfh, p", [
    (DoublePowerLawSFH(), {"dpl_tau": np.array([4.0]), "dpl_alpha": np.array([3.0]),
                           "dpl_beta": np.array([2.0])}),
    (LogNormalSFH(), {"lognorm_t0": np.array([1.5]), "lognorm_tau": np.array([0.4])}),
])
def test_cosmic_time_sfhs_normalised(sfh, p):
    sfh.bind(LOGAGE)
    t, tw, H, W = age_grid_weights(LOGAGE)
    frac, _ = sfh.weights(p, t, H, W, 1.0e10, np)
    assert np.all(frac >= 0)
    np.testing.assert_allclose(frac.sum(), 1.0, rtol=1e-6)
    older = np.arange(len(LOGAGE)) > np.searchsorted(LOGAGE, 10.0)   # nothing before the Big Bang
    assert frac[0, older].sum() < 1e-6


def test_ssp_mode_evaluates_and_splits(tables):
    sm = SpectralModel([SSPStars("toy", basis="ssp", sfh=DelayedTauSFH())])
    params = dict(logmass=10.0, logzsol=-0.3, tage=4.0, tau=1.0, zred=0.2)
    ch, out = _channels(sm, params, 1)
    assert np.all(ch["stellar_young"] >= 0) and np.all(ch["stellar_old"] > 0)
    q = out.quantities
    assert np.isfinite(np.asarray(q["stellar.Q_H"])).all()
    assert np.asarray(q["stellar.sfr_young"]).shape == (1, 2)


def test_ssp_young_old_split_matches_explicit_sum(tables):
    """The age-split basis products equal the dense sum over (Z, age)."""
    sm = SpectralModel([SSPStars("toy", basis="ssp", sfh=DelayedTauSFH())])
    st = sm.components[0]
    params = dict(logmass=np.array([9.5, 10.0]), logzsol=np.array([-0.3, -0.8]),
                  tage=np.array([0.5, 6.0]), tau=np.array([0.3, 2.0]), zred=0.2)
    ch, _ = _channels(sm, params, 2)
    from spased.spectral.cosmology import age_of_universe_yr
    frac, _ = st.sfh.weights(params, st._t, st._H, st._W,
                             age_of_universe_yr(0.2, xp=np), np)
    zw = zinterp_weights(params["logzsol"], NODES, np)
    basis = st._basis_a.reshape(len(NODES), len(LOGAGE), -1).astype(float)
    mass = 10**params["logmass"]
    young = st._young_mask > 0
    ref_y = np.einsum("pz,pa,zaw->pw", zw, frac * young, basis) * mass[:, None]
    ref_o = np.einsum("pz,pa,zaw->pw", zw, frac * ~young, basis) * mass[:, None]
    np.testing.assert_allclose(ch["stellar_young"], ref_y, rtol=1e-4, atol=1e-30)
    np.testing.assert_allclose(ch["stellar_old"], ref_o, rtol=1e-4)


def test_numpy_jax_and_gradients(tables):
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    sm = SpectralModel([SSPStars("toy", basis="ssp", sfh=DelayedTauSFH())])
    params = dict(logmass=10.0, logzsol=-0.3, tage=4.0, tau=1.0, zred=0.2)
    a = np.asarray(sm.evaluate(params, n_pix=1).lnu)
    b = np.asarray(sm.evaluate({k: jnp.asarray(v) for k, v in params.items()},
                               n_pix=1, xp=jnp).lnu)
    np.testing.assert_allclose(a, b, rtol=2e-4)

    def f(x):
        p = dict(params, logzsol=x[0], tage=x[1], tau=x[2])
        return jnp.sum(jnp.log(sm.evaluate(p, n_pix=1, xp=jnp).lnu))
    g = jax.grad(f)(jnp.array([-0.3, 4.0, 1.0]))
    assert np.all(np.isfinite(np.asarray(g)))


def test_binned_fixed_bins_match_brute_force():
    sfh = BinnedSFH(agebins=AGEBINS, bins=ContinuityBins(3))
    sfh.bind(LOGAGE)
    r = np.array([0.5, -0.3])
    frac, sfr_y = sfh.weights({"logsfr_ratios": r[None, :]}, None, None, None, 1.3e10, np)
    m = logsfr_ratios_to_masses(logmass=0.0, logsfr_ratios=r, agebins=AGEBINS)
    lo = np.where(AGEBINS[:, 0] <= 0, 0.0, 10**AGEBINS[:, 0])
    hi = 10**AGEBINS[:, 1]
    sfr = m / (hi - lo)

    def sfr_fn(t):
        out = np.zeros_like(t)
        for k in range(len(sfr)):
            out = np.where((t >= lo[k]) & (t < hi[k]), sfr[k], out)
        return out
    ref = _brute_age_fractions(sfr_fn, 10**LOGAGE[-1])
    np.testing.assert_allclose(frac[0], ref, atol=2e-4)
    np.testing.assert_allclose(frac.sum(), 1.0, rtol=1e-10)
    np.testing.assert_allclose(sfr_y[0], window_sfrs(np.log(sfr)[None, :], AGEBINS)[0],
                               rtol=1e-3)


def test_bin_sfr_young_is_linear_and_keeps_empty_bins_at_zero():
    """Young-window SFRs come straight from the linear bin SFRs: an empty bin
    gives exactly 0 (not a 1e-30 floor through log/exp), positive bins match
    the log route, and second derivatives are finite at an empty bin."""
    from spased.spectral.sfh import window_sfrs_linear
    sfr = np.array([[2.0, 0.5, 0.1]])
    np.testing.assert_allclose(window_sfrs_linear(sfr, AGEBINS),
                               window_sfrs(np.log(sfr), AGEBINS), rtol=1e-12)
    sfh = BinnedSFH(agebins=AGEBINS, bins=DirichletBins(3))
    sfh.bind(LOGAGE)
    p = {"z_fraction": np.array([[1.0, 0.5]])}             # youngest bin empty
    _, sfr_y = sfh.weights(p, None, None, None, 1.3e10, np)
    assert sfr_y[0, 0] == 0.0
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    def total(z):
        _, s = sfh.weights({"z_fraction": z[None, :]}, None, None, None, 1.3e10, jnp)
        return jnp.sum(s)
    h = jax.hessian(total)(jnp.array([1.0, 0.5]))
    assert np.all(np.isfinite(np.asarray(h)))


def test_binned_zred_bins_and_dirichlet():
    sfh = BinnedSFH("zred", bins=DirichletBins(4))
    sfh.bind(LOGAGE)
    p = {"z_fraction": np.array([[0.4, 0.6, 0.5]]), "zred": np.float64(1.0)}
    np.testing.assert_allclose(sfh.edges(p, np), zred_to_agebins(1.0, 4))
    frac, _ = sfh.weights(p, None, None, None, 5.9e9, np)
    np.testing.assert_allclose(frac.sum(), 1.0, rtol=1e-10)
    # SSPs beyond the node that brackets the oldest edge get nothing
    older = np.arange(len(LOGAGE)) > np.searchsorted(LOGAGE, zred_to_agebins(1.0, 4)[-1, 1])
    assert frac[0, older].sum() < 1e-10


def test_binned_in_ssp_stars_free_zred(tables):
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    sm = SpectralModel([SSPStars("toy", basis="ssp", sfh=BinnedSFH("zred", nbins=4))])
    params = dict(logmass=10.0, logzsol=-0.3, logsfr_ratios=np.array([0.2, -0.1, 0.3]),
                  zred=1.0)
    a = np.asarray(sm.evaluate(params, n_pix=1).lnu)
    b = np.asarray(sm.evaluate({k: jnp.asarray(v) for k, v in params.items()},
                               n_pix=1, xp=jnp).lnu)
    np.testing.assert_allclose(a, b, rtol=5e-4)

    def f(x):
        p = dict(params, zred=x[0], logsfr_ratios=x[1:])
        return jnp.sum(jnp.log(sm.evaluate(p, n_pix=1, xp=jnp).lnu))
    g = jax.grad(f)(jnp.array([1.0, 0.2, -0.1, 0.3]))
    assert np.all(np.isfinite(np.asarray(g))) and float(g[0]) != 0.0


def test_restrict_wave_matches_full_model(tables):
    """A restricted copy reproduces the full stellar spectrum on its range
    and leaves the original model untouched."""
    sm = SpectralModel([SSPStars("toy", basis="ssp", sfh=DelayedTauSFH())])
    n_full = len(sm.wave)
    fit = sm.restrict_wave(1000.0, 2e4)
    assert len(sm.wave) == n_full and len(fit.wave) < n_full
    assert fit.wave.min() >= 1000.0 and fit.wave.max() <= 2e4
    params = dict(logmass=10.0, logzsol=-0.3, tage=4.0, tau=1.0, zred=0.2)
    full = np.asarray(sm.evaluate(params, n_pix=1).lnu)
    part = np.asarray(fit.evaluate(params, n_pix=1).lnu)
    keep = (sm.wave >= 1000.0) & (sm.wave <= 2e4)
    np.testing.assert_allclose(part, full[:, keep], rtol=1e-5)


def test_trimmed_grid_refused_by_grid_integrating_components(tables):
    from spased.spectral.base import param_quantity
    from spased.spectral.dust_emission import ModifiedBlackbody
    stars = SSPStars("toy", basis="ssp", sfh=DelayedTauSFH(), wave_range=(1000.0, 2e4))
    with pytest.raises(ValueError, match="trimmed"):
        SpectralModel([stars, param_quantity("L_absorbed", "labs"), ModifiedBlackbody()])
    # the untrimmed grid is accepted
    SpectralModel([SSPStars("toy", basis="ssp", sfh=DelayedTauSFH()),
                   param_quantity("L_absorbed", "labs"), ModifiedBlackbody()])


def test_scene_fit_grid_is_trimmed_and_photometry_unchanged(tables):
    """The scene model fits on the filters' rest-frame range (trimmed copy of
    the spectral model) and predicts the same images as on the full grid."""
    pytest.importorskip("jax")
    pytest.importorskip("sedpy")
    from spased.models import JaxSceneModel, PixelGrid, priors
    from spased.observation.image_observation import ImageObservation
    sm = SpectralModel([SSPStars("toy", basis="ssp", sfh=DelayedTauSFH())])
    shared, spatial = sm.scene_configs(
        spatial=["logmass"], free={"logmass": priors.TopHat(mini=6, maxi=12)},
        init={"logmass": np.linspace(8.5, 9.5, 9), "zred": 0.3, "logzsol": -0.3})
    grid = PixelGrid(3, 3, 0.1)
    psf = np.zeros((3, 3))
    psf[1, 1] = 1.0
    obs = [ImageObservation(np.zeros((3, 3)), np.ones((3, 3)), np.zeros((3, 3), bool),
                            f, psf, 0.1, 0.1) for f in ("sdss_g0", "sdss_r0", "sdss_i0")]
    model = JaxSceneModel(shared, spatial, grid, verbose=False)
    trimmed, _ = model.predict(model.theta, obs, sps=sm)
    fit_sps = model._combined_filter_matrix.fit_sps
    assert fit_sps is not None and len(fit_sps.wave) < len(sm.wave)
    model.trim_wavelengths = False
    full, _ = model.predict(model.theta, obs, sps=sm)
    assert model._combined_filter_matrix.fit_sps is None
    for a, b in zip(trimmed, full):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-3)
