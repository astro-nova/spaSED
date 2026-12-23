"""Ages and SFRs of any SFH (SSPStars methods and the named quantities built on them), on a synthetic SSP table: against
direct integration, the light that weights, sums over the galaxy, and what a sampler records."""
import pickle

import numpy as np
import pytest
from scipy.integrate import quad

pytest.importorskip("sedpy")
from toy_scene import WAVE, LOGAGE, NODES, make_toy_scene                      # noqa: E402
from spased.spectral import (SSPStars, ParametricSFH, DelayedTauSFH, ExponentialSFH, ConstantSFH, BurstSFH,   # noqa: E402
                             DoublePowerLawSFH, LogNormalSFH, BinnedSFH, ContinuityBins, data)
from spased.utils.cosmology import age_of_universe_yr                          # noqa: E402

Z = 0.3
T_UNIV = float(age_of_universe_yr(Z)) / 1e9


@pytest.fixture
def table(tmp_path, monkeypatch):
    make_toy_scene(tmp_path, monkeypatch, ["logmass"])
    return "smooth"


def _dpl(t):
    return 1.0 / ((t / 3.0)**2.0 + (t / 3.0)**-1.0)


# the SFR against the time since its start [Gyr], and when it started
HISTORIES = {
    "delayed": (DelayedTauSFH, {"tage": 3.0, "tau": 1.0}, lambda t: t * np.exp(-t), 3.0),
    "delayed, older than the universe": (DelayedTauSFH, {"tage": 30.0, "tau": 2.0}, lambda t: t * np.exp(-t / 2.0), T_UNIV),
    "exponential": (ExponentialSFH, {"tage": 3.0, "tau": 1.0}, lambda t: np.exp(-t), 3.0),
    "constant": (ConstantSFH, {"tage": 2.0}, lambda t: 1.0, 2.0),
    "double power law": (DoublePowerLawSFH, {"dpl_tau": 3.0, "dpl_alpha": 2.0, "dpl_beta": 1.0}, _dpl, T_UNIV),
    "log-normal": (LogNormalSFH, {"lognorm_t0": 1.5, "lognorm_tau": 0.5},
                   lambda t: np.exp(-(np.log(t) - 1.5)**2 / 0.5) / t, T_UNIV),
}


@pytest.mark.parametrize("name", HISTORIES)
def test_ages_and_sfr_against_direct_integration(table, name):
    cls, p, sfr, start = HISTORIES[name]
    stars = SSPStars(table, basis="ssp", sfh=cls())
    p = dict(p, logmass=np.array([10.0, 9.0]), logzsol=-0.5, zred=Z)
    mass = quad(sfr, 1e-12, start, limit=200)[0]
    age = quad(lambda t: (start - t) * sfr(t), 1e-12, start, limit=200)[0] / mass
    np.testing.assert_allclose(stars.mass_weighted_age(p), age, rtol=3e-3)
    windows = [(0.0, 0.1), (0.1, 1.0)]
    want = [quad(sfr, start - b, start - a)[0] / mass / ((b - a) * 1e9) for a, b in windows]
    # 1%: an SFR that starts at its peak falls between two points of the time grid, the one the spectrum uses
    np.testing.assert_allclose(stars.star_formation_history(p, windows), np.outer([1e10, 1e9], want), rtol=1e-2)


def test_a_users_history_needs_only_its_sfr(table):
    """A subclass with another SFR must not inherit the delayed-tau formulas."""
    class Rising(DelayedTauSFH):
        def ln_sfr(self, t_lb, p, t_univ, xp):
            t = p["tage"][:, None] * 1e9 - t_lb
            return xp.where(t >= 0, 2.0 * xp.log(xp.maximum(t, 1.0) / 1e9), -1e4)

    class OnlyWeights(ParametricSFH):
        def weights(self, *a):
            raise NotImplementedError
    p = dict(tage=4.0, tau=1.0, logmass=9.0, logzsol=0.0, zred=Z)
    np.testing.assert_allclose(SSPStars(table, basis="ssp", sfh=Rising()).mass_weighted_age(p), 1.0, rtol=3e-3)   # SFR ~ t^2
    assert not Rising().fast_ages and Rising().has_ages and not OnlyWeights().has_ages


def test_bursts_and_bins(table, tmp_path, monkeypatch):
    burst = SSPStars(table, basis="ssp", sfh=BurstSFH())
    p = dict(burst_logage=np.array([8.0, 9.0]), logmass=9.0, logzsol=0.0, zred=Z)
    np.testing.assert_allclose(burst.mass_weighted_age(p), [0.1, 1.0])
    np.testing.assert_allclose(burst.star_formation_history(p, [(0.0, 0.5)])[:, 0], [2.0, 0.0])
    # constant SFR in two bins, 0-100 Myr and 0.1-1 Gyr; on the SSP grid, then from a table of bin spectra
    bins, p = np.array([[0.0, 8.0], [8.0, 9.0]]), dict(logsfr_ratios=0.0, logmass=9.0, logzsol=-0.25, zred=Z)
    on_ssp = SSPStars(table, basis="ssp", sfh=BinnedSFH(bins, nbins=2))
    shape = (len(NODES), 2, len(WAVE))
    data.save_table(data.table_path("fsps_bins", "two"),
                    dict(wave=WAVE, logzsol=NODES, agebins=bins, zred=np.float64(Z), t_esc_yr=np.float64(1e7),
                         lnu_young=np.ones(shape), lnu_old=np.ones(shape), mass_surviving=np.ones(shape[:2]),
                         lbol=np.ones(shape[:2])), {"schema": {"name": "fsps_bin_basis", "version": 1}, "imf_type": 1})
    from_bins = SSPStars("two", basis="bins", sfh=ContinuityBins(2))
    monkeypatch.setattr(SSPStars, "_ssp_grid_path", lambda self: data.table_path("fsps_ssp", table))
    for stars in (on_ssp, from_bins):
        np.testing.assert_allclose(stars.mass_weighted_age(p), 0.5, rtol=1e-6)
        np.testing.assert_allclose(stars.star_formation_history(p, [(0.0, 0.1), (0.05, 0.2)]), 1.0, rtol=1e-6)
    np.testing.assert_allclose(from_bins.light_weighted_age(p, 5500.0), on_ssp.light_weighted_age(p, 5500.0), rtol=1e-6)


def test_the_light_that_weights(table):
    import astropy.units as u
    stars = SSPStars(table, basis="ssp", sfh=ConstantSFH())
    p = dict(tage=2.0, logmass=9.0, logzsol=-0.5, zred=1.0)
    # by hand: a constant SFR for 2 Gyr, the SSPs' light at one wavelength
    lnu = data.load_table(data.table_path("fsps_ssp", table))[0]["lnu"][1]
    light = np.array([np.interp(5500.0, WAVE, s) for s in lnu])
    t = np.linspace(1e4, 2e9, 200001)
    w = np.interp(np.log10(t), LOGAGE, light)
    np.testing.assert_allclose(stars.light_weighted_age(p, 5500.0), np.sum(w * t) / np.sum(w) / 1e9, rtol=0.01)
    assert stars.light_weighted_age(p, 2000.0)[0] < stars.light_weighted_age(p, 20000.0)[0] < stars.mass_weighted_age(p)[0]
    a = stars.light_weighted_age(p, 5500.0)
    np.testing.assert_allclose(stars.light_weighted_age(p, 0.55 * u.um), a)
    np.testing.assert_allclose(stars.light_weighted_age(p, 11000.0, rest_frame=False), a)
    np.testing.assert_allclose(stars.light_weighted_age(p, "sdss_r0"), stars.light_weighted_age(p, 6180.0), rtol=0.01)
    with pytest.raises(TypeError):
        stars.light_weighted_age(p)
    with pytest.raises(ValueError, match="outside"):
        stars.light_weighted_age(p, 1e8)


def test_quantities_of_a_galaxy(tmp_path, monkeypatch):
    from spased.fitting import light_weighted_age, mass_weighted_age, recent_sfr, pixel_mean, log_luminosity_sum
    from spased.fitting.quantities import default_quantities, evaluate_quantities, resolve_quantities
    model, _, sm = make_toy_scene(tmp_path, monkeypatch, ["logmass", "tage", "tau", "logzsol", "dust2"])
    stars = sm.components[0]
    th = np.stack([model.theta, model.theta])
    th[1, model.theta_index["tage"]] = np.linspace(0.5, 6.0, 9)
    qs = [mass_weighted_age(), recent_sfr(100.0), light_weighted_age(5500.0)]
    assert [q.name for q in qs] == ["mw_age", "log_sfr_100myr", "lw_age_5500A"]
    got = evaluate_quantities(model, qs, th)
    p = {k: np.ravel(v) for k, v in model.layout.unpack(th[1], xp=np).items()}
    M = 10**p["logmass"]
    np.testing.assert_allclose(got[1, 0], np.sum(M * stars.mass_weighted_age(p)) / M.sum())
    np.testing.assert_allclose(10**got[1, 1], stars.star_formation_history(p, [(0.0, 0.1)]).sum(), rtol=1e-6)
    # over the galaxy the pixels count by their light, not their mass
    own = stars._per_pixel(p, 9, lambda q: stars._light_age(q, 5500.0, True))
    np.testing.assert_allclose(got[1, 2], np.sum(own[0] * own[1]) / own[1].sum() / 1e9)
    # by default for any SFH; the slow one is left to the saved samples; the filter is required
    assert {"mw_age", "log_sfr_100myr"} <= {q.name for q in default_quantities(model, verbose=False)}
    assert [q.recorded(model) for q in qs] == [True, True, False]
    stars.sfh = ExponentialSFH()
    stars.sfh.bind(stars.logage)
    assert not mass_weighted_age().recorded(model) and evaluate_quantities(model, qs[:1], th)[0, 0] > got[0, 0]
    with pytest.raises(ValueError, match="filter or wavelength"):
        resolve_quantities(model, ["lw_age"])
    # a configuration holding quantities is saved with the results
    for q in (*qs, pixel_mean("tau"), log_luminosity_sum("logmass"), *resolve_quantities(model, ["dust2", "log_mass_formed"])):
        back = pickle.loads(pickle.dumps(q))
        np.testing.assert_array_equal(evaluate_quantities(model, [back], th), evaluate_quantities(model, [q], th))


def test_each_state_uses_its_own_redshift(table):
    from types import SimpleNamespace
    from spased.fitting.quantities import light_weighted_age, mass_weighted_age
    from spased.spectral.base import ModelComponents
    sm = ModelComponents([SSPStars(table, basis="ssp", sfh=DelayedTauSFH())])
    model = SimpleNamespace(components=sm, layout=SimpleNamespace(n_pix=2))
    z = np.array([2.0, 0.1, 2.0])
    fields = {"zred": z[:, None], "tage": np.full((3, 1), 8.0), "tau": np.full((3, 1), 1.0),
              "logzsol": np.full((3, 1), -0.5), "logmass": np.full((3, 1, 2), 9.0)}
    for q, f in ((mass_weighted_age(), sm.components[0].mass_weighted_age),
                 (light_weighted_age(9000.0, rest_frame=False), lambda p: sm.components[0].light_weighted_age(p, 9000.0, False))):
        want = [f(dict(zred=v, tage=8.0, tau=1.0, logzsol=-0.5, logmass=9.0))[0] for v in z]
        np.testing.assert_allclose(q.func(fields, model), want)
        assert want[0] < want[1]                               # tage 8 Gyr is cut at the age of the universe at z = 2


def test_a_trace_with_invalid_values_is_not_resolved():
    from spased.inference.autocorr import assess_trace
    x = np.random.default_rng(0).normal(size=1024)
    assert assess_trace(x)["resolved"]
    x[::2] = np.nan
    a = assess_trace(x)
    assert not a["resolved"] and np.isnan(a["ess"]) and a["reason"] == "512 of 1024 values are not finite"
