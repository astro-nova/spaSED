"""spased.fitting.information (numpy / scipy only): the mechanics of the one-dimensional information-gain estimator.

Accuracy across the known-answer suite is measured by scripts/information_gain_validation.py (replicated, bias /
sd / RMSE tables), not asserted here; these tests check the pieces: the prior-CDF coordinate and its tails,
rank invariance, the coverage check and its conditional bound, weights, the half split and the prior-side spread."""
import math

import numpy as np
import pytest
from scipy import stats

from spased.fitting import information as inf


def _uniform_cdf(x):
    return np.clip(x, 0.0, 1.0)


def test_prior_cdf_values_interpolates_and_keeps_tails_at_the_gap_centres():
    draws = np.array([3.0, 1.0, 2.0])                         # M = 3: draws at u = 1/4, 2/4, 3/4
    u = inf.prior_cdf_values(np.array([1.0, 1.5, 2.0, 0.0, 9.0]), prior_draws=draws)
    np.testing.assert_allclose(u, [0.25, 0.375, 0.5, 0.125, 0.875])
    with pytest.raises(ValueError):
        inf.prior_cdf_values(np.array([np.nan]), prior_draws=draws)


def test_analytic_cdf_on_a_bound_stays_inside_the_open_interval():
    u = inf.prior_cdf_values(np.array([0.0, 1.0, 0.5]), prior_cdf=_uniform_cdf)
    assert np.all((u > 0) & (u < 1)) and u[2] == 0.5


def test_identity_gives_small_positive_values_for_both_estimators():
    rng = np.random.default_rng(0)
    post, pri = rng.uniform(size=4096), rng.uniform(size=10000)
    for est in ("kde", "histogram"):
        a = inf.kl_to_prior_1d(post, prior_cdf=_uniform_cdf, estimator=est)
        e = inf.kl_to_prior_1d(post, prior_draws=pri, estimator=est)
        assert a["status"] == e["status"] == "resolved"
        assert 0 <= a["bits"] < 0.05 and 0 <= e["bits"] < 0.05


def test_analytic_kde_recovers_a_beta_posterior():
    rng = np.random.default_rng(1)
    d = stats.beta(20, 40)
    true = -d.entropy() / math.log(2)
    r = inf.kl_to_prior_1d(d.rvs(4096, random_state=rng), prior_cdf=_uniform_cdf, estimator="kde")
    assert abs(r["bits"] - true) < 0.1                       # validation: bias -0.03, sd 0.016 at n = 4096


def test_histogram_with_empirical_prior_is_invariant_under_monotone_transforms():
    rng = np.random.default_rng(2)
    post, pri = rng.beta(5, 9, 2048), rng.uniform(size=5000)
    f = lambda x: np.log(x / (1 - x))                         # logit: bins sit on whole gaps, so ranks decide
    a = inf.kl_to_prior_1d(post, prior_draws=pri, estimator="histogram", half_split=False)["bits"]
    b = inf.kl_to_prior_1d(f(post), prior_draws=f(pri), estimator="histogram", half_split=False)["bits"]
    assert a == pytest.approx(b, rel=1e-12)


def test_coverage_detects_a_narrow_interior_posterior_and_gives_a_valid_conditional_bound():
    rng = np.random.default_rng(3)
    post = rng.uniform(0.5 - 2.0 ** -13, 0.5 + 2.0 ** -13, 4096)          # 12 bits, inside the prior
    pri = rng.uniform(size=10000)
    r = inf.kl_to_prior_1d(post, prior_draws=pri, coverage_intervals=16, confidence=0.95)
    assert r["status"] == "unresolved" and np.isnan(r["bits"])
    assert 0 < r["lower_bound_bits"] < 12.0
    cov = r["coverage"]
    assert cov["intervals"] == 16 and np.sum(cov["counts"] == 0) >= 1


def test_conditional_bound_matches_the_closed_form():
    # all posterior mass beyond every prior draw: B = 2, alpha = 0.05, M = 10^4 -> 4.703 bits (reviewer's value)
    rng = np.random.default_rng(4)
    pri = rng.normal(size=10000)
    post = rng.normal(50.0, 0.1, 1000)
    r = inf.coverage_check(post, pri, intervals=2, confidence=0.95)
    pi_u = 1.0 - 0.025 ** (1.0 / 10000)
    assert r["pi_upper"] == pytest.approx(pi_u)
    assert r["lower_bound_bits"] == pytest.approx(inf.binary_kl_bits(0.5, pi_u))
    assert r["lower_bound_bits"] == pytest.approx(4.703, abs=1e-3)


def test_weights_equal_to_duplicates():
    rng = np.random.default_rng(5)
    x = rng.beta(3, 7, 500)
    w = rng.integers(1, 4, size=500).astype(float)
    a = inf.kl_histogram(inf.prior_cdf_values(x, prior_cdf=_uniform_cdf), weights=w, bins=20)[0]
    b = inf.kl_histogram(inf.prior_cdf_values(np.repeat(x, w.astype(int)), prior_cdf=_uniform_cdf), bins=20)[0]
    assert a == pytest.approx(b, rel=1e-12)


def test_diagnostics_are_reported_separately():
    rng = np.random.default_rng(6)
    post, pri = rng.beta(20, 40, 2048), rng.uniform(size=5000)
    r = inf.kl_to_prior_1d(post, prior_draws=pri, estimator="histogram", prior_spread=10)
    assert len(r["half_split_bits"]) == 2 and len(r["prior_spread_bits"]) == 10
    assert np.isfinite(r["prior_spread_sd"]) and r["status"] == "resolved"


def test_gaussian_bound_is_zero_for_a_standard_normal_and_exact_for_gaussians():
    from scipy import special
    z = np.array([-1.0, 1.0])                                  # mean 0, variance 1
    assert inf.gaussian_bound_bits(special.ndtr(z)) == pytest.approx(0.0, abs=1e-12)
    z = special.ndtri(np.linspace(0.0005, 0.9995, 20001)) * 0.5 + 1.0
    expect = 0.5 * (1.0 + 0.25 - 1.0 - math.log(0.25)) / math.log(2)
    assert inf.gaussian_bound_bits(special.ndtr(z)) == pytest.approx(expect, rel=1e-2)
