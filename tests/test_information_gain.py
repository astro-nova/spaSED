"""Prior–posterior KS distances. SciPy is the reference for the statistic only."""
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.stats import ks_2samp

from spased.fitting.information import ks_distance, prior_posterior_distance
from spased.fitting.quantities import Quantity
from spased.inference.samples import SampleSet
from spased.models.parameter_layout import ParameterLayout
from spased.priors.distributions import TopHat


class TestKS(unittest.TestCase):
    def test_identical_and_disjoint(self):
        self.assertEqual(ks_distance([1, 1, 2], [2, 1, 1]), 0)
        self.assertEqual(ks_distance([1, 1], [2, 2]), 1)
        self.assertEqual(ks_distance([1, 1, 2, 3], [1, 2, 2, 3]), 0.25)

    def test_matches_scipy_with_repeats_bounds_and_atoms(self):
        rng = np.random.default_rng(12)
        for x, y in [(rng.normal(size=500), rng.normal(size=400)),
                     (np.repeat(rng.integers(0, 8, 200), 5), rng.integers(0, 8, 125))]:
            expected = ks_2samp(x, y, method="asymp").statistic
            self.assertAlmostEqual(ks_distance(x, y), expected)
            self.assertAlmostEqual(ks_distance(-np.exp(x), -np.exp(y)), expected)

    def test_weighted_samples(self):
        x, counts = [1, 1, 2, 3], [1, 2, 1, 4]
        y = [1, 1, 2, 3]
        expected = ks_distance(np.repeat(x, counts), y)
        self.assertAlmostEqual(ks_distance(x, y, counts), expected)
        self.assertAlmostEqual(ks_distance(x + [100], y, counts + [0]), expected)

    def test_invalid_samples(self):
        for x, y, weights in [([], [1], None), ([1], [], None), ([[1]], [1], None),
                              ([np.inf], [0], None), ([1], [np.nan], None),
                              ([1], [2], [0]), ([1], [2], [-1]), ([1], [2], [np.nan]),
                              ([1], [2], [1, 1])]:
            with self.assertRaises(ValueError):
                ks_distance(x, y, weights)


def scene():
    # Two components per pixel. Independent integer samples make changes of
    # level exactly representable, even for the relative maps.
    param = dict(isfree=True, prior=TopHat(mini=0., maxi=100.), init=1.)
    lay = ParameterLayout({"tau": param}, {"field": dict(param, N=2)}, (2, 2))
    model = SimpleNamespace(layout=lay, ndim=lay.ndim, theta_index=lay.theta_index, spatial_priors=None)
    prior = np.random.default_rng(19).integers(1, 10, (512, lay.ndim)).astype(float)
    post = prior.copy()
    post[:, 1::2] += 20
    post[:, 2] += 40
    return model, prior, SampleSet(post)


class TestDistanceReport(unittest.TestCase):
    def test_mock_quantities_on_direct_samples(self):
        param = dict(isfree=True, prior=TopHat(mini=0.1, maxi=6.), init=1.)
        lay = ParameterLayout({"tau": param, "logzsol": param},
                              {k: param for k in ("tage", "logmass", "dust2")}, (2, 2))
        model = SimpleNamespace(layout=lay, ndim=lay.ndim, theta_index=lay.theta_index)
        prior = np.random.default_rng(8).uniform(0.1, 4., (128, lay.ndim))
        post = prior.copy()
        post[:, lay.theta_index["dust2"]] += 1.
        names = ["log_mass_formed", "mean_logmass", "tau", "logzsol", "dust2"]
        samples = SampleSet(post, quantity_names=names)
        report = prior_posterior_distance(samples, model=model, prior_draws=prior, maps="tage")
        distances = {r["quantity"]: r["distance"] for r in report.rows}
        self.assertEqual(distances["mean_logmass"], 0.)
        self.assertGreater(distances["mw_dust2"], 0.)
        self.assertEqual(list(report.maps), ["tage"])
        samples.quantity_names = names[:-1] + ["mw_dust2"]
        recorded = prior_posterior_distance(samples, model=model, prior_draws=prior, maps="tage")
        self.assertEqual(report.rows, recorded.rows)

    def test_level_and_componentwise_spatial_contrast(self):
        model, prior, samples = scene()
        r = prior_posterior_distance(samples, model=model, prior_draws=prior)
        self.assertEqual({x["quantity"]: x["distance"] for x in r.rows},
                         {"tau": 0., "mean_field[0]": 1., "mean_field[1]": 1.})
        first, second = r.maps["field[0]"], r.maps["field[1]"]
        np.testing.assert_array_equal(first["absolute"], np.ones((2, 2)))
        np.testing.assert_array_equal(first["relative"], np.zeros((2, 2)))
        np.testing.assert_array_equal(second["absolute"], [[1, 0], [0, 0]])
        self.assertEqual(second["relative"][0, 0], 1.)

    def test_fit_preserves_report_definition_and_flag(self):
        model, prior, samples = scene()
        contrast = Quantity("contrast", "difference", "", "two pixels",
                            lambda f, m: f["field"][:, 0, 0, 1] - f["field"][:, 1, 1, 1], ("field",))
        fit = SimpleNamespace(model=model, samples=lambda: samples,
                              config=SimpleNamespace(science=SimpleNamespace(report_quantities=[contrast])),
                              rows=[dict(quantity="contrast", resolved=False, reason="unresolved trace")])
        r = prior_posterior_distance(fit, prior_draws=prior, maps=[])
        self.assertEqual(r.rows[0], dict(quantity="contrast", distance=1.,
                                         resolved=False, reason="unresolved trace"))
        self.assertFalse(r.maps)
        self.assertEqual(len(r.table()), 2)

    def test_trace_and_weight_flags(self):
        model, prior, samples = scene()
        samples.theta[:, 1] = 4
        r = prior_posterior_distance(samples, model=model, prior_draws=prior)
        self.assertFalse(r.maps["field[0]"]["absolute_resolved"][0, 0])
        samples.weight = np.arange(len(samples))
        r = prior_posterior_distance(samples, model=model, prior_draws=prior)
        self.assertIsNone(r.rows[0]["resolved"])
        self.assertIsNone(r.maps["field[0]"]["absolute_resolved"])

    def test_invalid_inputs(self):
        model, prior, samples = scene()
        with self.assertRaises(ValueError):
            prior_posterior_distance(samples, model=model, prior_draws=prior[:, 1:])
        samples.kind = "exploratory"
        with self.assertRaises(ValueError):
            prior_posterior_distance(samples, model=model, prior_draws=prior)

    def test_joint_prior_is_reproducible(self):
        from spased.priors import ContinuityPrior
        model, _, samples = scene()
        model.spatial_priors = [ContinuityPrior(pixel_sigma={"field": 1.})]
        r = prior_posterior_distance(samples, model=model, seed=17)
        again = prior_posterior_distance(samples, model=model, seed=17, n_prior=len(samples))
        self.assertEqual(r.n_prior, len(samples))
        self.assertEqual(r.rows, again.rows)
        np.testing.assert_array_equal(r.maps["field[0]"]["relative"], again.maps["field[0]"]["relative"])
