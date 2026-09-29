"""The prospect.priors package: layout, old import paths, pickles, custom spatial priors."""

import pickle

import numpy as np
import pytest

from prospect import priors


def test_distributions_and_old_paths():
    from prospect.models import priors as old
    assert old.TopHat is priors.TopHat
    tophat = priors.TopHat(mini=0.0, maxi=2.0)
    restored = pickle.loads(pickle.dumps(tophat))
    assert restored.params == tophat.params
    # a pickle made when the class lived in prospect.models.priors still loads
    legacy = pickle.dumps(tophat, protocol=0).replace(b"prospect.priors.distributions", b"prospect.models.priors")
    assert type(pickle.loads(legacy)) is priors.TopHat


def test_spatial_priors_old_and_new_paths():
    pytest.importorskip("jax")
    from prospect.models import spatial_priors as old
    from prospect.priors import gmrf_prior, agn_prior
    assert old.GMRFPrior is gmrf_prior.GMRFPrior is priors.GMRFPrior
    assert old.RadialAGNPrior is agn_prior.RadialAGNPrior is priors.RadialAGNPrior
    assert old.SpatialPriorSet is priors.SpatialPriorSet
    assert issubclass(priors.GMRFPrior, priors.SpatialPrior)
    assert issubclass(priors.RadialAGNPrior, priors.SpatialPrior)
    from prospect.models.jax_priors import build_parameter_log_prior
    assert build_parameter_log_prior is priors.build_parameter_log_prior


def test_custom_spatial_prior_in_set():
    jnp = pytest.importorskip("jax").numpy

    class CentralMassPrior(priors.SpatialPrior):
        """Toy: the central pixel of logmass pulled towards 10."""

        def log_prior(self, theta, theta_index, spatial_param_names,
                      spatial_n_per_pixel, n_y, n_x, config_dict=None):
            m = self.field(theta, theta_index, "logmass", 1, n_y, n_x)
            return -0.5 * (m[n_y // 2, n_x // 2, 0] - 10.0)**2

    theta = jnp.arange(9.0) + 6.0            # 3x3 logmass map, centre = 10
    index = {"logmass": slice(0, 9)}
    s = priors.SpatialPriorSet([CentralMassPrior()])
    assert float(s.log_prior(theta, index, ["logmass"], {"logmass": 1}, 3, 3)) == 0.0
    assert float(s.log_prior(theta + 1, index, ["logmass"], {"logmass": 1}, 3, 3)) == -0.5
