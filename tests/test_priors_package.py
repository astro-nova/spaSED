"""The spased.priors package: layout, old import paths, pickles, custom spatial priors."""

import pickle

import numpy as np
import pytest

from spased import priors


def test_distributions_and_old_paths():
    from spased.models import priors as old
    assert old.TopHat is priors.TopHat
    tophat = priors.TopHat(mini=0.0, maxi=2.0)
    restored = pickle.loads(pickle.dumps(tophat))
    assert restored.params == tophat.params
    # a pickle made when the class lived in spased.models.priors still loads
    legacy = pickle.dumps(tophat, protocol=0).replace(b"spased.priors.distributions", b"spased.models.priors")
    assert type(pickle.loads(legacy)) is priors.TopHat


def test_spatial_priors_old_and_new_paths():
    pytest.importorskip("jax")
    from spased.models import spatial_priors as old
    from spased.priors import gmrf_prior, agn_prior
    assert old.GMRFPrior is gmrf_prior.GMRFPrior is priors.GMRFPrior
    assert old.RadialAGNPrior is agn_prior.RadialAGNPrior is priors.RadialAGNPrior
    assert old.SpatialPriorSet is priors.SpatialPriorSet
    assert issubclass(priors.GMRFPrior, priors.SpatialPrior)
    assert issubclass(priors.RadialAGNPrior, priors.SpatialPrior)
    from spased.models.jax_priors import build_parameter_log_prior
    assert build_parameter_log_prior is priors.build_parameter_log_prior


def test_custom_spatial_prior_in_set():
    jnp = pytest.importorskip("jax").numpy
    from spased.models.parameter_layout import ParameterLayout

    class CentralMassPrior(priors.SpatialPrior):
        """Toy: the central pixel of logmass pulled towards 10."""

        def log_prior(self, params, layout):
            n_y, n_x = layout.grid_shape
            return -0.5 * (params["logmass"][n_y // 2, n_x // 2] - 10.0)**2

    layout = ParameterLayout({}, {"logmass": {"N": 1, "isfree": True, "init": 10.0,
                                              "prior": priors.TopHat(mini=6.0, maxi=16.0)}},
                             (3, 3))
    theta = jnp.arange(9.0) + 6.0            # 3x3 logmass map, centre = 10
    s = priors.SpatialPriorSet([CentralMassPrior()])
    assert float(s.log_prior(layout.unpack(theta), layout)) == 0.0
    assert float(s.log_prior(layout.unpack(theta + 1), layout)) == -0.5

    class OldStyle(priors.SpatialPrior):
        def log_prior(self, theta, theta_index, spatial_param_names,
                      spatial_n_per_pixel, n_y, n_x):
            return 0.0

    with pytest.raises(TypeError, match="old flat interface"):
        priors.SpatialPriorSet([OldStyle()])
