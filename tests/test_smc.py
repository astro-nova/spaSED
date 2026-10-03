"""Tempered SMC on a tractable target with unequal, known mode masses."""
import numpy as np
import pytest

pytest.importorskip("jax")

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

from spased.fitting.jax_smc import (tempered_smc, _next_dbeta,
                                    _systematic_resample, _normalized,
                                    _ess_fraction, _sample_box_gmrf,
                                    draw_exact_prior, _exact_prior_plan)

D = 4
PRIOR_SD = 4.0
A = np.array([0.6, 0.3, 0.1])                 # likelihood mixture weights
MU = 4.0 * np.eye(D)[:3]                     # modes on three axes
SIG = np.array([0.4, 0.7, 1.0])              # unequal widths


def _log_base(x):
    return -0.5 * jnp.sum(x ** 2) / PRIOR_SD ** 2


def _log_like(x):
    d2 = jnp.sum((x[None, :] - jnp.asarray(MU, x.dtype)) ** 2, axis=1)
    sig = jnp.asarray(SIG, x.dtype)
    comp = (jnp.log(jnp.asarray(A, x.dtype)) - 0.5 * d2 / sig ** 2
            - D * jnp.log(sig) - 0.5 * D * jnp.log(2 * jnp.pi))
    return logsumexp(comp)


def _exact():
    """Prior N(0, s0^2 I) x mixture: mode k has mass a_k N(mu_k; 0, (s0^2+s_k^2) I)."""
    v = PRIOR_SD ** 2 + SIG ** 2
    log_m = (np.log(A) - 0.5 * np.sum(MU ** 2, axis=1) / v
             - 0.5 * D * np.log(2 * np.pi * v))
    log_z = np.logaddexp.reduce(log_m)
    return np.exp(log_m - log_z), log_z


def _labels(P):
    P = np.asarray(P)
    return np.argmin(((P[:, None, :] - MU[None]) ** 2).sum(-1), axis=1)


def _run(n, batch_size, seed=0, **kw):
    x0 = PRIOR_SD * jax.random.normal(jax.random.PRNGKey(100 + seed), (n, D))
    return tempered_smc(
        _log_base, _log_like, x0, target_ess=0.8, num_moves=5, num_leapfrog=10,
        step_size=0.3, batch_size=batch_size, rng_seed=seed,
        observe_fn=lambda P: {"labels": _labels(P)},
        region_names=["a", "b", "c"], verbose=0, **kw)


def _masses(res):
    probs = res["final"]["region_probabilities"]
    return np.array([probs.get(k, 0.0) for k in "abc"])


def _check_mean_over_seeds(n_seeds=5, **kw):
    """Mode masses and log Z, averaged over independent runs.

    A single run's mode masses scatter by ~0.04-0.10 (measured: 5 seeds x 4
    variants), far more than the binomial ~0.01 of N = 2000 independent
    draws: once the modes separate, nothing moves particles between them and
    their counts random-walk under resampling. So the check is on the mean
    of several runs (standard error ~0.02-0.04), not on one run.
    """
    p_true, log_z_true = _exact()
    runs = [_run(2000, batch_size=2000, seed=s, **kw) for s in range(n_seeds)]
    assert all(r["status"] == "complete" and r["beta"] == 1.0 for r in runs)
    masses = np.array([_masses(r) for r in runs])
    log_z = np.array([r["log_z"] for r in runs])
    np.testing.assert_allclose(masses.mean(axis=0), p_true, atol=0.08)
    assert abs(log_z.mean() - log_z_true) < 0.25
    return runs


def test_mode_masses_and_evidence():
    _check_mean_over_seeds()


def test_mode_masses_with_prior_moves_and_basis_metric():
    """Independence moves from the exact prior and the fixed-basis metric
    leave the target unchanged."""
    runs = _check_mean_over_seeds(
        mass="basis", mass_basis=np.eye(D)[:, :2],
        prior_proposal_fn=lambda rng, n: PRIOR_SD * rng.standard_normal((n, D)))
    for r in runs:
        acc = [h["imh_acceptance"] for h in r["history"]]
        assert acc[0] is not None and acc[0] > 0.5    # near-prior early on
        assert r["next_founder"] > 2000               # fresh lineages added


def test_batch_size_does_not_change_inference():
    r1 = _run(240, batch_size=240, seed=1)
    r7 = _run(240, batch_size=7, seed=1)         # padded last batch
    p1 = np.array([r1["final"]["region_probabilities"].get(k, 0.0) for k in "abc"])
    p7 = np.array([r7["final"]["region_probabilities"].get(k, 0.0) for k in "abc"])
    np.testing.assert_allclose(p1, p7, atol=0.1)
    assert abs(r1["log_z"] - r7["log_z"]) < 0.5


def test_checkpoint_resume_continues(tmp_path):
    x0 = PRIOR_SD * jax.random.normal(jax.random.PRNGKey(5), (200, D))
    kw = dict(num_moves=3, num_leapfrog=10, step_size=0.3, batch_size=200,
              verbose=0)
    part = tempered_smc(_log_base, _log_like, x0, max_temperatures=3,
                        checkpoint_path=str(tmp_path / "ck.pkl"), **kw)
    assert part["status"] == "incomplete" and part["n_temperatures"] == 3
    done = tempered_smc(_log_base, _log_like, None, resume=part, **kw)
    assert done["status"] == "complete"
    assert len(done["history"]) == done["n_temperatures"] > 3


def test_next_dbeta_hits_target_ess():
    rng = np.random.default_rng(0)
    ll = rng.normal(scale=50.0, size=500)
    db = _next_dbeta(ll, 0.0, 0.8)
    assert 0 < db < 1
    assert abs(_ess_fraction(_normalized(db * ll)) - 0.8) < 1e-3
    assert _next_dbeta(np.zeros(10), 0.3, 0.8) == pytest.approx(0.7)


def test_systematic_resample_counts():
    w = np.array([0.5, 0.25, 0.125, 0.125])
    idx = _systematic_resample(np.random.default_rng(1), w)
    counts = np.bincount(idx, minlength=4)
    np.testing.assert_array_equal(counts[:2], [2, 1])
    assert counts[2] + counts[3] == 1


def _box_gmrf_stats(x, w=None):
    """Moments of (n, 3, 3) maps: corner and centre, neighbour steps, mean."""
    dv = (x[:, 1:, :] - x[:, :-1, :]) ** 2
    return [np.average(x[:, 0, 0], weights=w),
            np.average(x[:, 1, 1] ** 2, weights=w),
            np.average(dv.mean(axis=(1, 2)), weights=w),
            np.average(x.mean(axis=(1, 2)) ** 2, weights=w)]


@pytest.mark.parametrize("a, b, alpha", [(0.0, 1.0, 3.0), (-2.0, 1.0, 0.35)])
def test_box_gmrf_rejection_is_exact(a, b, alpha):
    """Exact draws vs. uniform-box importance sampling with the GMRFPrior
    energy written as explicit edge sums (each edge once)."""
    rng = np.random.default_rng(3)
    x, rate = _sample_box_gmrf(40000, 3, 3, a, b, alpha, rng)
    assert x.shape == (40000, 3, 3) and 0 < rate <= 1
    assert x.min() >= a and x.max() <= b
    u = rng.uniform(a, b, size=(400000, 3, 3))
    e = (((u[:, 1:, :] - u[:, :-1, :]) ** 2).sum(axis=(1, 2))
         + ((u[:, :, 1:] - u[:, :, :-1]) ** 2).sum(axis=(1, 2)))
    w = np.exp(-0.5 * alpha * (e - e.min()))
    tol = 0.01 * (b - a) ** 2
    np.testing.assert_allclose(_box_gmrf_stats(x), _box_gmrf_stats(u, w),
                               atol=tol)


def test_box_gmrf_without_smoothing_is_uniform():
    x, rate = _sample_box_gmrf(1000, 4, 5, 2.0, 3.0, 0.0,
                               np.random.default_rng(0))
    assert rate == 1.0 and x.min() >= 2.0 and x.max() <= 3.0


def _radial_model(gmrf_on_fagn=False):
    from types import SimpleNamespace
    from spased.models.parameter_layout import ParameterLayout
    from spased.priors import (TopHat, RadialAGNPrior, GMRFPrior,
                               SpatialPriorSet)
    shared = {k: {"N": 1, "isfree": True, "init": np.array([1.0]),
                  "prior": TopHat(mini=0.5, maxi=1.5)}
              for k in ("agn_yc", "agn_xc")}
    spatial = {"fagn": {"N": 1, "isfree": True, "init": 0.1,
                        "prior": TopHat(mini=0.0, maxi=1.0)},
               "dust2": {"N": 1, "isfree": True, "init": 1.0,
                         "prior": TopHat(mini=0.0, maxi=2.0)}}
    layout = ParameterLayout(shared, spatial, (3, 3))
    model = SimpleNamespace(layout=layout, theta_index=layout.theta_index,
                            ndim=layout.ndim, params=layout.initial_params())
    # dust2: alpha * width^2 ~ 3 keeps the importance weights usable
    smooth = {"dust2": 0.35, **({"fagn": 3.0} if gmrf_on_fagn else {})}
    priors = SpatialPriorSet([
        RadialAGNPrior(r_scale=1.0, param_names=["fagn"],
                       center=("agn_yc", "agn_xc")),
        GMRFPrior(smooth)])
    return model, priors


def test_radial_agn_exact_draws_free_center():
    """Free AGN centre + radial fagn map + an independent GMRF map, against
    uniform-box importance sampling with the priors' own log_prior."""
    model, priors = _radial_model()
    layout = model.layout
    plan, reason = _exact_prior_plan(model, priors)
    assert plan is not None, reason
    rng = np.random.default_rng(7)
    theta, _ = draw_exact_prior(model, priors, 40000, rng)
    lo, hi = layout.bounds()
    assert np.all(theta >= lo) and np.all(theta <= hi)

    u = rng.uniform(lo, hi, size=(400000, layout.ndim))
    logw = np.asarray(jax.jit(jax.vmap(
        lambda th: priors.log_prior(layout.unpack(th), layout)))(
            jnp.asarray(u, dtype=jnp.float32)), dtype=np.float64)
    w = np.exp(logw - logw.max())
    w /= w.sum()

    yc, xc = layout.theta_index["agn_yc"], layout.theta_index["agn_xc"]
    fa = np.arange(layout.ndim)[layout.theta_index["fagn"]]
    du = np.arange(layout.ndim)[layout.theta_index["dust2"]]

    def stats(t, wt=None):
        f = t[:, fa].reshape(-1, 3, 3)
        d = t[:, du].reshape(-1, 3, 3)
        return [np.average(t[:, yc].ravel(), weights=wt),
                np.average(t[:, xc].ravel(), weights=wt),
                np.average(f[:, 0, 0], weights=wt),
                np.average(f[:, 1, 1], weights=wt),
                np.average(f.mean(axis=(1, 2)) ** 2, weights=wt),
                np.average(((d[:, 1:] - d[:, :-1]) ** 2).mean(axis=(1, 2)),
                           weights=wt)]

    np.testing.assert_allclose(stats(theta), stats(u, w), atol=0.012)


def test_radial_agn_with_gmrf_on_same_parameter_is_refused():
    model, priors = _radial_model(gmrf_on_fagn=True)
    plan, reason = _exact_prior_plan(model, priors)
    assert plan is None and "fagn" in reason
