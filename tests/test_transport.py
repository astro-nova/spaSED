"""Ridge-transport moves: exactness of the map, invariance, scene integration."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from spased.fitting.jax_transport import transport_map, transport_lattice_update


def _moves(xi_ref, d, z, h, phi, scale=None):
    n_pix, p = xi_ref.shape
    phi = np.atleast_2d(np.asarray(phi, float))
    return {"index": jnp.asarray(np.arange(n_pix * p).reshape(n_pix, p), dtype=jnp.int32),
            "scale": jnp.asarray(np.ones((n_pix, p)) if scale is None else scale,
                                 dtype=jnp.float32),
            "xi_ref": jnp.asarray(xi_ref, dtype=jnp.float32),
            "d": jnp.asarray(d[None], dtype=jnp.float32),
            "z": jnp.asarray(z[None], dtype=jnp.float32),
            "h0": jnp.float32(h[0]), "dh": jnp.float32(h[1] - h[0]),
            "phi": jnp.asarray(phi, dtype=jnp.float32),
            "phi_norm": jnp.asarray(np.sum(phi**2, axis=1), dtype=jnp.float32),
            "ridge_of_move": jnp.zeros(len(phi), dtype=jnp.int32),
            "pattern_of_move": jnp.arange(len(phi), dtype=jnp.int32)}


def test_transport_map_is_exact():
    """s shifts by delta; inverse, composition and unit Jacobian hold for a
    curved ridge (prior-scale units, non-trivial scales, extra coordinates)."""
    rng = np.random.default_rng(0)
    n_pix, p = 3, 2
    h = 0.05 * np.arange(-60, 61)
    d = np.array([0.8, 0.6])
    e = np.array([-0.6, 0.8])
    xi_ref = rng.normal(size=(n_pix, p))
    c = np.array([0.3, -0.5, 0.2])
    z = (xi_ref[None] + h[:, None, None] * d
         + (c[None, :, None] * np.sin(1.3 * h)[:, None, None]) * e)
    scale = np.array([[1.0, 2.0], [0.5, 1.5], [3.0, 1.0]])
    T = _moves(xi_ref, d, z, h, [[1.0, 0.6, 0.3]], scale=scale)
    theta = jnp.asarray(np.concatenate([((xi_ref + 0.1 * rng.normal(size=(n_pix, p)))
                                         * scale).ravel(), [7.0, -3.0]]),
                        dtype=jnp.float32)
    phi = np.array([1.0, 0.6, 0.3])

    def s_of(th):
        xi = np.asarray(th)[:n_pix * p].reshape(n_pix, p) / scale
        return float(np.sum(phi * ((xi - xi_ref) @ d)) / np.sum(phi**2))

    delta = 0.37
    t1 = transport_map(theta, T, 0, delta)
    assert abs(s_of(t1) - s_of(theta) - delta) < 1e-4
    np.testing.assert_allclose(np.asarray(t1[-2:]), [7.0, -3.0])
    back = transport_map(t1, T, 0, -delta)
    np.testing.assert_allclose(np.asarray(back), np.asarray(theta), atol=1e-4)
    two = transport_map(transport_map(theta, T, 0, 0.2), T, 0, 0.5)
    np.testing.assert_allclose(np.asarray(two),
                               np.asarray(transport_map(theta, T, 0, 0.7)), atol=1e-4)
    # beyond the table: linear extrapolation keeps the same properties
    far = transport_map(theta, T, 0, 4.0)
    assert abs(s_of(far) - s_of(theta) - 4.0) < 1e-3
    jac = jax.jacfwd(lambda th: transport_map(th, T, 0, delta))(theta)
    assert abs(float(jnp.linalg.det(jac)) - 1.0) < 1e-3


def _banana_target():
    """Two pixels x (a, b): b ~ N(a^2, 0.1), double well in a (barrier
    12.5 nats) tilted toward a > 0, coupled like a GMRF, box prior."""
    lo = jnp.array([-2.0, -0.5, -2.0, -0.5])
    hi = jnp.array([2.0, 4.5, 2.0, 4.5])

    def logp(th):
        a = th[jnp.array([0, 2])]
        b = th[jnp.array([1, 3])]
        return (-0.5 * jnp.sum(((b - a**2) / 0.1)**2)
                - jnp.sum((a**2 - 1)**2 / 0.08) + 0.4 * jnp.sum(a)
                - 0.5 * ((a[0] - a[1]) / 0.3)**2)

    return logp, lo, hi


def _exact_a1():
    from scipy.special import ndtr
    a = np.linspace(-2, 2, 1601)
    zb = ndtr((4.5 - a**2) / 0.1) - ndtr((-0.5 - a**2) / 0.1)
    m = np.exp(-(a**2 - 1)**2 / 0.08 + 0.4 * a) * zb
    joint = m[:, None] * m[None, :] * np.exp(-0.5 * ((a[:, None] - a[None, :]) / 0.3)**2)
    pa1 = joint.sum(axis=1)
    pa1 /= pa1.sum()
    return float(pa1[a > 0].sum()), float((pa1 * a).sum()), float((pa1 * a**2).sum())


def test_lattice_transport_leaves_target_invariant():
    """Transport (deliberately wrong ridge b = 0.8 a^2) + random-walk
    Metropolis mixes across the barrier and reproduces the exact marginal."""
    logp, lo, hi = _banana_target()
    h = 0.05 * np.arange(-80, 81)
    xi_ref = np.zeros((2, 2))
    z = np.stack([np.stack([h, 0.8 * h**2], axis=1)] * 2, axis=1)   # (K, 2, 2)
    T = _moves(xi_ref, np.array([1.0, 0.0]), z, h,
               [[1.0, 1.0], [1.0, 0.5], [0.5, 1.0]])

    def step(th, key):
        k1, k2, k3 = jax.random.split(key, 3)
        j = jax.random.randint(k1, (), 0, 3)
        th, _ = transport_lattice_update(k2, th, T, j, logp, lo, hi, 8, (0.02, 0.6))

        def rw(t, xs):
            i, k = xs
            ka, kb = jax.random.split(k)
            size = jnp.where(i % 2 == 0, 0.08, 0.05)
            prop = t.at[i].add(size * jax.random.normal(ka))
            inside = jnp.all((prop >= lo) & (prop <= hi))
            ok = jnp.log(jax.random.uniform(kb)) < logp(prop) - logp(t)
            return jnp.where(inside & ok, prop, t), None

        th, _ = jax.lax.scan(rw, th, (jnp.arange(4), jax.random.split(k3, 4)))
        return th, th

    n_steps = 30000
    starts = jnp.array([[-1.0, 1.0, -1.0, 1.0]] * 4)          # the lighter mode
    keys = jax.random.split(jax.random.PRNGKey(1), 4)
    run = jax.jit(jax.vmap(lambda th, k: jax.lax.scan(
        step, th, jax.random.split(k, n_steps))[1]))
    draws = np.asarray(run(starts, keys))[:, 2000:]           # (chains, n, 4)
    a1, b1 = draws[..., 0], draws[..., 1]
    switches = np.sum(np.diff(np.sign(a1), axis=1) != 0, axis=1)
    assert np.all(switches > 50), switches
    p_pos, mean_a, mean_a2 = _exact_a1()
    assert abs(np.mean(a1 > 0) - p_pos) < 0.03, (np.mean(a1 > 0), p_pos)
    assert abs(np.mean(a1) - mean_a) < 0.06, (np.mean(a1), mean_a)
    assert abs(np.mean(b1) - mean_a2) < 0.06, (np.mean(b1), mean_a2)


# ---------------------------------------------------------------------------
# scene integration (toy SSP scene, as in test_photometry_emulator)
# ---------------------------------------------------------------------------

WAVE = np.logspace(2.5, 6, 400)
NODES = np.array([-1.0, -0.5, 0.0])
LOGAGE = np.linspace(5.5, 10.1, 40)


@pytest.fixture
def scene(tmp_path, monkeypatch):
    pytest.importorskip("sedpy")
    pytest.importorskip("blackjax")
    from spased.spectral import data, DustAttenuation
    from spased.spectral.base import SpectralModel
    from spased.spectral.ssp import SSPStars
    from spased.spectral.sfh import DelayedTauSFH
    from spased.models import JaxSceneModel, PixelGrid, priors
    from spased.observation.image_observation import ImageObservation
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
    grid = PixelGrid(3, 3, 0.1)
    psf = np.zeros((3, 3))
    psf[1, 1] = 1.0
    bands = ("sdss_g0", "sdss_r0", "sdss_i0")
    obs = [ImageObservation(np.full((3, 3), 1e-9), np.full((3, 3), 1e-10),
                            np.zeros((3, 3), bool), f, psf, 0.1, 0.1) for f in bands]
    model = JaxSceneModel(shared, spatial, grid, verbose=False)
    pred, _ = model.predict(model.theta, obs, sps=sm)
    obs = [ImageObservation(np.asarray(p, dtype=float), 0.02 * np.asarray(p, dtype=float),
                            np.zeros((3, 3), bool), f, psf, 0.1, 0.1)
           for p, f in zip(pred, bands)]
    return model, obs, sm


def test_scene_degeneracies_ridges_and_sampling(scene):
    from spased.fitting import (find_degeneracies, build_ridges,
                                make_transport_moves, run_jax_nuts, heat_capacity)
    model, obs, sm = scene
    deg = find_degeneracies(obs, model, sm, n_starts=3, n_iter=5, verbose=0)
    D = deg["directions"]
    assert D.ndim == 2 and D.shape[1] == 5 and len(D) >= 1
    np.testing.assert_allclose(np.linalg.norm(D, axis=1), 1.0, atol=1e-6)
    ridges = build_ridges(obs, model, sm, deg, h_max=0.5, dh=0.1, verbose=0)
    xi_ref = ridges["xi_ref"]
    for r, d in enumerate(ridges["d"]):
        drive = np.einsum("knp,p->kn", ridges["z"][r] - xi_ref[None], d)
        np.testing.assert_allclose(drive, np.broadcast_to(ridges["h"][:, None],
                                                          drive.shape), atol=1e-4)
    moves = make_transport_moves(model, ridges, n_rings=1)
    assert len(moves["labels"]) == len(D) * 3
    res, _ = run_jax_nuts(obs, model, sm, num_warmup=10, num_samples=10,
                          initial_inverse_mass_matrix=np.ones(model.ndim),
                          slice_moves=None, transport_moves=moves,
                          beta=0.5, record_log_likelihood=True, verbose=0)
    assert np.all(np.isfinite(res["samples"]))
    lo, hi = model.layout.bounds()
    assert np.all((res["samples"] >= lo) & (res["samples"] <= hi))
    assert res["transport_move_index"].shape == (10, 2)
    assert res["beta"] == 0.5 and res["log_likelihood"].shape == (10,)
    assert np.isfinite(heat_capacity(res))


def test_optimize_result_pickles_and_move_costs(scene):
    """run_jax_optimize results (and so multistart results) can be pickled;
    transport_move_costs reports every posterior term."""
    import pickle
    from spased.fitting import (run_jax_optimize, find_degeneracies, build_ridges,
                                make_transport_moves, transport_move_costs)
    from spased.priors import GMRFPrior
    model, obs, sm = scene
    res, _ = run_jax_optimize(obs, model, sm, maxiter=3, verbose=0)
    back = pickle.loads(pickle.dumps(res))
    np.testing.assert_allclose(back["theta_map"], res["theta_map"])
    with pytest.raises(RuntimeError, match="not saved"):
        back["constrain_fn"](np.zeros(3))
    priors = GMRFPrior({"tage": 10.0, "dust2": 10.0})
    deg = find_degeneracies(obs, model, sm, n_starts=2, n_iter=3, verbose=0)
    ridges = build_ridges(obs, model, sm, deg, h_max=0.3, dh=0.1, verbose=0)
    moves = make_transport_moves(model, ridges, n_rings=1)
    mc = transport_move_costs(obs, model, sm, moves, [model.theta],
                              spatial_priors=priors, deltas=(-0.05, 0.05), verbose=0)
    assert mc["terms"] == ["likelihood", "parameter priors", "GMRF tage", "GMRF dust2"]
    assert mc["costs"].shape == (len(deg["directions"]), 1, 2, 4)
    assert np.all(np.isfinite(mc["costs"][..., 0]))


def test_batched_nuts_per_chain_temperatures(scene):
    """Batched lockstep NUTS: per-chain beta and step size, slice moves, the
    records compare_starts needs."""
    from spased.fitting import run_batched_nuts, compare_starts
    model, obs, sm = scene
    rng = np.random.default_rng(0)
    lo, hi = model.layout.bounds()
    starts = np.clip(model.theta[None] + 0.02 * (hi - lo) * rng.normal(size=(4, model.ndim)),
                     lo + 1e-3 * (hi - lo), hi - 1e-3 * (hi - lo))
    res = run_batched_nuts(obs, model, sm, starts, beta=[1.0, 1.0, 0.1, 0.1],
                           num_warmup=12, num_samples=12, keep_every=4, verbose=0)
    n_it = 24
    assert res["summaries"].shape[:2] == (n_it, 4)
    assert res["log_likelihood"].shape == (n_it, 4)
    assert res["samples"].shape == (3, 4, model.ndim)
    assert np.all(np.isfinite(res["samples"]))
    assert np.all((res["samples"] >= lo) & (res["samples"] <= hi))
    assert res["step_size"].shape == (4,) and np.all(res["step_size"] > 0)
    assert np.all((res["lockstep_efficiency"] > 0) & (res["lockstep_efficiency"] <= 1))
    cmp = compare_starts(res, verbose=False)
    assert set(cmp) == {0.1, 1.0}
    assert cmp[1.0]["rhat"].shape == (len(res["summary_names"]),)


def test_global_sampler_preflight(scene):
    from spased.fitting import global_sampler_preflight
    from spased.priors import GMRFPrior
    model, obs, sm = scene
    rep = global_sampler_preflight(obs, model, sm, spatial_priors=GMRFPrior({"tage": 10.0}),
                                   n_random=1000, verbose=False)
    assert rep["exact_prior"] and rep["exact_prior_reason"] is None
    assert rep["emulator"] is not None and rep["emulator_error"] is None
    assert set(rep["free"]) == {"logmass", "tage", "tau", "logzsol", "dust2"}
    assert np.all(rep["emulator_accuracy"]["random"]["p99"] < 5e-3)
