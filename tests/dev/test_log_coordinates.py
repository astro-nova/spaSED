"""Sampling a declared parameter in its logarithm (Parameter(coordinate="log"), NRPTSettings(coordinates="declared")).

The change must alter how the sampler moves and nothing else: the prior and the posterior stay those of the physical
parameter. Checked against direct integration, against dense linear algebra, and as an outside user would declare it.
Run lengths and tolerances are test parameters."""
import dataclasses

import numpy as np
from scipy.integrate import trapezoid
import pytest
import jax
import jax.numpy as jnp

from spased.dev import nrpt_physical as nr
from spased.dev import physical_kernel as pk
from spased.dev import scalable_metric as sm
from spased.dev import smc_mutation as smc
from spased.dev.jax_smc2 import SMCStop
from spased.spectral.base import Parameter

LO, HI = 0.1, 10.0


def ratio_target(sig=0.15, sig_t=0.5, d_ratio=0.7, m_t=0.0):
    """A shared scale t and four pixel values a_p, all uniform on [0.1, 10] in their own units; the data measure
    ln(a_p / t) and, weakly, ln t: the shape of a tage / tau degeneracy. ``truth``: quantiles of t by quadrature."""
    npx, d = 4, 5
    pix = 1 + np.arange(npx).reshape(npx, 1)
    data = d_ratio + 0.1 * np.arange(npx)

    def phot(th):
        return jnp.stack([(jnp.log(th[1:]) - jnp.log(th[0])) / sig, jnp.full(npx, jnp.log(th[0]) / (2 * sig_t))], axis=1)

    target_img = jnp.stack([jnp.asarray(data) / sig, jnp.full(npx, m_t / (2 * sig_t))], axis=1)
    V = lambda th: -0.5 * jnp.sum((phot(th) - target_img) ** 2)
    log_q = lambda th: jnp.zeros((), th.dtype)
    lo, hi = np.full(d, LO), np.full(d, HI)
    st = sm.make_structure((2, 2), pix, [0], [0.0], d, pixel_phot=phot, apply_L=lambda img: img.ravel(), n_f=2,
                           reach=(0, 0), diag_prec=np.full((npx, 1), 12.0 / (HI - LO) ** 2))
    cfg = {"lo": jnp.asarray(lo, jnp.float32), "hi": jnp.asarray(hi, jnp.float32), "phys_log_ref": log_q}
    D = np.zeros((2, d))
    D[0, 0], D[1, 1:] = 1.0, 1.0
    t = smc.make_target([{"to_u": lambda x: x, "to_theta": lambda x: x, "parts": lambda x: (log_q(x), V(x))}], V,
                        lambda rng, n: rng.uniform(lo, hi, (n, d)), d, fingerprint="ratio", slice_cfg=cfg,
                        collective={"names": ["t", "a"], "directions": D},
                        metric_parts={"continuity": [], "weighted_predictions": lambda th: phot(th).ravel(),
                                      "structure": st})
    t["log_coordinates"] = {"names": ["t", "a"], "idx": np.arange(d)}
    g = np.linspace(LO, HI, 4000)
    lp = -0.5 * ((np.log(g) - m_t) / sig_t) ** 2
    for dp in data:                                   # each a_p integrated over its uniform prior
        lp += np.log(trapezoid(np.exp(-0.5 * ((np.log(g)[None] - np.log(g)[:, None] - dp) / sig) ** 2), g, axis=1))
    c = np.cumsum(np.exp(lp - lp.max()))
    t["truth"] = {q: float(np.interp(q, c / c[-1], g)) for q in (0.16, 0.5, 0.84)}
    return t


def settings(**kw):
    base = dict(n_rounds=6, n_chains_initial=5, n_production=2500, n_reference=256, batch_size=8, max_collisions=100,
                keep_every=1, checkpoint_every=10, seed=4, coordinates="declared")
    return nr.NRPTSettings(**{**base, **kw})


def test_the_prior_stays_uniform_in_physical_units():
    """At beta = 0 the kernel must return the uniform prior: P(t < 1) is 9.1%; without the Jacobian it would be 50%."""
    space = pk.make_space(lambda th: jnp.zeros((), th.dtype), lambda th: jnp.zeros((), th.dtype), [LO], [HI], 1,
                          log_idx=[0])
    kern = pk.make_affine_kernel(space)
    n, L = 4000, 8
    x = jnp.full((n, 1), 3.0, jnp.float32)
    for i in range(25):
        x = kern(jax.random.split(jax.random.PRNGKey(i), n), x, jnp.full(n, 0.35), jnp.full(n, L), jnp.int32(L), 0.0,
                 jnp.eye(1), jnp.zeros(1), jnp.zeros(1))[0]
    x = np.asarray(x)[:, 0]
    assert abs(np.mean(x < 1.0) - 0.9 / 9.9) < 4 * np.sqrt(0.091 * 0.909 / n)
    assert abs(np.mean(x) - 5.05) < 4 * 9.9 / np.sqrt(12 * n)


def test_the_log_metric_uses_the_curvature_in_the_sampled_variables():
    t = ratio_target()
    space = smc._space(t, False, "declared")
    w = np.log(np.array([1.3, 2.0, 2.6, 3.1, 2.2]))
    beta = 0.4
    _, _, parts = sm.build_structured_metric(space, None, None, beta, moments=(w, np.eye(2)), return_parts=True)
    H = sm.materialize(parts["h0"], 5)
    wp = t["metric_parts"]["weighted_predictions"]
    J = np.asarray(jax.jacfwd(lambda y: wp(jnp.exp(y)))(jnp.asarray(w, jnp.float32)), np.float64)
    prior = np.diag(np.concatenate([[0.0], np.full(4, 12.0 / (HI - LO) ** 2)]) * np.exp(2 * w))
    np.testing.assert_allclose(H, beta * J.T @ J + prior, rtol=2e-4, atol=2e-3)


@pytest.mark.parametrize("coordinates", ["physical", "declared"])
def test_known_answer_by_direct_integration(coordinates):
    t = ratio_target()
    st = nr.run_nrpt(t, settings(coordinates=coordinates), init_theta=np.array([1.0, 2.0, 2.2, 2.4, 2.6], np.float32),
                     verbose=0, progress=False)
    assert st["status"] == "done" and st.get("log_coordinates") == (["t", "a"] if coordinates == "declared" else None)
    x = np.stack(st["prod"]["cold"])[:, 0].astype(float)
    for q, exact in t["truth"].items():
        ind = (x <= exact).astype(float)                       # P(t <= the exact quantile) must be q
        ess = len(x) / (2 * nr.tau_profile(ind)["tau_max"])
        assert ess > 50 and abs(ind.mean() - q) < 4 * np.sqrt(q * (1 - q) / ess), (coordinates, q, ind.mean(), ess)


def test_stop_and_resume_is_exact_and_the_declaration_is_checked(tmp_path):
    t = ratio_target()
    s = settings(n_rounds=4, n_production=60)
    x0 = np.array([1.0, 2.0, 2.2, 2.4, 2.6], np.float32)
    full = nr.run_nrpt(t, s, init_theta=x0, verbose=0, progress=False)
    p = str(tmp_path / "run.pkl")
    nr.run_nrpt(t, s, init_theta=x0, checkpoint_path=p, verbose=0, progress=False, stop_after_sweeps=35)
    st = nr.run_nrpt(t, s, init_theta=x0, checkpoint_path=p, verbose=0, progress=False)
    np.testing.assert_array_equal(st["theta"], full["theta"])
    with pytest.raises(SMCStop, match="settings or version differ"):
        nr.run_nrpt(t, dataclasses.replace(s, coordinates="physical"), init_theta=x0, checkpoint_path=p, verbose=0)
    t["log_coordinates"] = {"names": ["t"], "idx": np.array([0])}
    t["_compiled"].clear()
    with pytest.raises(SMCStop, match="components now declare"):
        nr.run_nrpt(t, s, init_theta=x0, checkpoint_path=p, verbose=0)


def test_an_outside_component_declares_its_coordinate(tmp_path, monkeypatch):
    """A user's own SFH, written outside spaSED, asks for log sampling; the target picks it up without other changes."""
    from spased.spectral.sfh import ExponentialSFH
    from spased.spectral.ssp import SSPStars
    from spased.spectral.base import ModelComponents
    from spased.spectral import DustAttenuation
    from spased.utils.fingerprint import components_fingerprint
    from toy_scene import make_toy_scene

    class MySFH(ExponentialSFH):
        def __init__(self, coordinate="log"):
            super().__init__()
            self.parameters = [dataclasses.replace(p, coordinate=coordinate) for p in self.parameters]

    model, _, sps = make_toy_scene(tmp_path, monkeypatch, ["logmass", "tage", "dust2"])
    assert dict(sps.sampling_coordinates()) == {"tage": "log", "tau": "log"}          # the delayed-tau model's own
    lc = smc.scene_log_coordinates(model, sps)
    labels = np.asarray(model.theta_labels())
    assert sorted(lc["names"]) == ["tage", "tau"] and len(lc["idx"]) == 9 + 1
    assert all(str(x).startswith(("tage", "tau")) for x in labels[lc["idx"]])
    make = lambda c: ModelComponents([SSPStars("smooth", basis="ssp", sfh=MySFH(c)), DustAttenuation("calzetti")])
    assert dict(make("log").sampling_coordinates()) == {"tage": "log", "tau": "log"} and not make("").sampling_coordinates()
    # how a parameter is sampled is not part of what the model is: saved results stay valid
    assert components_fingerprint(make("log")) == components_fingerprint(make(""))


def test_errors_name_the_parameter_and_the_fix(tmp_path, monkeypatch):
    from toy_scene import make_toy_scene
    with pytest.raises(ValueError, match="Parameter 'tau'.*\"log\""):
        Parameter("tau", 1.0, coordinate="ln")
    model, _, sps = make_toy_scene(tmp_path, monkeypatch, ["logmass", "tage", "dust2"])
    lo, hi = (np.array(b, float) for b in model.layout.bounds())
    lo[model.theta_index["tau"]] = 0.0
    monkeypatch.setattr(model.layout, "bounds", lambda: (lo, hi))
    with pytest.raises(ValueError, match="'tau'.*above zero"):
        smc.scene_log_coordinates(model, sps)
    t = ratio_target()
    t["log_coordinates"] = None
    with pytest.raises(ValueError, match="no free parameter"):
        smc._space(t, False, "declared")
    with pytest.raises(ValueError, match="step_ceiling"):
        settings(step_ceiling="capped")
