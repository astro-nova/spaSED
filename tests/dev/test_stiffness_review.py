"""Regression probes for the 2026-12-18a development sampler (independent review 2026-12-20, copied into the
repository; Lanczos now also returns the Ritz residual).

Run from the repository root in an environment with spaSED dependencies.
    python -m pytest -q /path/to/test_stiffness_review.py
These probes use temporary checkpoints and no mock data.
"""
import dataclasses
from pathlib import Path
import sys

import numpy as np
import pytest

root = Path.cwd()
sys.path[:0] = [str(root / "tests" / "dev"), str(root / "tests"), str(root)]
import jax
import jax.numpy as jnp
import funnel_reference as fr
from nrpt_targets import funnel_target
from test_nrpt_physical import _linear_grid_target, _small_settings
from spased.dev import nrpt_physical as nr
from spased.dev import physical_kernel as pk
from spased.dev import smc_mutation as sm
from spased.dev import step_calibration as sc


@pytest.fixture(scope="module")
def toy():
    t = funnel_target(n=3)
    spec = t["truth"]["spec"]
    x, _ = fr.reference_draws(spec, np.random.default_rng(1234), 20)
    s = nr.NRPTSettings(n_rounds=5, n_chains_initial=5, n_production=16,
                        n_reference=256, batch_size=8, max_collisions=100,
                        keep_every=1, seed=4, step_ceiling="capped",
                        calibration_every=2, validation_sweeps=16,
                        calibration_on_fail="warn")   # 20a: no tolerable rate set -> validation unresolved;
    return t, x.astype(np.float32), s                    # "warn" lets the stream probes reach production


def test_target_and_dense_curvature(toy):
    t, x, _ = toy
    space = sm._space(t, False)
    spec = t["truth"]["spec"]
    def lp(th):
        return space["log_q"](th) + space["V"](th)
    np.testing.assert_allclose(jax.vmap(lp)(jnp.asarray(x)), fr.log_density(spec, x),
                               rtol=1.e-5, atol=1.e-5)
    lan = sc.lanczos_fn(space, pk.dense_ops, 40)
    a = jnp.tile(jnp.eye(x.shape[1], dtype=jnp.float32)[None], (len(x), 1, 1))
    lam, res, _ritz = lan(jnp.asarray(x), jax.random.split(jax.random.PRNGKey(123), len(x)),
                   a, jnp.zeros_like(jnp.asarray(x)), jnp.ones(len(x), jnp.float32))
    dense = np.linalg.eigvalsh(np.asarray(jax.vmap(jax.hessian(lambda v: -lp(v)))(
        jnp.asarray(x))))[:, -1]
    np.testing.assert_allclose(lam, dense, rtol=1.e-5)
    assert np.max(res) < 1.e-5


def test_validation_and_production_use_disjoint_keys(toy, monkeypatch):
    t, x, s = toy
    orig = nr._keys
    all_keys = []
    def traced(settings, tag, n):
        keys = orig(settings, tag, n)
        all_keys.append(np.asarray(jax.random.key_data(keys)).tobytes())
        return keys
    monkeypatch.setattr(nr, "_keys", traced)
    st = nr.run_nrpt(t, s, init_theta=x[0], verbose=0, progress=False)
    assert st["status"] == "done"
    val = all_keys[-(s.n_production + s.validation_sweeps):-s.n_production]
    prod = all_keys[-s.n_production:]
    assert len(set(val).intersection(prod)) == 0


def test_no_bound_stops_before_production(toy):
    t, x, s = toy
    s = dataclasses.replace(s, calibration_resid_tol=1.e-28, calibration_on_fail="stop")
    st = nr.run_nrpt(t, s, init_theta=x[0], verbose=0, progress=False)
    assert st["status"] == "calibration unresolved", (st["ceiling"]["eps_cap"], st.get("validation"))


def test_uninformative_retry_window_does_not_pass():
    # Every first-stage trajectory diverges. Every retry integrates but rejects.
    n = 512
    P = {k: [np.array([False, True])] * n for k in ("r_elig", "r_adm", "ediv")}
    P.update({k: [np.array([False, False])] * n for k in
              ("acc", "r_take", "r_div", "r_cap", "cap")})
    st = {"prod": P, "betas": [0, 1], "ceiling": {"pred_runaway": [np.nan, 0.]}}
    passed = nr._close_validation(st, nr.NRPTSettings(step_ceiling="retry"), n, False)
    assert not passed, st["validation"]


def _healthy_held_out(n):
    return dict(n=n, k_runaway=[0, 0], alpha=[np.nan, 0.9], objective=[np.nan, 0.01], lambda_unresolved=[0, 0])


def test_uninformative_retry_window_with_valid_calibration_and_held_out_data():
    """The same window with a resolved calibration and a healthy held-out fallback (review 2026-12-20): the check
    reached is the window's own (no accepted final transition), not a missing input."""
    n = 512
    P = {k: [np.array([False, True])] * n for k in ("r_elig", "r_adm", "ediv", "r_num1")}
    P.update({k: [np.array([False, False])] * n for k in ("acc", "r_take", "r_div", "r_cap", "cap")})
    st = {"prod": P, "betas": [0, 1], "ceiling": {"status": [None, sc.STATUS_OK], "n_cal": 32, "k_runaway": [0, 0]}}
    s = nr.NRPTSettings(step_ceiling="retry", validation_max_runaway=0.05)
    assert not nr._close_validation(st, s, n, False, held_out=_healthy_held_out(n))
    va = st["validation"]
    assert va["verdict"][1] == "unresolved" and "no accepted transition" in va["reason"][1]
    assert va["failed_after_ordinary_rejection"][1] == 0 and va["rescues_of_numerical_failures"][1] == 0


def _retry_window(n, resc, retry_div=False, retry_cap=False, elig=True):
    """Every first stage fails numerically; the transitions in ``resc`` are rescued by an accepted retry; the other
    retries complete and reject, or diverge / hit the collision cap where asked; ``elig=False``: no retry at all."""
    P = {k: [np.array([False, True])] * n for k in ("r_adm", "ediv", "r_num1")}
    P["r_elig"] = [np.array([False, elig])] * n
    P["cap"] = [np.array([False, False])] * n
    for key, flag in (("r_div", retry_div), ("r_cap", retry_cap)):
        P[key] = [np.array([False, bool(flag and elig and not r)]) for r in resc]
    P["acc"] = [np.array([False, bool(r)]) for r in resc]
    P["r_take"] = [np.array([False, bool(r and elig)]) for r in resc]
    return {"prod": P, "betas": [0, 1], "ceiling": {"status": [None, sc.STATUS_OK], "n_cal": 32, "k_runaway": [0, 0]}}


def test_retry_ordinary_rejections_are_not_final_runaways():
    """20c (user 2026-12-20): every first stage fails numerically, one in eight is rescued, the other retries complete
    and reject in the ordinary way. As in the capped arm, an ordinary rejection is not a runaway: the rung passes, and
    the earlier count (first-stage failures not rescued) is kept as a diagnostic."""
    n = 512
    resc = (np.arange(n) % 8 == 0)
    st = _retry_window(n, resc)
    s = nr.NRPTSettings(step_ceiling="retry", validation_max_runaway=0.05)
    assert nr._close_validation(st, s, n, False, held_out=_healthy_held_out(n)), st["validation"]["reason"]
    va = st["validation"]
    assert va["final_runaway"][1] == 0 and va["retry_numerical_failure"][1] == 0
    assert va["unrescued_first_stage_failure"][1] == n - resc.sum()
    assert va["rescues_of_numerical_failures"][1] == resc.sum() and va["accepted_after_ordinary_rejection"][1] == 0


@pytest.mark.parametrize("how", ["energy", "collision cap", "no retry"])
def test_retry_numerical_failures_fail_even_with_a_healthy_fallback(how):
    """The final trajectory fails numerically on the unrescued transitions: the retry diverges, hits the collision
    cap, or there was no retry (first step already at or below the cap). The held-out fallback passes; the final
    transitions' runaway rate fails, so the rung fails."""
    n = 512
    resc = (np.arange(n) % 8 == 0)
    st = _retry_window(n, resc, retry_div=how == "energy", retry_cap=how == "collision cap", elig=how != "no retry")
    s = nr.NRPTSettings(step_ceiling="retry", validation_max_runaway=0.05)
    assert not nr._close_validation(st, s, n, False, held_out=_healthy_held_out(n))
    va = st["validation"]
    assert va["verdict"][1] == "fail" and "final transitions" in va["reason"][1]
    assert va["bounds"][1]["held_out"][1] <= 0.05                    # the fallback alone would pass
    expected = n if how == "no retry" else n - resc.sum()            # no retry: nothing is rescued
    assert va["final_runaway"][1] == expected
    assert va["retry_numerical_failure"][1] == (0 if how == "no retry" else n - resc.sum())
    assert va["retry_capped"][1] == (n - resc.sum() if how == "collision cap" else 0)


@pytest.mark.parametrize("arm", ["capped", "retry"])
def test_accepting_readiness_on_resume_still_calibrates(arm, tmp_path):
    t = _linear_grid_target(tag="test_ready_review")
    s = _small_settings(n_rounds=4, n_production=8, readiness="active",
                        readiness_sigma=1.e-9, step_ceiling=arm, calibration_every=2,
                        calibration_on_fail="warn")
    def run(settings):
        return nr.run_nrpt(t, settings, init_theta=t["truth"]["mean"],
                           checkpoint_path=str(tmp_path / "ready.pkl"), verbose=0, progress=False)
    assert run(s)["status"] == "warmup unresolved"
    st = run(dataclasses.replace(s, readiness_accept=True))
    assert st.get("ceiling") is not None and st.get("validation") is not None


def test_top_candidate_preserves_distribution_in_kernel_precision():
    dist = {"eps": np.array([.04]), "L": np.array([5]), "p": np.array([1.])}
    top = sc.candidates(.05, dist, 1, np.float32)[0]
    new, info = sc.cap_distribution(dist, top, 12)
    assert new["L"][0] == 5 and info["mass_capped"] == 0., (new, info)


@pytest.mark.parametrize("bound,limit", [(np.inf, None), (0.1, 1)])
def test_gaussian_retry_flux_and_cap_cases(bound, limit):
    """Analytic unbounded flux, plus separate reflected cap tests."""
    n = 2048
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    keys = jax.random.split(jax.random.PRNGKey(43), n)
    pr = np.array([1., 100.])
    p = np.asarray(jax.vmap(lambda k: jax.random.normal(
        jax.random.split(k)[0], (2,), dtype=dtype))(keys), float)
    x = np.random.default_rng(0).normal(size=p.shape) / np.sqrt(pr)
    if np.isfinite(bound):
        x = x.clip(-.0999, .0999)
    x = np.asarray(jnp.asarray(x, dtype), float)
    A = jnp.tile(jnp.eye(2, dtype=dtype), (n, 1, 1))
    b = jnp.ones(n, dtype)
    c = jnp.zeros(x.shape, dtype)
    def H(q, mom):
        return .5 * np.sum(q*q*pr + mom*mom, axis=1)
    def phi(q, mom, eps, length):
        for _ in range(length):
            mom = mom - .5 * eps * pr * q
            q = q + eps * mom
            mom = mom - .5 * eps * pr * q
        return q, -mom
    space = pk.make_space(lambda x: 0., lambda x: -.5*jnp.sum(x**2*pr),
                          [-bound, -bound], [bound, bound], 2)
    k = pk.make_affine_kernel(space, max_collisions=limit, per_chain_beta=True,
                              per_chain_metric=True)
    r = pk.make_retry_kernel(space, max_collisions=limit)
    e1, L1, e2, L2 = .21, 3, .09, 7
    def lengths(L):
        return jnp.full(n, L, jnp.int32)
    o = k(keys, jnp.asarray(x, dtype), b*e1, lengths(L1), jnp.int32(L1), b, A, c, jnp.zeros(1, dtype))
    with np.errstate(divide="ignore"):
        la = np.log(np.asarray(o[3]))
    u = r(keys, jnp.asarray(x, dtype), b*e1, lengths(L1), b*e2, lengths(L2),
          jnp.int32(L2), b, A, c, jnp.asarray(la))
    rej = ~np.asarray(o[5])
    ok = rej & np.asarray(u[5])
    ghost = ok & np.asarray(u[13])
    assert not np.any(np.asarray(u[2])[~np.asarray(u[5])])
    assert np.all(np.isneginf(np.asarray(u[9])[ghost]))
    assert not np.any(np.asarray(u[2])[ok & (np.asarray(u[9]) == 0)])
    if np.isfinite(bound):
        assert np.any(o[10]) and np.any(rej & np.asarray(u[12])) and ghost.any()
        return
    y, py = phi(x, p, e2, L2)
    H0, Hy = H(x, p), H(y, py)
    a1 = np.exp(np.minimum(0., H0 - H(*phi(x, p, e1, L1))))
    ay = np.exp(np.minimum(0., Hy - H(*phi(y, py, e1, L1))))
    f = np.exp(-H0) * (1-a1)
    g = np.exp(-Hy) * (1-ay)
    flux = f * np.exp(np.asarray(u[3]))
    assert np.any((ay > .01) & (ay < .99) & rej)
    np.testing.assert_allclose(flux[rej], np.minimum(f, g)[rej], rtol=0.,
                               atol=1.e-12 if dtype == jnp.float64 else 1.e-5)
