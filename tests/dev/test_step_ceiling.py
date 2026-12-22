"""Step ceiling and single-retry delayed rejection (todo/stiffness_remedy_design.md; spased.dev.step_calibration,
physical_kernel.make_retry_kernel / make_involution, nrpt_physical step_ceiling 2026-12-20a).

Checks: the funnel reference against its analytic marginals (numpy); the shared capping rule in the kernel dtype;
the involution Phi(Phi(z)) = z with and without reflections; the unit-Gaussian stability boundary (eps 2: dH = 2 L^2);
the retry kernel with equal stages (the ghost returns to the start's energy); a known answer for the two-stage chain on
a two-parameter funnel (collision cap 100, the design's); the retry stage leaves every chain untouched when nothing is
eligible; the driver's three modes on a small funnel (calibration status, validation, records); validation streams
disjoint from production, resume inside validation and production extension equal to uninterrupted runs.
Tolerances and lengths are test parameters. Independent review probes: test_stiffness_review.py.
"""
import dataclasses

import numpy as np
import pytest

import funnel_reference as fr


def test_funnel_reference_matches_its_analytic_marginals():
    spec = fr.funnel_spec(n=4)
    D, acc = fr.reference_draws(spec, np.random.default_rng(0), 40000)
    an = fr.analytic_unbounded(spec)
    assert acc > 0.999                                          # the box barely truncates
    assert abs(D[:, 0].mean() - 0.5) < 4 * an["s_sd"] / np.sqrt(len(D))
    ratio = D[:, 1:].var(axis=0) / an["x_var"]
    assert np.all(np.abs(ratio - 1) < 0.1)
    P = fr.prior_draws(spec, np.random.default_rng(1), 2000)
    assert np.all(np.abs(P[:, 1:]) <= spec["B"]) and abs(P[:, 0].mean() - 0.5) < 0.05


def test_cap_pair_and_distribution_share_one_rule_in_the_kernel_dtype():
    from spased.dev import step_calibration as sc
    dist = {"eps": np.array([0.01, 0.02, 0.04]), "L": np.array([10, 20, 5]), "p": np.array([0.2, 0.5, 0.3])}
    c = sc.candidates(0.03, dist, 3)
    assert c == sorted(c, reverse=True) and all(np.float32(x) < np.float32(0.03) for x in c)
    assert np.isclose(c[0], 0.015)                              # base = min(limit, top) = 0.03; first half
    c2 = sc.candidates(0.05, dist, 2)
    assert np.isclose(c2[0], 0.04, rtol=1e-6)                   # the top step itself, strictly below the limit
    d2, info = sc.cap_distribution(dist, 0.015, L_max=12)
    np.testing.assert_allclose(d2["eps"], [0.01, 0.015, 0.015], rtol=1e-6)
    np.testing.assert_array_equal(d2["L"], [10, 12, 12])        # 27 -> 12 and 14 -> 12
    assert np.isclose(info["mass_capped"], 0.8) and np.isclose(info["mass_L_limited"], 0.8)
    assert sc.cap_pair(0.01, 10, 0.015, 12) == (0.01, 10, False, False)
    d3, info3 = sc.cap_distribution(dist, c2[0], 12)            # the top candidate: nothing changes, exactly
    np.testing.assert_array_equal(d3["L"], dist["L"])
    np.testing.assert_array_equal(d3["eps"], dist["eps"])
    assert info3["mass_capped"] == 0.0
    assert sc.candidates(np.inf, dist, 3) == [] and sc.candidates(np.nan, dist, 3) == []


def _gauss(prec, bound=np.inf):
    import jax.numpy as jnp
    from spased.dev import physical_kernel as pk
    prec = np.asarray(prec, float)
    d = len(prec)
    return pk.make_space(lambda th: 0.0 * th[0], lambda th: -0.5 * jnp.sum(jnp.asarray(prec, jnp.float32) * th ** 2),
                         np.full(d, -bound), np.full(d, bound), d)


def _ident(C, d):
    import jax.numpy as jnp
    return jnp.tile(jnp.eye(d, dtype=jnp.float32)[None], (C, 1, 1)), jnp.zeros((C, d), jnp.float32)


def test_involution_returns_to_the_start_with_and_without_reflections():
    import jax.numpy as jnp
    from spased.dev import physical_kernel as pk
    rng = np.random.default_rng(3)
    C = 128
    for bound, cap in ((np.inf, None), (0.15, None), (0.15, 100)):
        space = _gauss([1.0, 30.0], bound)
        inv = pk.make_involution(space, max_collisions=cap)
        A, c = _ident(C, 2)
        z0 = rng.uniform(-0.14, 0.14, (C, 2)).astype(np.float32) if np.isfinite(bound) else \
            (rng.standard_normal((C, 2)) * [1.0, 0.18]).astype(np.float32)
        p0 = rng.standard_normal((C, 2)).astype(np.float32)
        eps = jnp.full(C, 0.05, jnp.float32)
        L = jnp.full(C, 20, jnp.int32)
        ones = jnp.ones(C, jnp.float32)
        z1, p1, H0, H1, adm, capd, nc = inv(jnp.asarray(z0), jnp.asarray(p0), eps, L, jnp.int32(20), ones, A, c)
        z2, p2, _, H2, adm2, _, nc2 = inv(z1, p1, eps, L, jnp.int32(20), ones, A, c)
        ok = np.asarray(adm) & np.asarray(adm2)
        assert ok.mean() > 0.9
        if np.isfinite(bound):
            assert np.asarray(nc)[ok].sum() > 0                    # reflections happened
        np.testing.assert_allclose(np.asarray(z2)[ok], z0[ok], atol=2e-4)
        np.testing.assert_allclose(np.asarray(p2)[ok], p0[ok], atol=2e-4)
        np.testing.assert_allclose(np.asarray(H2)[ok], np.asarray(H0)[ok], atol=2e-3)
        assert np.array_equal(np.asarray(nc)[ok], np.asarray(nc2)[ok])   # the same collisions in reverse


def test_unit_gaussian_stability_boundary():
    """eps = 2 on a unit Gaussian from (x, p) = (0, 1): the energy error is 2 L^2 (the bound is not stable)."""
    import jax.numpy as jnp
    from spased.dev import physical_kernel as pk
    space = _gauss([1.0])
    inv = pk.make_involution(space)
    A, c = _ident(1, 1)
    for L in (1, 10, 50):
        _, _, H0, HL, _, _, _ = inv(jnp.zeros((1, 1), jnp.float32), jnp.ones((1, 1), jnp.float32),
                                    jnp.full(1, 2.0, jnp.float32), jnp.full(1, L, jnp.int32), jnp.int32(L),
                                    jnp.ones(1, jnp.float32), A, c)
        np.testing.assert_allclose(float(HL[0] - H0[0]), 2.0 * L ** 2, rtol=1e-4)


def _funnel2(kappa=np.log(1e3), B=10.0):
    import jax.numpy as jnp
    from spased.dev import physical_kernel as pk
    lo, hi = np.array([0.0, -B]), np.array([1.0, B])

    def V(th):
        w = jnp.exp(kappa * th[0])
        return 0.5 * jnp.log(w) - 0.5 * w * th[1] ** 2

    return pk.make_space(lambda th: 0.0 * th[0], V, lo, hi, 2), kappa


def _batch(C, d, seed):
    import jax
    import jax.numpy as jnp
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(seed), i))(jnp.arange(C))
    A, c = _ident(C, d)
    return keys, A, c


def test_retry_kernel_with_equal_stages_ghost_returns_to_the_start_energy():
    """Equal stages: the ghost is Phi(Phi(z)) = z, so log alpha_1(y) = min(0, H(y) - H(z)) = -log(ordinary) when that
    is negative (reflections included: starts next to the walls)."""
    import jax.numpy as jnp
    from spased.dev import physical_kernel as pk
    space, _ = _funnel2()
    C = 256
    keys, A, c = _batch(C, 2, 11)
    rng = np.random.default_rng(2)
    theta = np.column_stack([rng.uniform(0.0, 1.0, C), rng.uniform(-0.05, 0.05, C)]).astype(np.float32)
    theta[: C // 4, 0] = rng.uniform(0.0, 0.01, C // 4)
    theta[C // 4: C // 2, 0] = rng.uniform(0.99, 1.0, C // 4)
    rk = pk.make_retry_kernel(space, max_collisions=100)
    eps = jnp.full(C, 0.02, jnp.float32)
    L = jnp.full(C, 15, jnp.int32)
    o = rk(keys, jnp.asarray(theta), eps, L, eps, L, jnp.int32(15), jnp.ones(C, jnp.float32), A, c,
           jnp.zeros(C, jnp.float32))
    lord, la1y = np.asarray(o[4], float), np.asarray(o[9], float)
    adm = np.asarray(o[5], bool) & np.asarray(o[7], bool)
    assert adm.mean() > 0.9
    neg = adm & (lord < -1e-3)
    assert neg.sum() > 10
    np.testing.assert_allclose(la1y[neg], 0.0, atol=2e-3)       # forward uphill -> the reverse is downhill
    pos = adm & (la1y < -1e-3)
    np.testing.assert_allclose(lord[pos], 0.0, atol=2e-3)


def test_two_stage_chain_known_answer_on_a_funnel():
    """s uniform on [0, 1] and E[x^2] = (1 - e^-kappa) / kappa exactly; the first stage (eps 0.2) is unstable where
    w(s) > 100, the retry (eps 0.05, L 40) stable everywhere; collision cap 100 in both kernels (the design's)."""
    import jax.numpy as jnp
    from spased.dev import physical_kernel as pk
    space, kappa = _funnel2()
    C, T, burn = 512, 500, 100
    k1 = pk.make_affine_kernel(space, 1000.0, 100, per_chain_metric=True, per_chain_beta=True)
    rk = pk.make_retry_kernel(space, max_collisions=100)
    rng = np.random.default_rng(5)
    theta = np.column_stack([rng.uniform(0, 1, C), 0.1 * rng.standard_normal(C)]).astype(np.float32)
    e1, l1, e2, l2 = 0.2, 10, 0.05, 40
    S, X2, n_retry, la1y_seen = [], [], 0, []
    ones = jnp.ones(C, jnp.float32)
    for t in range(T):
        keys, A, c = _batch(C, 2, 1000 + t)
        o = k1(keys, jnp.asarray(theta), jnp.full(C, e1, jnp.float32), jnp.full(C, l1, jnp.int32), jnp.int32(l1),
               ones, A, c, jnp.zeros(1, jnp.float32))
        th1 = np.asarray(o[0])
        take = np.asarray(o[5], bool)
        dH = np.asarray(o[2], np.float64)
        la1 = np.where(np.isfinite(dH), np.minimum(0.0, -dH), -np.inf).astype(np.float32)
        r = rk(keys, jnp.asarray(theta), jnp.full(C, e1, jnp.float32), jnp.full(C, l1, jnp.int32),
               jnp.full(C, e2, jnp.float32), jnp.full(C, l2, jnp.int32), jnp.int32(l2), ones, A, c, jnp.asarray(la1))
        th2, take2 = np.asarray(r[0]), np.asarray(r[2], bool)
        theta = np.where(take[:, None], th1, np.where(take2[:, None], th2, theta)).astype(np.float32)
        n_retry += int(np.sum(~take))
        la1y_seen.append(np.asarray(r[9], float)[~take])
        if t >= burn:
            S.append(theta[:, 0].copy())
            X2.append(theta[:, 1].copy() ** 2)
    S, X2 = np.array(S), np.array(X2)
    la = np.concatenate(la1y_seen)
    assert n_retry > 0.05 * C * T and np.mean(np.isfinite(la) & (la < -1e-3)) > 0.05
    ms, mx = S.mean(axis=0), X2.mean(axis=0)
    ex = (1 - np.exp(-kappa)) / kappa
    z_s = (ms.mean() - 0.5) / (ms.std(ddof=1) / np.sqrt(C))
    z_x = (mx.mean() - ex) / (mx.std(ddof=1) / np.sqrt(C))
    assert abs(z_s) < 4 and abs(z_x) < 4, (z_s, z_x)
    assert abs(S.var() - 1 / 12) < 0.01


def test_retry_stage_without_eligible_chains_changes_nothing():
    """Retry disabled in effect (no finite ceiling, or every first stage accepted): the sweep's outputs are
    untouched, so the chain is the ordinary no-fill chain."""
    from spased.dev import nrpt_physical as nr
    N = 4
    out_all = [np.arange(N * 3, dtype=np.float32).reshape(N, 3), np.zeros(N), np.zeros(N), np.ones(N),
               np.zeros(N), np.array([True, False, False, True])] + [np.zeros(N)] * 6
    before = [x.copy() for x in out_all]
    st = {"ceiling": {"eps_cap": np.full(N, np.inf)}, "L_max_pilot": np.full(N, 10), "slot_of": np.zeros(N, int)}
    rec, cost = nr._retry_stage(None, st, out_all, np.full(N, 0.1), np.full(N, 5), None, None, np.ones(N), None,
                                np.float32, 2)
    assert not rec["elig"].any() and cost["actual"] == 0
    for a, b in zip(out_all, before):
        np.testing.assert_array_equal(a, b)


def _toy_settings(mode, **kw):
    from spased.dev import nrpt_physical as nr
    base = dict(n_rounds=5, n_chains_initial=5, n_production=40, n_reference=256, batch_size=8, max_collisions=100,
                keep_every=1, checkpoint_every=10, seed=4, step_ceiling=mode, calibration_every=2,
                validation_sweeps=16, calibration_on_fail="warn")
    base.update(kw)
    return nr.NRPTSettings(**base)


@pytest.mark.parametrize("mode", ["none", "capped", "retry"])
def test_driver_step_ceiling_modes_on_a_small_funnel(mode, tmp_path):
    from spased.dev import nrpt_physical as nr
    from nrpt_targets import funnel_target
    t = funnel_target(tag=f"funnel_ceiling_{mode}", n=3)
    s = _toy_settings(mode)
    x0 = t["truth"]["reference_draws"](np.random.default_rng(0), 1)[0][0].astype(np.float32)
    ck = str(tmp_path / f"{mode}.pkl")
    st = nr.run_nrpt(t, s, init_theta=x0, checkpoint_path=ck, verbose=0, progress=False)
    assert st["status"] == "done" and len(st["prod"]["V"]) == 40
    if mode == "none":
        assert st.get("ceiling") is None and st.get("validation") is None
        return
    ce, va = st["ceiling"], st["validation"]
    N = len(st["betas"])
    assert ce["n_states"] == 8 and len(ce["status"]) == N
    ok = np.array([ce["status"][k] == "ok" for k in range(1, N)])
    assert ok.mean() > 0.5
    fin = np.isfinite(ce["eps_cap"][1:])
    assert np.array_equal(fin, ok)                              # a finite ceiling exactly where resolved
    assert np.all(np.float32(ce["eps_cap"][1:][ok]) < np.float32(ce["eps_limit"][1:][ok]))
    assert va["n"] == 16 and "pass_all" in va and va["held_out"]["n"] == 8
    if mode == "capped":
        for k in range(1, N):
            if ce["status"][k] == "ok":
                assert np.max(np.float32(st["dist"][k]["eps"])) <= np.float32(ce["eps_cap"][k])
                assert np.max(st["dist"][k]["L"]) <= int(st["L_max_pilot"][k])
    else:
        assert "r_elig" in st["prod"] and len(st["prod"]["r_elig"]) == 40
        rep = nr.nrpt_report(st, t, verbose=False)
        assert "retry" in rep and "ceiling" in rep
    again = nr.run_nrpt(t, s, init_theta=x0, checkpoint_path=ck, verbose=0, progress=False)   # resume: done
    assert again["status"] == "done"


@pytest.mark.parametrize("mode", ["capped", "retry"])
def test_resume_inside_validation_and_extension_equal_uninterrupted(mode, tmp_path):
    from spased.dev import nrpt_physical as nr
    from nrpt_targets import funnel_target
    t = funnel_target(tag=f"funnel_resume_{mode}", n=3)
    s = _toy_settings(mode, n_production=24)
    x0 = t["truth"]["reference_draws"](np.random.default_rng(0), 1)[0][0].astype(np.float32)
    ref = nr.run_nrpt(t, s, init_theta=x0, verbose=0, progress=False)
    n_warm = sum(s.round_sweeps(r) for r in range(1, 5)) + s.round_sweeps(5) // 2       # rounds 1-4 + the last pilot
    ck = str(tmp_path / "mid.pkl")
    mid = nr.run_nrpt(t, s, init_theta=x0, checkpoint_path=ck, verbose=0, progress=False,
                      stop_after_sweeps=n_warm + 7)                # inside the validation window
    assert mid["phase"] == "production" and not mid.get("validated", True)
    end = nr.run_nrpt(t, s, init_theta=x0, checkpoint_path=ck, verbose=0, progress=False)
    np.testing.assert_allclose(np.stack(end["prod"]["V"]), np.stack(ref["prod"]["V"]), rtol=1e-5, atol=1e-5)
    assert end["validation"]["pass_all"] == ref["validation"]["pass_all"]
    ext = nr.run_nrpt(t, dataclasses.replace(s, n_production=40), init_theta=x0, checkpoint_path=ck, verbose=0,
                      progress=False)
    longer = nr.run_nrpt(t, dataclasses.replace(s, n_production=40), init_theta=x0, verbose=0, progress=False)
    np.testing.assert_allclose(np.stack(ext["prod"]["V"]), np.stack(longer["prod"]["V"]), rtol=1e-5, atol=1e-5)
