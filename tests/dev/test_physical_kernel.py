"""Shared reflective kernel in physical coordinates (spased.dev.physical_kernel; design todo/physical_kernel.md).

CPU checks: the luminosity shear (exact inverse, unit Jacobian, independence of the amplitude block); per-chain
metrics and temperatures equal to separate shared calls (the interface a replica-exchange driver needs); the metric
built in shear coordinates (centre and collective block from the samples in w); the boundary rule (no accepted state
outside the box); a known answer with a nonlinear amplitude coupling and an active curved wall, through the
standalone SMC driver. The reflection and dense-metric pieces moved here keep their tests in
test_smc_standalone.py (through the re-exports). Tolerances are test parameters, not method settings.
"""
import numpy as np
import pytest
import jax
import jax.numpy as jnp

from spased.dev import physical_kernel as pk
from spased.dev.smc_mutation import SMCSettings, make_target, run_smc, final_population


def _shear_space(g=None, lo=(0.0, 0.0, 0.0), hi=(3.0, 1.0, 1.0)):
    g = g or (lambda th: jnp.array([2.0 * th[1] ** 2 + jnp.sin(th[2]) + 0.3 * th[0]]))   # depends on th[0] too
    return pk.make_space(lambda th: jnp.zeros((), th.dtype), lambda th: jnp.zeros((), th.dtype), lo, hi, 3,
                         shear={"idx": [0], "x_d": [1.5], "g": g, "names": ["m"]})


def test_shear_inverse_unit_jacobian_and_independence_of_the_amplitude():
    sp = _shear_space()
    rng = np.random.default_rng(0)
    for _ in range(5):
        th = jnp.asarray(rng.uniform([0, 0, 0], [3, 1, 1]), jnp.float32)
        w = pk.to_w(sp, th)
        np.testing.assert_allclose(np.asarray(pk.to_theta(sp, w)), np.asarray(th), atol=1e-6)
        Jw = np.asarray(jax.jacfwd(lambda x: pk.to_w(sp, x))(th), np.float64)
        assert abs(np.linalg.det(Jw) - 1.0) < 1e-6 and abs(Jw[0, 0] - 1.0) < 1e-6   # g ignores the amplitude
        np.testing.assert_allclose(Jw[1:], np.eye(3)[1:], atol=1e-7)                 # phi unchanged
        # the offset is the same whether evaluated at theta or w (amplitude entries set to x_d first)
        np.testing.assert_allclose(np.asarray(pk.shear_offset(sp, th)), np.asarray(pk.shear_offset(sp, w)),
                                   atol=1e-6)
    with pytest.raises(ValueError):
        pk.make_space(lambda t: 0.0, lambda t: 0.0, [0, 0], [1, 1], 2, shear={"idx": [0, 0], "x_d": [1, 1],
                                                                             "g": lambda t: t[:2]})


def _gauss_space(d=3, shear=None):
    P = jnp.asarray(np.diag(np.linspace(4.0, 9.0, d)), jnp.float32)
    mu = jnp.full(d, 0.4, jnp.float32)
    return pk.make_space(lambda th: jnp.zeros((), th.dtype), lambda th: -0.5 * (th - mu) @ P @ (th - mu),
                         np.zeros(d), np.ones(d), d, shear=shear)


def test_per_chain_metric_and_beta_equal_separate_shared_calls():
    d, n = 3, 4
    sp = _gauss_space(d)
    rng = np.random.default_rng(1)
    As = [np.linalg.cholesky(np.diag(rng.uniform(0.05, 0.2, d) ** 2)).astype(np.float32) for _ in range(n)]
    cs = [rng.uniform(0.3, 0.6, d).astype(np.float32) for _ in range(n)]
    betas = np.array([0.1, 0.3, 0.7, 1.0], np.float32)
    th = jnp.asarray(rng.uniform(0.2, 0.8, (n, d)), jnp.float32)
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(3), i))(jnp.arange(n))
    eps = jnp.full(n, 0.3, jnp.float32)
    L = jnp.array([3, 5, 7, 9], jnp.int32)
    kern_pc = pk.make_affine_kernel(sp, per_chain_metric=True, per_chain_beta=True)
    out_pc = kern_pc(keys, th, eps, L, jnp.int32(9), jnp.asarray(betas), jnp.asarray(np.stack(As)),
                     jnp.asarray(np.stack(cs)), jnp.zeros(1))
    kern_sh = pk.make_affine_kernel(sp)
    for i in range(n):
        out_i = kern_sh(keys[i:i + 1], th[i:i + 1], eps[i:i + 1], L[i:i + 1], jnp.int32(9), jnp.asarray(betas[i]),
                        jnp.asarray(As[i]), jnp.asarray(cs[i]), jnp.zeros(1))
        for a, b in zip(out_pc, out_i):
            a, b = np.asarray(a)[i], np.asarray(b)[0]
            if a.dtype.kind in "biu":
                np.testing.assert_array_equal(a, b)
            else:
                np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
    assert len(out_pc) == 12


def test_metric_in_shear_coordinates_uses_the_samples_in_w():
    g = lambda th: jnp.array([2.0 * th[1] ** 2])
    sp = pk.make_space(lambda th: jnp.zeros((), th.dtype), lambda th: jnp.zeros((), th.dtype), [0, 0], [3, 1], 2,
                       metric_parts={"continuity": [], "weighted_predictions": lambda th: th * 3.0},
                       collective={"names": ["m", "phi"], "directions": np.eye(2)},
                       shear={"idx": [0], "x_d": [1.5], "g": g})
    rng = np.random.default_rng(2)
    phi = rng.uniform(0.1, 0.9, 4000)
    u = rng.normal(1.6, 0.1, 4000)                          # tight in u = m + 2 phi^2, wide in m
    TH = np.stack([u - 2 * phi ** 2, phi], 1)
    (A, c, _), info = pk.build_affine_metric(sp, TH, np.ones(len(TH)), 1.0)
    X = np.stack([u, phi], 1)
    np.testing.assert_allclose(c, X.mean(0), atol=1e-4)
    Sig = np.asarray(A, np.float64) @ np.asarray(A, np.float64).T
    np.testing.assert_allclose(Sig, np.cov(X.T), rtol=2e-3, atol=1e-6)     # both collective: the samples' covariance in w
    assert np.sqrt(Sig[0, 0]) < 0.12 < np.std(TH[:, 0])                   # the metric sees the tight u, not m
    assert info["shear"] is not None and info["shear"]["jacobian_offdiag_norm"] > 0


def coupled_target(tag="coupled", mu=0.6, sig=0.15, mu_phi=0.5, s_phi=0.25, lo=(0.0, 0.0), hi=(3.0, 1.0)):
    """theta = (m, phi), uniform prior on the box; V = Gaussian in the 'flux' m + h(phi) (h = 2 phi^2) and in phi.
    The lower wall m >= 0 cuts the posterior along the curve u = h(phi) in shear coordinates (an active curved
    wall). The shear is exact here (g = h). Truth by quadrature."""
    h = lambda p: 2.0 * p ** 2
    lo_a, hi_a = np.asarray(lo, float), np.asarray(hi, float)
    lognorm = -np.log(2 * np.pi * sig * s_phi)

    def V(th):
        return (-0.5 * ((th[0] + h(th[1]) - mu) / sig) ** 2 - 0.5 * ((th[1] - mu_phi) / s_phi) ** 2 + lognorm)

    def wp(th):
        return jnp.stack([(th[0] + h(th[1]) - mu) / sig, (th[1] - mu_phi) / s_phi])

    eps_b = 1e-6
    lo_b, hi_b = lo_a + eps_b, hi_a - eps_b
    band = {"to_u": lambda th: th, "to_theta": lambda u: u, "parts": lambda u: (jnp.zeros((), u.dtype), V(u))}
    cfg = {"patterns": jnp.eye(2, dtype=jnp.float32), "n_per": 1, "width": jnp.asarray(0.5, jnp.float32),
           "max_steps": 8, "lo": jnp.asarray(lo_b, jnp.float32), "hi": jnp.asarray(hi_b, jnp.float32),
           "phys_log_ref": lambda th: jnp.zeros((), th.dtype) - float(np.log(np.prod(hi_a - lo_a)))}
    t = make_target([band], V, lambda rng, n: rng.uniform(lo_b, hi_b, size=(n, 2)), 2, fingerprint=tag,
                    slice_cfg=cfg, collective={"names": ["m", "phi"], "directions": np.eye(2)},
                    metric_parts={"continuity": [], "weighted_predictions": wp},
                    shear={"idx": [0], "x_d": [1.5], "g": lambda th: jnp.array([h(th[1])]), "names": ["m"]})
    gm = lo_a[0] + (np.arange(1500) + 0.5) / 1500 * (hi_a[0] - lo_a[0])
    gp = lo_a[1] + (np.arange(1500) + 0.5) / 1500 * (hi_a[1] - lo_a[1])
    Mg, Pg = np.meshgrid(gm, gp, indexing="ij")
    dens = np.exp(-0.5 * ((Mg + 2 * Pg ** 2 - mu) / sig) ** 2 - 0.5 * ((Pg - mu_phi) / s_phi) ** 2 + lognorm)
    Z = dens.mean()                                         # E_q[e^V] with q uniform on the box
    m = np.array([(dens * Mg).mean(), (dens * Pg).mean()]) / Z
    v = np.array([(dens * Mg ** 2).mean(), (dens * Pg ** 2).mean()]) / Z - m ** 2
    t["truth"] = {"log_Z": np.log(Z), "mean": m, "var": v}
    return t


def test_shear_kernel_known_answer_with_an_active_curved_wall():
    t = coupled_target()
    s = SMCSettings(n_seeds=128, batch_size=128, coordinates="physical_reflective", metric="affine_dense",
                    amplitude_shear=True, chain_length_monitor="V+collective", max_collisions="ndim", seed=23)
    st = run_smc(t, s, progress=False, verbose=0)
    assert st["status"] == "done"
    tr = t["truth"]
    pop = final_population(st)
    assert abs(st["log_Z"] - tr["log_Z"]) < 0.2, (st["log_Z"], tr["log_Z"])
    m, v = pop["theta"].mean(0), pop["theta"].var(0)
    assert np.all(np.abs(m - tr["mean"]) < 0.03), (m, tr["mean"])
    assert np.all((v / tr["var"] > 0.75) & (v / tr["var"] < 1.33)), (v, tr["var"])
    assert np.all(pop["theta"][:, 0] >= 0.0) and np.all(pop["theta"][:, 1] >= 0.0)
    br = [r["boundary_rejections"] for r in st["records"]]
    assert all(b is not None for b in br) and sum(b["total"] for b in br) > 0     # the curved wall was met
    assert all(r["metric"]["shear"] is not None for r in st["records"])


def test_shear_setting_needs_the_affine_metric_and_a_declared_amplitude():
    with pytest.raises(ValueError):
        SMCSettings(coordinates="physical_reflective", amplitude_shear=True)
    t = coupled_target(tag="noshear")
    t["shear"] = None
    s = SMCSettings(n_seeds=16, batch_size=16, coordinates="physical_reflective", metric="affine_dense",
                    amplitude_shear=True, chain_length_monitor="V+collective")
    with pytest.raises(ValueError):
        run_smc(t, s, progress=False, verbose=0)
