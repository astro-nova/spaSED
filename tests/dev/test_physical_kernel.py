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


def _per_chain_inputs(n, d, seed):
    rng = np.random.default_rng(seed)
    A = jnp.asarray(np.stack([np.eye(d) * 0.3 for _ in range(n)]), jnp.float32)
    c = jnp.asarray(np.full((n, d), 0.5), jnp.float32)
    th = jnp.asarray(rng.uniform(0.2, 0.8, (n, d)), jnp.float32)
    return A, c, th


def test_filled_kernel_with_one_transition_per_chain_equals_the_single_kernel():
    """fill=True with L_cap < 2 L for every chain: one transition each, the same keys, so outputs 0-11 equal the
    single-transition kernel's; output 12 (transitions) is 1."""
    d, n = 3, 4
    sp = _gauss_space(d)
    A, c, th = _per_chain_inputs(n, d, 2)
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(5), i))(jnp.arange(n))
    eps = jnp.full(n, 0.25, jnp.float32)
    L = jnp.array([5, 6, 7, 9], jnp.int32)
    b = jnp.asarray([0.2, 0.5, 0.8, 1.0], jnp.float32)
    args = (keys, th, eps, L, jnp.int32(9), b, A, c, jnp.zeros(1))
    one = pk.make_affine_kernel(sp, per_chain_metric=True, per_chain_beta=True)(*args)
    fil = pk.make_affine_kernel(sp, per_chain_metric=True, per_chain_beta=True, fill=True)(*args)
    assert len(fil) == 18                                  # 15-17 (2026-12-20): paired movement, event counts
    np.testing.assert_array_equal(np.asarray(fil[12]), 1)
    np.testing.assert_allclose(np.asarray(fil[15]), np.asarray(one[3]) * np.asarray(one[4]), rtol=1e-5, atol=1e-7)
    np.testing.assert_array_equal(np.asarray(fil[16]), np.asarray(fil[14]).astype(int))
    for a, b_ in zip(one, fil[:12]):
        a, b_ = np.asarray(a), np.asarray(b_)
        if a.dtype.kind in "biu":
            np.testing.assert_array_equal(a, b_)
        else:
            np.testing.assert_allclose(a, b_, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(np.asarray(fil[13]), np.asarray(one[5]).astype(int))


def test_filled_kernel_transition_counts_and_known_answer():
    """floor(L_cap / L) transitions per chain; a known answer (the box-truncated Gaussian of _gauss_space, moments by
    quadrature) from many chains with L drawn per sweep, so every chain makes a varying number of transitions."""
    d, n = 3, 256
    sp = _gauss_space(d)
    A, c, th = _per_chain_inputs(n, d, 4)
    kern = pk.make_affine_kernel(sp, per_chain_metric=True, per_chain_beta=True, fill=True)
    b = jnp.ones(n, jnp.float32)
    eps = jnp.full(n, 0.3, jnp.float32)
    L0 = jnp.asarray(np.tile([2, 3, 9, 4], n // 4), jnp.int32)
    out = kern(jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(0), i))(jnp.arange(n)), th, eps, L0,
               jnp.int32(9), b, A, c, jnp.zeros(1))
    np.testing.assert_array_equal(np.asarray(out[12])[:4], [4, 3, 1, 2])
    assert np.all(np.asarray(out[13]) <= np.asarray(out[12]))
    rng = np.random.default_rng(7)
    for sweep in range(150):
        L = rng.integers(1, 7, n)
        keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(100 + sweep), i))(jnp.arange(n))
        out = kern(keys, th, eps, jnp.asarray(L, jnp.int32), jnp.int32(int(L.max())), b, A, c, jnp.zeros(1))
        th = out[0]
    x = np.asarray(th, np.float64)
    assert np.all((x >= 0) & (x <= 1))
    grid = np.linspace(0.0, 1.0, 20001)
    for i, p_ in enumerate(np.linspace(4.0, 9.0, d)):
        w = np.exp(-0.5 * p_ * (grid - 0.4) ** 2)
        m = np.sum(w * grid) / np.sum(w)
        sd = np.sqrt(np.sum(w * (grid - m) ** 2) / np.sum(w))
        assert abs(x[:, i].mean() - m) < 4 * sd / np.sqrt(n), (i, x[:, i].mean(), m)
        assert 0.8 < x[:, i].std() / sd < 1.2, (i, x[:, i].std(), sd)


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


# ---------------------------------------------------------------------------
# stage-adaptive shear strength (design todo/physical_kernel.md § Stage-adaptive shear strength, reviewed)
# ---------------------------------------------------------------------------

def test_fixed_strength_map_is_exact_for_any_s_and_none_is_the_full_shear():
    sp = _shear_space()
    rng = np.random.default_rng(4)
    for s_val in (0.37, -0.4, 1.3, 0.0):
        s_ = jnp.asarray([s_val], jnp.float32)
        for _ in range(3):
            th = jnp.asarray(rng.uniform([0, 0, 0], [3, 1, 1]), jnp.float32)
            w = pk.to_w(sp, th, s_)
            np.testing.assert_allclose(np.asarray(pk.to_theta(sp, w, s_)), np.asarray(th), atol=1e-6)
            Jw = np.asarray(jax.jacfwd(lambda x: pk.to_w(sp, x, s_))(th), np.float64)
            assert abs(np.linalg.det(Jw) - 1.0) < 1e-6
            # float32: w[0] reaches ~7, one ulp ~5e-7, so the difference w[0] - th[0] carries ~1e-6
            np.testing.assert_allclose(float(w[0] - th[0]), s_val * float(pk.shear_offset(sp, th)[0]), atol=3e-6)
            if s_val == 0.0:
                np.testing.assert_array_equal(np.asarray(w), np.asarray(th))
    th = jnp.asarray([1.0, 0.4, 0.6], jnp.float32)
    np.testing.assert_array_equal(np.asarray(pk.to_w(sp, th)), np.asarray(pk.to_w(sp, th, jnp.ones(1))))


def _field_space(n_pix=4, const_entry=3):
    """theta = (m_1..m_n, phi_1..phi_n): one amplitude field on a 2 x 2 grid, g_e = 0.5 phi_e + 0.3 phi_e^2 per
    entry, except entry ``const_entry`` whose g is constant (an unresolved variance)."""
    d = 2 * n_pix
    idx = np.arange(n_pix)

    def g(th):
        phi = th[n_pix:]
        out = 0.5 * phi + 0.3 * phi ** 2
        return out.at[const_entry].set(0.7) if const_entry is not None else out
    return pk.make_space(lambda th: jnp.zeros((), th.dtype), lambda th: jnp.zeros((), th.dtype), np.full(d, -5.0),
                         np.full(d, 5.0), d, shear={"idx": idx, "x_d": np.zeros(n_pix), "g": g, "names": ["m"]})


def test_strength_estimator_recovers_known_slopes_pooled_and_unresolved_entries():
    n_pix = 4
    sp = _field_space(n_pix)
    rng = np.random.default_rng(8)
    n = 20000
    phi = rng.uniform(-1.0, 1.0, (n, n_pix))
    g = 0.5 * phi + 0.3 * phi ** 2
    g[:, 3] = 0.7
    b = np.array([0.0, 0.5, 1.0, 0.8])                     # m_e = c_e - b_e g_e + independent noise
    m = 1.0 - b * g + rng.normal(0, 0.05, (n, n_pix))
    TH = np.concatenate([m, phi], axis=1).astype(np.float32)
    W = rng.uniform(0.2, 1.0, n)
    groups = rng.integers(0, 2, n)
    s_pp, info = pk.shear_strength(sp, TH, W, kind="per_pixel", groups=groups, grid_shape=(2, 2), batch=4096)
    np.testing.assert_allclose(s_pp[:3], b[:3], atol=0.02)
    assert s_pp[3] == 0.0 and info["unresolved"] == 1                  # constant g: no shear for that entry
    assert info["split_half"]["rms_difference"] is not None and info["split_half"]["rms_difference"] < 0.05
    assert info["fields"][0]["neighbour_abs_diff_50_95_max"] is not None
    # pooled: -sum cov / sum var over the resolved entries, from the same weighted moments (NumPy reference)
    Wn = W / W.sum()
    mm, gm = Wn @ m, Wn @ g
    cov = Wn @ ((m - mm) * (g - gm))
    var = Wn @ ((g - gm) ** 2)
    ref = -cov[:3].sum() / var[:3].sum()
    s_po, info_po = pk.shear_strength(sp, TH, W, kind="pooled")
    np.testing.assert_allclose(s_po[:3], ref, rtol=1e-4)
    assert s_po[3] == 0.0 and info_po["kind"] == "pooled"
    with pytest.raises(ValueError):
        pk.shear_strength(sp, TH, W, kind="x")


def test_zero_strength_kernel_equals_the_no_shear_kernel_away_from_the_walls():
    """s = 0 makes w = theta; with no wall met, the shear kernel (amplitude walls by rejection) and the no-shear
    kernel (reflections) take identical trajectories."""
    d = 3
    P = jnp.asarray(np.diag([30.0, 40.0, 50.0]), jnp.float32)
    mu = jnp.asarray([1.5, 0.5, 0.5], jnp.float32)
    log_q = lambda th: jnp.zeros((), th.dtype)
    V = lambda th: -0.5 * (th - mu) @ P @ (th - mu)
    lo, hi = np.array([-50.0, -50.0, -50.0]), np.array([50.0, 50.0, 50.0])
    g = lambda th: jnp.array([2.0 * th[1] ** 2 + jnp.sin(th[2])])
    sp_sh = pk.make_space(log_q, V, lo, hi, d, shear={"idx": [0], "x_d": [0.0], "g": g, "names": ["m"]})
    sp_no = pk.make_space(log_q, V, lo, hi, d)
    n = 8
    rng = np.random.default_rng(9)
    th = jnp.asarray(np.asarray(mu) + rng.normal(0, 0.15, (n, d)), jnp.float32)
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(5), i))(jnp.arange(n))
    eps, L = jnp.full(n, 0.2, jnp.float32), jnp.full(n, 6, jnp.int32)
    A = jnp.asarray(np.diag([0.18, 0.16, 0.14]), jnp.float32)
    c = mu
    out_s = pk.make_affine_kernel(sp_sh, strength_arg=True)(keys, th, eps, L, jnp.int32(6), jnp.float32(1.0), A, c,
                                                          jnp.zeros(1, jnp.float32))
    out_n = pk.make_affine_kernel(sp_no)(keys, th, eps, L, jnp.int32(6), jnp.float32(1.0), A, c, jnp.zeros(1))
    for j in (0, 1, 2, 3):
        np.testing.assert_allclose(np.asarray(out_s[j]), np.asarray(out_n[j]), rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(np.asarray(out_s[5]), np.asarray(out_n[5]))          # accepted (bool)
    assert not np.any(np.asarray(out_s[11]))
    out_h = pk.make_affine_kernel(sp_sh, strength_arg=True)(keys, th, eps, L, jnp.int32(6), jnp.float32(1.0), A, c,
                                                          jnp.full(1, 0.5, jnp.float32))
    assert not np.allclose(np.asarray(out_h[2]), np.asarray(out_n[2]))   # a non-zero strength changes the dynamics


def test_metric_with_strength_carries_it_and_unit_strength_is_the_full_shear():
    g = lambda th: jnp.array([2.0 * th[1] ** 2])
    sp = pk.make_space(lambda th: jnp.zeros((), th.dtype), lambda th: jnp.zeros((), th.dtype), [0, 0], [3, 1], 2,
                       metric_parts={"continuity": [], "weighted_predictions": lambda th: th * 3.0},
                       collective={"names": ["m", "phi"], "directions": np.eye(2)},
                       shear={"idx": [0], "x_d": [1.5], "g": g})
    rng = np.random.default_rng(2)
    phi = rng.uniform(0.1, 0.9, 2000)
    TH = np.stack([rng.normal(1.6, 0.1, 2000) - 2 * phi ** 2, phi], 1)
    (A0, c0, u0), _ = pk.build_affine_metric(sp, TH, np.ones(len(TH)), 1.0)
    (A1, c1, u1), _ = pk.build_affine_metric(sp, TH, np.ones(len(TH)), 1.0, strength=np.ones(1))
    np.testing.assert_allclose(A1, A0, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(c1, c0, rtol=1e-5, atol=1e-7)
    assert u0.shape == (1,) and u0[0] == 0.0 and u1[0] == 1.0
    (_, ch, uh), _ = pk.build_affine_metric(sp, TH, np.ones(len(TH)), 1.0, strength=np.full(1, 0.25))
    assert uh[0] == np.float32(0.25)
    np.testing.assert_allclose(ch[0], np.mean(TH[:, 0] + 0.25 * 2 * TH[:, 1] ** 2), atol=1e-4)


def test_shear_strength_setting_validation():
    with pytest.raises(ValueError):
        SMCSettings(coordinates="physical_reflective", metric="affine_dense", shear_strength="per_pixel")
    with pytest.raises(ValueError):
        SMCSettings(coordinates="physical_reflective", metric="affine_dense", amplitude_shear=True,
                    shear_strength="median")
    SMCSettings(coordinates="physical_reflective", metric="affine_dense", amplitude_shear=True,
                shear_strength="pooled")


def test_adaptive_strength_known_answer_with_an_active_curved_wall():
    """The coupled target (nonlinear coupling, active curved wall) with the strength estimated per stage: exact
    (log Z, means, variances against quadrature), and s recorded per stage, ~0 at the first stage (prior) and
    approaching 1 where the data fix the flux m + h(phi)."""
    t = coupled_target(tag="coupled_adaptive")
    s = SMCSettings(n_seeds=128, batch_size=128, coordinates="physical_reflective", metric="affine_dense",
                    amplitude_shear=True, shear_strength="per_pixel", chain_length_monitor="V+collective",
                    max_collisions="ndim", seed=29)
    st = run_smc(t, s, progress=False, verbose=0)
    assert st["status"] == "done"
    tr = t["truth"]
    pop = final_population(st)
    assert abs(st["log_Z"] - tr["log_Z"]) < 0.2, (st["log_Z"], tr["log_Z"])
    m, v = pop["theta"].mean(0), pop["theta"].var(0)
    assert np.all(np.abs(m - tr["mean"]) < 0.03), (m, tr["mean"])
    assert np.all((v / tr["var"] > 0.75) & (v / tr["var"] < 1.33)), (v, tr["var"])
    assert np.all(pop["theta"][:, 0] >= 0.0) and np.all(pop["theta"][:, 1] >= 0.0)
    # s is estimated from each stage's reweighted population (targeting its new beta): on this 2-D target stage 1
    # already sits at a beta where the data couple m and phi (3 stages to beta = 1), so s rises with beta from there
    # (observed 0.42 / 0.60 / 0.76); the prior itself is checked on exact draws below
    ss = [r["metric"]["shear_strength"]["fields"][0]["quantiles_0_5_25_50_75_95_100"][3] for r in st["records"]]
    betas = [r["beta_new"] for r in st["records"]]
    assert all(b_ > a_ for a_, b_ in zip(ss, ss[1:])) and ss[-1] > 0.5, (ss, betas)
    # the prior: m and phi independent, so s ~ 0 up to estimator noise (sd ~ sd(m) / (sd(g) sqrt(n)) ~ 0.04 here)
    th0 = np.asarray(t["sample_reference"](np.random.default_rng(3), 1280), np.float32)
    s0, _ = pk.shear_strength(pk.make_space(lambda th: jnp.zeros((), th.dtype), t["V_theta"], [0.0, 0.0],
                                            [3.0, 1.0], 2, shear=t["shear"]), th0, np.ones(len(th0)))
    assert abs(s0[0]) < 0.2, s0


def _spatial_nuisance_target(tag="spatial_nuisance"):
    """A 3 x 3 grid with an amplitude field m and a spatial nuisance field phi (each with a continuity prior, in V),
    the flux m_p + a_p phi_p observed in every pixel with weights from bright (centre) to faint (corners), and phi_p
    observed weakly (a colour). Linear in theta, so the shear g_p = a_p phi_p is linear and the tempered target at
    beta = 1 is a proper Gaussian; the box is +-5 sd around it, so log Z, means and variances are exact. Unlike the
    toy scene, the field that enters g is spatial."""
    ny = nx = 3
    npx = ny * nx
    d = 2 * npx
    yy, xx = np.divmod(np.arange(npx), nx)
    r2 = (yy - 1) ** 2 + (xx - 1) ** 2
    wf = 400.0 * np.exp(-1.5 * r2)                          # flux precision: bright centre, faint corners
    a = 0.6 + 0.1 * np.arange(npx) / npx
    Q = pk.continuity_dense({"continuity": [
        {"idx": np.arange(npx).reshape(ny, nx, 1), "prec": [4.0]},
        {"idx": (npx + np.arange(npx)).reshape(ny, nx, 1), "prec": [10.0]}]}, d)
    J = np.zeros((2 * npx, d))
    J[np.arange(npx), np.arange(npx)] = np.sqrt(wf)
    J[np.arange(npx), npx + np.arange(npx)] = np.sqrt(wf) * a
    J[npx + np.arange(npx), npx + np.arange(npx)] = 1.0     # colour: phi_p at unit precision
    th_true = np.concatenate([1.0 + 0.1 * np.arange(npx), 0.3 * np.cos(np.arange(npx))])
    data = J @ th_true + np.random.default_rng(12).standard_normal(J.shape[0])
    Pm = Q + J.T @ J
    mean = np.linalg.solve(Pm, J.T @ data)
    cov = np.linalg.inv(Pm)
    sd = np.sqrt(np.diag(cov))
    lo, hi = mean - 5 * sd, mean + 5 * sd
    v_star = -0.5 * np.sum((J @ mean - data) ** 2) - 0.5 * mean @ Q @ mean
    log_Z = v_star + 0.5 * d * np.log(2 * np.pi) - 0.5 * np.linalg.slogdet(Pm)[1] - float(np.sum(np.log(hi - lo)))
    Jj, dj, Qj = jnp.asarray(J, jnp.float32), jnp.asarray(data, jnp.float32), jnp.asarray(Q, jnp.float32)
    aj = jnp.asarray(a, jnp.float32)

    def V(th):
        r = Jj @ th - dj
        return -0.5 * jnp.sum(r ** 2) - 0.5 * th @ Qj @ th

    band = {"to_u": lambda th: th, "to_theta": lambda u: u, "parts": lambda u: (jnp.zeros((), u.dtype), V(u))}
    cfg = {"patterns": jnp.eye(d, dtype=jnp.float32), "n_per": 1, "width": jnp.asarray(0.5, jnp.float32),
           "max_steps": 8, "lo": jnp.asarray(lo, jnp.float32), "hi": jnp.asarray(hi, jnp.float32),
           "phys_log_ref": lambda th: jnp.zeros((), th.dtype) - float(np.sum(np.log(hi - lo)))}
    D_ = np.zeros((2, d))
    D_[0, :npx] = 1.0
    D_[1, npx:] = 1.0
    t = make_target([band], V, lambda rng, n: rng.uniform(lo, hi, size=(n, d)), d, fingerprint=tag, slice_cfg=cfg,
                    collective={"names": ["m", "phi"], "directions": D_},
                    metric_parts={"continuity": [{"idx": np.arange(npx).reshape(ny, nx, 1), "prec": [4.0]},
                                                 {"idx": (npx + np.arange(npx)).reshape(ny, nx, 1), "prec": [10.0]}],
                                  "weighted_predictions": lambda th: Jj @ th},
                    shear={"idx": np.arange(npx), "x_d": np.zeros(npx),
                           "g": lambda th: aj * th[npx:], "names": ["m"]})
    t["truth"] = {"log_Z": log_Z, "mean": mean, "sd": sd, "bright": r2 == 0, "faint": r2 == 2}
    return t


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["per_pixel", "pooled"])
def test_adaptive_strength_known_answer_with_a_spatial_nuisance_field(kind):
    t = _spatial_nuisance_target(tag=f"spatial_nuisance_{kind}")
    s = SMCSettings(n_seeds=64, batch_size=64, coordinates="physical_reflective", metric="affine_dense",
                    amplitude_shear=True, shear_strength=kind, chain_length_monitor="V+collective",
                    max_collisions="ndim", max_chain_length=640, seed=37)
    st = run_smc(t, s, progress=False, verbose=0)
    hist = [(r["stage"], round(r["beta_new"], 6), r["P"], round(r["acceptance"], 2),
             r["metric"]["shear_strength"]["fields"][0]["quantiles_0_5_25_50_75_95_100"]) for r in st["records"]]
    assert st["status"] == "done", (st["status"], hist)
    tr = t["truth"]
    pop = final_population(st)
    assert abs(st["log_Z"] - tr["log_Z"]) < 0.4, (st["log_Z"], tr["log_Z"])
    m, sdv = pop["theta"].mean(0), pop["theta"].std(0)
    assert np.all(np.abs(m - tr["mean"]) < 0.25 * tr["sd"]), (m - tr["mean"]) / tr["sd"]
    assert np.all((sdv / tr["sd"] > 0.8) & (sdv / tr["sd"] < 1.25)), sdv / tr["sd"]
    info = st["records"][-1]["metric"]["shear_strength"]
    assert info["kind"] == kind and info["unresolved"] == 0 and info.get("split_half") is not None
