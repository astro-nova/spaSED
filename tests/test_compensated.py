"""Feature-preserving map (map B) and the orbit window rule on toy problems."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

import itertools

from spased.fitting.jax_compensated import (make_context, make_kernels, edge_z, edge_x,
                                            edge_logh, orbit_window_step, _orbit_window, _spec)


def _toy(seed=0):
    n_pix, n_band = 5, 4
    rng = np.random.default_rng(seed)
    c, d, e2 = rng.normal(size=n_band), rng.normal(size=n_band), 0.5 * rng.normal(size=n_band)
    g = 0.3 * rng.normal(size=n_band)
    shi = np.array([0, 1])
    pbi = np.stack([2 + np.arange(n_pix), 2 + n_pix + np.arange(n_pix)], 1)
    lo = np.r_[-1.0, 0.0, np.full(n_pix, 4.0), np.full(n_pix, -2.0)]
    hi = np.r_[1.0, 3.0, np.full(n_pix, 12.0), np.full(n_pix, 2.0)]

    def flux(th):
        a, y = th[pbi[:, 0]][:, None], th[pbi[:, 1]][:, None]
        lf = ((a - 8.0) * np.log(10.0) + c * y + d * th[0] + e2 * th[1] + g * y * th[0]
              + 0.2 * jnp.sin(y + jnp.arange(n_band)))
        return jnp.exp(lf)

    th0 = np.r_[0.2, 1.1, 8.0 + 0.1 * rng.normal(size=n_pix), 0.3 * rng.normal(size=n_pix)]
    data = np.asarray(flux(jnp.asarray(th0, jnp.float32)))

    def log_prior(th):
        return -0.5 * th[0] ** 2 - 0.5 * (th[1] - 1.0) ** 2 - 0.5 * jnp.sum(jnp.diff(th[pbi[:, 1]]) ** 2)

    def log_like(th):
        return -0.5 * jnp.sum(100.0 * (flux(th) - data) ** 2)

    ctx = make_context(flux, log_prior, log_like, lo, hi, 0.34 * (hi - lo), pbi, shi,
                       np.full((n_pix, n_band), 10.0), fol_fields=["a", "y"],
                       sh_names=["s1", "s2"], amplitude_names=["a"])
    kern = make_kernels(ctx)
    # feature rows as the settings build them (P = U^T J^T W at a state), so each
    # pixel block A = P J is well conditioned; random rows give near-singular blocks
    probe = _spec(kern, U=np.broadcast_to(np.eye(2), (n_pix, 2, 2)).copy())
    Jp = np.asarray(kern.factors_at(jnp.asarray(th0, jnp.float32), probe)["Jp"])
    P = np.swapaxes(Jp, 1, 2) * (1.0 + 0.2 * rng.normal(size=(n_pix, 2, n_band)))
    V = np.zeros((n_pix, kern.M, n_band))
    V[:, 0] = rng.normal(size=(n_pix, n_band))
    base = dict(U=np.broadcast_to(np.eye(2), (n_pix, 2, 2)).copy(), P=P, act=np.ones((n_pix, 2)),
                e_sh=np.array([1.0, 0.0]))
    border = _spec(kern, Us=np.array([[0.0, 0.0], [1.0, 0.0]]), V=V,
                   act_s=np.array([1.0, 0.0]), **base)
    noborder = _spec(kern, **base)
    damped = _spec(kern, damp=np.full((n_pix, 2), 2.0), **base)
    return kern, jnp.asarray(th0, jnp.float32), border, noborder, damped


TOL = {"c": jnp.float32(1e-3), "rt": jnp.float32(1e-4), "cond": jnp.float32(1e7)}


def test_edge_coordinates():
    lo, hi, e = 4.0, 12.0, 0.16
    x = jnp.asarray([4.0 + 1e-4, 4.05, 4.16, 7.0, 11.9, 12.0 - 1e-3], jnp.float32)
    z = edge_z(x, lo, hi, e)
    np.testing.assert_allclose(edge_x(z, lo, hi, e), x, rtol=0, atol=2e-6)
    dxdz = jax.vmap(jax.grad(lambda zz: edge_x(zz, lo, hi, e)))(z)
    np.testing.assert_allclose(np.log(dxdz), edge_logh(x, lo, hi, e), atol=1e-4)


@pytest.mark.parametrize("which", ["border", "noborder", "damped"])
def test_link_round_trip(which):
    kern, th0, border, noborder, damped = _toy()
    sp = dict(border=border, noborder=noborder, damped=damped)[which]
    fac0 = kern.factors_at(th0, sp)
    th1, fac1, ok, info = kern.link(th0, fac0, jnp.float32(0.05), sp, 6, 2, TOL)
    assert bool(ok), info
    assert float(info["rt"]) < 1e-4
    th1b, _, ok_b, _ = kern.link(th1, fac1, jnp.float32(-0.05), sp, 6, 2, TOL)
    assert bool(ok_b)
    np.testing.assert_allclose(np.asarray(th1b), np.asarray(th0), atol=2e-5)


def test_features_preserved():
    kern, th0, border, _, _ = _toy()
    fac0 = kern.factors_at(th0, border)
    th1, fac1, ok, _ = kern.link(th0, fac0, jnp.float32(0.05), border, 6, 2, TOL)
    P, V = np.asarray(border["P"]), np.asarray(border["V"])
    l0, l1 = np.asarray(fac0["l"]), np.asarray(fac1["l"])
    np.testing.assert_allclose(np.einsum("pkb,pb->pk", P, l1 - l0), 0.0, atol=2e-4)
    G = lambda fac: np.einsum("pmb,pb->m", V, np.asarray(fac["fh"]))[0]
    assert abs(G(fac1) - G(fac0)) < 1e-3 * abs(G(fac0)) + 1e-3
    assert abs(float(th1[1] - th0[1])) > 1e-4                           # the shared follower moved


def test_logdet_formula_matches_solver():
    kern, th0, border, noborder, damped = _toy()
    pix = jnp.arange(kern.ctx["n_pix"])
    dense, formula = kern.solver_logdet_dense(th0, jnp.float32(0.05), border, 8, 2, pix)
    assert abs(float(formula)) > 1e-4                                   # non-trivial Jacobian
    assert abs(float(dense - formula)) < 2e-3
    exact, formula0 = kern.solver_logdet_pixel(th0, jnp.float32(0.05), noborder, 8, 2)
    assert abs(float(exact - formula0)) < 2e-3
    exact_d, formula_d = kern.solver_logdet_pixel(th0, jnp.float32(0.05), damped, 8, 2)
    assert abs(float(exact_d - formula_d)) < 2e-3
    assert abs(float(formula_d - formula0)) > 1e-5                      # the damping changes the map
    border_d = dict(border, damp=damped["damp"], damp_s=jnp.asarray([1.5, 0.0], jnp.float32)[:kern.M])
    dense_d, formula_bd = kern.solver_logdet_dense(th0, jnp.float32(0.05), border_d, 8, 2, pix)
    assert abs(float(dense_d - formula_bd)) < 2e-3


def test_damped_features_preserved():
    kern, th0, _, _, damped = _toy()
    fac0 = kern.factors_at(th0, damped)
    th1, fac1, ok, _ = kern.link(th0, fac0, jnp.float32(0.05), damped, 6, 2, TOL)
    assert bool(ok)
    P, U = np.asarray(damped["P"]), np.asarray(damped["U"])
    # follower coordinates: U is the identity here, so c = z of (a, y)
    pbi = kern.ctx["pbi"]
    lo, hi, e = (np.broadcast_to(kern.ctx[k], pbi.shape) for k in ("fol_lo", "fol_hi", "fol_e"))
    z = lambda th: np.asarray(edge_z(jnp.asarray(np.asarray(th)[pbi]), lo, hi, e))
    phi = lambda th, fac: (np.einsum("pkb,pb->pk", P, np.asarray(fac["l"]))
                           + np.asarray(damped["damp"]) * z(th))
    np.testing.assert_allclose(phi(th1, fac1) - phi(th0, fac0), 0.0, atol=3e-4)


def test_orbit_window_stationary():
    """Lattice orbit with planted failed links: the window rule samples the
    weights within the start's component."""
    lw = lambda k: -0.5 * (k / 1.2) ** 2 + 0.3 * k

    def link_fn(st, sign):
        k = st["theta"][0]
        k1 = k + sign
        lo = jnp.minimum(k, k1)
        bad = (lo == 1.0) | (lo == -3.0)                                # edges 1-2 and -3..-2 fail
        return dict(theta=st["theta"] + sign, logw=lw(k1)), ~bad

    def step(st, key):
        th, _, _ = orbit_window_step(key, st, link_fn, 3)
        return dict(theta=th, logw=lw(th[0])), th[0]

    st0 = dict(theta=jnp.zeros(1, jnp.float32), logw=lw(jnp.float32(0.0)))
    _, ks = jax.lax.scan(step, st0, jax.random.split(jax.random.PRNGKey(0), 40000))
    ks = np.asarray(ks)
    comp = np.arange(-2, 2)
    assert set(np.unique(ks)) <= set(comp.tolist())
    w = np.exp(lw(comp.astype(float)))
    w /= w.sum()
    freq = np.array([(ks == k).mean() for k in comp])
    np.testing.assert_allclose(freq, w, atol=0.015)


def test_unbordered_build_matches_padded_spec():
    """The build without shared-follower slots gives the same link as a
    bordered-shape spec whose border is inactive."""
    kern, th0, _, noborder, _ = _toy()
    nb0 = dict(noborder, Us=jnp.zeros((2, 0), jnp.float32), V=jnp.zeros((5, 0, 4), jnp.float32),
               act_s=jnp.zeros((0,), jnp.float32), damp_s=jnp.zeros((0,), jnp.float32))
    out = []
    for sp in (noborder, nb0):
        fac0 = kern.factors_at(th0, sp)
        out.append(kern.link(th0, fac0, jnp.float32(0.05), sp, 6, 2, TOL) + (fac0,))
    (t_a, f_a, ok_a, _, g_a), (t_b, f_b, ok_b, _, g_b) = out
    assert bool(ok_a) and bool(ok_b)
    np.testing.assert_allclose(np.asarray(t_a), np.asarray(t_b), atol=1e-6)
    np.testing.assert_allclose(float(g_a["logdet"] - f_a["logdet"]),
                               float(g_b["logdet"] - f_b["logdet"]), atol=1e-5)


def _window_oracle(start, bad, L, r, n_states=7):
    """The window rule on a path: at most r links back and L-1-r forward from
    the start, each side stopping at its first failed edge."""
    back, k = [], start
    for _ in range(r):
        if k - 1 < 0 or bad[k - 1]:
            break
        k -= 1
        back.append(k)
    fwd, k = [], start
    for _ in range(L - 1 - r):
        if k + 1 > n_states - 1 or bad[k]:
            break
        k += 1
        fwd.append(k)
    return back, fwd


@pytest.mark.parametrize("L", range(1, 10))
def test_window_matches_oracle(L):
    """Single-loop schedule: the same reached points as the rule, for every
    failed-edge pattern on a 7-state path, every start and every offset."""
    grid = [(p, s, r) for p in itertools.product([False, True], repeat=6)
            for s in range(7) for r in range(L)]
    P = jnp.asarray([g[0] for g in grid])
    S = jnp.asarray([g[1] for g in grid], jnp.float32)
    R = jnp.asarray([g[2] for g in grid], jnp.int32)

    def one(bad, s, r):
        def link_fn(st, sign):
            k = st["theta"][0]
            k1 = k + sign
            lo = jnp.clip(jnp.minimum(k, k1), 0, 5).astype(jnp.int32)
            ok = (k1 >= 0) & (k1 <= 6) & ~bad[lo]
            return dict(theta=st["theta"] + sign, logw=k1), ok
        return _orbit_window(dict(theta=s[None], logw=s), link_fn, L, r)

    bt_b, bl_b, bt_f, bl_f = (np.asarray(a) for a in jax.jit(jax.vmap(one))(P, S, R))
    for i, (bad, s, r) in enumerate(grid):
        back, fwd = _window_oracle(s, bad, L, r)
        got_b = [int(v) for v in bl_b[i] if np.isfinite(v)]
        got_f = [int(v) for v in bl_f[i] if np.isfinite(v)]
        assert (got_b, got_f) == (back, fwd), (bad, s, r)
        assert np.all(np.isinf(bl_b[i][len(back):])) and np.all(np.isinf(bl_f[i][len(fwd):]))
        np.testing.assert_array_equal(bt_b[i][:len(back), 0], back)
        np.testing.assert_array_equal(bt_f[i][:len(fwd), 0], fwd)



def test_safeguarded_solve_finds_the_link_root():
    """The diagnostic continuation + backtracking solve reaches the same root
    as a converged link on a well-posed toy (unbordered, damped)."""
    kern, th0, _, noborder, damped = _toy()
    for sp in (noborder, damped):
        nb0 = dict(sp, Us=jnp.zeros((2, 0), jnp.float32), V=jnp.zeros((5, 0, 4), jnp.float32),
                   act_s=jnp.zeros((0,), jnp.float32), damp_s=jnp.zeros((0,), jnp.float32))
        th1, _, ok, _ = kern.link(th0, kern.factors_at(th0, nb0), jnp.float32(0.05), nb0, 6, 2, TOL)
        th_s, res, lam = kern.solve_safeguarded(th0, jnp.float32(0.05), nb0, 4, 6)
        assert bool(ok)
        np.testing.assert_allclose(np.asarray(th_s), np.asarray(th1), atol=2e-5)
        assert float(jnp.max(res)) < 1e-3 and float(jnp.min(lam)) > 0
