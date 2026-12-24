"""Scalable metric for the shared physical kernel (spased.dev.scalable_metric; design todo/physical_kernel.md
§ Scalable metric).

CPU checks against dense references on a small grid target (4 x 6 pixels, two slots, one shared parameter, three
bands: two with a 3 x 3 PSF, one also 2 x 2 block-resampled; a luminosity shear on the amplitude slot):
- CDF 5/3 lifting: exact inverse on odd / even / degenerate grids, the transpose is the adjoint, the support boxes
  contain the true supports;
- the matrix-free H0 and H_bar equal T^T (Q + beta J^T J) T (+ D_c^T C_a^{-1} D_c), and the per-pixel blocks are
  H_bar's diagonal blocks;
- coloured probing recovers the dense Galerkin blocks with the composed reach, and is contaminated with an
  understated one;
- the operations: solve(apply) = identity, apply_T the adjoint, row = A^T e_i, the collective covariance = C_a;
- the collective correction with an exact base factor reproduces affine_dense_covariance, also at beta = 0
  (singular H0) with the completion;
- the factor builds at beta = 0 with the completion and stops without it (2 x 2 continuity grid);
- the contrast check is 1 for an exact metric (and the review's 2-D example: [1, 100] under A^T H0 A);
- the kernel with the structured operations equals the kernel with the same matrix applied densely;
- the scene adapter on the toy scene of tests/toy_scene.py (response, locality, reach).
Tolerances are test parameters, not method settings.
"""
import numpy as np
import pytest
import jax
import jax.numpy as jnp

from spased.dev import physical_kernel as pk
from spased.dev import scalable_metric as sm
from spased.inference import scalable_metric as pipeline_sm
from spased.dev.jax_smc2 import SMCStop

NY, NX, NF = 4, 6, 3
NPIX = NY * NX
NB, NS = 2, 1
D = NS + NB * NPIX
SH = np.array([0])
PIX = np.stack([1 + np.arange(NPIX), 1 + NPIX + np.arange(NPIX)], axis=1)
QPREC = np.array([2.0, 5.0])
KER = np.array([[0.05, 0.1, 0.05], [0.1, 0.4, 0.1], [0.05, 0.1, 0.05]])
REACH = (3, 3)        # 3 x 3 kernel forward + adjoint (2) plus the 2 x 2 block span (1)


def _weights():
    rng = np.random.default_rng(11)
    w = rng.uniform(0.5, 2.0, (2, NY, NX))
    w[0, 1, 2] = 0.0                                       # a masked pixel
    return w, rng.uniform(0.5, 2.0, (NY // 2, NX // 2))


W_FULL, W_BLOCK = _weights()


def _pixel_phot(th):
    m, phi, s = th[PIX[:, 0]], th[PIX[:, 1]], th[0]
    f = jnp.arange(NF, dtype=th.dtype)
    return (10 ** (0.4 * m))[:, None] * (1 + 0.3 * f * phi[:, None] + 0.2 * phi[:, None] ** 2 + 0.1 * (f + 1) * s)


def conv_same(img, ker):
    """``scipy.signal.convolve2d(img, ker, mode="same")`` for an odd kernel, as a sum of shifted copies of the
    zero-padded image (one term per kernel element). Not ``jax.scipy.signal.convolve2d``: that runs on cuDNN, which
    under ``--xla_gpu_deterministic_ops`` finds no working algorithm for these tiny images on the server GPU
    (status 5003; history 2026-12-20). The same linear map; only the float summation order differs."""
    ker = np.asarray(ker, np.float64)
    (ka, kb), (n, m) = ker.shape, img.shape
    ca, cb = ka // 2, kb // 2
    xp = jnp.pad(img, ((ca, ka - 1 - ca), (cb, kb - 1 - cb)))
    out = jnp.zeros_like(img)
    for a in range(ka):
        for b in range(kb):
            if ker[a, b] != 0:
                out = out + float(ker[a, b]) * xp[ka - 1 - a:ka - 1 - a + n, kb - 1 - b:kb - 1 - b + m]
    return out


def _conv(img):
    return conv_same(img, KER)


def _apply_L(img):
    a = jnp.sqrt(jnp.asarray(W_FULL[0], img.dtype)) * _conv(img[..., 0])
    b = jnp.sqrt(jnp.asarray(W_FULL[1], img.dtype)) * _conv(img[..., 1])
    c = _conv(img[..., 2]).reshape(NY // 2, 2, NX // 2, 2).sum(axis=(1, 3)) * jnp.sqrt(jnp.asarray(W_BLOCK,
                                                                                                   img.dtype))
    return jnp.concatenate([a.ravel(), b.ravel(), c.ravel()])


def _wp(th):
    return _apply_L(_pixel_phot(th).reshape(NY, NX, NF))


def _shear_g(th):
    phi, s = th[PIX[:, 1]], th[0]
    return 0.3 * phi + 0.1 * phi ** 2 + 0.05 * s


def _space(reach=REACH, with_data=True):
    st = sm.make_structure((NY, NX), PIX, SH, QPREC, D, pixel_phot=_pixel_phot if with_data else None,
                           apply_L=_apply_L if with_data else None, n_f=NF, reach=reach, slot_names=["m", "phi"])
    lo = np.zeros(D)
    hi = np.zeros(D)
    lo[SH], hi[SH] = -1.0, 1.0
    lo[PIX[:, 0]], hi[PIX[:, 0]] = -2.0, 4.0
    lo[PIX[:, 1]], hi[PIX[:, 1]] = -1.0, 1.0
    cont = [{"name": "m", "idx": PIX[:, 0].reshape(NY, NX, 1), "prec": [QPREC[0]]},
            {"name": "phi", "idx": PIX[:, 1].reshape(NY, NX, 1), "prec": [QPREC[1]]}]
    parts = {"continuity": cont, "weighted_predictions": _wp if with_data else None, "structure": st}
    Qd = jnp.asarray(pk.continuity_dense(parts, D), jnp.float32)
    data = _wp(jnp.asarray(_theta0(), jnp.float32)) + 0.1
    log_q = lambda th: -0.5 * th @ Qd @ th
    V = (lambda th: -0.5 * jnp.sum((_wp(th) - data) ** 2)) if with_data else (lambda th: jnp.zeros((), th.dtype))
    return pk.make_space(log_q, V, lo, hi, D, metric_parts=parts,
                         shear={"idx": PIX[:, 0], "x_d": np.full(NPIX, 1.0), "g": _shear_g, "names": ["m"]})


def _theta0():
    th = np.zeros(D)
    th[SH] = 0.1
    yy, xx = np.divmod(np.arange(NPIX), NX)
    th[PIX[:, 0]] = 1.0 + 0.1 * yy - 0.05 * xx
    th[PIX[:, 1]] = 0.2 + 0.05 * xx
    return th


def _population(n=300, seed=3):
    rng = np.random.default_rng(seed)
    th = _theta0()[None] + rng.normal(0, 1, (n, D)) * np.where(np.isin(np.arange(D), SH), 0.05, 0.1)[None]
    return th.astype(np.float32), rng.uniform(0.2, 1.0, n)


def _dense_reference(space, theta, w, beta):
    """Dense H0 in w at the weighted mean (as build_affine_metric), D_c and C_a (float64)."""
    W = w / w.sum()
    X = pk._map_to_w(space, theta)
    c = W @ X
    th_c = np.asarray(pk.to_theta(space, jnp.asarray(c, jnp.float32)), np.float64)
    H = pk.continuity_dense(space["metric_parts"], D)
    wp = space["metric_parts"]["weighted_predictions"]
    if wp is not None:
        J = np.asarray(jax.jacfwd(wp)(jnp.asarray(th_c, jnp.float32)), np.float64)
        H = H + beta * J.T @ J
    T = np.asarray(jax.jacfwd(lambda x: pk.to_theta(space, x))(jnp.asarray(c, jnp.float32)), np.float64)
    H0 = T.T @ H @ T
    st = space["metric_parts"]["structure"]
    Dc = sm._collective_rows(st)
    A = (X - c) @ Dc.T
    Ca = (A * W[:, None]).T @ A / (1 - np.sum(W ** 2))
    return H0, Dc, Ca


def _rel(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / max(np.max(np.abs(np.asarray(b))), 1e-300))


def _block_rel(a, b):
    """The largest per-block relative error (each block against its own norm)."""
    a, b = np.asarray(a), np.asarray(b)
    num = np.linalg.norm((a - b).reshape(len(b), -1), axis=1)
    return float(np.max(num / np.maximum(np.linalg.norm(b.reshape(len(b), -1), axis=1), 1e-300)))


# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", [(1, 5), (2, 3), (5, 7), (8, 8), (3, 1), (4, 6)])
def test_lifting_inverse_adjoint_and_supports(shape):
    n_y, n_x = shape
    strides = sm.lifting_strides(n_y, n_x)
    assert len(strides) == int(np.ceil(np.log2(max(n_y, n_x))))
    rng = np.random.default_rng(0)
    F = jnp.asarray(rng.normal(size=(n_y, n_x, 2)), jnp.float32)
    back = sm.lift_synthesis(sm.lift_analysis(F, strides), strides)
    np.testing.assert_allclose(np.asarray(back), np.asarray(F), atol=1e-5)
    WT = jax.linear_transpose(lambda C: sm.lift_synthesis(C, strides), F)
    a = jnp.asarray(rng.normal(size=F.shape), jnp.float32)
    lhs = float(jnp.sum(sm.lift_synthesis(a, strides) * F))
    rhs = float(jnp.sum(a * WT(F)[0]))
    assert abs(lhs - rhs) < 1e-4 * max(1.0, abs(lhs))
    boxes = sm.coefficient_boxes(n_y, n_x, strides)
    for p in range(n_y * n_x):
        e = jnp.zeros((n_y, n_x, 1), jnp.float32).at[p // n_x, p % n_x, 0].set(1.0)
        nz = np.argwhere(np.abs(np.asarray(sm.lift_synthesis(e, strides))[..., 0]) > 0)
        y0, y1, x0, x1 = boxes[p]
        assert np.all((nz[:, 0] >= y0) & (nz[:, 0] <= y1) & (nz[:, 1] >= x0) & (nz[:, 1] <= x1))


def test_h0_hbar_and_pixel_blocks_equal_the_dense_curvature():
    space = _space()
    theta, w = _population()
    beta = 0.3
    (M, c, _), info, parts = sm.build_structured_metric(space, theta, w, beta, kind="m2", return_parts=True)
    H0, Dc, Ca = _dense_reference(space, theta, w, beta)
    assert _rel(sm.materialize(parts["h0"], D), H0) < 1e-4
    Hbar = H0 + Dc.T @ np.linalg.inv(Ca) @ Dc
    assert _rel(sm.materialize(parts["hbar"], D), Hbar) < 1e-4
    blocks = np.stack([Hbar[np.ix_(PIX[p], PIX[p])] for p in range(NPIX)])
    assert _rel(parts["Hpp"], blocks) < 1e-4
    assert info["photometry_locality_residual"] < 1e-5 and info["shear_locality_residual"] < 1e-5
    assert info["response_mismatch_noise_units"] < 1e-4


def _dense_K(space, M, parts):
    """The dense Galerkin diagonal blocks of W^T B^{-1} H_bar_ss B^{-T} W with the metric's own B."""
    st = space["metric_parts"]["structure"]
    strides = sm.lifting_strides(NY, NX)
    Hb = sm.materialize(parts["hbar"], D)
    flat = PIX.ravel()                                                  # (p, b) order
    Hss = Hb[np.ix_(flat, flat)]
    Binv_T = np.asarray(M["Binv_T"], np.float64)
    BT = np.zeros((NPIX * NB, NPIX * NB))
    for p in range(NPIX):
        BT[p * NB:(p + 1) * NB, p * NB:(p + 1) * NB] = Binv_T[p]
    Wd = sm.materialize(lambda v: sm.lift_synthesis(v.reshape(NY, NX, NB), strides).reshape(-1), NPIX * NB)
    F = BT @ Wd
    Kf = F.T @ Hss @ F
    return np.stack([Kf[p * NB:(p + 1) * NB, p * NB:(p + 1) * NB] for p in range(NPIX)])


def test_coloured_probing_recovers_the_dense_blocks_and_needs_the_composed_reach():
    theta, w = _population()
    space = _space()
    (M, _, _), info, parts = sm.build_structured_metric(space, theta, w, 0.3, kind="m2", return_parts=True)
    Kt = np.asarray(M["Kt"], np.float64)
    K = np.einsum("pji,pjk->pik", Kt, Kt)                              # C C^T from C^T
    err_good = _block_rel(K, _dense_K(space, M, parts))
    assert err_good < 1e-4
    assert info["probe_reach"] == list(REACH)
    # an understated reach (the probing's floor of 1 instead of 3): couplings at distance 2-3 contaminate blocks.
    # With this weak-tailed 3 x 3 kernel the contamination is ~1e-3 per block, far above the float32 level.
    bad = _space(reach=(0, 0))
    (Mb, _, _), info_b, parts_b = sm.build_structured_metric(bad, theta, w, 0.3, kind="m2", return_parts=True)
    Ktb = np.asarray(Mb["Kt"], np.float64)
    err_bad = _block_rel(np.einsum("pji,pjk->pik", Ktb, Ktb), _dense_K(bad, Mb, parts_b))
    assert err_bad > 1e-4 and err_bad > 10 * err_good


def test_m1_coarse_matrix_is_the_dense_galerkin_matrix():
    theta, w = _population()
    space = _space()
    (M, _, _), info, parts = sm.build_structured_metric(space, theta, w, 0.3, kind="m1", return_parts=True)
    LS_T = np.asarray(M["LS_T"], np.float64)
    S = LS_T.T @ LS_T
    Hb = sm.materialize(parts["hbar"], D)
    flat = PIX.ravel()                                                  # (p, b) order
    Hss = Hb[np.ix_(flat, flat)]
    Binv_T = np.asarray(M["Binv_T"], np.float64)
    BT = np.zeros((NPIX * NB, NPIX * NB))
    for p in range(NPIX):
        BT[p * NB:(p + 1) * NB, p * NB:(p + 1) * NB] = Binv_T[p]
    R = BT.T @ Hss @ BT
    cells = sm._m1_cells(space["metric_parts"]["structure"], 2)
    n_cells = cells["n_cells"]
    V = np.zeros((NPIX * NB, n_cells * NB))
    for p in range(NPIX):
        j = cells["cell"][p]
        for b in range(NB):
            V[p * NB + b, j * NB + b] = 1.0 / cells["sqrt_count"][j]
    np.testing.assert_allclose(V.T @ V, np.eye(n_cells * NB), atol=1e-12)
    assert _rel(S, V.T @ R @ V) < 1e-4
    assert info["n_coarse"] == n_cells * NB and info["patch"] == 2


@pytest.mark.parametrize("kind", sm.KINDS)
def test_operations_inverse_adjoint_row_and_collective_covariance(kind):
    space = _space()
    theta, w = _population()
    (M, c, _), info, parts = sm.build_structured_metric(space, theta, w, 0.3, kind=kind, return_parts=True)
    ops = sm.make_structured_ops(space["metric_parts"]["structure"], kind)(M)
    rng = np.random.default_rng(5)
    z = jnp.asarray(rng.normal(size=D), jnp.float32)
    y = jnp.asarray(rng.normal(size=D), jnp.float32)
    x = ops["apply"](z)
    assert float(jnp.linalg.norm(ops["solve"](x) - z) / jnp.linalg.norm(z)) < 1e-4
    lhs, rhs = float(x @ y), float(z @ ops["apply_T"](y))
    assert abs(lhs - rhs) < 1e-4 * (float(jnp.linalg.norm(x)) * float(jnp.linalg.norm(y)))
    A = sm.materialize(ops["apply"], D)
    for i in (0, 5, D - 1):
        np.testing.assert_allclose(np.asarray(ops["row"](i)), A[i], rtol=1e-4, atol=1e-6 * np.abs(A).max())
    assert _rel(sm.collective_check(ops, parts["Dc"]), parts["Ca"]) < 1e-3


def _split_blocks(Sigma, S, C):
    U = np.concatenate([S, C], axis=1)
    Sg = U.T @ Sigma @ U
    k = S.shape[1]
    Saa, Sba, Sbb = Sg[:k, :k], Sg[k:, :k], Sg[k:, k:]
    R = Sba @ np.linalg.inv(Saa)
    return Saa, R, Sbb - R @ Saa @ R.T


def _kappa(Sig, Sig_ref):
    import scipy.linalg
    L = np.linalg.cholesky(0.5 * (Sig_ref + Sig_ref.T))
    lam = np.linalg.svd(scipy.linalg.solve_triangular(L, np.linalg.cholesky(0.5 * (Sig + Sig.T)), lower=True),
                        compute_uv=False) ** 2
    return float(lam.max() / lam.min())


@pytest.mark.parametrize("kind", sm.KINDS)
def test_decoupling_reaches_the_dense_regression_and_keeps_the_rest(kind):
    """With the decoupling, the metric's regression of the contrasts on the collective coordinates is the dense
    metric's (in conditional sd per collective sd), while the collective marginal and the conditional contrast
    covariance are the candidate's; kappa against the dense metric is then the counterfactual of [G4]."""
    space = _space()
    theta, w = _population()
    st = space["metric_parts"]["structure"]
    (M0, _, _), _, parts = sm.build_structured_metric(space, theta, w, 0.3, kind=kind, decouple=False,
                                                      return_parts=True)
    (M1, _, _), info = sm.build_structured_metric(space, theta, w, 0.3, kind=kind)
    ops = sm.make_structured_ops(st, kind)
    A0, A1 = sm.materialize(ops(M0)["apply"], D), sm.materialize(ops(M1)["apply"], D)
    H0 = sm.materialize(parts["h0"], D)
    H0 = 0.5 * (H0 + H0.T)
    S, C, Rd = _complete_qr(parts["Dc"])
    Caa0, R0, Cb0 = _split_blocks(A0 @ A0.T, S, C)
    Caa1, R1, Cb1 = _split_blocks(A1 @ A1.T, S, C)
    Dm = C.T @ H0 @ C
    R_dense = -np.linalg.solve(Dm, C.T @ H0 @ S)
    Ld, La = np.linalg.cholesky(Dm), np.linalg.cholesky(Caa0)
    mu0 = np.linalg.norm(Ld.T @ (R0 - R_dense) @ La, 2)
    mu1 = np.linalg.norm(Ld.T @ (R1 - R_dense) @ La, 2)
    assert mu1 < 0.1 and mu1 < 1e-2 * mu0, (mu0, mu1, info["decoupling"])
    assert _rel(Caa1, Caa0) < 1e-4 and _rel(Cb1, Cb0) < 1e-3
    rep = info["decoupling"]
    assert rep["iterations"] >= 1 and rep["mu_estimate"] < rep["mu_candidate_estimate"]
    Sigma_d, _ = pk.affine_dense_covariance(H0, S, C, Caa0)
    U = np.concatenate([S, C], axis=1)
    Sfix = U @ np.block([[Caa0, Caa0 @ R_dense.T], [R_dense @ Caa0, Cb0 + R_dense @ Caa0 @ R_dense.T]]) @ U.T
    assert abs(_kappa(A1 @ A1.T, Sigma_d) / _kappa(Sfix, Sigma_d) - 1) < 0.05


def _complete_qr(Dc):
    k = Dc.shape[0]
    Qf, Rf = np.linalg.qr(Dc.T, mode="complete")
    return Qf[:, :k], Qf[:, k:], Rf[:k]


@pytest.mark.parametrize("beta", [0.3, 0.0])
def test_collective_correction_with_an_exact_base_factor_is_the_dense_block_replacement(beta):
    space = _space()
    theta, w = _population()
    H0, Dc, Ca = _dense_reference(space, theta, w, beta)
    Hbar = H0 + Dc.T @ np.linalg.inv(Ca) @ Dc                          # positive definite also at beta = 0
    Lh = np.linalg.cholesky(Hbar)
    Af = np.linalg.inv(Lh).T                                           # Af Af^T = Hbar^{-1}
    Vc, G, _ = sm.collective_correction(lambda y: Af.T @ y, Dc, Ca)
    U = np.eye(D) + Vc @ (G - np.eye(len(G))) @ Vc.T
    Sigma = Af @ U @ U.T @ Af.T
    S, C, Rd = _complete_qr(Dc)
    Ca_S = np.linalg.solve(Rd.T, np.linalg.solve(Rd.T, Ca).T).T        # Rd^{-T} Ca Rd^{-1}
    ref, _ = pk.affine_dense_covariance(H0, S, C, Ca_S)
    assert _rel(Sigma, ref) < 1e-8
    if beta == 0.0:
        assert np.linalg.eigvalsh(H0).min() < 1e-8 * np.linalg.eigvalsh(H0).max()     # singular without it


def test_builds_at_beta_zero_with_the_completion_and_stops_without_it():
    st = sm.make_structure((2, 2), np.arange(4).reshape(4, 1), [], [3.0], 4)
    Qd = jnp.asarray(pk.continuity_dense({"continuity": [{"idx": np.arange(4).reshape(2, 2, 1), "prec": [3.0]}]},
                                         4), jnp.float32)
    space = pk.make_space(lambda th: -0.5 * th @ Qd @ th, lambda th: jnp.zeros((), th.dtype), np.full(4, -1.0),
                          np.full(4, 1.0), 4, metric_parts={"continuity": [], "structure": st})
    rng = np.random.default_rng(2)
    theta = rng.uniform(-0.5, 0.5, (200, 4)).astype(np.float32)
    (M, _, _), info = sm.build_structured_metric(space, theta, np.ones(200), 0.0, kind="m2")
    assert np.all(np.isfinite(np.asarray(M["Kt"])))
    ops = sm.make_structured_ops(st, "m2")(M)
    z = jnp.asarray(rng.normal(size=4), jnp.float32)
    assert float(jnp.linalg.norm(ops["solve"](ops["apply"](z)) - z)) < 1e-4
    (M1, _, _), _ = sm.build_structured_metric(space, theta, np.ones(200), 0.0, kind="m1")
    ops1 = sm.make_structured_ops(st, "m1")(M1)
    assert float(jnp.linalg.norm(ops1["solve"](ops1["apply"](z)) - z)) < 1e-4
    P = {"T": jnp.eye(1)[None].repeat(4, 0), "Tps": jnp.zeros((4, 1, 0)), "beta": jnp.asarray(0.0),
         "Cinv": jnp.eye(1)}
    Binv_T = np.full((4, 1, 1), 1.0 / np.sqrt(3.0 * 2))                # Q's diagonal (degree 2) without completion
    with pytest.raises(SMCStop):
        sm._m2_blocks(st, P, Binv_T, np.zeros((1, 1)))


def test_diagonal_prior_precision_enters_h0_and_lets_a_slot_without_continuity_build():
    """2026-11-23 (AGN host): a slot with no continuity prior (q = 0) and a RadialDecayPrior's diagonal precision
    r^2 / r_scale^2 (0 at the centre). The prior part of H0 equals Q (slot 0) + diag(qd) (slot 1) densely, and the
    M1 / B0 factors build at beta = 0 with the completion and invert exactly."""
    n = 3
    pix = np.stack([np.arange(n * n), n * n + np.arange(n * n)], axis=1)
    yy, xx = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float), indexing="ij")
    w = ((yy - 1.0) ** 2 + (xx - 1.0) ** 2).reshape(-1)                 # r^2 / r_scale^2, centre (1, 1), r_scale 1
    qd = np.stack([np.zeros(n * n), w], axis=1)
    st = sm.make_structure((n, n), pix, [], [3.0, 0.0], 2 * n * n, diag_prec=qd)
    Q0 = pk.continuity_dense({"continuity": [{"idx": np.arange(n * n).reshape(n, n, 1), "prec": [3.0]}]}, 2 * n * n)
    Hd = np.asarray(Q0, float) + np.diag(np.concatenate([np.zeros(n * n), w]))
    rng = np.random.default_rng(4)
    V = rng.normal(size=(n * n, 2))
    P = {"T": jnp.eye(2)[None].repeat(n * n, 0), "Tps": jnp.zeros((n * n, 2, 0)), "beta": jnp.asarray(0.0),
         "Cinv": jnp.eye(2)}
    got = np.asarray(sm._h_q(st, jnp.asarray(V, jnp.float32), P), float)
    x = np.concatenate([V[:, 0], V[:, 1]])
    ref = (Hd @ x).reshape(2, n * n).T
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)
    Hj = jnp.asarray(Hd, jnp.float32)
    space = pk.make_space(lambda th: -0.5 * th @ Hj @ th, lambda th: jnp.zeros((), th.dtype),
                          np.full(2 * n * n, -1.0), np.full(2 * n * n, 1.0), 2 * n * n,
                          metric_parts={"continuity": [], "structure": st})
    theta = rng.uniform(-0.5, 0.5, (300, 2 * n * n)).astype(np.float32)
    z = jnp.asarray(rng.normal(size=2 * n * n), jnp.float32)
    for kind in ("m1", "b0"):
        (M, _, _), _ = sm.build_structured_metric(space, theta, np.ones(300), 0.0, kind=kind)
        ops = sm.make_structured_ops(st, kind)(M)
        assert float(jnp.linalg.norm(ops["solve"](ops["apply"](z)) - z)) < 1e-4, kind
    with pytest.raises(ValueError):
        sm.make_structure((n, n), pix, [], [3.0, 0.0], 2 * n * n, diag_prec=-qd - 1.0)


@pytest.mark.parametrize("beta", [0.0, 0.3, 1.0])
def test_tempered_continuity_enters_as_beta_q_and_builds_at_beta_zero_with_the_box_precision(beta):
    """2026-11-26 (per-pixel AGN map): slot 0 keeps its continuity in q; slot 1's continuity is tempered with the
    likelihood (qt) and q holds it uniform on its box (diag 12 / width^2). The prior part of H0 is
    Q0 + beta Q1 + diag(box) densely (also through continuity_dense with the "tempered" flag), and M1 / B0 build
    and invert exactly at every beta, including 0 where slot 1 has only the box precision."""
    n = 3
    npx = n * n
    pix = np.stack([np.arange(npx), npx + np.arange(npx)], axis=1)
    box = np.stack([np.zeros(npx), np.full(npx, 12.0 / 11.0 ** 2)], axis=1)       # [3, 14]: width 11
    st = sm.make_structure((n, n), pix, [], [3.0, 0.0], 2 * npx, diag_prec=box, cont_prec_tempered=[0.0, 1.0 / 9])
    cont = [{"idx": np.arange(npx).reshape(n, n, 1), "prec": [3.0]},
            {"idx": (npx + np.arange(npx)).reshape(n, n, 1), "prec": [1.0 / 9], "tempered": True}]
    Qd = pk.continuity_dense({"continuity": cont}, 2 * npx, beta)
    Q0 = pk.continuity_dense({"continuity": cont[:1]}, 2 * npx)
    Q1 = pk.continuity_dense({"continuity": [dict(cont[1], tempered=False)]}, 2 * npx)
    np.testing.assert_allclose(Qd, Q0 + beta * Q1, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError):
        pk.continuity_dense({"continuity": cont}, 2 * npx)                        # tempered block without beta
    Hd = Qd + np.diag(box.T.reshape(-1))
    rng = np.random.default_rng(6)
    V = rng.normal(size=(npx, 2))
    P = {"T": jnp.eye(2)[None].repeat(npx, 0), "Tps": jnp.zeros((npx, 2, 0)), "beta": jnp.asarray(beta),
         "Cinv": jnp.eye(2)}
    got = np.asarray(sm._h_q(st, jnp.asarray(V, jnp.float32), P), float)
    ref = (Hd @ np.concatenate([V[:, 0], V[:, 1]])).reshape(2, npx).T
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)
    Hj = jnp.asarray(Hd, jnp.float32)
    space = pk.make_space(lambda th: -0.5 * th @ Hj @ th, lambda th: jnp.zeros((), th.dtype),
                          np.full(2 * npx, -1.0), np.full(2 * npx, 1.0), 2 * npx,
                          metric_parts={"continuity": [], "structure": st})
    theta = rng.uniform(-0.5, 0.5, (300, 2 * npx)).astype(np.float32)
    z = jnp.asarray(rng.normal(size=2 * npx), jnp.float32)
    for kind in ("m1", "b0"):
        (M, _, _), _ = sm.build_structured_metric(space, theta, np.ones(300), beta, kind=kind)
        ops = sm.make_structured_ops(st, kind)(M)
        assert float(jnp.linalg.norm(ops["solve"](ops["apply"](z)) - z)) < 1e-4, kind


def test_split_continuity_moves_only_the_named_maps():
    """2026-11-26: reference={"tempered_continuity": [...]} takes those maps' widths out of their ContinuityPrior
    (the rest stays in q) and refuses names that are not free spatial maps or have no continuity prior."""
    from types import SimpleNamespace
    from spased.dev.regional.jax_pt import _split_continuity
    from spased.priors import ContinuityPrior, SpatialPriorSet
    model = SimpleNamespace(theta_index={"a": slice(0, 4), "b": slice(4, 8), "s": slice(8, 9)},
                            layout=SimpleNamespace(spatial_names=("a", "b")))
    sp = SpatialPriorSet([ContinuityPrior({"a": 0.5, "b": 3.0})])
    kept, moved = _split_continuity(model, sp, ["b"])
    assert len(kept.priors) == 1 and list(kept.priors[0].pixel_sigma) == ["a"]
    assert kept.priors[0].pixel_sigma["a"][0] == 0.5
    assert len(moved) == 1 and list(moved[0].pixel_sigma) == ["b"] and moved[0].pixel_sigma["b"][0] == 3.0
    kept, moved = _split_continuity(model, sp, ["a", "b"])
    assert kept is None and len(moved) == 1
    for bad in (["s"], ["c"], []):
        with pytest.raises(ValueError):
            _split_continuity(model, sp, bad)
    with pytest.raises(ValueError):
        _split_continuity(model, SpatialPriorSet([ContinuityPrior({"a": 0.5})]), ["b"])


def test_contrast_check_is_one_for_an_exact_metric():
    # the review's 2-D example: exact match, A^T H0 A has eigenvalues [1, 100]
    H0 = np.diag([100.0, 1.0])
    Dc = np.array([[1.0, 0.0]])
    A = np.eye(2)                                                      # C_a = 1 on the collective coordinate
    assert np.allclose(np.sort(np.linalg.eigvalsh(A.T @ H0 @ A)), [1.0, 100.0])
    np.testing.assert_allclose(sm.contrast_spectrum_dense(A, H0, Dc), [1.0], atol=1e-12)
    # the fixture at beta 0.3 and 0 (singular H0)
    space = _space()
    theta, w = _population()
    for beta in (0.3, 0.0):
        H0, Dc, Ca = _dense_reference(space, theta, w, beta)
        S, C, Rd = _complete_qr(Dc)
        Ca_S = np.linalg.solve(Rd.T, np.linalg.solve(Rd.T, Ca).T).T
        Sigma, _ = pk.affine_dense_covariance(H0, S, C, Ca_S)
        ev = sm.contrast_spectrum_dense(np.linalg.cholesky(Sigma), H0, Dc)
        np.testing.assert_allclose(ev, np.ones_like(ev), rtol=1e-6)


def test_kernel_with_structured_ops_equals_the_dense_application():
    space = _space()
    theta, w = _population()
    (M, c, u), _ = sm.build_structured_metric(space, theta, w, 0.3, kind="m2")
    st = space["metric_parts"]["structure"]
    ops = sm.make_structured_ops(st, "m2")
    A = jnp.asarray(sm.materialize(ops(M)["apply"], D), jnp.float32)
    Ainv = jnp.asarray(np.linalg.inv(np.asarray(A, np.float64)), jnp.float32)
    hp = jax.lax.Precision.HIGHEST
    dense_general = lambda A_: {"apply": lambda v: jnp.matmul(A_, v, precision=hp), "row": lambda i: A_[i],
                                "solve": lambda r: jnp.matmul(Ainv, r, precision=hp)}
    n = 6
    th = jnp.asarray(theta[:n])
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(7), i))(jnp.arange(n))
    eps, L = jnp.full(n, 0.2, jnp.float32), jnp.full(n, 4, jnp.int32)
    out_s = pk.make_affine_kernel(space, ops_fn=ops)(keys, th, eps, L, jnp.int32(4), jnp.asarray(0.3), M, c, u)
    out_d = pk.make_affine_kernel(space, ops_fn=dense_general)(keys, th, eps, L, jnp.int32(4), jnp.asarray(0.3),
                                                                A, c, u)
    dh_s, dh_d = np.asarray(out_s[2]), np.asarray(out_d[2])
    fin = np.isfinite(dh_s) & np.isfinite(dh_d)
    assert fin.sum() >= n - 1
    np.testing.assert_allclose(dh_s[fin], dh_d[fin], rtol=1e-2, atol=1e-2)
    same = np.asarray(out_s[5]) == np.asarray(out_d[5])
    assert same.sum() >= n - 1
    both = same & np.asarray(out_s[5])
    np.testing.assert_allclose(np.asarray(out_s[0])[both], np.asarray(out_d[0])[both], atol=1e-3)
    assert np.all(np.asarray(out_s[0]) >= np.asarray(space["lo"]) - 1e-6)
    assert np.all(np.asarray(out_s[0]) <= np.asarray(space["hi"]) + 1e-6)


def test_scene_structure_on_the_toy_scene(tmp_path, monkeypatch):
    """The scene adapter. The toy scene has 3 bands and 5 free parameters per pixel, so without a continuity prior
    the contrasts are singular (rank <= 3 per pixel): the build must stop there, as the dense construction would
    (the known gap of an unsmoothed spatial parameter); with a continuity prior on every parameter it builds."""
    from toy_scene import make_toy_scene as _make_scene
    from spased.dev.smc_mutation import _scene_metric_parts
    from spased.priors import ContinuityPrior
    from spased.fitting.prior_draws import _as_prior_set
    names = ["logmass", "tage", "tau", "logzsol", "dust2"]
    model, obs, sps = _make_scene(tmp_path, monkeypatch, names)
    sp = _as_prior_set([ContinuityPrior(pixel_sigma={n: 0.5 for n in names})])    # test widths
    parts_free = _scene_metric_parts(obs, model, sps, None)
    parts = _scene_metric_parts(obs, model, sps, sp)
    st = sm.scene_structure(obs, model, sps, parts)
    assert st["n_b"] == 5 and st["reach"] == (2, 2)                    # 3 x 3 PSF arrays, no resampling
    np.testing.assert_allclose(st["q"], 1.0 / 0.5 ** 2)
    th = jnp.asarray(model.theta, jnp.float32)
    a = np.asarray(parts["weighted_predictions"](th))
    b = np.asarray(st["apply_L"](sm._grid(st, st["pixel_phot"](th))))
    assert _rel(b, a) < 1e-5
    lo, hi = model.layout.bounds()
    parts = dict(parts, structure=st)
    space = pk.make_space(lambda t: jnp.zeros((), t.dtype), lambda t: jnp.zeros((), t.dtype), lo, hi, model.ndim,
                          metric_parts=parts, shear=pk.scene_shear(obs, model, sps))
    rng = np.random.default_rng(4)
    span = np.asarray(hi) - np.asarray(lo)
    pop = np.clip(np.asarray(model.theta)[None] + 0.02 * span[None] * rng.normal(size=(64, model.ndim)),
                  np.asarray(lo) + 1e-3 * span, np.asarray(hi) - 1e-3 * span).astype(np.float32)
    (M, c, _), info = sm.build_structured_metric(space, pop, np.ones(64), 1.0, kind="m2")
    assert info["photometry_locality_residual"] < 1e-4 and info["shear_locality_residual"] < 1e-4
    st_free = sm.scene_structure(obs, model, sps, parts_free)
    assert np.all(st_free["q"] == 0)
    space_free = pk.make_space(lambda t: jnp.zeros((), t.dtype), lambda t: jnp.zeros((), t.dtype), lo, hi,
                               model.ndim, metric_parts=dict(parts_free, structure=st_free),
                               shear=pk.scene_shear(obs, model, sps))
    with pytest.raises(SMCStop):
        sm.build_structured_metric(space_free, pop, np.ones(64), 1.0, kind="m2")
    ops = sm.make_structured_ops(st, "m2")(M)
    z = jnp.asarray(rng.normal(size=model.ndim), jnp.float32)
    assert float(jnp.linalg.norm(ops["solve"](ops["apply"](z)) - z) / jnp.linalg.norm(z)) < 1e-3


# ---------------------------------------------------------------------------
# the SMC wiring (metric="affine_scalable") and the replay records
# ---------------------------------------------------------------------------

def _linear_grid_target(tag="lin", shear=False):
    """A 3 x 4 grid field x plus one shared offset s, uniform box prior; V = continuity (in V) + Gaussian data in
    two bands through a 3 x 3 PSF: band 0 sees x_p + s, band 1 sees s (without it, a uniform shift of x against s
    would leave every prediction and the continuity term unchanged: an improper direction). The tempered target at
    beta = 1 is a proper Gaussian and the box is +-5 sd around it (truncation ~6e-7 per coordinate), so log Z, means
    and variances are exact."""
    from spased.dev.smc_mutation import make_target
    ny, nx = 3, 4
    npx = ny * nx
    d = 1 + npx
    pix = (1 + np.arange(npx)).reshape(npx, 1)
    q = 4.0
    wts = jnp.asarray(np.random.default_rng(5).uniform(0.5, 2.0, (ny, nx)), jnp.float32)

    def phot(th):
        return jnp.stack([th[1:] + th[0], jnp.broadcast_to(th[0], (npx,))], axis=1)

    def L(img):
        return jnp.concatenate([(jnp.sqrt(wts) * conv_same(img[..., f], KER)
                                 * 3.0).ravel() for f in range(2)])

    cont = {"continuity": [{"name": "x", "idx": pix.reshape(ny, nx, 1), "prec": [q]}]}
    Qd = pk.continuity_dense(cont, d)
    J = np.asarray(jax.jacfwd(lambda th: L(phot(th).reshape(ny, nx, 2)))(jnp.zeros(d, jnp.float32)), np.float64)
    th_true = np.concatenate([[0.3], 0.2 * np.sin(np.arange(npx))])
    data = J @ th_true + 0.1 * np.random.default_rng(6).standard_normal(J.shape[0])
    Qj, dj = jnp.asarray(Qd, jnp.float32), jnp.asarray(data, jnp.float32)

    def V(th):
        r = L(phot(th).reshape(ny, nx, 2)) - dj
        return -0.5 * jnp.sum(r ** 2) - 0.5 * th @ Qj @ th

    Pm = Qd + J.T @ J
    mean = np.linalg.solve(Pm, J.T @ data)
    cov = np.linalg.inv(Pm)
    sd = np.sqrt(np.diag(cov))
    assert np.linalg.eigvalsh(Pm).min() > 1e-3 * np.linalg.eigvalsh(Pm).max()     # a proper, well-posed Gaussian
    lo, hi = mean - 5 * sd, mean + 5 * sd
    v_star = -0.5 * np.sum((J @ mean - data) ** 2) - 0.5 * mean @ Qd @ mean
    log_Z = (v_star + 0.5 * d * np.log(2 * np.pi) - 0.5 * np.linalg.slogdet(Pm)[1]
             - float(np.sum(np.log(hi - lo))))
    st = sm.make_structure((ny, nx), pix, [0], [q], d, pixel_phot=phot, apply_L=L, n_f=2, reach=(2, 2))
    band = {"to_u": lambda th: th, "to_theta": lambda u: u, "parts": lambda u: (jnp.zeros((), u.dtype), V(u))}
    cfg = {"patterns": jnp.eye(d, dtype=jnp.float32), "n_per": 1, "width": jnp.asarray(0.5, jnp.float32),
           "max_steps": 8, "lo": jnp.asarray(lo, jnp.float32), "hi": jnp.asarray(hi, jnp.float32),
           "phys_log_ref": lambda th: jnp.zeros((), th.dtype) - float(np.sum(np.log(hi - lo)))}
    D_ = np.zeros((2, d))
    D_[0, 0] = 1.0
    D_[1, 1:] = 1.0
    # shear=True: the x field as the sheared amplitude, g = 0.3 s + 0.1 s^2 (any g of the non-amplitude entries is
    # exact; the known answer is unchanged)
    sh = (None if not shear else
          {"idx": pix[:, 0], "x_d": np.zeros(npx), "names": ["x"],
           "g": lambda th: jnp.broadcast_to(0.3 * th[0] + 0.1 * th[0] ** 2, (npx,))})
    t = make_target([band], V, lambda rng, n: rng.uniform(lo, hi, size=(n, d)), d, fingerprint=tag, slice_cfg=cfg,
                    collective={"names": ["s", "x"], "directions": D_},
                    metric_parts=dict(cont, weighted_predictions=lambda th: L(phot(th).reshape(ny, nx, 2)),
                                      structure=st), shear=sh)
    t["truth"] = {"log_Z": log_Z, "mean": mean, "sd": sd}
    return t


@pytest.mark.slow
def test_smc_with_the_scalable_metric_known_answer_and_exact_replay(tmp_path):
    from spased.dev.smc_mutation import SMCSettings, run_smc, final_population, replay_stage
    t = _linear_grid_target()
    # test parameters: the collision cap as in the other known-answer tests of this kernel (uncapped corner cascades
    # can run for 1e4-1e5+ collisions), a bound on the chain-length doubling, 64 seeds
    s = SMCSettings(n_seeds=64, batch_size=64, coordinates="physical_reflective", metric="affine_scalable",
                    scalable_kind="m1", chain_length_monitor="V+collective", max_collisions="ndim",
                    max_chain_length=640, seed=31, replay_dir=str(tmp_path / "replay"))
    st = run_smc(t, s, progress=False, verbose=0)
    hist = [(r["stage"], round(r["beta_new"], 6), r["P"], round(r["acceptance"], 2), round(r["ess_fraction"], 3),
             r["n_distinct_seeds"], r["divergent"], r["metric"].get("decoupling", {}) and
             round(r["metric"]["decoupling"]["kappa_ritz"], 2)) for r in st["records"]]
    pend = st.get("pending") or {}
    assert st["status"] == "done", (st["status"], "stages (stage, beta, P, acc, ess, seeds, divergent, kappa_ritz):",
                                    hist, "pending:", {k: pend.get(k) for k in ("beta_new", "ess_fraction", "phase")})
    tr = t["truth"]
    pop = final_population(st)
    assert abs(st["log_Z"] - tr["log_Z"]) < 0.4, (st["log_Z"], tr["log_Z"])
    m, sdv = pop["theta"].mean(0), pop["theta"].std(0)
    assert np.all(np.abs(m - tr["mean"]) < 0.25 * tr["sd"]), (m - tr["mean"]) / tr["sd"]
    assert np.all((sdv / tr["sd"] > 0.8) & (sdv / tr["sd"] < 1.25)), sdv / tr["sd"]
    assert all(r["metric"]["kind"] == "structured m1" and r["metric"]["decoupling"] is not None
               for r in st["records"])
    # the last stage replays exactly from its record
    last = st["records"][-1]
    th_r, V_r = replay_stage(t, s, str(tmp_path / "replay" / f"stage_{last['stage']:03d}.pkl"))
    M, P = s.n_seeds, last["P"]
    np.testing.assert_allclose(th_r, np.asarray(pop["theta"]).reshape(M, P, -1), atol=1e-5)
    with pytest.raises(ValueError):
        SMCSettings(metric="affine_scalable")                        # needs physical coordinates
    with pytest.raises(ValueError):
        SMCSettings(coordinates="physical_reflective", metric="affine_scalable", scalable_kind="x")


def test_structured_build_with_unit_strength_is_the_full_shear():
    space = _space()
    th, w = _population()
    (M0, c0, u0), _ = sm.build_structured_metric(space, th, w, 0.3, kind="m1")
    (M1, c1, u1), _ = sm.build_structured_metric(space, th, w, 0.3, kind="m1", strength=np.ones(NPIX))
    np.testing.assert_allclose(np.asarray(c1), np.asarray(c0), rtol=1e-5, atol=1e-6)
    for k in M0:
        np.testing.assert_allclose(np.asarray(M1[k]), np.asarray(M0[k]), rtol=1e-4, atol=1e-5, err_msg=k)
    assert u0.shape == (1,) and np.asarray(u1).shape == (NPIX,)
    (_, ch, uh), _ = sm.build_structured_metric(space, th, w, 0.3, kind="m1", strength=np.full(NPIX, 0.4))
    np.testing.assert_allclose(np.asarray(uh), 0.4, rtol=1e-6)
    W = w / w.sum()
    X = pk._map_to_w(space, th, np.full(NPIX, 0.4))
    np.testing.assert_allclose(np.asarray(ch), W @ X, rtol=1e-5, atol=1e-6)


def test_adaptive_strength_stage_replays_exactly_from_its_stored_strength(tmp_path):
    """One committed stage of the linear grid target with a sheared amplitude field and the strength estimated per
    pixel: the replay record stores s (not rebuildable from the build moments) and replays the stage exactly."""
    import pickle
    from spased.dev.smc_mutation import SMCSettings, run_smc, replay_stage
    t = _linear_grid_target(tag="lin_shear", shear=True)
    s = SMCSettings(n_seeds=32, batch_size=32, coordinates="physical_reflective", metric="affine_scalable",
                    scalable_kind="m1", amplitude_shear=True, shear_strength="per_pixel",
                    chain_length_monitor="V+collective", max_collisions="ndim", max_chain_length=640, seed=41,
                    replay_dir=str(tmp_path / "replay"))
    ck = str(tmp_path / "ck.pkl")
    st = None
    for _ in range(200):                                    # until stage 1 is committed (bounded test loop)
        st = run_smc(t, s, checkpoint_path=ck, progress=False, verbose=0, stop_after=4)
        if st["records"] or st["status"] == "done":
            break
    assert st["records"], st["status"]
    rec1 = st["records"][0]
    info = rec1["metric"]["shear_strength"]
    assert info["kind"] == "per_pixel" and info["fields"][0]["neighbour_abs_diff_50_95_max"] is not None
    path = tmp_path / "replay" / "stage_001.pkl"
    with open(path, "rb") as f:
        rr = pickle.load(f)
    assert rr["strength"].shape == (3 * 4,)
    P = rec1["P"]
    th_r, _ = replay_stage(t, s, str(path))
    if len(st["records"]) == 1:                             # the population is stage 1's (chain-major)
        np.testing.assert_allclose(th_r, np.asarray(st["theta"]).reshape(s.n_seeds, P, -1), atol=1e-5)
    rr.pop("strength")
    with open(path, "wb") as f:
        pickle.dump(rr, f)
    with pytest.raises(ValueError):                         # without the stored strength the stage cannot be rebuilt
        replay_stage(t, s, str(path))


# ---------------------------------------------------------------------------------------------------------------------
# the guarded block PCG of the collective decoupling (todo/nrpt_m3.md § 5; review 2026-12-17: an exactly zero residual
# column gave 0/0 = NaN and the solve silently returned its start for every column)
# ---------------------------------------------------------------------------------------------------------------------

BOTH_COPIES = pytest.mark.parametrize("sm", [sm, pipeline_sm], ids=["dev", "pipeline"])


def _pcg_problem(h):
    H = jnp.asarray(np.diag(h), jnp.float32)
    Dop = lambda X: H @ X
    Mop = lambda X: X

    def mu(R, Z):
        return float(np.sqrt(max(float(np.sum(np.asarray(R * Z, np.float64))), 0.0)))
    return H, Dop, Mop, mu


@BOTH_COPIES
def test_block_pcg_with_converged_and_zero_columns_solves_the_rest(sm):
    h = np.array([2.0, 4.0, 8.0, 16.0])                       # powers of two: one-step convergence is exact
    H, Dop, Mop, mu = _pcg_problem(h)
    B = np.zeros((4, 4))
    B[0, 0] = 1.0                                              # converges exactly in one step
    B[:, 1] = 1.0                                              # needs all four eigenvalues
    # column 2: zero right-hand side and zero start (initially converged)
    B[1, 3] = 1.0                                              # nonzero right-hand side, exact start (zero residual)
    U0 = np.zeros((4, 4))
    U0[1, 3] = 1.0 / 4.0
    U, rep = sm._block_pcg(Dop, Mop, jnp.asarray(B, jnp.float32), jnp.asarray(U0, jnp.float32), mu, m=4)
    U = np.asarray(U, np.float64)
    assert np.all(np.isfinite(U)), rep
    assert rep["accepted"] and not rep["breakdown_columns"], rep
    assert rep["initially_converged_columns"] == [2, 3], rep
    np.testing.assert_allclose(U, B / h[:, None], rtol=1e-5, atol=1e-7)
    assert U[0, 0] == 0.5 and np.all(U[:, 2] == 0) and U[1, 3] == 0.25      # untouched / exact columns
    assert np.isfinite(rep["kappa_ritz"]) and rep["mu_final"] <= 1e-5 * rep["mu_candidate_estimate"]


@BOTH_COPIES
def test_block_pcg_with_every_column_converged_returns_the_start_without_iterating(sm):
    h = np.array([2.0, 4.0, 8.0])
    H, Dop, Mop, mu = _pcg_problem(h)
    U0 = np.array([[0.5, 0.0], [0.0, 0.25], [0.0, 0.0]])
    B = h[:, None] * U0
    U, rep = sm._block_pcg(Dop, Mop, jnp.asarray(B, jnp.float32), jnp.asarray(U0, jnp.float32), mu, m=3)
    assert rep["iterations"] == 0 and rep["accepted"] and rep["initially_converged_columns"] == [0, 1], rep
    np.testing.assert_array_equal(np.asarray(U), U0)


@BOTH_COPIES
def test_block_pcg_stops_on_persistent_nonpositive_curvature_and_keeps_the_start(sm):
    h = np.array([1.0, -1.0])                                  # not positive definite: p^T H p = 0 along (1, 1)
    H, Dop, Mop, mu = _pcg_problem(h)
    B = jnp.asarray([[1.0], [1.0]], jnp.float32)
    U0 = jnp.zeros((2, 1), jnp.float32)
    U, rep = sm._block_pcg(Dop, Mop, B, U0, mu, m=2)
    assert rep["restarted"] and rep["breakdown_columns"] == [0] and rep["iterations"] == 0, rep
    np.testing.assert_array_equal(np.asarray(U), np.zeros((2, 1)))
