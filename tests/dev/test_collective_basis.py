"""The expanded collective block of M3 (spased/dev/collective_basis.py; design todo/nrpt_m3.md § 1, § 3 and the
'Basis' / 'Moments and split' rows of § 6). numpy (+ scipy's DCT as an independent reference)."""
import numpy as np
import pytest
from scipy.fft import dctn

from spased.dev import collective_basis as cb


def _layout(ny, nx, n_b, n_s):
    """theta = [shared (n_s), then each component's map in C order]: shared_idx, pix_idx (n_pix, n_b), ndim."""
    n_pix = ny * nx
    shared = np.arange(n_s)
    pix = n_s + np.arange(n_pix * n_b).reshape(n_b, n_pix).T
    return shared, pix, n_s + n_pix * n_b


@pytest.mark.parametrize("ny,nx", [(5, 5), (6, 6), (4, 7), (2, 5), (3, 1)])
def test_rows_are_orthonormal_orthogonal_to_d_and_omit_missing_modes(ny, nx):
    shared, pix, d = _layout(ny, nx, n_b=3, n_s=2)
    E, p, names = cb.expanded_rows(shared, pix, (ny, nx), d)
    D, F = E[:p], E[p:]
    assert p == 2 + 3
    np.testing.assert_allclose(F @ F.T, np.eye(len(F)), atol=1e-12)
    np.testing.assert_allclose(F @ D.T, 0.0, atol=1e-12)
    expect = [(j, l) for (j, l) in cb.DETAIL_MODES if j < ny and l < nx]
    assert [m for b, m in names if b == 0] == expect                 # storage order, omissions on narrow grids
    assert [b for b, m in names] == sorted(b for b, m in names)       # by component, in D's order


def test_rows_equal_the_orthonormal_dct_and_constants_have_no_detail():
    ny, nx = 5, 6
    shared, pix, d = _layout(ny, nx, n_b=2, n_s=1)
    F, names = cb.detail_rows((ny, nx), pix, d)
    rng = np.random.default_rng(0)
    theta = rng.standard_normal(d)
    coef = F @ theta
    for i, (b, (j, l)) in enumerate(names):
        img = theta[pix[:, b]].reshape(ny, nx)
        assert np.isclose(coef[i], dctn(img, norm="ortho")[j, l])
    const = np.zeros(d)
    const[pix[:, 0]] = 3.7
    np.testing.assert_allclose(F @ const, 0.0, atol=1e-12)
    for i in range(len(F)):                                          # a unit detail mode projects onto itself only
        np.testing.assert_allclose(F @ F[i], np.eye(len(F))[i], atol=1e-12)


@pytest.mark.parametrize("n", [7, 8])
def test_centred_circular_gaussian_has_a_positive_centre_contrast_and_no_odd_modes(n):
    shared, pix, d = _layout(n, n, n_b=1, n_s=0)
    F, names = cb.detail_rows((n, n), pix, d)
    y, x = np.meshgrid(np.arange(n) - (n - 1) / 2, np.arange(n) - (n - 1) / 2, indexing="ij")
    c = dict(zip([m for _, m in names], F @ np.exp(-(x ** 2 + y ** 2) / 4.0).reshape(-1)))
    for m in ((0, 1), (1, 0), (1, 1)):
        assert abs(c[m]) < 1e-12
    assert np.isclose(c[(0, 2)], c[(2, 0)]) and c[(0, 2)] < 0
    centre, axis = cb.dct_contrasts(c[(0, 2)], c[(2, 0)])
    assert centre > 0 and abs(axis) < 1e-12
    assert np.isclose(cb.dct_contrasts(1.0, 0.0)[1] - cb.dct_contrasts(0.0, 1.0)[1], np.sqrt(2.0))


def test_merged_moments_equal_direct_and_weighted_equal_weights_is_n_minus_one():
    rng = np.random.default_rng(1)
    Y = rng.standard_normal((300, 4)) @ rng.standard_normal((4, 4)) + 5.0
    m = cb.Moments(4)
    for part in np.array_split(Y, 7):
        m.add(part)
    np.testing.assert_allclose(m.mean, Y.mean(0), rtol=1e-12)
    np.testing.assert_allclose(m.covariance(), np.cov(Y.T), rtol=1e-10)
    a, b = cb.Moments(4).add(Y[:100]), cb.Moments(4).add(Y[100:])
    np.testing.assert_allclose(a.merge(b).covariance(), np.cov(Y.T), rtol=1e-10)
    ybar, C = cb.weighted_covariance(Y, np.ones(len(Y)))
    np.testing.assert_allclose(C, np.cov(Y.T), rtol=1e-10)
    m2 = cb.Moments.from_state(m.state())
    np.testing.assert_allclose(m2.covariance(), m.covariance())


def test_exact_leading_block_keeps_the_regression_and_the_residual():
    rng = np.random.default_rng(2)
    A = rng.standard_normal((6, 6))
    C0 = A @ A.T + np.eye(6)
    B_ = rng.standard_normal((2, 2))
    Ca = B_ @ B_.T + np.eye(2)
    out = cb.exact_leading_block(C0, Ca, 2)
    np.testing.assert_allclose(out[:2, :2], Ca, rtol=1e-12)
    R0 = C0[2:, :2] @ np.linalg.inv(C0[:2, :2])
    R1 = out[2:, :2] @ np.linalg.inv(out[:2, :2])
    np.testing.assert_allclose(R1, R0, rtol=1e-9)
    K0 = C0[2:, 2:] - R0 @ C0[:2, :2] @ R0.T
    K1 = out[2:, 2:] - R1 @ out[:2, :2] @ R1.T
    np.testing.assert_allclose(K1, K0, rtol=1e-9, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(out) > 0)


def test_split_matches_the_design_examples():
    s = cb.split_training(256, t=1.0, b=8)
    assert s["n_train"] == 128 and s["gap"] == 16 and len(s["blocks"]) == 7
    assert cb.split_training(256, t=26.0, b=8) is None               # only three blocks of 26 fit
    assert cb.split_training(256, t=26.0, b=8, min_blocks=3)["gap"] == 26


def test_weight_score_scalar_check_and_selection():
    C0, C = np.array([[1.0]]), np.array([[3.0]])                     # whitened eigenvalue b = 3
    u = 1.7
    lam, rep = cb.select_weight(C0, C, np.zeros(1), [np.array([[u], [-u]])] * 3, n_grid=2)
    i = rep["grid"].index(0.5)
    np.testing.assert_allclose(rep["block_scores"][i], 0.5 * (np.log(2.0) - u ** 2 / 2.0))   # the design's check
    np.testing.assert_allclose(rep["block_scores"][0], 0.0)          # zero at lam = 0, exactly
    rng = np.random.default_rng(3)
    wide = [np.sqrt(3.0) * rng.standard_normal((16, 1)) for _ in range(40)]
    narrow = [rng.standard_normal((16, 1)) for _ in range(40)]
    assert cb.select_weight(C0, C, np.zeros(1), wide, n_grid=20)[0] >= 0.75
    assert cb.select_weight(C0, C, np.zeros(1), narrow, n_grid=20)[0] <= 0.25


def test_blend_is_the_convex_mixture():
    C0, C = np.diag([1.0, 2.0]), np.diag([3.0, 0.0])
    np.testing.assert_allclose(cb.blend(C0, C, 0.25), np.diag([1.5, 1.5]))
