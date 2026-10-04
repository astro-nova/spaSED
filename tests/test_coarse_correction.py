"""Coarse-grid correction basis and transform (no forward model needed)."""
import numpy as np
import pytest

pytest.importorskip("jax")

from spased.models.jax_scene_model import coarse_patch_basis


def _dense_V(rows, dof, scale, n, n_coarse):
    V = np.zeros((n, n_coarse))
    V[rows, dof] = scale
    return V


@pytest.mark.parametrize("grid, patch", [((7, 9), 3), ((10, 10), 5), ((4, 6), 1)])
def test_basis_is_orthonormal_and_covers_blocks(grid, patch):
    n_y, n_x = grid
    n_pix, n_block, n_shared = n_y * n_x, 3, 2
    # block entries after two shared parameters, slot-major like ParameterLayout
    idx = n_shared + np.arange(n_block)[None, :] * n_pix + np.arange(n_pix)[:, None]
    rows, dof, scale, n_coarse = coarse_patch_basis(idx, grid, patch)
    n = n_shared + n_block * n_pix
    V = _dense_V(rows, dof, scale, n, n_coarse)
    np.testing.assert_allclose(V.T @ V, np.eye(n_coarse), atol=1e-12)
    assert n_coarse == n_block * (-(-n_y // patch)) * (-(-n_x // patch))
    assert np.all(V[:n_shared] == 0)                 # shared entries untouched
    assert sorted(rows) == list(range(n_shared, n))  # every block entry once


def test_transform_inverse_and_coarse_curvature():
    """T = I + V(S^-1/2 - I)V^T inverts exactly and whitens span(V)."""
    rng = np.random.default_rng(0)
    n_y, n_x, patch = 6, 5, 2
    idx = np.arange(n_y * n_x)[:, None] + np.array([0, n_y * n_x])[None, :]
    rows, dof, scale, n_coarse = coarse_patch_basis(idx, (n_y, n_x), patch)
    n = 2 * n_y * n_x
    V = _dense_V(rows, dof, scale, n, n_coarse)
    B = rng.normal(size=(n, n))
    A = B @ B.T / n + np.eye(n)
    S = V.T @ A @ V
    w, U = np.linalg.eigh(S)
    T = np.eye(n) + V @ ((U * w ** -0.5) @ U.T - np.eye(n_coarse)) @ V.T
    Ti = np.eye(n) + V @ ((U * w ** 0.5) @ U.T - np.eye(n_coarse)) @ V.T
    np.testing.assert_allclose(T @ Ti, np.eye(n), atol=1e-10)
    np.testing.assert_allclose(V.T @ T @ A @ T @ V, np.eye(n_coarse), atol=1e-10)


def test_coarse_curvature_regularization():
    """Non-positive eigenvalues keep the per-pixel metric (1); tiny positive
    ones are floored so no mode is stretched more than max_stretch."""
    from spased.fitting.jax_sampling import _regularize_coarse_curvature
    rng = np.random.default_rng(1)
    U, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    ev = np.array([-2.0, 0.0, 1e-6, 0.5, 3.0])
    S = (U * ev) @ U.T
    S_used, ev_raw, ev_used, n_reset, n_floored, floor = _regularize_coarse_curvature(
        S, max_stretch=30.0)
    assert floor == pytest.approx(1 / 900)
    np.testing.assert_allclose(np.sort(ev_used), np.sort([1.0, 1.0, 1 / 900, 0.5, 3.0]),
                               rtol=1e-6, atol=1e-9)
    assert (n_reset, n_floored) == (2, 1)
    np.testing.assert_allclose(np.linalg.eigvalsh(S_used), np.sort(ev_used), atol=1e-9)
