"""Continuity prior on parameter maps and the DCT basis of its Laplacian.

- :class:`ContinuityPrior` penalises differences between neighbouring pixels
  with a width given directly in each parameter's physical units
  (``pixel_sigma``), so parameter maps are smooth.
- :func:`gmrf_dct_eigenvalues`, :func:`gmrf_whiten_inverse`,
  :func:`gmrf_whiten_forward`: the 2D-DCT basis of the neighbour-difference
  (Gaussian Markov random field) Laplacian, used for exact prior draws and in
  :mod:`spased.dev.jax_smc`.
"""

import numpy as np
import jax.numpy as jnp
from jax.scipy.fft import dct, idct

from .base import SpatialPrior
from ..utils.jax_dtype import float_dtype as _float_dtype


__all__ = ["ContinuityPrior", "gmrf_dct_eigenvalues", "gmrf_whiten_inverse",
           "gmrf_whiten_forward"]


def gmrf_dct_eigenvalues(n_y, n_x):
    """Eigenvalues of the 2D 4-connected GMRF Laplacian with Neumann BCs.

    The Neumann Laplacian L is diagonalized by the orthonormal 2D DCT-II
    basis. For an n_y × n_x grid, the eigenvalues are

    .. math::

        \\mu_{k_y, k_x} = 4\\sin^2\\!\\big(\\tfrac{\\pi k_y}{2 n_y}\\big)
                       + 4\\sin^2\\!\\big(\\tfrac{\\pi k_x}{2 n_x}\\big).

    The (0, 0) mode has eigenvalue 0 (improper / constant offset).
    """
    ky = jnp.arange(n_y)
    kx = jnp.arange(n_x)
    mu_y = 4.0 * jnp.sin(jnp.pi * ky / (2.0 * n_y))**2
    mu_x = 4.0 * jnp.sin(jnp.pi * kx / (2.0 * n_x))**2
    return (mu_y[:, None] + mu_x[None, :]).astype(_float_dtype())


def _dct2_spatial(x3d):
    """2D DCT-II along the first two (spatial) axes of a 3D array."""
    return dct(dct(x3d, type=2, norm="ortho", axis=0),
               type=2, norm="ortho", axis=1)


def _idct2_spatial(x3d):
    return idct(idct(x3d, type=2, norm="ortho", axis=1),
                type=2, norm="ortho", axis=0)


def _lam_times_mu(lam, mu, n_per_pixel):
    """``lam * mu`` for a scalar or per-component ``lam`` -> (n_y, n_x, npp)."""
    lam = jnp.broadcast_to(jnp.asarray(lam, dtype=_float_dtype()).reshape(-1),
                           (n_per_pixel,))
    return mu[..., None] * lam


def gmrf_whiten_inverse(z, lam, n_y, n_x, n_per_pixel=1, mu=None,
                        zero_mode_var=1.0):
    """Map whitened ``z ~ N(0, I)`` to ``x ~ N(0, Q^{-1})`` with ``Q = lam * L``.

    ``L`` is the 2D Neumann Laplacian. The GMRF does not penalize the
    constant mode (μ=0); ``zero_mode_var`` only sets its scale in these
    coordinates (a reparameterization, not an extra prior term).

    For multi-component parameters (``n_per_pixel > 1``) each component
    is whitened independently along the spatial axes — the DCT broadcasts
    over the component axis. This matches the per-component independent
    smoothing applied by :class:`ContinuityPrior`.

    Parameters
    ----------
    z : jnp.ndarray of shape ``(n_y * n_x * n_per_pixel,)``
        Whitened sampling-space variable, in the flat ``theta`` layout of a
        spatial parameter: ``z.reshape(n_y, n_x, n_per_pixel)``.
    lam : float or array of shape ``(n_per_pixel,)``
        Precision of the neighbour differences in the parameter's own units,
        per component: :meth:`ContinuityPrior.precision`
        (``1 / pixel_sigma^2``).
    n_y, n_x : int
        Grid dimensions.
    n_per_pixel : int, optional
        Sub-components per pixel (default 1).
    mu : jnp.ndarray, optional
        Precomputed eigenvalue grid from :func:`gmrf_dct_eigenvalues`.
    zero_mode_var : float, optional
        Scale (variance) of the constant offset mode (μ=0) in the whitened
        coordinates. Default 1.0. Note that ``x`` is the map, so a unit
        constant-mode coefficient moves the map mean by only
        ``1 / sqrt(n_y n_x)``.

    Returns
    -------
    x : jnp.ndarray of shape ``(n_y * n_x * n_per_pixel,)``
    """
    if mu is None:
        mu = gmrf_dct_eigenvalues(n_y, n_x)
    z3d = z.reshape(n_y, n_x, n_per_pixel).astype(_float_dtype())
    z_dct = _dct2_spatial(z3d)
    q_mu = _lam_times_mu(lam, mu, n_per_pixel)             # (n_y, n_x, npp)
    inv_sqrt = jnp.where(mu[..., None] > 0.0,
                         1.0 / jnp.sqrt(q_mu + 1e-30),
                         jnp.sqrt(zero_mode_var))
    x3d = _idct2_spatial(z_dct * inv_sqrt)
    return x3d.reshape(-1)


def gmrf_whiten_forward(x, lam, n_y, n_x, n_per_pixel=1, mu=None,
                        zero_mode_var=1.0):
    """Inverse of :func:`gmrf_whiten_inverse`: map ``x`` back to whitened ``z``.

    Used to convert a MAP estimate from physical/unconstrained space into
    the sampler's whitened initial position.
    """
    if mu is None:
        mu = gmrf_dct_eigenvalues(n_y, n_x)
    x3d = x.reshape(n_y, n_x, n_per_pixel).astype(_float_dtype())
    x_dct = _dct2_spatial(x3d)
    q_mu = _lam_times_mu(lam, mu, n_per_pixel)
    sqrt_factor = jnp.where(mu[..., None] > 0.0,
                            jnp.sqrt(q_mu),
                            1.0 / jnp.sqrt(zero_mode_var))
    z3d = _idct2_spatial(x_dct * sqrt_factor)
    return z3d.reshape(-1)


class ContinuityPrior(SpatialPrior):
    """Continuity prior: neighbouring pixels of a map take similar values.

    For each listed parameter map :math:`x` the log-prior is

    .. math::

        \\ln p(\\mathbf{x}) = -\\frac{1}{2} \\sum_{(i,j) \\sim (i',j')}
        \\left(\\frac{x_{i,j} - x_{i',j'}}{\\sigma}\\right)^2

    where the sum is over all horizontally and vertically adjacent pixel
    pairs (each pair once) and :math:`\\sigma` is ``pixel_sigma[name]``.

    Parameters
    ----------
    pixel_sigma : dict
        ``{name: sigma}``: the width of each neighbour-difference penalty, in
        the **physical units of the parameter** (e.g. ``0.1`` for ``logmass``
        is 0.1 dex; ``0.2`` for a fitted linear ratio is 0.2 in that ratio's
        units). A scalar, or one width per component for a multi-component
        parameter (e.g. ``logsfr_ratios``). Finite and positive. Parameters
        not listed are not smoothed.

    Notes
    -----
    ``pixel_sigma`` is the width of each penalty term, not the RMS
    difference of a fitted map (an interior pixel is tied to four
    neighbours, and the likelihood adds its own constraint). It does not
    depend on the parameter's scalar prior: changing the prior bounds does
    not change the penalty, and the scalar prior still sets the support. The
    prior density, exact prior draws and the samplers' curvature estimates
    all use the same precision ``1 / pixel_sigma**2``
    (:meth:`precision`).

    Examples
    --------
    >>> ContinuityPrior(pixel_sigma={"logmass": 0.1,    # dex
    ...                              "dust2": 0.1,      # optical depth
    ...                              "logzsol": 0.1})   # dex
    """

    def __init__(self, pixel_sigma):
        if not isinstance(pixel_sigma, dict) or not pixel_sigma:
            raise TypeError("ContinuityPrior: pixel_sigma must be a non-empty dict "
                            "{parameter name: width in the parameter's units}")
        self.pixel_sigma = {}
        for name, sigma in pixel_sigma.items():
            sigma = np.atleast_1d(np.asarray(sigma, dtype=float)).reshape(-1)
            if sigma.size == 0 or not np.all(np.isfinite(sigma) & (sigma > 0)):
                raise ValueError(f"ContinuityPrior: pixel_sigma[{name!r}] must be finite and "
                                 f"positive, got {pixel_sigma[name]!r}")
            self.pixel_sigma[str(name)] = sigma

    def parameter_names(self):
        return tuple(self.pixel_sigma)

    def validate(self, layout):
        """Check that every width matches its parameter's components."""
        for name, sigma in self.pixel_sigma.items():
            n = layout.spec(name).n
            if sigma.size not in (1, n):
                raise ValueError(f"ContinuityPrior: pixel_sigma[{name!r}] has {sigma.size} "
                                 f"values; {name!r} has {n} component(s) per pixel")

    def precision(self, name, layout):
        """Precision ``1 / pixel_sigma^2`` of the neighbour differences of
        ``name``, per component, shape ``(N,)``; zeros if ``name`` is not
        smoothed. The single source of the penalty for the density, exact
        prior draws and curvature estimates.

        Parameters
        ----------
        name : str
            A spatial parameter.
        layout : ParameterLayout
        """
        n = layout.spec(name).n
        sigma = self.pixel_sigma.get(name)
        if sigma is None:
            return np.zeros(n)
        if sigma.size not in (1, n):
            raise ValueError(f"ContinuityPrior: pixel_sigma[{name!r}] has {sigma.size} "
                             f"values; {name!r} has {n} component(s) per pixel")
        return np.broadcast_to(1.0 / sigma ** 2, (n,)).astype(float)

    def log_prior(self, params, layout):
        """Evaluate the continuity log-prior of every listed free spatial map.

        Parameters
        ----------
        params : dict of str -> array
            Field-shaped parameters (see :meth:`SpatialPrior.log_prior`).
        layout : ParameterLayout

        Returns
        -------
        lnp : float
        """
        lnp = 0.0
        for name in layout.spatial_names:
            if name not in self.pixel_sigma or not layout.is_free(name):
                continue
            q = jnp.asarray(self.precision(name, layout), dtype=_float_dtype())

            # Components are smoothed independently; the trailing axis
            # broadcasts through the spatial differences.
            field = self.components(params[name])
            diff_v = field[1:, :, :] - field[:-1, :, :]
            diff_h = field[:, 1:, :] - field[:, :-1, :]
            lnp = lnp - 0.5 * (jnp.sum(q * diff_v**2)
                               + jnp.sum(q * diff_h**2))

        return lnp
