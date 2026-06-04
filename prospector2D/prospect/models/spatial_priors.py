"""
spatial_priors.py -- Spatial prior distributions for 2D SED fitting.

Provides differentiable (JAX-based) spatial priors for pixel grids:

- **GMRFPrior**: Gaussian Markov Random Field prior penalizing differences
  between adjacent pixels. Enforces smooth parameter maps.

- **RadialAGNPrior**: Penalizes AGN parameters (fagn, agn_tau) away from
  the galaxy center, encoding the physical expectation that AGN emission
  is nuclear.

- **SpatialPriorSet**: Container that combines multiple spatial priors
  and evaluates them jointly.

Also provides helpers for **GMRF whitening** (non-centered reparameterization)
via 2D DCT, used by the JAX sampler to remove spatial correlations from the
posterior geometry.
"""

import jax
import jax.numpy as jnp
from jax.scipy.fft import dct, idct


__all__ = ["GMRFPrior", "RadialAGNPrior", "SpatialPriorSet",
           "gmrf_dct_eigenvalues", "gmrf_whiten_inverse",
           "gmrf_whiten_forward", "lambda_from_pixel_sigma"]


def _float_dtype():
    """Real floating dtype, honoring ``jax_enable_x64`` (see jax_scene_model)."""
    return jnp.float64 if jax.config.jax_enable_x64 else jnp.float32


def lambda_from_pixel_sigma(sigma):
    """GMRF smoothing strength ``lambda`` for a target neighbour-difference scale.

    The GMRF prior penalizes adjacent-pixel differences with precision
    ``lambda``: ``ln p = -0.5 * lambda * sum (x_i - x_j)^2``. A single
    neighbour difference therefore has characteristic scale
    ``sigma ~ 1/sqrt(lambda)`` *in the parameter's own units*. Invert that
    to pick ``lambda`` from the pixel-to-pixel smoothness you want:

    .. math:: \\lambda = 1 / \\sigma^2

    For ``logmass`` (units of dex), a smooth map with ~0.1 dex steps between
    neighbours wants ``sigma = 0.1`` → ``lambda = 100``. This is why useful
    values are often in the tens-to-hundreds, **not** ~1.
    """
    return 1.0 / float(sigma) ** 2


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


def gmrf_whiten_inverse(z, lam, n_y, n_x, n_per_pixel=1, mu=None,
                        zero_mode_var=1.0):
    """Map whitened ``z ~ N(0, I)`` to ``x ~ N(0, Q^{-1})`` with ``Q = lam * L``.

    ``L`` is the 2D Neumann Laplacian; the constant mode (μ=0) is given
    a finite variance ``zero_mode_var`` to make the prior proper.

    For multi-component parameters (``n_per_pixel > 1``) each component
    is whitened independently along the spatial axes — the DCT broadcasts
    over the component axis. This matches the per-component independent
    smoothing applied by :class:`GMRFPrior`.

    Parameters
    ----------
    z : jnp.ndarray of shape ``(n_y * n_x * n_per_pixel,)``
        Whitened sampling-space variable. Layout matches the
        ``ProspectorParams`` flattening: ``z.reshape(n_y, n_x, n_per_pixel)``.
    lam : float
        GMRF smoothing strength.
    n_y, n_x : int
        Grid dimensions.
    n_per_pixel : int, optional
        Sub-components per pixel (default 1).
    mu : jnp.ndarray, optional
        Precomputed eigenvalue grid from :func:`gmrf_dct_eigenvalues`.
    zero_mode_var : float, optional
        Prior variance assigned to the constant offset mode (μ=0).
        Default 1.0 — wide enough to defer to the bijection's bounds
        without inflating the constant mode.

    Returns
    -------
    x : jnp.ndarray of shape ``(n_y * n_x * n_per_pixel,)``
    """
    if mu is None:
        mu = gmrf_dct_eigenvalues(n_y, n_x)
    z3d = z.reshape(n_y, n_x, n_per_pixel).astype(_float_dtype())
    z_dct = _dct2_spatial(z3d)
    inv_sqrt = jnp.where(mu > 0.0,
                         1.0 / jnp.sqrt(lam * mu + 1e-30),
                         jnp.sqrt(zero_mode_var))[..., None]  # (n_y, n_x, 1)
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
    sqrt_factor = jnp.where(mu > 0.0,
                            jnp.sqrt(lam * mu),
                            1.0 / jnp.sqrt(zero_mode_var))[..., None]
    z3d = _idct2_spatial(x_dct * sqrt_factor)
    return z3d.reshape(-1)


class GMRFPrior:
    """Gaussian Markov Random Field (GMRF) spatial prior.

    Penalizes squared differences between 4-connected neighboring pixels
    in a parameter map. The log-prior for a single parameter field is:

    .. math::

        \\ln p(\\mathbf{x}) = -\\frac{\\lambda}{2} \\sum_{(i,j) \\sim (i',j')}
        (x_{i,j} - x_{i',j'})^2

    where the sum is over all horizontally and vertically adjacent pixel pairs.

    Parameters
    ----------
    smoothing : dict
        Mapping from spatial parameter name to smoothing strength (lambda).
        Parameters not listed here receive no spatial smoothing.

        ``lambda`` is a *precision* on neighbour differences: a single
        adjacent-pixel difference has characteristic scale
        ``1/sqrt(lambda)`` in the parameter's own units. Choose it from the
        pixel-to-pixel smoothness you want (see
        :func:`lambda_from_pixel_sigma`). For parameters measured in dex
        (``logmass``, ``logzsol``, ``logsfr_ratios``) a smooth map with
        ~0.05-0.1 dex steps wants ``lambda ~ 100-400`` — values of order 1
        impose essentially no smoothing.

        Example: ``{"logmass": 100.0, "logzsol": 200.0,
        "logsfr_ratios": 50.0}``
    """

    def __init__(self, smoothing):
        self.smoothing = smoothing

    def log_prior(self, theta, theta_index, spatial_param_names,
                  spatial_n_per_pixel, n_y, n_x):
        """Evaluate the GMRF log-prior for all configured spatial parameters.

        Parameters
        ----------
        theta : jnp.ndarray of shape ``(ndim,)``
        theta_index : dict of str -> slice
        spatial_param_names : list of str
        spatial_n_per_pixel : dict of str -> int
        n_y, n_x : int
            Model grid dimensions.

        Returns
        -------
        lnp : float
        """
        lnp = 0.0
        for name in spatial_param_names:
            lam = self.smoothing.get(name, 0.0)
            if lam == 0.0:
                continue
            if name not in theta_index:
                continue

            vals = theta[theta_index[name]]
            n_per_pixel = spatial_n_per_pixel[name]

            if n_per_pixel == 1:
                field = vals.reshape(n_y, n_x)
                # Vertical differences
                diff_v = field[1:, :] - field[:-1, :]
                # Horizontal differences
                diff_h = field[:, 1:] - field[:, :-1]
                lnp = lnp - 0.5 * lam * (jnp.sum(diff_v**2)
                                          + jnp.sum(diff_h**2))
            else:
                # Multi-component parameter (e.g., logsfr_ratios with 6 bins)
                field = vals.reshape(n_y, n_x, n_per_pixel)
                diff_v = field[1:, :, :] - field[:-1, :, :]
                diff_h = field[:, 1:, :] - field[:, :-1, :]
                lnp = lnp - 0.5 * lam * (jnp.sum(diff_v**2)
                                          + jnp.sum(diff_h**2))

        return lnp


class RadialAGNPrior:
    """Radial prior for AGN parameters, constraining them to the galaxy center.

    The log-prior penalizes AGN contribution at pixels far from the grid
    center:

    .. math::

        \\ln p(f_{\\mathrm{agn},i}) = -\\frac{1}{2} \\frac{r_i^2}{r_{\\mathrm{scale}}^2}
        \\cdot f_{\\mathrm{agn},i}^2

    where :math:`r_i` is the distance (in pixels) from pixel *i* to the
    grid center, and :math:`r_{\\mathrm{scale}}` controls how quickly the
    penalty increases with radius.

    Parameters
    ----------
    r_scale : float
        Scale radius in pixels. Smaller values confine AGN more tightly
        to the center. A value of 2.0 means the penalty doubles the
        effective prior width at ~2 pixels from center.

    param_names : list of str, optional
        Which parameters to apply this prior to.
        Default: ``["fagn", "agn_tau"]``.
    """

    def __init__(self, r_scale=2.0, param_names=None):
        self.r_scale = r_scale
        self.param_names = param_names or ["fagn", "agn_tau"]

    def log_prior(self, theta, theta_index, spatial_param_names,
                  spatial_n_per_pixel, n_y, n_x):
        """Evaluate the radial AGN log-prior.

        Parameters
        ----------
        theta : jnp.ndarray of shape ``(ndim,)``
        theta_index : dict of str -> slice
        spatial_param_names : list of str
        spatial_n_per_pixel : dict of str -> int
        n_y, n_x : int

        Returns
        -------
        lnp : float
        """
        # Pixel distance from center
        cy, cx = (n_y - 1) / 2.0, (n_x - 1) / 2.0
        yy, xx = jnp.meshgrid(jnp.arange(n_y), jnp.arange(n_x),
                               indexing="ij")
        r2 = (yy - cy)**2 + (xx - cx)**2  # (n_y, n_x)
        radial_weight = r2 / (self.r_scale**2)  # (n_y, n_x)

        lnp = 0.0
        for name in self.param_names:
            if name not in spatial_param_names:
                continue
            if name not in theta_index:
                continue

            vals = theta[theta_index[name]]
            n_per_pixel = spatial_n_per_pixel.get(name, 1)

            if n_per_pixel == 1:
                field = vals.reshape(n_y, n_x)
                lnp = lnp - 0.5 * jnp.sum(radial_weight * field**2)
            else:
                field = vals.reshape(n_y, n_x, n_per_pixel)
                lnp = lnp - 0.5 * jnp.sum(
                    radial_weight[:, :, None] * field**2)

        return lnp


class SpatialPriorSet:
    """Container for combining multiple spatial priors.

    Parameters
    ----------
    priors : list
        List of spatial prior objects, each implementing a ``log_prior``
        method with signature
        ``(theta, theta_index, spatial_param_names, spatial_n_per_pixel, n_y, n_x) -> float``.

    Examples
    --------
    >>> gmrf = GMRFPrior(smoothing={"logmass": 100.0, "logzsol": 200.0,
    ...                              "logsfr_ratios": 50.0})
    >>> agn = RadialAGNPrior(r_scale=2.0)
    >>> spatial_priors = SpatialPriorSet([gmrf, agn])
    """

    def __init__(self, priors=None):
        self.priors = priors or []

    def log_prior(self, theta, theta_index, spatial_param_names,
                  spatial_n_per_pixel, n_y, n_x):
        """Evaluate the combined spatial log-prior.

        Parameters
        ----------
        theta : jnp.ndarray of shape ``(ndim,)``
        theta_index : dict of str -> slice
        spatial_param_names : list of str
        spatial_n_per_pixel : dict of str -> int
        n_y, n_x : int

        Returns
        -------
        lnp : float
        """
        lnp = 0.0
        for prior in self.priors:
            lnp = lnp + prior.log_prior(theta, theta_index,
                                         spatial_param_names,
                                         spatial_n_per_pixel,
                                         n_y, n_x)
        return lnp
