"""Gaussian Markov random field (GMRF) smoothing prior and GMRF whitening.

- :class:`GMRFPrior` penalises differences between neighbouring pixels in
  units of each parameter's prior width (dimensionless ``lambda``), so
  parameter maps are smooth.
- :func:`gmrf_prior_scale`, :func:`lambda_from_pixel_sigma`: the scale and a
  conversion from a pixel-to-pixel step in the parameter's own units.
- :func:`gmrf_dct_eigenvalues`, :func:`gmrf_whiten_inverse`,
  :func:`gmrf_whiten_forward`: the 2D-DCT non-centred reparameterisation used
  by the JAX sampler (``whiten_gmrf``).
"""

import numpy as np
import jax.numpy as jnp
from jax.scipy.fft import dct, idct

from .base import SpatialPrior
from ..utils.jax_dtype import float_dtype as _float_dtype


__all__ = ["GMRFPrior", "gmrf_dct_eigenvalues", "gmrf_whiten_inverse",
           "gmrf_whiten_forward", "gmrf_prior_scale", "lambda_from_pixel_sigma"]

# CDF values at -1 and +1 sigma of a Gaussian: (ppf(hi) - ppf(lo)) / 2 is the
# half-width of the central 68.3% interval, equal to sigma for a Normal.
_SCALE_QUANTILES = (0.15865525393145707, 0.8413447460685429)


def gmrf_prior_scale(prior, n_per_pixel=1):
    """Scale ``s`` that makes the GMRF smoothing strength dimensionless.

    ``s`` is the half-width of the prior's central 68% interval,
    ``(ppf(0.841) - ppf(0.159)) / 2``: ``sigma`` for a Normal,
    ``0.34 (maxi - mini)`` for a TopHat, finite for a StudentT (whose
    standard deviation may not be). :class:`GMRFPrior` divides neighbour
    differences by ``s``, so the same ``lambda`` imposes the same smoothness
    relative to the prior on every parameter.

    Parameters
    ----------
    prior : :class:`~prospect.priors.Prior`
        The parameter's prior, either as configured (scalar or one entry
        per component) or as expanded by ``JaxSceneModel`` (one entry per
        pixel and component).
    n_per_pixel : int, optional
        Components per pixel (e.g. 6 for ``logsfr_ratios``).

    Returns
    -------
    s : ndarray of shape ``(n_per_pixel,)``
    """
    if prior is None:
        raise ValueError("GMRF smoothing needs a prior to set its scale")
    n = max(len(prior), 1)
    lo, hi = (np.asarray(prior.unit_transform(np.full(n, q)), dtype=float)
              for q in _SCALE_QUANTILES)
    s = np.atleast_1d(0.5 * (hi - lo))
    if s.size == 1:
        s = np.full(n_per_pixel, float(s[0]))
    elif s.size % n_per_pixel == 0:
        rows = s.reshape(-1, n_per_pixel)
        if not np.allclose(rows, rows[0], rtol=1e-6, atol=0.0):
            raise ValueError("GMRF smoothing needs the same prior in every "
                             "pixel; this prior varies between pixels")
        s = rows[0]
    else:
        raise ValueError(f"prior of length {s.size} does not match "
                         f"n_per_pixel={n_per_pixel}")
    if not np.all(np.isfinite(s) & (s > 0)):
        raise ValueError(f"prior scale must be finite and positive, got {s}")
    return s


def lambda_from_pixel_sigma(sigma, prior=None):
    """GMRF smoothing strength ``lambda`` for a target neighbour-difference scale.

    :class:`GMRFPrior` penalizes adjacent-pixel differences, measured in
    units of the prior scale ``s`` (:func:`gmrf_prior_scale`), with
    precision ``lambda``: ``ln p = -0.5 * lambda * sum ((x_i - x_j) / s)^2``.
    Each penalty term therefore has width ``sigma = s / sqrt(lambda)``:

    .. math:: \\lambda = (s / \\sigma)^2

    Because every interior pixel is tied to four neighbours, the RMS
    neighbour step under the prior alone is smaller, ``~sigma / sqrt(2)``
    (``sigma`` itself only along the grid edges), so this is a conservative
    choice.

    Parameters
    ----------
    sigma : float
        Target neighbour step. In units of the prior scale when ``prior`` is
        None (``sigma = 0.1`` -> ``lambda = 100``: steps of ~0.1 prior
        widths), otherwise in the parameter's own units.
    prior : :class:`~prospect.priors.Prior`, optional
        The parameter's prior, with one scale (a multi-component prior whose
        components differ raises; pass one component's prior).

    Examples
    --------
    ~0.1 dex steps in ``logmass`` with a ``TopHat(mini=4, maxi=12)`` prior
    (``s = 2.73`` dex) need ``lambda = (2.73 / 0.1)^2 ~ 750``.
    """
    s = 1.0 if prior is None else float(gmrf_prior_scale(prior)[0])
    return (s / float(sigma)) ** 2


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
    lam : float or array of shape ``(n_per_pixel,)``
        Precision of the neighbour differences **in the parameter's own
        units**, per component: :meth:`GMRFPrior.precision` (``lambda / s^2``),
        not the dimensionless ``lambda`` of :class:`GMRFPrior`.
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


class GMRFPrior(SpatialPrior):
    """Gaussian Markov Random Field (GMRF) spatial prior.

    Penalizes squared differences between 4-connected neighboring pixels
    in a parameter map, measured in units of the parameter's prior scale
    ``s`` (:func:`gmrf_prior_scale`, the half-width of the prior's central
    68% interval). The log-prior for a single parameter field is:

    .. math::

        \\ln p(\\mathbf{x}) = -\\frac{\\lambda}{2} \\sum_{(i,j) \\sim (i',j')}
        \\left(\\frac{x_{i,j} - x_{i',j'}}{s}\\right)^2

    where the sum is over all horizontally and vertically adjacent pixel pairs.
    Multi-component parameters (``logsfr_ratios``) are smoothed per
    component, each with its own ``s``.

    Parameters
    ----------
    smoothing : dict
        Mapping from spatial parameter name to smoothing strength (lambda).
        Parameters not listed here receive no spatial smoothing.

        ``lambda`` is **dimensionless**: a precision on neighbour differences
        in units of the prior scale, so the same value means the same
        smoothness relative to the prior for every parameter. Each penalty
        term has width ``s / sqrt(lambda)``; the RMS neighbour step under the
        prior alone is ``~s / sqrt(2 lambda)`` in the interior of the grid.
        ``lambda = 100`` therefore allows steps of ~0.07-0.1 prior widths;
        ``lambda ~ 1`` imposes essentially no smoothing. See
        :func:`lambda_from_pixel_sigma` to convert from a step in the
        parameter's own units.

        Example: ``{"logmass": 400.0, "logzsol": 400.0,
        "logsfr_ratios": 100.0}``

    Notes
    -----
    ``s`` is read from the model's ``config_dict``, so the prior must be
    evaluated through :class:`SpatialPriorSet` (as
    ``JaxSceneModel.build_log_posterior_fn`` does) or be given
    ``config_dict`` explicitly. Every pixel must share the same prior.
    """

    requires_config = True

    def __init__(self, smoothing):
        self.smoothing = smoothing

    def precision(self, name, config_dict, n_per_pixel=1):
        """Precision on neighbour differences in ``name``'s own units.

        Returns ``lambda / s^2`` per component, shape ``(n_per_pixel,)``;
        zeros if ``name`` is not smoothed. This is the value to use for GMRF
        whitening and for curvature estimates.
        """
        lam = float(self.smoothing.get(name, 0.0))
        if lam == 0.0:
            return np.zeros(n_per_pixel)
        if not np.isfinite(lam) or lam < 0:
            raise ValueError(f"GMRFPrior: smoothing for {name!r} must be "
                             f"finite and non-negative, got {lam}")
        s = gmrf_prior_scale(config_dict[name].get("prior"), n_per_pixel)
        return lam / s**2

    def log_prior(self, theta, theta_index, spatial_param_names,
                  spatial_n_per_pixel, n_y, n_x, config_dict=None):
        """Evaluate the GMRF log-prior for all configured spatial parameters.

        Parameters
        ----------
        theta : jnp.ndarray of shape ``(ndim,)``
        theta_index : dict of str -> slice
        spatial_param_names : list of str
        spatial_n_per_pixel : dict of str -> int
        n_y, n_x : int
            Model grid dimensions.
        config_dict : dict
            The model's ``config_dict``, for the prior scales.

        Returns
        -------
        lnp : float
        """
        if config_dict is None:
            raise ValueError(
                "GMRFPrior needs the model config_dict to read each "
                "parameter's prior scale; evaluate it through SpatialPriorSet "
                "or pass config_dict=model.config_dict")
        lnp = 0.0
        for name in spatial_param_names:
            if self.smoothing.get(name, 0.0) == 0.0:
                continue
            if name not in theta_index:
                continue

            vals = theta[theta_index[name]]
            n_per_pixel = spatial_n_per_pixel[name]
            q = jnp.asarray(self.precision(name, config_dict, n_per_pixel),
                            dtype=_float_dtype())

            # Components (n_per_pixel >= 1) are smoothed independently; the
            # trailing axis broadcasts through the spatial differences.
            field = vals.reshape(n_y, n_x, n_per_pixel)
            diff_v = field[1:, :, :] - field[:-1, :, :]
            diff_h = field[:, 1:, :] - field[:, :-1, :]
            lnp = lnp - 0.5 * (jnp.sum(q * diff_v**2)
                               + jnp.sum(q * diff_h**2))

        return lnp
