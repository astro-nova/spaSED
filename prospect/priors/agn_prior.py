"""Radial prior confining AGN amplitudes to the nucleus.

- :class:`RadialAGNPrior` pulls AGN amplitudes to their "no AGN" value away
  from the AGN centre; the centre is fixed or a pair of shared model
  parameters.
- :func:`agn_center_config`: scene-config entries for a free AGN centre.
"""

import numpy as np
import jax.numpy as jnp
from jax.scipy.special import erf

from . import distributions as _priors
from .base import SpatialPrior
from ..utils.jax_dtype import float_dtype as _float_dtype


__all__ = ["RadialAGNPrior", "agn_center_config"]


# Linear or log AGN amplitudes whose prior lower bound means "no AGN".
_AGN_AMPLITUDES = ("fagn", "fagn_bbb", "log_fagn_bbb")


def _erf_ratio(q):
    """``(sqrt(pi)/2) erf(sqrt(q)) / sqrt(q)`` for ``q >= 0``, smooth at 0.

    Written in ``q`` (not ``sqrt(q)``) so the gradient stays finite when a
    pixel sits exactly on the AGN centre (``q = 0``).
    """
    small = q < 1e-4
    q_safe = jnp.where(small, 1.0, q)
    sq = jnp.sqrt(q_safe)
    exact = 0.5 * jnp.sqrt(jnp.pi) * erf(sq) / sq
    return jnp.where(small, 1.0 - q / 3.0 + q * q / 10.0, exact)


def _log_truncated_gaussian_norm(w, a, b):
    """``log int_a^b exp(-w y^2 / 2) dy`` elementwise, for ``w >= 0``, ``a < b``.

    Uses ``int_0^d exp(-w y^2/2) dy = d * _erf_ratio(w d^2 / 2)``, which is
    odd in ``d`` and tends to ``d`` as ``w -> 0``.
    """
    z = (b * _erf_ratio(0.5 * w * b * b)
         - a * _erf_ratio(0.5 * w * a * a))
    return jnp.log(z)


class RadialAGNPrior(SpatialPrior):
    """Radial prior confining AGN amplitudes to the nucleus.

    For each listed parameter :math:`x` the log-prior is

    .. math::

        \\ln p(x) = -\\frac{1}{2} \\sum_i \\frac{r_i^2}{r_{\\mathrm{scale}}^2}
        \\,(x_i - x_{\\mathrm{off}})^2

    where :math:`r_i` is the distance, in model pixels, from pixel *i* to the
    AGN centre and :math:`x_{\\mathrm{off}}` is the parameter's "no AGN"
    value. At radius :math:`r` this is a Gaussian of width
    :math:`r_{\\mathrm{scale}}/r` on :math:`x - x_{\\mathrm{off}}` (in the
    parameter's own units): the pixel at the centre is left free and the
    amplitude is pulled to "off" with increasing distance.

    Parameters
    ----------
    r_scale : float
        Scale radius in model pixels. Smaller values confine the AGN more
        tightly; a natural choice is the PSF half-width in model pixels.

    param_names : list of str, optional
        Parameters to apply the prior to. Only free spatial parameters are
        affected; names absent from the model are skipped. Default:
        ``["fagn", "fagn_bbb", "log_fagn_bbb"]``.

    center : pair, optional
        AGN centre ``(y, x)`` in model-grid pixel coordinates (0-based
        pixel indices; pixel centres at integers, ``x`` along columns). Each
        entry is either a number (a fixed position) or the name of a shared
        scalar model parameter, e.g. ``("agn_yc", "agn_xc")``. A named
        parameter may be fixed (its ``init`` is used) or free, in which case
        the centre is sampled together with everything else (see Notes).
        Default: the middle of the grid, ``((n_y-1)/2, (n_x-1)/2)``.
        :func:`agn_center_config` builds the shared-config entries and
        :func:`~prospect.models.image_geometry.observation_to_model_pixel`
        converts a peak measured on an observed image.

    off_values : dict, optional
        ``{name: value}``: the "no AGN" value each parameter is pulled to
        (a scalar, or one value per component). Parameters not listed use
        the lower bound of their prior, which is 0 for a linear amplitude
        such as ``fagn`` with a ``TopHat(0, ...)`` prior and the lowest
        allowed value for a log amplitude such as ``log_fagn_bbb``. A
        parameter whose prior has no finite lower bound must be listed.

    Notes
    -----
    When the centre is free, the prior must be normalised: each pixel's
    Gaussian, truncated to the parameter's prior range, integrates to a
    constant :math:`Z_i` that depends on the centre through :math:`r_i`.
    Without :math:`-\\sum_i \\ln Z_i` the prior alone would pull the centre
    towards the middle of the grid (where the penalised volume is smallest).
    The normalisation is exact for ``Uniform``/``TopHat`` priors on the
    penalised parameters, which is therefore required with a free centre
    (and ``off_values`` must lie within the prior range). With a fixed centre
    the :math:`Z_i` are constants and are omitted.

    The centre enters only through this prior: the likelihood constrains it
    indirectly, through where the per-pixel amplitudes are nonzero. When the
    nucleus is visible as a point source in the imaging, measuring its peak
    and fixing the centre is usually both simpler and more precise.
    """

    # SpatialPriorSet passes the model's config_dict to priors that set this:
    # needed for fixed centre parameters and for the prior bounds.
    requires_config = True

    def __init__(self, r_scale=2.0, param_names=None, center=None,
                 off_values=None):
        if not np.isfinite(r_scale) or r_scale <= 0:
            raise ValueError("r_scale must be finite and positive")
        self.r_scale = float(r_scale)
        self.param_names = list(param_names if param_names is not None
                                else _AGN_AMPLITUDES)
        if center is not None:
            if len(center) != 2:
                raise ValueError("center must be a (y, x) pair")
            center = tuple(c if isinstance(c, str) else float(c)
                           for c in center)
            if not all(isinstance(c, str) or np.isfinite(c) for c in center):
                raise ValueError("numeric center coordinates must be finite")
        self.center = center
        self.off_values = dict(off_values or {})

    def _resolve_center(self, theta, theta_index, spatial_param_names,
                        config_dict, n_y, n_x):
        """Return ``((cy, cx), free)``; ``free`` if any coordinate is sampled."""
        if self.center is None:
            return ((n_y - 1) / 2.0, (n_x - 1) / 2.0), False
        coords, free = [], False
        for c in self.center:
            if not isinstance(c, str):
                coords.append(c)
                continue
            if c in spatial_param_names:
                raise ValueError(f"RadialAGNPrior: center parameter {c!r} "
                                 "must be shared, not spatial")
            if c in theta_index:
                inds = theta_index[c]
                if inds.stop - inds.start != 1:
                    raise ValueError(f"RadialAGNPrior: center parameter "
                                     f"{c!r} must be a scalar")
                coords.append(theta[inds][0])
                free = True
            elif config_dict is not None and c in config_dict:
                coords.append(float(np.atleast_1d(config_dict[c]["init"])[0]))
            else:
                raise ValueError(
                    f"RadialAGNPrior: center parameter {c!r} is not in the "
                    "model. Add it to the shared config (see "
                    "agn_center_config) or pass a numeric center.")
        return tuple(coords), free

    @staticmethod
    def _prior_bounds(name, config_dict, shape):
        """Lower/upper bounds of ``name``'s prior, broadcast to ``shape``."""
        prior = config_dict[name].get("prior")
        try:
            lo, hi = prior.bounds()
        except (AttributeError, NotImplementedError):
            lo, hi = -np.inf, np.inf
        n = int(np.prod(shape))
        lo = np.broadcast_to(np.asarray(lo, dtype=float), (n,)).reshape(shape)
        hi = np.broadcast_to(np.asarray(hi, dtype=float), (n,)).reshape(shape)
        return lo, hi

    def log_prior(self, theta, theta_index, spatial_param_names,
                  spatial_n_per_pixel, n_y, n_x, config_dict=None):
        """Evaluate the radial AGN log-prior.

        Parameters
        ----------
        theta : jnp.ndarray of shape ``(ndim,)``
        theta_index : dict of str -> slice
        spatial_param_names : list of str
        spatial_n_per_pixel : dict of str -> int
        n_y, n_x : int
        config_dict : dict, optional
            The model's ``config_dict``. Needed for fixed named centre
            parameters, for default ``off_values`` and for a free centre;
            supplied automatically inside ``SpatialPriorSet``.

        Returns
        -------
        lnp : float
        """
        (cy, cx), center_free = self._resolve_center(
            theta, theta_index, spatial_param_names, config_dict, n_y, n_x)
        dtype = _float_dtype()
        yy, xx = jnp.meshgrid(jnp.arange(n_y, dtype=dtype),
                              jnp.arange(n_x, dtype=dtype), indexing="ij")
        r2 = (yy - cy)**2 + (xx - cx)**2  # (n_y, n_x)
        weight = (r2 / self.r_scale**2)[:, :, None]  # (n_y, n_x, 1)

        lnp = 0.0
        for name in self.param_names:
            if name not in spatial_param_names:
                continue
            if name not in theta_index:
                continue

            n_per_pixel = spatial_n_per_pixel.get(name, 1)
            shape = (n_y, n_x, n_per_pixel)
            field = theta[theta_index[name]].reshape(shape)

            needs_bounds = center_free or name not in self.off_values
            if needs_bounds and config_dict is None:
                raise ValueError(
                    f"RadialAGNPrior: {name!r} needs the model config_dict "
                    "(evaluate through SpatialPriorSet) or an explicit "
                    "off_values entry")
            if needs_bounds:
                lo, hi = self._prior_bounds(name, config_dict, shape)
            if name in self.off_values:
                off = np.broadcast_to(
                    np.asarray(self.off_values[name], dtype=float), shape)
            else:
                if not np.all(np.isfinite(lo)):
                    raise ValueError(
                        f"RadialAGNPrior: the prior of {name!r} has no finite "
                        f"lower bound; pass off_values={{{name!r}: value}}")
                off = lo
            delta = field - jnp.asarray(off, dtype=dtype)
            lnp = lnp - 0.5 * jnp.sum(weight * delta**2)

            if center_free:
                prior = config_dict[name].get("prior")
                if type(prior) not in (_priors.Uniform, _priors.TopHat):
                    raise NotImplementedError(
                        f"RadialAGNPrior with a free center needs a "
                        f"Uniform/TopHat prior on {name!r} (got "
                        f"{type(prior).__name__}) to normalise the prior")
                if np.any(off < lo) or np.any(off > hi):
                    raise ValueError(
                        f"RadialAGNPrior: off value of {name!r} must lie "
                        "within its prior range when the center is free")
                lnp = lnp - jnp.sum(_log_truncated_gaussian_norm(
                    weight, jnp.asarray(lo - off, dtype=dtype),
                    jnp.asarray(hi - off, dtype=dtype)))

        return lnp


def agn_center_config(center, half_width=None, names=("agn_yc", "agn_xc")):
    """Shared-config entries for a :class:`RadialAGNPrior` centre.

    Parameters
    ----------
    center : pair of float
        ``(y, x)`` in model-grid pixel coordinates (see
        :func:`~prospect.models.image_geometry.observation_to_model_pixel`).
    half_width : float or pair of float, optional
        If given, the centre is free with a ``TopHat(c - half_width,
        c + half_width)`` prior on each coordinate (model pixels);
        otherwise it is fixed at ``center``.
    names : pair of str
        Parameter names, ``(y, x)``.

    Returns
    -------
    dict
        Entries to merge into the shared config, e.g.
        ``sm.scene_configs(..., extra_shared=agn_center_config((12.3, 14.8)))``,
        used with ``RadialAGNPrior(center=("agn_yc", "agn_xc"))``.
    """
    if len(center) != 2 or len(names) != 2:
        raise ValueError("center and names must be (y, x) pairs")
    free = half_width is not None
    widths = np.broadcast_to(np.asarray(half_width if free else 0.0,
                                        dtype=float), (2,))
    if free and not np.all((widths > 0) & np.isfinite(widths)):
        raise ValueError("half_width must be finite and positive")
    cfg = {}
    for name, c, hw in zip(names, center, widths):
        c = float(c)
        entry = {"N": 1, "isfree": free, "init": np.array([c]),
                 "units": "model pixels"}
        if free:
            entry["prior"] = _priors.TopHat(mini=c - hw, maxi=c + hw)
        cfg[name] = entry
    return cfg
