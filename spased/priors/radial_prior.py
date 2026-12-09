"""Radial decay prior: amplitude maps pulled to an "off" value away from a centre.

- :class:`RadialDecayPrior` pulls the listed amplitude maps toward an
  explicit off value with increasing distance from a centre (e.g. an AGN
  amplitude confined to the nucleus); the centre is fixed or a pair of shared
  model parameters.
- :func:`radial_center_config`: scene-config entries for a free centre.
"""

import numpy as np
import jax.numpy as jnp
from jax.scipy.special import erf

from . import distributions as _priors
from .base import SpatialPrior
from ..utils.jax_dtype import float_dtype as _float_dtype


__all__ = ["RadialDecayPrior", "radial_center_config"]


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


class RadialDecayPrior(SpatialPrior):
    """Radial decay prior: amplitudes pulled toward an off value away from a centre.

    For each listed parameter map :math:`x` the log-prior is

    .. math::

        \\ln p(x) = -\\frac{1}{2} \\sum_i \\frac{r_i^2}{r_{\\mathrm{scale}}^2}
        \\,(x_i - x_{\\mathrm{off}})^2

    where :math:`r_i` is the distance, in model pixels, from pixel *i* to the
    centre and :math:`x_{\\mathrm{off}}` is the parameter's explicit off value.
    At radius :math:`r` this is a Gaussian of width
    :math:`r_{\\mathrm{scale}}/r` on :math:`x - x_{\\mathrm{off}}` (in the
    parameter's own units): the pixel at the centre is left free and the
    amplitude is pulled increasingly strongly to the off value with distance.
    It is not a surface-brightness profile (not an exponential disk, not a
    half-light radius): it says where emission of this kind may appear.

    Parameters
    ----------
    r_scale : float
        Scale radius in model pixels. Smaller values confine the amplitude
        more tightly; a natural choice is the PSF half-width in model pixels.

    param_names : list of str
        Parameters the prior acts on: free spatial maps of the model (checked
        when the model is built).

    off_values : dict
        ``{name: value}`` for every parameter in ``param_names``: the "off"
        value each map is pulled to (a scalar, or one value per component),
        in the parameter's own units (e.g. a log luminosity well below the
        detection limit, or 0 for a linear fraction).

    center : pair, optional
        Centre ``(y, x)`` in model-grid pixel coordinates (0-based pixel
        indices; pixel centres at integers, ``x`` along columns). Each entry
        is either a number (a fixed position) or the name of a shared scalar
        model parameter, e.g. ``("agn_yc", "agn_xc")``. A named parameter may
        be fixed (its ``init`` is used) or free, in which case the centre is
        sampled together with everything else (see Notes). Default: the
        middle of the grid, ``((n_y-1)/2, (n_x-1)/2)``.
        :func:`radial_center_config` builds the shared-config entries and
        :func:`~spased.models.image_geometry.observation_to_model_pixel`
        converts a peak measured on an observed image.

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

    def __init__(self, r_scale, param_names, off_values, center=None):
        if not np.isfinite(r_scale) or r_scale <= 0:
            raise ValueError("r_scale must be finite and positive")
        self.r_scale = float(r_scale)
        if isinstance(param_names, str) or not param_names:
            raise TypeError("RadialDecayPrior: param_names must be a non-empty list of "
                            "parameter names")
        self.param_names = list(param_names)
        off_values = dict(off_values or {})
        missing = [n for n in self.param_names if n not in off_values]
        if missing:
            raise ValueError(f"RadialDecayPrior: give an explicit off value for {missing} "
                             "(off_values={name: value})")
        extra = [n for n in off_values if n not in self.param_names]
        if extra:
            raise ValueError(f"RadialDecayPrior: off_values for {extra}, which are not in "
                             "param_names")
        for n, v in off_values.items():
            if not np.all(np.isfinite(np.asarray(v, dtype=float))):
                raise ValueError(f"RadialDecayPrior: off value of {n!r} must be finite")
        if center is not None:
            if len(center) != 2:
                raise ValueError("center must be a (y, x) pair")
            center = tuple(c if isinstance(c, str) else float(c)
                           for c in center)
            if not all(isinstance(c, str) or np.isfinite(c) for c in center):
                raise ValueError("numeric center coordinates must be finite")
        self.center = center
        self.off_values = off_values

    def parameter_names(self):
        return tuple(self.param_names)

    def _resolve_center(self, params, layout):
        """Return ``((cy, cx), free)``; ``free`` if any coordinate is sampled.

        ``params`` holds the field-shaped parameters (JAX or NumPy).
        """
        n_y, n_x = layout.grid_shape
        if self.center is None:
            return ((n_y - 1) / 2.0, (n_x - 1) / 2.0), False
        coords, free = [], False
        for c in self.center:
            if not isinstance(c, str):
                coords.append(c)
                continue
            if c in layout.spatial_names:
                raise ValueError(f"RadialDecayPrior: center parameter {c!r} "
                                 "must be shared, not spatial")
            if c not in layout:
                raise ValueError(
                    f"RadialDecayPrior: center parameter {c!r} is not in the "
                    "model. Add it to the shared config (see "
                    "radial_center_config) or pass a numeric center.")
            if layout.spec(c).size != 1:
                raise ValueError(f"RadialDecayPrior: center parameter "
                                 f"{c!r} must be a scalar")
            coords.append(params[c].reshape(()))
            free = free or layout.is_free(c)
        return tuple(coords), free

    def log_prior(self, params, layout):
        """Evaluate the radial decay log-prior.

        Parameters
        ----------
        params : dict of str -> array
            Field-shaped parameters (see :meth:`SpatialPrior.log_prior`).
        layout : ParameterLayout
            For the grid, the prior bounds (free-centre normalisation) and
            which parameters are free.

        Returns
        -------
        lnp : float
        """
        (cy, cx), center_free = self._resolve_center(params, layout)
        n_y, n_x = layout.grid_shape
        dtype = _float_dtype()
        yy, xx = jnp.meshgrid(jnp.arange(n_y, dtype=dtype),
                              jnp.arange(n_x, dtype=dtype), indexing="ij")
        r2 = (yy - cy)**2 + (xx - cx)**2  # (n_y, n_x)
        weight = (r2 / self.r_scale**2)[:, :, None]  # (n_y, n_x, 1)

        lnp = 0.0
        for name in self.param_names:
            if name not in layout.spatial_names or not layout.is_free(name):
                continue

            spec = layout.spec(name)
            shape = (n_y, n_x, spec.n)
            field = self.components(params[name])

            if center_free:
                lo, hi = (b.reshape(shape) for b in layout.field_bounds(name))
            off = np.broadcast_to(
                np.asarray(self.off_values[name], dtype=float), shape)
            delta = field - jnp.asarray(off, dtype=dtype)
            lnp = lnp - 0.5 * jnp.sum(weight * delta**2)

            if center_free:
                if type(spec.prior) not in (_priors.Uniform, _priors.TopHat):
                    raise NotImplementedError(
                        f"RadialDecayPrior with a free center needs a "
                        f"Uniform/TopHat prior on {name!r} (got "
                        f"{type(spec.prior).__name__}) to normalise the prior")
                if np.any(off < lo) or np.any(off > hi):
                    raise ValueError(
                        f"RadialDecayPrior: off value of {name!r} must lie "
                        "within its prior range when the center is free")
                lnp = lnp - jnp.sum(_log_truncated_gaussian_norm(
                    weight, jnp.asarray(lo - off, dtype=dtype),
                    jnp.asarray(hi - off, dtype=dtype)))

        return lnp


def radial_center_config(center, half_width=None, names=("center_y", "center_x")):
    """Shared-config entries for a :class:`RadialDecayPrior` centre.

    Parameters
    ----------
    center : pair of float
        ``(y, x)`` in model-grid pixel coordinates (see
        :func:`~spased.models.image_geometry.observation_to_model_pixel`).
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
        ``Model(components, params, grid,
        extra_shared=radial_center_config((12.3, 14.8)))``, used with
        ``RadialDecayPrior(..., center=("center_y", "center_x"))``.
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
