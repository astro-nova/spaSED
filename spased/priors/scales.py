"""Prior widths used to make scene quantities dimensionless.

The GMRF smoothing strength and the MAP optimizer's coordinate scaling both
measure a parameter in units of its prior's width: the half-width of the
central 68% interval, ``(ppf(0.841) - ppf(0.159)) / 2``. That is ``sigma``
for a Normal, ``0.34 (maxi - mini)`` for a TopHat, and finite for a StudentT
(whose standard deviation may not be).
"""

import numpy as np

from .distributions import Uniform, ClippedNormal, ClippedStudentT


__all__ = ["prior_half_width", "prior_pixel_precision"]

# CDF values at -1 and +1 sigma of a Gaussian: (ppf(hi) - ppf(lo)) / 2 is the
# half-width of the central 68.3% interval, equal to sigma for a Normal.
SCALE_QUANTILES = (0.15865525393145707, 0.8413447460685429)


def prior_half_width(prior):
    """Half-width of ``prior``'s central 68% interval, elementwise.

    Parameters
    ----------
    prior : :class:`~spased.priors.Prior`
        Its parameters may be scalars, per-component vectors or per-pixel
        grids; the result has their broadcast shape.

    Returns
    -------
    s : ndarray
        Shape of the broadcast prior parameters (``()`` for a scalar prior).
    """
    shapes = [np.shape(prior.params[k]) for k in prior.prior_params
              if k in prior.params]
    shape = np.broadcast_shapes(*shapes) if shapes else ()
    lo, hi = (np.asarray(prior.unit_transform(np.full(shape, q)), dtype=float)
              for q in SCALE_QUANTILES)
    return 0.5 * (hi - lo)


def prior_pixel_precision(prior, coupled):
    """What a map's own prior adds to the curvature of each pixel, elementwise; the samplers' metric uses it.

    ``coupled`` (a continuity prior acts on the map): the prior's curvature inside its range, 0 for a uniform prior,
    ``1 / sigma^2`` for a :class:`~spased.priors.ClippedNormal`, and for a :class:`~spased.priors.ClippedStudentT` its
    average over the unclipped distribution, ``(df + 1) / ((df + 3) scale^2)`` (the curvature itself is negative in the
    tails). Otherwise the prior alone holds the pixel, and it is the inverse variance: ``12 / width^2`` for a uniform
    prior. ``None`` for any other class. This only sets step directions, never the density."""
    is_a = lambda cls: isinstance(prior, cls) or cls.__name__ in (c.__name__ for c in type(prior).__mro__)
    if is_a(Uniform):
        return 0.0 if coupled else 12.0 / np.asarray(prior.scale, float) ** 2
    if not (is_a(ClippedNormal) or is_a(ClippedStudentT)):
        return None
    if not coupled:
        return 1.0 / np.asarray(prior.distribution.var(*prior.args, loc=prior.loc, scale=prior.scale), float)
    c = 1.0 / np.asarray(prior.scale, float) ** 2
    if is_a(ClippedStudentT):
        df = np.asarray(prior.params["df"], float)
        c = c * (df + 1.0) / (df + 3.0)
    return c
