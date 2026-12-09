"""Prior widths used to make scene quantities dimensionless.

The GMRF smoothing strength and the MAP optimizer's coordinate scaling both
measure a parameter in units of its prior's width: the half-width of the
central 68% interval, ``(ppf(0.841) - ppf(0.159)) / 2``. That is ``sigma``
for a Normal, ``0.34 (maxi - mini)`` for a TopHat, and finite for a StudentT
(whose standard deviation may not be).
"""

import numpy as np


__all__ = ["prior_half_width"]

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
