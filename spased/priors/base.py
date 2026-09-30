"""Spatial priors: the common interface and the container that combines them.

A spatial prior is a log-density over whole parameter *maps* (it links
pixels), evaluated inside the JAX log-posterior.  To add one (e.g. a Sersic
profile prior), subclass :class:`SpatialPrior` in its own module
(``<name>_prior.py``), implement :meth:`SpatialPrior.log_prior`, and export it
from :mod:`spased.priors`.  :class:`SpatialPriorSet` sums any number of them.
"""

import inspect


__all__ = ["SpatialPrior", "SpatialPriorSet"]


class SpatialPrior:
    """Base class of spatial priors.

    Subclasses implement :meth:`log_prior`, which must be JAX-traceable
    (``jax.numpy`` only, no Python control flow on traced values).
    """

    def log_prior(self, params, layout):
        """Log-prior of the parameter maps.

        Parameters
        ----------
        params : dict of str -> array
            Every scene parameter in its field shape: shared ``(N,)``,
            spatial ``(n_y, n_x)``, or ``(n_y, n_x, N)`` with ``N > 1``
            components per pixel. Free parameters are traced values; fixed
            ones are constants.
        layout : :class:`~spased.models.parameter_layout.ParameterLayout`
            Grid shape, which parameters are free (``layout.is_free``), their
            priors (``layout.spec(name).prior``), bounds
            (``layout.field_bounds``) and scales.

        Returns
        -------
        lnp : scalar
        """
        raise NotImplementedError

    @staticmethod
    def components(field):
        """A spatial field as ``(n_y, n_x, N)``, adding the component axis of
        a single-component ``(n_y, n_x)`` map."""
        return field[..., None] if field.ndim == 2 else field


def _check_interface(prior):
    """Reject spatial priors written for the old flat-theta interface."""
    try:
        parameters = inspect.signature(prior.log_prior).parameters
    except (AttributeError, TypeError, ValueError):
        raise TypeError(f"{type(prior).__name__} has no log_prior method") from None
    if "theta_index" in parameters:
        raise TypeError(
            f"{type(prior).__name__}.log_prior uses the old flat interface "
            "(theta, theta_index, ...). Spatial priors now receive field-shaped "
            "parameters: implement log_prior(self, params, layout), where "
            "params[name] is the (n_y, n_x[, N]) map; see "
            "spased.priors.SpatialPrior.")


class SpatialPriorSet:
    """Container for combining multiple spatial priors.

    Parameters
    ----------
    priors : SpatialPrior or list of SpatialPrior
        Each implements ``log_prior(params, layout)``.

    Examples
    --------
    >>> gmrf = GMRFPrior(smoothing={"logmass": 400.0, "logzsol": 400.0,
    ...                              "logsfr_ratios": 100.0})
    >>> agn = RadialAGNPrior(r_scale=2.0)
    >>> spatial_priors = SpatialPriorSet([gmrf, agn])
    """

    def __init__(self, priors=None):
        if priors is None:
            priors = []
        elif isinstance(priors, SpatialPriorSet):
            priors = list(priors.priors)
        elif not isinstance(priors, (list, tuple)):
            priors = [priors]
        for prior in priors:
            _check_interface(prior)
        self.priors = list(priors)

    def log_prior(self, params, layout):
        """Sum of the member log-priors (arguments as :meth:`SpatialPrior.log_prior`)."""
        lnp = 0.0
        for prior in self.priors:
            lnp = lnp + prior.log_prior(params, layout)
        return lnp
