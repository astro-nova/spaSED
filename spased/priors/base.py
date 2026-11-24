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

    def parameter_names(self):
        """Names of the parameter maps this prior acts on (used to check
        that no map has two spatial priors). The default reads a
        ``param_names`` attribute; override it when the prior stores them
        differently."""
        return tuple(getattr(self, "param_names", ()))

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
    >>> smooth = ContinuityPrior(pixel_sigma={"logmass": 0.1, "logzsol": 0.1})
    >>> radial = RadialDecayPrior(r_scale=2.0, param_names=["log_lagn_5500"],
    ...                           off_values={"log_lagn_5500": 2.0})
    >>> spatial_priors = SpatialPriorSet([smooth, radial])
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

    def coverage(self):
        """``{parameter name: [priors acting on it]}``."""
        out = {}
        for prior in self.priors:
            names = (prior.parameter_names() if hasattr(prior, "parameter_names")
                     else tuple(getattr(prior, "param_names", ())))
            for name in names:
                out.setdefault(name, []).append(prior)
        return out

    def validate(self, layout):
        """Check the priors against a model's parameters before fitting.

        Every listed parameter must be a free spatial parameter of the model,
        and at most one spatial prior may act on a parameter (in addition to
        its scalar prior). Raises ``ValueError`` naming the conflict.
        """
        for name, priors in self.coverage().items():
            if name not in layout:
                raise ValueError(f"spatial prior {type(priors[0]).__name__}: {name!r} is not "
                                 "a parameter of the model")
            if name not in layout.spatial_names:
                raise ValueError(f"spatial prior {type(priors[0]).__name__}: {name!r} is a "
                                 "shared parameter; spatial priors act on parameter maps")
            if name in getattr(layout, "derived_names", ()):
                raise ValueError(f"spatial prior {type(priors[0]).__name__}: {name!r} is generated by "
                                 "a parametric source (derived_fields); put priors on the source's "
                                 "parameters instead")
            if not layout.is_free(name):
                raise ValueError(f"spatial prior {type(priors[0]).__name__}: {name!r} is "
                                 "fixed; spatial priors act on fitted maps")
            if len(priors) > 1:
                raise ValueError(
                    f"{name!r} has {len(priors)} spatial priors "
                    f"({', '.join(type(p).__name__ for p in priors)}); the pipeline supports "
                    "at most one spatial prior per parameter")
        for prior in self.priors:
            if hasattr(prior, "validate"):
                prior.validate(layout)

    def log_prior(self, params, layout):
        """Sum of the member log-priors (arguments as :meth:`SpatialPrior.log_prior`)."""
        lnp = 0.0
        for prior in self.priors:
            lnp = lnp + prior.log_prior(params, layout)
        return lnp
