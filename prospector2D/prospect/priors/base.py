"""Spatial priors: the common interface and the container that combines them.

A spatial prior is a log-density over whole parameter *maps* (it links
pixels), evaluated inside the JAX log-posterior.  To add one (e.g. a Sersic
profile prior), subclass :class:`SpatialPrior` in its own module
(``<name>_prior.py``), implement :meth:`SpatialPrior.log_prior`, and export it
from :mod:`prospect.priors`.  :class:`SpatialPriorSet` sums any number of them.
"""

__all__ = ["SpatialPrior", "SpatialPriorSet"]


class SpatialPrior:
    """Base class of spatial priors.

    Subclasses implement :meth:`log_prior`, which must be JAX-traceable
    (``jax.numpy`` only, no Python control flow on traced values).  Set
    ``requires_config = True`` to receive the model's ``config_dict`` (e.g.
    to read parameter priors or bounds).
    """

    requires_config = False

    def log_prior(self, theta, theta_index, spatial_param_names,
                  spatial_n_per_pixel, n_y, n_x, config_dict=None):
        """Log-prior of the parameter maps in ``theta``.

        Parameters
        ----------
        theta : jnp.ndarray (ndim,)
            Full parameter vector (shared parameters first, then spatial).
        theta_index : dict of str -> slice
            Where each parameter lives in ``theta``.
        spatial_param_names : list of str
        spatial_n_per_pixel : dict of str -> int
            Components per pixel (e.g. 6 for ``logsfr_ratios``).
        n_y, n_x : int
            Model grid shape.
        config_dict : dict, optional
            The model's ``config_dict`` (only if ``requires_config``).

        Returns
        -------
        lnp : scalar
        """
        raise NotImplementedError

    @staticmethod
    def field(theta, theta_index, name, n_per_pixel, n_y, n_x):
        """The map of spatial parameter ``name``, shape ``(n_y, n_x, n_per_pixel)``."""
        return theta[theta_index[name]].reshape(n_y, n_x, n_per_pixel)


class SpatialPriorSet:
    """Container for combining multiple spatial priors.

    Parameters
    ----------
    priors : list
        List of spatial prior objects, each implementing a ``log_prior``
        method with signature
        ``(theta, theta_index, spatial_param_names, spatial_n_per_pixel, n_y, n_x) -> float``.
        A prior with ``requires_config = True`` also receives the model's
        ``config_dict`` as a keyword argument.

    Examples
    --------
    >>> gmrf = GMRFPrior(smoothing={"logmass": 400.0, "logzsol": 400.0,
    ...                              "logsfr_ratios": 100.0})
    >>> agn = RadialAGNPrior(r_scale=2.0)
    >>> spatial_priors = SpatialPriorSet([gmrf, agn])
    """

    def __init__(self, priors=None):
        self.priors = priors or []

    def log_prior(self, theta, theta_index, spatial_param_names,
                  spatial_n_per_pixel, n_y, n_x, config_dict=None):
        """Evaluate the combined spatial log-prior.

        Parameters
        ----------
        theta : jnp.ndarray of shape ``(ndim,)``
        theta_index : dict of str -> slice
        spatial_param_names : list of str
        spatial_n_per_pixel : dict of str -> int
        n_y, n_x : int
        config_dict : dict, optional
            The model's ``config_dict``, passed on to priors that set
            ``requires_config``.

        Returns
        -------
        lnp : float
        """
        lnp = 0.0
        for prior in self.priors:
            kwargs = ({"config_dict": config_dict}
                      if getattr(prior, "requires_config", False) else {})
            lnp = lnp + prior.log_prior(theta, theta_index,
                                         spatial_param_names,
                                         spatial_n_per_pixel,
                                         n_y, n_x, **kwargs)
        return lnp
