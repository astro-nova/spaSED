"""JAX-native log densities for the scalar priors used by scene models.

This module deliberately uses an allow-list.  A scipy-backed Prospector prior
cannot safely be called while tracing JAX code, and treating an unknown prior
as uniform would silently change the statistical model.
"""

import numpy as np

import jax.numpy as jnp
from jax.scipy.special import betaln, gammaln, log_ndtr, xlogy

from . import distributions as priors
from ..utils.jax_dtype import float_dtype as _float_dtype

__all__ = ["build_log_prior", "build_parameter_log_prior"]


_SUPPORTED = (
    priors.Uniform, priors.TopHat, priors.Normal, priors.StudentT,
    priors.ClippedNormal, priors.ClippedStudentT, priors.LogUniform, priors.LogNormal, priors.Beta,
)


def _array(value):
    return jnp.asarray(value, dtype=_float_dtype())


def _require(condition, message):
    if not np.all(condition):
        raise ValueError(message)


def build_log_prior(prior):
    """Return a JAX function evaluating an elementwise normalized log density.

    Parameters are copied into JAX arrays when this function is built, so later
    mutation of a Prospector prior does not alter an already-compiled posterior.
    They broadcast against the evaluated value: a scalar prior applies to a
    whole parameter map, a per-component or per-pixel one to its axis.
    """
    # Check exact types: custom subclasses may have different density semantics.
    if type(prior) not in _SUPPORTED:
        raise TypeError(
            f"Unsupported JAX prior type {type(prior).__module__}."
            f"{type(prior).__name__}; add an explicit density implementation")

    p = prior.params
    if type(prior) in (priors.Uniform, priors.TopHat):
        lo, hi = _array(p["mini"]), _array(p["maxi"])
        _require(np.asarray(p["maxi"]) > np.asarray(p["mini"]),
                 "Uniform prior requires maxi > mini")
        log_norm = -jnp.log(hi - lo)

        def logpdf(x):
            return jnp.where((x >= lo) & (x <= hi), log_norm, -jnp.inf)

    elif type(prior) is priors.Normal:
        mean, sigma = _array(p["mean"]), _array(p["sigma"])
        _require(np.asarray(p["sigma"]) > 0, "Normal prior requires sigma > 0")
        log_norm = -jnp.log(sigma) - 0.5 * jnp.log(2.0 * jnp.pi)

        def logpdf(x):
            return log_norm - 0.5 * ((x - mean) / sigma) ** 2

    elif type(prior) is priors.StudentT:
        mean, scale, df = (_array(p[k]) for k in ("mean", "scale", "df"))
        _require(np.asarray(p["scale"]) > 0, "StudentT prior requires scale > 0")
        _require(np.asarray(p["df"]) > 0, "StudentT prior requires df > 0")
        log_norm = (gammaln((df + 1.0) / 2.0) - gammaln(df / 2.0)
                    - 0.5 * jnp.log(df * jnp.pi) - jnp.log(scale))

        def logpdf(x):
            z = (x - mean) / scale
            return log_norm - 0.5 * (df + 1.0) * jnp.log1p(z * z / df)

    elif type(prior) is priors.ClippedNormal:
        mean, sigma, lo, hi = (_array(p[k]) for k in
                               ("mean", "sigma", "mini", "maxi"))
        _require(np.asarray(p["sigma"]) > 0,
                 "ClippedNormal prior requires sigma > 0")
        _require(np.asarray(p["maxi"]) > np.asarray(p["mini"]),
                 "ClippedNormal prior requires maxi > mini")
        a, b = (lo - mean) / sigma, (hi - mean) / sigma
        # log(Phi(b) - Phi(a)), evaluated without cancellation in the tails.
        log_phi_a, log_phi_b = log_ndtr(a), log_ndtr(b)
        log_z_cdf = (log_phi_b
                     + jnp.log1p(-jnp.exp(log_phi_a - log_phi_b)))
        log_sf_a, log_sf_b = log_ndtr(-a), log_ndtr(-b)
        log_z_sf = (log_sf_a
                    + jnp.log1p(-jnp.exp(log_sf_b - log_sf_a)))
        log_z = jnp.where(a > 0, log_z_sf, log_z_cdf)
        log_norm = -jnp.log(sigma) - 0.5 * jnp.log(2.0 * jnp.pi) - log_z

        def logpdf(x):
            value = log_norm - 0.5 * ((x - mean) / sigma) ** 2
            return jnp.where((x >= lo) & (x <= hi), value, -jnp.inf)

    elif type(prior) is priors.ClippedStudentT:
        mean, scale, df, lo, hi = (_array(p[k]) for k in ("mean", "scale", "df", "mini", "maxi"))
        _require(np.asarray(p["scale"]) > 0, "ClippedStudentT prior requires scale > 0")
        _require(np.asarray(p["df"]) > 0, "ClippedStudentT prior requires df > 0")
        _require(np.asarray(p["maxi"]) > np.asarray(p["mini"]), "ClippedStudentT prior requires maxi > mini")
        # the clipped mass is a constant: from scipy in double precision (JAX has no Student t CDF)
        log_norm = (gammaln((df + 1.0) / 2.0) - gammaln(df / 2.0) - 0.5 * jnp.log(df * jnp.pi) - jnp.log(scale)
                    - _array(np.log(priors._t_mass(*prior.args))))

        def logpdf(x):
            z = (x - mean) / scale
            value = log_norm - 0.5 * (df + 1.0) * jnp.log1p(z * z / df)
            return jnp.where((x >= lo) & (x <= hi), value, -jnp.inf)

    elif type(prior) is priors.LogUniform:
        lo, hi = _array(p["mini"]), _array(p["maxi"])
        _require(np.asarray(p["mini"]) > 0,
                 "LogUniform prior requires mini > 0")
        _require(np.asarray(p["maxi"]) > np.asarray(p["mini"]),
                 "LogUniform prior requires maxi > mini")
        log_norm = -jnp.log(jnp.log(hi / lo))

        def logpdf(x):
            safe_x = jnp.where(x > 0, x, 1.0)
            value = log_norm - jnp.log(safe_x)
            return jnp.where((x >= lo) & (x <= hi), value, -jnp.inf)

    elif type(prior) is priors.LogNormal:
        sigma = _array(p["sigma"])
        # Match scipy.stats.lognorm in priors.LogNormal exactly.
        mu = _array(p["mode"]) + sigma ** 2
        _require(np.asarray(p["sigma"]) > 0,
                 "LogNormal prior requires sigma > 0")
        log_norm = -jnp.log(sigma) - 0.5 * jnp.log(2.0 * jnp.pi)

        def logpdf(x):
            safe_x = jnp.where(x > 0, x, 1.0)
            lx = jnp.log(safe_x)
            value = log_norm - lx - 0.5 * ((lx - mu) / sigma) ** 2
            return jnp.where(x > 0, value, -jnp.inf)

    else:  # Beta
        lo, hi = _array(p.get("mini", 0.0)), _array(p.get("maxi", 1.0))
        alpha, beta = (_array(p[k]) for k in ("alpha", "beta"))
        _require(np.asarray(p.get("maxi", 1.0)) > np.asarray(p.get("mini", 0.0)),
                 "Beta prior requires maxi > mini")
        _require(np.asarray(p["alpha"]) > 0, "Beta prior requires alpha > 0")
        _require(np.asarray(p["beta"]) > 0, "Beta prior requires beta > 0")
        width = hi - lo
        log_norm = -betaln(alpha, beta) - jnp.log(width)

        def logpdf(x):
            y = (x - lo) / width
            # xlogy gives the correct limiting value when coefficient is zero.
            value = (log_norm + xlogy(alpha - 1.0, y)
                     + xlogy(beta - 1.0, 1.0 - y))
            return jnp.where((y >= 0.0) & (y <= 1.0), value, -jnp.inf)

    return logpdf


def build_parameter_log_prior(config_dict, theta_index):
    """Build ``theta -> scalar log p(theta)`` from a flat model configuration.

    ``theta[theta_index[name]]`` is evaluated with ``config_dict[name]
    ["prior"]``. Scene models use ``ParameterLayout.build_log_prior``, which
    evaluates each prior on the field-shaped value instead.
    """
    terms = []
    for name, inds in theta_index.items():
        prior = config_dict[name].get("prior")
        if prior is None:
            raise ValueError(f"Free parameter {name!r} has no prior")
        terms.append((inds, build_log_prior(prior)))

    def log_prior(theta):
        total = jnp.asarray(0.0, dtype=_float_dtype())
        for inds, logpdf in terms:
            total = total + jnp.sum(logpdf(theta[inds]))
        return total

    return log_prior
