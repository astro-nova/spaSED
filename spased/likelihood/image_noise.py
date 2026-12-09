"""Noise models of image observations in the 2D scene likelihood.

The scene likelihood supports exactly one noise model,
:class:`IndependentGaussian`: independent Gaussian noise with a fixed
uncertainty on every unmasked image pixel. It only prepares the per-image
constants; ``Model.build_log_posterior_fn`` forms the chi-square
itself, in the reference-centred delta-chi2 form that keeps float32 sampling
viable (see ``CLAUDE.md``, "Precision").

A future image noise model (correlated noise, outliers, a fitted jitter) must
bring its own residual weighting to that likelihood; it cannot be expressed
through these two images.
"""

import numpy as np


__all__ = ["IndependentGaussian", "image_noise"]


class IndependentGaussian:
    """Independent Gaussian noise on the unmasked pixels of an image.

    ``ln L = -0.5 sum_good ((pred - flux) / sigma)^2 + const`` with
    ``sigma = obs.uncertainty`` fixed. The ``theta``-independent
    normalization is dropped by the scene likelihood.
    """

    def flux_image(self, obs, dtype=None):
        """Observed flux with masked pixels set to 0 (masked NaNs removed).

        ``0 * NaN`` is still NaN, so masked values must be replaced before
        any residual arithmetic.
        """
        import jax.numpy as jnp
        dtype = _dtype(dtype)
        good = jnp.asarray(obs.good, dtype=bool)
        return jnp.where(good, jnp.asarray(obs.flux, dtype=dtype), 0.0)

    def weight_image(self, obs, dtype=None):
        """Inverse variance ``1 / sigma^2`` on good pixels (0 on masked ones)."""
        import jax.numpy as jnp
        dtype = _dtype(dtype)
        good = jnp.asarray(obs.good, dtype=bool)
        unc = jnp.asarray(obs.uncertainty, dtype=dtype)
        safe_var = jnp.where(good, unc**2, 1.0)
        return jnp.where(good, 1.0 / safe_var, 0.0)

    def __repr__(self):
        return "IndependentGaussian()"


def _dtype(dtype):
    if dtype is not None:
        return dtype
    from ..utils.jax_dtype import float_dtype
    return float_dtype()


def image_noise(obs, layout=None):
    """The :class:`IndependentGaussian` noise model of image ``obs``.

    A plain ``NoiseModel`` (the old default, e.g. in pickled observations)
    is accepted when it has no kernels and no outlier fraction: it describes
    the same likelihood. Anything else raises ``TypeError`` rather than
    being silently ignored.

    Parameters
    ----------
    obs : ImageObservation
    layout : ParameterLayout, optional
        With a legacy ``NoiseModel``, also rejects a free or nonzero outlier
        fraction configured as a scene parameter.
    """
    from .noise_model import NoiseModel

    noise = getattr(obs, "noise", None)
    if noise is None or isinstance(noise, IndependentGaussian):
        return noise or IndependentGaussian()
    if type(noise) is not NoiseModel:
        raise TypeError(
            "The scene likelihood supports only independent Gaussian image "
            f"noise; observation {getattr(obs, 'name', obs)!r} uses "
            f"{type(noise).__name__}")
    trivial = (not noise.kernels
               and np.all(np.asarray(noise.f_outlier) == 0))
    name = noise.frac_out_name
    if trivial and layout is not None and name in layout:
        spec = layout.spec(name)
        trivial = not spec.free and np.all(spec.init == 0)
    if not trivial:
        raise TypeError("The scene likelihood does not support outlier or "
                        "kernel noise")
    return IndependentGaussian()
