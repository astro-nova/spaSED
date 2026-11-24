"""Parametric sources rendered as derived per-pixel maps (design: todo/parametric_agn.md).

A parametric source (e.g. an AGN) has a total luminosity, a centre and possibly shape parameters, all shared
scene parameters. Its light is distributed over the model grid as fractions ``w_i`` (intrinsic, before the PSF),
and the per-pixel spectral input it replaces (e.g. ``log_lagn_5500``) is generated from them,

    field_i = log10 L_total + log10 w_i,

so the map is derived, never sampled: only the shared parameters are. Everything downstream (the per-pixel spectral
model or photometry emulator with each pixel's own dust, PSF, resampling, likelihood) is unchanged.

Discretization, one rule for every profile: the profile is represented by quadrature points in its own frame
(offsets from the centre with fractions summing to 1; a point source is one point), and each point is deposited on
the grid with **quadratic B-spline weights** (3 x 3 pixels; "TSC" in particle-mesh codes). Per point and axis the
weights are non-negative and sum to 1 (flux conserved; weight falling off the grid is lost, not renormalized), their
centroid is the point's exact position, their variance is 1/4 px^2 at every position (no pull towards pixel
centres; bilinear weights vary from 0 to 1/4), and they are continuously differentiable in the position. The cost is
a constant extra spread of sigma = 0.5 model pixel.

Coordinates are model-grid pixel coordinates ``(y, x)``, 0-based, pixel centres at integers (as
:class:`~spased.priors.RadialDecayPrior`; :func:`~spased.models.image_geometry.observation_to_model_pixel` converts a
position measured on an observed image).

Use (a point-source AGN; the per-pixel field stays in the spectral model's params, fixed, its ``init`` unused)::

    params["log_lagn_5500"] = {"spatial": True, "free": False, "init": 0.0}
    extra_shared = {
        "log_lagn_5500_total": {"N": 1, "isfree": True, "init": np.array([12.0]), "prior": TopHat(3, 14)},
        "agn_yc": {"N": 1, "isfree": True, "init": np.array([yc]), "prior": TopHat(yc - 15, yc + 15)},
        "agn_xc": {"N": 1, "isfree": True, "init": np.array([xc]), "prior": TopHat(xc - 15, xc + 15)}}
    model = Model(sm, params, grid, spatial_priors=..., extra_shared=extra_shared,
                  derived_fields=[PointSource()])
"""

import numpy as np

__all__ = ["ProfileSource", "PointSource", "bspline2_weights", "W_FLOOR"]

# Fractions below this enter the log as this value: the pixel then carries 1e-30 of the source's luminosity,
# below float32 resolution of any sum it enters (relative 6e-8), and the field stays finite (no log 0 / -inf
# reaching the spectral model). Numerical guard, not a modelling choice.
W_FLOOR = 1e-30


def bspline2_weights(c, n, xp=np):
    """Quadratic B-spline weights of positions ``c`` (shape ``(k,)``) on ``n`` pixel centres ``0 .. n-1``:
    ``(k, n)``. ``B(t) = 3/4 - t^2`` for ``|t| <= 1/2``, ``(3/2 - |t|)^2 / 2`` for ``1/2 < |t| < 3/2``, else 0, with
    ``t`` the distance from the pixel centre. Elementwise only (no matmul, so no reduced-precision GPU path)."""
    c = xp.asarray(c)
    t = xp.arange(n, dtype=c.dtype)[None, :] - c.reshape(-1, 1)
    a = xp.abs(t)
    inner = 0.75 - t * t
    outer = 0.5 * (1.5 - a) ** 2
    return xp.where(a <= 0.5, inner, xp.where(a < 1.5, outer, xp.zeros_like(t)))


class ProfileSource:
    """A parametric source generating one per-pixel field (base class; subclasses define :meth:`points`).

    Parameters
    ----------
    field : str
        The per-pixel spectral input this source generates (a log10 luminosity map, e.g. ``"log_lagn_5500"``): a
        single-component spatial parameter, configured fixed (its ``init`` is unused).
    luminosity : str
        Shared scalar parameter: log10 of the source's total, i.e. of the sum of ``10**field`` over the plane
        (light deposited off the grid included).
    center : (str or float, str or float)
        ``(y, x)`` in model pixels: shared scalar parameter names (free or fixed) or numbers.
    """

    shape_names = ()

    def __init__(self, field="log_lagn_5500", luminosity="log_lagn_5500_total", center=("agn_yc", "agn_xc")):
        if len(center) != 2:
            raise ValueError("center must be a (y, x) pair")
        self.field = str(field)
        self.luminosity = str(luminosity)
        self.center = tuple(c if isinstance(c, str) else float(c) for c in center)

    # ------------------------------------------------------------------
    def input_names(self):
        """Shared parameters this source reads (luminosity, centre names, shape)."""
        return ((self.luminosity,) + tuple(c for c in self.center if isinstance(c, str))
                + tuple(self.shape_names))

    def points(self, params, xp):
        """Quadrature points of the profile: ``(dy, dx, f)``, offsets from the centre in model pixels and
        fractions summing to 1, each of shape ``(k,)``."""
        raise NotImplementedError

    @staticmethod
    def _scalar(params, c, xp, dtype):
        if isinstance(c, str):
            return xp.asarray(params[c], dtype=dtype).reshape(())
        return xp.asarray(c, dtype=dtype)

    def fractions(self, params, grid_shape, xp=np):
        """Fractions ``w`` of the total per pixel, ``(n_y, n_x)``."""
        dtype = xp.asarray(params[self.luminosity]).dtype
        n_y, n_x = grid_shape
        yc, xc = (self._scalar(params, c, xp, dtype) for c in self.center)
        dy, dx, f = self.points(params, xp)
        wy = bspline2_weights(yc + xp.asarray(dy, dtype=dtype), n_y, xp)          # (k, n_y)
        wx = bspline2_weights(xc + xp.asarray(dx, dtype=dtype), n_x, xp)          # (k, n_x)
        f = xp.asarray(f, dtype=dtype)
        return xp.sum(f[:, None, None] * wy[:, :, None] * wx[:, None, :], axis=0)

    def field_values(self, params, grid_shape, xp=np):
        """The generated field ``log10 L_total + log10 max(w, W_FLOOR)``, ``(n_y, n_x)``."""
        w = self.fractions(params, grid_shape, xp)
        log_l = xp.asarray(params[self.luminosity], dtype=w.dtype).reshape(())
        return log_l + xp.log10(xp.maximum(w, xp.asarray(W_FLOOR, dtype=w.dtype)))

    # ------------------------------------------------------------------
    def validate(self, specs):
        """Check against the layout's ``{name: ParameterSpec}``: the field a fixed single-component spatial
        parameter, every input a shared scalar parameter."""
        f = specs.get(self.field)
        if f is None:
            raise ValueError(f"{type(self).__name__}: field {self.field!r} is not a model parameter (configure it "
                             "as a fixed spatial parameter; its init is unused)")
        if not f.spatial or f.n != 1:
            raise ValueError(f"{type(self).__name__}: field {self.field!r} must be a single-component spatial "
                             "parameter")
        if f.free:
            raise ValueError(f"{type(self).__name__}: field {self.field!r} is generated from the source's "
                             "parameters; configure it fixed (its init is unused), not free")
        for n in self.input_names():
            s = specs.get(n)
            if s is None:
                raise ValueError(f"{type(self).__name__}: parameter {n!r} is not in the model (add it to the "
                                 "shared config, e.g. Model(..., extra_shared=...))")
            if s.spatial or s.size != 1:
                raise ValueError(f"{type(self).__name__}: parameter {n!r} must be a shared scalar")
        if self.field in self.input_names():
            raise ValueError(f"{type(self).__name__}: the field {self.field!r} cannot be one of its own inputs")

    def describe(self):
        cen = ", ".join(str(c) for c in self.center)
        return (f"{type(self).__name__}: {self.field} = {self.luminosity} x profile at (y, x) = ({cen})"
                + (f", shape {', '.join(self.shape_names)}" if self.shape_names else ""))

    def __repr__(self):
        return self.describe()


class PointSource(ProfileSource):
    """A point source: all its light at the centre, deposited with quadratic B-spline weights (3 x 3 pixels;
    exact centroid, variance 1/4 px^2 per axis at every position, continuously differentiable in the centre)."""

    def points(self, params, xp):
        z = xp.zeros(1)
        return z, z, xp.ones(1)
