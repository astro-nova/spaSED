# PSF-width check for the parametric AGN (todo/parametric_agn.md, 2026-11-24): does the point source's quadratic
# B-spline deposition (a constant extra spread, variance 1/4 model px^2 per axis) matter at this quasar's
# brightness? CPU, about a minute. Needs: the AGN notebook's model with the point source (`model`, built with
# params["parametric"]), its spectral model `sm` and the model-grid observations `OBS` (e.g. prepared.observations
# from stage 1).
# Per band: the model-grid PSF's FWHM in model pixels (half-maximum area, equivalent circle), the added variance
# relative to the PSF's (0.25 / sigma^2, sigma = FWHM / 2.355), the peak drop on the observed grid, and chi2 of the
# difference "B-spline point - exact point" for a point source at the current centre's nearest pixel centre, with
# the flux that matches the data's peak there. That flux includes host light, so chi2 is an upper bound.
# Reading: chi2 << 1 in every band -> the approximation is invisible here; chi2 >~ 1 -> it shows at this brightness
# (remedy: a finer model grid, not another method).
import numpy as np
import jax.numpy as jnp
from spased.models import jax_scene_model as jsm
from spased.models.source_profiles import bspline2_weights
from spased.utils.jax_dtype import float_dtype

# %% [P0]
lay_p = model.layout
assert lay_p.derived, "the model has no parametric source"
src_p = lay_p.derived[0]
n_y, n_x = lay_p.grid_shape
yc_p, xc_p = (float(np.ravel(model.params[n])[0]) for n in src_p.center)
iy, ix = int(round(yc_p)), int(round(xc_p))
delta = np.zeros((n_y, n_x))
delta[iy, ix] = 1.0
bspl = np.outer(bspline2_weights(np.array([float(iy)]), n_y)[0], bspline2_weights(np.array([float(ix)]), n_x)[0])
model.prepare_obs(OBS, sm)
dt = float_dtype()
print(f"[P0] source {src_p.field}: centre (y, x) = ({yc_p:.2f}, {xc_p:.2f}) -> pixel centre ({iy}, {ix})")
print(f"[P0] {'band':14s} {'FWHM [px]':>9s} {'0.25/sig^2':>10s} {'peak drop':>9s} {'chi2':>10s} {'peak S/N':>9s}")
for o, od in zip(OBS, model._obs_data_cache):
    P = np.asarray(od["psf"], float)
    fwhm = 2.0 * np.sqrt(np.sum(P >= 0.5 * P.max()) / np.pi)
    sig2 = (fwhm / 2.3548) ** 2
    p_true = np.asarray(jsm._project_image(jnp.asarray(delta, dt), od), float)
    p_bs = np.asarray(jsm._project_image(jnp.asarray(bspl, dt), od), float)
    flux, unc = np.asarray(o.flux, float), np.asarray(o.uncertainty, float)
    good = np.asarray(o.mask, bool) & np.isfinite(unc) & (unc > 0)
    assert flux.shape == p_true.shape, (flux.shape, p_true.shape)
    k = np.unravel_index(np.argmax(p_true), p_true.shape)
    F = flux[k] / p_true[k]
    chi2 = float(np.sum(((F * (p_bs - p_true))[good] / unc[good]) ** 2))
    name = getattr(o, "name", None) or o.filter_name
    print(f"[P0] {name:14s} {fwhm:9.2f} {0.25 / sig2:10.3f} {1 - p_bs.max() / p_true.max():9.3f} {chi2:10.3g} "
          f"{flux[k] / unc[k]:9.1f}")
