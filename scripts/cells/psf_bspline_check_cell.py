# PSF-width check for the parametric AGN (todo/parametric_agn.md, 2026-11-24): does the point source's quadratic
# B-spline deposition (a constant extra spread, variance 1/4 model px^2 per axis) matter at this quasar's
# brightness? CPU, about a minute. Needs the pipeline notebook's stage-1 result `prepared` (prepare_model; the model
# built with params["parametric"]); uses stage 3's start (`initial`) for the source centre when it exists, else
# the model's configured centre.
# Per band and sub-pixel offset of the source from the nearest pixel centre (0, 1/4, 1/2 px; review 2026-11-24: the
# first version tested the pixel centre only): chi2 of "B-spline point - exact point" on the observed grid, with the
# flux that matches the data's peak there (host light included, so an upper bound), and the peak drop. The exact
# point is the model-grid PSF shifted by an FFT phase ramp: exact while that PSF is well sampled on the model grid
# (the forward model assumes it too); its negative lobe (min / max of the shifted PSF) flags ringing, i.e. where
# the reference itself is unreliable. Also per band: the PSF's FWHM in model pixels and 0.25 / sigma^2.
# Reading: chi2 << 1 everywhere -> the approximation is invisible here; chi2 >~ 1 -> it shows at this brightness
# (remedy: a finer model grid, not another method).
import numpy as np
import jax.numpy as jnp
from spased.models import jax_scene_model as jsm
from spased.models.source_profiles import bspline2_weights
from spased.utils.jax_dtype import float_dtype

OFFSETS_P = [(0.0, 0.0), (0.0, 0.25), (0.0, 0.5), (0.25, 0.25), (0.5, 0.5)]   # (dy, dx) test points, model px


def _fourier_shift(img, dy, dx):
    """``img`` shifted by (dy, dx) pixels (phase ramp on a zero-padded copy: no wrap-around)."""
    ny, nx = img.shape
    pad = np.pad(img, ((ny // 2, ny // 2), (nx // 2, nx // 2)))
    ky = np.fft.fftfreq(pad.shape[0])[:, None]
    kx = np.fft.fftfreq(pad.shape[1])[None, :]
    out = np.real(np.fft.ifft2(np.fft.fft2(pad) * np.exp(-2j * np.pi * (ky * dy + kx * dx))))
    return out[ny // 2:ny // 2 + ny, nx // 2:nx // 2 + nx]


# %% [P0]
model_p = prepared.model
OBS = prepared.observations
sm_p = model_p.components
lay_p = model_p.layout
assert lay_p.derived, "the model has no parametric source"
src_p = lay_p.derived[0]
n_y, n_x = lay_p.grid_shape
if "initial" in globals():                      # stage 3's start: the refined centre
    _f = lay_p.unpack(np.asarray(initial.starts[-1], float), xp=np)
    yc_p, xc_p = (float(np.ravel(_f[n])[0]) for n in src_p.center)
    _where = "stage 3's start"
else:
    yc_p, xc_p = (float(np.ravel(model_p.params[n])[0]) for n in src_p.center)
    _where = "the model's configured centre"
iy, ix = int(round(yc_p)), int(round(xc_p))
delta = np.zeros((n_y, n_x))
delta[iy, ix] = 1.0
model_p.prepare_obs(OBS, sm_p)
dt = float_dtype()
print(f"[P0] source {src_p.field}: centre (y, x) = ({yc_p:.2f}, {xc_p:.2f}) from {_where}; tests at pixel "
      f"({iy}, {ix}) + offsets {OFFSETS_P}")
print(f"[P0] {'band':14s} {'FWHM[px]':>8s} {'.25/sig2':>8s} {'peak S/N':>8s}   chi2 per offset (peak drop)   "
      "[ringing of the reference]")
for o, od in zip(OBS, model_p._obs_data_cache):
    P = np.asarray(od["psf"], float)
    fwhm = 2.0 * np.sqrt(np.sum(P >= 0.5 * P.max()) / np.pi)
    sig2 = (fwhm / 2.3548) ** 2
    conv0 = np.asarray(jsm._fftconvolve_same(jnp.asarray(delta, dt), od["psf"], od.get("psf_rfft")), float)
    flux, unc = np.asarray(o.flux, float), np.asarray(o.uncertainty, float)
    good = np.asarray(o.mask, bool) & np.isfinite(unc) & (unc > 0)
    cells, ring, snr = [], 0.0, np.nan
    for dy, dx in OFFSETS_P:
        conv = _fourier_shift(conv0, dy, dx)
        ring = max(ring, -conv.min() / conv.max())
        p_true = np.asarray(jsm._integrate_pixels(jnp.asarray(conv, dt), od), float)
        bspl = np.outer(bspline2_weights(np.array([iy + dy]), n_y)[0], bspline2_weights(np.array([ix + dx]), n_x)[0])
        p_bs = np.asarray(jsm._project_image(jnp.asarray(bspl, dt), od), float)
        assert flux.shape == p_true.shape, (flux.shape, p_true.shape)
        k = np.unravel_index(np.argmax(p_true), p_true.shape)
        F = flux[k] / p_true[k]
        chi2 = float(np.sum(((F * (p_bs - p_true))[good] / unc[good]) ** 2))
        cells.append(f"{chi2:9.3g} ({1 - p_bs.max() / p_true.max():.3f})")
        if (dy, dx) == (0.0, 0.0):
            snr = flux[k] / unc[k]
    name = getattr(o, "name", None) or o.filter_name
    print(f"[P0] {name:14s} {fwhm:8.2f} {0.25 / sig2:8.3f} {snr:8.1f}   {'  '.join(cells)}   [{ring:.3f}]")
