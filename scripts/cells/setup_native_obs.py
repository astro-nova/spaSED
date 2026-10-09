import numpy as np
import pandas as pd
from sedpy.observate import Filter
from spased.observation.image_observation import ImageObservation
from spased.models.image_geometry import resample_flux, covering_size

# AGN host only: bands resampled to the 0.1" grid go back to their native scale.
# (native scale ["], grid phase in native pixels (R0b), sigma factor sqrt(f) (M3))
NATIVE = {
    "DECAM_g": (0.2637, (0.25, 0.00), 1.21),
    "DECAM_r": (0.2637, (0.25, 0.75), 1.23),
    "DECAM_i": (0.2637, (0.25, 0.75), 1.12),
    "DECAM_z": (0.2637, (0.50, 0.75), 1.05),
    "EUCLID_Y": (0.3, (0.50, 0.75), 0.91),
    "EUCLID_J": (0.3, (0.25, 0.50), 0.74),
    "EUCLID_H": (0.3, (0.75, 0.25), 0.91),
}


def to_native(o, s_n, phase, sig_fac, psf, psf_pxscale):
    """Area-sum a resampled ImageObservation onto its native grid (as R0b did)."""
    s_f = float(o.pixel_scale)
    flux = np.asarray(o.flux, float)                 # maggies (zeropoint already applied)
    sig = np.asarray(o.uncertainty, float)
    good = np.asarray(o.mask, bool)                  # internal convention: True = good
    fl = float(o.error_floor or 0.0)
    var_raw = np.maximum(sig ** 2 - (fl * np.abs(flux)) ** 2, 0.0)   # the floor is re-applied below
    c_in = tuple(o.spatial_offset)
    c_out = (c_in[0] + phase[0] * s_n, c_in[1] + phase[1] * s_n)
    shape = tuple(covering_size(n, s_f, s_n) + 1 for n in flux.shape)
    rs = lambda im: resample_flux(im, s_f, s_n, output_shape=shape,
                                  input_center=c_in, output_center=c_out)
    area, cover = rs(np.ones_like(flux)), rs(good.astype(float))
    ok = (area > 0.05 * (s_n / s_f) ** 2) & (cover >= area - 1e-6)
    D = rs(np.where(good, flux, 0.0))
    S = np.sqrt(np.maximum(rs(np.where(good, var_raw, 0.0)), 1e-300)) * sig_fac
    return ImageObservation(
        flux=D, uncertainty=np.where(ok, S, 1.0), mask=~ok,      # mask: True = bad
        filter_name=o._filter, psf=psf, pixel_scale=s_n,
        model_pixel_scale=o.model_pixel_scale, psf_supersampling=s_n / psf_pxscale,
        error_floor=o.error_floor, name=o.name, spatial_offset=c_out,
        allow_partial_overlap=True)


def build_obs_list(filts, dset, pxscale, TAG):
    obs_list = []
    for filt in filts:
        filter_df = pd.read_csv(f'../data/filters/{filt}.dat', sep=r'\s+', names=['wave', 'flux'])
        filter_name = Filter(filt, data=filter_df.values.T)
        obs = ImageObservation(
            flux=dset[filt]['sci'],
            uncertainty=dset[filt]['unc'],
            mask=dset[filt]['mask'],
            filter_name=filter_name,
            psf=dset[filt]['psf'],
            pixel_scale=dset[filt]['pxscale'],
            model_pixel_scale=pxscale,
            zeropoint=dset[filt]['zp'],
            error_floor=0.02,
            psf_supersampling=dset[filt]['pxscale'] / dset[filt]['psf_pxscale']
        )
        key = next((k for k in NATIVE if k in filt), None)
        if TAG == "agn" and key is not None:
            obs = to_native(obs, *NATIVE[key], psf=dset[filt]['psf'],
                            psf_pxscale=dset[filt]['psf_pxscale'])
        obs_list.append(obs)
    return obs_list
