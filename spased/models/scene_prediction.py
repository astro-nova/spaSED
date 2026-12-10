"""The model's prediction at one parameter state, computed once and reused.

:meth:`spased.models.Model.predict_scene` evaluates the full spectral model (never
the photometry emulator) at every model pixel and keeps three products:

* ``spectra``: each pixel's observed-frame spectrum (f_nu, maggies) per emitting
  component (``SSPStars``, ``NebularLines``, ``QSOGenAGN``, ...), and optionally
  the same without dust attenuation (``spectra_dustfree``);
* ``fine_images``: each band's flux per model pixel, the filter projection of
  those spectra (before the PSF); lines enter as in the fit (a line with a width
  integrated against the transmission), not through their one-bin drawing in
  the spectra;
* ``images``: the fine images through each band's PSF and resampling, on the
  observed pixels (what the likelihood compares with the data).

A :class:`ScenePrediction` then gives the SED of any pixel or aperture by summing
these arrays, so changing the aperture costs no model evaluation. Every step is
the forward model run in its usual order: spectra, filters, PSF, resampling, then
the aperture sum.

Apertures are photutils pixel apertures in **model-grid pixel coordinates**
(``(x, y)``, pixel centres at integers, as photutils counts them; model pixel
``(iy, ix)`` is at ``(ix, iy)``). Each band gets the same aperture on the sky,
mapped onto its own pixels (pixel scale and ``spatial_offset``), with photutils'
exact pixel-overlap weights.
"""

import hashlib
import warnings
from collections import OrderedDict

import numpy as np

from .image_geometry import pixel_center

__all__ = ["ScenePrediction", "summarize_seds"]

# SED keys that a component name must not shadow
_RESERVED = {"total", "spectrum", "wavelength", "zred", "sed_kind", "pixel",
             "aperture", "aperture_label", "position", "n_pixels", "phot", "phot_intrinsic",
             "phot_model", "phot_obs", "phot_unc", "chi", "masked_fraction", "filters",
             "filter_names", "filter_wavelength", "components", "component_types",
             "component_phot", "component_phot_intrinsic", "dustfree"}

# common tangent point of the grids' WCS (any; RA 180 keeps away from the wrap at 0)
_CRVAL = (180.0, 0.0)


def _grid_wcs(shape, pixel_scale, center):
    """A TAN WCS of a pixel grid of ``shape`` and ``pixel_scale`` [arcsec] whose
    midpoint is at physical ``center`` ``(y, x)`` [arcsec]; all grids share the
    tangent point, so mapping an aperture between them is exact up to the
    projection's curvature over the field (negligible over arcseconds)."""
    from astropy.wcs import WCS
    n_y, n_x = shape
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.cdelt = [pixel_scale / 3600.0, pixel_scale / 3600.0]
    # FITS pixels count from 1; physical (0, 0) is at 0-based pixel (n - 1) / 2 - center / scale
    w.wcs.crpix = [0.5 * (n_x - 1) - center[1] / pixel_scale + 1.0,
                   0.5 * (n_y - 1) - center[0] / pixel_scale + 1.0]
    w.wcs.crval = list(_CRVAL)
    return w


def _aperture_weights(aperture, shape, label):
    """Exact fraction of each pixel inside ``aperture`` (photutils), warning when
    the grid cuts the aperture."""
    image = aperture.to_mask(method="exact").to_image(tuple(shape))
    w = np.zeros(shape) if image is None else np.clip(np.asarray(image, dtype=float), 0, 1)
    if not np.any(w):
        raise ValueError(f"The aperture covers no {label} pixels")
    if w.sum() < aperture.area * (1.0 - 1e-6):
        warnings.warn(f"The aperture extends beyond the {label} footprint; it is truncated "
                      "there.", UserWarning, stacklevel=4)
    return w



# Aperture geometry (overlap weights on the model grid and every band, observed
# photometry) depends only on the aperture, the grids and the data, not on the
# model state: computed once and reused by every prediction (posterior draws).
_GEOMETRY_CACHE = OrderedDict()
_GEOMETRY_CACHE_SIZE = 64        # entries; each holds a few image-sized weight arrays


def _aperture_key(aperture):
    """Hashable description of a photutils aperture's geometry (type and every
    defining parameter), or None when photutils does not list them."""
    names = getattr(type(aperture), "_params", None)
    if not names:
        return None
    parts = [type(aperture).__name__]
    for name in names:
        value = getattr(aperture, name)
        parts.append((name, str(getattr(value, "unit", "")),
                      np.asarray(getattr(value, "value", value), dtype=float).tobytes()))
    return tuple(parts)


def _observations_key(observations):
    """Digest of what an aperture's band weights and observed photometry
    depend on: each band's pixels, data, uncertainty, mask and geometry."""
    h = hashlib.sha1()
    for o in observations:
        for arr in (o.flux, o.uncertainty, o.good):
            a = np.ascontiguousarray(arr)
            h.update(f"{a.shape}{a.dtype}".encode())
            h.update(a.tobytes())
        offset = tuple(float(v) for v in getattr(o, "spatial_offset", (0.0, 0.0)))
        h.update(repr((float(o.pixel_scale), offset, o.filter_name)).encode())
    return h.hexdigest()

# per-draw model photometry summarized by summarize_seds (each when every draw has it)
_MODEL_PHOT = ("phot_model", "phot_intrinsic", "phot")
# keys that must be the same in every draw (data and aperture, not the model)
_FIXED = ("phot_obs", "phot_unc", "masked_fraction")


def summarize_seds(seds, weights=None):
    """Both photometric uncertainties of a pixel or aperture SED from posterior draws.

    ``phot_unc`` of one SED is the noise of the *observed* photometry
    (``sqrt(sum w^2 sigma^2)`` over the data pixels); it is the same in every
    draw. The *model* uncertainty is the spread of the model photometry over
    the draws, which this function adds.

    Parameters
    ----------
    seds : list of dict
        :meth:`ScenePrediction.pixel_sed` or :meth:`ScenePrediction.aperture_sed`
        of the same pixel / aperture at posterior draws.
    weights : array-like, optional
        Posterior weight of each draw (None: equal), as in the SED plots.

    Returns
    -------
    dict
        The draw-independent keys of the first SED (``filter_names``,
        ``filter_wavelength``, ``sed_kind``, ``aperture``, ``phot_obs``,
        ``phot_unc`` (observed noise), ``masked_fraction``, ...), ``n_draws``
        and, for each of ``phot_model``, ``phot_intrinsic`` and ``phot``
        present in every draw: ``<key>_p16``, ``<key>_p50``, ``<key>_p84``
        (weighted percentiles, the ones the SED plots draw) and ``<key>_std``
        (weighted standard deviation), in maggies per band. The model spread
        is the posterior uncertainty of the prediction; it does not include
        the observational noise (``phot_unc``).

        With observed photometry and ``phot_model`` (aperture SEDs), also the residuals in the sign convention of the SED plots:

        * ``phot_sigma = sqrt(phot_unc^2 + phot_model_std^2)``: both
          uncertainties, added in quadrature;
        * ``chi = (phot_obs - phot_model_p50) / phot_sigma``;
        * ``chi_obs = (phot_obs - phot_model_p50) / phot_unc``: observed noise
          only (the chi of the plots' residual panel).
    """
    from ..utils.stats import normalize_weights, weighted_quantile
    seds = list(seds)
    if not seds:
        raise ValueError("no SEDs to summarize")
    w = normalize_weights(weights, len(seds))
    first = seds[0]
    for key in _FIXED:
        if key in first and not all(
                key in s and np.array_equal(np.asarray(s[key]), np.asarray(first[key]))
                for s in seds[1:]):
            raise ValueError(f"'{key}' differs between the SEDs: they are not the same "
                             "aperture on the same observations")
    out = {k: v for k, v in first.items()
           if k in _FIXED or k in ("sed_kind", "pixel", "aperture",
                                   "aperture_label", "position", "n_pixels", "filters",
                                   "filter_names", "filter_wavelength", "zred")}
    out["n_draws"] = len(seds)
    for key in _MODEL_PHOT:
        if not all(key in s for s in seds):
            continue
        values = np.stack([np.asarray(s[key], dtype=float) for s in seds])
        p16, p50, p84 = weighted_quantile(values, [0.16, 0.5, 0.84], w, axis=0)
        mean = np.tensordot(w, values, axes=(0, 0))
        out.update({f"{key}_p16": p16, f"{key}_p50": p50, f"{key}_p84": p84,
                    f"{key}_std": np.sqrt(np.tensordot(w, (values - mean) ** 2, axes=(0, 0)))})
    if "phot_obs" in out and "phot_model_p50" in out:
        obs = np.asarray(out["phot_obs"], dtype=float)
        unc = np.asarray(out["phot_unc"], dtype=float)
        sigma = np.hypot(unc, out["phot_model_std"])
        resid = obs - out["phot_model_p50"]
        with np.errstate(divide="ignore", invalid="ignore"):
            out.update(phot_sigma=sigma, chi=np.where(sigma > 0, resid / sigma, np.nan),
                       chi_obs=np.where(unc > 0, resid / unc, np.nan))
    return out


class ScenePrediction:
    """Spectra and band images of a model at one ``theta`` (see the module docstring).

    Made by :meth:`spased.models.Model.predict_scene`; it does not follow later
    changes of the model's parameters.

    Attributes
    ----------
    theta : ndarray
        The parameter vector.
    zred : float
    wavelength : ndarray ``(n_wave,)``
        Observed-frame wavelength [AA].
    components : list of str
        Emitting components in model order (empty for a legacy emulator basis,
        or without the component breakdown: then only the total is kept).
    component_types : dict
        Component name -> class name.
    spectra : dict
        Component name (or ``"total"`` without components) ->
        ``(n_y * n_x, n_wave)`` float32 spectra, maggies, pixels in C order.
    spectra_dustfree : dict or None
        The same without dust attenuation (``include_dustfree``).
    fine_images : dict
        ``"total"`` and each component -> ``(n_band, n_y, n_x)`` maggies per model pixel.
    images : dict
        ``"total"`` and each component -> list of each band's image on its observed
        pixels (PSF and resampling applied), maggies.
    filters, filter_names, filter_wavelength :
        Band filters, names and effective wavelengths [AA], in the order of the
        observations (by effective wavelength for an ``ObservationSet``); every
        per-band array here and in the SEDs follows it.
    """

    def __init__(self, *, theta, zred, wavelength, components, component_types, spectra,
                 fine_images, images, observations, pixel_grid, spectra_dustfree=None):
        self.theta = np.asarray(theta, dtype=float)
        self.zred = float(zred)
        self.wavelength = np.asarray(wavelength, dtype=float)
        self.components = list(components)
        self.component_types = dict(component_types)
        clash = _RESERVED.intersection(self.components)
        if clash:
            raise ValueError(f"Component names {sorted(clash)} clash with SED keys; "
                             "rename those components")
        self.spectra = spectra
        self.spectra_dustfree = spectra_dustfree
        self.fine_images = fine_images
        self.images = images
        self.observations = list(observations)
        self.pixel_grid = pixel_grid
        self.filters = [o._filter for o in self.observations]
        self.filter_names = [o.filter_name for o in self.observations]
        self.filter_wavelength = np.array([f.wave_effective for f in self.filters])

    def __repr__(self):
        g = self.pixel_grid
        return (f"ScenePrediction(z={self.zred:g}, grid {g.n_y}x{g.n_x}, "
                f"{len(self.filters)} bands, {self.wavelength.size} wavelengths, "
                f"components={self.components or ['total']}"
                + (", dust-free spectra" if self.spectra_dustfree is not None else "") + ")")

    # ------------------------------------------------------------------ geometry
    @property
    def _center(self):
        return tuple(getattr(self.pixel_grid, "center", (0.0, 0.0)))

    def _check_pixel(self, pixel):
        g = self.pixel_grid
        iy, ix = (int(i) for i in pixel)
        if not (0 <= iy < g.n_y and 0 <= ix < g.n_x):
            raise IndexError(f"pixel {pixel} outside the {g.shape} model grid")
        return iy, ix

    def pixel_position(self, pixel):
        """Physical ``(y, x)`` centre [arcsec] of model pixel ``(iy, ix)``."""
        g = self.pixel_grid
        iy, ix = self._check_pixel(pixel)
        return (pixel_center(iy, g.n_y, g.pixel_scale, self._center[0]),
                pixel_center(ix, g.n_x, g.pixel_scale, self._center[1]))

    # ------------------------------------------------------------------ SEDs
    def _spectra_for(self, weights=None, pixel=None):
        """Weighted sum over model pixels of every stored spectrum (or one
        ``pixel``'s row): the total, the components and (if kept) the dust-free
        spectra (``"total"`` and the keys of ``spectra_dustfree``)."""
        if pixel is not None:
            k = pixel[0] * self.pixel_grid.n_x + pixel[1]

            def summed(spectra):
                return {name: np.asarray(arr[k], dtype=float) for name, arr in spectra.items()}
        else:
            # float32 BLAS on the stored float32 spectra (no float64 copy of the
            # (n_pix, n_wave) arrays): positive terms, so the float32 sum is
            # accurate to ~1e-6, below the spectra's own rounding over the sum
            w = np.asarray(weights, dtype=np.float32).ravel()
            idx = np.flatnonzero(w)
            dense = 2 * idx.size > w.size          # most pixels: skip the gather

            def summed(spectra):
                return {name: np.asarray((w @ arr) if dense else (w[idx] @ arr[idx]),
                                         dtype=float)
                        for name, arr in spectra.items()}

        out = summed(self.spectra)
        total = out["total"] if "total" in out else sum(out.values())
        comps = {name: out[name] for name in self.components}
        dustfree = None if self.spectra_dustfree is None else summed(self.spectra_dustfree)
        if dustfree is not None and "total" not in dustfree:
            dustfree = {"total": sum(dustfree.values()), **dustfree}
        return total, comps, dustfree

    def _model_phot(self, weights=None, pixel=None):
        """Weighted sum over model pixels of each band's fine image (or one
        ``pixel``'s values), per key."""
        if pixel is not None:
            iy, ix = pixel
            return {key: np.asarray(img[:, iy, ix], dtype=float)
                    for key, img in self.fine_images.items()}
        w = np.asarray(weights, dtype=float)
        return {key: np.einsum("byx,yx->b", img, w) for key, img in self.fine_images.items()}

    def _base(self, weights, kind, pixel=None):
        total, comps, dustfree = self._spectra_for(weights, pixel)
        out = {"wavelength": self.wavelength, "spectrum": total, "total": total, **comps,
               "components": list(self.components),
               "component_types": dict(self.component_types),
               "zred": self.zred, "sed_kind": kind,
               "filters": self.filters, "filter_names": self.filter_names,
               "filter_wavelength": self.filter_wavelength}
        if dustfree is not None:
            out["dustfree"] = dustfree
        return out

    def pixel_sed(self, pixel):
        """SED of one model pixel ``(iy, ix)``: its spectrum per component and
        its band fluxes before the PSF (``phot``, the fine images at that
        pixel). There is no observed counterpart: observed pixels contain
        PSF-spread light from their neighbours.

        Returns
        -------
        dict
            ``wavelength`` [AA], ``spectrum`` = ``total`` and one spectrum per
            name in ``components`` (maggies); with dust-free spectra,
            ``dustfree`` (``"total"`` and each component -> spectrum without
            dust attenuation; dust emission, if modelled, unchanged in the total);
            ``phot`` = ``phot_intrinsic`` and ``component_phot`` =
            ``component_phot_intrinsic`` (per key, maggies); ``filters``,
            ``filter_names``, ``filter_wavelength``, ``zred``, ``sed_kind``
            (``"model_pixel"``), ``pixel``.
        """
        iy, ix = self._check_pixel(pixel)
        out = self._base(None, "model_pixel", pixel=(iy, ix))
        phot = self._model_phot(pixel=(iy, ix))
        out.update(pixel=(iy, ix), phot=phot["total"], phot_intrinsic=phot["total"],
                   component_phot=phot, component_phot_intrinsic=phot)
        return out

    def _aperture_geometry(self, aperture):
        """The aperture's model-grid weights, centre and, per band, the weights
        on its observed pixels (masked pixels zeroed) with the observed
        photometry; cached across predictions on the same grid and data
        (warnings are re-issued on every call)."""
        g = self.pixel_grid
        shape = (g.n_y, g.n_x)
        ap_key = _aperture_key(aperture)
        key = (None if ap_key is None else
               (ap_key, shape, float(g.pixel_scale), self._center,
                _observations_key(self.observations)))
        geo = _GEOMETRY_CACHE.get(key) if key is not None else None
        if geo is not None:
            _GEOMETRY_CACHE.move_to_end(key)
        else:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                w_model = _aperture_weights(aperture, shape, "model grid")
                x, y = (float(v) for v in np.ravel(aperture.positions))
                position = (self._center[0] + (y - 0.5 * (g.n_y - 1)) * g.pixel_scale,
                            self._center[1] + (x - 0.5 * (g.n_x - 1)) * g.pixel_scale)
                on_sky = aperture.to_sky(_grid_wcs(shape, g.pixel_scale, self._center))
                w_goods, phot_obs, phot_unc, masked = [], [], [], []
                for obs in self.observations:
                    offset = getattr(obs, "spatial_offset", (0.0, 0.0))
                    band_shape = np.shape(obs.flux)
                    band_center = (self._center[0] + offset[0], self._center[1] + offset[1])
                    band_aperture = on_sky.to_pixel(
                        _grid_wcs(band_shape, obs.pixel_scale, band_center))
                    w = _aperture_weights(band_aperture, band_shape,
                                          f"{obs.filter_name} image")
                    good = np.asarray(obs.good, dtype=bool)
                    w_good = np.where(good, w, 0.0)
                    w_good.flags.writeable = False
                    w_goods.append(w_good)
                    phot_obs.append(float(np.sum(w_good * np.where(good, obs.flux, 0.0))))
                    phot_unc.append(float(np.sqrt(np.sum(
                        w_good ** 2 * np.where(good, obs.uncertainty, 0.0) ** 2))))
                    masked.append(1.0 - w_good.sum() / w.sum())
            w_model.flags.writeable = False
            geo = {"w_model": w_model, "position": position,
                   "n_pixels": int(np.count_nonzero(w_model)), "w_good": w_goods,
                   "phot_obs": np.asarray(phot_obs), "phot_unc": np.asarray(phot_unc),
                   "masked_fraction": np.asarray(masked),
                   "warnings": [(str(c.message), c.category) for c in caught]}
            if key is not None:
                _GEOMETRY_CACHE[key] = geo
                while len(_GEOMETRY_CACHE) > _GEOMETRY_CACHE_SIZE:
                    _GEOMETRY_CACHE.popitem(last=False)
        for message, category in geo["warnings"]:
            warnings.warn(message, category, stacklevel=3)
        return geo

    def aperture_sed(self, aperture):
        """SED of a photutils pixel aperture (any shape: circular, elliptical,
        rectangular, annulus, ...) in model-grid pixel coordinates (``(x,
        y)``, see the module docstring), e.g.
        ``CircularAperture((ix, iy), r=radius_arcsec / grid.pixel_scale)``.

        * spectra: the sum of the model pixels' spectra inside the aperture
          (exact overlap weights), per component; no PSF.
        * ``phot_intrinsic``: the same sum of the fine images (= the filter
          projection of ``spectrum``).
        * ``phot_model`` (= ``phot``): the same aperture, on the sky,
          summed over each band's PSF-convolved, resampled model image on its
          observed pixels, with the observed mask; this compares with
          ``phot_obs``.
        * ``phot_obs`` / ``phot_unc``: the same aperture on the data; the
          uncertainty is ``sqrt(sum w^2 sigma^2)`` (independent pixels).
        * ``chi``: ``(phot_obs - phot_model) / phot_unc``,
          the residual of this one model state in observed-noise units (NaN
          where ``phot_unc`` is 0). With posterior draws,
          :func:`summarize_seds` adds the model spread.

        Returns
        -------
        dict
            The keys of :meth:`pixel_sed` (``sed_kind`` ``"aperture"``, no
            ``pixel``) plus ``aperture``, ``aperture_label``, ``position``
            (the aperture centre, physical ``(y, x)`` arcsec), ``n_pixels``
            (model pixels touched), ``phot_obs``, ``phot_unc``,
            ``masked_fraction``, ``phot_model`` = ``phot``, ``chi``, and
            ``component_phot`` (PSF-matched, per key).
        """
        from photutils.aperture import PixelAperture
        if not isinstance(aperture, PixelAperture):
            raise TypeError("aperture must be a photutils pixel aperture in model-grid pixel "
                            f"coordinates (e.g. CircularAperture), not {type(aperture).__name__}")
        if not aperture.isscalar:
            raise ValueError("the aperture must have a single position")
        geo = self._aperture_geometry(aperture)
        w_model = geo["w_model"]
        out = self._base(w_model, "aperture")
        intrinsic = self._model_phot(w_model)
        position = geo["position"]
        out.update(aperture=aperture, position=position,
                   aperture_label=(f'{type(aperture).__name__} at '
                                   f'({position[0]:.2f}", {position[1]:.2f}")'),
                   n_pixels=geo["n_pixels"],
                   phot_intrinsic=intrinsic["total"], component_phot_intrinsic=intrinsic)
        psf_phot = {key: np.array([float(np.sum(w_good * imgs[b]))
                                   for b, w_good in enumerate(geo["w_good"])])
                    for key, imgs in self.images.items()}
        out.update(phot_obs=geo["phot_obs"].copy(), phot_unc=geo["phot_unc"].copy(),
                   masked_fraction=geo["masked_fraction"].copy())
        unc = out["phot_unc"]
        with np.errstate(divide="ignore", invalid="ignore"):
            chi = np.where(unc > 0, (out["phot_obs"] - psf_phot["total"]) / unc, np.nan)
        out.update(phot_model=psf_phot["total"], phot=psf_phot["total"],
                   component_phot=psf_phot, chi=chi)
        return out
