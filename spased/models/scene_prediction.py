"""The model's prediction at one parameter state, computed once and reused.

:meth:`spased.models.Model.predict_scene` evaluates the full spectral model (never
the photometry emulator) at every model pixel and keeps three products:

* ``spectra``: each pixel's observed-frame spectrum (f_nu, maggies) per emitting
  component (``SSPStars``, ``NebularLines``, ``QSOGenAGN``, ...), and optionally
  the same without dust attenuation (``spectra_dustfree``);
* ``fine_images``: each band's flux per model pixel, the filter projection of
  those spectra (before the PSF);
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

import warnings

import numpy as np

from .image_geometry import pixel_center

__all__ = ["ScenePrediction", "summarize_seds"]

# SED keys that a component name must not shadow
_RESERVED = {"total", "spectrum", "wavelength", "zred", "sed_kind", "apply_psf", "pixel",
             "aperture", "aperture_label", "position", "n_pixels", "phot", "phot_intrinsic",
             "phot_model", "phot_obs", "phot_unc", "masked_fraction", "filters",
             "filter_names", "filter_wavelength", "band_index", "components", "component_types",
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
        ``filter_wavelength``, ``band_index``, ``sed_kind``, ``aperture``, ``phot_obs``,
        ``phot_unc`` (observed noise), ``masked_fraction``, ...), ``n_draws``
        and, for each of ``phot_model``, ``phot_intrinsic`` and ``phot``
        present in every draw: ``<key>_p16``, ``<key>_p50``, ``<key>_p84``
        (weighted percentiles, the ones the SED plots draw) and ``<key>_std``
        (weighted standard deviation), in maggies per band. The model spread
        is the posterior uncertainty of the prediction; it does not include
        the observational noise (``phot_unc``).

        With observed photometry and ``phot_model`` (aperture SEDs with the
        PSF), also the residuals in the sign convention of the SED plots:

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
           if k in _FIXED or k in ("sed_kind", "apply_psf", "pixel", "aperture",
                                   "aperture_label", "position", "n_pixels", "filters",
                                   "filter_names", "filter_wavelength", "band_index",
                                   "zred")}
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
        Band filters, names and effective wavelengths [AA], in observation order
        (the order of ``fine_images`` and ``images``).
    band_order : ndarray of int
        Observation indices sorted by effective wavelength: the band order of every
        SED (its ``band_index``).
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
        # SEDs list the bands by effective wavelength (stable for equal ones)
        self.band_order = np.argsort(self.filter_wavelength, kind="stable")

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
    def _spectra_for(self, weights):
        """Weighted sum over model pixels of every stored spectrum: the total,
        the components and (if kept) the dust-free spectra (``"total"`` and the
        keys of ``spectra_dustfree``)."""
        w = np.asarray(weights, dtype=float).ravel()
        idx = np.flatnonzero(w)

        def summed(spectra):
            return {name: w[idx] @ np.asarray(arr[idx], dtype=float)
                    for name, arr in spectra.items()}

        out = summed(self.spectra)
        total = out["total"] if "total" in out else sum(out.values())
        comps = {name: out[name] for name in self.components}
        dustfree = None if self.spectra_dustfree is None else summed(self.spectra_dustfree)
        if dustfree is not None and "total" not in dustfree:
            dustfree = {"total": sum(dustfree.values()), **dustfree}
        return total, comps, dustfree

    def _model_phot(self, weights):
        """Weighted sum over model pixels of each band's fine image, per key, bands
        by effective wavelength."""
        w = np.asarray(weights, dtype=float)
        return {key: np.einsum("byx,yx->b", img, w)[self.band_order]
                for key, img in self.fine_images.items()}

    def _base(self, weights, kind, apply_psf):
        total, comps, dustfree = self._spectra_for(weights)
        out = {"wavelength": self.wavelength, "spectrum": total, "total": total, **comps,
               "components": list(self.components),
               "component_types": dict(self.component_types),
               "zred": self.zred, "sed_kind": kind, "apply_psf": bool(apply_psf),
               "filters": [self.filters[b] for b in self.band_order],
               "filter_names": [self.filter_names[b] for b in self.band_order],
               "filter_wavelength": self.filter_wavelength[self.band_order],
               "band_index": self.band_order.copy()}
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
            (``"model_pixel"``), ``apply_psf`` (False), ``pixel``. Every
            per-band entry lists the bands by effective wavelength;
            ``band_index`` gives each one's index in the observations.
        """
        iy, ix = self._check_pixel(pixel)
        g = self.pixel_grid
        w = np.zeros((g.n_y, g.n_x))
        w[iy, ix] = 1.0
        out = self._base(w, "model_pixel", False)
        phot = self._model_phot(w)
        out.update(pixel=(iy, ix), phot=phot["total"], phot_intrinsic=phot["total"],
                   component_phot=phot, component_phot_intrinsic=phot)
        return out

    def aperture_sed(self, aperture, apply_psf=True):
        """SED of a photutils pixel aperture (any shape: circular, elliptical,
        rectangular, annulus, ...) in model-grid pixel coordinates (``(x,
        y)``, see the module docstring), e.g.
        ``CircularAperture((ix, iy), r=radius_arcsec / grid.pixel_scale)``.

        * spectra: the sum of the model pixels' spectra inside the aperture
          (exact overlap weights), per component; no PSF.
        * ``phot_intrinsic``: the same sum of the fine images (= the filter
          projection of ``spectrum``).
        * ``phot_model`` (with ``apply_psf``): the same aperture, on the sky,
          summed over each band's PSF-convolved, resampled model image on its
          observed pixels, with the observed mask; this compares with
          ``phot_obs``.
        * ``phot_obs`` / ``phot_unc``: the same aperture on the data; the
          uncertainty is ``sqrt(sum w^2 sigma^2)`` (independent pixels).

        With ``apply_psf=False`` the model photometry is the intrinsic one,
        which has a different spatial response from the data (a warning says
        so).

        Returns
        -------
        dict
            The keys of :meth:`pixel_sed` (``sed_kind`` ``"aperture"``, no
            ``pixel``) plus ``aperture``, ``aperture_label``, ``position``
            (the aperture centre, physical ``(y, x)`` arcsec), ``n_pixels``
            (model pixels touched), ``phot_obs``, ``phot_unc``,
            ``masked_fraction`` and, with the PSF, ``phot_model``; ``phot``
            and ``component_phot`` follow ``apply_psf``.
        """
        from photutils.aperture import PixelAperture
        if not isinstance(aperture, PixelAperture):
            raise TypeError("aperture must be a photutils pixel aperture in model-grid pixel "
                            f"coordinates (e.g. CircularAperture), not {type(aperture).__name__}")
        if not aperture.isscalar:
            raise ValueError("the aperture must have a single position")
        g = self.pixel_grid
        shape = (g.n_y, g.n_x)
        w_model = _aperture_weights(aperture, shape, "model grid")
        out = self._base(w_model, "aperture", apply_psf)
        intrinsic = self._model_phot(w_model)
        x, y = (float(v) for v in np.ravel(aperture.positions))
        position = (self._center[0] + (y - 0.5 * (g.n_y - 1)) * g.pixel_scale,
                    self._center[1] + (x - 0.5 * (g.n_x - 1)) * g.pixel_scale)
        out.update(aperture=aperture, position=position,
                   aperture_label=(f'{type(aperture).__name__} at '
                                   f'({position[0]:.2f}", {position[1]:.2f}")'),
                   n_pixels=int(np.count_nonzero(w_model)),
                   phot_intrinsic=intrinsic["total"], component_phot_intrinsic=intrinsic)

        on_sky = aperture.to_sky(_grid_wcs(shape, g.pixel_scale, self._center))
        phot_obs, phot_unc, masked, psf_phot = [], [], [], {k: [] for k in self.images}
        for b in self.band_order:
            obs = self.observations[b]
            offset = getattr(obs, "spatial_offset", (0.0, 0.0))
            band_shape = np.shape(obs.flux)
            band_center = (self._center[0] + offset[0], self._center[1] + offset[1])
            band_aperture = on_sky.to_pixel(_grid_wcs(band_shape, obs.pixel_scale, band_center))
            w = _aperture_weights(band_aperture, band_shape, f"{obs.filter_name} image")
            good = np.asarray(obs.mask, dtype=bool)
            w_good = np.where(good, w, 0.0)
            phot_obs.append(float(np.sum(w_good * np.where(good, obs.flux, 0.0))))
            phot_unc.append(float(np.sqrt(np.sum(
                w_good ** 2 * np.where(good, obs.uncertainty, 0.0) ** 2))))
            masked.append(1.0 - w_good.sum() / w.sum())
            for key, imgs in self.images.items():
                psf_phot[key].append(float(np.sum(w_good * imgs[b])))
        psf_phot = {k: np.asarray(v) for k, v in psf_phot.items()}
        out.update(phot_obs=np.asarray(phot_obs), phot_unc=np.asarray(phot_unc),
                   masked_fraction=np.asarray(masked))
        if apply_psf:
            out.update(phot_model=psf_phot["total"], phot=psf_phot["total"],
                       component_phot=psf_phot)
        else:
            warnings.warn("Intrinsic aperture model photometry and observed photometry have "
                          "different spatial responses without the PSF.", UserWarning,
                          stacklevel=2)
            out.update(phot=intrinsic["total"], component_phot=intrinsic)
        return out
