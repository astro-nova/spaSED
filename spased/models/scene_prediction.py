"""The model's prediction at one parameter state, computed once and reused.

:meth:`spased.models.Model.predict_scene` evaluates the full spectral model (never
the photometry emulator) at every model pixel and keeps three products:

* ``spectra``: each pixel's observed-frame spectrum (f_nu, maggies) per emitting
  component (``SSPStars``, ``NebularLines``, ``QSOGenAGN``, ...);
* ``fine_images``: each band's flux per model pixel, the filter projection of
  those spectra (before the PSF);
* ``images``: the fine images through each band's PSF and resampling, on the
  observed pixels (what the likelihood compares with the data).

A :class:`ScenePrediction` then gives the SED of any pixel or aperture by summing
these arrays, so changing the aperture costs no model evaluation. Every step is
the forward model run in its usual order: spectra, filters, PSF, resampling, then
the aperture sum.
"""

import warnings

import numpy as np

from .image_geometry import circular_aperture_weights, pixel_center

__all__ = ["ScenePrediction"]

# SED keys that a component name must not shadow
_RESERVED = {"total", "spectrum", "wavelength", "zred", "sed_kind", "apply_psf", "pixel",
             "position", "radius", "n_pixels", "phot", "phot_intrinsic", "phot_model",
             "phot_obs", "phot_unc", "masked_fraction", "filters", "filter_names",
             "filter_wavelength", "components", "component_types", "component_phot",
             "component_phot_intrinsic"}


def _aperture_weights(shape, scale, grid_center, position, radius, label):
    """Circular-aperture pixel weights, warning if the grid truncates it."""
    half = (0.5 * shape[0] * scale, 0.5 * shape[1] * scale)
    if any(abs(p - c) + radius > h + 1e-9 * scale
           for p, c, h in zip(position, grid_center, half)):
        warnings.warn(f"Aperture extends beyond the {label} footprint; it is truncated there.",
                      UserWarning, stacklevel=4)
    w = circular_aperture_weights(shape, scale, grid_center, position, radius)
    if not np.any(w):
        raise ValueError(f"Aperture covers no {label} pixels")
    return w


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
        which predicts only the total).
    component_types : dict
        Component name -> class name.
    spectra : dict
        Component name (or ``"total"`` for a legacy basis) ->
        ``(n_y * n_x, n_wave)`` float32 spectra, maggies, pixels in C order.
    fine_images : dict
        ``"total"`` and each component -> ``(n_band, n_y, n_x)`` maggies per model pixel.
    images : dict
        ``"total"`` and each component -> list of each band's image on its observed
        pixels (PSF and resampling applied), maggies.
    filters, filter_names, filter_wavelength :
        Band filters, names and effective wavelengths [AA].
    """

    def __init__(self, *, theta, zred, wavelength, components, component_types, spectra,
                 fine_images, images, observations, pixel_grid):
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
                f"components={self.components or ['total']})")

    # ------------------------------------------------------------------ geometry
    @property
    def _center(self):
        return getattr(self.pixel_grid, "center", (0.0, 0.0))

    def pixel_position(self, pixel):
        """Physical ``(y, x)`` centre [arcsec] of model pixel ``(iy, ix)``."""
        g = self.pixel_grid
        iy, ix = self._check_pixel(pixel)
        return (pixel_center(iy, g.n_y, g.pixel_scale, self._center[0]),
                pixel_center(ix, g.n_x, g.pixel_scale, self._center[1]))

    def _check_pixel(self, pixel):
        g = self.pixel_grid
        iy, ix = (int(i) for i in pixel)
        if not (0 <= iy < g.n_y and 0 <= ix < g.n_x):
            raise IndexError(f"pixel {pixel} outside the {g.shape} model grid")
        return iy, ix

    # ------------------------------------------------------------------ SEDs
    def _spectra_for(self, weights):
        """Weighted sum over model pixels of every component's spectrum."""
        w = np.asarray(weights, dtype=float).ravel()
        idx = np.flatnonzero(w)
        out = {name: w[idx] @ np.asarray(arr[idx], dtype=float)
               for name, arr in self.spectra.items()}
        total = out["total"] if "total" in out else sum(out.values())
        return total, {name: out[name] for name in self.components}

    def _model_phot(self, weights):
        """Weighted sum over model pixels of each band's fine image, per key."""
        w = np.asarray(weights, dtype=float)
        return {key: np.einsum("byx,yx->b", img, w) for key, img in self.fine_images.items()}

    def _base(self, total, comps, kind, apply_psf):
        out = {"wavelength": self.wavelength, "spectrum": total, "total": total, **comps,
               "components": list(self.components),
               "component_types": dict(self.component_types),
               "zred": self.zred, "sed_kind": kind, "apply_psf": bool(apply_psf),
               "filters": self.filters, "filter_names": self.filter_names,
               "filter_wavelength": self.filter_wavelength}
        return out

    def pixel_sed(self, pixel):
        """SED of one model pixel: its spectrum per component and its band fluxes
        before the PSF (``phot``, the fine images at that pixel). There is no
        observed counterpart: observed pixels contain PSF-spread light from
        their neighbours.

        Returns
        -------
        dict
            ``wavelength`` [AA], ``spectrum`` = ``total`` and one spectrum per
            name in ``components`` (maggies); ``phot`` = ``phot_intrinsic`` and
            ``component_phot`` = ``component_phot_intrinsic`` (per key, maggies);
            ``filters``, ``filter_names``, ``filter_wavelength``, ``zred``,
            ``sed_kind`` (``"model_pixel"``), ``apply_psf`` (False), ``pixel``.
        """
        iy, ix = self._check_pixel(pixel)
        g = self.pixel_grid
        w = np.zeros((g.n_y, g.n_x))
        w[iy, ix] = 1.0
        total, comps = self._spectra_for(w)
        out = self._base(total, comps, "model_pixel", False)
        phot = self._model_phot(w)
        out.update(pixel=(iy, ix), phot=phot["total"], phot_intrinsic=phot["total"],
                   component_phot=phot, component_phot_intrinsic=phot)
        return out

    def aperture_sed(self, pixel=None, radius=None, position=None, apply_psf=True):
        """SED of a circular aperture of ``radius`` [arcsec] centred on model
        pixel ``pixel`` or at ``position`` (``(y, x)`` arcsec, the grid's
        coordinates).

        * spectra: the sum of the model pixels' spectra inside the circle
          (exact area weights), per component; no PSF.
        * ``phot_intrinsic``: the same sum of the fine images (= the filter
          projection of ``spectrum``).
        * ``phot_model`` (with ``apply_psf``): the aperture sum of each band's
          PSF-convolved, resampled model image on its observed pixels, with the
          observed mask; this is what compares with ``phot_obs``.
        * ``phot_obs`` / ``phot_unc``: the same aperture on the data; the
          uncertainty is ``sqrt(sum w^2 sigma^2)`` (independent pixels).

        With ``apply_psf=False`` the model photometry is the intrinsic one,
        which has a different spatial response from the data (a warning says
        so).

        Returns
        -------
        dict
            The keys of :meth:`pixel_sed` (``sed_kind`` ``"aperture"``,
            ``pixel`` None when ``position`` is given), plus ``position``,
            ``radius``, ``n_pixels`` (model pixels in the circle),
            ``phot_obs``, ``phot_unc``, ``masked_fraction`` and, with the PSF,
            ``phot_model``; ``phot`` and ``component_phot`` follow
            ``apply_psf``.
        """
        if radius is None or not np.isfinite(radius) or radius <= 0:
            raise ValueError("radius must be a finite positive number (arcsec)")
        if (pixel is None) == (position is None):
            raise ValueError("give either pixel= or position=")
        if position is None:
            position = self.pixel_position(pixel)
            pixel = self._check_pixel(pixel)
        position = tuple(float(p) for p in position)
        g = self.pixel_grid
        w_model = _aperture_weights((g.n_y, g.n_x), g.pixel_scale, self._center, position,
                                    radius, "model grid")
        total, comps = self._spectra_for(w_model)
        out = self._base(total, comps, "aperture", apply_psf)
        intrinsic = self._model_phot(w_model)
        out.update(pixel=pixel, position=position, radius=float(radius),
                   n_pixels=int(np.count_nonzero(w_model)),
                   phot_intrinsic=intrinsic["total"], component_phot_intrinsic=intrinsic)

        phot_obs, phot_unc, masked, psf_phot = [], [], [], {k: [] for k in self.images}
        for b, obs in enumerate(self.observations):
            offset = getattr(obs, "spatial_offset", (0.0, 0.0))
            w = _aperture_weights(np.shape(obs.flux), obs.pixel_scale,
                                  (self._center[0] + offset[0], self._center[1] + offset[1]),
                                  position, radius, f"{obs.filter_name} image")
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
