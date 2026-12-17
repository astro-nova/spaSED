"""The observed bands of one source at their native resolution.

:class:`ObservationSet` holds every band's image, 1-sigma uncertainty, mask,
PSF and filter as supplied (converted once to maggies per pixel), without
needing the model grid. :meth:`ObservationSet.prepare` then makes the
model-grid observations (:class:`ImageObservation`, PSFs resampled to the
model pixel scale) once the grid exists.

Assumptions of the current geometry and likelihood: axis-aligned cutouts
with known offsets (no rotation or distortion; a WCS may be kept as
metadata only), background-subtracted images, and independent Gaussian
pixel noise.
"""

import warnings

import numpy as np

from .image_observation import ImageObservation

__all__ = ["ObservationSet", "FLUX_UNITS"]

# per-pixel flux units and their factor to maggies (instrumental units need
# an AB zeropoint: maggies = value * 10**(-0.4 zp))
FLUX_UNITS = {"maggies": 1.0, "nanomaggies": 1e-9, "Jy": 1.0 / 3631.0,
              "mJy": 1e-3 / 3631.0, "uJy": 1e-6 / 3631.0, "nJy": 1e-9 / 3631.0,
              "counts": None, "counts/s": None}


def _psf_moments(psf, scale):
    """Centroid offset (PSF pixels) and Gaussian-equivalent FWHM along the
    principal axes (arcsec) with the major-axis angle, from second moments."""
    p = np.clip(np.asarray(psf, float), 0.0, None)
    p = p / p.sum()
    yy, xx = np.mgrid[0:p.shape[0], 0:p.shape[1]]
    cy, cx = (p * yy).sum(), (p * xx).sum()
    myy = (p * (yy - cy) ** 2).sum()
    mxx = (p * (xx - cx) ** 2).sum()
    mxy = (p * (yy - cy) * (xx - cx)).sum()
    ev, vec = np.linalg.eigh(np.array([[mxx, mxy], [mxy, myy]]))
    fwhm = 2.0 * np.sqrt(2.0 * np.log(2.0)) * np.sqrt(np.maximum(ev, 0.0)) * scale
    angle = np.degrees(np.arctan2(vec[1, 1], vec[0, 1]))
    off = (cy - 0.5 * (p.shape[0] - 1), cx - 0.5 * (p.shape[1] - 1))
    return off, {"fwhm_major": float(fwhm[1]), "fwhm_minor": float(fwhm[0]),
                 "angle_deg": float(angle),
                 "convention": "Gaussian-equivalent FWHM from the PSF's second moments"}


class ObservationSet:
    """All observed bands of one source, at their native pixel scales.

    ``bands`` is kept in order of effective wavelength (bands with equal ones in
    the order added), whatever order they are added in; every product of the
    set (``names``, :meth:`prepare`, plots, HDF5) and of the fit follows it.

    Parameters
    ----------
    sky_center : pair, optional
        The declared common sky position (e.g. RA, Dec in degrees) the band
        offsets refer to; metadata only.
    wcs : dict, optional
        WCS headers per band, kept as metadata (no reprojection is done).
    zred : float, optional
        Redshift of the source; metadata only (the fit takes its redshift
        from the model). When set, :meth:`plot_thumbnails` shows kpc/pixel.

    Examples
    --------
    >>> obs = ObservationSet()
    >>> obs.add_band(name="g", image=img, uncertainty=unc, psf=psf, filter="sdss_g0",
    ...              pixel_scale=0.2, flux_unit="nanomaggies")
    >>> obs.plot_thumbnails()
    """

    def __init__(self, sky_center=None, wcs=None, zred=None):
        if zred is not None and not (np.isfinite(zred) and zred > 0):
            raise ValueError(f"zred must be finite and positive, not {zred!r}")
        self.bands = []
        self.sky_center = sky_center
        self.zred = None if zred is None else float(zred)
        self.wcs = dict(wcs or {})
        self._prepared = {}

    # ------------------------------------------------------------------
    def add_band(self, name, image, uncertainty, psf, filter, pixel_scale, flux_unit,
                 zeropoint=None, mask=None, psf_supersampling=1.0, error_floor=None,
                 spatial_offset=(0.0, 0.0), allow_partial_overlap=False):
        """Validate and store one band (at its place in effective wavelength).

        Parameters
        ----------
        name : str
            Unique band name.
        image : (n_y, n_x) array
            Background-subtracted flux **per pixel** (negative noisy values
            are kept).
        uncertainty : (n_y, n_x) array
            1-sigma uncertainty in the same units (not a variance or weight).
        psf : 2D array
            PSF on the image's pixels, or supersampled by ``psf_supersampling``.
            Normalized here (the original is kept).
        filter : str or sedpy ``Filter``
            A sedpy filter name or a ``Filter`` built from a transmission curve.
        pixel_scale : float
            Image pixel scale in arcsec/pixel.
        flux_unit : str
            One of :data:`FLUX_UNITS` (``"counts"``, ``"counts/s"``,
            ``"maggies"``, ``"nanomaggies"``, ``"Jy"``, ``"mJy"``, ``"uJy"``,
            ``"nJy"``), all per pixel. Surface-brightness units must be
            converted to flux per pixel first.
        zeropoint : float, optional
            AB zeropoint, required for ``"counts"`` / ``"counts/s"`` (it must
            match counts vs counts/s) and refused for calibrated units.
        mask : (n_y, n_x) bool array, optional
            ``True`` = excluded. Non-finite data and non-positive
            uncertainties are excluded as well; both reasons are kept.
        psf_supersampling : float
            PSF pixel scale = ``pixel_scale / psf_supersampling``.
        error_floor : float, optional
            Fractional error floor ``sqrt(unc^2 + (floor |flux|)^2)`` applied
            once when the model-grid observations are prepared (the original
            uncertainty is kept). Not a model of correlated noise or a
            band-wide calibration error.
        spatial_offset : pair
            ``(dy, dx)`` in arcsec of the cutout centre from the declared
            common centre (zero: centred, aligned cutouts).
        allow_partial_overlap : bool
            Explicitly allow the model footprint to cover only part of the
            image (or extend beyond it).
        """
        from sedpy.observate import Filter, FilterSet
        name = str(name)
        if any(b["name"] == name for b in self.bands):
            raise ValueError(f"band {name!r} is already in the set")
        if flux_unit not in FLUX_UNITS:
            raise ValueError(f"flux_unit {flux_unit!r}: use one of {sorted(FLUX_UNITS)} "
                             "(flux per pixel; convert surface brightness first)")
        factor = FLUX_UNITS[flux_unit]
        if factor is None:
            if zeropoint is None:
                raise ValueError(f"band {name!r}: flux_unit {flux_unit!r} needs the AB "
                                 "zeropoint of these units")
            factor = 10 ** (-0.4 * float(zeropoint))
        elif zeropoint is not None:
            raise ValueError(f"band {name!r}: a zeropoint is only used for instrumental "
                             f"units (counts, counts/s), not {flux_unit!r}")
        img = np.asarray(image, dtype=float)
        unc = np.asarray(uncertainty, dtype=float)
        if img.ndim != 2 or unc.shape != img.shape:
            raise ValueError(f"band {name!r}: image and uncertainty must be 2D arrays of "
                             "the same shape")
        user_mask = (np.zeros(img.shape, bool) if mask is None
                     else np.asarray(mask, dtype=bool))
        if user_mask.shape != img.shape:
            raise ValueError(f"band {name!r}: mask shape {user_mask.shape} differs from the "
                             f"image {img.shape}")
        nonfinite = ~(np.isfinite(img) & np.isfinite(unc))
        bad_unc = np.isfinite(unc) & (unc <= 0)
        psf = np.asarray(psf, dtype=float)
        if psf.ndim != 2 or not np.all(np.isfinite(psf)) or psf.sum() <= 0:
            raise ValueError(f"band {name!r}: the PSF must be a finite 2D array with a "
                             "positive sum")
        pixel_scale = float(pixel_scale)
        psf_supersampling = float(psf_supersampling)
        if not (np.isfinite(pixel_scale) and pixel_scale > 0
                and np.isfinite(psf_supersampling) and psf_supersampling > 0):
            raise ValueError(f"band {name!r}: pixel_scale and psf_supersampling must be "
                             "finite and positive")
        off, shape = _psf_moments(psf, pixel_scale / psf_supersampling)
        notes = []
        if max(abs(off[0]), abs(off[1])) > 0.5:
            # the convolution takes the array centre as the PSF origin: an offset centroid
            # shifts this band's model image by that much against the data
            psf_px = pixel_scale / psf_supersampling
            msg = (f"PSF centroid ({off[0]:+.2f}, {off[1]:+.2f}) PSF pixels = "
                   f"({off[0] * psf_px:+.3f}\", {off[1] * psf_px:+.3f}\") from the array centre: "
                   "the model image of this band is shifted by that much (recentre the PSF "
                   "to remove it)")
            notes.append(msg)
            warnings.warn(f"band {name!r}: {msg}", UserWarning, stacklevel=2)
        if abs(psf.sum() - 1.0) > 1e-6:
            notes.append(f"PSF normalized (sum was {psf.sum():.6g})")
        if error_floor is not None and not (np.isfinite(error_floor) and error_floor >= 0):
            raise ValueError(f"band {name!r}: error_floor must be a non-negative fraction")
        if len(spatial_offset) != 2 or not np.all(np.isfinite(spatial_offset)):
            raise ValueError(f"band {name!r}: spatial_offset must be a finite (dy, dx) pair")
        filt = filter if isinstance(filter, Filter) else FilterSet([filter]).filters[0]
        # keep the bands ordered by effective wavelength (after equal ones)
        at = sum(b["filter"].wave_effective <= filt.wave_effective for b in self.bands)
        self.bands.insert(at, {
            "name": name, "flux": img * factor, "uncertainty": unc * factor,
            "flux_unit": flux_unit, "zeropoint": zeropoint, "to_maggies": float(factor),
            "mask_user": user_mask, "mask_nonfinite": nonfinite, "mask_uncertainty": bad_unc,
            "psf_original": psf.copy(), "psf": psf / psf.sum(),
            "psf_supersampling": psf_supersampling, "psf_shape": shape,
            "pixel_scale": pixel_scale, "filter": filt, "error_floor": error_floor,
            "spatial_offset": (float(spatial_offset[0]), float(spatial_offset[1])),
            "allow_partial_overlap": bool(allow_partial_overlap), "notes": notes})
        self._prepared = {}
        n_auto = int(nonfinite.sum()), int(bad_unc.sum())
        if any(n_auto):
            print(f"[observations] {name}: excluded {n_auto[0]} non-finite and {n_auto[1]} "
                  "non-positive-uncertainty pixel(s) in addition to the user mask")
        return self

    # ------------------------------------------------------------------
    @property
    def names(self):
        return [b["name"] for b in self.bands]

    def __len__(self):
        return len(self.bands)

    def __iter__(self):
        return iter(self.bands)

    def band(self, name):
        """The stored record of band ``name`` (a dict, not a copy). Edits to it
        (flux, uncertainty, masks, PSF, ...) are picked up by the next
        :meth:`prepare`, whose cache is keyed by the contents."""
        for b in self.bands:
            if b["name"] == name:
                return b
        raise KeyError(name)

    def mask(self, name):
        """Excluded pixels (``True`` = excluded) of band ``name``: user mask,
        non-finite data and non-positive uncertainty."""
        b = self.band(name)
        return b["mask_user"] | b["mask_nonfinite"] | b["mask_uncertainty"]

    def __repr__(self):
        rows = [f"ObservationSet ({len(self.bands)} bands)"]
        for b in self.bands:
            rows.append(f"  {b['name']:>12s}: {b['flux'].shape[1]}x{b['flux'].shape[0]} at "
                        f"{b['pixel_scale']:g}\"/pix, input {b['flux_unit']}, masked "
                        f"{100 * self.mask(b['name']).mean():.1f}%")
        return "\n".join(rows)

    # ------------------------------------------------------------------
    def prepare(self, pixel_grid):
        """The model-grid observations (one :class:`ImageObservation` per
        band, PSFs resampled to ``pixel_grid``'s scale), cached per grid and
        band contents (:meth:`fingerprint`), so an edited band record gives
        new observations instead of the cached ones."""
        if not self.bands:
            raise ValueError("ObservationSet: no bands")
        key = (pixel_grid.n_y, pixel_grid.n_x, float(pixel_grid.pixel_scale),
               tuple(getattr(pixel_grid, "center", (0.0, 0.0))), self.fingerprint())
        if key in self._prepared:
            return self._prepared[key]
        out = []
        for b in self.bands:
            finite = np.isfinite(b["flux"])
            unc_ok = np.isfinite(b["uncertainty"]) & (b["uncertainty"] > 0)
            o = ImageObservation(
                flux=np.where(finite, b["flux"], 0.0),
                uncertainty=np.where(unc_ok, b["uncertainty"], 1.0),
                # the stored masks plus the data as it is now (a band record may have been edited)
                mask=self.mask(b["name"]) | ~finite | ~unc_ok,
                filter_name=b["filter"], psf=b["psf"],
                pixel_scale=b["pixel_scale"], model_pixel_scale=pixel_grid.pixel_scale,
                psf_supersampling=b["psf_supersampling"], error_floor=b["error_floor"],
                name=b["name"], spatial_offset=b["spatial_offset"],
                allow_partial_overlap=b["allow_partial_overlap"])
            o.rectify()
            out.append(o)
        self._prepared = {key: out}
        return out

    def fingerprint(self):
        """Content hash of the data, uncertainties, masks, PSFs, filters and
        geometry."""
        from ..utils.fingerprint import observation_set_fingerprint
        return observation_set_fingerprint(self)

    # ------------------------------------------------------------------
    def aperture_photometry(self, name, height=None, width=None, center=(0.0, 0.0)):
        """Flux (maggies) and uncertainty (before the error floor) of band
        ``name`` over the unmasked part of a rectangle ``height x width``
        (arcsec) centred at ``center`` (relative to the common centre;
        default: the whole image), with pixel-overlap weights."""
        from ..models.image_geometry import overlap_matrix_1d
        b = self.band(name)
        ny, nx = b["flux"].shape
        s = b["pixel_scale"]
        oy, ox = b["spatial_offset"]
        h = ny * s if height is None else float(height)
        w = nx * s if width is None else float(width)
        wy = overlap_matrix_1d(ny, 1, s, h, oy, center[0])[0]
        wx = overlap_matrix_1d(nx, 1, s, w, ox, center[1])[0]
        f = wy[:, None] * wx[None, :]
        good = ~self.mask(name)
        flux = float(np.sum((f * np.where(good, b["flux"], 0.0))))
        sig = float(np.sqrt(np.sum((f * np.where(good, b["uncertainty"], 0.0)) ** 2)))
        cover = float(np.sum(f * good) / max(np.sum(f), 1e-300))
        return {"flux": flux, "sigma": sig, "unmasked_fraction": cover,
                "aperture": {"height": h, "width": w, "center": tuple(center)}}

    # ------------------------------------------------------------------
    def plot_thumbnails(self, **kwargs):
        """AB mag and S/N per pixel of every band; returns the axes (see
        :func:`spased.plotting.observations.plot_observations` for the options)."""
        from ..plotting.observations import plot_observations
        return plot_observations(self, **kwargs)

    def plot_psfs(self, filters=None):
        """Each band's PSF (log scale) with its measured second-moment FWHM."""
        from ..plotting.observations import plot_psfs
        return plot_psfs(self, filters=filters)

    def plot_sed(self, rest_frame=True, zred=None, aperture=None):
        """Observed photometry over ``aperture`` (``(height, width)`` arcsec
        about the common centre; default each band's whole unmasked image)
        with the bandpasses on top (the style of :mod:`spased.plotting.sed`);
        returns the figure. ``rest_frame`` plots
        rest-frame wavelengths at ``zred`` (default: this set's ``zred``)."""
        from ..plotting.sed import plot_observed_sed
        if not rest_frame:
            zred = None
        elif zred is None:
            if self.zred is None:
                raise ValueError('pass "zred" for a rest-frame plot (this ObservationSet '
                                 'has none), or rest_frame=False')
            zred = self.zred
            print("Using the `ObservationSet` redshift")
        h, w = (None, None) if aperture is None else aperture
        phot = [self.aperture_photometry(b["name"], h, w) for b in self.bands]
        return plot_observed_sed([b["filter"].wave_effective for b in self.bands],
                                 [p["flux"] for p in phot], [p["sigma"] for p in phot],
                                 [b["filter"] for b in self.bands], self.names,
                                 zred=zred)

    # ------------------------------------------------------------------
    def to_hdf5(self, group):
        """Write every band (native arrays, masks by reason, PSFs, filter
        curves, units and geometry) into an h5py group."""
        group.attrs["n_bands"] = len(self.bands)
        if self.sky_center is not None:
            group.attrs["sky_center"] = np.asarray(self.sky_center, float)
        if self.zred is not None:
            group.attrs["zred"] = self.zred
        for k, b in enumerate(self.bands):
            g = group.create_group(f"band_{k:02d}")
            g.attrs["name"] = b["name"]
            for key in ("flux", "uncertainty", "mask_user", "mask_nonfinite",
                        "mask_uncertainty", "psf_original", "psf"):
                g.create_dataset(key, data=b[key], compression="gzip")
            g.create_dataset("filter_wavelength", data=np.asarray(b["filter"].wavelength))
            g.create_dataset("filter_transmission", data=np.asarray(b["filter"].transmission))
            g.attrs["filter_name"] = b["filter"].name
            g.attrs["flux_unit"] = b["flux_unit"]
            g.attrs["to_maggies"] = b["to_maggies"]
            if b["zeropoint"] is not None:
                g.attrs["zeropoint"] = float(b["zeropoint"])
            g.attrs["pixel_scale"] = b["pixel_scale"]
            g.attrs["psf_supersampling"] = b["psf_supersampling"]
            if b["error_floor"] is not None:
                g.attrs["error_floor"] = float(b["error_floor"])
            g.attrs["spatial_offset"] = np.asarray(b["spatial_offset"], float)
            g.attrs["allow_partial_overlap"] = b["allow_partial_overlap"]
            g.attrs["flux_units_stored"] = "maggies per pixel"

    @classmethod
    def from_hdf5(cls, group):
        """Rebuild a set written by :meth:`to_hdf5`."""
        from sedpy.observate import Filter
        sky = group.attrs.get("sky_center")
        zred = group.attrs.get("zred")
        out = cls(sky_center=None if sky is None else tuple(sky),
                  zred=None if zred is None else float(zred))
        for k in range(int(group.attrs["n_bands"])):
            g = group[f"band_{k:02d}"]
            filt = Filter(str(g.attrs["filter_name"]),
                          data=(g["filter_wavelength"][()], g["filter_transmission"][()]))
            out.add_band(name=str(g.attrs["name"]), image=g["flux"][()],
                         uncertainty=g["uncertainty"][()], psf=g["psf_original"][()],
                         filter=filt, pixel_scale=float(g.attrs["pixel_scale"]),
                         flux_unit="maggies", mask=g["mask_user"][()],
                         psf_supersampling=float(g.attrs["psf_supersampling"]),
                         error_floor=(float(g.attrs["error_floor"])
                                      if "error_floor" in g.attrs else None),
                         spatial_offset=tuple(g.attrs["spatial_offset"]),
                         allow_partial_overlap=bool(g.attrs["allow_partial_overlap"]))
            b = out.band(str(g.attrs["name"]))
            b["flux_unit"] = str(g.attrs["flux_unit"])
            b["to_maggies"] = float(g.attrs["to_maggies"])
            b["zeropoint"] = (float(g.attrs["zeropoint"]) if "zeropoint" in g.attrs else None)
        return out
