import numpy as np
from sedpy.observate import Filter, FilterSet
from ..likelihood.image_noise import IndependentGaussian
from ..models.image_geometry import resample_psf


__all__ = ["ImageObservation"]


class ImageObservation:
    """A 2D image observation for a single photometric filter.

    Each ImageObservation represents one band of imaging data on the model's
    pixel scale (its PSF resampled to the model grid). Build them from an
    :class:`~spased.observation.ObservationSet`, which keeps the native
    inputs and prepares these once the model grid is known.

    The 2D arrays for flux, uncertainty, and mask are stored as-is. The
    scene likelihood reads them through the observation's noise model,
    :class:`~spased.likelihood.IndependentGaussian`.

    Parameters
    ----------
    flux : ndarray of shape ``(n_y, n_x)``
        Observed image in units of maggies.

    uncertainty : ndarray of shape ``(n_y, n_x)``
        Per-pixel uncertainty in maggies.

    mask : ndarray of shape ``(n_y, n_x)``
        Boolean mask, ``True`` = excluded pixel, stored as given
        (``obs.mask``); :attr:`good` is its complement.

    filter_name : str or ``sedpy.observate.Filter``
        Either a sedpy filter name string (e.g. ``'wfc3_ir_f160w'``) or a
        ``sedpy.observate.Filter`` object built from a custom transmission
        curve.

    psf : ndarray of shape ``(k_y, k_x)``
        PSF kernel for this filter, sampled on the observation pixel grid
        (or optionally supersampled by ``psf_supersampling``). Will be
        automatically rescaled to the model pixel grid. Must be normalized
        to sum to 1 (or will be auto-normalized).

    pixel_scale : float
        Pixel scale of the observation in arcseconds per pixel.

    model_pixel_scale : float
        Pixel scale of the model grid in arcseconds per pixel.

    psf_supersampling : float, optional
        Factor by which the PSF is supersampled relative to the observation
        grid. For example, psf_supersampling=2 means each PSF pixel is
        0.5x the size of an observation pixel. Default is 1 (PSF is on
        the same scale as the observation).

    zeropoint : float, optional
        AB magnitude zeropoint. If provided, flux and uncertainty are
        assumed to be in counts and will be converted to maggies via
        ``flux_maggies = flux_counts * 10^(-0.4 * zeropoint)``.
        If None (default), flux must already be in maggies.

    error_floor : float, optional
        Fractional systematic error floor. If provided, the per-pixel
        uncertainty becomes ``sqrt(unc^2 + (error_floor * |flux|)^2)``
        (applied after any zeropoint conversion). Recommended ~0.01-0.02
        to encode the spectral model's own systematic accuracy (stellar
        libraries, isochrones, emission-line and dust templates are not
        better than a few per cent), so that pixels with SNR >> 100 are not
        fit below it (overconfident posteriors shaped by template
        artifacts). Capping SNR at ~1/error_floor also keeps
        float32 sampling inside its precision budget. Default None
        (no floor).

    noise : IndependentGaussian, optional
        Noise model of the image (the default, and the only one the scene
        likelihood supports: independent Gaussian noise with the given
        uncertainties). A plain ``NoiseModel`` without kernels or outliers
        is still accepted and means the same.

    name : str, optional
        A name for this observation.

    spatial_offset : pair of float, optional
        ``(y, x)`` offset of the observation footprint centre from the model
        grid centre, in the same angular units as ``pixel_scale``.  The
        default is aligned, concentric grids.

    allow_partial_overlap : bool, optional
        Permit the observation and model footprints to cover one another only
        partially.  This is useful for deliberate model halos or cropped
        observations.  Geometry preparation should otherwise reject partial
        coverage so flux cannot silently disappear at a boundary.
    """

    _kind = "image"

    def __init__(self, flux, uncertainty, mask, filter_name,
                 psf, pixel_scale, model_pixel_scale, psf_supersampling=1.0,
                 zeropoint=None, error_floor=None, noise=None, name=None,
                 spatial_offset=(0.0, 0.0), allow_partial_overlap=False):

        flux = np.asarray(flux, dtype=float)
        uncertainty = np.asarray(uncertainty, dtype=float)

        if zeropoint is not None:
            counts_to_maggies = 10 ** (-0.4 * zeropoint)
            flux = flux * counts_to_maggies
            uncertainty = uncertainty * counts_to_maggies

        self.error_floor = error_floor
        # the uncertainty before the error floor, kept so that the floor is
        # applied once (e.g. integrated photometry propagates this one and
        # applies its own floor to the sums)
        self.uncertainty_input = uncertainty.copy()
        if error_floor is not None and error_floor > 0:
            uncertainty = np.hypot(uncertainty, error_floor * np.abs(flux))

        self.flux = flux
        self.uncertainty = uncertainty
        self.mask = np.asarray(mask, dtype=bool).copy()
        self._mask_excluded = True   # the mask convention, for __setstate__
        if isinstance(filter_name, Filter):
            self._filter = filter_name
            self.filter_name = filter_name.name
        else:
            self._filter = FilterSet([filter_name]).filters[0]
            self.filter_name = filter_name
        self.pixel_scale = float(pixel_scale)
        self.model_pixel_scale = float(model_pixel_scale)
        self.psf_supersampling = float(psf_supersampling)
        if (not np.isfinite(self.pixel_scale) or self.pixel_scale <= 0
                or not np.isfinite(self.model_pixel_scale)
                or self.model_pixel_scale <= 0
                or not np.isfinite(self.psf_supersampling)
                or self.psf_supersampling <= 0):
            raise ValueError(
                "pixel scales and psf_supersampling must be finite and positive")
        self.noise = noise if noise is not None else IndependentGaussian()
        self.name = name or f"image-{filter_name}"
        if len(spatial_offset) != 2 or not np.all(np.isfinite(spatial_offset)):
            raise ValueError("spatial_offset must be a finite (y, x) pair")
        self.spatial_offset = (float(spatial_offset[0]),
                               float(spatial_offset[1]))
        self.allow_partial_overlap = bool(allow_partial_overlap)

        # Rescale PSF from observation grid to model grid
        psf = np.asarray(psf, dtype=float)
        psf_pixel_scale = pixel_scale / psf_supersampling
        self.psf = resample_psf(psf, psf_pixel_scale, model_pixel_scale)
        # Both image and PSF grids use their footprint midpoint as origin.
        # This is explicit metadata for physical overlap/reprojection code.
        self.grid_center = self.spatial_offset
        self.psf_center = (0.0, 0.0)

    def input_uncertainty(self):
        """The 1-sigma uncertainty before the fractional error floor."""
        u0 = getattr(self, "uncertainty_input", None)
        if u0 is not None:
            return np.asarray(u0, dtype=float)
        floor = getattr(self, "error_floor", None)
        unc = np.asarray(self.uncertainty, dtype=float)
        if floor:
            # uncertainty = hypot(u0, floor |flux|) exactly
            return np.sqrt(np.maximum(unc ** 2 - (floor * np.abs(self.flux)) ** 2, 0.0))
        return unc

    def __repr__(self):
        return (f"ImageObservation({self.name}, "
                f"{self.flux.shape[1]}x{self.flux.shape[0]}, "
                f"scale={self.pixel_scale}\"/pix)")

    def __str__(self):
        return f"image ({self.name})"

    def __setstate__(self, state):
        # Observations pickled before 2026-12-09 stored the mask inverted
        # (True = good); convert them on load.
        if "_mask_excluded" not in state:
            state["mask"] = ~np.asarray(state["mask"], dtype=bool)
        self.__dict__.update(state)
        self._mask_excluded = True

    @property
    def good(self):
        """Pixels used by the likelihood (``~mask``)."""
        return ~self.mask

    @property
    def kind(self):
        return self._kind

    @property
    def ndata(self):
        """Total number of pixels."""
        return self.flux.size

    @property
    def ndof(self):
        """Number of unmasked pixels."""
        return int(self.good.sum())

    @property
    def wavelength(self):
        """Effective wavelength of the filter, for noise model compatibility."""
        return np.array([self._filter.wave_effective])

    @property
    def filternames(self):
        return [self.filter_name]

    def rectify(self):
        """Validate data and auto-mask non-finite or negative-uncertainty pixels."""
        assert self.flux.ndim == 2, "flux must be 2D"
        assert self.uncertainty.ndim == 2, "uncertainty must be 2D"
        assert self.mask.ndim == 2, "mask must be 2D"
        assert self.flux.shape == self.uncertainty.shape == self.mask.shape, \
            "flux, uncertainty, and mask must have the same shape"

        # Auto-mask bad pixels
        good = (np.isfinite(self.flux)
                & np.isfinite(self.uncertainty)
                & (self.uncertainty > 0))
        self.mask = self.mask | ~good

        # Validate PSF
        assert self.psf.ndim == 2, "PSF must be 2D"
        psf_sum = self.psf.sum()
        assert abs(psf_sum - 1.0) < 0.01, f"PSF must be normalized to sum ~1, got {psf_sum}"
