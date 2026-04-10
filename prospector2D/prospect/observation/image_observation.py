import numpy as np
from sedpy.observate import FilterSet

from ..likelihood.noise_model import NoiseModel


__all__ = ["ImageObservation"]


class ImageObservation:
    """A 2D image observation for a single photometric filter.

    Each ImageObservation represents one band of imaging data. Multiple
    ImageObservation instances (one per filter) are passed to SceneModel
    for spatially-resolved fitting.

    The 2D arrays for flux, uncertainty, and mask are stored as-is. When
    the likelihood code accesses ``obs.flux[obs.mask]``, numpy's advanced
    boolean indexing automatically flattens the result to 1D, making this
    class compatible with the existing ``NoiseModel.lnlike`` without
    modification.

    Parameters
    ----------
    flux : ndarray of shape ``(n_y, n_x)``
        Observed image in units of maggies.

    uncertainty : ndarray of shape ``(n_y, n_x)``
        Per-pixel uncertainty in maggies.

    mask : ndarray of shape ``(n_y, n_x)``
        Boolean mask. ``True`` = use pixel, ``False`` = mask pixel.

    filter_name : str
        Name of the photometric filter (sedpy filter name).

    psf : ndarray of shape ``(k_y, k_x)``
        PSF kernel for this filter, sampled on the **model** pixel grid
        (not the observation pixel grid). Must be normalized to sum to 1.

    pixel_scale : float
        Pixel scale of this observation in arcseconds per pixel.

    noise : NoiseModel, optional
        Noise model instance for likelihood evaluation.

    name : str, optional
        A name for this observation.
    """

    _kind = "image"

    def __init__(self, flux, uncertainty, mask, filter_name,
                 psf, pixel_scale, noise=None, name=None):

        self.flux = np.asarray(flux, dtype=float)
        self.uncertainty = np.asarray(uncertainty, dtype=float)
        self.mask = np.asarray(mask, dtype=bool)
        self.filter_name = filter_name
        self.filterset = FilterSet([filter_name])
        self.psf = np.asarray(psf, dtype=float)
        self.pixel_scale = float(pixel_scale)
        self.noise = noise if noise is not None else NoiseModel()
        self.name = name or f"image-{filter_name}"

    def __repr__(self):
        return (f"ImageObservation({self.name}, "
                f"{self.flux.shape[1]}x{self.flux.shape[0]}, "
                f"scale={self.pixel_scale}\"/pix)")

    def __str__(self):
        return f"image ({self.name})"

    def __getitem__(self, item):
        """Dict-like interface for backwards compatibility."""
        return getattr(self, item)

    def get(self, item, default=None):
        try:
            return self[item]
        except AttributeError:
            return default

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
        return int(self.mask.sum())

    @property
    def wavelength(self):
        """Effective wavelength of the filter, for noise model compatibility."""
        return np.array([self.filterset.filters[0].wave_effective])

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
        self.mask = self.mask & good

        # Validate PSF
        assert self.psf.ndim == 2, "PSF must be 2D"
        psf_sum = self.psf.sum()
        if abs(psf_sum - 1.0) > 0.01:
            self.psf = self.psf / psf_sum
