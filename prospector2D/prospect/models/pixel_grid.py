import numpy as np

from .image_geometry import covering_size


__all__ = ["PixelGrid"]


class PixelGrid:
    """Defines the model pixel grid for spatially-resolved SED fitting.

    The model pixel grid should be finer than all observation pixel scales,
    ideally half the FWHM of the finest PSF (Nyquist sampling). All
    observation grids are mapped to it using physical pixel-area overlaps, so
    their pixel scales need not be integer multiples of the model scale.

    Parameters
    ----------
    n_x : int
        Number of pixels along the x-axis.

    n_y : int
        Number of pixels along the y-axis.

    pixel_scale : float
        Pixel scale in arcseconds per pixel.

    center : pair of float, optional
        Physical ``(y, x)`` coordinate of the grid midpoint. Default ``(0, 0)``.
    """

    def __init__(self, n_x, n_y, pixel_scale, center=(0.0, 0.0)):
        self.n_x = int(n_x)
        self.n_y = int(n_y)
        self.n_pix = self.n_x * self.n_y
        self.pixel_scale = float(pixel_scale)
        if self.n_x < 1 or self.n_y < 1 or self.pixel_scale <= 0:
            raise ValueError("grid dimensions and pixel_scale must be positive")
        if len(center) != 2 or not np.all(np.isfinite(center)):
            raise ValueError("center must be a finite (y, x) pair")
        self.center = (float(center[0]), float(center[1]))

    @property
    def shape(self):
        return (self.n_y, self.n_x)

    @property
    def extent(self):
        """Physical ``(height, width)`` of the model footprint."""
        return (self.n_y * self.pixel_scale, self.n_x * self.pixel_scale)

    def __repr__(self):
        return (f"PixelGrid({self.n_x}x{self.n_y}, "
                f"scale={self.pixel_scale}\"/pix, "
                f"n_pix={self.n_pix})")

    def rebin_factor(self, obs_pixel_scale):
        """Compute the integer binning ratio from model grid to observation.

        Parameters
        ----------
        obs_pixel_scale : float
            Pixel scale of the observation in arcseconds per pixel.

        Returns
        -------
        factor : int
            Integer ratio ``obs_pixel_scale / self.pixel_scale``.

        Raises
        ------
        ValueError
            If the ratio is not close to an integer.
        """
        ratio = obs_pixel_scale / self.pixel_scale
        int_ratio = int(round(ratio))
        if int_ratio < 1:
            raise ValueError(
                f"Observation pixel scale ({obs_pixel_scale}\") is finer than "
                f"model grid ({self.pixel_scale}\"). Model grid must be the "
                f"finest scale.")
        if not np.isclose(ratio, int_ratio, rtol=1e-10, atol=1e-12):
            raise ValueError(
                f"Pixel-scale ratio {ratio:.8g} is not an integer; use the "
                "physical overlap operator for non-integer resampling.")
        return int_ratio

    def rebinned_shape(self, obs_pixel_scale):
        """Shape of the model image after binning to observation resolution.

        Parameters
        ----------
        obs_pixel_scale : float
            Pixel scale of the observation in arcseconds per pixel.

        Returns
        -------
        shape : tuple of (int, int)
            The (n_y, n_x) shape after rebinning.
        """
        return (covering_size(self.n_y, self.pixel_scale, obs_pixel_scale),
                covering_size(self.n_x, self.pixel_scale, obs_pixel_scale))
