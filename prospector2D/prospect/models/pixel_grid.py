import numpy as np


__all__ = ["PixelGrid"]


class PixelGrid:
    """Defines the model pixel grid for spatially-resolved SED fitting.

    The model pixel grid should be finer than all observation pixel scales,
    ideally half the FWHM of the finest PSF (Nyquist sampling). All
    observation pixel scales must be integer multiples of the model pixel
    scale for simple rebinning.

    Parameters
    ----------
    n_x : int
        Number of pixels along the x-axis.

    n_y : int
        Number of pixels along the y-axis.

    pixel_scale : float
        Pixel scale in arcseconds per pixel.
    """

    def __init__(self, n_x, n_y, pixel_scale):
        self.n_x = int(n_x)
        self.n_y = int(n_y)
        self.n_pix = self.n_x * self.n_y
        self.pixel_scale = float(pixel_scale)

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
        if abs(ratio - int_ratio) > 0.01:
            raise ValueError(
                f"Pixel scale ratio {ratio:.4f} is not close to an integer. "
                f"Observation pixel scale ({obs_pixel_scale}\") must be an "
                f"integer multiple of model pixel scale ({self.pixel_scale}\").")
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
        f = self.rebin_factor(obs_pixel_scale)
        return (self.n_y // f, self.n_x // f)
