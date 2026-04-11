"""initialization.py -- Utilities for initializing spatial parameter maps
from observed images.

The main entry point is :func:`initialize_logmass_from_image`, which fits
a 2D Sersic profile to a reference-band image and returns per-pixel
``logmass`` values on the model grid.
"""

import numpy as np
from scipy.optimize import least_squares


__all__ = ["initialize_logmass_from_image", "fit_sersic_2d", "sersic_2d"]


def sersic_2d(coords, I_e, r_e, n, x0, y0, ellip, theta):
    """Evaluate a 2D Sersic profile.

    Parameters
    ----------
    coords : tuple of (y, x) arrays
        Pixel coordinate grids (from ``np.mgrid`` or ``np.meshgrid``).
    I_e : float
        Intensity at the effective radius.
    r_e : float
        Effective (half-light) radius in pixels.
    n : float
        Sersic index (n=1 exponential, n=4 de Vaucouleurs).
    x0, y0 : float
        Center coordinates in pixels.
    ellip : float
        Ellipticity (1 - b/a), in [0, 1).
    theta : float
        Position angle in radians (counter-clockwise from +x).

    Returns
    -------
    image : ndarray
        The 2D Sersic profile evaluated at the input coordinates.
    """
    y, x = coords
    dx = x - x0
    dy = y - y0

    # Rotate to the ellipse frame
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    x_rot = dx * cos_t + dy * sin_t
    y_rot = -dx * sin_t + dy * cos_t

    # Elliptical radius
    q = 1.0 - ellip  # axis ratio
    r = np.sqrt(x_rot**2 + (y_rot / max(q, 0.05))**2)

    # Sersic b_n approximation (Ciotti & Bertin 1999)
    b_n = 1.9992 * n - 0.3271  # accurate for 0.5 < n < 10

    return I_e * np.exp(-b_n * ((r / max(r_e, 0.1))**(1.0 / max(n, 0.3)) - 1.0))


def fit_sersic_2d(image, mask=None, x0_init=None, y0_init=None):
    """Fit a 2D Sersic profile to an image.

    Uses bounded least-squares to fit center, effective radius, Sersic
    index, ellipticity, and position angle.

    Parameters
    ----------
    image : ndarray of shape ``(n_y, n_x)``
        The image to fit (flux units, should be positive where the galaxy is).
    mask : ndarray of shape ``(n_y, n_x)``, optional
        Boolean mask where ``True`` = good pixel. If None, all pixels used.
    x0_init, y0_init : float, optional
        Initial center guess. Defaults to the flux-weighted centroid.

    Returns
    -------
    params : dict
        Best-fit parameters: ``I_e``, ``r_e``, ``n``, ``x0``, ``y0``,
        ``ellip``, ``theta``.
    model : ndarray
        Best-fit model image, same shape as input.
    """
    n_y, n_x = image.shape
    yy, xx = np.mgrid[:n_y, :n_x]

    if mask is None:
        mask = np.ones_like(image, dtype=bool)

    # Clip negative pixels for centroid calculation
    flux_pos = np.maximum(image * mask, 0)
    total = flux_pos.sum()
    if total <= 0:
        total = 1.0
        flux_pos = mask.astype(float)

    if x0_init is None:
        x0_init = np.sum(xx * flux_pos) / total
    if y0_init is None:
        y0_init = np.sum(yy * flux_pos) / total

    # Initial guesses
    r_e_init = min(n_x, n_y) / 4.0
    I_e_init = np.median(image[mask]) if mask.any() else 1.0
    I_e_init = max(I_e_init, 1e-30)

    p0 = [I_e_init, r_e_init, 1.0, x0_init, y0_init, 0.2, 0.0]

    # Bounds: [I_e, r_e, n, x0, y0, ellip, theta]
    lower = [0.0,   0.5,  0.3, -n_x * 0.5, -n_y * 0.5, 0.0,  -np.pi]
    upper = [np.inf, max(n_x, n_y) * 2, 8.0, n_x * 1.5, n_y * 1.5, 0.95, np.pi]

    weights = np.sqrt(mask.astype(float))

    def residuals(p):
        model = sersic_2d((yy, xx), *p)
        return ((model - image) * weights).ravel()

    result = least_squares(residuals, p0, bounds=(lower, upper),
                           method='trf', max_nfev=500)

    pnames = ['I_e', 'r_e', 'n', 'x0', 'y0', 'ellip', 'theta']
    best = dict(zip(pnames, result.x))
    model = sersic_2d((yy, xx), *result.x)

    return best, model


def initialize_logmass_from_image(observation, pixel_grid, total_logmass,
                                  logmass_floor=5.0):
    """Initialize a per-pixel ``logmass`` map from a reference-band image.

    Fits a 2D Sersic profile to the observation image, then distributes
    the total stellar mass across model-grid pixels proportionally to
    the Sersic profile flux.

    Parameters
    ----------
    observation : ImageObservation
        The reference-band observation (e.g., rest-frame NIR tracing
        stellar mass). The image should have the galaxy clearly detected.

    pixel_grid : PixelGrid
        The model pixel grid onto which masses will be distributed.

    total_logmass : float
        log10 of the total stellar mass (in solar masses) to distribute
        across the model grid.

    logmass_floor : float, optional
        Minimum ``logmass`` per pixel, to avoid -inf in empty regions.
        Default is 5.0 (i.e., 10^5 Msun floor per pixel).

    Returns
    -------
    logmass_map : ndarray of shape ``(n_y_model, n_x_model)``
        Per-pixel log10(mass/Msun) on the model grid.

    logmass_flat : ndarray of shape ``(n_pix,)``
        Same values flattened in row-major order, ready to use as
        ``init`` for the ``logmass`` spatial parameter.

    sersic_params : dict
        Best-fit Sersic parameters from the fit (on the observation grid).
    """
    from skimage.transform import resize

    # Fit Sersic on the observation grid
    # Use internal mask (True=good) for the fit
    sersic_params, sersic_obs = fit_sersic_2d(
        observation.flux, mask=observation.mask)

    # Evaluate the Sersic on the model grid
    n_y = pixel_grid.n_y
    n_x = pixel_grid.n_x

    # Scale Sersic parameters from observation to model pixels
    scale = observation.pixel_scale / pixel_grid.pixel_scale
    model_params = sersic_params.copy()
    model_params['x0'] *= scale
    model_params['y0'] *= scale
    model_params['r_e'] *= scale
    # I_e, n, ellip, theta are dimensionless / angular -> unchanged

    yy, xx = np.mgrid[:n_y, :n_x]
    sersic_model = sersic_2d(
        (yy, xx),
        model_params['I_e'], model_params['r_e'], model_params['n'],
        model_params['x0'], model_params['y0'],
        model_params['ellip'], model_params['theta'])

    # Convert flux profile to mass fractions
    sersic_model = np.maximum(sersic_model, 0.0)
    total_flux = sersic_model.sum()
    if total_flux <= 0:
        # Fallback: uniform distribution
        mass_frac = np.ones((n_y, n_x)) / (n_y * n_x)
    else:
        mass_frac = sersic_model / total_flux

    # Distribute total mass
    total_mass = 10.0 ** total_logmass
    mass_map = mass_frac * total_mass

    # Apply floor and convert to log
    mass_map = np.maximum(mass_map, 10.0 ** logmass_floor)
    logmass_map = np.log10(mass_map)

    return logmass_map, logmass_map.ravel(), sersic_params
