"""initialization.py -- Utilities for initializing spatial parameter maps
from observed images.

The main entry point is :func:`initialize_logmass_from_image`, which fits
a 2D Sersic profile to a reference-band image and returns per-pixel
``logmass`` values on the model grid.

The flux-to-mass conversion uses a mass-to-light ratio (M/L) that the
user can supply directly, or the function can estimate from a typical
rest-frame band.  Default M/L values are provided for common rest-frame
bands based on Bell et al. (2003) for a Chabrier IMF:

    Band       M/L (Msun/Lsun)    Typical use
    ----       ---------------    -----------
    r          1.5                SDSS r / DECam r / Pan-STARRS r
    i          1.2                SDSS i / DECam i
    z          1.0                SDSS z / DECam z
    H          0.6                2MASS H / WFC3 F160W
    K          0.5                2MASS Ks / IRAC ch1 (approximate)

These are rough population-averaged values; actual M/L varies with
color, SFH, and metallicity.  For better estimates, use rest-frame
color-dependent relations (e.g., from Bell et al. 2003 Table 7).
"""

import numpy as np
from scipy.optimize import least_squares


__all__ = ["initialize_logmass_from_image", "fit_sersic_2d", "sersic_2d",
           "DEFAULT_ML_RATIOS"]


# Population-averaged M/L ratios (Msun/Lsun) for a Chabrier IMF,
# from Bell et al. (2003), appropriate for intermediate-color galaxies.
DEFAULT_ML_RATIOS = {
    "u": 2.0,
    "g": 1.8,
    "r": 1.5,
    "i": 1.2,
    "z": 1.0,
    "J": 0.8,
    "H": 0.6,
    "K": 0.5,
}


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


def _flux_to_luminosity(flux_maggies, zred, pixel_scale_arcsec):
    """Convert per-pixel flux in maggies to rest-frame luminosity in Lsun.

    Parameters
    ----------
    flux_maggies : float or ndarray
        Flux in maggies (per pixel).
    zred : float
        Redshift of the galaxy.
    pixel_scale_arcsec : float
        Pixel scale in arcsec/pixel (used only for documentation;
        the flux is already per-pixel).

    Returns
    -------
    luminosity : same shape as flux_maggies
        Luminosity in solar luminosities (Lsun).
    """
    from ..sources.constants import cosmo

    # maggies -> erg/s/cm^2/Hz
    # 1 maggie = 3631 Jy = 3.631e-20 erg/s/cm^2/Hz
    fnu_cgs = flux_maggies * 3.631e-20

    # Luminosity distance
    if zred > 0:
        d_L_cm = cosmo.luminosity_distance(zred).to("cm").value
    else:
        d_L_cm = 10.0 * 3.0857e18  # 10 pc in cm

    # Lnu = 4 pi dL^2 * fnu * (1+z)  [erg/s/Hz, rest frame]
    L_nu = 4.0 * np.pi * d_L_cm**2 * fnu_cgs * (1.0 + zred)

    # Convert to Lsun:  Lsun = 3.828e33 erg/s, but we need per-Hz.
    # Solar luminosity in AB: M_sun_AB ~ 4.64 (r-band), varies by band.
    # Instead, use the AB absolute magnitude of the Sun to get Lsun_nu.
    # Lsun_nu(AB) = 3631 Jy * 10^(-0.4 * Msun_AB) at 10 pc
    # For simplicity, express L in units of Lsun_nu where
    # Lsun_nu = 4pi*(10pc)^2 * 3631 Jy = known constant.
    d_10pc_cm = 10.0 * 3.0857e18
    L_sun_nu = 4.0 * np.pi * d_10pc_cm**2 * 3.631e-20  # erg/s/Hz for 1 maggie at 10pc

    return L_nu / L_sun_nu


def initialize_logmass_from_image(observation, pixel_grid, band, zred,
                                  ml_ratio=None, logmass_floor=5.0):
    """Initialize a per-pixel ``logmass`` map from a reference-band image.

    Fits a 2D Sersic profile to the observation image, converts the
    smooth Sersic flux to stellar mass using a mass-to-light ratio,
    and evaluates the result on the model pixel grid.

    The conversion is:

        M_pixel = (L_pixel / L_sun) * (M/L)

    where ``L_pixel`` is the rest-frame luminosity derived from the
    observed flux (in maggies) at redshift ``zred``, and ``M/L`` is
    the mass-to-light ratio in solar units.

    Parameters
    ----------
    observation : ImageObservation
        The reference-band observation.  Should be a band that traces
        stellar mass in the rest frame (e.g., rest-frame r, i, H).
        The image must be in maggies (or counts with a ``zeropoint``
        applied at construction).

    pixel_grid : PixelGrid
        The model pixel grid onto which masses will be distributed.

    band : str
        Rest-frame band name used to select a default M/L ratio.
        Must be a key in ``DEFAULT_ML_RATIOS`` (e.g., ``'r'``, ``'H'``,
        ``'K'``).  Ignored if ``ml_ratio`` is provided explicitly.

    zred : float
        Redshift of the galaxy.  Used to convert observed flux to
        rest-frame luminosity.

    ml_ratio : float, optional
        Mass-to-light ratio in solar units (M_sun / L_sun).  If not
        provided, a default value is looked up from ``DEFAULT_ML_RATIOS``
        using ``band``.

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
    # Resolve M/L ratio
    if ml_ratio is None:
        if band not in DEFAULT_ML_RATIOS:
            raise ValueError(
                f"No default M/L ratio for band '{band}'. "
                f"Available bands: {list(DEFAULT_ML_RATIOS.keys())}. "
                f"Supply ml_ratio explicitly for other bands.")
        ml_ratio = DEFAULT_ML_RATIOS[band]

    # Fit Sersic on the observation grid
    # observation.mask uses internal convention (True=good)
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
    # I_e stays in maggies/pixel (observation pixel).  After evaluating
    # on the model grid we rescale flux to conserve the total.

    yy, xx = np.mgrid[:n_y, :n_x]
    sersic_model = sersic_2d(
        (yy, xx),
        model_params['I_e'], model_params['r_e'], model_params['n'],
        model_params['x0'], model_params['y0'],
        model_params['ellip'], model_params['theta'])

    # Flux conservation: the Sersic was fit in observation-pixel flux
    # units.  On the finer model grid there are more pixels covering
    # the same area, so scale each pixel's flux by (model_pix / obs_pix)^2
    # to keep surface brightness correct, then the per-pixel flux is
    # smaller by that factor (each model pixel subtends less area).
    area_ratio = (pixel_grid.pixel_scale / observation.pixel_scale) ** 2
    sersic_model_maggies = np.maximum(sersic_model * area_ratio, 0.0)

    # Convert per-pixel maggies -> per-pixel luminosity (Lsun) -> mass
    lum_map = _flux_to_luminosity(sersic_model_maggies, zred,
                                  pixel_grid.pixel_scale)
    mass_map = lum_map * ml_ratio

    # Apply floor and convert to log10
    mass_map = np.maximum(mass_map, 10.0 ** logmass_floor)
    logmass_map = np.log10(mass_map)

    return logmass_map, logmass_map.ravel(), sersic_params
