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
        Boolean mask, ``True`` = excluded pixel. If None, all pixels used.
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
    image = np.asarray(image, dtype=float)
    if image.ndim != 2:
        raise ValueError("image must be two dimensional")
    n_y, n_x = image.shape
    yy, xx = np.mgrid[:n_y, :n_x]

    if mask is None:
        mask = np.zeros_like(image, dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != image.shape:
        raise ValueError("mask and image must have the same shape")
    mask = ~mask & np.isfinite(image)          # from here on: the pixels used
    if not mask.any():
        raise ValueError("Sersic initialization needs at least one finite unmasked pixel")

    # Clip negative pixels for centroid calculation
    flux_pos = np.maximum(np.where(mask, image, 0.0), 0)
    total = flux_pos.sum()
    if total <= 0:
        flux_pos = mask.astype(float)
        total = flux_pos.sum()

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

    def residuals(p):
        model = sersic_2d((yy, xx), *p)
        return model[mask] - image[mask]

    result = least_squares(residuals, p0, bounds=(lower, upper),
                           method='trf', max_nfev=500)

    pnames = ['I_e', 'r_e', 'n', 'x0', 'y0', 'ellip', 'theta']
    best = dict(zip(pnames, result.x))
    model = sersic_2d((yy, xx), *result.x)

    return best, model


def _flux_to_luminosity(flux_density_maggies, zred, pixel_scale_arcsec):
    """Convert per-pixel flux density to rest-frame luminosity in Lsun.

    The input is **flux density per pixel** (maggies), which is what the
    Sersic fitting produces. To convert to luminosity:

    1. Each pixel subtends a solid angle Omega = (pixel_scale)^2 in steradians
    2. Per-pixel flux (maggies) -> flux density (Jy/sr) via Omega
    3. Flux density -> observed-frame F_nu (erg/s/cm^2/Hz)
    4. Apply luminosity distance and (1+z) redshift factor
    5. Divide by solar flux density to get Lsun

    Parameters
    ----------
    flux_density_maggies : float or ndarray
        Flux density per pixel in maggies. The pixel scale is needed
        to convert to physical flux.
    zred : float
        Redshift of the galaxy.
    pixel_scale_arcsec : float
        Pixel scale in arcsec/pixel. Used to compute the solid angle
        subtended by each pixel.

    Returns
    -------
    luminosity : same shape as flux_density_maggies
        Luminosity in solar luminosities (Lsun).
    """
    from ..utils.cosmology import COSMOLOGY

    # Pixel solid angle in steradians
    # 1 arcsec = 1/3600 degree = (1/3600) * pi/180 radians
    arcsec_to_rad = np.pi / (180.0 * 3600.0)
    pixel_sr = (pixel_scale_arcsec * arcsec_to_rad) ** 2

    # Per-pixel flux (maggies) is the integral of flux density over the pixel.
    # To get flux density (Jy/sr), divide by solid angle.
    # 1 maggie = 3631 Jy
    flux_density_jy_sr = (flux_density_maggies * 3631.0) / pixel_sr

    # Flux density in CGS: Jy = 1e-23 erg/s/cm^2/Hz
    fnu_cgs = flux_density_jy_sr * 1e-23

    # Luminosity distance
    if zred > 0:
        d_L_cm = COSMOLOGY.luminosity_distance(zred).to("cm").value
    else:
        d_L_cm = 10.0 * 3.0857e18  # 10 pc in cm

    # Rest-frame luminosity density:
    # L_nu = 4 pi d_L^2 * f_nu * (1+z)  [erg/s/Hz]
    L_nu = 4.0 * np.pi * d_L_cm**2 * fnu_cgs * (1.0 + zred)

    # Convert to Lsun via the solar AB flux density.
    # The AB magnitude system is defined such that an object with
    # flux 3631 Jy has m_AB = 0. The Sun's AB magnitude is M_sun,AB ~ 4.83
    # (this varies slightly with band, but is a good average).
    # L_sun / F_sun = 4 pi d_sun^2, where d_sun = 10 pc and
    # F_sun(3631 Jy zero point) = 3631 Jy * 10^(-0.4 * 4.83) Jy
    M_sun_AB = 4.83
    F_sun_jy = 3631.0 * 10.0 ** (-0.4 * M_sun_AB)
    d_sun_cm = 10.0 * 3.0857e18
    L_sun_erg_s_hz = 4.0 * np.pi * d_sun_cm**2 * F_sun_jy * 1e-23

    return L_nu / L_sun_erg_s_hz


def _reference_image(observation, image_band=None):
    """Flux (maggies per pixel), good-pixel mask (``True`` = good), pixel
    scale and ``(dy, dx)`` offset of the reference image.

    Accepts an :class:`~spased.observation.ObservationSet` with
    ``image_band``, one band record of it (``ObservationSet.band(name)``,
    a dict) or a model-grid :class:`~spased.observation.ImageObservation`.
    """
    if hasattr(observation, "bands") and hasattr(observation, "band"):
        if image_band is None:
            raise ValueError("an ObservationSet needs image_band= (one of "
                             f"{observation.names})")
        rec = observation.band(image_band)
        good = ~observation.mask(image_band)
    elif isinstance(observation, dict):
        if image_band is not None and observation.get("name") != image_band:
            raise ValueError(f"image_band {image_band!r} differs from the band record "
                             f"{observation.get('name')!r}")
        rec = observation
        good = ~(rec["mask_user"] | rec["mask_nonfinite"] | rec["mask_uncertainty"])
    else:
        # ImageObservation
        return (np.asarray(observation.flux, dtype=float),
                np.asarray(observation.good, dtype=bool),
                float(observation.pixel_scale),
                tuple(getattr(observation, "spatial_offset", (0.0, 0.0))))
    flux = np.asarray(rec["flux"], dtype=float)
    return (flux, good & np.isfinite(flux), float(rec["pixel_scale"]),
            tuple(rec["spatial_offset"]))


def initialize_logmass_from_image(observation, pixel_grid, band, zred,
                                  ml_ratio=None, logmass_floor=5.0, verbose=1,
                                  image_band=None):
    """Initialize a per-pixel ``logmass`` map from a reference-band image.

    Fits a 2D Sersic profile to the observation image to determine its
    morphology, then computes the total magnitude of the actual image and
    converts it to total mass. The per-pixel mass is then derived by
    scaling the normalized Sersic profile by the total mass.

    Parameters
    ----------
    observation : ObservationSet, band record or ImageObservation
        The observations: an ``ObservationSet`` (name the reference band with
        ``image_band``), one band record ``ObservationSet.band(name)``, or a
        model-grid ``ImageObservation`` (``ObservationSet.prepare(grid)``).
        The reference band should trace stellar mass in the rest frame
        (e.g. rest-frame r, i, H). Fluxes are maggies per pixel
        (``ObservationSet.add_band`` converts them once).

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

    verbose : int or bool, optional
        0: silent; 1 (default): the fitted Sersic parameters, apparent
        magnitude, total mass and the per-pixel ``logmass`` range; 2 or
        ``"debug"``: also the luminosity conversion and profile statistics.

    image_band : str, optional
        Name of the reference band in an ``ObservationSet`` (the observed
        band; ``band`` is the rest-frame band of the M/L ratio).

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

    # Fit Sersic on the observation grid to get morphology (good = True)
    flux, good, obs_scale, (offset_y, offset_x) = _reference_image(observation, image_band)
    sersic_params, sersic_obs = fit_sersic_2d(flux, mask=~good)

    from ..utils.verbosity import verbosity
    lvl = verbosity(verbose)

    # Print fitted Sersic parameters (morphology only; I_e will be normalized)
    if lvl >= 2:
        print("Fitted Sersic morphology:")
        print(f"  n (Sersic index): {sersic_params['n']:.3f}")
        print(f"  r_e (effective radius, pix): {sersic_params['r_e']:.3f}")
        print(f"  x0, y0 (center, pix): ({sersic_params['x0']:.2f}, {sersic_params['y0']:.2f})")
        print(f"  ellip (ellipticity): {sersic_params['ellip']:.3f}")
        print(f"  theta (position angle, rad): {sersic_params['theta']:.3f}")
        print("  (I_e will be normalized to 1.0 for the spatial profile)")
    elif lvl == 1:
        print("Fitted Sersic parameters (observation pixels):")
        print(f"  n: {sersic_params['n']:.2f}   Re: {sersic_params['r_e']:.2f}   "
              f"(x0, y0): ({sersic_params['x0']:.1f}, {sersic_params['y0']:.1f})   "
              f"e: {sersic_params['ellip']:.2f}   PA: {sersic_params['theta']:.2f} rad")

    # Evaluate the normalized Sersic (I_e = 1) on the model grid
    n_y = pixel_grid.n_y
    n_x = pixel_grid.n_x

    # Scale Sersic parameters from observation to model pixels
    scale = obs_scale / pixel_grid.pixel_scale
    model_params = sersic_params.copy()
    obs_ny, obs_nx = flux.shape
    model_params['x0'] = ((sersic_params['x0'] - (obs_nx - 1) / 2) * scale
                          + (n_x - 1) / 2 + offset_x / pixel_grid.pixel_scale)
    model_params['y0'] = ((sersic_params['y0'] - (obs_ny - 1) / 2) * scale
                          + (n_y - 1) / 2 + offset_y / pixel_grid.pixel_scale)
    model_params['r_e'] *= scale
    model_params['I_e'] = 1.0  # Normalize to I_e = 1

    yy, xx = np.mgrid[:n_y, :n_x]
    sersic_profile = sersic_2d(
        (yy, xx),
        model_params['I_e'], model_params['r_e'], model_params['n'],
        model_params['x0'], model_params['y0'],
        model_params['ellip'], model_params['theta'])

    # Flux conservation when scaling from observation to model grid
    area_ratio = (pixel_grid.pixel_scale / obs_scale) ** 2
    sersic_profile = np.maximum(sersic_profile * area_ratio, 0.0)

    # Compute total magnitude of the observed image (apparent magnitude)
    total_flux = np.sum(flux[good])
    total_mag_app = -2.5 * np.log10(np.maximum(total_flux, 1e-30))

    # Convert apparent magnitude to absolute magnitude using luminosity distance
    # distance modulus: m - M = 5 * log10(d_L / 10 pc)
    from ..utils.cosmology import COSMOLOGY
    if zred > 0:
        d_L_mpc = COSMOLOGY.luminosity_distance(zred).to("Mpc").value
        distance_modulus = 5.0 * np.log10(d_L_mpc * 1e5)  # convert Mpc to 10 pc
    else:
        distance_modulus = 0.0

    total_mag_abs = total_mag_app - distance_modulus

    # Convert absolute magnitude to luminosity using the AB system
    # M_abs = M_sun - 2.5 * log10(L / L_sun)
    # So: L / L_sun = 10^(-0.4 * (M_abs - M_sun))
    M_sun_AB = 4.83
    total_lum_lsun = 10.0 ** (-0.4 * (total_mag_abs - M_sun_AB))

    # Convert total luminosity to total mass
    total_mass = total_lum_lsun * ml_ratio

    if lvl >= 2:
        print(f"Image statistics:")
        print(f"  Total flux (sum of masked pixels): {total_flux:.6e} maggies")
        print(f"  Apparent magnitude: {total_mag_app:.3f}")
        print(f"  Distance modulus (z={zred}): {distance_modulus:.3f}")
        print(f"  Absolute magnitude: {total_mag_abs:.3f}")
        print(f"  Total luminosity: {total_lum_lsun:.6e} L_sun")
        print(f"  Total mass: {total_mass:.6e} M_sun")

    # Normalize the Sersic profile to sum to 1, then scale by total mass
    profile_sum = np.sum(sersic_profile)
    if lvl >= 2:
        print(f"Profile statistics:")
        print(f"  Profile min, max, mean: {np.min(sersic_profile):.6e}, {np.max(sersic_profile):.6e}, {np.mean(sersic_profile):.6e}")
        print(f"  Profile sum: {profile_sum:.6e}")

    if profile_sum > 0:
        normalized_profile = sersic_profile / profile_sum
        if lvl >= 2:
            print(f"  Normalized profile min, max, mean: {np.min(normalized_profile):.6e}, {np.max(normalized_profile):.6e}, {np.mean(normalized_profile):.6e}")
        mass_map = normalized_profile * total_mass
    else:
        mass_map = np.maximum(sersic_profile, 0.0)

    if lvl >= 2:
        print(f"  Mass map min, max, mean: {np.min(mass_map):.6e}, {np.max(mass_map):.6e}, {np.mean(mass_map):.6e}")

    # Apply floor and convert to log10
    mass_map = np.maximum(mass_map, 10.0 ** logmass_floor)
    logmass_map = np.log10(mass_map)

    if lvl == 1:
        print("Image statistics:")
        print(f"  Apparent magnitude: {total_mag_app:.3f}")
        print(f"  Total mass: log M = {np.log10(max(total_mass, 1e-30)):.2f}")
        print(f"  Per-pixel log M range: {logmass_map.min():.2f} to {logmass_map.max():.2f}")

    return logmass_map, logmass_map.ravel(), sersic_params
