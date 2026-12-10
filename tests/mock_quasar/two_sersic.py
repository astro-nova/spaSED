"""Two-component Sersic fit with pixel-integrated profiles (numpy/scipy only)."""

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import fftconvolve
from scipy.special import gammaincinv, gammaln
from tqdm.auto import tqdm


def _sersic_log_ie(flux, r_e, n, q):
    """ln I_e and b_n for a Sersic profile of total flux `flux` (exact b_n)."""
    b = gammaincinv(2 * n, 0.5)
    return (np.log(flux) - np.log(2 * np.pi * q * r_e**2 * n) - b
            + 2 * n * np.log(b) - gammaln(2 * n)), b


def _sersic(x, y, flux, r_e, n, q, theta, x0, y0):
    """Surface brightness (flux per pixel^2) at (x, y)."""
    log_ie, b = _sersic_log_ie(flux, r_e, n, q)
    dx, dy = x - x0, y - y0
    c, s = np.cos(theta), np.sin(theta)
    xr = dx * c + dy * s
    yr = -dx * s + dy * c
    r = np.sqrt(xr**2 + (yr / q) ** 2)
    return np.exp(log_ie - b * ((r / r_e) ** (1.0 / n) - 1.0))


def render_sersic(shape, flux, r_e, n, q, theta, x0, y0, rtol=1e-6, origin=(0, 0)):
    """Sersic profile integrated over each pixel (pixel fluxes, sum -> total flux).

    Adaptive quadtree: a cell is split 2x2 until replacing its midpoint value by
    the mean of its four children changes its flux by less than rtol x flux
    (accepted cells take the Richardson-extrapolated value); cells within 1.5
    cell sizes of the centre need area x I_0 < rtol x flux instead (I_0, the
    central intensity, is finite), so the cusp is resolved however small r_e is.
    Against adaptive quadrature (12 random profiles, n 0.4-7, r_e 0.2-10 px)
    the worst pixel error was 3.5e-6 x flux at rtol = 1e-6, ~1 ms per render.
    Pixel centres are at integer coordinates; ``origin`` = (y, x) of pixel [0, 0].
    """
    args = (flux, r_e, n, q, theta, x0, y0)
    log_ie, b = _sersic_log_ie(flux, r_e, n, q)
    i0 = np.exp(log_ie + b)
    atol = rtol * flux
    ny, nx = shape
    cy, cx = np.indices(shape).reshape(2, -1).astype(float)
    cy += origin[0]
    cx += origin[1]
    owner = np.arange(ny * nx)
    val = _sersic(cx, cy, *args)
    img = np.zeros(ny * nx)
    size = 1.0
    off = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) * 0.25  # (dy, dx) in cell units
    for _ in range(60):
        area = size * size
        ky = cy[None, :] + off[:, 0, None] * size
        kx = cx[None, :] + off[:, 1, None] * size
        kv = _sersic(kx, ky, *args)
        kmean = kv.mean(axis=0)
        # cells within 1.5 sizes of the centre: the profile is not smooth there
        # (cusp / kink), so only the bound area x I_0 is trusted
        near = (np.abs(cx - x0) <= 1.5 * size) & (np.abs(cy - y0) <= 1.5 * size)
        err = np.where(near, area * i0, area * np.abs(kmean - val))
        done = err < atol
        # smooth cells: Richardson (midpoint error ~ size^2)
        est = np.where(near, kmean, kmean + (kmean - val) / 3)
        np.add.at(img, owner[done], area * est[done])
        if done.all():
            break
        keep = ~done
        cy, cx = ky[:, keep].ravel(), kx[:, keep].ravel()
        val = kv[:, keep].ravel()
        owner = np.tile(owner[keep], 4)
        size /= 2
    else:
        np.add.at(img, owner, size * size * val)
    return img.reshape(shape)


def _moments(image, good):
    w = np.where(good, np.clip(image, 0, None), 0.0)
    if w.sum() <= 0:
        w = good.astype(float)
    yy, xx = np.indices(image.shape)
    tot = w.sum()
    x0, y0 = (w * xx).sum() / tot, (w * yy).sum() / tot
    cxx = (w * (xx - x0) ** 2).sum() / tot
    cyy = (w * (yy - y0) ** 2).sum() / tot
    cxy = (w * (xx - x0) * (yy - y0)).sum() / tot
    lam, vec = np.linalg.eigh([[cxx, cxy], [cxy, cyy]])
    q = np.sqrt(max(lam[0], 1e-6) / max(lam[1], 1e-6))
    theta = np.arctan2(vec[1, 1], vec[0, 1])
    r = np.sqrt(max(lam[1], 0.25))
    ftot = max(np.where(good, image, 0).sum(), 1e-30)
    return x0, y0, ftot, r, np.clip(q, 0.1, 1.0), theta


def fit_two_sersic(images, mask=None, sigma=None, psf=None, rtol=1e-6,
                   shared_center=True, warm_start=True, return_models=False,
                   max_nfev=2000, progress=True):
    """Fit two-component Sersic models to one image or a set of images.

    Each pixel holds the profile integrated over its area (adaptive subsampling,
    `render_sersic`), not its value at the pixel centre. With ``psf`` the
    pixel-integrated model is convolved with it on a grid padded by the PSF
    half-size, so flux scattered in from outside the image is included.

    Parameters
    ----------
    images : (ny, nx) array, (N, ny, nx) array or list of 2-D arrays
    mask : bool array (True = excluded), one shared or one per image; optional
    sigma : per-pixel uncertainty, one shared or one per image; optional
        (unweighted least squares without it; ``chi2`` is then a sum of squares)
    psf : 2-D array on the image pixel scale (normalized here); optional
    rtol : pixel-integration tolerance per subcell, relative to the component flux
    shared_center : one centre for both components (default) or one each
    warm_start : also start each image from the previous image's best fit and
        keep the better optimum (both start from image moments otherwise)
    return_models : add the best-fit model images under ``"model"``
    progress : show a tqdm progress bar over the images

    Returns
    -------
    dict of lists, one entry per image. Component 1 is the one with the smaller
    r_e, so components keep their labels across the set:
    ``flux_i, I_e_i, r_e_i, n_i, q_i, ellip_i, theta_i`` (i = 1, 2);
    ``x0, y0`` (or ``x0_i, y0_i``); ``frac_1`` = flux_1 / total; ``flux_total``;
    ``chi2``; ``success``. Lengths in pixels, pixel centres at integer
    coordinates, theta in radians CCW from +x, folded to [-pi/2, pi/2).
    """
    if isinstance(images, np.ndarray) and images.ndim == 2:
        images = [images]
    images = [np.asarray(im, dtype=float) for im in images]
    n_img = len(images)

    def per_image(a):
        if a is None:
            return [None] * n_img
        if isinstance(a, np.ndarray) and a.ndim == 2:
            return [a] * n_img
        if len(a) != n_img:
            raise ValueError("mask/sigma must be one array or one per image")
        return list(a)

    masks, sigmas = per_image(mask), per_image(sigma)
    if psf is not None:
        psf = np.asarray(psf, dtype=float)
        psf = psf / psf.sum()
        pad = (psf.shape[0] // 2, psf.shape[1] // 2)
    else:
        pad = (0, 0)
    n_c = 2 if shared_center else 4  # number of centre parameters

    def components(p):
        for k in range(2):
            lf, lr, n, q, th = p[n_c + 5 * k: n_c + 5 * k + 5]
            x0, y0 = (p[0], p[1]) if shared_center else (p[2 * k], p[2 * k + 1])
            yield 10**lf, 10**lr, n, q, th, x0, y0

    def model_image(p, shape):
        padded = (shape[0] + 2 * pad[0], shape[1] + 2 * pad[1])
        img = sum(render_sersic(padded, *c, rtol=rtol, origin=(-pad[0], -pad[1]))
                  for c in components(p))
        return fftconvolve(img, psf, mode="valid") if psf is not None else img

    keys = ["flux", "I_e", "r_e", "n", "q", "ellip", "theta"]
    out = {f"{k}_{i}": [] for i in (1, 2) for k in keys}
    out.update({k: [] for k in (["x0", "y0"] if shared_center
                                else ["x0_1", "y0_1", "x0_2", "y0_2"])})
    out.update(frac_1=[], flux_total=[], chi2=[], success=[])
    if return_models:
        out["model"] = []

    prev = None
    for im, m, sg in tqdm(zip(images, masks, sigmas), total=n_img, desc="two-Sersic fits",
                          disable=not progress):
        good = np.isfinite(im)
        if m is not None:
            good &= ~np.asarray(m, dtype=bool)
        if sg is not None:
            sg = np.asarray(sg, dtype=float)
            good &= np.isfinite(sg) & (sg > 0)
        if not good.any():
            raise ValueError("image has no usable pixels")
        w = 1.0 / sg[good] if sg is not None else 1.0
        data = im[good]

        x0, y0, ftot, r, q, th = _moments(im, good)
        centre = [x0, y0] * (n_c // 2)
        # start: compact concentrated + extended exponential, half the flux each
        p0 = np.array(centre + [np.log10(ftot / 2), np.log10(max(0.3 * r, 0.5)), 3.0, q, th,
                                np.log10(ftot / 2), np.log10(max(1.2 * r, 1.0)), 1.0, q, th])
        ny, nx = im.shape
        lo = np.array([-0.5 * nx, -0.5 * ny] * (n_c // 2) + [-np.inf, -2.0, 0.2, 0.05, -np.inf] * 2)
        hi = np.array([1.5 * nx, 1.5 * ny] * (n_c // 2)
                      + [np.inf, np.log10(2 * max(nx, ny)), 10.0, 1.0, np.inf] * 2)

        def resid(p):
            return (model_image(p, im.shape)[good] - data) * w

        best = None
        for st in [p0] + ([prev] if (warm_start and prev is not None) else []):
            # diff_step well above the rtol-level jumps of the adaptive integration
            res = least_squares(resid, np.clip(st, lo + 1e-9, hi - 1e-9), bounds=(lo, hi),
                                method="trf", x_scale="jac", diff_step=1e-4, max_nfev=max_nfev)
            if best is None or res.cost < best.cost:
                best = res
        p = best.x.copy()

        # order components by r_e (component 1 = more compact)
        blocks = [p[n_c + 5 * k: n_c + 5 * k + 5].copy() for k in range(2)]
        cents = [p[0:2].copy(), p[0:2].copy()] if shared_center else [p[0:2].copy(), p[2:4].copy()]
        order = np.argsort([b[1] for b in blocks])
        blocks, cents = [blocks[i] for i in order], [cents[i] for i in order]
        p[n_c:] = np.concatenate(blocks)
        if not shared_center:
            p[:4] = np.concatenate(cents)
        prev = p

        fluxes = []
        for i, (bk, ct) in enumerate(zip(blocks, cents), start=1):
            f, re, n, q, th = 10 ** bk[0], 10 ** bk[1], bk[2], bk[3], bk[4]
            fluxes.append(f)
            out[f"flux_{i}"].append(f)
            out[f"I_e_{i}"].append(np.exp(_sersic_log_ie(f, re, n, q)[0]))
            out[f"r_e_{i}"].append(re)
            out[f"n_{i}"].append(n)
            out[f"q_{i}"].append(q)
            out[f"ellip_{i}"].append(1.0 - q)
            out[f"theta_{i}"].append((th + np.pi / 2) % np.pi - np.pi / 2)
            if not shared_center:
                out[f"x0_{i}"].append(ct[0])
                out[f"y0_{i}"].append(ct[1])
        if shared_center:
            out["x0"].append(p[0])
            out["y0"].append(p[1])
        out["flux_total"].append(sum(fluxes))
        out["frac_1"].append(fluxes[0] / sum(fluxes))
        out["chi2"].append(2 * best.cost)
        out["success"].append(bool(best.success))
        if return_models:
            out["model"].append(model_image(p, im.shape))

    for k, v in out.items():
        if k not in ("model", "success"):
            out[k] = [float(x) for x in v]
    return out
