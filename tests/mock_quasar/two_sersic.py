"""Two-component Sersic fits to one image or a batch of images (numpy/scipy only).

Each pixel is the mean of the profile on an oversample x oversample subgrid,
anchored on each component's centre (smooth in the centre position). Analytic
derivatives; a batched Levenberg-Marquardt (box bounds by active set) updates
every image of a chunk at once.
"""

import warnings

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.special import digamma, gammaincinv, gammaln
from tqdm.auto import tqdm

LN10 = np.log(10.0)
N_RANGE = (0.3, 8.0)   # Sersic index bounds (as fit_sersic_2d in spased.models.initialization)
Q_RANGE = (0.05, 20.0)  # axis-ratio bounds; q > 1 = rotated by 90 deg, so q_folded >= 0.05


def _b_n(n):
    """b_n (exact, P(2n, b_n) = 1/2) and db_n/dn (central difference)."""
    b = gammaincinv(2 * n, 0.5)
    h = 1e-6 * np.maximum(n, 1.0)
    db = (gammaincinv(2 * (n + h), 0.5) - gammaincinv(2 * (n - h), 0.5)) / (2 * h)
    return b, db


class _Comp:
    """Per-image constants of one component, shaped (B,) + (1,) * extra_dims."""

    def __init__(self, p, extra_dims):
        sh = (-1,) + (1,) * extra_dims
        x0, y0, lf, lre, n, q, th = (p[:, i].reshape(sh) for i in range(7))
        self.x0, self.y0, self.n, self.q = x0, y0, n, q
        self.re = 10.0**lre
        self.c, self.s = np.cos(th), np.sin(th)
        b, db = _b_n(n)
        self.b = b
        self.log_ie = (lf * LN10 - np.log(2 * np.pi * q * self.re**2 * n) - b
                       + 2 * n * np.log(b) - gammaln(2 * n))
        self.dn_const = -1.0 / n + 2 * np.log(b) + 2 * n * db / b - 2 * digamma(2 * n)
        self.db = db

    def eval(self, dx, dy, grad):
        """f at offsets (dx, dy) = (x - x0, y - y0); with grad also df/d(log_flux, log_re,
        n, q, theta) (5, ...)."""
        xr = dx * self.c + dy * self.s
        yr = -dx * self.s + dy * self.c
        q2 = self.q**2
        r = np.sqrt(xr**2 + yr**2 / q2 + 1e-60)  # constant softening: derivatives stay exact
        lnu = np.log(r / self.re)
        un = np.exp(lnu / self.n)
        f = np.exp(self.log_ie + self.b - self.b * un)
        if not grad:
            return f, None
        k = self.b * un / (self.n * r * r)
        g = np.empty((5,) + f.shape)
        g[0] = LN10
        g[1] = LN10 * (-2.0 + self.b * un / self.n)
        g[2] = self.dn_const - self.db * un + self.b * un * lnu / self.n**2
        g[3] = -1.0 / self.q + k * yr**2 / (q2 * self.q)
        g[4] = -k * xr * yr * (1.0 - 1.0 / q2)
        g *= f
        return f, g


def _render(pc, shape, origin, grad, oversample):
    """Subsampled image (B, ny, nx) of one component (and (B, 7, ny, nx) derivatives).

    oversample x oversample subcells per pixel, on a lattice anchored at the
    component's centre (the centre is a subcell corner), so the profile is always
    sampled at the same offsets from its centre and the image is smooth in the
    centre position (a pixel-fixed lattice makes the cusp sample jump). A subcell
    cut by a pixel edge is shared by area: per axis, pixel i is
    [(1 - d) F[i s] + F[i s + 1] + ... + F[i s + s - 1] + d F[i s + s]] / s, with d the
    fraction of the first subcell outside the pixel (linear in the centre).

    pc: (B, 7) parameters; pixel [i, j] has centre (origin[0] + i, origin[1] + j)."""
    s = int(oversample)
    ny, nx = shape

    def lattice(cen, o, n):
        a = (o - 0.5 - cen) * s            # first pixel edge, in subcells from the centre
        m0 = np.floor(a)
        d = a - m0                          # in [0, 1); dd/dcen = -s
        rel = (m0[:, None] + np.arange(n * s + 1)[None, :] + 0.5) / s
        return rel, d

    rx, ddx = lattice(pc[:, 0], origin[1], nx)
    ry, ddy = lattice(pc[:, 1], origin[0], ny)
    c = _Comp(pc, 2)
    f, g = c.eval(rx[:, None, :], ry[:, :, None], grad)    # (B, NY, NX), (5, B, NY, NX)
    dx_ = ddx[:, None, None]
    dy_ = ddy[:, None, None]

    def bin_x(F):
        full = F[..., : nx * s].reshape(F.shape[:-1] + (nx, s)).sum(-1)
        return (full - dx_ * F[..., 0: nx * s: s] + dx_ * F[..., s::s]) / s

    def bin_y(F):
        full = F[..., : ny * s, :].reshape(F.shape[:-2] + (ny, s, F.shape[-1])).sum(-2)
        return (full - dy_ * F[..., 0: ny * s: s, :] + dy_ * F[..., s::s, :]) / s

    fx = bin_x(f)                                            # (B, NY, nx)
    img = bin_y(fx)
    if not grad:
        return img, None
    jac = np.empty((pc.shape[0], 7, ny, nx))
    jac[:, 0] = bin_y(f[..., 0: nx * s: s] - f[..., s::s])     # d/dx0 = (F[is] - F[is+s]), via dd/dx0 = -s
    jac[:, 1] = fx[..., 0: ny * s: s, :] - fx[..., s::s, :]
    jac[:, 2:] = np.moveaxis(bin_y(bin_x(g)), 0, 1)
    return img, jac


def render_sersic(shape, x0, y0, flux, r_e, n, q, theta, origin=(0, 0), oversample=5):
    """One subsampled Sersic image (flux per pixel; sums to ~`flux` for a large grid)."""
    pc = np.array([[x0, y0, np.log10(flux), np.log10(r_e), n, q, theta]], dtype=float)
    return _render(pc, shape, origin, False, oversample)[0][0]


class _Problem:
    """Batched model, residuals and Jacobian for B images of one shape."""

    def __init__(self, shape, shared_center, psf, oversample):
        self.shape, self.shared, self.oversample = shape, shared_center, oversample
        self.n_c = 2 if shared_center else 4
        self.P = self.n_c + 10
        if psf is not None:
            psf = np.asarray(psf, float)
            psf = psf / psf.sum()
            self.pad = (psf.shape[0] // 2, psf.shape[1] // 2)
            fy, fx = shape[0] + 2 * self.pad[0], shape[1] + 2 * self.pad[1]
            self.fft_shape = (fy + psf.shape[0] - 1, fx + psf.shape[1] - 1)
            self.psf_hat = np.fft.rfft2(psf, self.fft_shape)
            self.psf_shape = psf.shape
        else:
            self.pad, self.psf_hat = (0, 0), None

    def comp_params(self, p, k):
        """(B, 7) parameters of component k from the packed (B, P) vector."""
        cen = p[:, 0:2] if self.shared else p[:, 2 * k: 2 * k + 2]
        return np.concatenate([cen, p[:, self.n_c + 5 * k: self.n_c + 5 * k + 5]], axis=1)

    def _convolve(self, a):
        """'valid' convolution of (..., fy, fx) with the PSF -> (..., ny, nx)."""
        if self.psf_hat is None:
            return a
        full = np.fft.irfft2(np.fft.rfft2(a, self.fft_shape) * self.psf_hat, self.fft_shape)
        oy, ox = self.psf_shape[0] - 1, self.psf_shape[1] - 1
        return full[..., oy: oy + self.shape[0], ox: ox + self.shape[1]]

    def to_p(self, z):
        """Fit coordinates z -> model parameters p: n = exp(z), q = exp(z) (q > 1 is the
        same profile rotated by 90 deg, folded at the end)."""
        p = z.copy()
        for k in range(2):
            o = self.n_c + 5 * k
            p[:, o + 2: o + 4] = np.exp(z[:, o + 2: o + 4])
        return p

    def to_z(self, p):
        z = np.array(p, dtype=float, copy=True)
        for k in range(2):
            o = self.n_c + 5 * k
            z[..., o + 2: o + 4] = np.log(z[..., o + 2: o + 4])
        return z

    def bounds_z(self):
        """Box bounds of the fit coordinates (centres, log flux, theta unbounded)."""
        ny, nx = self.shape
        lo = np.full(self.P, -np.inf)
        hi = np.full(self.P, np.inf)
        for k in range(2):
            o = self.n_c + 5 * k
            lo[o + 1], hi[o + 1] = -1.5, np.log10(2 * max(ny, nx))
            lo[o + 2], hi[o + 2] = np.log(N_RANGE[0]), np.log(N_RANGE[1])
            lo[o + 3], hi[o + 3] = np.log(Q_RANGE[0]), np.log(Q_RANGE[1])
        return lo, hi

    def fold_z(self, z):
        """Same profiles with q <= 1: q -> 1/q, r_e -> r_e q, theta -> theta + 90 deg."""
        z = np.array(z, dtype=float, copy=True)
        for k in range(2):
            o = self.n_c + 5 * k
            flip = z[..., o + 3] > 0
            z[..., o + 1] = np.where(flip, z[..., o + 1] + z[..., o + 3] / LN10, z[..., o + 1])
            z[..., o + 4] = np.where(flip, z[..., o + 4] + np.pi / 2, z[..., o + 4])
            z[..., o + 3] = -np.abs(z[..., o + 3])
        return z

    def model_z(self, z, grad):
        p = self.to_p(z)
        m, J = self.model(p, grad)
        if grad:
            for k in range(2):
                o = self.n_c + 5 * k
                J[:, o + 2: o + 4] *= p[:, o + 2: o + 4][:, :, None, None]
        return m, J

    def model(self, p, grad):
        padded = (self.shape[0] + 2 * self.pad[0], self.shape[1] + 2 * self.pad[1])
        origin = (-self.pad[0], -self.pad[1])
        B = p.shape[0]
        img = np.zeros((B,) + padded)
        jac = np.zeros((B, self.P) + padded) if grad else None
        for k in range(2):
            ik, jk = _render(self.comp_params(p, k), padded, origin, grad, self.oversample)
            img += ik
            if grad:
                cen = slice(0, 2) if self.shared else slice(2 * k, 2 * k + 2)
                jac[:, cen] += jk[:, 0:2]
                jac[:, self.n_c + 5 * k: self.n_c + 5 * k + 5] = jk[:, 2:]
        img = self._convolve(img)
        if grad:
            jac = self._convolve(jac)
        return img, jac


def _lm(prob, p, data, w, max_iter, ftol, xtol):
    """Batched Levenberg-Marquardt in the fit coordinates z (= p here) with box bounds:
    a parameter on a bound whose gradient points outwards is held for that step
    (active set), the others take the damped Gauss-Newton step, clipped to the box.
    Stops an image when the actual or predicted relative cost reduction < ftol or
    the step < xtol (relative), as scipy's least_squares. Returns z, cost, converged, iterations."""
    lo, hi = prob.bounds_z()
    p = np.clip(p, lo, hi)
    B, P = p.shape
    N = data[0].size
    wf = w.reshape(B, N)

    def evaluate(pp, idx):
        with np.errstate(all="ignore"):  # extreme trial steps overflow; they are rejected
            m, J = prob.model_z(pp, True)
        r = (m.reshape(len(idx), N) - data[idx].reshape(len(idx), N)) * wf[idx]
        return r, J.reshape(len(idx), P, N) * wf[idx, None, :]

    r, J = evaluate(p, np.arange(B))
    cost = 0.5 * (r * r).sum(1)
    lam = np.full(B, 1e-3)
    done = np.zeros(B, bool)
    n_iter = np.zeros(B, int)
    for _ in range(max_iter):
        act = np.flatnonzero(~done)
        if act.size == 0:
            break
        Ja, ra = J[act], r[act]
        A = np.einsum("bpn,bqn->bpq", Ja, Ja)
        g = np.einsum("bpn,bn->bp", Ja, ra)
        pa = p[act]
        held = ((pa <= lo) & (g > 0)) | ((pa >= hi) & (g < 0))
        free = ~held
        A = A * (free[:, :, None] & free[:, None, :]) + np.eye(P)[None] * held[:, :, None]
        g = np.where(free, g, 0.0)
        d = np.diagonal(A, axis1=1, axis2=2)
        scale = np.maximum(d, 1e-12 * d.max(axis=1, keepdims=True) + 1e-300)
        M = A + (lam[act, None, None] * np.eye(P)[None]) * scale[:, :, None]
        step = -np.linalg.solve(M, g[..., None])[..., 0]
        pred = -(np.einsum("bp,bp->b", g, step)
                 + 0.5 * np.einsum("bp,bpq,bq->b", step, A, step)) / np.maximum(cost[act], 1e-300)
        trial = np.clip(pa + step, lo, hi)
        rt, Jt = evaluate(trial, act)
        ct = 0.5 * (rt * rt).sum(1)
        ok = np.isfinite(ct) & (ct < cost[act])
        n_iter[act] += 1
        gain = (cost[act] - ct) / np.maximum(cost[act], 1e-300)
        dstep = np.abs(trial - p[act]).max(1) / (np.abs(p[act]).max(1) + xtol)
        a_ok = act[ok]
        p[a_ok], r[a_ok], J[a_ok], cost[a_ok] = trial[ok], rt[ok], Jt[ok], ct[ok]
        lam[a_ok] = np.maximum(lam[a_ok] / 10.0, 1e-12)
        lam[act[~ok]] *= 10.0
        conv = (ok & ((gain < ftol) | (dstep < xtol))) | (pred < ftol) | (lam[act] > 1e12)
        done[act[conv]] = True
    return p, cost, done, n_iter


def _moment_start(image, good, shared_center):
    """Starts from image moments and peaks: concentric compact + extended, and
    (separate centres) one component on each of the two brightest peaks."""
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
    q = float(np.clip(np.sqrt(max(lam[0], 1e-6) / max(lam[1], 1e-6)), 0.1, 1.0))
    th = float(np.arctan2(vec[1, 1], vec[0, 1]))
    r = float(np.sqrt(max(lam[1], 0.25)))
    lf = np.log10(max(np.where(good, image, 0).sum(), 1e-30) / 2)
    comp = lambda re, n: [lf, np.log10(max(re, 0.3)), n, q, th]
    starts = []
    cen = [x0, y0] if shared_center else [x0, y0, x0, y0]
    starts.append(cen + comp(0.3 * r, 3.0) + comp(1.2 * r, 1.0))
    if not shared_center:
        sm = gaussian_filter(np.where(good, image, 0.0), 1.0)
        peaks = np.argwhere((sm == maximum_filter(sm, size=3)) & good)
        peaks = peaks[np.argsort(sm[tuple(peaks.T)])[::-1]]
        if len(peaks) >= 2:
            (ya, xa), (yb, xb) = peaks[0], peaks[1]
            sep = np.hypot(ya - yb, xa - xb)
            starts.append([xa, ya, xb, yb] + comp(0.5 * sep, 1.0) + comp(0.5 * sep, 1.0))
    return np.array(starts, dtype=float)


def fit_two_sersic(images, mask=None, sigma=None, psf=None, shared_center=False,
                   reference="mean", init=None, batch_size=64, max_iter=200,
                   ftol=1e-8, xtol=1e-8, oversample=5, return_models=False,
                   progress=True):
    """Fit two subsampled Sersic components to each image of a set.

    A reference image (default: the mean of the set) is fitted first from several
    starts (concentric compact + extended; with separate centres also one
    component per brightest peak; plus ``init``); every image then starts from
    the reference fit, which keeps the component labels the same across the set
    (component 1 = the more compact one in the reference fit).

    Parameters
    ----------
    images : (ny, nx) array, (N, ny, nx) array or list of equal-shape 2-D arrays
    mask : bool (True = excluded), (ny, nx) shared or (N, ny, nx); optional
    sigma : per-pixel uncertainty, (ny, nx) shared or (N, ny, nx); optional
        (unweighted least squares without it; ``chi2`` is then a sum of squares)
    psf : 2-D PSF on the image pixel scale (normalized here); optional. The
        subsampled model is convolved with it on a grid padded by the PSF
        half-size, so flux scattered in from outside the image is included.
    shared_center : one centre for both components; default False (two centres)
    reference : "mean", "median", an index into ``images``, or a 2-D image
    init : optional dict with the per-component keys of the output (flux_1, r_e_1,
        n_1, q_1, theta_1, x0_1/y0_1 or x0/y0, same for _2), an extra start
    batch_size : images fitted together (memory ~ batch_size x 8 x pixels x oversample^2 x 8 B)
    max_iter, ftol, xtol : Levenberg-Marquardt stop (scipy least_squares defaults)
    oversample : subpixels per pixel axis (pixel value = mean over the subgrid; the
        subgrid is anchored on each component's centre, see `_render`)
    return_models : add the best-fit model images under ``"model"``
    progress : tqdm progress bar over the images

    Returns
    -------
    dict of lists, one entry per image: ``flux_i, I_e_i, r_e_i, n_i, q_i, ellip_i,
    theta_i`` (i = 1, 2); ``x0, y0`` or ``x0_i, y0_i``; ``frac_1`` = flux_1 / total;
    ``flux_total``; ``chi2``; ``success`` (LM converged); ``n_iter``. Lengths in
    pixels along the major axis, q = b/a, pixel centres at integer coordinates,
    theta in radians counter-clockwise from +x (axis 1), folded to [-pi/2, pi/2)
    (the mock's PA from +y towards -x is theta - pi/2).
    """
    if isinstance(images, np.ndarray) and images.ndim == 2:
        images = images[None]
    images = np.asarray(images, dtype=float)
    if images.ndim != 3:
        raise ValueError("images must be one 2-D image or a stack/list of equal-shape images")
    N_img, ny, nx = images.shape
    shape = (ny, nx)

    def per_image(a, dtype):
        if a is None:
            return None
        a = np.asarray(a, dtype=dtype)
        return np.broadcast_to(a, images.shape) if a.ndim == 2 else a

    masks, sigmas = per_image(mask, bool), per_image(sigma, float)
    good = np.isfinite(images)
    if masks is not None:
        good &= ~masks
    if sigmas is not None:
        good &= np.isfinite(sigmas) & (sigmas > 0)
        weights = np.where(good, 1.0 / np.where(good, sigmas, 1.0), 0.0)
    else:
        weights = good.astype(float)
    if not good.reshape(N_img, -1).any(1).all():
        raise ValueError("an image has no usable pixels")
    data = np.where(good, images, 0.0)

    prob = _Problem(shape, shared_center, psf, oversample)
    n_c = prob.n_c

    # reference fit from several starts (one batch)
    if isinstance(reference, str):
        with warnings.catch_warnings():  # pixels masked in every image -> NaN, excluded below
            warnings.simplefilter("ignore", RuntimeWarning)
            ref = {"mean": np.nanmean, "median": np.nanmedian}[reference](
                np.where(good, images, np.nan), axis=0)
        ref_good = np.isfinite(ref)
        ref_w = weights.mean(0) * ref_good
    elif np.ndim(reference) == 0:
        ref, ref_good, ref_w = images[reference], good[reference], weights[reference]
    else:
        ref = np.asarray(reference, float)
        ref_good = np.isfinite(ref) & good.all(0)
        ref_w = weights.mean(0) * ref_good
    ref = np.where(ref_good, ref, 0.0)
    starts = _moment_start(ref, ref_good, shared_center)
    if init is not None:
        cen = ([init["x0"], init["y0"]] if shared_center
               else [init["x0_1"], init["y0_1"], init["x0_2"], init["y0_2"]])
        comps = sum(([np.log10(init[f"flux_{i}"]), np.log10(init[f"r_e_{i}"]), init[f"n_{i}"],
                      init[f"q_{i}"], init[f"theta_{i}"]] for i in (1, 2)), [])
        starts = np.vstack([starts, np.array(cen + comps, float)])
    starts = prob.to_z(starts)
    S = len(starts)
    p_ref, c_ref, _, _ = _lm(prob, starts.copy(), np.broadcast_to(ref, (S,) + shape),
                             np.broadcast_to(ref_w, (S,) + shape), max_iter, ftol, xtol)
    p0 = prob.fold_z(p_ref[np.nanargmin(c_ref)])
    # label components by r_e in the reference fit (component 1 = more compact)
    if p0[n_c + 1] > p0[n_c + 6]:
        p0[n_c:] = np.concatenate([p0[n_c + 5:], p0[n_c: n_c + 5]])
        if not shared_center:
            p0[:4] = np.concatenate([p0[2:4], p0[0:2]])

    # every image from the reference fit, in batches
    P_all = np.empty((N_img, prob.P))
    cost_all = np.empty(N_img)
    conv_all = np.empty(N_img, bool)
    it_all = np.empty(N_img, int)
    with tqdm(total=N_img, desc="two-Sersic fits", disable=not progress) as bar:
        for s in range(0, N_img, batch_size):
            sl = slice(s, min(s + batch_size, N_img))
            B = sl.stop - sl.start
            p, c, conv, it = _lm(prob, np.tile(p0, (B, 1)), data[sl], weights[sl],
                                 max_iter, ftol, xtol)
            P_all[sl], cost_all[sl], conv_all[sl], it_all[sl] = p, c, conv, it
            bar.update(B)

    P_all = prob.to_p(prob.fold_z(P_all))
    out = {}
    for i in (1, 2):
        pc = prob.comp_params(P_all, i - 1)
        f, re, n, q, th = 10 ** pc[:, 2], 10 ** pc[:, 3], pc[:, 4], pc[:, 5], pc[:, 6]
        b = gammaincinv(2 * n, 0.5)
        ie = np.exp(np.log(f) - np.log(2 * np.pi * q * re**2 * n) - b + 2 * n * np.log(b)
                    - gammaln(2 * n))
        out.update({f"flux_{i}": f, f"I_e_{i}": ie, f"r_e_{i}": re, f"n_{i}": n, f"q_{i}": q,
                    f"ellip_{i}": 1 - q, f"theta_{i}": (th + np.pi / 2) % np.pi - np.pi / 2})
        if not shared_center:
            out[f"x0_{i}"], out[f"y0_{i}"] = pc[:, 0], pc[:, 1]
    if shared_center:
        out["x0"], out["y0"] = P_all[:, 0], P_all[:, 1]
    out["flux_total"] = out["flux_1"] + out["flux_2"]
    out["frac_1"] = out["flux_1"] / out["flux_total"]
    out["chi2"] = 2 * cost_all
    out = {k: [float(x) for x in v] for k, v in out.items()}
    out["success"] = [bool(x) for x in conv_all]
    out["n_iter"] = [int(x) for x in it_all]
    if return_models:
        models = np.concatenate([prob.model(P_all[s: s + batch_size], False)[0]
                                 for s in range(0, N_img, batch_size)])
        out["model"] = list(models)
    return out
