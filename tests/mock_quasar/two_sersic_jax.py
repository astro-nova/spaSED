"""JAX version of two_sersic.py: the same model, fit and API, batched on the GPU.

Same centre-anchored subsampling and box-bounded Levenberg-Marquardt as the numpy
version; here one image's whole LM loop is a ``lax.while_loop``, vmapped over a
batch and jitted, so a chunk of images runs on the device without host round
trips. The Jacobian is ``jax.jacfwd`` of each component's render (7 tangents).

Precision follows JAX's default float: float32 unless ``jax_enable_x64`` is set
before import. In float32, ``ftol``/``xtol`` below 10 x machine epsilon are raised
to it (relative cost changes below ~1e-6 are rounding), and the normal-equation
products use ``Precision.HIGHEST`` (no TF32 on Ampere+ GPUs).
Compiled functions are cached per configuration (shape, centre mode, PSF,
oversample, LM settings, float type); each new batch size compiles once more.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.scipy.special import gammainc, gammaln
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.special import gammaincinv as _np_gammaincinv
from scipy.special import gammaln as _np_gammaln
from tqdm.auto import tqdm

LN10 = float(np.log(10.0))
N_RANGE = (0.3, 8.0)   # Sersic index bounds (as two_sersic.py and fit_sersic_2d)
Q_RANGE = (0.05, 20.0)  # axis-ratio bounds; q > 1 = rotated by 90 deg, so q_folded >= 0.05
_HIGHEST = lax.Precision.HIGHEST


# ---------------------------------------------------------------- b_n(n), exact, differentiable

@jax.custom_jvp
def b_n(n):
    """b_n with P(2n, b_n) = 1/2 (exact to rounding): Ciotti & Bertin (1999) series
    (MacArthur et al. 2003 polynomial below n = 0.36) refined by Newton steps."""
    a = 2.0 * n
    # float constants: a Python int > 2^31 times a traced array overflows JAX's int32
    x_cb = (2.0 * n - 1.0 / 3.0 + 4.0 / (405.0 * n) + 46.0 / (25515.0 * n**2)
            + 131.0 / (1148175.0 * n**3) - 2194697.0 / (30690717750.0 * n**4))
    x_ma = 0.01945 - 0.8902 * n + 10.95 * n**2 - 19.67 * n**3 + 13.43 * n**4
    x0 = jnp.where(n > 0.36, x_cb, jnp.maximum(x_ma, 1e-3))

    def newton(_, x):
        pdf = jnp.exp((a - 1) * jnp.log(x) - x - gammaln(a))
        x_new = x - (gammainc(a, x) - 0.5) / pdf
        return jnp.where(x_new > 0, x_new, 0.5 * x)

    return lax.fori_loop(0, 8, newton, x0)


def _dP_da(a, x):
    """d/da of the regularized lower incomplete gamma P(a, x)."""
    grad_a = getattr(lax, "igamma_grad_a", None)
    if grad_a is not None:
        return grad_a(a, x)
    h = 1e-3 * a  # fallback: central difference
    return (gammainc(a + h, x) - gammainc(a - h, x)) / (2 * h)


@b_n.defjvp
def _b_n_jvp(primals, tangents):
    (n,), (dn,) = primals, tangents
    b = b_n(n)
    a = 2.0 * n
    dP_dx = jnp.exp((a - 1) * jnp.log(b) - b - gammaln(a))
    return b, -2.0 * _dP_da(a, b) / dP_dx * dn  # implicit: dP/da da + dP/dx db = 0


# ---------------------------------------------------------------- rendering (one image)

def _render_one(pc, shape, origin, s):
    """One component on the (ny, nx) grid: mean over s x s subcells per pixel on a lattice
    anchored at the centre (a subcell corner), edge subcells shared by area; see
    two_sersic._render. pc = (x0, y0, log10 flux, log10 r_e, n, q, theta)."""
    ny, nx = shape
    x0, y0, lf, lre, n, q, th = (pc[i] for i in range(7))

    def lattice(cen, o, npx):
        a = (o - 0.5 - cen) * s          # first pixel edge in subcells from the centre
        m0 = jnp.floor(a)                 # no gradient: the samples move with the centre
        d = a - m0                        # fraction of subcell 0 outside the pixel; dd/dcen = -s
        rel = (m0 + jnp.arange(npx * s + 1, dtype=pc.dtype) + 0.5) / s
        return rel, d

    rx, dx = lattice(x0, origin[1], nx)
    ry, dy = lattice(y0, origin[0], ny)
    re = 10.0**lre
    b = b_n(n)
    log_ie = lf * LN10 - jnp.log(2 * jnp.pi * q * re**2 * n) - b + 2 * n * jnp.log(b) - gammaln(2 * n)
    c, sn = jnp.cos(th), jnp.sin(th)
    X, Y = rx[None, :], ry[:, None]
    xr = X * c + Y * sn
    yr = -X * sn + Y * c
    r = jnp.sqrt(xr**2 + (yr / q) ** 2)   # > 0: samples sit at half-subcell offsets
    f = jnp.exp(log_ie + b - b * jnp.exp(jnp.log(r / re) / n))
    full = f[:, : nx * s].reshape(ny * s + 1, nx, s).sum(-1)
    fx = (full - dx * f[:, 0: nx * s: s] + dx * f[:, s::s]) / s
    full = fx[: ny * s].reshape(ny, s, nx).sum(1)
    return (full - dy * fx[0: ny * s: s] + dy * fx[s::s]) / s


def render_sersic(shape, x0, y0, flux, r_e, n, q, theta, origin=(0, 0), oversample=5):
    """One subsampled Sersic image (as two_sersic.render_sersic), returned as numpy."""
    dtype = jnp.zeros(()).dtype
    pc = jnp.asarray([x0, y0, np.log10(flux), np.log10(r_e), n, q, theta], dtype=dtype)
    return np.asarray(_render_one(pc, tuple(shape), tuple(origin), int(oversample)))


# ---------------------------------------------------------------- model + LM (one image, then vmapped)

class _Spec:
    """Static description of a fit: grid, centre mode, PSF, oversampling."""

    def __init__(self, shape, shared_center, psf, oversample, dtype):
        self.shape, self.shared, self.s, self.dtype = tuple(shape), shared_center, int(oversample), dtype
        self.n_c = 2 if shared_center else 4
        self.P = self.n_c + 10
        if psf is not None:
            psf = np.asarray(psf, float)
            psf = psf / psf.sum()
            self.pad = (psf.shape[0] // 2, psf.shape[1] // 2)
            fy, fx = shape[0] + 2 * self.pad[0], shape[1] + 2 * self.pad[1]
            self.fft_shape = (fy + psf.shape[0] - 1, fx + psf.shape[1] - 1)
            self.psf_hat = np.fft.rfft2(psf, self.fft_shape)
            self.crop = (psf.shape[0] - 1, psf.shape[1] - 1)
        else:
            self.pad, self.psf_hat = (0, 0), None
        self.padded = (shape[0] + 2 * self.pad[0], shape[1] + 2 * self.pad[1])
        self.origin = (-self.pad[0], -self.pad[1])

    # numpy-side coordinate helpers (same as two_sersic._Problem)
    def comp_params_np(self, p, k):
        cen = p[:, 0:2] if self.shared else p[:, 2 * k: 2 * k + 2]
        return np.concatenate([cen, p[:, self.n_c + 5 * k: self.n_c + 5 * k + 5]], axis=1)

    def to_p_np(self, z):
        p = np.array(z, dtype=float, copy=True)
        for k in range(2):
            o = self.n_c + 5 * k
            p[..., o + 2: o + 4] = np.exp(p[..., o + 2: o + 4])
        return p

    def to_z_np(self, p):
        z = np.array(p, dtype=float, copy=True)
        for k in range(2):
            o = self.n_c + 5 * k
            z[..., o + 2: o + 4] = np.log(z[..., o + 2: o + 4])
        return z

    def fold_z_np(self, z):
        """Same profiles with q <= 1: q -> 1/q, r_e -> r_e q, theta -> theta + 90 deg."""
        z = np.array(z, dtype=float, copy=True)
        for k in range(2):
            o = self.n_c + 5 * k
            flip = z[..., o + 3] > 0
            z[..., o + 1] = np.where(flip, z[..., o + 1] + z[..., o + 3] / np.log(10), z[..., o + 1])
            z[..., o + 4] = np.where(flip, z[..., o + 4] + np.pi / 2, z[..., o + 4])
            z[..., o + 3] = -np.abs(z[..., o + 3])
        return z

    def bounds_z(self):
        ny, nx = self.shape
        lo, hi = np.full(self.P, -np.inf), np.full(self.P, np.inf)
        for k in range(2):
            o = self.n_c + 5 * k
            lo[o + 1], hi[o + 1] = -1.5, np.log10(2 * max(ny, nx))
            lo[o + 2], hi[o + 2] = np.log(N_RANGE[0]), np.log(N_RANGE[1])
            lo[o + 3], hi[o + 3] = np.log(Q_RANGE[0]), np.log(Q_RANGE[1])
        return lo, hi


def _make_model(spec):
    """Single-image model(z) -> (ny, nx) and model_jac(z) -> ((ny, nx), (ny, nx, P))."""
    n_c, P = spec.n_c, spec.P
    psf_hat = None if spec.psf_hat is None else jnp.asarray(spec.psf_hat)

    def render(pc):
        return _render_one(pc, spec.padded, spec.origin, spec.s)

    def render_aux(pc):
        v = render(pc)
        return v, v

    jrender = jax.jacfwd(render_aux, has_aux=True)

    def comp_params(p, k):
        cen = p[0:2] if spec.shared else p[2 * k: 2 * k + 2]
        return jnp.concatenate([cen, p[n_c + 5 * k: n_c + 5 * k + 5]])

    def to_p(z):
        for k in range(2):
            o = n_c + 5 * k
            z = z.at[o + 2: o + 4].set(jnp.exp(z[o + 2: o + 4]))
        return z

    def conv(a):
        if psf_hat is None:
            return a
        ph = psf_hat if a.ndim == 2 else psf_hat[..., None]
        full = jnp.fft.irfft2(jnp.fft.rfft2(a, s=spec.fft_shape, axes=(0, 1)) * ph,
                              s=spec.fft_shape, axes=(0, 1))
        oy, ox = spec.crop
        return full[oy: oy + spec.shape[0], ox: ox + spec.shape[1]].astype(a.dtype)

    def model(z):
        p = to_p(z)
        return conv(sum(render(comp_params(p, k)) for k in range(2)))

    def model_jac(z):
        p = to_p(z)
        img = jnp.zeros(spec.padded, z.dtype)
        J = jnp.zeros(spec.padded + (P,), z.dtype)
        for k in range(2):
            jk, ik = jrender(comp_params(p, k))            # (ny', nx', 7), (ny', nx')
            img = img + ik
            c0 = 0 if spec.shared else 2 * k
            J = J.at[..., c0: c0 + 2].add(jk[..., 0:2])
            J = J.at[..., n_c + 5 * k: n_c + 5 * k + 5].set(jk[..., 2:])
        chain = jnp.ones(P, z.dtype)                        # n = exp(z), q = exp(z)
        for k in range(2):
            o = n_c + 5 * k
            chain = chain.at[o + 2: o + 4].set(p[o + 2: o + 4])
        return conv(img), conv(J * chain)

    return model, model_jac


def _make_lm(spec, model_jac, max_iter, ftol, xtol):
    """jit(vmap(lm)): lm(z0, data, w) -> (z, cost, converged, iterations) for one image."""
    P, dtype = spec.P, spec.dtype
    lo_np, hi_np = spec.bounds_z()
    lo, hi = jnp.asarray(lo_np, dtype), jnp.asarray(hi_np, dtype)
    tiny = jnp.finfo(dtype).tiny
    eps = float(jnp.finfo(dtype).eps)
    ftol, xtol = max(ftol, 10 * eps), max(xtol, 10 * eps)

    def resid(z, data, w):
        m, J = model_jac(z)
        return ((m - data) * w).ravel(), (J * w[..., None]).reshape(-1, P)

    def lm(z0, data, w):
        z0 = jnp.clip(z0, lo, hi)
        r, J = resid(z0, data, w)
        cost = 0.5 * jnp.dot(r, r, precision=_HIGHEST)
        state = (z0, r, J, cost, jnp.asarray(1e-3, dtype), jnp.asarray(0), jnp.asarray(False))

        def cond(st):
            return (~st[6]) & (st[5] < max_iter)

        def body(st):
            z, r, J, cost, lam, it, _ = st
            A = jnp.dot(J.T, J, precision=_HIGHEST)
            g = jnp.dot(J.T, r, precision=_HIGHEST)
            held = ((z <= lo) & (g > 0)) | ((z >= hi) & (g < 0))   # active bounds
            free = ~held
            A = A * (free[:, None] & free[None, :]) + jnp.diag(held.astype(dtype))
            g = jnp.where(free, g, 0.0)
            d = jnp.diag(A)
            scale = jnp.maximum(d, 1e-12 * d.max() + tiny)
            step = -jnp.linalg.solve(A + lam * jnp.diag(scale), g)
            pred = -(jnp.dot(g, step, precision=_HIGHEST)
                     + 0.5 * jnp.dot(step, jnp.dot(A, step, precision=_HIGHEST), precision=_HIGHEST)
                     ) / jnp.maximum(cost, tiny)
            trial = jnp.clip(z + step, lo, hi)
            rt, Jt = resid(trial, data, w)
            ct = 0.5 * jnp.dot(rt, rt, precision=_HIGHEST)
            ok = jnp.isfinite(ct) & (ct < cost)
            gain = (cost - ct) / jnp.maximum(cost, tiny)
            dstep = jnp.max(jnp.abs(trial - z)) / (jnp.max(jnp.abs(z)) + xtol)
            z = jnp.where(ok, trial, z)
            r = jnp.where(ok, rt, r)
            J = jnp.where(ok, Jt, J)
            cost = jnp.where(ok, ct, cost)
            lam = jnp.where(ok, jnp.maximum(lam / 10, 1e-12), lam * 10)
            conv = (ok & ((gain < ftol) | (dstep < xtol))) | (pred < ftol) | (lam > 1e12)
            return z, r, J, cost, lam, it + 1, conv

        z, _, _, cost, _, it, conv = lax.while_loop(cond, body, state)
        return z, cost, conv, it

    return jax.jit(jax.vmap(lm))


_CACHE = {}


def _compiled(shape, shared_center, psf, oversample, dtype, max_iter, ftol, xtol):
    """(spec, jit(vmap(model)), jit(vmap(lm))) for a configuration, built once."""
    psf_key = None if psf is None else (np.asarray(psf, float).shape, np.asarray(psf, float).tobytes())
    key = (tuple(shape), bool(shared_center), psf_key, int(oversample), str(dtype),
           int(max_iter), float(ftol), float(xtol))
    if key not in _CACHE:
        spec = _Spec(shape, shared_center, psf, oversample, dtype)
        model, model_jac = _make_model(spec)
        _CACHE[key] = (spec, jax.jit(jax.vmap(model)), _make_lm(spec, model_jac, max_iter, ftol, xtol))
    return _CACHE[key]


# ---------------------------------------------------------------- starts (numpy, as two_sersic.py)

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
    cen = [x0, y0] if shared_center else [x0, y0, x0, y0]
    starts = [cen + comp(0.3 * r, 3.0) + comp(1.2 * r, 1.0)]
    if not shared_center:
        sm = gaussian_filter(np.where(good, image, 0.0), 1.0)
        peaks = np.argwhere((sm == maximum_filter(sm, size=3)) & good)
        peaks = peaks[np.argsort(sm[tuple(peaks.T)])[::-1]]
        if len(peaks) >= 2:
            (ya, xa), (yb, xb) = peaks[0], peaks[1]
            sep = np.hypot(ya - yb, xa - xb)
            starts.append([xa, ya, xb, yb] + comp(0.5 * sep, 1.0) + comp(0.5 * sep, 1.0))
    return np.array(starts, dtype=float)


def _pad_to(a, B):
    """Pad axis 0 to length B by repeating the first entry."""
    if len(a) == B:
        return a
    return np.concatenate([a, np.repeat(a[:1], B - len(a), axis=0)])


# ---------------------------------------------------------------- public fit

def fit_two_sersic(images, mask=None, sigma=None, psf=None, shared_center=False,
                   reference="mean", init=None, batch_size=256, max_iter=200,
                   ftol=1e-8, xtol=1e-8, oversample=5, return_models=False,
                   progress=True):
    """Fit two subsampled Sersic components to each image of a set (JAX).

    Same model, starts, arguments and outputs as ``two_sersic.fit_two_sersic``:
    the reference image (default: the mean) is fitted from several starts, every
    image starts from the reference fit (component 1 = the more compact one there).

    batch_size : images per device call; every call has this shape (the last chunk
        and the reference starts are padded), so it compiles once. Memory per image
        ~ 2 x 7 x (ny s + 1)(nx s + 1) floats for the Jacobian sweep (+ PSF padding).
    Other parameters: see ``two_sersic.fit_two_sersic``. ``ftol``/``xtol`` are raised
    to 10 x machine epsilon in float32.

    Returns
    -------
    dict of lists, one entry per image: ``flux_i, I_e_i, r_e_i, n_i, q_i, ellip_i,
    theta_i`` (i = 1, 2); ``x0, y0`` or ``x0_i, y0_i``; ``frac_1``; ``flux_total``;
    ``chi2``; ``success``; ``n_iter`` (and ``model`` with ``return_models``).
    Conventions as in two_sersic.py (theta CCW from +x; the mock's PA = theta - pi/2).
    """
    if isinstance(images, np.ndarray) and images.ndim == 2:
        images = images[None]
    images = np.asarray(images, dtype=float)
    if images.ndim != 3:
        raise ValueError("images must be one 2-D image or a stack/list of equal-shape images")
    N_img, ny, nx = images.shape
    shape = (ny, nx)
    dtype = jnp.zeros(()).dtype

    def per_image(a, dt):
        if a is None:
            return None
        a = np.asarray(a, dtype=dt)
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

    spec, vmodel, lm = _compiled(shape, shared_center, psf, oversample, dtype, max_iter, ftol, xtol)

    # reference image and starts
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
    starts = spec.to_z_np(starts)
    S = len(starts)
    B = max(min(batch_size, N_img), S)  # one compiled shape for everything

    def run(z0, d, w):
        z, c, conv, it = lm(jnp.asarray(z0, dtype), jnp.asarray(d, dtype), jnp.asarray(w, dtype))
        return (np.asarray(z, float), np.asarray(c, float), np.asarray(conv), np.asarray(it))

    z_ref, c_ref, _, _ = run(_pad_to(starts, B), np.broadcast_to(ref, (B,) + shape),
                             np.broadcast_to(ref_w, (B,) + shape))
    c_ref = np.where(np.isfinite(c_ref[:S]), c_ref[:S], np.inf)
    n_c = spec.n_c
    p0 = spec.fold_z_np(z_ref[np.argmin(c_ref)])
    if p0[n_c + 1] > p0[n_c + 6]:  # component 1 = more compact in the reference fit
        p0[n_c:] = np.concatenate([p0[n_c + 5:], p0[n_c: n_c + 5]])
        if not shared_center:
            p0[:4] = np.concatenate([p0[2:4], p0[0:2]])

    Z = np.empty((N_img, spec.P))
    cost_all = np.empty(N_img)
    conv_all = np.empty(N_img, bool)
    it_all = np.empty(N_img, int)
    with tqdm(total=N_img, desc="two-Sersic fits (JAX)", disable=not progress) as bar:
        for s0 in range(0, N_img, B):
            sl = slice(s0, min(s0 + B, N_img))
            m = sl.stop - sl.start
            z, c, conv, it = run(np.tile(p0, (B, 1)), _pad_to(data[sl], B), _pad_to(weights[sl], B))
            Z[sl], cost_all[sl], conv_all[sl], it_all[sl] = z[:m], c[:m], conv[:m], it[:m]
            bar.update(m)

    P_all = spec.to_p_np(spec.fold_z_np(Z))
    out = {}
    for i in (1, 2):
        pc = spec.comp_params_np(P_all, i - 1)
        f, re, n, q, th = 10 ** pc[:, 2], 10 ** pc[:, 3], pc[:, 4], pc[:, 5], pc[:, 6]
        b = _np_gammaincinv(2 * n, 0.5)
        ie = np.exp(np.log(f) - np.log(2 * np.pi * q * re**2 * n) - b + 2 * n * np.log(b)
                    - _np_gammaln(2 * n))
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
        models = []
        for s0 in range(0, N_img, B):
            m = min(s0 + B, N_img) - s0
            models.append(np.asarray(vmodel(jnp.asarray(_pad_to(Z[s0: s0 + B], B), dtype)))[:m])
        out["model"] = list(np.concatenate(models))
    return out
