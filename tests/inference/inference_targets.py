"""Known-answer targets for the inference tests: the linear-Gaussian grid target of tests/dev/test_scalable_metric.py,
built both as a :class:`spased.inference.target.Target` and as the development driver's target (the same functions),
so the two NRPT copies can be compared chain for chain."""
import numpy as np
import jax
import jax.numpy as jnp

KER = np.array([[0.05, 0.1, 0.05], [0.1, 0.4, 0.1], [0.05, 0.1, 0.05]])


def conv_same(img, ker):
    """``scipy.signal.convolve2d(img, ker, mode="same")`` without cuDNN: a copy of
    ``tests/dev/test_scalable_metric.conv_same`` (see there; history 2026-12-20)."""
    ker = np.asarray(ker, np.float64)
    (ka, kb), (n, m) = ker.shape, img.shape
    ca, cb = ka // 2, kb // 2
    xp = jnp.pad(img, ((ca, ka - 1 - ca), (cb, kb - 1 - cb)))
    out = jnp.zeros_like(img)
    for a in range(ka):
        for b in range(kb):
            if ker[a, b] != 0:
                out = out + float(ker[a, b]) * xp[ka - 1 - a:ka - 1 - a + n, kb - 1 - b:kb - 1 - b + m]
    return out


def _parts():
    """A 3 x 4 grid field x plus one shared offset s, uniform box prior; V = continuity + Gaussian data in two bands
    through a 3 x 3 PSF: band 0 sees x_p + s, band 1 sees s. At beta = 1 a proper Gaussian; the box is +-5 sd, so the
    Gaussian moments are exact."""
    from spased.inference import physical_kernel as pk
    from spased.inference import scalable_metric as sm
    ny, nx = 3, 4
    npx = ny * nx
    d = 1 + npx
    pix = (1 + np.arange(npx)).reshape(npx, 1)
    q = 4.0
    wts = jnp.asarray(np.random.default_rng(5).uniform(0.5, 2.0, (ny, nx)), jnp.float32)

    def phot(th):
        return jnp.stack([th[1:] + th[0], jnp.broadcast_to(th[0], (npx,))], axis=1)

    def L(img):
        return jnp.concatenate([(jnp.sqrt(wts) * conv_same(img[..., f], KER)
                                 * 3.0).ravel() for f in range(2)])

    cont = {"continuity": [{"name": "x", "idx": pix.reshape(ny, nx, 1), "prec": [q]}]}
    Qd = pk.continuity_dense(cont, d)
    J = np.asarray(jax.jacfwd(lambda th: L(phot(th).reshape(ny, nx, 2)))(jnp.zeros(d, jnp.float32)), np.float64)
    th_true = np.concatenate([[0.3], 0.2 * np.sin(np.arange(npx))])
    data = J @ th_true + 0.1 * np.random.default_rng(6).standard_normal(J.shape[0])
    Qj, dj = jnp.asarray(Qd, jnp.float32), jnp.asarray(data, jnp.float32)

    def V(th):
        r = L(phot(th).reshape(ny, nx, 2)) - dj
        return -0.5 * jnp.sum(r ** 2) - 0.5 * th @ Qj @ th

    Pm = Qd + J.T @ J
    mean = np.linalg.solve(Pm, J.T @ data)
    sd = np.sqrt(np.diag(np.linalg.inv(Pm)))
    lo, hi = mean - 5 * sd, mean + 5 * sd
    st = sm.make_structure((ny, nx), pix, [0], [q], d, pixel_phot=phot, apply_L=L, n_f=2, reach=(2, 2))
    D_ = np.zeros((2, d))
    D_[0, 0] = 1.0
    D_[1, 1:] = 1.0
    const = float(np.sum(np.log(hi - lo)))
    return dict(V=V, d=d, lo=lo, hi=hi, const=const, collective={"names": ["s", "x"], "directions": D_},
                metric_parts=dict(cont, weighted_predictions=lambda th: L(phot(th).reshape(ny, nx, 2)), structure=st),
                truth={"mean": mean, "sd": sd})


def _box32(p):
    """The box as the development target passes it (float32 arrays), so both drivers see the same walls."""
    return (np.asarray(jnp.asarray(p["lo"], jnp.float32), float), np.asarray(jnp.asarray(p["hi"], jnp.float32), float))


def linear_grid_target(tag="lin", quantities=False):
    """The pipeline's Target. ``quantities``: record two named quantities (the offset s and the field mean)."""
    from spased.inference.target import make_target
    p = _parts()
    lo, hi, const = p["lo"], p["hi"], p["const"]
    lo32, hi32 = _box32(p)
    qkw = {}
    if quantities:
        qkw = dict(quantity_fn=lambda th: np.stack([th[:, 0], th[:, 1:].mean(axis=1)], axis=1),
                   quantity_names=["offset", "field_mean"])
    t = make_target(p["V"], lambda rng, n: rng.uniform(lo, hi, size=(n, p["d"])), p["d"],
                    log_reference=lambda th: jnp.zeros((), th.dtype) - const, lo=lo32, hi=hi32,
                    collective=p["collective"], metric_parts=p["metric_parts"], fingerprint=tag, **qkw)
    t["truth"] = p["truth"]
    return t


def dev_linear_grid_target(tag="lin"):
    """The same target for the development driver (spased.dev.nrpt_physical)."""
    from spased.dev.smc_mutation import make_target
    p = _parts()
    lo, hi, const, d = p["lo"], p["hi"], p["const"], p["d"]
    band = {"to_u": lambda th: th, "to_theta": lambda u: u, "parts": lambda u: (jnp.zeros((), u.dtype), p["V"](u))}
    cfg = {"patterns": jnp.eye(d, dtype=jnp.float32), "n_per": 1, "width": jnp.asarray(0.5, jnp.float32),
           "max_steps": 8, "lo": jnp.asarray(lo, jnp.float32), "hi": jnp.asarray(hi, jnp.float32),
           "phys_log_ref": lambda th: jnp.zeros((), th.dtype) - const}
    t = make_target([band], p["V"], lambda rng, n: rng.uniform(lo, hi, size=(n, d)), d, fingerprint=tag,
                    slice_cfg=cfg, collective=p["collective"], metric_parts=dict(p["metric_parts"]))
    t["truth"] = p["truth"]
    return t
