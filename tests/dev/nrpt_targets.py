"""Known-answer targets for the NRPT step-rule screen (stage 2, review 2026-11-23). Not a test module (no test_
prefix); used by tests/dev and scripts/stiffness (formerly also scripts/archive/cells/nrpt_step_rules_screen.py).

``transition_target``: the 3 x 4 grid + shared offset of ``test_scalable_metric._linear_grid_target`` with a
two-component likelihood. Component 1 is the linear-Gaussian target's likelihood; component 2 sits at the shared
offset s + ``delta`` with ``c`` times the data precision (narrower) and a weight set so that its posterior occupancy
at beta = 1 is exactly ``p2``. Being narrower, its tempered weight rises steeply near the cold end: with well-separated
components the tempered log-odds is beta (log w2 + A2 - A1) - (log|P2| - log|P1|) / 2, a sharp transition close to
beta = 1 (``occupancy_at``; approximate where the box truncates the tempered components, i.e. at small beta). V
includes the continuity term, as in the linear target, and the box is +-5 sd around both components, so the beta = 1
mixture's occupancy, means and sds are exact (truncation ~6e-7 per coordinate).
"""
import numpy as np
import jax
import jax.numpy as jnp

from spased.dev import physical_kernel as pk
from spased.dev import scalable_metric as sm
from test_scalable_metric import KER


def transition_target(tag="nrpt_transition", c=3.0, delta=2.0, p2=0.3):
    from spased.dev.smc_mutation import make_target
    ny, nx = 3, 4
    npx = ny * nx
    d = 1 + npx
    pix = (1 + np.arange(npx)).reshape(npx, 1)
    q = 4.0
    ker = jnp.asarray(KER, jnp.float32)
    wts = jnp.asarray(np.random.default_rng(5).uniform(0.5, 2.0, (ny, nx)), jnp.float32)

    def phot(th):
        return jnp.stack([th[1:] + th[0], jnp.broadcast_to(th[0], (npx,))], axis=1)

    def Lop(img):
        return jnp.concatenate([(jnp.sqrt(wts) * jax.scipy.signal.convolve2d(img[..., f], ker, mode="same")
                                 * 3.0).ravel() for f in range(2)])

    cont = {"continuity": [{"name": "x", "idx": pix.reshape(ny, nx, 1), "prec": [q]}]}
    Qd = pk.continuity_dense(cont, d)
    J = np.asarray(jax.jacfwd(lambda th: Lop(phot(th).reshape(ny, nx, 2)))(jnp.zeros(d, jnp.float32)), np.float64)
    th1 = np.concatenate([[0.3], 0.2 * np.sin(np.arange(npx))])
    th2 = th1.copy()
    th2[0] += delta
    noise = 0.1 * np.random.default_rng(6).standard_normal(J.shape[0])
    datas = [J @ th1 + noise, J @ th2 + noise]
    cs = [1.0, float(c)]
    comps = []
    for ci, di in zip(cs, datas):
        P = Qd + ci ** 2 * J.T @ J
        b = ci ** 2 * J.T @ di
        m = np.linalg.solve(P, b)
        A = -0.5 * ci ** 2 * di @ di + 0.5 * b @ m
        comps.append({"P": P, "m": m, "cov": np.linalg.inv(P), "A": A, "logdet": np.linalg.slogdet(P)[1]})
    logZ0 = [cp["A"] + 0.5 * d * np.log(2 * np.pi) - 0.5 * cp["logdet"] for cp in comps]
    logw2 = float(np.log(p2 / (1.0 - p2)) - (logZ0[1] - logZ0[0]))
    pis = np.array([1.0 - p2, p2])
    mean = sum(pi * cp["m"] for pi, cp in zip(pis, comps))
    second = sum(pi * (cp["cov"] + np.outer(cp["m"], cp["m"])) for pi, cp in zip(pis, comps))
    sd = np.sqrt(np.diag(second - np.outer(mean, mean)))
    sds = [np.sqrt(np.diag(cp["cov"])) for cp in comps]
    sep = abs(comps[1]["m"][0] - comps[0]["m"][0])
    if sep < 10.0 * max(s_[0] for s_ in sds):
        raise ValueError(f"components not well separated in s ({sep:.3g} vs sd {max(s_[0] for s_ in sds):.3g})")
    lo = np.minimum(comps[0]["m"] - 5 * sds[0], comps[1]["m"] - 5 * sds[1])
    hi = np.maximum(comps[0]["m"] + 5 * sds[0], comps[1]["m"] + 5 * sds[1])
    log_box = float(np.sum(np.log(hi - lo)))
    log_Z = float(np.logaddexp(logZ0[0], logw2 + logZ0[1]) - log_box)
    s_split = 0.5 * (comps[0]["m"][0] + comps[1]["m"][0])
    Qj = jnp.asarray(Qd, jnp.float32)
    d1j, d2j = (jnp.asarray(x, jnp.float32) for x in datas)
    c2 = float(c) ** 2

    def V(th):
        pred = Lop(phot(th).reshape(ny, nx, 2))
        a1 = -0.5 * jnp.sum((pred - d1j) ** 2)
        a2 = logw2 - 0.5 * c2 * jnp.sum((pred - d2j) ** 2)
        return jnp.logaddexp(a1, a2) - 0.5 * th @ Qj @ th

    def occupancy_at(beta):
        """Component 2's tempered occupancy for well-separated components without box truncation (exact at 1)."""
        lo_ = beta * (logw2 + comps[1]["A"] - comps[0]["A"]) - 0.5 * (comps[1]["logdet"] - comps[0]["logdet"])
        return 1.0 / (1.0 + np.exp(-lo_))

    st = sm.make_structure((ny, nx), pix, [0], [q], d, pixel_phot=phot, apply_L=Lop, n_f=2, reach=(2, 2))
    band = {"to_u": lambda th: th, "to_theta": lambda u: u, "parts": lambda u: (jnp.zeros((), u.dtype), V(u))}
    cfg = {"patterns": jnp.eye(d, dtype=jnp.float32), "n_per": 1, "width": jnp.asarray(0.5, jnp.float32),
           "max_steps": 8, "lo": jnp.asarray(lo, jnp.float32), "hi": jnp.asarray(hi, jnp.float32),
           "phys_log_ref": lambda th: jnp.zeros((), th.dtype) - log_box}
    D_ = np.zeros((2, d))
    D_[0, 0] = 1.0
    D_[1, 1:] = 1.0
    # the metric's Gauss-Newton part uses component 1's (unit-precision) predictions: an approximation, which only
    # affects efficiency (the sampled target is V)
    t = make_target([band], V, lambda rng, n: rng.uniform(lo, hi, size=(n, d)), d, fingerprint=tag, slice_cfg=cfg,
                    collective={"names": ["s", "x"], "directions": D_},
                    metric_parts=dict(cont, weighted_predictions=lambda th: Lop(phot(th).reshape(ny, nx, 2)),
                                      structure=st))
    t["truth"] = {"log_Z": log_Z, "mean": mean, "sd": sd, "p2": float(p2), "s_split": float(s_split),
                  "component_means": [cp["m"] for cp in comps], "component_sds": sds,
                  "component_covs": [cp["cov"] for cp in comps], "logw2": logw2,
                  "occupancy_at": occupancy_at}
    return t


def component_two(theta, truth):
    """Indicator of component 2 (s above the midpoint of the two components' s means) for states (n, d)."""
    th = np.asarray(theta, np.float64)
    return (th[:, 0] > truth["s_split"]) == (truth["component_means"][1][0] > truth["component_means"][0][0])


def funnel_target(tag="nrpt_funnel", **spec_kw):
    """The bounded Gaussian funnel of todo/stiffness_remedy_design.md § 5.1 as an NRPT target (spec and exact
    reference in ``funnel_reference``): theta = (s, x), log q = -x^T Q x / 2 on the box with s uniform (exact draws:
    ``funnel_reference.prior_draws``), V = (log det P(s) - w(s) x^T x) / 2. The scalable metric sees the continuity
    precision and the weighted predictions sqrt(w(s)) x (Gauss-Newton curvature w(s) I on the map). ``t["truth"]``:
    the spec, ``reference_draws(rng, m)`` and the scoring ``summaries(theta)``."""
    from spased.dev.smc_mutation import make_target
    import funnel_reference as fr
    spec = fr.funnel_spec(**spec_kw)
    n = spec["n"]
    npx = n * n
    d = spec["d"]
    pix = (1 + np.arange(npx)).reshape(npx, 1)
    q = spec["q"]
    lam = jnp.asarray(spec["lam"], jnp.float32)
    Qj = jnp.asarray(spec["Q"], jnp.float32)
    w0, kap = float(spec["w0"]), float(spec["kappa"])

    def w(s):
        return w0 * jnp.exp(kap * s)

    def log_q(th):
        x = th[1:]
        return -0.5 * x @ Qj @ x

    def V(th):
        ws = w(th[0])
        x = th[1:]
        return 0.5 * jnp.sum(jnp.log(lam + ws)) - 0.5 * ws * jnp.sum(x * x)

    def phot(th):
        return (jnp.sqrt(w(th[0])) * th[1:]).reshape(npx, 1)

    def Lop(img):
        return img.ravel()

    cont = {"continuity": [{"name": "x", "idx": pix.reshape(n, n, 1), "prec": [q]}]}
    st = sm.make_structure((n, n), pix, [0], [q], d, pixel_phot=phot, apply_L=Lop, n_f=1, reach=(0, 0))
    band = {"to_u": lambda th: th, "to_theta": lambda u: u, "parts": lambda u: (log_q(u), V(u))}
    lo, hi = spec["lo"], spec["hi"]
    cfg = {"patterns": jnp.eye(d, dtype=jnp.float32), "n_per": 1, "width": jnp.asarray(0.5, jnp.float32),
           "max_steps": 8, "lo": jnp.asarray(lo, jnp.float32), "hi": jnp.asarray(hi, jnp.float32),
           "phys_log_ref": log_q}
    D_ = np.zeros((2, d))
    D_[0, 0] = 1.0
    D_[1, 1:] = 1.0
    t = make_target([band], V, lambda rng, m: fr.prior_draws(spec, rng, m), d, fingerprint=tag, slice_cfg=cfg,
                    collective={"names": ["s", "x"], "directions": D_},
                    metric_parts=dict(cont, weighted_predictions=lambda th: Lop(phot(th)), structure=st))
    t["truth"] = {"spec": spec, "reference_draws": lambda rng, m: fr.reference_draws(spec, rng, m),
                  "summaries": lambda th: fr.summaries(spec, th)}
    return t
