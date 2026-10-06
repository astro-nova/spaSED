"""
jax_pt_transport.py -- transport-assisted swaps for replica exchange
(experimental; stage 1: affine maps).

A plain swap moves a state from temperature ``beta_i`` to ``beta_j``
unchanged; when neighbouring tempered posteriors differ in location or
width, the moved state is atypical at its new temperature and the swap is
rejected. A transport swap maps it on the way: with a map ``T`` from slot
``i`` to slot ``j``, the pair ``(x, y)`` becomes ``(T^-1 y, T x)``, accepted
with the density ratio including the Jacobians (an involution, so exact for
any fixed ``T``; :func:`spased.fitting.jax_pt._make_transport_pairs`).

Maps come from one temperature-indexed family in a common coordinate system
``w`` (the sampling coordinates of one preconditioner band, the same for
every temperature, so no band boundary enters the family):

    A_beta(z) = m(beta) + diag(sig(beta)) (I + U (R(beta) - I) U^T) z,
    T_{i -> j} = A_{beta_j} o A_{beta_i}^-1,

``U`` a basis shared by all temperatures, ``R = expm(L / 2)`` symmetric
positive definite. With every ``m`` equal, ``sig = 1`` and ``L = 0`` the map
is the identity: the plain swap. The temperature dependence is a function of
``s(beta)``, the normalized cumulative plain-swap rejection of the fitting
round's ladder (finite at ``beta = 0``, interpolated in ``ln beta`` above the
first positive rung, linearly below), so the family is defined for any
ladder the respacing produces.

Fitting (:func:`fit_pt_transport`) uses the states each temperature slot
visited in a warmup round (``keep_warmup_states``), split in contiguous time
blocks: the first fits, the second selects the strength, the third (never
used for fitting or selection) evaluates. Per slot, from the fitting block
and the gradients of the slot's tempered density there:

- scale ``sig^2 = sqrt(Var w / Var g)`` per coordinate (exact for a
  Gaussian; uses the density, not only the draws);
- mean ``mean(w) + gamma sig^2 mean(g)``: the gradient term is a control
  variate (``E[g] = 0``; for a Gaussian with this diagonal covariance the
  estimate has no Monte Carlo error at all), its weight ``gamma`` selected;
- low rank: candidate directions from the pooled draws and gradients of all
  slots (diagonally scaled), one basis ``U`` for all temperatures (no
  per-slot eigenvectors, whose signs and rotations are arbitrary); per slot
  the covariance on ``U`` as the matrix geometric mean of the draws' and the
  inverse gradients' covariances, as ``L = logm``;

then every quantity is smoothed over the slots (second-difference penalty,
strength by generalized cross-validation) and shrunk toward the identity map
by ``alpha_mean`` (means toward their average) and ``alpha_scale`` (``ln
sig`` and ``L`` toward 0), chosen with ``gamma`` by the summed rejection over
the ladder's edges on the selection block (``alpha = 0``: plain swaps, always
a candidate). Held-out acceptance does not decide by itself whether
transport pays: that needs the integrated comparison in the sampler
(elapsed cost, physical change of accepted exchanges).
"""

import time

import numpy as np
import jax
import jax.numpy as jnp

from ..utils.jax_dtype import float_dtype as _float_dtype

__all__ = ["fit_pt_transport", "fit_scene_pt_transport", "evaluate_pt_transport",
           "transport_slot_arrays"]


# ---------------------------------------------------------------------------
# the family on a ladder
# ---------------------------------------------------------------------------

def _temperature_coordinate(betas_fit, s_fit, betas):
    """``s(beta)``: interpolated in ``ln beta`` from the fitting ladder's
    first positive rung on, linear in ``beta`` below it (``s(0) = 0``),
    clamped beyond the ends."""
    bf = np.asarray(betas_fit, dtype=float)
    sf = np.asarray(s_fit, dtype=float)
    b = np.asarray(betas, dtype=float)
    out = np.zeros_like(b)
    b1 = bf[1]
    lo = (b > 0) & (b < b1)
    out[lo] = sf[1] * b[lo] / b1
    hi = b >= b1
    out[hi] = np.interp(np.log(b[hi]), np.log(bf[1:]), sf[1:])
    return out


def _interp_rows(s, s_fit, Y):
    """Rows of ``Y`` (one per fitting slot) linearly interpolated at ``s``."""
    s_fit = np.asarray(s_fit, dtype=float)
    j = np.clip(np.searchsorted(s_fit, s, side="right"), 1, len(s_fit) - 1)
    t = np.clip((s - s_fit[j - 1]) / np.maximum(s_fit[j] - s_fit[j - 1], 1e-300), 0.0, 1.0)
    t = t.reshape((-1,) + (1,) * (Y.ndim - 1))
    return (1.0 - t) * Y[j - 1] + t * Y[j]


def _sym_fun(L, f):
    """``f`` of symmetric matrices (stacked on the leading axis)."""
    w, V = np.linalg.eigh(0.5 * (L + np.swapaxes(L, -1, -2)))
    return (V * f(w)[..., None, :]) @ np.swapaxes(V, -1, -2)


def transport_slot_arrays(family, betas):
    """Each slot's affine map on a ladder: ``m`` (N, d), ``sig`` (N, d), ``C``
    and ``Ci`` (N, r, r) with ``A(z) = m + sig * (z + U C U^T z)`` and
    ``(I + C)^-1 = I + Ci`` (float32)."""
    s = _temperature_coordinate(family["betas"], family["s"], betas)
    m_rows = (np.asarray(family["m_base"], dtype=np.float64)
              + float(family["gamma"]) * np.asarray(family["m_cv"], dtype=np.float64))
    m_ref = m_rows.mean(axis=0)
    m = m_ref + float(family["alpha_mean"]) * (_interp_rows(s, family["s"], m_rows) - m_ref)
    a_s = float(family["alpha_scale"])
    log_sig = a_s * _interp_rows(s, family["s"], np.asarray(family["log_sig"], dtype=np.float64))
    L_rows = np.asarray(family["L"], dtype=np.float64)
    r = L_rows.shape[-1]
    N = len(s)
    if r:
        L = a_s * _interp_rows(s, family["s"], L_rows)
        C = _sym_fun(L, lambda w: np.exp(0.5 * w)) - np.eye(r)
        Ci = _sym_fun(L, lambda w: np.exp(-0.5 * w)) - np.eye(r)
    else:
        C = Ci = np.zeros((N, 0, 0))
    return {"m": m.astype(np.float32), "sig": np.exp(log_sig).astype(np.float32),
            "C": C.astype(np.float32), "Ci": Ci.astype(np.float32)}


def _with(family, **kw):
    out = dict(family)
    out.update(kw)
    return out


# ---------------------------------------------------------------------------
# estimation helpers
# ---------------------------------------------------------------------------

_LAMS = np.logspace(-2, 5, 15)


def _whittaker_gcv(Y, lams=_LAMS):
    """Rows of ``Y`` (K, p) smoothed over the slot index with a
    second-difference penalty, one strength for all columns chosen by
    generalized cross-validation (eigenbasis of the penalty: cheap for any
    ``p``). Returns ``(smoothed, lam)``. Neighbouring slots share states
    through swaps, so their errors correlate and GCV tends to undersmooth;
    the shrinkage selected on held-out sweeps covers that."""
    Y = np.asarray(Y, dtype=np.float64)
    K = Y.shape[0]
    if K < 4:
        return Y.copy(), 0.0
    D = np.diff(np.eye(K), n=2, axis=0)
    e, Vd = np.linalg.eigh(D.T @ D)
    e = np.maximum(e, 0.0)
    flat = Y.reshape(K, -1)
    Yt = Vd.T @ flat
    nrm = np.sum(Yt ** 2, axis=1)
    best = None
    for lam in lams:
        h = 1.0 / (1.0 + lam * e)
        rss = float(np.sum((1.0 - h) ** 2 * nrm))
        g = K * rss / max(K - h.sum(), 1e-9) ** 2
        if best is None or g < best[0]:
            best = (g, float(lam))
    h = 1.0 / (1.0 + best[1] * e)
    return (Vd @ (h[:, None] * Yt)).reshape(Y.shape), best[1]


def _top_right_singular(Z, k, rng, iters=4):
    """Leading ``k`` right singular vectors of ``Z`` (n, d) by randomized
    subspace iteration (``d`` large, ``k`` small)."""
    n, d = Z.shape
    k = int(min(k, n, d))
    if k <= 0:
        return np.zeros((d, 0))
    Om = rng.standard_normal((d, min(d, k + 10)))
    Y = Z @ Om
    for _ in range(int(iters)):
        Y, _ = np.linalg.qr(Y)
        Y = Z @ (Z.T @ Y)
    Qn, _ = np.linalg.qr(Y)
    _, _, Vt = np.linalg.svd(Qn.T @ Z, full_matrices=False)
    return Vt[:k].T


def _geomean_log(Cx, Cg, w):
    """``logm`` of the matrix geometric mean of ``Cx`` and ``Cg^-1`` (the
    covariance solving ``S Cg S = Cx``; exact for a Gaussian on an invariant
    subspace), shrunk toward 0 by ``w`` in log space."""
    m = Cx.shape[0]
    Cx = Cx + 1e-10 * np.trace(Cx) / m * np.eye(m)
    Cg = Cg + 1e-10 * np.trace(Cg) / m * np.eye(m)
    wg, Vg = np.linalg.eigh(Cg)
    wg = np.maximum(wg, 1e-300)
    Ch, Cih = (Vg * np.sqrt(wg)) @ Vg.T, (Vg / np.sqrt(wg)) @ Vg.T
    wm, Vm = np.linalg.eigh(Ch @ Cx @ Ch)
    S = Cih @ ((Vm * np.sqrt(np.maximum(wm, 0.0))) @ Vm.T) @ Cih
    return w * _sym_fun(S, lambda x: np.log(np.maximum(x, 1e-300)))


def _batched(fn, args, bs):
    """``fn`` (jitted, vmapped over every argument) on host arrays in padded
    chunks of ``bs``; outputs concatenated as NumPy arrays."""
    n = args[0].shape[0]
    outs = None
    for a in range(0, n, bs):
        idx = np.arange(a, min(n, a + bs))
        pidx = np.concatenate([idx, np.full(bs - len(idx), idx[-1])])
        res = fn(*[x[pidx] for x in args])
        res = res if isinstance(res, tuple) else (res,)
        res = [np.asarray(r)[:len(idx)] for r in res]
        outs = [[r] for r in res] if outs is None else [o + [r] for o, r in zip(outs, res)]
    return [np.concatenate(o) for o in outs]


def _band_functions(target, c):
    """Jitted ``theta -> w`` and ``(w, beta) -> (ln pi_beta(w), gradient)`` of
    band ``c``, and the driver's transport pair function (shared with
    :func:`replica_exchange` through the target's compiled cache)."""
    from .jax_pt import _band_parts, _make_transport_pairs
    cache = target.setdefault("_compiled", {})
    band = target["bands"][c]
    key = ("transport_fit", c)
    if key not in cache:
        parts = _band_parts(band)

        def lp(w, b):
            a, v = parts(w)
            return a + b * v

        cache[key] = {"to_u": jax.jit(jax.vmap(band["to_u"])),
                      "vg": jax.jit(jax.vmap(jax.value_and_grad(lp)))}
    if ("transport", c) not in cache:
        cache[("transport", c)] = _make_transport_pairs(band)
    return cache[key], cache[("transport", c)]


def _edge_acceptance(family, pair_fn, X, betas, bs):
    """Transport-swap acceptance of every edge ``(k, k + 1)`` of the ladder
    ``betas`` at every kept sweep of ``X`` (n, N, d): (n, N - 1), and the
    mean ``min(0, ln r)``. The pairs are the states the slots held at the
    same sweep (what a swap there would have seen)."""
    dtype = _float_dtype()
    sl = transport_slot_arrays(family, betas)
    U = jnp.asarray(family["U"], dtype=dtype)
    n, N, d = X.shape
    t = np.repeat(np.arange(n), N - 1)
    k = np.tile(np.arange(N - 1), n)
    lr = np.empty(len(k))
    b = np.asarray(betas, dtype=np.float32)
    for a in range(0, len(k), bs):
        sel = np.arange(a, min(len(k), a + bs))
        p = np.concatenate([sel, np.full(bs - len(sel), sel[-1])])
        i, j, tt = k[p], k[p] + 1, t[p]
        r_, _, _ = pair_fn(X[tt, i], X[tt, j], sl["m"][i], sl["sig"][i], sl["C"][i],
                           sl["Ci"][i], sl["m"][j], sl["sig"][j], sl["C"][j], sl["Ci"][j],
                           b[i], b[j], U)
        lr[sel] = np.asarray(r_, dtype=np.float64)[:len(sel)]
    lr = np.where(np.isfinite(lr), lr, -np.inf)
    acc = np.exp(np.minimum(0.0, lr)).reshape(n, N - 1)
    return acc, float(np.mean(np.maximum(np.minimum(0.0, lr), -50.0)))


def evaluate_pt_transport(family, result, target, round_index=-1, sweeps=None,
                          batch_size=16):
    """Plain vs transport swap acceptance per edge on the kept states of one
    warmup round (``sweeps``: indices into its kept sweeps, default all;
    e.g. another run's round for an evaluation on independent states).

    Returns
    -------
    dict
        ``betas``; ``acceptance_plain`` / ``acceptance_transport`` per edge;
        ``Lambda_plain`` / ``Lambda_transport`` (summed rejection);
        ``mean_log_acceptance`` of each; ``n_sweeps``.
    """
    rd = result["rounds"][round_index]
    X = np.asarray(rd["slot_states"], dtype=np.float32)
    if sweeps is not None:
        X = X[np.asarray(sweeps)]
    betas = np.asarray(rd["betas"], dtype=float)
    _, pair_fn = _band_functions(target, int(family["band"]))
    plain = _with(family, alpha_mean=0.0, alpha_scale=0.0)
    a_p, l_p = _edge_acceptance(plain, pair_fn, X, betas, batch_size)
    a_t, l_t = _edge_acceptance(family, pair_fn, X, betas, batch_size)
    return {"betas": betas, "acceptance_plain": a_p.mean(axis=0),
            "acceptance_transport": a_t.mean(axis=0),
            "Lambda_plain": float(np.sum(1.0 - a_p.mean(axis=0))),
            "Lambda_transport": float(np.sum(1.0 - a_t.mean(axis=0))),
            "mean_log_acceptance": {"plain": l_p, "transport": l_t},
            "n_sweeps": int(X.shape[0])}


# ---------------------------------------------------------------------------
# fitting
# ---------------------------------------------------------------------------

def fit_pt_transport(result, target, round_index=-1, band="auto", rank=8,
                     blocks=(0.5, 0.25), alphas=(0.0, 0.25, 0.5, 0.75, 1.0),
                     gammas=(0.0, 0.5, 1.0), max_stretch=1e3, cutoff=1.25, shrinkage=5.0,
                     batch_size=16, rng_seed=0, verbose=True):
    """Fit an affine transport family to the kept states of one warmup round.

    Parameters
    ----------
    result : dict
        A :func:`replica_exchange` result whose round ``round_index`` kept
        its slots' states (``keep_warmup_states``; a fixed ladder within the
        round, which every round has).
    target : dict
        The target the result was run on (for a scene model use
        :func:`fit_scene_pt_transport`).
    band : "auto" or int
        Preconditioner band whose coordinates are the common system ``w``.
        ``"auto"``: the band whose slots carry the largest summed plain-swap
        rejection in that round (the transport matters most where swaps
        fail).
    rank : int
        Low-rank directions shared by all temperatures (0: diagonal only).
        Directions whose mean ``|ln eigenvalue|`` over the slots is below
        ``ln cutoff`` are dropped.
    blocks : (float, float)
        Fractions of the kept sweeps (in time order) for fitting and for
        selecting the strengths; the rest is the untouched test block.
    alphas, gammas :
        Candidate strengths toward the identity map (``alpha_mean``,
        ``alpha_scale``) and control-variate weights of the means; selected
        by the summed rejection over the edges on the selection block,
        coordinate-wise (tied alphas, then the mean strength, then the scale
        strength, then gamma).
    max_stretch, shrinkage :
        ``sig`` within ``[1/max_stretch, max_stretch]`` of the band
        coordinates; ``L`` shrunk in log space by ``n / (n + shrinkage)``.

    Returns
    -------
    (dict, dict)
        The family (for ``replica_exchange(transport=...)``; numpy arrays,
        picklable) and a report: per-edge acceptance plain vs transport and
        ``Lambda`` on the selection and test blocks, the selection table,
        smoothing strengths, rank, seconds.
    """
    t0 = time.time()
    rd = result["rounds"][round_index]
    if rd.get("slot_states") is None:
        raise ValueError("fit_pt_transport: that round kept no states (run it with "
                         "keep_warmup_states >= 1)")
    X = np.asarray(rd["slot_states"], dtype=np.float32)
    betas = np.asarray(rd["betas"], dtype=float)
    n, N, d = X.shape
    n_fit = int(round(blocks[0] * n))
    n_sel = int(round(blocks[1] * n))
    n_test = n - n_fit - n_sel
    if n_fit < 8 or n_sel < 2 or n_test < 2:
        raise ValueError(f"fit_pt_transport: {n} kept sweeps are too few for the blocks "
                         f"{blocks} (need >= 8 / 2 / 2)")
    rej = np.asarray(rd.get("rejection_plain", rd["rejection"]), dtype=float)
    rej = np.clip(np.where(np.isfinite(rej), rej, 1.0), 0.0, 1.0)
    band_of = np.asarray(rd["band_of_slot"])
    if band == "auto":
        score = np.zeros(len(target["bands"]))
        for k in range(N - 1):
            score[int(band_of[k + 1])] += rej[k]
        c = int(np.argmax(score))
    else:
        c = int(band)
    cum = np.concatenate([[0.0], np.cumsum(rej + 1e-6)])
    s_fit = cum / cum[-1]
    lvl = int(bool(verbose))
    if lvl:
        print(f"[transport] round {round_index if round_index >= 0 else len(result['rounds']) + round_index}"
              f": {n} kept sweeps x {N} slots (fit {n_fit}, select {n_sel}, test {n_test}); "
              f"coordinates of band beta = {target['bands'][c]['beta']:g}")
    fns, pair_fn = _band_functions(target, c)

    # ---- per-slot estimates on the fitting block ----------------------------
    Xf = X[:n_fit].reshape(-1, d)
    bf = np.tile(betas, n_fit).astype(np.float32)
    W = _batched(fns["to_u"], (Xf,), batch_size)[0].astype(np.float32)
    lp, G = _batched(fns["vg"], (W, bf), batch_size)
    W = W.reshape(n_fit, N, d)
    G = np.asarray(G, dtype=np.float32).reshape(n_fit, N, d)
    lp = np.asarray(lp).reshape(n_fit, N)
    tiny = 1e-30
    mw = np.zeros((N, d))
    cv = np.zeros((N, d))
    log_sig = np.zeros((N, d))
    ok_all = np.isfinite(lp) & np.all(np.isfinite(G), axis=2) & np.all(np.isfinite(W), axis=2)
    for k in range(N):
        ok = ok_all[:, k]
        if ok.sum() < 3:
            continue
        Wk = W[ok, k].astype(np.float64)
        Gk = G[ok, k].astype(np.float64)
        vx, vg = Wk.var(axis=0, ddof=1), Gk.var(axis=0, ddof=1)
        ls = 0.25 * (np.log(vx + tiny) - np.log(vg + tiny))
        ls = np.where((vx > 0) & (vg > 0), ls, 0.0)
        log_sig[k] = np.clip(ls, -np.log(max_stretch), np.log(max_stretch))
        mw[k] = Wk.mean(axis=0)
        cv[k] = np.exp(2.0 * log_sig[k]) * Gk.mean(axis=0)
    m_base, lam_m = _whittaker_gcv(mw)
    m_cv, lam_cv = _whittaker_gcv(cv)
    log_sig_s, lam_s = _whittaker_gcv(log_sig)

    # ---- low rank: one basis for all temperatures ---------------------------
    U = np.zeros((d, 0))
    L_s = np.zeros((N, 0, 0))
    lam_L = 0.0
    r_c = min(2 * int(rank), (int(ok_all.sum(axis=0).min()) - 1) // 2)
    if int(rank) > 0 and r_c >= 2:
        rng = np.random.default_rng(int(rng_seed))
        sig = np.exp(log_sig).astype(np.float32)[None]                # (1, N, d)
        okf = ok_all[..., None]
        cnt = np.maximum(ok_all.sum(axis=0), 1)[None, :, None]
        with np.errstate(invalid="ignore", over="ignore"):
            Wm = np.where(okf, W, 0.0).sum(axis=0, keepdims=True) / cnt
            Gm = np.where(okf, G, 0.0).sum(axis=0, keepdims=True) / cnt
            Zc = np.where(okf, (W - Wm) / sig, 0.0).astype(np.float32).reshape(-1, d)
            Gc = np.where(okf, (G - Gm) * sig, 0.0).astype(np.float32).reshape(-1, d)
        r_x = (r_c + 1) // 2
        Q, R = np.linalg.qr(np.concatenate([_top_right_singular(Zc, r_x, rng),
                                            _top_right_singular(Gc, r_c - r_x, rng)], axis=1))
        Q = Q[:, np.abs(np.diag(R)) > 1e-8]
        Zq = (Zc @ Q).reshape(n_fit, N, -1)
        Gq = (Gc @ Q).reshape(n_fit, N, -1)
        Ls = []
        for k in range(N):
            ok = ok_all[:, k]
            nk = int(ok.sum())
            zq, gq = Zq[ok, k], Gq[ok, k]
            dof = max(nk - 1, 1)
            Ls.append(_geomean_log(zq.T @ zq / dof, gq.T @ gq / dof, nk / (nk + shrinkage)))
        Ls = np.stack(Ls)                                              # (N, m, m)
        ev, Ve = np.linalg.eigh(np.mean(Ls @ Ls, axis=0))
        order = np.argsort(-ev)
        keep = [i for i in order if np.sqrt(max(ev[i], 0.0)) > np.log(cutoff)][:int(rank)]
        if keep:
            Vk = Ve[:, keep]
            U = Q @ Vk
            L_s, lam_L = _whittaker_gcv((Vk.T @ Ls) @ Vk)              # (N, r, r)
            L_s = 0.5 * (L_s + np.swapaxes(L_s, 1, 2))
            L_s = np.clip(L_s, -2 * np.log(max_stretch), 2 * np.log(max_stretch))

    family = {"version": 1, "ndim": d, "band": c,
              "band_beta": float(target["bands"][c]["beta"]),
              "betas": betas.copy(), "s": s_fit,
              "m_base": m_base.astype(np.float32), "m_cv": m_cv.astype(np.float32),
              "log_sig": log_sig_s.astype(np.float32), "U": U.astype(np.float32),
              "L": L_s.astype(np.float32), "gamma": 1.0, "alpha_mean": 1.0,
              "alpha_scale": 1.0}

    # ---- strengths on the selection block ------------------------------------
    X_sel = X[n_fit:n_fit + n_sel]
    table = []

    def score(**kw):
        fam = _with(family, **kw)
        acc, mlog = _edge_acceptance(fam, pair_fn, X_sel, betas, batch_size)
        lam = float(np.sum(1.0 - acc.mean(axis=0)))
        table.append({**{k: float(fam[k]) for k in ("alpha_mean", "alpha_scale", "gamma")},
                      "Lambda": lam, "mean_log_acceptance": mlog})
        return lam

    bar = None
    if lvl:
        try:
            from tqdm.auto import tqdm
            bar = tqdm(total=3 * len(alphas) + len(gammas) - 3, desc="[transport] selection")
        except ImportError:
            pass
    done = {}

    def run(a_m, a_s, g=1.0):
        """Selection-block Lambda of one setting (each evaluated once)."""
        key = (float(a_m), float(a_s), float(g))
        if key not in done:
            done[key] = score(alpha_mean=a_m, alpha_scale=a_s, gamma=g)
            if bar is not None:
                bar.update(1)
        return done[key]

    # coordinate-wise; ties go to the smaller strength (closer to plain swaps)
    a_m = a_s = min(alphas, key=lambda a: run(a, a))
    a_m = min(alphas, key=lambda a: run(a, a_s))
    a_s = min(alphas, key=lambda a: run(a_m, a))
    g = min(gammas, key=lambda x: run(a_m, a_s, x))
    if bar is not None:
        bar.close()
    family = _with(family, alpha_mean=float(a_m), alpha_scale=float(a_s), gamma=float(g))

    # ---- untouched test block -------------------------------------------------
    X_test = X[n_fit + n_sel:]
    plain = _with(family, alpha_mean=0.0, alpha_scale=0.0)
    a_pl, l_pl = _edge_acceptance(plain, pair_fn, X_test, betas, batch_size)
    a_tr, l_tr = _edge_acceptance(family, pair_fn, X_test, betas, batch_size)
    sel_plain = next((t for t in table if t["alpha_mean"] == 0 and t["alpha_scale"] == 0),
                     None)
    report = {"band": c, "rank": int(U.shape[1]), "blocks": (n_fit, n_sel, n_test),
              "smoothing": {"mean": lam_m, "control_variate": lam_cv, "log_sig": lam_s,
                            "L": lam_L},
              "selection": table, "chosen": {k: family[k] for k in
                                             ("alpha_mean", "alpha_scale", "gamma")},
              "select_Lambda_plain": None if sel_plain is None else sel_plain["Lambda"],
              "select_Lambda_transport": float(run(a_m, a_s, g)),
              "test_acceptance_plain": a_pl.mean(axis=0),
              "test_acceptance_transport": a_tr.mean(axis=0),
              "test_Lambda_plain": float(np.sum(1.0 - a_pl.mean(axis=0))),
              "test_Lambda_transport": float(np.sum(1.0 - a_tr.mean(axis=0))),
              "test_mean_log_acceptance": {"plain": l_pl, "transport": l_tr},
              "betas": betas, "seconds": time.time() - t0}
    family["fit_report"] = {k: report[k] for k in ("band", "rank", "blocks", "chosen",
                                                   "test_Lambda_plain",
                                                   "test_Lambda_transport")}
    if lvl:
        print(f"[transport] rank {report['rank']}; chosen alpha_mean "
              f"{family['alpha_mean']:g}, alpha_scale {family['alpha_scale']:g}, gamma "
              f"{family['gamma']:g}; Lambda on the selection block plain "
              f"{report['select_Lambda_plain'] or float('nan'):.2f} -> transport "
              f"{report['select_Lambda_transport']:.2f}; untouched test block plain "
              f"{report['test_Lambda_plain']:.2f} -> transport "
              f"{report['test_Lambda_transport']:.2f} ({report['seconds'] / 60:.1f} min)")
    return family, report


def fit_scene_pt_transport(result, observations, model, sps, spatial_priors=None,
                           target_settings=None, verbose=True, **kwargs):
    """:func:`fit_pt_transport` for a :func:`run_replica_exchange` result: the
    scene target is rebuilt (or reused from this session, with its compiled
    functions) from the result's preconditioners. ``model.theta`` must be the
    result's reference. ``target_settings``: the ``run_replica_exchange``
    target options the result was run with if not the defaults
    (``slice_moves``, ``regions``, ...; they only matter for reuse)."""
    from .jax_smc import _as_prior_set
    from .jax_pt import _cached_scene_target
    if not np.allclose(np.asarray(result["theta_ref"]), np.asarray(model.theta),
                       rtol=0, atol=1e-6):
        raise ValueError("fit_scene_pt_transport: model.theta is not the result's reference "
                         "(model.set_parameters(result['theta_ref']))")
    ts = dict(target_settings or {})
    target, _ = _cached_scene_target(observations, model, sps, spatial_priors,
                                     _as_prior_set(spatial_priors), result["preconditioners"],
                                     lvl=int(bool(verbose)), **ts)
    return fit_pt_transport(result, target, verbose=verbose, **kwargs)
