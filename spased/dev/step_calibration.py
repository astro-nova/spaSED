"""Calibration of a per-rung step ceiling for the physical HMC kernel (development; todo/stiffness_remedy_design.md § 3).

Shared by the NRPT driver's ``step_ceiling`` modes (``nrpt_physical``, at the freeze) and by the retrospective screen
(``tests/mock_galaxy/calibration_screen.py``), so the rule tested on recorded states is the rule production uses.

Per rung, on calibration states X (entering states sampled during the last pilot):
1. **Stability bound.** lambda = the largest algebraic eigenvalue of the Hessian of -(log q + beta V) in the rung's
   frozen metric coordinates, by Lanczos with full reorthogonalisation (at most ``n_iter`` iterations, never more
   than the dimension). Two residuals are reported: the Ritz estimate |beta_m s_m| / |lambda| and the direct one,
   ||H v - lambda v|| / |lambda| from one more Hessian-vector product. **Policy (proposed, design § 3.1):** a rung's
   bound needs every calibration state's eigenpair resolved (direct residual within ``resid_tol``, finite). A Ritz
   value never exceeds the largest eigenvalue, so an unresolved state bounds its lambda only from below and could
   hold the sample's maximum; any unresolved state therefore leaves the rung unresolved (no threshold on a
   fraction). eps_limit = 2 / sqrt(max lambda) over the states (lambda > 0 required): an open upper bound, never
   assigned to a proposal.
2. **Candidates** (in the kernel dtype throughout): eps_top = the largest positive-weight step of the frozen
   distribution; eps_top itself when strictly below eps_limit (then the distribution is unchanged: a valid, finite
   ceiling above every positive-weight step), and base / 2^j, j = 1..``n_cand``, base = min(eps_limit, eps_top).
3. **Evaluation.** One original (eps, L) pair per calibration state, drawn from the frozen distribution and fixed
   across candidates, as are the states and the momenta (the same keys). Each candidate caps the pair with
   :func:`cap_pair` (eps > eps_c in the kernel dtype -> (eps_c, min(ceil(eps L / eps_c), L_max)); unchanged pairs
   exactly preserved). One transition of the ordinary kernel (no filling) per state, returning the proposal before
   the Metropolis decision.
4. **Objective** (design § 3.2): per collective coordinate a_j (shared values and grid means per slot),
   S_j = sum_i alpha_i [a_j(q*_i) - a_j(q_i)]^2 / (Var_cal(a_j) sum_i L_i): paired acceptance probabilities and
   proposal displacements, rejected proposals' work included (:func:`paired_scores`: a proposal with zero acceptance
   contributes no movement, so a non-finite rejected position is harmless; a non-finite proposal with positive
   acceptance is an error). Only finite, positive objectives are eligible; the eligible candidate maximising
   min_j S_j is chosen, and none eligible leaves the rung unresolved (review 2026-12-20: a NaN objective had won).
   Coordinates without variation over the calibration states are reported and left out. No separate health threshold
   is applied (the design's health criteria are open; per-candidate runaway, acceptance and movement are recorded for
   typical and stiff states, stiff = the states whose own stability limit 2 / sqrt(lambda_i) lies below eps_top).
Validation (the driver's reserved window and the screen): :func:`rate_verdict` bounds the held-out runaway rate
(one-sided exact Clopper-Pearson bounds) against the user's tolerable rate -- "pass" only when the upper bound is
below it, "fail" when the lower bound is above it, otherwise or without a rate "unresolved";
:func:`min_transitions_for` gives the runaway-free sample a pass needs. Dependence between states of one chain makes
the nominal bounds optimistic. :func:`validation_test` (Fisher's exact test against the calibration counts) is kept
as a diagnostic only: failing to detect a difference is not evidence of stability.
"""
import numpy as np
import jax
import jax.numpy as jnp

from . import physical_kernel as pk

STATUS_OK = "ok"


def lanczos_fn(space, ops_fn, n_iter):
    """vmapped (z, key, A, c, beta) -> (lambda_max, direct relative residual, Ritz relative residual) of the
    Hessian of -(log q + beta V) in z, per chain metric A (a pytree, leading chain axis) and centre c."""
    lo, hi, lo_w, hi_w = space["lo"], space["hi"], space["lo_w"], space["hi_w"]
    V, log_q = space["V"], space["log_q"]

    def one(z, key, A, c, b):
        m = min(int(n_iter), int(z.shape[0]))                     # a Krylov space has at most d dimensions
        ops = ops_fn(A)

        def U(zz):
            th = jnp.clip(pk.to_theta(space, jnp.clip(c + ops["apply"](zz), lo_w, hi_w)), lo, hi)
            return -(log_q(th) + b * V(th))

        gU = jax.grad(U)
        hvp = lambda v: jax.jvp(gU, (z,), (v,))[1]
        d = z.shape[0]
        v0 = jax.random.normal(key, (d,), z.dtype)
        Q = jnp.zeros((m + 1, d), z.dtype).at[0].set(v0 / jnp.linalg.norm(v0))

        def body(j, carry):
            Q, al, be = carry
            w = hvp(Q[j])
            a = w @ Q[j]
            mask = (jnp.arange(m + 1) <= j).astype(z.dtype)[:, None]
            Qm = Q * mask
            w = w - Qm.T @ (Qm @ w)
            w = w - Qm.T @ (Qm @ w)
            bj = jnp.linalg.norm(w)
            return Q.at[j + 1].set(w / jnp.maximum(bj, jnp.asarray(1e-30, z.dtype))), al.at[j].set(a), be.at[j].set(bj)

        Q, al, be = jax.lax.fori_loop(0, m, body, (Q, jnp.zeros(m, z.dtype), jnp.zeros(m, z.dtype)))
        ev, evec = jnp.linalg.eigh(jnp.diag(al) + jnp.diag(be[:-1], 1) + jnp.diag(be[:-1], -1))
        r = Q[:m].T @ evec[:, -1]
        r = r / jnp.linalg.norm(r)
        lam = ev[-1]
        den = jnp.maximum(jnp.abs(lam), jnp.asarray(1e-30, z.dtype))
        res = jnp.linalg.norm(hvp(r) - lam * r) / den
        ritz = jnp.abs(be[m - 1] * evec[m - 1, -1]) / den
        return lam, res, ritz

    return jax.jit(jax.vmap(one))


def to_z_fn(space, ops_fn):
    """vmapped (theta, A, c) -> z."""
    return jax.jit(jax.vmap(lambda th, A, c: ops_fn(A)["solve"](pk.to_w(space, th) - c)))


def collective_fn(structure):
    """x (n, d) -> the build's collective coordinates (n, k): shared values and grid means per slot."""
    sh = np.asarray(structure["shared_idx"], int)
    px = np.asarray(structure["pix_idx"], int)

    def coll(x):
        x = np.asarray(x, np.float64)
        return np.concatenate([x[:, sh], x[:, px].mean(axis=1)], axis=1)
    return coll


def cap_pair(eps, L, eps_cap, L_max, dtype=np.float32):
    """The one capping rule (calibration, the screen, capped production and the retry): with steps compared in the
    kernel dtype, a pair with eps <= eps_cap is returned unchanged (exactly); otherwise (eps_cap, min(ceil(eps L /
    eps_cap), L_max)). Returns (eps', L', changed, length_limited)."""
    if eps_cap is None or not np.isfinite(eps_cap):
        return float(eps), int(L), False, False
    e, c = dtype(eps), dtype(eps_cap)
    if e <= c:
        return float(eps), int(L), False, False
    Lr = int(np.ceil(float(e) * int(L) / float(c)))
    Lc = max(1, min(Lr, int(L_max)))
    return float(c), Lc, True, bool(Lr > int(L_max))


def cap_distribution(dist, eps_c, L_max, dtype=np.float32):
    """The frozen distribution with :func:`cap_pair` applied to every entry; probabilities unchanged. Returns
    (dist', {"mass_capped", "mass_L_limited"}) by the same eligibility rule."""
    eps, L, p = np.asarray(dist["eps"], float), np.asarray(dist["L"], int), np.asarray(dist["p"], float)
    p = p / p.sum()
    out = [cap_pair(e, l_, eps_c, L_max, dtype) for e, l_ in zip(eps, L)]
    e2 = np.array([o[0] for o in out])
    L2 = np.array([o[1] for o in out], int)
    ch = np.array([o[2] for o in out], bool)
    lim = np.array([o[3] for o in out], bool)
    return {"eps": e2, "L": L2, "p": p}, {"mass_capped": float(p[ch].sum()), "mass_L_limited": float(p[lim].sum())}


def candidates(eps_limit, dist, n_cand, dtype=np.float32):
    """The candidate ceilings (descending, as kernel-dtype values): eps_top if strictly below eps_limit, then
    base / 2^j, j = 1..n_cand, base = min(eps_limit, eps_top). Empty when eps_limit is not a finite positive number."""
    if eps_limit is None or not np.isfinite(eps_limit) or eps_limit <= 0:
        return []
    eps, p = np.asarray(dist["eps"], float), np.asarray(dist["p"], float)
    eps_top = float(dtype(eps[p > 0].max()))
    lim = dtype(eps_limit)
    base = min(float(lim), eps_top)
    c = [eps_top] if dtype(eps_top) < lim else []
    c += [base / 2.0 ** j for j in range(1, int(n_cand) + 1)]
    return sorted({float(dtype(x)) for x in c if dtype(x) < lim and dtype(x) > 0}, reverse=True)


def _batches(n, B):
    for b0 in range(0, n, B):
        yield np.arange(b0, min(b0 + B, n))


def calibrate(kern, lan, toz, get_metric, slot_of, betas, X, dists, L_max, rungs, keys_fn, rng, B, n_cand, coll,
              dtype, resid_tol):
    """The rule of the module docstring for ``rungs`` (each with calibration states X[:, k] (n_c, d)).

    ``kern``: the ordinary kernel with the proposal output (``make_affine_kernel(fill=False, per_chain_metric=True,
    per_chain_beta=True, return_proposal=True)``); ``lan`` / ``toz``: :func:`lanczos_fn` / :func:`to_z_fn`;
    ``get_metric(slots) -> (A stacked, c stacked)``; ``keys_fn(tag, n)`` -> n PRNG keys; ``rng`` numpy Generator for
    the original pairs; ``B`` the batch size; ``coll`` from :func:`collective_fn`. Returns a dict of per-rung arrays
    and lists (index = rung): ``status`` ("ok" or "unresolved: <reason>"), ``eps_limit`` / ``eps_cap`` (NaN when
    unresolved), per-candidate records, the selected candidate's runaway count over the calibration transitions
    (``k_runaway`` of ``n_cal``) for the validation test."""
    X = np.asarray(X)
    n_c, N, d = X.shape
    ft = np.dtype(dtype).type
    rungs = [int(k) for k in rungs]
    lam = np.full((N, n_c), np.nan)
    res = np.full((N, n_c), np.nan)
    ritz = np.full((N, n_c), np.nan)
    chains = [(k, i) for k in rungs for i in range(n_c)]
    for bi, idx in enumerate(_batches(len(chains), B)):
        ch = [chains[t] for t in idx]
        pad = ch + [ch[-1]] * (B - len(ch))
        ks = np.array([c_[0] for c_ in pad])
        Md, cd = get_metric(slot_of[ks])
        th = jnp.asarray(np.stack([X[i, k] for k, i in pad]), dtype)
        Z = toz(th, Md, cd)
        l_, r_, z_ = lan(Z, keys_fn((0, bi), B), Md, cd, jnp.asarray(betas[ks], dtype))
        l_, r_, z_ = (np.asarray(v, np.float64) for v in (l_, r_, z_))
        for t, (k, i) in enumerate(ch):
            lam[k, i], res[k, i], ritz[k, i] = l_[t], r_[t], z_[t]
    out = {"lambda": lam, "resid": res, "ritz_resid": ritz, "status": [None] * N,
           "eps_limit": np.full(N, np.nan), "eps_cap": np.full(N, np.nan), "eps_top": np.full(N, np.nan),
           "lanczos_unresolved": np.zeros(N, int), "candidates": [None] * N, "records": [None] * N,
           "objective": [None] * N, "flat_coordinates": [None] * N, "mass_above_cap": np.full(N, np.nan),
           "pred_runaway": np.full(N, np.nan), "pred_runaway_uncapped": np.full(N, np.nan),
           "k_runaway": np.zeros(N, int), "n_cal": int(n_c), "stiff": [None] * N}
    pending = []
    for k in rungs:
        ok = np.isfinite(lam[k]) & np.isfinite(res[k]) & (res[k] <= resid_tol)
        out["lanczos_unresolved"][k] = int(np.sum(~ok))
        dk = dists[k]
        pk_ = np.asarray(dk["p"], float)
        out["eps_top"][k] = float(ft(np.asarray(dk["eps"], float)[pk_ > 0].max()))
        if not ok.all():
            out["status"][k] = f"unresolved: {int(np.sum(~ok))} of {n_c} eigenpairs unresolved"
        elif not np.any(lam[k] > 0):
            out["status"][k] = "unresolved: no positive curvature in the calibration states"
        else:
            out["eps_limit"][k] = 2.0 / np.sqrt(np.max(lam[k]))
            c_ = candidates(out["eps_limit"][k], dk, n_cand, ft)
            out["candidates"][k] = c_
            if not c_:
                out["status"][k] = "unresolved: no candidate strictly below the bound"
            else:
                pending.append(k)
        if np.any(lam[k] > 0):
            with np.errstate(divide="ignore"):
                out["stiff"][k] = (2.0 / np.sqrt(np.where(lam[k] > 0, lam[k], np.nan))) < out["eps_top"][k]
    if not pending:
        return out
    pairs = {}
    for k in pending:
        dk = dists[k]
        p = np.asarray(dk["p"], float)
        pick = rng.choice(len(p), size=n_c, p=p / p.sum())
        pairs[k] = (np.asarray(dk["eps"], float)[pick], np.asarray(dk["L"], int)[pick])
    n_j = 1 + max(len(out["candidates"][k]) for k in pending)     # j = 0: the uncapped original pairs
    ch_all = [(k, i) for k in pending for i in range(n_c)]
    keys_all = keys_fn((1,), len(ch_all))
    key_of = {c_: keys_all[t] for t, c_ in enumerate(ch_all)}
    A0 = {k: coll(X[:, k]) for k in pending}
    var = {k: np.var(A0[k], axis=0, ddof=1) for k in pending}
    rec = {k: {} for k in pending}
    for j in range(n_j):
        todo = [(k, i) for k in pending for i in range(n_c) if j == 0 or j - 1 < len(out["candidates"][k])]
        for idx in _batches(len(todo), B):
            ch = [todo[t] for t in idx]
            pad = ch + [ch[-1]] * (B - len(ch))
            ks = np.array([c_[0] for c_ in pad])
            capd = [(pairs[k][0][i], pairs[k][1][i], False, False) if j == 0 else
                    cap_pair(pairs[k][0][i], pairs[k][1][i], out["candidates"][k][j - 1], L_max[k], ft) for k, i in pad]
            eps = np.array([c_[0] for c_ in capd])
            Ls = np.array([c_[1] for c_ in capd], int)
            Md, cd = get_metric(slot_of[ks])
            th0 = np.stack([X[i, k] for k, i in pad])
            o = kern(jnp.stack([key_of[c_] for c_ in pad]), jnp.asarray(th0, dtype), jnp.asarray(eps, dtype),
                     jnp.asarray(Ls, jnp.int32), jnp.int32(int(Ls.max())), jnp.asarray(betas[ks], dtype), Md, cd,
                     jnp.zeros(1, dtype))
            o = [np.asarray(x_) for x_ in o]
            for t, (k, i) in enumerate(ch):
                rec[k].setdefault(j, []).append(dict(i=i, eps=float(eps[t]), L=int(Ls[t]), alpha=float(o[3][t]),
                                                     prop=o[12][t].astype(np.float64), take=bool(o[5][t]),
                                                     runaway=bool(o[6][t]), cap=bool(o[10][t]), coll=int(o[7][t]),
                                                     limited=bool(capd[t][3]), changed=bool(capd[t][2])))
    for k in pending:
        ok_c = var[k] > 0
        out["flat_coordinates"][k] = np.where(~ok_c)[0].tolist()
        stiff = out["stiff"][k] if out["stiff"][k] is not None else np.zeros(n_c, bool)
        recs = []
        for j in range(n_j):
            rj = rec[k].get(j)
            if not rj:
                break
            ii = np.array([r_["i"] for r_ in rj])
            prop = np.stack([r_["prop"] for r_ in rj])
            al = np.array([r_["alpha"] for r_ in rj])
            Ls = np.array([r_["L"] for r_ in rj], float)
            dA = coll(prop) - A0[k][ii]
            try:
                S, obj_ = paired_scores(al, dA, Ls, var[k])
                err_ = None
            except ValueError as e:                               # a non-finite proposal with positive acceptance
                S, obj_, err_ = np.array([]), np.nan, str(e)
            run = np.array([r_["runaway"] for r_ in rj])
            st_ = stiff[ii]
            recs.append({"eps": None if j == 0 else out["candidates"][k][j - 1], "S": S, "error": err_,
                         "objective": obj_, "work": float(Ls.mean()),
                         "alpha_mean": float(al.mean()), "accept": float(np.mean([r_["take"] for r_ in rj])),
                         "runaway": float(run.mean()), "k_runaway": int(run.sum()),
                         "cap": float(np.mean([r_["cap"] for r_ in rj])), "collisions": float(np.mean([r_["coll"] for r_ in rj])),
                         "length_limited": float(np.mean([r_["limited"] for r_ in rj])),
                         "changed": float(np.mean([r_["changed"] for r_ in rj])),
                         "integration_time": float(np.mean([r_["eps"] * r_["L"] for r_ in rj])),
                         "runaway_typical": float(run[~st_].mean()) if (~st_).any() else np.nan,
                         "runaway_stiff": float(run[st_].mean()) if st_.any() else np.nan,
                         "alpha_typical": float(al[~st_].mean()) if (~st_).any() else np.nan,
                         "alpha_stiff": float(al[st_].mean()) if st_.any() else np.nan})
        out["records"][k] = recs
        out["pred_runaway_uncapped"][k] = recs[0]["runaway"]
        objs = [r_["objective"] for r_ in recs[1:]]
        out["objective"][k] = objs
        if not ok_c.any():
            out["status"][k] = "unresolved: no collective coordinate varies over the calibration states"
            continue
        valid = [i_ for i_, o_ in enumerate(objs) if np.isfinite(o_) and o_ > 0]   # invalid objectives never win
        if not valid:
            errs = [r_["error"] for r_ in recs[1:] if r_["error"]]
            out["status"][k] = ("unresolved: no candidate with a finite positive movement objective"
                                + (f" ({errs[0]})" if errs else ""))
            continue
        jb = max(valid, key=lambda i_: objs[i_])
        out["eps_cap"][k] = out["candidates"][k][jb]
        out["pred_runaway"][k] = recs[1 + jb]["runaway"]
        out["k_runaway"][k] = recs[1 + jb]["k_runaway"]
        _, info = cap_distribution(dists[k], out["eps_cap"][k], L_max[k], ft)
        out["mass_above_cap"][k] = info["mass_capped"]
        out["status"][k] = STATUS_OK
    return out


def paired_scores(alpha, dA, L, var):
    """The paired movement objective (design § 3.2), shared by the calibration, the held-out evaluation and the
    screen: S_j = sum_i alpha_i dA_ij^2 / (var_j sum_i L_i) over the coordinates with variation, objective = min_j S_j.
    A proposal with zero acceptance probability contributes no movement (its displacement is never used, so a
    non-finite rejected position is harmless) and still costs its work; a non-finite displacement with positive
    acceptance probability raises ValueError. Returns (S, objective); objective NaN without a varying coordinate."""
    al = np.nan_to_num(np.asarray(alpha, float), nan=0.0)
    dA = np.asarray(dA, float)
    if np.any((al > 0) & ~np.all(np.isfinite(dA), axis=1)):
        raise ValueError("a non-finite proposal has positive acceptance probability")
    ok = np.isfinite(var) & (np.asarray(var, float) > 0)
    if not ok.any():
        return np.array([]), np.nan
    contrib = np.where((al > 0)[:, None], al[:, None] * np.where(np.isfinite(dA), dA, 0.0) ** 2, 0.0)
    S = contrib[:, ok].sum(axis=0) / (np.asarray(var, float)[ok] * float(np.sum(L)))
    return S, (float(S.min()) if np.all(np.isfinite(S)) else np.nan)


def clopper_pearson(k, n, sigma):
    """One-sided exact (Clopper-Pearson) bounds (lower, upper) of a binomial rate at level norm.sf(sigma) each."""
    from scipy.stats import beta, norm
    a = float(norm.sf(float(sigma)))
    k, n = int(k), int(n)
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    up = 1.0 if k == n else float(beta.ppf(1.0 - a, k + 1, n - k))
    return lo, up


def rate_verdict(k, n, max_rate, sigma):
    """Validation of a runaway count against the user's tolerable rate (review 2026-12-20: failing to detect a
    deterioration is not evidence of stability): "pass" when the one-sided exact upper bound is at most ``max_rate``,
    "fail" when the lower bound exceeds it, otherwise "unresolved" (insufficient precision); "unresolved" without a
    tolerable rate or without transitions. Dependence between states of one chain makes the nominal bounds optimistic
    (a caveat recorded with the verdict). Returns (verdict, (lower, upper), reason)."""
    if max_rate is None:
        return "unresolved", (np.nan, np.nan), "no tolerable runaway rate set (validation_max_runaway: the user's choice)"
    if int(n) <= 0:
        return "unresolved", (np.nan, np.nan), "no held-out transitions"
    lo, up = clopper_pearson(k, n, sigma)
    if up <= float(max_rate):
        return "pass", (lo, up), f"upper bound {up:.3g} <= {max_rate:g}"
    if lo > float(max_rate):
        return "fail", (lo, up), f"lower bound {lo:.3g} > {max_rate:g}"
    return "unresolved", (lo, up), f"insufficient precision: {k}/{n}, bounds [{lo:.3g}, {up:.3g}] straddle {max_rate:g}"


def min_transitions_for(max_rate, sigma):
    """The fewest runaway-free transitions whose upper bound reaches ``max_rate`` (the minimum information)."""
    from scipy.stats import norm
    a = float(norm.sf(float(sigma)))
    return int(np.ceil(np.log(a) / np.log1p(-float(max_rate)))) if max_rate and 0 < max_rate < 1 else None


def unresolved_rungs(res, rungs):
    """The rungs (of ``rungs``) whose calibration is not "ok", with their reasons."""
    return {int(k): res["status"][k] for k in rungs if res["status"][k] != STATUS_OK}


def validation_test(k_cal, n_cal, k_val, n_val, sigma):
    """One-sided exact comparison of held-out runaway counts with the calibration's: Fisher's exact test of
    "the validation runaway rate exceeds the calibration rate" (both estimated, neither treated as known), p-value
    against norm.sf(sigma) (``sigma``: the user's readiness action level, 3, 2026-12-17, reused as a draft). Returns
    (p_value, passed, informative). Informative needs both samples non-empty. Caveats (design § 3.2): the
    calibration rate is the selected candidate's, an optimistic estimate (the test then fails more readily, the safe
    side); states within one chain are dependent, so the nominal p-value is overconfident. A DIAGNOSTIC only (review
    2026-12-20: it passes 8/32 against 0/32); the decision uses :func:`rate_verdict`."""
    from scipy.stats import fisher_exact, norm
    if n_cal <= 0 or n_val <= 0:
        return np.nan, False, False
    table = [[int(k_val), int(n_val) - int(k_val)], [int(k_cal), int(n_cal) - int(k_cal)]]
    p = float(fisher_exact(table, alternative="greater")[1])
    return p, bool(p >= norm.sf(float(sigma))), True
