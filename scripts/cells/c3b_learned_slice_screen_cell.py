# === K1b screen (AGN host, beta = 1, GPU ~5-10 min; run 2): support and displacement of a learned joint slice ===
# Plan K1b (review after C2c and after K1a, 2026-10-15). K1a was unresolved by its tau rule only (tau ~96 of
# 494 records; whole-chain held out 1.22 / 1.73 against 0.39; |cos| 0.94): its direction is used here as
# PROVISIONAL. A short feasibility screen of the candidate update, not a sampler comparison:
#   Direction: K1a's rule fitted on split A (A3b M chains 0, 2, 4, 6 + C2 repetition 1's M' lanes), projection
#   s = theta @ A @ w (unit: one within-chain sd). The joint response of the whole state along it,
#   d = Cov(theta, s) / Var(s), from split A's STATES (A3b kept states, C2 / C2c end states), in physical
#   theta, normalized so that s(theta + t d) = s(theta) + t. Two variants: "raw" and "smooth" (every spatial
#   field of d averaged over PATCH x PATCH cells, shared part unchanged) -- the regularization is the new
#   ingredient against C1's mean difference (a regression on a projection that separates populations is
#   close to a mean difference).
#   Move: exact 1-D slice sampling along d in physical theta (unit Jacobian; the prior box bounds the slice,
#   as in the existing slice moves), FROZEN settings: width W0 (s units), stepping-out budget M_OUT, at most
#   N_SHRINK shrinkage steps (a lane still unaccepted then stays put, counted). No HMC in between: this
#   measures the move itself (the conditional along the line), from held-out states of both populations
#   (split B: A3b M chains 1, 3, 5 and C2 repetition 2's M' lanes, C2c end states).
#   Reported per variant and population:
#     support: the t interval inside the prior box, against the populations' gap along s (held-out states);
#     displacement: mean squared |dt| per move (s units), evaluations per move, brackets that reached the box
#       or exhausted the stepping-out budget, shrinkage failures, seconds per move (32 lanes);
#     the HMC yardstick at equal wall time: mean squared change of s over k sweeps of the production kernel
#       (A3b M and C2c records), k = slice seconds per move / SEC_PER_SWEEP (32 lanes).
#   Run 2 (2026-10-15; run 1, physical theta only, was support-limited: the box pinched the line at 0.05-0.35
#   units against a gap of 1.93): adds the same construction in the sampler's unconstrained coordinates u of
#   the beta = 1 band (bijections + amplitude map, as C1 run 2): no box, pi_u includes the log-Jacobian,
#   d_u = Cov(u, s) / Var(s) (s still from theta), displacement measured as the change of s. Names the
#   parameters that bind the theta support. Compares at EQUAL WALL TIME on both sides (run 1 compared one
#   0.5-s slice move with a whole 3.6-s sweep): slice MSD over m moves vs HMC MSD over k sweeps, the longer
#   of the two lags being 1.
# Reading (pre-registered): a variant whose median support is >= 2x the gap (and >= 2 units; u variants have
#   no box) AND whose MSD at equal time is >= 3x the HMC's, in BOTH populations -> promising: put it into its own exact
#   slice sweep after the baseline and run the matched-wall-time comparison from both populations (plan K1b).
#   Otherwise -> this candidate (this direction, regularization and slice settings) does not move usefully;
#   the failure is scoped to it. Diagnostics: support-limited (bounds pinch the line, as C1) vs
#   conditional-limited (narrow along the line with everything else fixed).
# Needs model (with the pilot's emulator), obs_list, sm, spatial_priors; pt_pilot_agn.pkl, u4_agn_plan.pkl,
# a3b_agn.pkl, a3b_agn_states_cold_real.npy, c2_agn_roundtrip.pkl, c2c_agn_relax.pkl.
import time, pickle, numpy as np, jax, jax.numpy as jnp
import spased.dev.jax_pt_dev as jpt
import spased.dev.jax_umbrella as ju
from spased.fitting.prior_draws import _as_prior_set
from spased.fitting.diagnostics import summary_matrix

assert TAG == "agn"
N_START, N_MOVE, W0, M_OUT, N_SHRINK, PATCH, BATCH, SEED = 16, 30, 2.0, 8, 30, 5, 32, 11
SEC_PER_SWEEP = 7.24 / 2          # production kernel, 32 lanes (C2c: 7.24 s per sweep for 64 lanes)
T_REC, SETTLE = 500, 40
rng = np.random.default_rng(SEED)
with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pt = pickle.load(f)
assert getattr(model, "emulator", None) is not None, "set model.emulator (the pilot's emulator)"
model.set_parameters(pt["theta_ref"])
A, names = summary_matrix(model)
lay = model.layout
target, _ = jpt._cached_scene_target(
    obs_list, model, sm, spatial_priors, _as_prior_set(spatial_priors), pt["preconditioners"],
    tuple(float(b) for b in pt["band_betas"]), "auto", "auto", 5, 0.1, 8, None, None, True, 1)
sl = target["slice"]
f_lp = jax.jit(jax.vmap(lambda th: sl["phys_log_ref"](th) + target["V_theta"](th)))
box_lo, box_hi = np.asarray(sl["lo"], float), np.asarray(sl["hi"], float)
cb = max(target["coordinate_bands"], key=lambda b: b["beta"])
assert abs(cb["beta"] - 1.0) < 1e-6, "no beta = 1 coordinate band"
f_to_u, f_to_th = jax.jit(jax.vmap(cb["to_u"])), jax.jit(jax.vmap(cb["to_theta"]))
f_lpu = jax.jit(jax.vmap(lambda u: sum(cb["parts"](u))))


def batched(f, X):
    out = []
    for i in range(0, len(X), BATCH):
        blk = X[i:i + BATCH]
        n = len(blk)
        if n < BATCH:
            blk = np.concatenate([blk, np.repeat(blk[-1:], BATCH - n, axis=0)])
        out.append(np.asarray(f(jnp.asarray(blk, jnp.float32)), float)[:n])
    return np.concatenate(out)


def lp(TH):
    """beta = 1 log posterior in physical theta (relative to the reference); -inf outside the move box."""
    v = batched(f_lp, TH)
    inside = np.all((TH > box_lo) & (TH < box_hi), axis=1)
    return np.where(np.isfinite(v) & inside, v, -np.inf)


def lp_u(U):
    """beta = 1 log density in the band's unconstrained coordinates (log-Jacobian included)."""
    v = batched(f_lpu, U)
    return np.where(np.isfinite(v), v, -np.inf)


to_u = lambda TH: batched(f_to_u, np.clip(TH, box_lo, box_hi))
to_th = lambda U: np.clip(batched(f_to_th, U), box_lo, box_hi)


# ---- populations: records (summaries) and states, split A (fit) / split B (held out) ----
with open("u4_agn_plan.pkl", "rb") as f:
    P4 = pickle.load(f)
Wcv, cen, route = np.stack([P4["w1"], P4["w2"]], axis=1), np.asarray(P4["clusters"]), list(P4["route"])
M_ID = route[1]
nearest = lambda Z: np.argmin(((Z[..., None, :] - cen) ** 2).sum(-1), axis=-1)
with open("a3b_agn.pkl", "rb") as f:
    Sa = np.asarray(pickle.load(f)["out"]["cold_real"]["S"], float)
la = nearest(Sa[len(Sa) // 2:] @ Wcv)
maj = np.array([np.bincount(la[:, j], minlength=len(cen)).argmax() for j in range(la.shape[1])])
a_ch = np.flatnonzero(maj == M_ID)
Xa = np.load("a3b_agn_states_cold_real.npy")[:, 1:].astype(float)
Xa = Xa[len(Xa) // 2:]                                               # kept states, late half
with open("c2_agn_roundtrip.pkl", "rb") as f:
    D = pickle.load(f)
N = D["settings"]["N_LANE"]
end_c, rep_of = [], []
for r, rec in enumerate(D["reps"]):
    S_f = np.asarray(rec["free"][0], float)
    labs = nearest(S_f[len(S_f) // 2:] @ Wcv)
    end_c += [np.bincount(labs[:, i], minlength=len(cen)).argmax() for i in range(2 * N)]
    rep_of += [r] * (2 * N)
end_c, rep_of = np.array(end_c), np.array(rep_of)
th_c2 = np.concatenate([np.asarray(rec["theta_end"], float) for rec in D["reps"]])
with open("c2c_agn_relax.pkl", "rb") as f:
    C = pickle.load(f)
Sc = np.asarray(C["summaries"], float)[:, 1:]
th_c2c = np.asarray(C["state"]["theta"], float)[1:]
p_ln = np.flatnonzero(end_c == M_ID)
T = min(T_REC, len(Sc) - SETTLE, len(Sa) // 2)
S = np.concatenate([Sa[-T:, a_ch], Sc[-T:, p_ln]], axis=1)
is_a = np.r_[np.ones(len(a_ch), bool), np.zeros(len(p_ln), bool)]
split = np.r_[np.arange(len(a_ch)) % 2, rep_of[p_ln]]

# K1a's direction on split A, and the projection
q = ju.quench_direction(S[:, split == 0], toward=is_a[split == 0], late=0.0)
w = q["weights"]
aw = A @ w
s_of = lambda TH: TH @ aw
top = np.argsort(-np.abs(np.nan_to_num(q["corr"])))[:6]
print(f"direction (split A, {T} records): in-sample {np.round(q['ratios'][:2], 1).tolist()}; carried by "
      + ", ".join(f"{names[j]} {q['corr'][j]:+.2f}" for j in top))

# states: fit (split A) and held-out starts (split B)
aA, aB = a_ch[0::2], a_ch[1::2]
pA, pB = p_ln[rep_of[p_ln] == 0], p_ln[rep_of[p_ln] == 1]
X_fit = np.concatenate([Xa[:, aA].reshape(-1, Xa.shape[-1]), th_c2[pA], th_c2c[pA]])
X_hoA = Xa[:, aB].reshape(-1, Xa.shape[-1])
X_hoP = np.concatenate([th_c2c[pB], th_c2[pB]])
starts = np.concatenate([X_hoA[rng.choice(len(X_hoA), N_START, replace=len(X_hoA) < N_START)],
                         X_hoP[rng.choice(len(X_hoP), N_START, replace=len(X_hoP) < N_START)]])
pop = np.r_[["A3b M"] * N_START, ["M'"] * N_START]
gap = s_of(X_hoA).mean() - s_of(X_hoP).mean()
print(f"fit states {len(X_fit)} (A3b M {len(aA)} chains, M' {len(pA)} lanes); held-out starts {N_START} + "
      f"{N_START}; population gap along s (held-out states): {gap:+.2f} units")

# the joint response, raw and smoothed
sf = s_of(X_fit)
d_raw = ((X_fit - X_fit.mean(0)) * (sf - sf.mean())[:, None]).sum(0) / ((sf - sf.mean()) ** 2).sum()
ny, nx = lay.grid_shape
npp = lay.n_per_pixel
tix = lay.theta_index


def smooth(d):
    out = d.copy()
    for name in lay.spatial_names:
        if name not in tix:
            continue
        sl_ = tix[name]
        Fd = d[sl_].reshape(ny, nx, npp[name])
        G = np.empty_like(Fd)
        for i0 in range(0, ny, PATCH):
            for j0 in range(0, nx, PATCH):
                G[i0:i0 + PATCH, j0:j0 + PATCH] = Fd[i0:i0 + PATCH, j0:j0 + PATCH].mean(axis=(0, 1))
        out[sl_] = G.reshape(-1)
    return out


shi = np.asarray(lay.shared_indices()[0])
scl = np.asarray(lay.prior_scales(), float)
U_fit = to_u(X_fit)
du_raw = ((U_fit - U_fit.mean(0)) * (sf - sf.mean())[:, None]).sum(0) / ((sf - sf.mean()) ** 2).sum()
variants = {}                                              # label -> (space, d)
for lab, sp, d in (("theta raw", "theta", d_raw), ("theta smooth", "theta", smooth(d_raw)),
                   ("u raw", "u", du_raw), ("u smooth", "u", smooth(du_raw))):
    d = d / (d @ aw) if sp == "theta" else d               # theta: t in s units; u: s measured after the move
    dn = d / scl if sp == "theta" else d                    # theta: in prior-scale units
    sh = np.linalg.norm(dn[shi]) / np.linalg.norm(dn)
    parts = {n_: np.linalg.norm(dn[tix[n_]]) for n_ in tix}
    tp = sorted(parts, key=lambda k: -parts[k])[:5]
    print(f"   {lab:12s}: |d| ({'prior-scale units' if sp == 'theta' else 'u'}) shared fraction {sh:.2f}; largest "
          f"blocks " + ", ".join(f"{k} {parts[k]:.3g}" for k in tp))
    variants[lab] = (sp, d)


def support(TH, d):
    """t interval keeping theta + t d inside the move box, per row, and the indices that bind it."""
    nz = np.flatnonzero(np.abs(d) > 0)
    a = (box_lo[nz] - TH[:, nz]) / d[nz]
    b = (box_hi[nz] - TH[:, nz]) / d[nz]
    lo_, hi_ = np.minimum(a, b), np.maximum(a, b)
    return lo_.max(1), hi_.min(1), nz[lo_.argmax(1)], nz[hi_.argmin(1)]


owner = np.empty(len(scl), dtype=object)
for n_, sl_ in tix.items():
    owner[sl_] = n_


def slice_chain(TH0, d, sp):
    """N_MOVE exact 1-D slice updates along d (stepping out + shrinkage, frozen settings), vectorized, in
    physical theta (sp = "theta") or in the band's u (sp = "u"); s recorded from theta."""
    lpf = lp if sp == "theta" else lp_u
    th_of = (lambda X: X) if sp == "theta" else to_th
    TH = TH0.copy() if sp == "theta" else to_u(TH0)
    lp0 = lpf(TH)
    n = len(TH)
    out = {k: [] for k in ("dt", "ev", "box", "exh", "fail", "sec", "s")}
    for _ in range(N_MOVE):
        t0 = time.time()
        y = lp0 - rng.exponential(size=n)
        L = -W0 * rng.uniform(size=n)
        R = L + W0
        J = np.floor(M_OUT * rng.uniform(size=n)).astype(int)
        K = (M_OUT - 1) - J
        ev = np.zeros(n)
        box = np.zeros(n, bool)
        exh = np.zeros(n, bool)
        aL, aR = J > 0, K > 0
        while aL.any() or aR.any():
            v = lpf(np.concatenate([TH + L[:, None] * d, TH + R[:, None] * d]))
            vL, vR = v[:n], v[n:]
            ev += aL.astype(float) + aR.astype(float)
            box |= (aL & ~np.isfinite(vL)) | (aR & ~np.isfinite(vR))
            inL, inR = aL & (vL > y), aR & (vR > y)
            L, J = np.where(inL, L - W0, L), np.where(inL, J - 1, J)
            R, K = np.where(inR, R + W0, R), np.where(inR, K - 1, K)
            exh |= (inL & (J == 0)) | (inR & (K == 0))
            aL, aR = inL & (J > 0), inR & (K > 0)
        acc = np.zeros(n, bool)
        t_new, lp_new = np.zeros(n), lp0.copy()
        for _k in range(N_SHRINK):
            t1 = L + rng.uniform(size=n) * (R - L)
            v = lpf(TH + t1[:, None] * d)
            ev += (~acc).astype(float)
            ok = ~acc & (v > y)
            t_new, lp_new = np.where(ok, t1, t_new), np.where(ok, v, lp_new)
            acc |= ok
            L = np.where(~acc & (t1 < 0), t1, L)
            R = np.where(~acc & (t1 >= 0), t1, R)
            if acc.all():
                break
        dt = np.where(acc, t_new, 0.0)
        TH, lp0 = TH + dt[:, None] * d, np.where(acc, lp_new, lp0)
        for k, v_ in (("dt", dt), ("ev", ev), ("box", box), ("exh", exh), ("fail", ~acc), ("s", s_of(th_of(TH)))):
            out[k].append(v_)
        out["sec"].append(time.time() - t0)
    return {k: np.array(v_) for k, v_ in out.items()}


# HMC yardstick from the production-kernel records: mean squared change of s over k sweeps
S_hmcA = Sa[-T:, aB] @ w
S_hmcP = Sc[-T:, pB] @ w


def msd_lag(x, k):
    k = max(int(round(k)), 1)
    return float(np.mean((x[k:] - x[:-k]) ** 2)) if k < len(x) else np.nan


lp(starts[:BATCH])  # compile outside the timings
print(f"\nslice settings (frozen): W0 {W0} s units, stepping-out budget {M_OUT}, shrink <= {N_SHRINK}, "
      f"{N_MOVE} moves per lane; HMC yardstick at {SEC_PER_SWEEP:.2f} s per sweep (32 lanes)")
res_all = {}
for lab, (sp, d) in variants.items():
    if sp == "theta":
        tlo, thi, blo, bhi = support(starts, d)
        bind = np.concatenate([blo, bhi])
        names_b, cnt = np.unique(owner[bind], return_counts=True)
        print(f"\n{lab}: parameters binding the support (lower and upper ends, {len(bind)}): "
              + ", ".join(f"{n_} {c_}" for n_, c_ in sorted(zip(names_b, cnt), key=lambda x: -x[1])[:5]))
    else:
        tlo, thi = np.full(len(starts), -np.inf), np.full(len(starts), np.inf)
        print(f"\n{lab}: no box in u")
    out = slice_chain(starts, d, sp)
    sec_move = float(np.median(out["sec"]))
    m_sl = max(int(round(SEC_PER_SWEEP / sec_move)), 1)     # slice moves in one sweep's time
    k_hmc = max(sec_move / SEC_PER_SWEEP, 1.0)              # sweeps in one slice move's time (>= 1)
    print(f"   {sec_move:.2f} s per move (32 lanes); equal time: {m_sl} slice moves vs {k_hmc:.1f} sweeps")
    s0 = s_of(starts)
    for p_lab, Shmc in (("A3b M", S_hmcA), ("M'", S_hmcP)):
        m = pop == p_lab
        supp = thi[m] - tlo[m]
        sx = np.concatenate([s0[None, m], out["s"][:, m]])
        msd = float(np.mean((sx[m_sl:] - sx[:-m_sl]) ** 2)) if m_sl < len(sx) else np.nan
        hmc = msd_lag(Shmc, k_hmc * m_sl if sec_move >= SEC_PER_SWEEP else 1)
        print(f"   {p_lab:5s}: support median {np.median(supp):.2f} [{np.percentile(supp, 10):.2f}, "
              f"{np.percentile(supp, 90):.2f}] (gap {abs(gap):.2f}); MSD at equal time {msd:.3f} vs HMC "
              f"{hmc:.3f} (ratio {msd / hmc if hmc > 0 else np.nan:.1f}); evaluations per move "
              f"{np.mean(out['ev'][:, m]):.1f}; bracket at the box {np.mean(out['box'][:, m]):.2f}, budget "
              f"exhausted {np.mean(out['exh'][:, m]):.2f}, shrink failures {np.mean(out['fail'][:, m]):.3f}; "
              f"s after {N_MOVE} moves - start: median {np.median(out['s'][-1, m] - s_of(starts[m])):+.2f}")
    res_all[lab] = {"space": sp, "d": d.astype(np.float32), "support": (tlo, thi), **out}
with open("c3b_agn_slice_screen.pkl", "wb") as f:
    pickle.dump({"results": res_all, "pop": pop, "gap": gap, "w": w,
                 "settings": dict(W0=W0, M_OUT=M_OUT, N_SHRINK=N_SHRINK, PATCH=PATCH, N_MOVE=N_MOVE)}, f)
print("\nsaved c3b_agn_slice_screen.pkl")
