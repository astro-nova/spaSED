# === G0 (AGN host, CPU, < 1 min; optional endpoint split a few min with the model): the frozen kernel by population ===
# Plan G0 (inherited-geometry audit, 2026-10-15). No new sampling. C2c is the test: 64 lanes continued 600 sweeps at
# beta = 1 with the pilot's FROZEN band and adaptation (every lane: the top slot's step size, metric and integration
# time). A3b cold is a sanity check (16 sweeps of per-chain re-adaptation on the pilot's band).
# Populations: C2's end configuration of each C2c lane (L, H, M' = arrivals in M; free/biased arms pooled, counts
# by arm printed). "M' (held out)": the lanes not used to learn the direction (C2 repetition 2).
# Observables: K1a's provisional direction s = S @ w (split-A fit, exactly as K1b; unit one within-chain sd), V,
# and the N_FAST summaries with the shortest pooled tau (name-free "fast" controls).
# Per population, last third (main) and whole run (check):
#   1. acceptance (mean Metropolis probability), divergence rate, leapfrog counts. Fixed-length HMC uses one L per
#      batch (jitter per batch) and a divergence only sets a flag, so counts are equal within a batch by
#      construction (checked below); then one-sweep HMC movement IS movement per unit HMC cost.
#   2. one-sweep MSD: HMC alone (kernel_change), slice part (local - kernel; UNCOSTED: slice evaluation counts were
#      not saved), full update.
#   3. multi-lag MSD(k) = E[(x_{t+k} - x_t)^2], k in LAGS, after removing each lane's linear drift. MSD(k)/k flat in
#      k -> genuine diffusion; falling -> per-sweep motion is mostly reversible jitter, and the useful diffusion
#      coefficient is the large-k slope MSD(K)/K (K the largest lag <= half the window; few pairs, noisy).
#   4. diffusion check. tau convention: pooled_tau, tau = 1 + 2 sum rho. AR(1) with lag-1 correlation rho:
#      E[dx^2] = 2 s^2 (1 - rho), tau = (1 + rho) / (1 - rho) = 2 (1 + rho) s^2 / E[dx^2] -> 4 s^2 / E[dx^2] as
#      rho -> 1 (the factor would be 2 under the e-folding convention). Compared: measured tau (raw and after
#      detrending) against 4 s_w^2 / MSD(1) and 4 s_w^2 / (MSD(K)/K), and with K1a's tau ~ 96. Crossing estimate
#      for s: sigma_p^2 / (MSD(K)/K), sigma_p^2 the pooled variance of s over A3b M and C2c M' (the distance).
# Readings (pre-stated in the plan; descriptive, G2 decides):
#   M' accepts less / diverges more at the same frozen step -> stiffer there; supports the mismatch (arm 3 should
#     help more than arm 2).
#   equal acceptance, normal movement along V and the fast summaries, low movement along s only -> metric scale or
#     orientation along that direction wrong for M', or the posterior genuinely narrow there (G1 separates, G2
#     decides).
#   equal acceptance, equal MSD, measured tau consistent with the diffusion estimate -> a long distance at a normal
#     rate; argues against a population-specific mismatch, not against a uniform mis-scaling along s (arm 2).
#     Whether G2 still runs is then a decision on the result.
#   Judge movement by the large-k slope as well as lag 1 (here and in G2): more jitter is not more diffusion.
# Screening heuristic for "differs": the 90% lane-bootstrap interval of the M'/L ratio excludes 1 AND the point
# estimate is outside [0.8, 1.25]. Not a calibrated test. Good acceptance does not exclude poor geometry.
# Caveats: the direction was learned partly from these records (A3b M chains, C2c M' split A); L and H are not in
# its training set. M' lanes still drift (mean drift per 100 sweeps printed). Unavailable diagnostics are reported as
# unavailable: A3b has no divergences, leapfrog counts or kernel/slice split; neither run has slice cost or
# per-population wall time.
# Optional ENDPOINT_SPLIT (needs model with the pilot's emulator, obs_list, sm, spatial_priors): ln L and each prior
# term at C2c's two stored states per lane (sweep 0, end), M' and H against L. Prints the pilot's reference first:
# with exact joint prior draws V = ln L (the prior terms are outside V); omitted spatial priors would enter V. Point
# values at states are not weights.
# Needs u4_agn_plan.pkl, a3b_agn.pkl, c2_agn_roundtrip.pkl, c2c_agn_relax.pkl (+ pt_pilot_agn.pkl for the split).
# Saves g0_agn_diag.pkl.
# NOTE AFTER THE RUN (2026-10-15): with each lane's drift removed inside a finite window, MSD(k) saturates at
# 2 s_w^2 once k >> the local tau, so "4 s_w^2/(MSD(K)/K)" -> 2K and the "crossing" estimate are window artifacts
# (~200 for every observable, incl. the tau ~ 2 controls). Read the slow component from tau raw vs detrended, not
# from those columns; measuring it needs non-detrended MSD over long records (plan, G0 result).
import pickle, numpy as np
import spased.fitting.jax_umbrella as ju

assert TAG == "agn"
ENDPOINT_SPLIT, LAGS, N_FAST, N_BOOT, SEED, OUT = False, (1, 5, 25, 100), 2, 2000, 3, "g0_agn_diag.pkl"
rng = np.random.default_rng(SEED)

# ---- configurations, A3b, C2 labels, C2c records (as C2c / K1a) ----
with open("u4_agn_plan.pkl", "rb") as f:
    P4 = pickle.load(f)
Wcv, cen, route = np.stack([P4["w1"], P4["w2"]], axis=1), np.asarray(P4["clusters"]), list(P4["route"])
L_ID, M_ID, H_ID = route[0], route[1], route[2]
nearest = lambda Z: np.argmin(((Z[..., None, :] - cen) ** 2).sum(-1), axis=-1)
with open("a3b_agn.pkl", "rb") as f:
    A3 = pickle.load(f)
names = list(A3["names"])
J = len(names)
a3 = A3["out"]["cold_real"]
Sa = np.asarray(a3["S"], float)                                      # (n, chains, J)
la = nearest(Sa[len(Sa) // 2:] @ Wcv)
maj = np.array([np.bincount(la[:, j], minlength=len(cen)).argmax() for j in range(la.shape[1])])
a_ch = np.flatnonzero(maj == M_ID)
with open("c2_agn_roundtrip.pkl", "rb") as f:
    D = pickle.load(f)
N = D["settings"]["N_LANE"]
end_c, rep_of, arm = [], [], []
for r, rec in enumerate(D["reps"]):
    S_f = np.asarray(rec["free"][0], float)
    labs = nearest(S_f[len(S_f) // 2:] @ Wcv)
    end_c += [np.bincount(labs[:, i], minlength=len(cen)).argmax() for i in range(2 * N)]
    rep_of += [r] * (2 * N)
    arm += ["free"] * N + ["biased"] * N
end_c, rep_of, arm = np.array(end_c), np.array(rep_of), np.array(arm)
with open("c2c_agn_relax.pkl", "rb") as f:
    C = pickle.load(f)
Sc = np.asarray(C["summaries"], float)[:, 1:]                        # (n, 64 lanes, J); slot 0 dropped
n = len(Sc)
assert len(C["V"]) == n, "C2c summaries are not per sweep (trace_every != 1)"
sd_ref = np.asarray(C["state"]["sd_ref"], float)
KC = np.asarray(C["kernel_change"], float)[:, 1:] * sd_ref           # HMC alone, summary units
LC = np.asarray(C["local_change"], float)[:, 1:] * sd_ref            # full update (HMC + slices)
Vc = np.asarray(C["V"], float)[:, 1:]
acc = np.asarray(C["acceptance"], float)[:, 1:]
div = np.asarray(C["divergent"], bool)[:, 1:]
nlf = np.asarray(C["n_leapfrog"], float)[:, 1:]
dS = np.diff(Sc, axis=0)
dev = np.nanmax(np.abs(dS - LC[1:])) / max(np.nanmax(np.abs(dS)), 1e-30)
eps_l = np.asarray(C["step_size"], float)[1:]
print(f"C2c: {n} sweeps, {Sc.shape[1]} lanes, {J} summaries; frozen step sizes: {len(np.unique(eps_l))} distinct "
      f"({eps_l.min():.4g}-{eps_l.max():.4g}); sweep differences vs local_change: max rel. deviation {dev:.1e}")

# ---- K1a's provisional direction (split A, as K1b) ----
p_ln = np.flatnonzero(end_c == M_ID)
T = min(500, n - 40, len(Sa) // 2)
S_k = np.concatenate([Sa[-T:, a_ch], Sc[-T:, p_ln]], axis=1)
is_a = np.r_[np.ones(len(a_ch), bool), np.zeros(len(p_ln), bool)]
split = np.r_[np.arange(len(a_ch)) % 2, rep_of[p_ln]]
q = ju.quench_direction(S_k[:, split == 0], toward=is_a[split == 0], late=0.0)
w = q["weights"]
top = np.argsort(-np.abs(np.nan_to_num(q["corr"])))[:6]
print(f"direction s (split A, {T} records): carried by " + ", ".join(f"{names[j]} {q['corr'][j]:+.2f}" for j in top))

MP = "M'"
pops = {"L": np.flatnonzero(end_c == L_ID), "H": np.flatnonzero(end_c == H_ID), MP: p_ln,
        "M' (held out)": p_ln[rep_of[p_ln] == 1]}
pops = {p: ln for p, ln in pops.items() if len(ln)}
assert "L" in pops and MP in pops, "no L or M' lanes among C2c's"
others = [p for p in (MP, "M' (held out)", "H") if p in pops]
for p, ln in pops.items():
    print(f"   {p:14s}: {len(ln):2d} lanes (free {np.sum(arm[ln] == 'free')}, biased {np.sum(arm[ln] == 'biased')})")
lab_last = nearest(Sc[2 * n // 3:] @ Wcv)
left = [i for i in range(Sc.shape[1]) if np.mean(lab_last[:, i] == end_c[i]) < 0.5]
print(f"lanes outside their C2 configuration for most of the last third: {len(left)}")

# ---- observables ----
win = {"last third": slice(2 * n // 3, n), "whole run": slice(1, n)}
tau_all = ju.pooled_tau(Sc[win["last third"]])
ok = [j for j in np.argsort(tau_all) if np.isfinite(tau_all[j]) and np.std(Sc[win["last third"], :, j]) > 0]
fast = ok[:N_FAST]
dV = np.vstack([np.full((1, Vc.shape[1]), np.nan), np.diff(Vc, axis=0)])
obs = {"s": (Sc @ w, KC @ w, LC @ w), "V": (Vc, None, dV)}
for j in fast:
    obs[names[j]] = (Sc[:, :, j], KC[:, :, j], LC[:, :, j])
print("fast controls (shortest pooled tau, last third): "
      + ", ".join(f"{names[j]} (tau {tau_all[j]:.1f})" for j in fast))


def detrend(x):
    """Each lane's linear drift removed; x (T, lanes) -> (residual, slope per sweep)."""
    t = np.arange(len(x)) - (len(x) - 1) / 2
    xc = x - x.mean(0)
    b = (t[:, None] * xc).sum(0) / (t ** 2).sum()
    return xc - t[:, None] * b, b


def lane_stats(x, dk, df):
    """Per-lane statistics on one window (arrays (T, lanes))."""
    xd, slope = detrend(x)
    out = {"var_w": np.var(xd, axis=0), "drift100": 100 * slope, "msd1_full": np.nanmean(df ** 2, axis=0)}
    if dk is not None:
        out["msd1_hmc"] = np.nanmean(dk ** 2, axis=0)
        out["msd1_slice"] = np.nanmean((df - dk) ** 2, axis=0)
    for k in LAGS:
        out[f"msd{k}"] = (np.mean((xd[k:] - xd[:-k]) ** 2, axis=0) if k < len(xd)
                          else np.full(x.shape[1], np.nan))
    return out, xd


def boot_ratio(a, b):
    """Ratio of lane means a / b with a 90% bootstrap interval over lanes."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = np.nanmean(a) / np.nanmean(b)
    bs = [np.nanmean(rng.choice(a, len(a))) / np.nanmean(rng.choice(b, len(b))) for _ in range(N_BOOT)]
    lo, hi = np.nanpercentile(bs, [5, 95])
    flag = (lo > 1 or hi < 1) and not (0.8 <= r <= 1.25)
    return f"{r:.2f} [{lo:.2f}, {hi:.2f}]{' DIFFERS' if flag else ''}", (r, lo, hi, flag)


res = {"names": names, "w": w, "fast": [names[j] for j in fast], "lags": LAGS, "pops": pops, "c2c": {}}

# ---- leapfrog check ----
n_batch = np.array([len(g) for g in C["groups"]])
n_dist = np.array([len(np.unique(nlf[t])) for t in range(n)])
print(f"\nleapfrog counts: distinct values among lanes <= local-kernel batches in {np.mean(n_dist <= n_batch):.0%} of "
      f"sweeps (max distinct {n_dist.max()}, median batches {np.median(n_batch):.0f}); mean per sweep by population: "
      + ", ".join(f"{p} {np.mean(nlf[1:, ln]):.1f}" for p, ln in pops.items()))

# ---- C2c by population ----
sA, sC = Sa @ w, Sc @ w
sig_p2 = float(np.var(np.concatenate([sA[len(sA) // 2:, a_ch].ravel(), sC[2 * n // 3:, p_ln].ravel()])))
for wn, sl in win.items():
    Tw = sl.stop - sl.start
    K = max(k for k in LAGS if k <= Tw // 2)
    print(f"\n=== C2c, {wn} (sweeps {sl.start}-{sl.stop - 1}); large lag K = {K} ===")
    R = res["c2c"][wn] = {}
    acc_l = {p: np.mean(acc[sl][:, ln], axis=0) for p, ln in pops.items()}
    div_l = {p: np.mean(div[sl][:, ln], axis=0) for p, ln in pops.items()}
    for p, ln in pops.items():
        print(f"   {p:14s}: acceptance {np.mean(acc_l[p]):.3f} (lanes 10-90% {np.percentile(acc_l[p], 10):.3f}-"
              f"{np.percentile(acc_l[p], 90):.3f}); divergent {np.mean(div_l[p]):.2%} of transitions")
    for p in others:
        print(f"   {p} / L: acceptance {boot_ratio(acc_l[p], acc_l['L'])[0]}; divergence rate "
              + (boot_ratio(div_l[p], div_l['L'])[0] if np.mean(div_l['L']) > 0 else "n/a (no divergences in L)"))
    R["acceptance"], R["divergent"] = acc_l, div_l
    for name, (x, dk, df) in obs.items():
        print(f"   -- {name} --")
        R[name] = {}
        for p, ln in pops.items():
            st, xd = lane_stats(x[sl][:, ln], None if dk is None else dk[sl][:, ln], df[sl][:, ln])
            sw2 = np.mean(st["var_w"])
            m1, mK = np.mean(st["msd1_full"]), np.mean(st[f"msd{K}"])
            tau_raw = float(ju.pooled_tau(x[sl][:, ln][..., None])[0])
            tau_dt = float(ju.pooled_tau(xd[..., None])[0])
            slope = [np.mean(st[f"msd{k}"]) / k / np.mean(st["msd1"]) for k in LAGS if k <= Tw // 2]
            hmc = (f"HMC {np.mean(st['msd1_hmc']) / sw2:.3g}, slices (uncosted) {np.mean(st['msd1_slice']) / sw2:.3g}, "
                   if dk is not None else "HMC n/a (V after slices only), ")
            line = (f"   {p:14s}: MSD(1)/s_w^2 {hmc}full {m1 / sw2:.3g}; MSD(k)/k relative to k=1 "
                    f"{np.round(slope, 2).tolist()}; tau raw {tau_raw:.0f} / detrended {tau_dt:.0f} vs "
                    f"4 s_w^2/MSD(1) {4 * sw2 / m1:.0f}, 4 s_w^2/(MSD(K)/K) {4 * sw2 * K / mK:.0f}; "
                    f"drift/100 sweeps {np.median(st['drift100']) / np.sqrt(sw2):+.2f} s_w")
            if name == "s":
                line += f"; crossing sigma_p^2/(MSD(K)/K) {sig_p2 * K / mK:.0f} sweeps"
            print(line)
            R[name][p] = dict(st, sw2=sw2, tau_raw=tau_raw, tau_detrended=tau_dt, slope_rel=slope, K=K)
        for p in others:
            a_, b_ = R[name][p], R[name]["L"]
            key = "msd1_hmc" if dk is not None else "msd1_full"
            ra = boot_ratio(a_[key] / a_["sw2"], b_[key] / b_["sw2"])[0]
            rK = boot_ratio(a_[f"msd{K}"] / K / a_["sw2"], b_[f"msd{K}"] / K / b_["sw2"])[0]
            print(f"   {p} / L ({name}, per s_w^2): MSD(1) {'HMC' if dk is not None else 'full'} {ra}; MSD(K)/K {rK}")
print(f"\nK1a's tau ~ 96 (A3b M + C2c M', T = 494); pooled spread of s over A3b M and C2c M': sigma_p^2 = {sig_p2:.2f} "
      f"(s_w = 1 by construction on K1a's records)")

# ---- A3b sanity check (cold_real; re-adapted per chain, 16 sweeps, pilot band) ----
step = np.asarray(a3["step_size"], float)
acc_a = np.asarray(a3["acc"], float)
ha = slice(len(Sa) // 2, len(Sa))
Ta = ha.stop - ha.start
Ka = max(k for k in LAGS if k <= Ta // 2)
origin = np.where(np.arange(Sa.shape[1]) < Sa.shape[1] // 2, "pilot", "U1")
print(f"\n=== A3b cold_real, late half ({Ta} sweeps), {Sa.shape[1]} chains; divergences, leapfrog counts and the "
      f"HMC/slice split were not saved ===")
CNm = {L_ID: "L", M_ID: "M", H_ID: "H"}
res["a3b"] = {}
for c in sorted(set(maj)):
    for o in ("pilot", "U1"):
        ch = np.flatnonzero((maj == c) & (origin == o))
        if not len(ch):
            continue
        x = sA[ha][:, ch]
        df = np.diff(sA[:, ch], axis=0)[ha.start - 1:ha.stop - 1]
        st, xd = lane_stats(x, None, df)
        sw2 = np.mean(st["var_w"])
        slope = [np.mean(st[f"msd{k}"]) / k / np.mean(st["msd1"]) for k in LAGS if k <= Ta // 2]
        tau_dt = float(ju.pooled_tau(xd[..., None])[0])
        g = f"{CNm.get(c, c)}/{o}"
        res["a3b"][g] = dict(st, chains=ch, step=step[ch], sw2=sw2, tau_detrended=tau_dt)
        print(f"   {g:9s} ({len(ch):2d}): step {np.median(step[ch]):.4g} [{step[ch].min():.4g}, {step[ch].max():.4g}]; "
              f"acceptance {np.mean(acc_a[ha][:, ch]):.3f}; s: MSD(1)/s_w^2 {np.mean(st['msd1_full']) / sw2:.3g}, "
              f"MSD(k)/k rel. {np.round(slope, 2).tolist()}, tau detrended {tau_dt:.0f} vs 4 s_w^2/(MSD(K)/K) "
              f"{4 * sw2 * Ka / np.mean(st[f'msd{Ka}']):.0f}")
m_ch, o_ch = np.flatnonzero(maj == M_ID), np.flatnonzero(maj != M_ID)
if len(m_ch) and len(o_ch):
    print(f"   step size M / other chains: {boot_ratio(step[m_ch], step[o_ch])[0]} (16 dual-averaging updates from the "
          "inherited step; each chain's re-fitted metric can absorb part of the stiffness)")

# ---- optional: ln L and prior terms at C2c's two stored states per lane ----
if ENDPOINT_SPLIT:
    import jax, jax.numpy as jnp
    import spased.fitting.jax_pt as jpt
    from spased.fitting.jax_smc import _as_prior_set
    with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
        pt = pickle.load(f)
    print(f"\n=== endpoint split; pilot reference: {pt.get('reference', 'not recorded in the pilot result')} ===")
    assert getattr(model, "emulator", None) is not None, "set model.emulator (the pilot's emulator)"
    model.set_parameters(pt["theta_ref"])
    lay = model.layout
    sp_set = _as_prior_set(spatial_priors)
    target, _ = jpt._cached_scene_target(
        obs_list, model, sm, spatial_priors, sp_set, pt["preconditioners"],
        tuple(float(b) for b in pt["band_betas"]), "auto", "auto", 5, 0.1, 8, None, None, True, 1)
    q_set, omitted, desc = jpt._scene_reference(model, sp_set, "auto")
    print(f"   reference rebuilt here: {desc}")
    sp_list = list(sp_set.priors) if sp_set is not None else []
    kept = {id(p) for p in (q_set.priors if q_set is not None else [])}
    om = [i for i, p in enumerate(sp_list) if id(p) not in kept]
    kp = [i for i, p in enumerate(sp_list) if id(p) in kept]
    sp_names = [type(p).__name__ + (f"({','.join(p.param_names)})" if hasattr(p, "param_names") else "")
                for p in sp_list]
    cb = max(target["coordinate_bands"], key=lambda b: b["beta"])
    assert abs(cb["beta"] - 1.0) < 1e-6, "no beta = 1 coordinate band"
    p1d = lay.build_log_prior()
    lo_b, hi_b = np.asarray(target["slice"]["lo"], float), np.asarray(target["slice"]["hi"], float)

    def terms(th):
        prm = lay.unpack(th)
        log_ref_u, _ = cb["parts"](cb["to_u"](th))
        return jnp.stack([target["V_theta"](th), p1d(th), log_ref_u]
                         + [jnp.asarray(p.log_prior(prm, lay), th.dtype) for p in sp_list])

    f_terms = jax.jit(jax.vmap(terms))

    def batched(X, B=32):
        out = []
        for i in range(0, len(X), B):
            blk = X[i:i + B]
            m = len(blk)
            if m < B:
                blk = np.concatenate([blk, np.repeat(blk[-1:], B - m, axis=0)])
            out.append(np.asarray(f_terms(jnp.asarray(blk, jnp.float32)), float)[:m])
        return np.concatenate(out)

    assert int(np.asarray(C["ladder_sweeps"])[0]) == 0
    ends = {"sweep 0": (np.asarray(C["ladder_samples"], float)[0, 1:], Vc[0]),
            f"sweep {n - 1}": (np.asarray(C["state"]["theta"], float)[1:], Vc[-1])}
    res["endpoint"] = {"reference": pt.get("reference"), "terms": sp_names, "omitted": [sp_names[i] for i in om]}
    for en, (X, V_rec) in ends.items():
        Z = batched(np.clip(X, lo_b, hi_b))
        sp = Z[:, 3:]
        lnL = Z[:, 0] - sp[:, om].sum(1)
        lnJ = Z[:, 2] - Z[:, 1] - sp[:, kp].sum(1)
        tot_th = lnL + Z[:, 1] + sp.sum(1)
        cols = {"V": Z[:, 0], "ln L": lnL, "1-D priors": Z[:, 1], **{sp_names[i]: sp[:, i] for i in range(len(sp_list))},
                "log-Jacobian (u, + const)": lnJ, "ln L + ln p (theta)": tot_th, "... + log-Jacobian (u)": tot_th + lnJ}
        res["endpoint"][en] = cols
        print(f"   -- {en}: recomputed V vs recorded, max |diff| {np.max(np.abs(Z[:, 0] - V_rec)):.2g} --")
        for cn, v in cols.items():
            med = {p: np.median(v[ln]) for p, ln in pops.items() if len(ln)}
            print(f"      {cn:28s}: L {med['L']:+12.2f}; M' - L {med[MP] - med['L']:+8.2f} "
                  f"(lanes 10-90% {np.percentile(v[pops[MP]] - med['L'], 10):+.1f} to "
                  f"{np.percentile(v[pops[MP]] - med['L'], 90):+.1f})"
                  + (f"; H - L {med['H'] - med['L']:+8.2f}" if "H" in med else ""))

with open(OUT, "wb") as f:
    pickle.dump(res, f)
print(f"\nsaved {OUT}")
