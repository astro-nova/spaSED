# === G0b + G1' (AGN host; no sampling, no likelihood evaluations; ~minutes): slow scale of s, metric scale along s ===
# Plan G (after G0 and its review, 2026-10-15). Three parts, all from saved records:
#   A. G0b, corrected multi-lag MSD. No per-lane detrending (it deleted the slow excursions G0 wanted to see):
#      each population's mean trajectory is subtracted at every sweep (removes the shared relaxation after arrival,
#      keeps each lane's own excursion), rescaled by n/(n-1); lags LAGS over the whole C2c run. Saturation level
#      2 Var printed alongside. Plus the spread across lanes of 100-sweep block means (do lanes converge?).
#   B. Absolute lag-1 check: G0's "same short-lag movement" rested on ratios divided by detrended window variances.
#      Here HMC-only lag-1 MSD along s (kernel_change) in absolute s units (K1a's), M'/L with a lane bootstrap.
#   C. G1', the frozen kernel's scale along s. HMC runs in z with identity mass: theta = to_theta(fwd(z)), to_theta
#      the pilot's beta = 1 band (amplitude map, mass_chol, coarse correction, centring), fwd the top slot's adapted
#      metric (u = sig (z + U (s U^T z))). The metric's implied variance of s at a state is |g|^2, g = ds/dz by
#      autodiff (exact for the given w; s is linear in theta, theta(z) is not, so g varies by state). Ratio
#      R = actual variance / |g|^2, for s and the two G0 fast controls (tau, log_lagn_5500[mid]; they mix in ~2
#      sweeps, so R ~ 1 is the built-in check). NO tau conversion: s mixes fast and slow components, so R along s
#      is a weighted average of per-direction ratios and does not map to a relaxation time.
#      "Actual variance" (neither is Var_pi): (i) within-population, from C2c's whole-run summaries (part A's
#      centring); (ii) the stored-state ensemble (A3b cold_real states every 25 sweeps, late half; C2c's sweep-0 and
#      end states), pooled or within-chain centred. Pooled lane counts are not posterior weights.
#      Spectrum of Cov(z) over the stored states, CROSS-FITTED BY CHAIN: top K_TOP directions fitted on split A
#      (A3b even chains + C2 repetition 1's lanes), variance along them measured on split B (the rest), and the
#      reverse. In-sample eigenvalues are printed only next to the Marchenko-Pastur edge (1 + sqrt(D/n))^2 for
#      nominal and effective n (TAU_SLOW assumed); they are NOT evidence. Held-out variance along a fixed direction
#      is unbiased for the ensemble's variance there; its relative noise ~ sqrt(2 / n_eff). The direction g_hat
#      (mean gradient on the fit split) is evaluated on the other split; its overlap f_k = (v_k . g_hat)^2 with the
#      held-out directions decomposes R_lin = g_hat^T Cov_B(z) g_hat = sum_k f_k lam_k + remainder.
# Reading (pre-stated screening heuristics, not calibrated tests; 2026-10-15 review):
#   check: controls R in [0.5, 2] (both variance definitions) -> the measurement is credible; otherwise stop and fix
#     the coordinate / variance definition first.
#   mis-scaled along s: held-out R_s >= 4 and >= 4x the larger control R, in both splits -> run arm 2 with pooled
#     L/M/M'/H training states and report R for both metrics (does the re-adaptation change the scale?). This also
#     motivates K1b run 3's direction M^{-1} a as a frozen rank-one metric correction (acceptance decides whether
#     the other constraints allow it).
#   calibrated along s: R_s <= 2 (held out, both centrings) -> skip G2; s is slow for other reasons (curvature,
#     collective structure): collective moves or path methods, with the local kernel cleared.
#   otherwise unresolved.
#   separately: held-out lam_k >= 4 in both splits on directions carrying little of g_hat (sum f_k < 0.1) -> general
#     mis-scaling; arm 2 may still be worth running as a metric improvement, but then it is NOT a test of s.
# Needs model (with the pilot's emulator), obs_list, sm, spatial_priors (for the band transforms only);
# pt_pilot_agn.pkl, g0_agn_diag.pkl, c2_agn_roundtrip.pkl, c2c_agn_relax.pkl, a3b_agn_states_cold_real.npy.
# Saves g1p_agn_scale.pkl.
import pickle, numpy as np, jax, jax.numpy as jnp
from tqdm.auto import tqdm
import spased.dev.jax_pt_dev as jpt
from spased.fitting.prior_draws import _as_prior_set
from spased.fitting.diagnostics import summary_matrix

assert TAG == "agn"
LAGS, K_TOP, TAU_SLOW, N_BOOT, SEED, BATCH, OUT = (1, 5, 25, 50, 100, 200), 10, 150, 2000, 5, 16, "g1p_agn_scale.pkl"
KEEP_A3B = 25                                   # A3b's state cadence (sweeps)
rng = np.random.default_rng(SEED)

with open("g0_agn_diag.pkl", "rb") as f:
    G0 = pickle.load(f)
w, names, pops = np.asarray(G0["w"], float), list(G0["names"]), dict(G0["pops"])
fast = [names.index(nm) for nm in G0["fast"]]
OBS = ["s"] + [names[j] for j in fast]
with open("c2_agn_roundtrip.pkl", "rb") as f:
    D2 = pickle.load(f)
rep_of = np.concatenate([[r] * (2 * D2["settings"]["N_LANE"]) for r in range(len(D2["reps"]))])
with open("c2c_agn_relax.pkl", "rb") as f:
    C = pickle.load(f)
Sc = np.asarray(C["summaries"], float)[:, 1:]
n = len(Sc)
sd_ref = np.asarray(C["state"]["sd_ref"], float)
KC = np.asarray(C["kernel_change"], float)[:, 1:] * sd_ref
series = {"s": Sc @ w, **{names[j]: Sc[:, :, j] for j in fast}}
dk_s = KC @ w
res = {"obs": OBS, "pops": pops, "lags": LAGS}


def boot_ratio(a, b):
    """Ratio of lane means a / b with a 90% bootstrap interval over lanes."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = np.nanmean(a) / np.nanmean(b)
    bs = [np.nanmean(rng.choice(a, len(a))) / np.nanmean(rng.choice(b, len(b))) for _ in range(N_BOOT)]
    lo, hi = np.nanpercentile(bs, [5, 95])
    return f"{r:.2f} [{lo:.2f}, {hi:.2f}]", (r, lo, hi)


def centred(x, ln):
    """Sweeps 1.. of a population's lanes minus the population's mean trajectory, rescaled by sqrt(n / (n - 1))."""
    y = x[1:, ln]
    return (y - y.mean(1, keepdims=True)) * np.sqrt(len(ln) / (len(ln) - 1))


# ---- A: corrected multi-lag MSD (whole run) ----
print(f"=== A. multi-lag MSD, population mean trajectory removed (no per-lane detrending), sweeps 1-{n - 1} ===")
res["A"] = {}
for o in OBS:
    print(f"   -- {o} (absolute units{'; s in K1a within-chain sd' if o == 's' else ''}) --")
    res["A"][o] = {}
    for p, ln in pops.items():
        if len(ln) < 3:
            continue
        y = centred(series[o], ln)
        msd = np.array([np.mean((y[k:] - y[:-k]) ** 2) if k < len(y) else np.nan for k in LAGS])
        var_c = float(np.mean(np.var(y, axis=0)))            # within-lane, around the lane's own mean
        res["A"][o][p] = {"msd": msd, "var_within": var_c, "var_total": float(np.mean(y ** 2))}
        print(f"   {p:14s}: MSD(k) {np.round(msd, 3).tolist()}; MSD(k)/k {np.round(msd / np.array(LAGS), 4).tolist()}; "
              f"saturation 2 Var {2 * np.mean(y ** 2):.3f} (within-lane 2 Var {2 * var_c:.3f})")
print("   spread of s across lanes, by 100-sweep block (variance of block means; falling -> lanes converge):")
for p, ln in pops.items():
    xs = series["s"][1:, ln]
    nb = len(xs) // 100
    bv = [float(np.var(xs[b * 100:(b + 1) * 100].mean(0), ddof=1)) for b in range(nb)]
    res["A"].setdefault("block_var_s", {})[p] = bv
    print(f"   {p:14s}: {np.round(bv, 3).tolist()}")

# ---- B: absolute lag-1 HMC movement along s ----
print("\n=== B. HMC-only lag-1 MSD along s, absolute (K1a units) ===")
res["B"] = {}
for wn, sl in (("last third", slice(2 * n // 3, n)), ("whole run", slice(1, n))):
    m1 = {p: np.mean(dk_s[sl][:, ln] ** 2, axis=0) for p, ln in pops.items()}
    res["B"][wn] = m1
    print(f"   {wn}: " + ", ".join(f"{p} {np.mean(v):.4f}" for p, v in m1.items()))
    for p in [q for q in pops if q != "L"]:
        print(f"      {p} / L: {boot_ratio(m1[p], m1['L'])[0]}")

# ---- C: the frozen kernel's coordinates z ----
with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pt = pickle.load(f)
assert getattr(model, "emulator", None) is not None, "set model.emulator (the pilot's emulator)"
model.set_parameters(pt["theta_ref"])
A_sum, names_m = summary_matrix(model)
assert list(names_m) == names, "summary names differ from G0's"
target, _ = jpt._cached_scene_target(
    obs_list, model, sm, spatial_priors, _as_prior_set(spatial_priors), pt["preconditioners"],
    tuple(float(b) for b in pt["band_betas"]), "auto", "auto", 5, 0.1, 8, None, None, True, 1)
lane_slot = 1                                                  # every C2c lane: the top slot's settings
band = target["bands"][int(np.asarray(C["band_of_slot"])[lane_slot])]
met = C["state"]["metric"]
assert met.get("sig") is not None, "C2c has no adapted metric"
spread = max(float(np.max(np.abs(np.asarray(met[k])[1:] - np.asarray(met[k])[1:2]))) for k in ("sig", "U", "s"))
sig, U, sv = (jnp.asarray(np.asarray(met[k], np.float32)[lane_slot]) for k in ("sig", "U", "s"))
fwd, inv = jpt._metric_maps(sig, U, sv)
lo_b, hi_b = np.asarray(target["slice"]["lo"], float), np.asarray(target["slice"]["hi"], float)
AO = jnp.asarray(np.stack([A_sum @ w] + [A_sum[:, j] for j in fast], axis=1), jnp.float32)   # (ndim, 3)
print(f"\n=== C. frozen kernel coordinates: band beta {band['beta']:g}, metric rank {U.shape[1]}, lanes' metrics "
      f"identical up to {spread:.1e}; n_local {C['settings'].get('n_local')}, step {np.asarray(C['step_size'])[1]:.4g} ===")

f_z = jax.jit(jax.vmap(lambda th: inv(band["to_u"](th))))
f_th = jax.jit(jax.vmap(lambda z: band["to_theta"](fwd(z))))
f_g = jax.jit(jax.vmap(jax.jacrev(lambda z: band["to_theta"](fwd(z)) @ AO)))                 # (B, 3, ndim)


def batched(f, X, desc):
    out = []
    for i in tqdm(range(0, len(X), BATCH), desc=desc, leave=False):
        blk = X[i:i + BATCH]
        m = len(blk)
        if m < BATCH:
            blk = np.concatenate([blk, np.repeat(blk[-1:], BATCH - m, axis=0)])
        out.append(np.asarray(f(jnp.asarray(blk, jnp.float32)))[:m])
    return np.concatenate(out)


# stored states: A3b cold_real (late half, every 25 sweeps) and C2c (sweep 0, end); groups = chains / lanes
Xa = np.load("a3b_agn_states_cold_real.npy")[:, 1:].astype(float)
Xa = Xa[len(Xa) // 2:]                                          # (k, 24, ndim)
ka, na = Xa.shape[0], Xa.shape[1]
assert int(np.asarray(C["ladder_sweeps"])[0]) == 0
X0, X1 = np.asarray(C["ladder_samples"], float)[0, 1:], np.asarray(C["state"]["theta"], float)[1:]
nc = len(X0)
TH = np.concatenate([Xa.transpose(1, 0, 2).reshape(-1, Xa.shape[-1]), X0, X1])
grp = np.concatenate([np.repeat(np.arange(na), ka), na + np.arange(nc), na + np.arange(nc)])
splt = np.concatenate([np.repeat(np.arange(na) % 2, ka), rep_of, rep_of])
src = np.concatenate([np.full(na * ka, "a3b"), np.full(2 * nc, "c2c")])
TH = np.clip(TH, lo_b, hi_b)
Z = batched(f_z, TH, "theta -> z").astype(np.float64)
back = batched(f_th, Z[:BATCH * 2], "z -> theta check")
print(f"{len(TH)} stored states ({na} A3b chains x {ka}, {nc} C2c lanes x 2), D = {Z.shape[1]}; round trip theta -> z "
      f"-> theta max |diff| {np.max(np.abs(back - TH[:BATCH * 2])):.2e}")
G = batched(f_g, TH, "ds/dz").astype(np.float64)                # (n_states, 3, D)
g2 = np.sum(G ** 2, axis=2)                                     # metric-implied Var of each observable, per state
S_obs = TH @ np.asarray(AO, float)                              # observables at the stored states
for i, o in enumerate(OBS):
    print(f"   |g|^2 ({o}): median {np.median(g2[:, i]):.4g}, 10-90% {np.percentile(g2[:, i], 10):.4g}-"
          f"{np.percentile(g2[:, i], 90):.4g}")

# (i) within-population variance from C2c's whole-run series, against |g|^2 at that population's C2c states
print("\n   R from C2c's whole-run within-lane variance (population mean trajectory removed; and including the lanes' "
      "offsets) / median |g|^2 at the population's C2c states:")
res["R_series"] = {}
for p, ln in pops.items():
    if len(ln) < 3:
        continue
    rows = np.flatnonzero((src == "c2c") & np.isin(grp - na, ln))
    vals = [(res["A"][o][p]["var_within"] / np.median(g2[rows, i]), res["A"][o][p]["var_total"] / np.median(g2[rows, i]))
            for i, o in enumerate(OBS)]
    res["R_series"][p] = dict(zip(OBS, vals))
    print(f"   {p:14s}: " + ", ".join(f"{o} {a:.3g} (incl. lane offsets {b:.3g})" for o, (a, b) in zip(OBS, vals)))


def centre(X, g, how):
    """Rows centred on the set's mean ("pooled") or on each group's mean ("within"); (Xc, degrees of freedom)."""
    if how == "pooled":
        return X - X.mean(0), len(X) - 1
    Xc = np.array(X, dtype=float)
    for c in np.unique(g):
        m = g == c
        Xc[m] -= Xc[m].mean(0)
    return Xc, len(X) - len(np.unique(g))


def n_eff(mask):
    """Crude effective state count: per A3b chain min(states, span / TAU_SLOW + 1); C2c lanes min(2, 600 / TAU_SLOW + 1)."""
    tot = 0.0
    for c in np.unique(grp[mask]):
        k = int(np.sum(mask & (grp == c)))
        span = (k - 1) * KEEP_A3B if c < na else n - 1
        tot += min(k, span / TAU_SLOW + 1)
    return tot


# (ii) stored-state ensemble, cross-fitted by chain
res["C"] = {}
Dz = Z.shape[1]
for fit_s in (0, 1):
    A_m, B_m = splt == fit_s, splt != fit_s
    tag = f"fit {'AB'[fit_s]} -> held out {'BA'[fit_s]}"
    ne_A, ne_B = n_eff(A_m), n_eff(B_m)
    print(f"\n   --- {tag}: {A_m.sum()} / {B_m.sum()} states, n_eff ~ {ne_A:.0f} / {ne_B:.0f} (TAU_SLOW {TAU_SLOW}) ---")
    res["C"][tag] = {}
    for how in ("pooled", "within"):
        ZA, dA = centre(Z[A_m], grp[A_m], how)
        ZB, dB = centre(Z[B_m], grp[B_m], how)
        _, sv_A, Vt = np.linalg.svd(ZA, full_matrices=False)
        V = Vt[:K_TOP]
        lam_in = sv_A[:K_TOP] ** 2 / dA
        lam_ho = np.sum((ZB @ V.T) ** 2, axis=0) / dB
        mp_nom, mp_eff = (1 + np.sqrt(Dz / dA)) ** 2, (1 + np.sqrt(Dz / max(ne_A, 1))) ** 2
        print(f"   {how:6s}: in-sample top {np.round(lam_in, 1).tolist()} (MP edge {mp_nom:.0f} nominal, {mp_eff:.0f} at "
              f"n_eff; not evidence)")
        print(f"           held-out variance along them {np.round(lam_ho, 2).tolist()} (noise ~ x(1 +- "
              f"{np.sqrt(2 / max(ne_B, 1)):.2f}))")
        out = {"lam_in": lam_in, "lam_ho": lam_ho, "mp_nominal": mp_nom, "mp_eff": mp_eff, "n_eff": (ne_A, ne_B)}
        SB, _ = centre(S_obs[B_m], grp[B_m], how)
        for i, o in enumerate(OBS):
            gh = G[A_m, i].mean(0)
            gh /= np.linalg.norm(gh)
            cos_state = np.median(np.abs(G[B_m, i] @ gh) / np.sqrt(g2[B_m, i]))
            R_lin = float(np.sum((ZB @ gh) ** 2) / dB)
            R_emp = float(np.sum(SB[:, i] ** 2) / dB / np.mean(g2[B_m, i]))
            f_k = (V @ gh) ** 2
            expl = float(np.sum(f_k * lam_ho))
            out[o] = {"R_lin": R_lin, "R_emp": R_emp, "f_k": f_k, "explained": expl, "cos_state": cos_state}
            print(f"           {o:20s}: R_lin {R_lin:.3g}, R_emp {R_emp:.3g}; g_hat in top-{K_TOP}: sum f_k {f_k.sum():.3f}, "
                  f"sum f_k lam_k {expl:.3g}; per-state |cos(g, g_hat)| median {cos_state:.2f}")
        res["C"][tag][how] = out

# ---- summary against the pre-stated heuristics ----
print("\n=== reading (screening heuristics) ===")
for how in ("pooled", "within"):
    Rs = [res["C"][t][how]["s"]["R_lin"] for t in res["C"]]
    Rc = [max(res["C"][t][how][o]["R_lin"] for o in OBS[1:]) for t in res["C"]]
    ctrl_ok = all(0.5 <= res["C"][t][how][o]["R_lin"] <= 2 for t in res["C"] for o in OBS[1:])
    mis = all(rs >= 4 and rs >= 4 * rc for rs, rc in zip(Rs, Rc))
    cal = all(rs <= 2 for rs in Rs)
    gen = []
    for t in res["C"]:
        big = res["C"][t][how]["lam_ho"] >= 4
        if big.any() and np.sum(res["C"][t][how]["s"]["f_k"][big]) < 0.1:
            gen.append(t)
    gen = gen if len(gen) == len(res["C"]) else []                # both splits
    print(f"   {how:6s}: controls in [0.5, 2]: {ctrl_ok}; R_s {np.round(Rs, 2).tolist()} vs controls max "
          f"{np.round(Rc, 2).tolist()} -> " + ("MIS-SCALED along s" if mis and ctrl_ok else
                                                "CALIBRATED along s" if cal and ctrl_ok else
                                                "check failed (controls)" if not ctrl_ok else "unresolved")
          + (f"; held-out lam >= 4 off g_hat in {gen}" if gen else ""))
print("   neither variance is Var_pi; pooled lane counts are not posterior weights")
with open(OUT, "wb") as f:
    pickle.dump(res, f)
print(f"saved {OUT}")
