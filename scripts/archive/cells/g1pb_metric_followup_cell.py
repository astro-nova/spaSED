# === G1'b (AGN host; no sampling, no likelihood evaluations; ~minutes): before a reduced G2 ===
# Plan G1'b (2026-10-15). G1' found held-out directions in the frozen beta = 1 kernel's coordinates z along which
# the stored states vary far more than the metric assumes (within-chain ~47, pooled up to ~2000), mostly off ds/dz,
# a marginal control-check failure, and acceptance 0.91-0.96 against the 0.8 target in every beta = 1 run. Four
# checks, each answering one question for the arm-2 decision:
#   1. Step adaptation (pilot records only): per warmup phase, the top slot's acceptance in the NUTS calibration
#      sweeps and in the HMC sweeps (first / second half), the step during the phase and at its end, against the
#      target and the production acceptance. Did dual averaging reach the target in warmup?
#   2. Measurement credibility: held-out variance along N_RAND random unit directions in z and tr Cov(z) / D (the
#      bulk reference the G1' controls lacked), and the relative round trip theta -> z -> theta in prior scales.
#   3. Attribution of the top held-out directions (fitted on one chain split, measured on the other, as G1'):
#      which parameter blocks carry them (empirical theta response on the held-out split, in prior scales, by
#      parameter and summary region), their correlations with the 23 summaries, the share of the response on
#      coordinates near a prior bound (a bound-tail artefact moves z, not theta), and how much of their variance is
#      between configuration groups (chain-mean scores by A3b / C2c population label).
#      Per direction (review, 2026-10-15): held-out variance split into WITHIN-chain and BETWEEN-chain parts (this
#      decides what a new metric is trained on); the within-chain autocorrelation of the scores over A3b's 25-sweep
#      states (lags 25/50/75; tau_int ~ 2*25 / -ln rho(25), approximate, biased low by chain-mean removal; A3b ran
#      its own briefly re-adapted metric, not C2c's) against the single-mode prediction 4 lam_within / T^2
#      (T = leapfrog steps x step, n_local 1; exact only for a Gaussian eigendirection); and C2c's lag-600
#      correlation across lanes between sweep-0 and end scores (population means removed).
#   4. Count: held-out WITHIN-chain lam >= 4 among the top K_TOP directions in every split and centring, against
#      the metric's rank.
# Reading (pre-stated screening heuristics, not calibrated tests):
#   1: HMC-sweep acceptance at the top slot in the final step phase within +-0.05 of the target -> warmup reached
#      the target; production's 0.92 then means warmup states were stiffer than production states. >= target + 0.08
#      -> dual averaging did not reach the target (procedure: NUTS-phase base step, short HMC phase, averaged
#      iterate): fix the driver's step adaptation once (both images; ask first). A cost of <= ~15%: not a G2 gate.
#   2: credible if the random-direction held-out variance is within [0.5, 2] (both splits, both centrings) and the
#      relative round trip <= 1e-3 prior scales. Not credible -> stop; fix the measurement before any G2.
#   3: a top direction with >= 50% of its response on near-bound coordinates -> bound-tail artefact, not a metric
#      target (excluded from the count).
#   3: measured tau along a top direction near its single-mode prediction -> that direction is the ~100-sweep slow
#      mode and a metric fix should remove it; much longer -> more than scale.
#   decision: credible AND >= 1 held-out within-chain lam >= 4 direction in every split/centring that is not a
#      bound-tail artefact -> propose reduced G2 (arm 1 vs arm 2: a fresh metric trained on within-chain deviations
#      pooled over L/M/M'/H chains, each chain's mean removed; rank >= the count). Arm 2 then tests a general metric
#      improvement, not s. Otherwise -> park G2; collective moves with the local kernel cleared.
# Needs model (with the pilot's emulator), obs_list, sm, spatial_priors (band transforms only); pt_pilot_agn.pkl,
# g0_agn_diag.pkl, u4_agn_plan.pkl, a3b_agn.pkl, a3b_agn_states_cold_real.npy, c2_agn_roundtrip.pkl, c2c_agn_relax.pkl.
# Saves g1pb_agn_followup.pkl.
import pickle, numpy as np, jax, jax.numpy as jnp
from tqdm.auto import tqdm
import spased.dev.jax_pt_dev as jpt
from spased.fitting.prior_draws import _as_prior_set
from spased.fitting.diagnostics import summary_matrix

assert TAG == "agn"
K_TOP, N_SHOW, N_RAND, NEAR, BATCH, SEED, OUT = 32, 6, 32, 0.01, 16, 9, "g1pb_agn_followup.pkl"
KEEP_A3B = 25                                   # A3b's state cadence (sweeps)
rng = np.random.default_rng(SEED)
with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pt = pickle.load(f)
res = {}

# ---- 1: step adaptation in the pilot's warmup (top slot = beta 1, the last slot) ----
st = pt["settings"]
tgt = float(st["target_acceptance"])
acc_prod = np.asarray(pt["acceptance"], float)[:, -1]
print(f"=== 1. step adaptation (target {tgt:.2f}; kernel {st.get('local_kernel')}, hmc_calibration_fraction "
      f"{st.get('hmc_calibration_fraction')}; production acceptance at beta = 1 {np.nanmean(acc_prod):.3f}, final step "
      f"{np.asarray(pt['step_size'])[-1]:.4g}) ===")
res["adapt"] = []
for r, rd in enumerate(pt["rounds"]):
    tr = rd["trace"]
    acc = np.asarray(tr["acceptance"], float)[:, -1]
    eps_t = np.asarray(tr["step_size"], float)[:, -1]
    nc = int(rd.get("hmc_calibration_sweeps", 0))
    h = acc[nc:]
    half = len(h) // 2
    row = {"round": r, "respaced": bool(rd.get("respaced")), "n": len(acc), "n_nuts": nc,
           "acc_nuts": float(np.nanmean(acc[:nc])) if nc else np.nan,
           "acc_hmc_1": float(np.nanmean(h[:half])) if half else np.nan,
           "acc_hmc_2": float(np.nanmean(h[half:])) if len(h) else np.nan,
           "eps_start": float(eps_t[0]), "eps_last": float(eps_t[-1]), "eps_end": float(np.asarray(rd["step_size"])[-1])}
    res["adapt"].append(row)
    print(f"   phase {r} ({'ladder round' if row['respaced'] else 'step phase'}, {row['n']} sweeps, {nc} NUTS): acceptance "
          f"NUTS {row['acc_nuts']:.3f}, HMC first/second half {row['acc_hmc_1']:.3f} / {row['acc_hmc_2']:.3f}; step "
          f"{row['eps_start']:.4g} -> {row['eps_last']:.4g}, adopted {row['eps_end']:.4g}")
fin = res["adapt"][-1]["acc_hmc_2"]
verdict1 = ("reached the target in warmup -> production states are easier than warmup states" if abs(fin - tgt) <= 0.05
            else "did NOT reach the target (procedure) -> fix the driver's step adaptation once (both images)" if fin >= tgt + 0.08
            else "between the thresholds (unresolved)")
print(f"   final phase, HMC sweeps, second half: {fin:.3f} -> {verdict1}")
res["verdict_adapt"] = verdict1

# ---- the frozen kernel's coordinates (as G1') ----
with open("g0_agn_diag.pkl", "rb") as f:
    G0 = pickle.load(f)
w, names, pops = np.asarray(G0["w"], float), list(G0["names"]), dict(G0["pops"])
with open("c2c_agn_relax.pkl", "rb") as f:
    C = pickle.load(f)
with open("c2_agn_roundtrip.pkl", "rb") as f:
    D2 = pickle.load(f)
rep_of = np.concatenate([[r] * (2 * D2["settings"]["N_LANE"]) for r in range(len(D2["reps"]))])
assert getattr(model, "emulator", None) is not None, "set model.emulator (the pilot's emulator)"
model.set_parameters(pt["theta_ref"])
A_sum, names_m = summary_matrix(model)
assert list(names_m) == names, "summary names differ from G0's"
lay = model.layout
target, _ = jpt._cached_scene_target(
    obs_list, model, sm, spatial_priors, _as_prior_set(spatial_priors), pt["preconditioners"],
    tuple(float(b) for b in pt["band_betas"]), "auto", "auto", 5, 0.1, 8, None, None, True, 1)
band = target["bands"][int(np.asarray(C["band_of_slot"])[1])]
met = C["state"]["metric"]
sig, U, sv = (jnp.asarray(np.asarray(met[k], np.float32)[1]) for k in ("sig", "U", "s"))
fwd, inv = jpt._metric_maps(sig, U, sv)
lo_b, hi_b = np.asarray(target["slice"]["lo"], float), np.asarray(target["slice"]["hi"], float)
f_z = jax.jit(jax.vmap(lambda th: inv(band["to_u"](th))))
f_th = jax.jit(jax.vmap(lambda z: band["to_theta"](fwd(z))))


def batched(f, X, desc):
    out = []
    for i in tqdm(range(0, len(X), BATCH), desc=desc, leave=False):
        blk = X[i:i + BATCH]
        m = len(blk)
        if m < BATCH:
            blk = np.concatenate([blk, np.repeat(blk[-1:], BATCH - m, axis=0)])
        out.append(np.asarray(f(jnp.asarray(blk, jnp.float32)))[:m])
    return np.concatenate(out)


# stored states and their labels (A3b chains by majority configuration, C2c lanes by G0 population)
with open("u4_agn_plan.pkl", "rb") as f:
    P4 = pickle.load(f)
Wcv, cen, route = np.stack([P4["w1"], P4["w2"]], axis=1), np.asarray(P4["clusters"]), list(P4["route"])
CN = {c: "LMHPQRS"[i] for i, c in enumerate(route)}
nearest = lambda Zs: np.argmin(((Zs[..., None, :] - cen) ** 2).sum(-1), axis=-1)
with open("a3b_agn.pkl", "rb") as f:
    Sa = np.asarray(pickle.load(f)["out"]["cold_real"]["S"], float)
la = nearest(Sa[len(Sa) // 2:] @ Wcv)
maj = np.array([np.bincount(la[:, j], minlength=len(cen)).argmax() for j in range(la.shape[1])])
Xa = np.load("a3b_agn_states_cold_real.npy")[:, 1:].astype(float)
Xa = Xa[len(Xa) // 2:]
ka, na = Xa.shape[0], Xa.shape[1]
X0, X1 = np.asarray(C["ladder_samples"], float)[0, 1:], np.asarray(C["state"]["theta"], float)[1:]
nc = len(X0)
lane_lab = np.full(nc, "?", dtype=object)
for p in ("L", "H", "M'"):
    if p in pops:
        lane_lab[np.asarray(pops[p])] = p
TH = np.clip(np.concatenate([Xa.transpose(1, 0, 2).reshape(-1, Xa.shape[-1]), X0, X1]), lo_b, hi_b)
grp = np.concatenate([np.repeat(np.arange(na), ka), na + np.arange(nc), na + np.arange(nc)])
splt = np.concatenate([np.repeat(np.arange(na) % 2, ka), rep_of, rep_of])
lab = np.concatenate([np.repeat([f"A3b {CN.get(c, c)}" for c in maj], ka),
                      [f"C2c {l}" for l in lane_lab], [f"C2c {l}" for l in lane_lab]])
Z = batched(f_z, TH, "theta -> z").astype(np.float64)
Dz = Z.shape[1]

# ---- 2: measurement credibility ----
scale = lay.prior_scales()
lo_p, hi_p = lay.bounds()
idx_rt = rng.choice(len(TH), size=min(64, len(TH)), replace=False)
back = batched(f_th, Z[idx_rt], "z -> theta")
rt = np.abs(back - TH[idx_rt]) / scale
print(f"\n=== 2. measurement: relative round trip theta -> z -> theta, max {rt.max():.2e} prior scales "
      f"(99.9% quantile {np.quantile(rt, 0.999):.2e}) ===")


def centre(X, g, how):
    if how == "pooled":
        return X - X.mean(0), len(X) - 1
    Xc = np.array(X, dtype=float)
    for c in np.unique(g):
        m = g == c
        Xc[m] -= Xc[m].mean(0)
    return Xc, len(X) - len(np.unique(g))


R = rng.standard_normal((N_RAND, Dz))
R /= np.linalg.norm(R, axis=1, keepdims=True)
res["credible"], res["rand"] = True, {}
for s_ in (0, 1):
    for how in ("pooled", "within"):
        ZB, dB = centre(Z[splt != s_], grp[splt != s_], how)
        rv = np.sum((ZB @ R.T) ** 2, axis=0) / dB
        bulk = float(np.sum(ZB ** 2) / dB / Dz)
        res["rand"][(s_, how)] = (rv, bulk)
        ok = 0.5 <= np.median(rv) <= 2
        res["credible"] &= ok
        print(f"   held-out split {'BA'[s_]}, {how:6s}: random directions median {np.median(rv):.2f} "
              f"(10-90% {np.percentile(rv, 10):.2f}-{np.percentile(rv, 90):.2f}); tr Cov / D {bulk:.2f}")
res["credible"] &= bool(rt.max() <= 1e-3)
print(f"   credible (pre-stated): {res['credible']}")

# ---- 3 + 4: attribution and count of the top held-out directions ----
# block labels per theta coordinate: the layout name, refined by the summary regions (columns 'name[region]')
blk = np.empty(lay.ndim, dtype=object)
for nm, sl in lay.theta_index.items():
    blk[sl] = nm
for j, sn in enumerate(names):
    if "[" in sn:
        blk[np.asarray(A_sum[:, j]) > 0] = sn
fin_b = np.isfinite(lo_p) & np.isfinite(hi_p)                  # near-bound only defined for two finite bounds
wid = np.where(fin_b, hi_p - lo_p, 1.0)
near = np.where(fin_b, np.mean(np.minimum(TH - lo_p, hi_p - TH) / wid < NEAR, axis=0), 0.0)
S_all = TH @ A_sum
T_traj = float(np.mean(np.asarray(C["n_leapfrog"], float)[:, 1:])) * float(np.asarray(C["step_size"])[1])  # n_local 1
is_a3b = np.arange(len(TH)) < na * ka
row0, row1 = na * ka + np.arange(nc), na * ka + nc + np.arange(nc)   # C2c sweep 0 and end, per lane


def group_between(sc_p, g):
    """Variance of group (chain) means along each direction, weighted by group size."""
    out = np.zeros(sc_p.shape[1])
    for c in np.unique(g):
        m = g == c
        out += m.sum() * sc_p[m].mean(0) ** 2
    return out / (len(g) - 1)


def autocorr_a3b(Zw_rows, V, chains):
    """Within-chain lag-k correlation of the scores along V over A3b's 25-sweep states (k = 1..3), pooled
    over chains; each chain centred on its own mean (biased low for short chains)."""
    num, den = np.zeros((3, V.shape[0])), np.zeros(V.shape[0])
    for c in chains:
        x = Zw_rows[c] @ V.T                                         # (ka, K), time order, chain-centred
        den += np.sum(x ** 2, axis=0)
        for k in (1, 2, 3):
            num[k - 1] += np.sum(x[k:] * x[:-k], axis=0)
    return num / den


res["dirs"] = {}
print(f"\n=== 3. top held-out directions (fit one split, measure the other; response in prior scales) ===\n"
      f"   single-mode reference tau ~ 4 lam / T^2 with T = {T_traj:.2f} (labelled; exact only for a Gaussian "
      f"eigendirection)")
for s_ in (0, 1):
    A_m, B_m = splt == s_, splt != s_
    ZBp, dBp = centre(Z[B_m], grp[B_m], "pooled")
    ZBw, dBw = centre(Z[B_m], grp[B_m], "within")
    Zw_all, _ = centre(Z, grp, "within")                              # chain-centred, for the autocorrelations
    chains_B = [c for c in np.unique(grp[B_m & is_a3b])]
    Zw_rows = {c: Zw_all[grp == c] for c in chains_B}
    for how in ("pooled", "within"):
        ZA, dA = centre(Z[A_m], grp[A_m], how)
        _, _, Vt = np.linalg.svd(ZA, full_matrices=False)
        V = Vt[:K_TOP]
        sc_p, sc_w = ZBp @ V.T, ZBw @ V.T                              # held-out scores, both centrings
        lam_tot, lam_w = np.sum(sc_p ** 2, axis=0) / dBp, np.sum(sc_w ** 2, axis=0) / dBw
        lam_b = group_between(sc_p, grp[B_m])
        sc = sc_p if how == "pooled" else sc_w
        THB, _ = centre(TH[B_m] / scale, grp[B_m], how)
        SB, _ = centre(S_all[B_m], grp[B_m], how)
        resp = THB.T @ sc / np.sum(sc ** 2, axis=0)                    # (ndim, K) theta response per unit score
        rho = autocorr_a3b(Zw_rows, V, chains_B)
        with np.errstate(divide="ignore", invalid="ignore"):
            tau_obs = np.where((rho[0] > 0) & (rho[0] < 1), 2 * KEEP_A3B / -np.log(rho[0]), np.nan)
        # C2c: correlation across lanes between the sweep-0 and end scores (lag 600), population means removed
        lanes_B = np.flatnonzero(rep_of != s_)
        z0, z1 = Z[row0[lanes_B]] @ V.T, Z[row1[lanes_B]] @ V.T
        for l_ in np.unique(lane_lab[lanes_B]):
            m = lane_lab[lanes_B] == l_
            z0[m] -= z0[m].mean(0)
            z1[m] -= z1[m].mean(0)
        r600 = np.sum(z0 * z1, axis=0) / np.sqrt(np.sum(z0 ** 2, axis=0) * np.sum(z1 ** 2, axis=0))
        tag = f"fit {'AB'[s_]} -> held out {'BA'[s_]}, {how}"
        rows, artefact = [], []
        print(f"   --- {tag}: held-out within-chain lam (top {K_TOP}) {np.round(lam_w[:12], 1).tolist()}"
              f"{' ...' if K_TOP > 12 else ''}")
        for k in range(K_TOP):
            r2 = resp[:, k] ** 2
            tot = r2.sum()
            nb = float(np.sum(r2 * near) / tot)
            artefact.append(nb >= 0.5)
            if k >= N_SHOW:
                continue
            by = {}
            for b, v in zip(blk, r2):
                by[b] = by.get(b, 0.0) + v
            topb = sorted(by.items(), key=lambda kv: -kv[1])[:5]
            cs = np.array([np.corrcoef(sc[:, k], SB[:, j])[0, 1] if np.std(SB[:, j]) > 0 else 0.0
                           for j in range(len(names))])
            topc = np.argsort(-np.abs(np.nan_to_num(cs)))[:5]
            labs_B = lab[B_m]
            gm = {g: sc_p[labs_B == g, k].mean() for g in np.unique(labs_B)}
            rows.append({"lam_total": lam_tot[k], "lam_within": lam_w[k], "lam_between": lam_b[k], "blocks": topb,
                         "near_bound": nb, "corr": [(names[j], cs[j]) for j in topc], "group_means": gm,
                         "rho_a3b": rho[:, k], "tau_a3b": tau_obs[k], "tau_pred": 4 * lam_w[k] / T_traj ** 2,
                         "r600_c2c": r600[k]})
            print(f"      v{k + 1}: variance total {lam_tot[k]:.1f} = within-chain {lam_w[k]:.1f} + between-chain "
                  f"{lam_b[k]:.1f}; near-bound share {nb:.2f}"
                  + f"\n         A3b within-chain autocorrelation at 25/50/75 sweeps {np.round(rho[:, k], 2).tolist()} "
                  f"-> tau ~ {tau_obs[k]:.0f} (single-mode prediction {4 * lam_w[k] / T_traj ** 2:.0f}); C2c lag-600 "
                  f"correlation across lanes {r600[k]:+.2f}"
                  + "\n         blocks " + ", ".join(f"{b} {v / tot:.2f}" for b, v in topb)
                  + "\n         summaries " + ", ".join(f"{names[j]} {cs[j]:+.2f}" for j in topc)
                  + "\n         group means " + ", ".join(f"{g} {m:+.1f}" for g, m in sorted(gm.items())))
        artefact = np.array(artefact)
        n_big = int(np.sum((lam_w >= 4) & ~artefact))
        res["dirs"][tag] = {"lam_total": lam_tot, "lam_within": lam_w, "lam_between": lam_b, "rows": rows,
                            "artefact": artefact, "n_big": n_big, "rho_a3b": rho, "r600_c2c": r600}
        print(f"      count: held-out WITHIN-chain lam >= 4 and not a bound-tail artefact: {n_big} of {K_TOP} "
              f"(bound-tail artefacts among them: {int(np.sum((lam_w >= 4) & artefact))}); metric rank {U.shape[1]}")

# ---- decision (pre-stated) ----
n_both = min(d["n_big"] for d in res["dirs"].values())
print(f"\n=== reading ===\n   1. step adaptation: {verdict1} (a driver fix if needed; not a gate for G2)\n"
      f"   2. credible: {res['credible']}\n   3-4. directions with held-out within-chain lam >= 4, not bound-tail, "
      f"in every split/centring: >= {n_both}")
if res["credible"] and n_both >= 1:
    print(f"   -> propose reduced G2: arm 1 vs arm 2 (fresh metric trained on WITHIN-chain deviations pooled over "
          f"L/M/M'/H chains, each chain's mean removed; rank >= {n_both}). Tests a general metric improvement, not s. "
          "Pre-registered predictions: tau along these directions drops from the measured value to a few sweeps; "
          "lane offsets along s do NOT decay.")
elif not res["credible"]:
    print("   -> stop: fix the measurement before any G2")
else:
    print("   -> park G2; collective moves with the local kernel cleared")
with open(OUT, "wb") as f:
    pickle.dump(res, f)
print(f"saved {OUT}")
