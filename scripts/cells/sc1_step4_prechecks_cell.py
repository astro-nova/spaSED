# === SC1 (AGN host; CPU minutes, no GPU, no sampling): pre-checks for the step-4 sibling ratio (review 2, pts 1-5) ===
# Run AFTER FR1 and FR1b in the same kernel (uses FR1b's K, flat, CLF, tasks, lda_fit/qda_fit and its saved models).
# Four checks on existing data, each feeding a step-4 setting:
#   (A) REGIONS AT BETA = 1, WITH AND WITHOUT V. The frozen classifiers (root LDA: H vs {L, M}; node QDA: L vs M) use
#       summaries + V, trained at beta 0.0389. A region is a fixed function of state, so V enters raw; at beta = 1 V
#       sits far outside the training range, and a V coefficient (or anything quadratic) can put a whole beta = 1 basin
#       on the wrong side, or split it. Applied to every stored beta = 1 frame: C2c lanes (G0 populations L / H / M',
#       lane 36 separately) and A3b cold_real chains (majority L / M / H). Also retrained WITHOUT V (same training
#       frames, FR1b folds) and applied the same way. Pre-stated: a classifier version PASSES if every population lands
#       >= 98% on one side, with H on the H side of the root and L / M on their own sides of the node (M' may go either
#       way but wholly); prefer the with-V version if both pass, else the one that passes, else neither (report).
#   (B) TAU_V AT BETA = 1 by population (C2c lanes after 10% burn-in): the population-mean trajectory removed, the
#       integrated autocorrelation over whole-run lags (Sokal window, c = 5); and the spread of lane means against what
#       the within-lane noise predicts (F = var(lane means) / (var_within * tau / n); F >> 1: persistent lane offsets).
#       Sets the cold-rung cost of step 4 (swaps can shorten it; this is the unswapped number).
#   (C) CROSSINGS WITH THE FROZEN LABELS in MS2 (16 lanes per rung, after its 150-sweep burn-in): per rung, the frozen
#       label per sweep (H by the root, else L / M by the node), occupancy by time half, committed crossings (the new
#       label held >= DWELL sweeps) each way per GPU hour of the whole screen (MS2's convention), the indicator's
#       integrated autocorrelation and the implied ln-odds precision sqrt(2 / n) for n committed switches each way.
#   (D) PATH LENGTH from the pilot's production V: L(beta_a) = int_{beta_a}^1 sd_beta(V) d beta (trapezoid in ln beta
#       on the pilot ladder), the share above beta 0.1, and the variance at fixed tau relative to beta_a = 0.0169 (W1).
# Needs: FR1 + FR1b globals; pt_pilot_agn.pkl, c2c_agn_relax.pkl, g0_agn_diag.pkl, u4_agn_plan.pkl, a3b_agn.pkl,
# ms1_agn_msm.pkl, ms2_agn_screen.pkl, ms2_agn_screen_ck.pkl, fr1b_agn_regions.pkl. Saves sc1_agn_prechecks.pkl.
import pickle, numpy as np

for _g in ("K", "flat", "CLF", "tasks", "lda_fit", "lda_pred", "qda_fit", "qda_pred", "S", "V", "slots", "n_lane",
           "BURN_SW", "betas_p"):
    assert _g in globals(), f"run FR1 and FR1b first in this kernel ({_g} missing)"
assert TAG == "agn"
DWELL22, POP_MIN = 5, 0.98
OUT22 = "sc1_agn_prechecks.pkl"
with open("fr1b_agn_regions.pkl", "rb") as f:
    F1B = pickle.load(f)
with open("c2c_agn_relax.pkl", "rb") as f:
    C22 = pickle.load(f)
with open("g0_agn_diag.pkl", "rb") as f:
    G022 = pickle.load(f)
with open("u4_agn_plan.pkl", "rb") as f:
    P422 = pickle.load(f)
with open("a3b_agn.pkl", "rb") as f:
    A322 = pickle.load(f)["out"]["cold_real"]
with open("ms2_agn_screen.pkl", "rb") as f:
    M222 = pickle.load(f)
with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pt22 = pickle.load(f)
out22 = {}

# ---- beta = 1 frames by population ----
Wcv22, cen22, route22 = np.stack([P422["w1"], P422["w2"]], axis=1), np.asarray(P422["clusters"]), list(P422["route"])
CN22 = {c: "LMHPQRS"[i] for i, c in enumerate(route22)}
Sc, Vc = np.asarray(C22["summaries"], float)[:, 1:], np.asarray(C22["V"], float)[:, 1:]        # (n, 64, J), (n, 64)
Sa, Va = np.asarray(A322["S"], float), np.asarray(A322["V"], float)
pops22 = dict(G022["pops"])
assert Sc.shape[-1] == Sa.shape[-1] == S.shape[-1], "summary columns differ between C2c, A3b and MS2"
ISO22 = 36
b0c, b0a = int(0.1 * len(Sc)), int(0.1 * len(Sa))
la22 = np.argmin((((Sa[len(Sa) // 2:] @ Wcv22)[..., None, :] - cen22) ** 2).sum(-1), axis=-1)
maj22 = np.array([CN22.get(np.bincount(la22[:, j], minlength=len(cen22)).argmax(), "?") for j in range(Sa.shape[1])])
popX = {}
for p in ("L", "H", "M'"):
    lanes = [int(l) for l in np.asarray(pops22.get(p, [])) if int(l) != ISO22]
    if lanes:
        popX[f"C2c {p}"] = np.concatenate([np.concatenate([Sc[b0c:, l], Vc[b0c:, l, None]], 1) for l in lanes])
popX["C2c lane 36"] = np.concatenate([Sc[b0c:, ISO22], Vc[b0c:, ISO22, None]], 1)
for p in ("L", "M", "H"):
    js = np.flatnonzero(maj22 == p)
    if js.size:
        popX[f"A3b {p}"] = np.concatenate([np.concatenate([Sa[b0a:, j], Va[b0a:, j, None]], 1) for j in js])
popX = {k: x[np.all(np.isfinite(x), 1)] for k, x in popX.items()}
Xtr = K[0.0389]["X"].reshape(-1, K[0.0389]["X"].shape[-1])
print("(A) regions at beta = 1: V at beta = 1 vs the training rung (training V mean "
      f"{Xtr[:, -1].mean():.0f}, sd {Xtr[:, -1].std():.0f}): " + ", ".join(
          f"{k} {np.median(x[:, -1]):.0f}" for k, x in popX.items()))

# ---- (A) classifiers with and without V ----
want = {"root: H vs {L, M}": lambda pop: 1 if pop.endswith(" H") else (None if "lane 36" in pop else 0),
        "node {L, M}: L vs M": lambda pop: (None if (pop.endswith(" H") or "lane 36" in pop or "M'" in pop)
                                           else (1 if pop.endswith(" M") else 0))}
chosen_t = {"root: H vs {L, M}": "LDA", "node {L, M}: L vs M": "QDA"}
resA = {}
for tname, (members, pos, _) in tasks.items():
    cname = chosen_t[tname]
    fit, pred = CLF[cname]
    X, y, core, lane, use = flat(K[0.0389], members, pos)
    versions = {"with V": (F1B["tasks"][tname][cname]["model"], slice(None)),
                "without V": (fit(X[:, :-1], y), slice(0, -1))}
    resA[tname] = {}
    print(f"\n   {tname} ({cname}; class 1 = {pos})")
    for vname, (mdl, cols_) in versions.items():
        acc = []
        for fold in (0, 1):                               # FR1b's folds, for the without-V refit
            tr, te = (lane % 2) != fold, (lane % 2) == fold
            m_ = fit(X[tr][:, cols_], y[tr])
            acc.append(float(np.mean(pred(m_, X[te][:, cols_]) == y[te])))
        share = {p: float(np.mean(pred(mdl, x[:, cols_]))) for p, x in popX.items()}
        ok = True
        for p, s_ in share.items():
            w_ = want[tname](p)
            whole = max(s_, 1 - s_) >= POP_MIN
            right = w_ is None or (s_ >= POP_MIN if w_ == 1 else s_ <= 1 - POP_MIN)
            ok &= whole and right
        resA[tname][vname] = dict(share=share, acc=acc, ok=bool(ok), model=mdl)
        print(f"      {vname}: held-out acc at 0.0389 {np.round(acc, 3).tolist()}; share classified class 1 at beta = 1: "
              + ", ".join(f"{p} {s_:.2f}" for p, s_ in share.items()) + f" -> {'PASS' if ok else 'no'}")
    pick = "with V" if resA[tname]["with V"]["ok"] else ("without V" if resA[tname]["without V"]["ok"] else None)
    resA[tname]["chosen"] = pick
    print(f"      reading: {pick or 'NEITHER passes (region not usable to beta = 1 as trained)'}")
out22["A"] = resA


# ---- (B) tau_V at beta = 1 ----
def tau_int(x, c=5.0):
    """Integrated autocorrelation time (Sokal window) of centred series x (n_series, n), pooled ACF."""
    n = x.shape[1]
    f = np.fft.rfft(x, 2 * n, axis=1)
    acf = np.fft.irfft(f * np.conj(f), axis=1)[:, :n].sum(0)
    acf = acf / acf[0]
    tau = 1.0
    for M in range(1, n):
        tau = 1 + 2 * acf[1:M + 1].sum()
        if M >= c * tau:
            break
    return float(tau)


print("\n(B) tau_V at beta = 1 (C2c, population-mean trajectory removed; F = lane-mean spread / within-lane prediction)")
resB = {}
for p in ("L", "H", "M'"):
    lanes = [int(l) for l in np.asarray(pops22.get(p, []))]
    if len(lanes) < 2:
        continue
    v = Vc[b0c:, lanes].T                                  # (lanes, n)
    v = v[np.all(np.isfinite(v), 1)]
    r = v - v.mean(0)                                      # remove the population-mean trajectory (relaxation)
    r = r - r.mean(1, keepdims=True)                       # within-lane fluctuations
    tau = tau_int(r)
    n = v.shape[1]
    lm = (v - v.mean(0)).mean(1)                           # lane offsets around the population trajectory
    F = float(np.var(lm, ddof=1) / max(np.mean(np.var(r, axis=1)) * tau / n, 1e-30))
    resB[p] = dict(tau=tau, F=F, n=n, lanes=len(v), sd_lane_offset=float(np.std(lm, ddof=1)))
    print(f"   {p}: {len(v)} lanes x {n} sweeps; tau_V {tau:.0f} sweeps; lane-offset sd {np.std(lm, ddof=1):.1f} nats; F "
          f"{F:.1f}" + (" (persistent lane offsets: tau understated by the within-lane ACF)" if F > 3 else ""))
out22["B"] = resB

# ---- (C) crossings with the frozen labels in MS2 ----
print(f"\n(C) MS2 with the frozen labels (root {chosen_t['root: H vs {L, M}']}, node {chosen_t['node {L, M}: L vs M']}"
      f", with V as frozen in FR1b; committed = held >= {DWELL22} sweeps; per GPU h of the whole screen, "
      f"{M222['gpu_h']:.2f} h)")
m_root = F1B["tasks"]["root: H vs {L, M}"]["LDA"]["model"]
m_node = F1B["tasks"]["node {L, M}: L vs M"]["QDA"]["model"]
resC = {}
for r_i, slot in enumerate(slots):
    cols = np.arange(r_i * n_lane, (r_i + 1) * n_lane)
    X = np.concatenate([S[BURN_SW:, cols], V[BURN_SW:, cols, None]], axis=2)       # (n, lanes, F)
    n_sw = X.shape[0]
    Xf = X.reshape(-1, X.shape[-1])
    isH = lda_pred(m_root, Xf).astype(bool)
    isM = qda_pred(m_node, Xf).astype(bool)
    lab = np.where(isH, "H", np.where(isM, "M", "L")).reshape(n_sw, len(cols))
    occ = {h: {q: float(np.mean(lab[sl] == q)) for q in "LMH"} for h, sl in
           (("1st half", slice(0, n_sw // 2)), ("2nd half", slice(n_sw // 2, None)))}
    cnt = {}
    for a_, b_ in (("L", "M"), ("M", "L"), ("H", "L"), ("L", "H"), ("H", "M"), ("M", "H")):
        k_ = 0
        for j in range(lab.shape[1]):
            x = lab[:, j]
            for i in range(len(x) - 1):
                if x[i] == a_ and x[i + 1] == b_ and i + 1 + DWELL22 <= len(x) and np.all(x[i + 1:i + 1 + DWELL22] == b_):
                    k_ += 1
        cnt[(a_, b_)] = k_
    ind = (lab != "H")
    sub = lab[:, ind.all(0)] if ind.all(0).any() else lab
    iL = (sub == "L").astype(float).T
    iL = iL - iL.mean(1, keepdims=True)
    tauL = tau_int(iL) if np.any(iL != 0) else np.nan
    nLM = min(cnt[("L", "M")], cnt[("M", "L")])
    prec = float(np.sqrt(2.0 / nLM)) if nLM > 0 else np.inf
    resC[float(betas_p[slot])] = dict(occ=occ, committed=cnt, tau_L=tauL, lnodds_prec_LM=prec)
    print(f"   beta {betas_p[slot]:.4f}: occupancy L/M/H 1st half " + "/".join(f"{occ['1st half'][q]:.2f}" for q in "LMH")
          + ", 2nd half " + "/".join(f"{occ['2nd half'][q]:.2f}" for q in "LMH") + "; committed "
          + ", ".join(f"{a_}->{b_} {v_} ({v_ / M222['gpu_h']:.0f}/h)" for (a_, b_), v_ in cnt.items() if v_)
          + f"; tau of the L indicator (non-H lanes) {tauL:.0f} sweeps; L|M ln-odds precision ~{prec:.2f} nats")
out22["C"] = resC

# ---- (D) path length from the pilot ----
bp = np.asarray(pt22["betas"], float)
Vp = np.asarray(pt22["V"], float)
sdV = np.array([np.nanstd(Vp[:, k]) for k in range(len(bp))])
ok_ = bp > 0
lb, sd_ = np.log(bp[ok_]), sdV[ok_]


def path_len(b_a):
    """int_{b_a}^1 sd(V) d beta = int sd(V) beta d ln beta (trapezoid on the pilot ladder, sd interpolated in ln beta)."""
    g = np.linspace(np.log(b_a), 0.0, 400)
    f = np.interp(g, lb, sd_) * np.exp(g)
    return float(np.trapz(f, g))


L_ref = path_len(0.0169)
L01 = path_len(0.1)
print(f"\n(D) path length L(beta_a) = int sd(V) d beta (pilot production V); W1's anchor 0.0169: L = {L_ref:.1f}")
resD = {}
for b_a in (0.0148, 0.0169, 0.0254, 0.0389, 0.0612, 0.1):
    L_ = path_len(b_a)
    resD[b_a] = dict(L=L_, share_above_01=L01 / L_, var_rel=(L_ / L_ref) ** 2)
    print(f"   beta_a {b_a:.4f}: L {L_:.1f}; share at beta >= 0.1 {L01 / L_:.2f}; variance at fixed tau vs 0.0169 "
          f"{(L_ / L_ref) ** 2:.2f}")
out22["D"] = resD
with open(OUT22, "wb") as f:
    pickle.dump(out22, f)
print(f"saved {OUT22}")
