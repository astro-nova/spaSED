# === C2b (CPU, seconds): the tempered-transition work of C2's round trips, from its records ===
# Each C2 lane ran a heat -> hold -> cool path through intermediate distributions
#   pi_j(theta) ~ prior(theta) L(theta)^beta_j exp(B_j(s(theta))),  B_j = -1/2 sum kappa_j (s - c_j)^2,
# (free arm: B = 0). Read as a tempered transition / NCMC proposal (Neal 1996; Nilmeier et al. 2011), its
# acceptance ratio is r = prod_j pi_{j+1}(x_j) / pi_j(x_j), with x_j the state at the end of stage j:
#   log r = sum_j (beta_{j+1} - beta_j) V(x_j) + B_{j+1}(s(x_j)) - B_j(s(x_j)),   W = -log r.
# Constant offsets of V cancel (the beta steps sum to zero). CAVEAT: C2's schedule is asymmetric (3 sweeps per
# slot heating, 5 cooling), so this is not the exact acceptance of a valid proposal (that needs the cooling
# kernels to reverse the heating ones); it gives the magnitude and where the work accumulates. W > 0 comes
# from hysteresis: V(heating) > V(cooling) at the same beta.
# Reported per repetition and arm: W median [10%, 90%], mean min(1, e^-W), the temperature part split by beta
# band and direction (heating / cooling), and the bias part; per band also the mean V hysteresis.
# Needs pt_pilot_agn.pkl, u4_agn_plan.pkl, c2_agn_roundtrip.pkl. No model, no GPU.
import pickle, numpy as np

with open("pt_pilot_agn.pkl", "rb") as f:
    betas = np.asarray(pickle.load(f)["betas"], float)
with open("u4_agn_plan.pkl", "rb") as f:
    P4 = pickle.load(f)
Wcv = np.stack([P4["w1"], P4["w2"]], axis=1)
with open("c2_agn_roundtrip.pkl", "rb") as f:
    D = pickle.load(f)
N = D["settings"]["N_LANE"]
BANDS = ((0.131, 1.01, "beta 0.131-1"), (0.018, 0.131, "beta 0.018-0.131"), (0.0, 0.018, "beta < 0.018"))
B_of = lambda s_, C, K: -0.5 * np.sum(K * (s_ - C) ** 2, axis=-1)
arms = (("free", slice(0, N)), ("biased", slice(N, 2 * N)))
for r, rec in enumerate(D["reps"]):
    n_l, h = 2 * N, rec["hot_slot"]
    hs, cs = sorted(rec["heat"], reverse=True), sorted(rec["cool"])
    zero = np.zeros((n_l, 2))
    st = []                                   # (beta, C, K, V at the end, s at the end, direction)
    for s in hs:
        S, V, _ = rec["heat"][s]
        st.append((betas[s], zero, zero, np.asarray(V[-1], float), np.asarray(S[-1], float) @ Wcv, "heat"))
    S, V, _, Ch, Kh = rec["hold"]
    st.append((betas[h], np.asarray(Ch, float), np.asarray(Kh, float), np.asarray(V[-1], float),
               np.asarray(S[-1], float) @ Wcv, "hold"))
    for s in cs:
        S, V, _ = rec["cool"][s]
        C, K = zero.copy(), zero.copy()
        C[N:] = np.array([rec["branch"][c][s] for c in rec["tgt"]])
        K[N:] = rec["kappa"][s]
        st.append((betas[s], C, K, np.asarray(V[-1], float), np.asarray(S[-1], float) @ Wcv, "cool"))
    st.append((betas[cs[-1]], zero, zero, None, None, "free"))
    parts = {(d, b[2]): np.zeros(n_l) for d in ("heat", "cool") for b in BANDS}
    WB = np.zeros(n_l)
    for j in range(len(st) - 1):
        b0, C0, K0, V0, s0, d0 = st[j]
        b1, C1, K1 = st[j + 1][:3]
        dT = (b1 - b0) * V0
        if b1 != b0:
            band = next(b[2] for b in BANDS if b[0] <= min(b0, b1) < b[1])
            parts[("heat" if b1 < b0 else "cool", band)] += -dT
        WB += -(B_of(s0, C1, K1) - B_of(s0, C0, K0))
    WT = sum(parts.values())
    W = WT + WB
    # V hysteresis per band: mean V at the end of each slot, heating minus cooling, at the same slots
    Vh = {s: np.asarray(rec["heat"][s][1][-1], float) for s in hs}
    Vc = {s: np.asarray(rec["cool"][s][1][-1], float) for s in cs}
    print(f"\nrepetition {r + 1} (hot slot {h}): W = -log r per lane; temperature part by band "
          f"(heating, cooling), bias part; mean V(heating) - V(cooling) per band")
    for a, L in arms:
        acc = np.exp(-np.clip(W[L], 0, None)).mean()
        q = np.percentile(W[L], [50, 10, 90])
        print(f"   {a:6s}: W {q[0]:+9.1f} [{q[1]:+9.1f}, {q[2]:+9.1f}]; mean min(1, e^-W) {acc:.2e}; bias part "
              f"{np.median(WB[L]):+8.1f}")
        for b in BANDS:
            sl_b = [s for s in cs if s in Vh and b[0] <= betas[s] < b[1]]
            hyst = np.mean([np.mean(Vh[s][L] - Vc[s][L]) for s in sl_b]) if sl_b else np.nan
            print(f"      {b[2]:18s}: heating {np.median(parts[('heat', b[2])][L]):+9.1f}, cooling "
                  f"{np.median(parts[('cool', b[2])][L]):+9.1f}; V hysteresis {hyst:+8.1f} over {len(sl_b)} slots")
