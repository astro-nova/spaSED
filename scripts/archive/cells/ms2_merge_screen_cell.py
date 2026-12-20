# === MS2 (AGN host; GPU ~0.5 h, resumable): merge screen stage 1 (milestone step 2; DISCOVERY ONLY) ===
# Design todo/hierarchical_weights_design.md. Fixed-beta chains (no exchange) at N_RUNG pilot rungs dense through the
# collective front (beta targets BETA_T), 16 lanes per rung started from the same stored states: L (C2c L, A3b L), M
# (C2c M', A3b M) and H (C2c H incl. MS1's isolated lane 36, A3b H). The pilot's frozen settings per slot (step size,
# metric, integration time), as C2c. Per-sweep summaries and V; states every KEEP sweeps (for the energy features of the
# classifier step). Occupancies reflect the start allocation: this run finds anchor candidates and trains the frozen
# classifier; weights later come from fresh, frozen production data.
# Reported per rung (summary-CV labels, U4's rule; discovery), after BURN_SW sweeps of relaxation from the beta = 1
# starts: occupancy per label (and by half), entries into each label from each other label (all, and "committed": the new
# label held >= DWELL sweeps, so boundary flicker is excluded), committed crossings per GPU hour, the share of lanes
# ending in another label, the last-50-sweep labels by start group; and a small MSM per rung on summaries + V (TICA,
# k-means, reversible MLE, implied timescales, spectral-gap ratio). First analysis (no burn-in, all entries) in history.
# Reading (pre-stated; MS1 lesson 2): a pair is separate at a rung if disconnected or its timescale >> the run; an
# anchor CANDIDATE needs the rarer child to receive >= ~100 entries per feasible budget (measured; projected from this
# run's rate per GPU hour); a spectral-gap ratio >= GAP_MIN marks metastable sets. No weights from this run.
# Needs the notebook setup; pt_pilot_agn.pkl, c2c_agn_relax.pkl, g0_agn_diag.pkl, u4_agn_plan.pkl, a3b_agn.pkl,
# a3b_agn_states_cold_real.npy. Checkpoint ms2_agn_screen_ck.pkl (rerun to resume); saves ms2_agn_screen.pkl.
import pickle, time, numpy as np, jax
from scipy.cluster.vq import kmeans2
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import spased.dev.jax_pt_dev as jpt

assert TAG == "agn"
BETA_T, N_SWEEP, KEEP, BUDGET_MIN, SEED19 = (0.015, 0.025, 0.04, 0.06), 400, 10, 60, 71
# KEEP: states of all 65 replicas every KEEP sweeps (~4.3 MB each, also written into the checkpoint). The first attempt
# (KEEP 5, alongside HW1) killed the kernel, most likely host RAM; 10 halves it (40 kept sweeps per lane is enough for
# the classifier's energy features).
N_PER = {"L": (3, 2), "M": (3, 2), "H": (5, 1)}      # (C2c, A3b) starts per configuration; H's C2c includes lane 36
ISO_LANE, LAG_MSM, N_MICRO, GAP_MIN = 36, 10, 60, 10.0
CK, OUT19 = "ms2_agn_screen_ck.pkl", "ms2_agn_screen.pkl"
ANALYSE_ONLY = True        # the run finished (2026-10-15, 400 sweeps, 28.6 min): re-analyse the checkpoint, no GPU
BURN_SW, DWELL = 150, 5    # drop the relaxation from the beta = 1 starts; an entry counts if the new label is held >= DWELL
rng19 = np.random.default_rng(SEED19)

with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pt = pickle.load(f)
with open("c2c_agn_relax.pkl", "rb") as f:
    C = pickle.load(f)
with open("g0_agn_diag.pkl", "rb") as f:
    G0 = pickle.load(f)
with open("u4_agn_plan.pkl", "rb") as f:
    P4 = pickle.load(f)
with open("a3b_agn.pkl", "rb") as f:
    Sa = np.asarray(pickle.load(f)["out"]["cold_real"]["S"], float)
assert getattr(model, "emulator", None) is not None, "set model.emulator (the pilot's emulator) first"
model.set_parameters(pt["theta_ref"])
s_ = pt["settings"]
Wcv, cen, route = np.stack([P4["w1"], P4["w2"]], axis=1), np.asarray(P4["clusters"]), list(P4["route"])
CN = {c: "LMHPQRS"[i] for i, c in enumerate(route)}
names_c = [CN.get(c, str(c)) for c in range(len(cen))]
label_of = lambda S: np.argmin((((S @ Wcv)[..., None, :] - cen) ** 2).sum(-1), axis=-1)

# ---- starts: the same 16 stored states at every rung ----
la = label_of(Sa[len(Sa) // 2:])
maj = np.array([CN.get(np.bincount(la[:, j], minlength=len(cen)).argmax(), "?") for j in range(la.shape[1])])
Xa = np.load("a3b_agn_states_cold_real.npy")[:, 1:].astype(float)
X1 = np.asarray(C["state"]["theta"], float)[1:]
pops = dict(G0["pops"])
c2c_of = {"L": [int(x) for x in pops.get("L", [])], "M": [int(x) for x in pops.get("M'", [])],
          "H": [int(x) for x in pops.get("H", [])]}
starts, start_lab = [], []
for cfg, (n_c, n_a) in N_PER.items():
    lanes = list(c2c_of[cfg])
    if cfg == "H" and ISO_LANE in lanes:
        lanes.remove(ISO_LANE)
        pick = [ISO_LANE] + list(rng19.choice(lanes, n_c - 1, replace=False))
    else:
        pick = list(rng19.choice(lanes, n_c, replace=False))
    starts += [X1[l] for l in pick]
    start_lab += [f"C2c {cfg}{' (lane 36)' if l == ISO_LANE else ''}" for l in pick]
    chains = np.flatnonzero(maj == cfg)
    for j in rng19.choice(chains, min(n_a, len(chains)), replace=False):
        starts.append(Xa[-1, j])
        start_lab.append(f"A3b {cfg}")
starts = np.asarray(starts)
n_lane = len(starts)
betas_p = np.asarray(pt["betas"], float)
slots = sorted({int(np.argmin(np.abs(betas_p[1:] - b))) + 1 for b in BETA_T})
print(f"rungs: pilot slots {slots} at beta {[round(float(betas_p[s]), 4) for s in slots]}; {n_lane} lanes per rung: "
      + ", ".join(f"{l} {start_lab.count(l)}" for l in dict.fromkeys(start_lab)))
slot_of = np.repeat(slots, n_lane)
TH0 = np.tile(starts, (len(slots), 1))

# ---- the run (frozen pilot settings; no exchange; resumable) ----
kw = {k: s_[k] for k in ("local_kernel", "metric", "metric_rank", "metric_window", "metric_cutoff",
                         "metric_max_stretch", "metric_shrinkage", "hmc_length_scale",
                         "hmc_length_quantile", "hmc_jitter", "hmc_calibration_fraction",
                         "hmc_calibration_min", "hmc_length", "n_local", "max_tree_depth",
                         "target_acceptance", "batch_size") if k in s_}
kw.update(exchange=False, trace_every=1, keep_every=10 ** 6, keep_ladder_every=KEEP, independence=False)
try:
    with open(CK, "rb") as f:
        cont = pickle.load(f)
    print(f"resuming from {CK}")
except FileNotFoundError:
    cont = jpt.fixed_temperature_start(pt, slot_of, TH0, phase="production")
    cont["state"]["key"] = np.asarray(jax.random.PRNGKey(SEED19))
    cont["state"]["rng_state"] = np.random.default_rng(SEED19).bit_generator.state
t0 = time.time()
if ANALYSE_ONLY:
    res = cont                                                          # the checkpoint holds every record
else:
    res = jpt.run_replica_exchange(obs_list, model, sm, spatial_priors, continue_from=cont,
                                   num_sweeps=max(N_SWEEP - len(cont.get("V", [])), 0), time_budget=60 * BUDGET_MIN,
                                   checkpoint_path=CK, **kw)
S = np.asarray(res["summaries"], float)[:, 1:]                           # (n, slots x lanes, J)
V = np.asarray(res["V"], float)[:, 1:]
n = len(V)
gpu_h = float(np.sum(res.get("seconds", [0.0]))) / 3600 or (time.time() - t0) / 3600
print(f"{n} of {N_SWEEP} sweeps; GPU time {gpu_h * 60:.1f} min" + ("" if n >= N_SWEEP else "; rerun to continue"))


# ---- discovery analysis per rung ----
def tica_coords(trajs, lag, k=6):
    X0 = np.concatenate([x[:-lag] for x in trajs])
    X1_ = np.concatenate([x[lag:] for x in trajs])
    mu_ = 0.5 * (X0.mean(0) + X1_.mean(0))
    X0, X1_ = X0 - mu_, X1_ - mu_
    C0 = 0.5 * (X0.T @ X0 + X1_.T @ X1_) / len(X0)
    Ct = 0.5 * (X0.T @ X1_ + X1_.T @ X0) / len(X0)
    w, U = np.linalg.eigh(C0)
    keep = w > 1e-10 * w.max()
    Wh = U[:, keep] / np.sqrt(w[keep])
    lam, R = np.linalg.eigh(Wh.T @ Ct @ Wh)
    o = np.argsort(-lam)[:k]
    return [(x - mu_) @ (Wh @ R[:, o] * lam[o]) for x in trajs]


def msm_timescales(dtr, lag, nmic, k=6):
    Cm = np.zeros((nmic, nmic))
    for d in dtr:
        np.add.at(Cm, (d[:-lag], d[lag:]), 1.0)
    nc_, lab_ = connected_components(csr_matrix(Cm > 0), directed=True, connection="strong")
    sets = sorted([np.flatnonzero(lab_ == q) for q in range(nc_)], key=len, reverse=True)
    big = sets[0]
    Cb = Cm[np.ix_(big, big)]
    Cs, ci = Cb + Cb.T, Cb.sum(1)
    X = Cs / Cs.sum()
    for _ in range(20000):
        xi = X.sum(1)
        Xn = Cs / (ci[:, None] / xi[:, None] + ci[None, :] / xi[None, :])
        Xn /= Xn.sum()
        if np.max(np.abs(Xn - X)) < 1e-11:
            X = Xn
            break
        X = Xn
    pi = X.sum(1)
    T = X / pi[:, None]
    d_ = np.sqrt(pi)
    Sm = d_[:, None] * T / d_[None, :]
    w_, U_ = np.linalg.eigh(0.5 * (Sm + Sm.T))
    o_ = np.argsort(-w_)
    wv, R = w_[o_], (U_[:, o_] / d_[:, None])
    R = R / R[:, :1]
    ts = -lag / np.log(np.clip(np.abs(wv[1:k + 1]), 1e-12, 1 - 1e-12))
    return ts, len([s for s in sets if len(s) > 1]), big, R


def pcca_isa(R, m):
    """PCCA by the inner-simplex algorithm (as MS1): crisp metastable-set index per microstate of the largest set."""
    Y_ = R[:, :m]
    idx = [int(np.argmax(np.linalg.norm(Y_, axis=1)))]
    for _ in range(1, m):
        Q, _ = np.linalg.qr(Y_[idx].T)
        idx.append(int(np.argmax(np.linalg.norm(Y_ - (Y_ @ Q) @ Q.T, axis=1))))
    chi = np.clip(Y_ @ np.linalg.inv(Y_[idx]), 0, None)
    return chi.argmax(1)


out = {"slots": slots, "betas": [float(betas_p[s]) for s in slots], "start_lab": start_lab, "n": n, "gpu_h": gpu_h,
       "rungs": {}}
lab_all = label_of(S)                                                     # (n, slots x lanes)
for r_i, s in enumerate(slots):
    cols = np.arange(r_i * n_lane, (r_i + 1) * n_lane)
    lab_full = lab_all[:, cols]
    lab = lab_full[BURN_SW:]                                            # after the relaxation from the beta = 1 starts
    occ = {names_c[c]: float(np.mean(lab == c)) for c in range(len(cen))}
    occ_h = [{names_c[c]: float(np.mean(h == c)) for c in range(len(cen))} for h in np.array_split(lab, 2)]
    ent = {(names_c[a], names_c[b]): int(np.sum((lab[:-1] == a) & (lab[1:] == b)))
           for a in range(len(cen)) for b in range(len(cen)) if a != b}

    def committed(a, b):
        # entries a -> b where b is then held for >= DWELL sweeps (boundary flicker excluded)
        cnt = 0
        for j in range(lab.shape[1]):
            x = lab[:, j]
            for i in np.flatnonzero((x[:-1] == a) & (x[1:] == b)):
                if i + 1 + DWELL <= len(x) and np.all(x[i + 1:i + 1 + DWELL] == b):
                    cnt += 1
        return cnt

    ent_c = {(names_c[a], names_c[b]): committed(a, b) for a in range(len(cen)) for b in range(len(cen)) if a != b}
    moved = float(np.mean(lab_full[-1] != lab_full[0]))
    by_start = {}
    for g in dict.fromkeys(start_lab):
        idx = [i for i, s_l in enumerate(start_lab) if s_l == g]
        by_start[g] = {names_c[c]: float(np.mean(lab[-50:, idx] == c)) for c in range(len(cen))}
    trajs = [np.concatenate([S[BURN_SW:, c], V[BURN_SW:, c, None]], axis=1) for c in cols]
    allx = np.concatenate(trajs)
    keepf = allx.std(0) > 1e-8 * (np.abs(allx).mean(0) + 1e-30)
    trajs = [(x[:, keepf] - allx[:, keepf].mean(0)) / allx[:, keepf].std(0) for x in trajs]
    Y = tica_coords(trajs, LAG_MSM)
    cent, _ = kmeans2(np.concatenate(Y), N_MICRO, iter=50, minit="++", seed=SEED19)
    dtr = [np.argmin(((y[:, None, :] - cent[None]) ** 2).sum(-1), axis=1) for y in Y]
    ts, ncomp, big, R_ = msm_timescales(dtr, LAG_MSM, N_MICRO)
    ratios_ = ts[:-1] / np.maximum(ts[1:], 1e-12)
    gap = float(np.max(ratios_)) if len(ts) > 1 else np.nan
    # metastable sets (PCCA on the largest set; m = 1 + the number of timescales above the largest gap) and how they map
    # onto the summary labels and the start groups (frames after burn-in; microstates outside the largest set = "out")
    m_sets = int(np.argmax(ratios_)) + 2 if len(ratios_) else 1
    set_of = np.full(N_MICRO, -1)
    set_of[big] = pcca_isa(R_, m_sets)
    fr_set = np.concatenate([set_of[d] for d in dtr])
    fr_lab = lab.T.reshape(-1)
    fr_grp = np.repeat(np.array(list(start_lab)), lab.shape[0])
    xt_lab = {f"S{q}" if q >= 0 else "out": {names_c[c]: int(np.sum((fr_set == q) & (fr_lab == c))) for c in range(len(cen))}
              for q in sorted(set(fr_set.tolist()))}
    xt_grp = {f"S{q}" if q >= 0 else "out": {g: int(np.sum((fr_set == q) & (fr_grp == g))) for g in dict.fromkeys(start_lab)}
              for q in sorted(set(fr_set.tolist()))}
    out["rungs"][s] = dict(beta=float(betas_p[s]), occ=occ, occ_halves=occ_h, entries=ent, committed=ent_c,
                           moved=moved, by_start=by_start, ts=ts.tolist(), ncomp=ncomp, gap=gap, m_sets=m_sets,
                           sets_by_label=xt_lab, sets_by_start=xt_grp)
    frac = (n - BURN_SW) / max(n, 1)
    rate = {k: v / max(gpu_h * frac, 1e-9) for k, v in ent_c.items()}
    print(f"\n=== beta {betas_p[s]:.4f} (slot {s}); after {BURN_SW} burn-in sweeps ===\n   occupancy "
          + ", ".join(f"{k} {v:.2f}" for k, v in occ.items()) + "; halves " + " | ".join(
              ", ".join(f"{k} {v:.2f}" for k, v in h.items()) for h in occ_h) + f"; lanes ending in another label {moved:.2f}")
    print("   entries (all / committed >= " + str(DWELL) + " sweeps): " + ", ".join(
        f"{a}->{b} {ent[(a, b)]}/{ent_c[(a, b)]}" for (a, b) in ent if ent[(a, b)])
          + "  (committed per GPU hour: " + ", ".join(f"{a}->{b} {v:.0f}" for (a, b), v in rate.items() if v) + ")")
    print("   last-50-sweep labels by start group: " + "; ".join(
        f"{g}: " + ", ".join(f"{k} {v:.2f}" for k, v in d.items() if v > 0) for g, d in by_start.items()))
    print(f"   MSM (lag {LAG_MSM}): {ncomp} components; implied timescales {np.round(ts, 1).tolist()} sweeps; largest "
          f"consecutive ratio {gap:.1f} ({'metastable sets' if gap >= GAP_MIN else 'no gap >= ' + str(GAP_MIN)})")
    print(f"   PCCA into {m_sets} sets (frames): by label " + "; ".join(
        f"{q}: " + ", ".join(f"{k} {v}" for k, v in d.items() if v) for q, d in xt_lab.items()))
    print("      by start group " + "; ".join(
        f"{q}: " + ", ".join(f"{g} {v}" for g, v in d.items() if v) for q, d in xt_grp.items()))
with open(OUT19, "wb") as f:
    pickle.dump(out, f)
print(f"\nsaved {OUT19} (the run itself, with summaries and kept states, is in {CK})")
