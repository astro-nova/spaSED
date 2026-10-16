# === C2 (AGN host, GPU ~30-45 min): biased heating / cooling round trip through the front ===
# Can a temporary bias carry configurations through the front (beta ~ 0.018) while heating lets the remaining
# parameters reorganize? (Review after C1, 2026-10-14: the evidence favours changing the intermediate
# distributions over translating under the unchanged cold target.) Screen only; no exact move yet, and the
# endpoint frequencies are not posterior weights.
#   Starts: dispersed A3b cold states of each discovered configuration (U4's clusters in the (s1, s2) plane,
#   by the rule there), assigned round-robin; one chain per lane where the configuration has enough chains.
#   Two arms in one batch, identical starts, matched cost: "free" (no bias) and "biased". Each repetition:
#     1. heat: the pilot's slots from beta = 1 down to the hot slot h, N_HEAT sweeps per slot, no bias in
#        either arm. h = the slot nearest beta_front / HOT_FACTOR (beta_front: jax_umbrella.front_slot).
#        The heating records give each configuration's branch in (s1, s2) per slot (median over its lanes)
#        and a per-slot scale (pooled within-configuration sd, neighbouring slots, floored at SD_MIN):
#        temperature-dependent centres and scales, since cold CV values extrapolate poorly to hot slots (A3f).
#     2. hold at h, N_HOLD sweeps: the biased arm is restrained to the mean of the branch centres at h
#        (kappa = KAPPA_REL / scale^2), so different starts share one auxiliary distribution; the free arm
#        is not restrained. Communication: the slowest direction between lanes (jax_umbrella.quench_direction,
#        fit on the first half of the hold, held out on the second half, against its autocorrelation-only
#        level 2 tau / n) -- does start dependence vanish on the hot side?
#     3. cool: slots h + 1 .. beta = 1, N_COOL sweeps per slot; each biased lane is guided along the branch of
#        a configuration adjacent to its start on U4's route (L -> M, M -> L or H, H -> M), kappa per slot as
#        in 2. The free arm cools unrestrained.
#     4. free: the bias removed completely, N_FREE sweeps at beta = 1. Over the last half: each lane's
#        configuration (nearest centre in (s1, s2)), its persistence (fraction of sweeps in it), V against
#        that configuration's median V (A3b states), and the z of EVERY summary against that configuration's
#        A3b states (median |z|, the worst ones; the native baseline is A3b's own block means). The shared
#        remainder of U4 (dust4, dust_bump, tau) shows up there if it lags.
#   Rates: persistent conversions (end configuration != start, persistence >= 0.9) per GPU hour per arm
#   (half the batch's wall time each). N_REP repetitions with independent starts and random streams.
# Reading (pre-registered):
#   promising: the biased arm converts >= 1/3 of its lanes persistently, converted lanes have V within one sd
#     of their configuration's median and median |z| within 1.5x the native baseline, and the free arm
#     converts fewer -> build it into an exact construction (an expanded-ensemble / replica network with an
#     unbiased cold member, or a closed heat-steer-cool NCMC proposal with full work accounting), then both
#     images.
#   the free arm converts about as often -> plain round trips through the front already reorganize; the
#     pilot's failure is then the ladder's flow (0 tours), not a barrier the bias must carry.
#   neither converts -> these coordinates and this schedule do not carry configurations through the front.
#     The hold says why: start dependence gone at h but the starts come back on cooling -> the memory lives
#     in coordinates the bias does not hold; still present at h -> hotter h or a longer hold first.
#   converted but large z or V deficit -> the remainder lags (relaxation), as U4 at M.
# Needs model (with the pilot's emulator), obs_list, sm, spatial_priors; pt_pilot_agn.pkl,
# a3b_agn_states_cold_real.npy, u4_agn_plan.pkl. Saves c2_agn_roundtrip.pkl after each repetition (reruns
# skip finished repetitions).
import os, time, pickle, numpy as np, jax, jax.numpy as jnp
from tqdm.auto import tqdm
import spased.fitting.jax_pt as jpt
import spased.dev.jax_umbrella as ju
from spased.fitting.prior_draws import _as_prior_set
from spased.fitting.diagnostics import summary_matrix

assert TAG == "agn"
assert jpt.DRIVER_REVISION >= "2026-10-14a", jpt.DRIVER_REVISION
N_LANE, N_REP = 16, 2                     # lanes per arm (two arms = the batch of 32), repetitions
N_HEAT, N_HOLD, N_COOL, N_FREE = 3, 60, 5, 60
HOT_FACTOR, KAPPA_REL, SD_MIN, PERSIST = 3.0, 1.0, 1.0, 0.9
OUT = "c2_agn_roundtrip.pkl"
with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pt = pickle.load(f)
assert getattr(model, "emulator", None) is not None, "set model.emulator (the pilot's emulator)"
s_ = pt["settings"]
model.set_parameters(pt["theta_ref"])
A, names = summary_matrix(model)
J = len(names)
betas = np.asarray(pt["betas"], float)
top = len(betas) - 1
kw = {k: s_[k] for k in ("local_kernel", "metric", "metric_rank", "metric_window", "metric_cutoff",
                         "metric_max_stretch", "metric_shrinkage", "hmc_length_scale",
                         "hmc_length_quantile", "hmc_jitter", "hmc_calibration_fraction",
                         "hmc_calibration_min", "hmc_length", "n_local", "max_tree_depth",
                         "target_acceptance", "batch_size") if k in s_}
kw.update(exchange=False, trace_every=1, keep_every=10 ** 6, keep_ladder_every=10 ** 6, independence=False)

# V at beta = 1 for the configurations' reference states (as C1)
target, _ = jpt._cached_scene_target(
    obs_list, model, sm, spatial_priors, _as_prior_set(spatial_priors), pt["preconditioners"],
    tuple(float(b) for b in pt["band_betas"]), "auto", "auto", 5, 0.1, 8, None, None, True, 1)
f_V = jax.jit(jax.vmap(target["V_theta"]))


def batched(f, TH, B=32):
    out = []
    for i in range(0, len(TH), B):
        blk = TH[i:i + B]
        n = len(blk)
        if n < B:
            blk = np.concatenate([blk, np.repeat(blk[-1:], B - n, axis=0)])
        out.append(np.asarray(f(jnp.asarray(blk, jnp.float32)), float)[:n])
    return np.concatenate(out)


# ---- configurations (U4's rule) and their A3b reference states ----
with open("u4_agn_plan.pkl", "rb") as f:
    P4 = pickle.load(f)
w1, w2, cen, route = P4["w1"], P4["w2"], np.asarray(P4["clusters"]), list(P4["route"])
Wcv = np.stack([w1, w2], axis=1)
CN = {c: "LMHPQRS"[i] for i, c in enumerate(route)}
nearest = lambda Z: np.argmin(((Z[..., None, :] - cen) ** 2).sum(-1), axis=-1)
Xa = np.load("a3b_agn_states_cold_real.npy")[:, 1:].astype(float)
Xa = Xa[len(Xa) // 2:]                                     # (n, chains, ndim), late half
SXa = Xa @ A
lab_a = nearest(SXa @ Wcv)                                 # (n, chains)
maj = np.array([np.bincount(lab_a[:, j], minlength=len(cen)).argmax() for j in range(lab_a.shape[1])])
flat_S, flat_lab = SXa.reshape(-1, J), lab_a.ravel()
S_mu = {c: flat_S[flat_lab == c].mean(0) for c in route}
S_sd = {c: np.maximum(flat_S[flat_lab == c].std(0), 1e-3 * (flat_S.std(0) + 1e-12)) for c in route}
rng0 = np.random.default_rng(7)
V_c = {}
for c in route:
    idx = np.flatnonzero(flat_lab == c)
    V_c[c] = batched(f_V, Xa.reshape(-1, Xa.shape[-1])[rng0.choice(idx, min(24, len(idx)), replace=False)])
# native baseline: median |z| of A3b block means (N_FREE // 2 consecutive states of one chain)
nb = N_FREE // 2
base = [np.median(np.abs((SXa[:nb, j].mean(0) - S_mu[maj[j]]) / S_sd[maj[j]]))
        for j in range(SXa.shape[1]) if np.mean(lab_a[:nb, j] == maj[j]) >= PERSIST and maj[j] in S_mu]
base_z = float(np.median(base)) if base else np.nan
nbrs = {c: [route[i] for i in (k - 1, k + 1) if 0 <= i < len(route)] for k, c in enumerate(route)}

# ---- the schedule ----
k_f, _ = ju.front_slot(pt)
b_f = betas[k_f]
h = int(np.argmin(np.abs(np.log(betas[1:k_f]) - np.log(b_f / HOT_FACTOR)))) + 1
heat_slots = list(range(top, h - 1, -1))
cool_slots = list(range(h + 1, top + 1))
n_sw = N_HEAT * len(heat_slots) + N_HOLD + N_COOL * len(cool_slots) + N_FREE
print(f"configurations on U4's route: " + ", ".join(
    f"{CN[c]} ({cen[c][0]:.1f}, {cen[c][1]:.1f}; {np.sum(maj == c)} A3b chains, median V {np.median(V_c[c]):.1f}, "
    f"sd {np.std(V_c[c]):.1f})" for c in route) + f"; native block-mean median |z| {base_z:.2f}")
print(f"front: slot {k_f} (beta {b_f:.4f}); hot slot h = {h} (beta {betas[h]:.4f}); {len(heat_slots)} heating "
      f"and {len(cool_slots)} cooling slots; {n_sw} sweeps per repetition, {N_REP} repetitions, "
      f"{2 * N_LANE} lanes ({N_LANE} free + {N_LANE} biased)")

stream = {}


def stage(TH, slot, n, C, K):
    """n sweeps of the pilot's kernel (slices on) at one slot for every lane, with per-lane restraints
    (centres C, kappa K: (lanes, 2)) on (s1, s2); fresh random streams carried forward."""
    start = jpt.fixed_temperature_start(pt, np.full(len(TH), slot), TH, phase="production")
    start["state"]["key"], start["state"]["rng_state"] = stream["key"], stream["rng_state"]
    start["bias"] = {"cv_weights": Wcv, "center": np.vstack([np.zeros((1, 2)), C]),
                     "kappa": np.vstack([np.zeros((1, 2)), K])}
    res = jpt.run_replica_exchange(obs_list, model, sm, spatial_priors, continue_from=start, num_sweeps=n,
                                   verbose=0, **kw)
    stream["key"], stream["rng_state"] = res["state"]["key"], res["state"]["rng_state"]
    return (np.asarray(res["state"]["theta"], float)[1:], np.asarray(res["summaries"], float)[:, 1:],
            np.asarray(res["V"], float)[:, 1:], np.asarray(res["acceptance"], float)[:, 1:])


def pick_starts(r):
    g = np.random.default_rng(1000 + r)
    cfg = np.array([route[i % len(route)] for i in range(N_LANE)])
    th, tgt, seen = [], [], {c: 0 for c in route}
    perm = {c: g.permutation(np.flatnonzero(maj == c)) for c in route}
    for c in cfg:
        j = perm[c][seen[c] % len(perm[c])]
        t = g.choice(np.flatnonzero(lab_a[:, j] == c))
        th.append(Xa[t, j])
        tgt.append(nbrs[c][seen[c] % len(nbrs[c])])
        seen[c] += 1
    return np.array(th), cfg, np.array(tgt)


done = []
if os.path.exists(OUT):
    with open(OUT, "rb") as f:
        done = pickle.load(f)["reps"]
    print(f"{len(done)} repetition(s) already in {OUT}")
for r in range(len(done), N_REP):
    th0, cfg, tgt = pick_starts(r)
    stream.update(key=np.asarray(jax.random.PRNGKey(500 + r)),
                  rng_state=np.random.default_rng(500 + r).bit_generator.state)
    TH = np.concatenate([th0, th0])
    cfg2 = np.concatenate([cfg, cfg])
    zero = np.zeros((2 * N_LANE, 2))
    t0 = time.time()
    stage(TH, top, 1, zero, zero)  # compile outside the timings (result discarded)
    t_comp = time.time() - t0
    t0 = time.time()
    rec = {"cfg": cfg, "tgt": tgt, "heat": {}, "cool": {}}
    bar = tqdm(total=n_sw, desc=f"repetition {r + 1}/{N_REP}")
    for s in heat_slots:
        TH, S, V, ac = stage(TH, s, N_HEAT, zero, zero)
        rec["heat"][s] = (S.astype(np.float32), V, ac)
        bar.update(N_HEAT)
    cvs = {s: rec["heat"][s][0].astype(float) @ Wcv for s in heat_slots}       # (n, lanes, 2)
    branch = {c: {s: np.median(cvs[s][:, cfg2 == c].reshape(-1, 2), axis=0) for s in heat_slots} for c in route}

    def scale(s):
        near = [x for x in (s - 1, s, s + 1) if x in cvs]
        v = [np.var(np.concatenate([cvs[x][:, cfg2 == c].reshape(-1, 2) for x in near]), axis=0) for c in route]
        return np.maximum(np.sqrt(np.mean(v, axis=0)), SD_MIN)
    kap = {s: KAPPA_REL / scale(s) ** 2 for s in heat_slots}
    C, K = zero.copy(), zero.copy()
    C[N_LANE:] = np.mean([branch[c][h] for c in route], axis=0)
    K[N_LANE:] = kap[h]
    TH, S, V, ac = stage(TH, h, N_HOLD, C, K)
    rec["hold"] = (S.astype(np.float32), V, ac, C.copy(), K.copy())
    bar.update(N_HOLD)
    for s in cool_slots:
        C, K = zero.copy(), zero.copy()
        C[N_LANE:] = np.array([branch[c][s] for c in tgt])
        K[N_LANE:] = kap[s]
        TH, S, V, ac = stage(TH, s, N_COOL, C, K)
        rec["cool"][s] = (S.astype(np.float32), V, ac)
        bar.update(N_COOL)
    TH, S, V, ac = stage(TH, top, N_FREE, zero, zero)
    rec["free"] = (S.astype(np.float32), V, ac)
    bar.update(N_FREE)
    bar.close()
    rec.update(seconds=time.time() - t0, compile_seconds=t_comp, branch=branch, kappa=kap,
               theta_end=TH.astype(np.float32), hot_slot=h, front_slot=k_f)
    done.append(rec)
    with open(OUT, "wb") as f:
        pickle.dump({"reps": done, "settings": dict(N_LANE=N_LANE, N_HEAT=N_HEAT, N_HOLD=N_HOLD, N_COOL=N_COOL,
                                                    N_FREE=N_FREE, HOT_FACTOR=HOT_FACTOR, KAPPA_REL=KAPPA_REL,
                                                    SD_MIN=SD_MIN), "route": route}, f)
    print(f"repetition {r + 1}: {rec['seconds'] / 60:.1f} min (+ {t_comp:.0f} s compile/first call); saved {OUT}")

# ---- report ----
arms = (("free", slice(0, N_LANE)), ("biased", slice(N_LANE, 2 * N_LANE)))
conv_tot = {a: 0 for a, _ in arms}
lanes_tot, hours = 0, 0.0
for r, rec in enumerate(done):
    cfg, tgt = rec["cfg"], rec["tgt"]
    h_ = rec["hot_slot"]
    print(f"\nrepetition {r + 1} (hot slot {h_}, beta {betas[h_]:.4f}; {rec['seconds'] / 60:.1f} min)")
    # branches through the front
    sl_show = [s for s in sorted(rec["branch"][route[0]]) if s in (h_, rec["front_slot"], top)
               or s == (h_ + top) // 2]
    print("   branches (s1, s2) during heating at slots " + ", ".join(f"{s} (beta {betas[s]:.3f})" for s in sl_show)
          + ": " + "; ".join(f"{CN[c]} " + " ".join(f"({rec['branch'][c][s][0]:.0f}, {rec['branch'][c][s][1]:.0f})"
                                                    for s in sl_show) for c in route))
    # communication at the hot slot
    S_h = rec["hold"][0].astype(float)
    half = len(S_h) // 2
    for a, L in arms:
        q = ju.quench_direction(S_h[:half, L], late=0.0)
        r_ho, _ = ju.ratio_along(S_h[half:, L], q["weights"], late=0.0)
        ph = S_h[half:, L] @ q["weights"]
        tau = float(ju.pooled_tau(ph[..., None])[0])
        carr = np.argsort(-np.abs(np.nan_to_num(q["corr"])))[:4]
        pos = S_h[half:, L] @ Wcv
        cpos = "; ".join(f"{CN[c]} ({np.median(pos[:, cfg == c, 0]):.0f}, {np.median(pos[:, cfg == c, 1]):.0f})"
                         for c in route)
        print(f"   hold, {a:6s}: slowest direction between lanes held out {r_ho:.2f} (autocorrelation alone "
              f"~{2 * tau / max(len(S_h) - half, 1):.2f}, tau {tau:.0f}); carried by "
              + ", ".join(f"{names[j]} {q['corr'][j]:+.2f}" for j in carr) + f"; (s1, s2) by start: {cpos}")
    # endpoints
    S_f, V_f = rec["free"][0].astype(float), rec["free"][1]
    last, Vl = S_f[len(S_f) // 2:], V_f[len(V_f) // 2:]
    labs = nearest(last @ Wcv)                                         # (n, lanes)
    end = np.array([np.bincount(labs[:, i], minlength=len(cen)).argmax() for i in range(labs.shape[1])])
    pers = np.mean(labs == end[None], axis=0)
    zl = np.stack([(last[:, i].mean(0) - S_mu[end[i]]) / S_sd[end[i]] if end[i] in S_mu else np.full(J, np.nan)
                   for i in range(labs.shape[1])])
    dV = np.array([np.median(Vl[:, i]) - np.median(V_c[end[i]]) if end[i] in V_c else np.nan
                   for i in range(labs.shape[1])])
    cfg2, tgt2 = np.concatenate([cfg, cfg]), np.concatenate([tgt, tgt])
    for a, L in arms:
        idx = np.arange(2 * N_LANE)[L]
        conv = (end[idx] != cfg2[idx]) & (pers[idx] >= PERSIST)
        conv_tot[a] += int(conv.sum())
        print(f"   end, {a:6s}: persistent conversions {conv.sum()}/{len(idx)}"
              + (f" (to the guided configuration {np.sum(conv & (end[idx] == tgt2[idx]))})" if a == "biased" else ""))
        groups = sorted({(cfg2[i], end[i]) for i in idx})
        for c0, c1 in groups:
            m = idx[(cfg2[idx] == c0) & (end[idx] == c1)]
            mz = np.median(np.abs(zl[m]), axis=1)
            wz = np.median(zl[m], axis=0)
            worst = ", ".join(f"{names[j]} {wz[j]:+.1f}" for j in np.argsort(-np.abs(np.nan_to_num(wz)))[:3])
            print(f"      {CN[c0]} -> {CN.get(c1, c1)}: {len(m)} lanes, persistence {np.median(pers[m]):.2f}, dV "
                  f"{np.median(dV[m]):+6.1f} (sd {np.std(V_c.get(c1, [np.nan])):.1f}), median |z| {np.median(mz):.2f} "
                  f"(native {base_z:.2f}); worst {worst}")
    lanes_tot += N_LANE
    hours += rec["seconds"] / 3600
print(f"\ntotal: persistent conversions per arm " + ", ".join(f"{a} {conv_tot[a]}/{lanes_tot}" for a, _ in arms)
      + f"; per GPU hour (half the batch's time each): "
      + ", ".join(f"{a} {conv_tot[a] / max(hours / 2, 1e-9):.1f}" for a, _ in arms))
