# === C2c (AGN host, GPU ~30 min): do C2's round-trip endpoints relax at beta = 1? ===
# C2's endpoints (both arms, both repetitions: 64 lanes) sat in a persistent configuration but fit 10-33 nats
# below that configuration's A3b median V, with median |z| 0.3-0.9 over every summary (native 0.19; Fe II,
# dust4, dust_bump, dust2 levels, logmass[core] worst). Continue them N_CONT sweeps at beta = 1 with the
# pilot's production kernel (slices on, no bias, fresh streams): unrelaxed arrival or a slow sub-state?
# Per thirds of the continuation, by arm and (start -> C2 end configuration): the fraction of sweeps still in
# the C2 end configuration, median V - that configuration's A3b median V, and the median |z| of the third's
# mean of every summary against the configuration's A3b states (native: A3b block means).
# Reading (pre-registered):
#   relaxes: in the last third, converted lanes stay in their configuration with median dV >= -1 sd and
#     median |z| <= 1.5x native -> the round trip delivers proper states of the configuration within ~N_CONT
#     sweeps; what remains is making the round trip exact (C2b's work) and its cost.
#   persists: median dV <= -15 or median |z| >= 2x native in the last third -> a slow remainder (a
#     sub-state, as at M in U4); the arrival needs more than relaxation time.
#   leaves: lanes change configuration -> C2's 30-sweep persistence window was too short.
# Needs model (with the pilot's emulator), obs_list, sm, spatial_priors; pt_pilot_agn.pkl,
# a3b_agn_states_cold_real.npy, u4_agn_plan.pkl, c2_agn_roundtrip.pkl. Checkpoint c2c_agn_relax.pkl
# (rerun to resume).
import pickle, numpy as np, jax, jax.numpy as jnp
import spased.dev.jax_pt_dev as jpt
from spased.fitting.prior_draws import _as_prior_set
from spased.fitting.diagnostics import summary_matrix

assert TAG == "agn"
N_CONT, BUDGET_MIN, CK = 600, 45, "c2c_agn_relax.pkl"   # 240 in the first run; 600 for K1a's records
with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pt = pickle.load(f)
assert getattr(model, "emulator", None) is not None, "set model.emulator (the pilot's emulator)"
s_ = pt["settings"]
model.set_parameters(pt["theta_ref"])
A, names = summary_matrix(model)
J = len(names)
top = len(pt["betas"]) - 1
kw = {k: s_[k] for k in ("local_kernel", "metric", "metric_rank", "metric_window", "metric_cutoff",
                         "metric_max_stretch", "metric_shrinkage", "hmc_length_scale",
                         "hmc_length_quantile", "hmc_jitter", "hmc_calibration_fraction",
                         "hmc_calibration_min", "hmc_length", "n_local", "max_tree_depth",
                         "target_acceptance", "batch_size") if k in s_}
kw.update(exchange=False, trace_every=1, keep_every=10 ** 6, keep_ladder_every=10 ** 6, independence=False)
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


# configurations and their A3b reference states (as C2)
with open("u4_agn_plan.pkl", "rb") as f:
    P4 = pickle.load(f)
Wcv, cen, route = np.stack([P4["w1"], P4["w2"]], axis=1), np.asarray(P4["clusters"]), list(P4["route"])
CN = {c: "LMHPQRS"[i] for i, c in enumerate(route)}
nearest = lambda Z: np.argmin(((Z[..., None, :] - cen) ** 2).sum(-1), axis=-1)
Xa = np.load("a3b_agn_states_cold_real.npy")[:, 1:].astype(float)
Xa = Xa[len(Xa) // 2:]
SXa = Xa @ A
lab_a = nearest(SXa @ Wcv)
maj = np.array([np.bincount(lab_a[:, j], minlength=len(cen)).argmax() for j in range(lab_a.shape[1])])
flat_S, flat_lab = SXa.reshape(-1, J), lab_a.ravel()
S_mu = {c: flat_S[flat_lab == c].mean(0) for c in route}
S_sd = {c: np.maximum(flat_S[flat_lab == c].std(0), 1e-3 * (flat_S.std(0) + 1e-12)) for c in route}
rng0 = np.random.default_rng(7)
V_c = {c: batched(f_V, Xa.reshape(-1, Xa.shape[-1])[rng0.choice(np.flatnonzero(flat_lab == c),
                                                                  min(24, np.sum(flat_lab == c)), replace=False)])
       for c in route}
base = [np.median(np.abs((SXa[:, j].mean(0) - S_mu[maj[j]]) / S_sd[maj[j]])) for j in range(SXa.shape[1])
        if np.mean(lab_a[:, j] == maj[j]) >= 0.9]
base_z = float(np.median(base))

# C2's endpoints, their start and end configurations
with open("c2_agn_roundtrip.pkl", "rb") as f:
    D = pickle.load(f)
N = D["settings"]["N_LANE"]
TH0, start_c, end_c, arm = [], [], [], []
for rec in D["reps"]:
    S_f = np.asarray(rec["free"][0], float)
    labs = nearest(S_f[len(S_f) // 2:] @ Wcv)
    TH0.append(np.asarray(rec["theta_end"], float))
    start_c += list(np.concatenate([rec["cfg"], rec["cfg"]]))
    end_c += [np.bincount(labs[:, i], minlength=len(cen)).argmax() for i in range(2 * N)]
    arm += ["free"] * N + ["biased"] * N
TH0, start_c, end_c, arm = np.concatenate(TH0), np.array(start_c), np.array(end_c), np.array(arm)
print(f"{len(TH0)} endpoints; native block-mean median |z| {base_z:.2f}; V sd per configuration "
      + ", ".join(f"{CN[c]} {np.std(V_c[c]):.1f}" for c in route))

# the continuation (zero bias: the same compiled kernel as C2 in this session)
start = jpt.fixed_temperature_start(pt, np.full(len(TH0), top), TH0, phase="production")
start["state"]["key"] = np.asarray(jax.random.PRNGKey(901))
start["state"]["rng_state"] = np.random.default_rng(901).bit_generator.state
start["bias"] = {"cv_weights": Wcv, "center": np.zeros((len(TH0) + 1, 2)), "kappa": np.zeros((len(TH0) + 1, 2))}
cont = start
try:
    with open(CK, "rb") as f:
        cont = pickle.load(f)
    print(f"resuming from {CK}")
except FileNotFoundError:
    pass
res = jpt.run_replica_exchange(obs_list, model, sm, spatial_priors, continue_from=cont,
                               num_sweeps=max(N_CONT - len(cont.get("V", [])), 0), time_budget=60 * BUDGET_MIN,
                               checkpoint_path=CK, **kw)
S = np.asarray(res["summaries"], float)[:, 1:]
V = np.asarray(res["V"], float)[:, 1:]
n = len(V)
if n < N_CONT:
    print(f"{n} of {N_CONT} sweeps in the budget: rerun to continue")

# ---- report by thirds ----
thirds = [(0, n // 3), (n // 3, 2 * n // 3), (2 * n // 3, n)]
lab_t = nearest(S @ Wcv)                                   # (n, lanes)
print(f"{n} sweeps; per group (arm, start -> C2 end): lanes; per third: in the C2 end configuration | median dV "
      f"| median |z| (native {base_z:.2f}); worst summaries in the last third")
for a in ("free", "biased"):
    for c0, c1 in sorted({(start_c[i], end_c[i]) for i in np.flatnonzero(arm == a)}):
        m = np.flatnonzero((arm == a) & (start_c == c0) & (end_c == c1))
        cells = []
        for t0, t1 in thirds:
            stay = np.mean(lab_t[t0:t1, m] == c1)
            dv = np.median(np.median(V[t0:t1, m], axis=0) - np.median(V_c[c1]))
            z = (S[t0:t1, m].mean(0) - S_mu[c1]) / S_sd[c1]
            cells.append(f"{stay:.2f} | {dv:+6.1f} | {np.median(np.median(np.abs(z), axis=1)):.2f}")
        wz = np.median((S[thirds[2][0]:, m].mean(0) - S_mu[c1]) / S_sd[c1], axis=0)
        worst = ", ".join(f"{names[j]} {wz[j]:+.1f}" for j in np.argsort(-np.abs(wz))[:3])
        print(f"   {a:6s} {CN[c0]} -> {CN[c1]} ({len(m):2d}): " + "   ".join(cells) + f"; worst {worst}")
moved = np.flatnonzero(np.array([np.mean(lab_t[thirds[2][0]:, i] == end_c[i]) for i in range(len(end_c))]) < 0.5)
print(f"lanes that left their C2 configuration (in it < 50% of the last third): {len(moved)}"
      + (": " + ", ".join(f"{arm[i]} {CN[end_c[i]]}->{CN.get(np.bincount(lab_t[thirds[2][0]:, i]).argmax(), '?')}"
                          for i in moved) if len(moved) else ""))
