# === C1 (AGN host, beta = 1, GPU ~15-25 min; run 2: sampler coordinates): NCMC screen along learned configuration differences ===
# Do learned collective displacements, interleaved with exact HMC relaxation, produce useful configuration
# changes at affordable cost (nonequilibrium candidate Monte Carlo; Nilmeier et al. 2011)? Screen only: no
# sampler change. Full vs shared-only driving, frozen settings, accepted crossings per GPU hour, residual
# endpoint mismatch, and a short continuation of the accepted endpoints.
#   Directions (learned, frozen; the same rule on any image): the means of A3b's unrestrained quench states,
#   assigned to U4's configurations (nearest centre in the (s1, s2) plane), and the differences between
#   configurations adjacent on U4's route (L <-> M, M <-> H). The route is a candidate route through the
#   discovered configurations, not an established transition path; mean differences are starting proposals.
#   Families: "full" = the per-pixel difference vector; "shared" = its shared-parameter part only (the
#   relaxation must then generate the pixel response; HMC also moves the shared parameters and may undo the
#   displacement -- measured, not assumed).
#   Protocol: perturb by D/K, then (relax, perturb) x (K - 1). relax = one sweep of the pilot's beta = 1 HMC
#   kernel (adapted metric, step size, length; frozen), slice moves OFF, with FRESH random streams carried
#   from call to call (fixed_temperature_start copies the pilot's key: reusing it would replay the same
#   momenta every sweep). Work W = - sum over perturbations of [ln pi(after) - ln pi(before)], acceptance
#   min(1, e^-W), split into its prior (+ log-Jacobian) and likelihood parts.
#   Coordinates (run 2): the sampler's unconstrained coordinates u of the beta = 1 band (bijections + the
#   amplitude map, no linear preconditioner; "coordinate_bands"): no prior box, translations have unit
#   Jacobian in u, and pi_u includes the bijection's log-Jacobian. Directions are mean differences in u.
#   Relaxation goes through theta (to_theta -> HMC -> to_u), as the sampler's own state does.
#   Run 1 (physical theta, 2026-10-14) was uninformative for "full": every protocol left the prior box at its
#   first step (a translation of ~24k bounded coordinates; states sit within the box margin).
#   This rule is exact for the eventual move when: the reverse of a +D protocol is the -D protocol (inverse
#   translations in reverse order -- the symmetric schedule gives that), +D and -D are chosen with equal
#   probability, the relaxation kernels are reversible with frozen settings and independent randomness.
#   Chains: N_PER equilibrium-ish states (A3b quench states, correlated, not established equilibrium samples)
#   from each end of each edge, driven toward the other end.
# Reported per setting and edge direction: work quantiles (and the prior / likelihood split); non-finite
# densities; relaxation acceptance
# and divergences; the crossing acceptance E[alpha 1{ends in target}] (target by nearest centre in (s1, s2));
# accepted crossings per GPU hour (that expectation x protocols per second of this batch; the per-call
# overhead of run_replica_exchange makes it conservative); endpoint mismatch beyond (s1, s2): z of every
# summary against the target configuration's states, median |z| and the worst summaries. Then N_CONT sweeps
# of the pilot's full production kernel (slices on) from accepted crossing endpoints: do they stay, and does
# the mismatch shrink?
# Reading (pre-registered, revised before the first run after review5, 2026-10-14):
#   promising: for some (family, K), >= 10 accepted crossings per GPU hour in each direction of an edge, and
#     the continued endpoints stay in the target with V within one within-state sd of its median -> build the
#     exact move and run an equal-time comparison (starts in L and M, with and without it).
#   one-sided (>= 10/h one way, ~0 the other): unresolved (relative weight or route); longer K from the
#     poor side.
#   no accepted crossing in any setting -> these translations at K <= 50 with 8 starts do not cross; that
#     rejects these protocols, not learned NCMC. Diagnose: reached the target in (s1, s2) but large W and
#     large shared-summary z -> relaxation inadequate; did not reach it or left the box -> route inadequate.
#   No weight estimates: the starts are not established equilibrium samples within each configuration.
# Needs model (with the pilot's emulator), obs_list, sm, spatial_priors; pt_pilot_agn.pkl,
# a3b_agn_states_cold_real.npy, u4_agn_plan.pkl. Saves c1_ncmc_screen.pkl.
import time, pickle, numpy as np, jax, jax.numpy as jnp
import spased.fitting.jax_pt as jpt
from spased.fitting.prior_draws import _as_prior_set
from spased.fitting.diagnostics import summary_matrix

assert TAG == "agn"
K_LIST, FAMILIES, N_PER, BATCH, N_CONT, SEED = (5, 20, 50), ("full", "shared"), 8, 32, 25, 101
rng = np.random.default_rng(0)
with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pt = pickle.load(f)
assert getattr(model, "emulator", None) is not None, "set model.emulator (the pilot's emulator)"
model.set_parameters(pt["theta_ref"])
slot = int(pt["n_replicas"]) - 1
A, names = summary_matrix(model)
s_ = pt["settings"]
kw = {k: s_[k] for k in ("local_kernel", "metric", "metric_rank", "metric_window", "metric_cutoff",
                         "metric_max_stretch", "metric_shrinkage", "hmc_length_scale",
                         "hmc_length_quantile", "hmc_jitter", "hmc_calibration_fraction",
                         "hmc_calibration_min", "hmc_length", "n_local", "max_tree_depth",
                         "target_acceptance", "batch_size") if k in s_}
kw.update(exchange=False, trace_every=1, keep_every=10 ** 6, keep_ladder_every=10 ** 6, independence=False)

# the beta = 1 log posterior in physical theta, and its prior box
target, _ = jpt._cached_scene_target(
    obs_list, model, sm, spatial_priors, _as_prior_set(spatial_priors), pt["preconditioners"],
    tuple(float(b) for b in pt["band_betas"]), "auto", "auto", 5, 0.1, 8, None, None, True, 1)
sl = target["slice"]
f_V = jax.jit(jax.vmap(target["V_theta"]))
box_lo, box_hi = np.asarray(sl["lo"], float), np.asarray(sl["hi"], float)
# the beta = 1 band's unconstrained coordinates (bijections + amplitude map) and its density parts there
cb = max(target["coordinate_bands"], key=lambda b: b["beta"])
assert abs(cb["beta"] - 1.0) < 1e-6, "no beta = 1 coordinate band"
f_to_u = jax.jit(jax.vmap(cb["to_u"]))
f_to_th = jax.jit(jax.vmap(cb["to_theta"]))
f_parts = jax.jit(jax.vmap(cb["parts"]))


def batched(f, TH):
    """f over rows in padded batches of BATCH (one compiled shape); tuples of outputs allowed."""
    out = []
    for i in range(0, len(TH), BATCH):
        blk = TH[i:i + BATCH]
        n = len(blk)
        if n < BATCH:
            blk = np.concatenate([blk, np.repeat(blk[-1:], BATCH - n, axis=0)])
        r = f(jnp.asarray(blk, jnp.float32))
        out.append(tuple(np.asarray(x, float)[:n] for x in r) if isinstance(r, tuple)
                   else np.asarray(r, float)[:n])
    if isinstance(out[0], tuple):
        return tuple(np.concatenate([o[j] for o in out]) for j in range(len(out[0])))
    return np.concatenate(out)


def lp(U):
    """(log pi_u, its prior + log-Jacobian part, its likelihood part) at u; non-finite -> -inf."""
    a, v = batched(f_parts, U)
    ok = np.isfinite(a) & np.isfinite(v)
    return np.where(ok, a + v, -np.inf), np.where(ok, a, -np.inf), np.where(ok, v, -np.inf)


to_u = lambda TH: batched(f_to_u, np.clip(TH, box_lo, box_hi))
to_th = lambda U: np.clip(batched(f_to_th, U), box_lo, box_hi)


# fresh random streams, carried from call to call (never the pilot's stored key)
stream = {"key": np.asarray(jax.random.PRNGKey(SEED)),
          "rng_state": np.random.default_rng(SEED).bit_generator.state}


def sweeps(TH, n, slices):
    """n sweeps of the pilot's beta = 1 kernel from the given states (fresh streams carried forward).
    Returns the end states, the per-sweep HMC acceptance and divergences per chain."""
    start = jpt.fixed_temperature_start(pt, np.full(len(TH), slot), TH, phase="production")
    start["state"]["key"], start["state"]["rng_state"] = stream["key"], stream["rng_state"]
    res = jpt.run_replica_exchange(obs_list, model, sm, spatial_priors, continue_from=start, num_sweeps=n,
                                   slice_moves=slices, verbose=0, **kw)
    stream["key"], stream["rng_state"] = res["state"]["key"], res["state"]["rng_state"]
    acc_ = np.asarray(res["acceptance"], float)[:, 1:]
    div_ = np.asarray(res["divergent"], float)[:, 1:] if res.get("divergent") is not None else np.zeros_like(acc_)
    return np.asarray(res["state"]["theta"], float)[1:], acc_, div_


# ---- configurations and learned directions ----
with open("u4_agn_plan.pkl", "rb") as f:
    P4 = pickle.load(f)
w1, w2, cen, route = P4["w1"], P4["w2"], np.asarray(P4["clusters"]), list(P4["route"])
X = np.load("a3b_agn_states_cold_real.npy")[:, 1:].astype(float)
X = X[len(X) // 2:].reshape(-1, X.shape[-1])
SX = X @ A
lab = np.argmin(((np.stack([SX @ w1, SX @ w2], 1)[:, None, :] - cen[None]) ** 2).sum(-1), axis=1)
UX = to_u(X)
mean_c = {c: UX[lab == c].mean(0) for c in route}  # in u
S_mu = {c: SX[lab == c].mean(0) for c in route}
S_sd = {c: np.maximum(SX[lab == c].std(0), 1e-3 * (SX.std(0) + 1e-12)) for c in route}
V_c = {c: batched(f_V, X[lab == c][rng.choice(np.sum(lab == c), min(24, np.sum(lab == c)), replace=False)])
       for c in route}
shi = np.asarray(model.layout.shared_indices()[0])
edges = [(route[i], route[i + 1]) for i in range(len(route) - 1)]
print("configurations on the route: " + ", ".join(
    f"{c} ({cen[c][0]:.1f}, {cen[c][1]:.1f}; {np.sum(lab == c)} states, median V {np.median(V_c[c]):.1f}, "
    f"sd {np.std(V_c[c]):.1f})" for c in route))
for a_, b_ in edges:
    D = mean_c[b_] - mean_c[a_]
    Dth = X[lab == b_].mean(0) - X[lab == a_].mean(0)
    print(f"   edge {a_}->{b_}: |D_u| shared part {np.linalg.norm(D[shi]):.2f} (of {np.linalg.norm(D):.2f} total); "
          f"largest u components: " + ", ".join(f"{j} {D[j]:+.2f}" for j in np.argsort(-np.abs(D))[:4])
          + "; shared changes (physical): " + ", ".join(f"{names[j]} {(Dth @ A)[j]:+.3f}" for j in range(len(names))
                                                    if "[" not in names[j] and abs((Dth @ A)[j]) > 1e-3))


def mismatch(TH, tgt):
    """z of every summary against the target configuration's states: (median |z| per chain, z matrix)."""
    z = (TH @ A - S_mu[tgt]) / S_sd[tgt]
    return np.median(np.abs(z), axis=1), z


def worst(z, n=3):
    mz = np.median(z, axis=0)
    return ", ".join(f"{names[j]} {mz[j]:+.1f}" for j in np.argsort(-np.abs(mz))[:n])


# chains: N_PER states from each end of each edge, driven toward the other end
TH0, DIR, TAGS = [], [], []
for a_, b_ in edges:
    D = mean_c[b_] - mean_c[a_]
    for src, sign in ((a_, +1), (b_, -1)):
        pick = rng.choice(np.flatnonzero(lab == src), N_PER, replace=False)
        TH0.append(UX[pick])  # u
        DIR.append(np.repeat((sign * D)[None], N_PER, 0))
        TAGS += [(a_, b_, src)] * N_PER
U0, DIR = np.concatenate(TH0), np.concatenate(DIR)
TH0 = to_th(U0)
dst = np.array([b if s == a else a for a, b, s in TAGS])
print(f"{len(TH0)} protocols per setting ({N_PER} per edge end); u -> theta -> u round trip at the starts: "
      f"max |du| {np.max(np.abs(to_u(TH0) - U0)):.2e}")
t0 = time.time()
sweeps(TH0, 1, False)  # compile the slice-free kernel outside the timings
print(f"compiled the relaxation kernel ({time.time() - t0:.0f} s)")

# ---- protocols ----
results = {}
for fam in FAMILIES:
    Dfam = DIR.copy()
    if fam == "shared":
        keep = np.zeros(Dfam.shape[1], bool)
        keep[shi] = True
        Dfam[:, ~keep] = 0.0
    for K in K_LIST:
        t0 = time.time()
        U = U0.copy()
        W, Wp, Wl = np.zeros(len(U)), np.zeros(len(U)), np.zeros(len(U))
        racc, rdiv = [], []
        lp0, a0, v0 = lp(U)
        for k in range(K):
            if k > 0:
                ok = np.isfinite(W)
                TH_r, a_k, d_k = sweeps(to_th(U), 1, False)
                racc.append(a_k[-1]), rdiv.append(d_k[-1])
                U = np.where(ok[:, None], to_u(TH_r), U)
                lp0, a0, v0 = lp(U)
            U_new = U + Dfam / K
            lp1, a1, v1 = lp(U_new)
            fin = np.isfinite(lp1) & np.isfinite(lp0) & np.isfinite(W)
            W = np.where(fin, W - (lp1 - lp0), np.inf)
            Wp, Wl = np.where(fin, Wp - (a1 - a0), np.inf), np.where(fin, Wl - (v1 - v0), np.inf)
            U = np.where(fin[:, None], U_new, U)
        TH = to_th(U)
        sec = time.time() - t0
        acc = np.where(np.isfinite(W), np.exp(-np.clip(W, -50, None)).clip(max=1.0), 0.0)
        Ze = np.stack([TH @ (A @ w1), TH @ (A @ w2)], axis=1)
        end_c = np.argmin(((Ze[:, None, :] - cen[None]) ** 2).sum(-1), axis=1)
        cross = end_c == dst
        V_end = batched(f_V, TH)
        racc = np.array(racc) if racc else np.full((1, len(TH)), np.nan)
        rdiv = np.array(rdiv) if rdiv else np.zeros((1, len(TH)))
        per_h = len(TH) / sec * 3600  # protocols per GPU hour in this batch
        print(f"\n{fam:6s} K = {K:2d} ({sec:.0f} s, {per_h:.0f} protocols per GPU hour): per edge direction, work "
              f"median [10%, 90%]; relaxation acceptance / divergences; crossing acceptance; accepted crossings "
              f"per GPU hour; reached the target in (s1, s2); V at the end - target median V; endpoint mismatch")
        for a_, b_ in edges:
            for src in (a_, b_):
                m = np.array([t == (a_, b_, src) for t in TAGS])
                tgt = b_ if src == a_ else a_
                Wm = W[m]
                fin = np.isfinite(Wm)
                wq = (np.percentile(Wm[fin], [50, 10, 90]) if fin.any() else [np.inf] * 3)
                ca = float(np.mean(acc[m] * cross[m]))
                mz, z = mismatch(TH[m], tgt)
                wpl = (np.median(Wp[m][fin]), np.median(Wl[m][fin])) if fin.any() else (np.inf, np.inf)
                print(f"   {src} -> {tgt}: W {wq[0]:+8.1f} [{wq[1]:+8.1f}, {wq[2]:+8.1f}] (prior {wpl[0]:+.1f}, "
                      f"likelihood {wpl[1]:+.1f}; non-finite {np.sum(~fin)}/{m.sum()}); relax acc "
                      f"{np.nanmean(racc[:, m]):.2f} / div {rdiv[:, m].sum():.0f}; crossing acc {ca:.2e}; {ca * per_h:.1f}/h; reached "
                      f"{cross[m].sum()}/{m.sum()}; dV {np.median(V_end[m]) - np.median(V_c[tgt]):+7.1f}; "
                      f"median |z| {np.median(mz):.1f} (worst: {worst(z)})")
        results[(fam, K)] = {"W": W, "W_prior": Wp, "W_like": Wl, "acc": acc, "end_cluster": end_c,
                             "cross": cross, "V_end": V_end, "theta_end": TH.astype(np.float32), "tags": TAGS, "seconds": sec,
                             "relax_acc": racc, "relax_div": rdiv}

# ---- short continuation of accepted crossing endpoints (full production kernel, slices on) ----
cand = [(key_, i) for key_, r in results.items() for i in np.flatnonzero(r["cross"] & (r["acc"] >= 0.01))]
if cand:
    if len(cand) > BATCH:
        cand = [cand[j] for j in np.sort(rng.choice(len(cand), BATCH, replace=False))]
    TH_c = np.stack([results[k_]["theta_end"][i] for k_, i in cand]).astype(float)
    tg_c = np.array([dst[i] for _, i in cand])
    t0 = time.time()
    pad = np.concatenate([TH_c, np.repeat(TH_c[-1:], len(TH0) - len(TH_c), 0)])  # the screen's chain count
    TH_e = sweeps(pad, N_CONT, True)[0][:len(TH_c)]
    Ze = np.stack([TH_e @ (A @ w1), TH_e @ (A @ w2)], axis=1)
    end_e = np.argmin(((Ze[:, None, :] - cen[None]) ** 2).sum(-1), axis=1)
    V_e, V_0 = batched(f_V, TH_e), batched(f_V, TH_c)
    print(f"\ncontinuation: {len(cand)} accepted crossing endpoints (acceptance >= 0.01), {N_CONT} production "
          f"sweeps ({time.time() - t0:.0f} s); per setting: stayed in the target; V - target median V at the "
          f"start -> end; median |z| start -> end")
    for k_ in results:
        m = np.array([c[0] == k_ for c in cand])
        if not m.any():
            continue
        tg = tg_c[m]
        dv0 = np.median([V_0[m][j] - np.median(V_c[t]) for j, t in enumerate(tg)])
        dv1 = np.median([V_e[m][j] - np.median(V_c[t]) for j, t in enumerate(tg)])
        mz0 = np.median([mismatch(TH_c[m][j:j + 1], t)[0][0] for j, t in enumerate(tg)])
        mz1 = np.median([mismatch(TH_e[m][j:j + 1], t)[0][0] for j, t in enumerate(tg)])
        print(f"   {k_[0]:6s} K = {k_[1]:2d}: {np.sum(end_e[m] == tg)}/{m.sum()} stayed; dV {dv0:+7.1f} -> "
              f"{dv1:+7.1f}; median |z| {mz0:.1f} -> {mz1:.1f}")
    cont = {"cand": cand, "theta_end": TH_e.astype(np.float32), "end_cluster": end_e, "V": V_e}
else:
    print("\nno accepted crossing endpoint (acceptance >= 0.01): no continuation")
    cont = None
with open("c1_ncmc_screen.pkl", "wb") as f:
    pickle.dump({"results": results, "edges": edges, "K_LIST": K_LIST, "families": FAMILIES,
                 "continuation": cont, "coordinates": "u (beta = 1 coordinate band)"}, f)
print("\nsaved c1_ncmc_screen.pkl")
