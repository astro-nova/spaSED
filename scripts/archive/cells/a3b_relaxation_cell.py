# === A3b (overnight, <= 6 h): fixed-beta relaxation at the AGN front + a cold beta = 1 real/mock pair ===
# Design after U1 (2026-10-13: persistent start-set gaps in shared parameters, a coupled core trade-off
# narrow-line amplitude vs AGN disk + stars, in the bands of the known core misfit) and the reviewer's
# critique of the first draft (archive/review3_2026-10-13.md, "A3b v2" note in the plan).
#
# HOT (front, A1's slots: passage minimum, 5 slots; 12 + 12 chains by origin, stratified per slot;
# identical starts; each slot's pilot settings, frozen; compilation outside the budget):
#   S        base + slice moves along every free shared parameter (run_replica_exchange(shared_slices=True))
#   Bb       base + map B WITH the border (shared followers): moves along coupled shared-spatial directions
#   base     HMC + spatial slices, 70 min; scored on the matched first ~40 min, the tail estimates relaxation
#   B        (only if time is left at the end) map B without the border, as in A1
# COLD (beta = 1, base kernel only, the same rule on both targets: a short re-adaptation from the pilot's
# beta = 1 settings, then frozen): start set +1 = pilot beta = 1 states, -1 = U1's window-1 start-set-0
# states (the hidden core configuration); identical starts on
#   cold_real  the real data
#   cold_mock  a mock from one beta = 1 pilot state with the fit's own forward model (emulator) and
#              independent Gaussian noise at the observed sigma (no model or noise-model misspecification)
#   Reading: memory slow on the mock -> sampler work is warranted; fast on the mock, slow on the real data
#   -> mainly misspecification (M9's question at beta = 1, where the front question does not arise).
#
# SCORING (pre-registered): per category (shared parameters, spatial field levels, V), the origin-group
# difference within slots (slot sd units), in 10-sweep block means, against a permutation null (origin
# labels shuffled within slots; chains are independent, so this is valid under autocorrelation):
#   t_below  first matched time after which the worst |difference| stays below the null's 95% point
#   excess   time-average of (worst |difference| - null 95%)+ over the matched time
#   end      worst |difference| over the last two blocks, with the summary
# plus within-chain spread vs between-group gap (slow continuous coordinate vs two states), shared-parameter
# displacement per second, and map-B moves per entry. States every 25 sweeps are saved per arm
# (a3b_agn_states_<arm>.npy) for offline scoring of the core light partition (u1_hbeta_check-style).
# A pre-flight check prints whether the hot start sets differ in U1's shared parameters at all.
# Needs: model (with emulator), obs_list, sm, spatial_priors; u_agn_scan.pkl (U1). Saves after each arm
# (a3b_agn.pkl); rerunning skips finished arms. One GPU job at a time.
import os, copy, time, pickle, inspect, numpy as np, jax, jax.numpy as jnp
from spased.dev import jax_compensated as jc
import spased.dev.jax_pt_dev as jpt

assert TAG == "agn"
PILOT, U1, OUT = "pt_pilot_agn.pkl", "u_agn_scan.pkl", "a3b_agn.pkl"
PLAN = [("S", 40), ("Bb", 40), ("base", 70), ("cold_real", 40), ("cold_mock", 40), ("B", 40)]
TOTAL_H, SETUP_MIN = 6.0, 6          # cell cap; per-arm setup allowance (compilation, re-adaptation)
N_PER_GROUP, BLOCK, N_PERM, KEEP_STATES = 12, 10, 200, 25
L_B, NN, NC = 3, 3, 2                # map B: window length, Newton 3 + chord 2 (as in A1)
B_CHUNK = 8                          # bordered map B: chains per call (halved automatically on GPU OOM)
ANALYZE_ONLY = False                 # True: no sampling, score the arms saved in a3b_agn.pkl (seconds)
TOL = {"c": jnp.float32(1e-3), "rt": jnp.float32(1e-3), "cond": jnp.float32(1e7)}
U1_SHARED = ("log_hbeta_to_l5500", "log_lhbeta_broad_to_l5500", "dust_index", "dust_bump")
assert jpt.DRIVER_REVISION >= "2026-10-13b", "needs shared_slices"
t_cell = time.time()
rng0 = np.random.default_rng(0)

with open(PILOT, "rb") as f:
    base = pickle.load(f)
model.set_parameters(base["theta_ref"])
betas = np.asarray(base["betas"]); N = len(betas)
ID = np.asarray(base["identity"]); T = len(ID)
POS = np.empty_like(ID); POS[np.arange(T)[:, None], ID] = np.arange(N)
names = list(base["summary_names"])
shared = [j for j, n in enumerate(names) if "[" not in n]
spatial = [j for j, n in enumerate(names) if "[" in n]
from spased.fitting.diagnostics import summary_matrix
A_sum, _ = summary_matrix(model)

# ---- hot slots: passage minimum (window +-5 slots), A1's rule ----
D = 5
b_ = np.arange(N - 1); lo, hi = np.maximum(b_ - D, 0), np.minimum(b_ + 1 + D, N - 1)
side = np.zeros((N, N - 1), int); passes = np.zeros(N - 1)
lab = np.zeros(N, int); LAB = np.zeros((T, N), int)        # +1 reference last, -1 top last
for t in range(T):
    p = POS[t][:, None]
    new = np.where(p <= lo[None], -1, np.where(p >= hi[None], 1, 0))
    passes += ((new != 0) & (side != 0) & (new != side)).sum(0)
    side = np.where(new != 0, new, side)
    lab[ID[t, 0]], lab[ID[t, -1]] = 1, -1
    LAB[t] = lab[ID[t]]
inner = np.arange(D, N - 1 - D)
c = int(inner[np.argmin(passes[inner])])
SLOTS = np.arange(c - 2, c + 3)
print(f"hot: boundary {c}|{c + 1} ({passes[c]:.0f} passages); slots {SLOTS.tolist()}, beta "
      f"{betas[SLOTS[0]]:.3g}-{betas[SLOTS[-1]]:.3g}")

# ---- hot starts: late ladder snapshots by origin, stratified round-robin over the slots ----
LS = np.asarray(base["ladder_samples"]); ljs = np.asarray(base["ladder_sweeps"])
late = np.flatnonzero(ljs >= ljs.max() // 2)
rows = []
for g in (+1, -1):
    pools = {s: [i for i in late if LAB[ljs[i], s] == g] for s in SLOTS}
    for s in SLOTS:
        rng0.shuffle(pools[s])
    got, k = [], 0
    while len(got) < N_PER_GROUP and any(pools.values()):
        s = SLOTS[k % len(SLOTS)]
        if pools[s]:
            got.append((s, pools[s].pop(), g))
        k += 1
    if len(got) < N_PER_GROUP:
        raise RuntimeError(f"only {len(got)} {'reference' if g > 0 else 'beta=1'}-origin late states")
    rows += got
rows.sort(key=lambda r: r[0])
hot_slots = np.array([r[0] for r in rows]); hot_origin = np.array([r[2] for r in rows])
hot_theta = np.stack([LS[r[1], r[0]] for r in rows])
start_hot = jpt.fixed_temperature_start(base, hot_slots, hot_theta, burn_in=T // 5)
print("hot chains per slot (ref/beta=1): " + ", ".join(
    f"{s}: {np.sum((hot_slots == s) & (hot_origin > 0))}/{np.sum((hot_slots == s) & (hot_origin < 0))}"
    for s in SLOTS))
Sp = np.asarray(base["summaries"])[:, SLOTS].reshape(-1, len(names))
sd_hot = np.where(Sp.std(0) > 0, Sp.std(0), np.nan)
Vp = np.asarray(base["V"])[:, SLOTS].ravel(); sdV_hot = np.std(Vp[np.isfinite(Vp)])


# ---- scoring ----
def within_slot_diff(X, slot_c, grp_c):
    """origin difference (+1 minus -1) within slots, weighted by 1/(1/n0 + 1/n1); X (..., M, J)"""
    num, den = 0.0, 0.0
    for s in np.unique(slot_c):
        m0, m1 = (slot_c == s) & (grp_c > 0), (slot_c == s) & (grp_c < 0)
        if m0.any() and m1.any():
            w = 1.0 / (1.0 / m0.sum() + 1.0 / m1.sum())
            num = num + w * (X[..., m0, :].mean(-2) - X[..., m1, :].mean(-2))
            den += w
    return num / den


def perm_labels(slot_c, grp_c, rng):
    g = grp_c.copy()
    for s in np.unique(slot_c):
        m = np.flatnonzero(slot_c == s)
        g[m] = rng.permutation(g[m])
    return g


def score(o, slot_c, grp_c, sd, sdV, t_match, label):
    X = np.concatenate([o["S"] / sd, (o["V"] / sdV)[:, :, None]], axis=2)   # (n, M, J+1)
    nb = len(X) // BLOCK
    Xb = X[:nb * BLOCK].reshape(nb, BLOCK, *X.shape[1:]).mean(1)
    tb = np.cumsum(o["sec"][:nb * BLOCK].reshape(nb, BLOCK).sum(1))          # block end times
    inm = tb <= t_match + 1e-9
    nm = max(int(inm.sum()), 2)
    d = within_slot_diff(Xb, slot_c, grp_c)                                    # (nb, J+1)
    rng = np.random.default_rng(1)
    cats = {"shared": shared, "spatial": spatial, "V": [X.shape[2] - 1]}
    null = {k: [] for k in cats}
    for _ in range(N_PERM):
        dp = within_slot_diff(Xb[:nm], slot_c, perm_labels(slot_c, grp_c, rng))
        for k, js in cats.items():
            null[k].append(np.nanmax(np.abs(dp[:, js]), axis=1))
    out = {}
    print(f"  {label}: {len(o['sec'])} sweeps, {np.median(o['sec']):.2f} s/sweep; matched {t_match / 60:.1f} min "
          f"= {nm} blocks of {BLOCK}")
    allnames = names + ["V"]
    for k, js in cats.items():
        thr = float(np.quantile(np.asarray(null[k]), 0.95))
        worst = np.nanmax(np.abs(d[:nm, js]), axis=1)
        above = worst >= thr
        k_last = np.flatnonzero(above)
        t_below = 0.0 if not above.any() else (tb[k_last[-1]] if k_last[-1] < nm - 1 else np.nan)
        dt = np.diff(np.concatenate([[0.0], tb[:nm]]))
        excess = float(np.sum(np.clip(worst - thr, 0, None) * dt) / tb[nm - 1])
        e_end = np.abs(d[max(nm - 2, 0):nm, js]).mean(0)
        j_end = js[int(np.nanargmax(e_end))]
        out[k] = {"thr": thr, "t_below": t_below, "excess": excess, "end": float(np.nanmax(e_end)),
                  "end_name": allnames[j_end], "worst": worst}
        print(f"     {k:8s} null95 {thr:.2f} | t_below "
              + (f"{t_below / 60:5.1f} min" if np.isfinite(t_below) else "  never ")
              + f" | excess {excess:.2f} | end {out[k]['end']:.2f} ({allnames[j_end]})")
    # within-chain spread vs between-group gap, for the 3 summaries with the largest end gap
    e_all = np.abs(d[max(nm - 2, 0):nm]).mean(0)
    half = Xb[nm // 2:nm]
    within = np.sqrt(np.nanmean(half.var(axis=0, ddof=1), axis=0))
    top = np.argsort(-np.nan_to_num(e_all))[:3]
    print("     gap vs within-chain spread (slot sd): "
          + ", ".join(f"{allnames[j]} {e_all[j]:.2f} / {within[j]:.2f}" for j in top))
    # shared-parameter displacement per second (standardized)
    dS = np.abs(np.diff(o["S"][:, :, shared] / sd[shared], axis=0)).mean((0, 1))
    sps = float(np.median(o["sec"]))
    order = np.argsort(-dS)[:3]
    print(f"     shared displacement per second: mean {dS.mean() / sps:.3g} sd/s; top "
          + ", ".join(f"{names[shared[j]]} {dS[j] / sps:.3g}" for j in order))
    return out


# ---- compensated-move entries (map B) at the front (kept across reruns of this cell in the session) ----
if "entries" not in globals():
    entries = None


def b_entries():
    global entries
    if entries is None:
        amap = base["preconditioners"][0].get("amplitude_map")
        lp = model.build_log_posterior_fn(obs_list, sm, spatial_priors=spatial_priors, u_ref="init")[0]
        if amap is not None:
            sqrt_w, amp_names = np.asarray(amap["sqrt_w"], float), list(amap["names"])
        else:
            from spased.models.amplitude_map import spatial_response
            sqrt_w, amp_names = np.sqrt(spatial_response(obs_list, model, sm)), []
        ctx = jc.scene_context(model, sm, lp.physical, sqrt_w, amplitude_names=amp_names)
        kern = jc.make_kernels(ctx)
        fields = [f for f in dict.fromkeys(ctx["fol_fields"]) if ctx["fol_fields"].count(f) == 1]
        drivers = list(ctx["sh_names"]) + (["rotated:2"] if ctx["n_sh"] else []) + [f"spatial:{f}" for f in fields]
        early = np.flatnonzero((ljs >= T // 5) & (ljs < ljs.max() // 2))
        fit = LS[np.ix_(early[np.linspace(0, len(early) - 1, 4).astype(int)], SLOTS[[0, 2, 4]])].reshape(-1, LS.shape[-1])
        hst = LS[np.ix_(late, SLOTS)].reshape(-1, LS.shape[-1])
        entries = (kern, jc.setup_feature_moves(kern, fit, float(betas[c]), drivers, hst))
    return entries


def make_b_move(bordered):
    kern, ents = b_entries()
    key_spec = "spec" if bordered else "spec_noborder"

    def one(key, th, beta, sp, h):
        sp = dict(sp, beta=beta)
        link_fn, init = jc.make_window_link(kern, sp, h, NN, NC, TOL)
        return jc.orbit_window_step(key, init(th), link_fn, L_B)
    step = jax.jit(jax.vmap(one, in_axes=(0, 0, 0, None, None)))
    enames = [e["name"] for e in ents]
    # the bordered build carries K + M flux tangents per chain: all chains at once ran out of GPU
    # memory (5.4 GiB buffer), so chains go through in fixed-size chunks (last one padded: one shape)
    chunk = [B_CHUNK if bordered else None]

    def chunked(keys, th, bt, sp, h):
        n = th.shape[0]
        c = min(chunk[0] or n, n)
        outs = []
        for a in range(0, n, c):
            m = min(c, n - a)
            args = [x[a:a + m] for x in (keys, th, bt)]
            if m < c:
                args = [jnp.concatenate([x, jnp.repeat(x[:1], c - m, axis=0)]) for x in args]
            outs.append(jax.tree_util.tree_map(lambda x: x[:m], step(*args, sp, h)))
        return jax.tree_util.tree_map(lambda *x: jnp.concatenate(x), *outs)

    def move(key, TH, bts, active, force=None):
        k0, k1 = jax.random.split(key)
        i = int(jax.random.randint(k0, (), 0, len(ents))) if force is None else int(force)
        idx = np.flatnonzero(active)
        th1, disp, ok = chunked(jax.random.split(k1, len(idx)), TH[idx], jnp.asarray(bts[idx], jnp.float32),
                                ents[i][key_spec], jnp.float32(ents[i]["h"]))
        disp = np.asarray(disp)
        return TH.at[idx].set(th1), {"entry": enames[i], "moved": int(np.sum(disp != 0)),
                                     "abs_disp": float(np.mean(np.abs(disp)))}
    move.chunk = chunk
    return move, enames


# ---- cold beta = 1 pair: starts, and the mock ----
def cold_setup():
    with open(U1, "rb") as f:
        u1 = pickle.load(f)
    bw, bg = np.asarray(u1["bias"]["window"])[1:], np.asarray(u1["bias"]["group"])[1:]
    ch = int(np.flatnonzero((bw == 1) & (bg == 0))[0])
    LSu, lswu = np.asarray(u1["ladder_samples"]), np.asarray(u1["ladder_sweeps"])
    ku = np.flatnonzero(lswu >= 200)
    th_u1 = LSu[ku[np.linspace(0, len(ku) - 1, N_PER_GROUP).astype(int)], 1 + ch]
    top = late[:-1][np.linspace(0, len(late) - 2, N_PER_GROUP).astype(int)]   # the truth is not a start
    th_top = LS[top, N - 1]
    theta = np.concatenate([th_top, th_u1])
    origin = np.concatenate([np.ones(N_PER_GROUP, int), -np.ones(N_PER_GROUP, int)])
    truth = np.asarray(LS[late[-1], N - 1], float)              # one beta = 1 pilot state
    preds, _ = model.predict(truth, obs_list, sm)
    rngm = np.random.default_rng(123)
    mock = []
    print("cold: chi2/N per band at the mock truth, real data / mock:")
    for o, p_ in zip(obs_list, preds):
        p_ = np.asarray(p_, float).reshape(o.flux.shape)
        o2 = copy.deepcopy(o)
        o2.flux = p_ + rngm.standard_normal(p_.shape) * o.uncertainty
        good = o.good
        c_real = np.mean(((p_ - o.flux) / o.uncertainty)[good] ** 2)
        c_mock = np.mean(((p_ - o2.flux) / o.uncertainty)[good] ** 2)
        print(f"   {o.filter_name:>12s}: {c_real:7.2f} / {c_mock:5.2f}")
        mock.append(o2)
    model.set_parameters(base["theta_ref"])
    Sc = np.asarray(base["summaries"])[:, N - 1]
    sd = np.where(Sc.std(0) > 0, Sc.std(0), np.nan)
    Vc = np.asarray(base["V"])[:, N - 1]
    return theta, origin, mock, sd, float(np.std(Vc[np.isfinite(Vc)]))


# ---- pre-flight: do the hot start sets differ where U1 found the memory? ----
S0 = hot_theta @ A_sum
d0 = within_slot_diff(S0[None], hot_slots, hot_origin)[0] / sd_hot
print("pre-flight, hot starts (reference minus beta=1 origin, slot sd): "
      + ", ".join(f"{n} {d0[names.index(n)]:+.2f}" for n in U1_SHARED if n in names))
big = np.argsort(-np.abs(np.nan_to_num(d0)))[:6]
print("   largest: " + ", ".join(f"{names[j]} {d0[j]:+.2f}" for j in big))
if all(abs(d0[names.index(n)]) < 0.5 for n in U1_SHARED if n in names):
    print("   WARNING: the start sets barely differ in U1's shared parameters at these slots; the hot arms "
          "then test relaxation of other differences only")

# ---- runs ----
sig = inspect.signature(jpt.replica_exchange).parameters
kw = {k: v for k, v in base["settings"].items()
      if k in sig and k not in ("transport", "reestimate_after", "exchange")}
kw.update(batch_size=32, trace_every=1, keep_every=10**6, keep_ladder_every=KEEP_STATES,
          exchange=False, checkpoint_path=None, independence=False)
out, cold = {}, None
if os.path.exists(OUT):
    with open(OUT, "rb") as f:
        prev = pickle.load(f)
    if np.array_equal(prev.get("hot_slots"), hot_slots) and np.array_equal(prev.get("hot_origin"), hot_origin):
        out = prev["out"]
        print(f"resuming: arms already saved {list(out)}")


def save():
    with open(OUT, "wb") as f:
        pickle.dump({"out": out, "hot_slots": hot_slots, "hot_origin": hot_origin, "slots": SLOTS,
                     "names": names, "plan": PLAN}, f)


def keep(res, arm, extra_info=False):
    comp = np.array([sum(g[4] for g in gs if g[5]) for gs in res["groups"]])
    np.save(f"a3b_agn_states_{arm}.npy", np.asarray(res["ladder_samples"], np.float32))
    o = {"S": np.asarray(res["summaries"])[:, 1:], "V": np.asarray(res["V"])[:, 1:],
         "sec": np.asarray(res["seconds"]) - comp, "acc": np.asarray(res["acceptance"])[:, 1:],
         "step_size": np.asarray(res["step_size"])[1:]}
    if extra_info:
        o["extra_info"] = res["extra_info"]
    return o


for arm, minutes in PLAN:
    if arm in out:
        continue
    if ANALYZE_ONLY:
        print(f"{arm}: not saved, not run (ANALYZE_ONLY)")
        continue
    left = TOTAL_H * 60 - (time.time() - t_cell) / 60
    if left < minutes + SETUP_MIN:
        print(f"skipping {arm}: {left:.0f} min left in the {TOTAL_H:g} h cap")
        continue
    t0 = time.time()
    res = warm = None                                     # free the previous arm's device arrays
    if arm.startswith("cold"):
        if cold is None:
            cold = cold_setup()
        theta_c, origin_c, mock, _, _ = cold
        obs_arm = obs_list if arm == "cold_real" else mock
        start_c = jpt.fixed_temperature_start(base, np.full(len(theta_c), N - 1), theta_c,
                                              phase="warmup", keep_adaptation=True)
        warm = jpt.run_replica_exchange(obs_arm, model, sm, spatial_priors, continue_from=start_c,
                                        num_sweeps=0, warmup_rounds=(16,), step_adapt_sweeps=16,
                                        verbose=0, **kw)
        print(f"{arm}: re-adapted at beta = 1 in {(time.time() - t0) / 60:.1f} min; step sizes "
              f"{np.round(np.median(warm['step_size'][1:]), 4)} (median)")
        res = jpt.run_replica_exchange(obs_arm, model, sm, spatial_priors, continue_from=warm,
                                       num_sweeps=10**6, time_budget=minutes * 60, **kw)
        out[arm] = keep(res, arm)
    else:
        move = None
        if arm in ("Bb", "B"):
            move, enames = make_b_move(bordered=(arm == "Bb"))
            TH0 = jnp.asarray(start_hot["state"]["theta"], jnp.float32)
            B0, act = np.asarray(start_hot["betas"]), np.arange(len(start_hot["betas"])) > 0
            for i in range(len(enames)):                          # every entry's shape compiled up front
                while True:
                    try:
                        move(jax.random.PRNGKey(i), TH0, B0, act, force=i)
                        break
                    except Exception as err:                      # out of GPU memory: halve the chunk
                        c_ = move.chunk[0] or int(act.sum())
                        if "RESOURCE_EXHAUSTED" not in str(err) or c_ <= 1:
                            raise
                        move.chunk[0] = c_ // 2
                        print(f"arm {arm}: out of GPU memory at {c_} chains per call; retrying with "
                              f"{move.chunk[0]}")
            print(f"arm {arm}: {len(enames)} entries compiled in {time.time() - t0:.0f} s; "
                  f"{move.chunk[0] or int(act.sum())} chains per map-B call")
        extra = dict(extra_move=move, shared_slices=(arm == "S"))
        jpt.run_replica_exchange(obs_list, model, sm, spatial_priors, continue_from=start_hot, num_sweeps=1,
                                 verbose=0, **extra, **kw)           # compile the kernels
        res = jpt.run_replica_exchange(obs_list, model, sm, spatial_priors, continue_from=start_hot,
                                       num_sweeps=10**6, time_budget=minutes * 60, **extra, **kw)
        out[arm] = keep(res, arm, extra_info=move is not None)
    print(f"{arm}: {len(out[arm]['sec'])} sweeps at {np.median(out[arm]['sec']):.2f} s/sweep; arm "
          f"{(time.time() - t0) / 60:.1f} min, cell {(time.time() - t_cell) / 3600:.2f} h", flush=True)
    save()

# ---- reading ----
hot = [a for a, _ in PLAN if a in out and not a.startswith("cold")]
summary = {}
if hot:
    t_match = min(np.sum(out[a]["sec"]) for a in hot if a != "base")  if any(a != "base" for a in hot) \
        else np.sum(out["base"]["sec"])
    print(f"\n=== HOT (front, slots {SLOTS.tolist()}): matched {t_match / 60:.1f} min of sweep time ===")
    for a in hot:
        summary[a] = score(out[a], hot_slots, hot_origin, sd_hot, sdV_hot, t_match, a)
        if "extra_info" in out[a]:
            info = [x for x in out[a]["extra_info"] if x]
            by = {}
            for x in info:
                by.setdefault(x["entry"], []).append(x["moved"] / len(hot_origin))
            print("     map-B entries, chains moved per attempt: "
                  + ", ".join(f"{n} {np.mean(v):.2f} ({len(v)})" for n, v in by.items()))
    if "base" in out:
        print("  base over its full run (relaxation beyond the matched time):")
        summary["base_full"] = score(out["base"], hot_slots, hot_origin, sd_hot, sdV_hot,
                                     np.sum(out["base"]["sec"]), "base (full)")
cold_arms = [a for a in ("cold_real", "cold_mock") if a in out]
if cold_arms:
    if cold is None:
        cold = cold_setup()
    theta_c, origin_c, _, sd_c, sdV_c = cold
    t_match = min(np.sum(out[a]["sec"]) for a in cold_arms)
    print(f"\n=== COLD (beta = 1; +1 pilot beta=1 states, -1 U1 window-1 set-0 states): matched "
          f"{t_match / 60:.1f} min ===")
    slot_c = np.zeros(len(origin_c), int)
    for a in cold_arms:
        summary[a] = score(out[a], slot_c, origin_c, sd_c, sdV_c, t_match, a)
print("\nreading (pre-registered): an arm helps if its t_below / excess are clearly below the base's in the "
      "category that carries the memory (shared, from U1); COLD: memory as slow on the mock as on the real "
      "data -> sampler problem; fast on the mock, slow on the real data -> mainly misspecification. The core "
      "light partition is scored offline from a3b_agn_states_<arm>.npy.")
with open(OUT, "wb") as f:
    pickle.dump({"out": out, "hot_slots": hot_slots, "hot_origin": hot_origin, "slots": SLOTS,
                 "names": names, "plan": PLAN, "summary": summary}, f)
print(f"saved {OUT}; cell {(time.time() - t_cell) / 3600:.2f} h")
