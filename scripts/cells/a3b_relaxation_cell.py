# === A3b: fixed-beta relaxation at the AGN front, base / +S / +A / +B (GPU, ~1.6 h, overnight) ===
# A1's design (recovered from the 2026-10-08 session) on the new posterior, plus +S (U1, 2026-10-13:
# the persistent start-set differences sit in shared parameters, which get no collective moves).
# Fixed-temperature chains (no swaps) at the 5 slots around the pilot's passage minimum, 12 started
# from reference-origin and 12 from beta=1-origin states; the SAME start for every arm.
#   base: HMC + spatial slices (the pilot's settings, frozen: production phase of each slot)
#   +S:   base + slice moves along every free shared parameter (one generic rule:
#         run_replica_exchange(shared_slices=True); full V per trial)
#   +A:   base + compensated map A (extra_move)        +B: base + map B (unbordered)
# Equal sweep-time budget per arm (ARM_MIN), compilation excluded (a 1-sweep warm-up first).
# Scored: the origin-group difference (reference- minus beta=1-origin, in pilot slot sd) against
# matched sweep seconds, for V, every shared parameter and every spatial field level; the verdict
# per arm is the slowest remaining start dependence (max |difference| at the matched end).
# A positive +S result justifies pursuing shared updates; a negative one rejects only these
# individual slice moves (coupled shared-spatial motion stays open).
# Needs: model (with emulator), obs_list, sm, spatial_priors. Saves after each arm (a3b_agn.pkl);
# rerunning skips the arms already saved. One GPU job at a time.
import os, time, pickle, inspect, numpy as np, jax, jax.numpy as jnp
from spased.fitting import jax_compensated as jc
import spased.fitting.jax_pt as jpt

assert TAG == "agn"
PILOT, OUT = "pt_pilot_agn.pkl", "a3b_agn.pkl"
ARMS = ("S", "base", "A", "B")       # +S first: its new code path fails fast if broken
N_PER_GROUP = 12                 # chains per origin (12 + 12 + slot 0 -> one batch of 32)
ARM_MIN = 20                     # sweep-time budget per arm (minutes); total ~4 x 20 + setup
L_A, L_B = 5, 3                  # window lengths (as in A1)
NN, NC = 3, 2                    # B: Newton 3 + chord 2
TOL = {"c": jnp.float32(1e-3), "rt": jnp.float32(1e-3), "cond": jnp.float32(1e7)}
assert jpt.DRIVER_REVISION >= "2026-10-13b", "needs shared_slices"

with open(PILOT, "rb") as f:
    base = pickle.load(f)
model.set_parameters(base["theta_ref"])
betas = np.asarray(base["betas"]); N = len(betas)
ID = np.asarray(base["identity"]); T = len(ID)
POS = np.empty_like(ID); POS[np.arange(T)[:, None], ID] = np.arange(N)
names = list(base["summary_names"])

# ---- the bottleneck: passage minimum (window +-5 slots), automatically (A1's rule) ----
D = 5
b = np.arange(N - 1); lo, hi = np.maximum(b - D, 0), np.minimum(b + 1 + D, N - 1)
side = np.zeros((N, N - 1), int); passes = np.zeros(N - 1)
lab = np.zeros(N, int); LAB = np.zeros((T, N), int)        # by slot: +1 reference last, -1 top last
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
print(f"bottleneck: boundary {c}|{c + 1} ({passes[c]:.0f} passages); slots {SLOTS.tolist()}, "
      f"beta {betas[SLOTS[0]]:.3g}-{betas[SLOTS[-1]]:.3g}")

# ---- start states: ladder snapshots (second half of production) by origin label ----
LS = np.asarray(base["ladder_samples"]); ljs = np.asarray(base["ladder_sweeps"])
late = np.flatnonzero(ljs >= ljs.max() // 2)
cand = {+1: [], -1: []}
for i in late:
    for s in SLOTS:
        if LAB[ljs[i], s] != 0:
            cand[LAB[ljs[i], s]].append((i, s))
rng0 = np.random.default_rng(0)
pick = {}
for g in (+1, -1):
    if len(cand[g]) < N_PER_GROUP:
        raise RuntimeError(f"only {len(cand[g])} {'reference' if g > 0 else 'beta=1'}-origin states "
                           "in the late snapshots at these slots")
    sel = rng0.choice(len(cand[g]), N_PER_GROUP, replace=False)
    pick[g] = [cand[g][k] for k in sel]
rows = [(s, i, g) for g in (+1, -1) for i, s in pick[g]]
rows.sort(key=lambda r: r[0])                                   # chains ordered by slot (beta)
chain_slots = np.array([r[0] for r in rows])
theta0 = np.stack([LS[r[1], r[0]] for r in rows])
origin = np.array([r[2] for r in rows])                         # +1 reference, -1 beta = 1
start = jpt.fixed_temperature_start(base, chain_slots, theta0, burn_in=T // 5)
print(f"{len(rows)} chains: {np.sum(origin > 0)} reference-origin, {np.sum(origin < 0)} beta=1-origin")

# ---- compensated-move settings at the bottleneck (fixed; the solves run at the current state) ----
entries = None


def compensated_entries():
    global entries
    if entries is not None:
        return entries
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


def make_extra(arm):
    kern, ents_all = compensated_entries()
    if arm == "A":
        ents = [e for e in ents_all if e["A"] is not None]

        def one(key, th, beta, sp, h, Uhat, pin):
            sp = dict(sp, beta=beta)

            def lw(t):
                lpr, ll, cf = kern._log_parts(t, sp)
                return beta * ll + lpr + cf

            def link_fn(state, sign):
                t1 = kern.A_point(state["theta"], sign * h, sp, Uhat, pin)
                w1 = lw(t1)
                return dict(theta=t1, logw=w1), jnp.isfinite(w1) & jnp.all(jnp.isfinite(t1))
            return jc.orbit_window_step(key, dict(theta=th, logw=lw(th)), link_fn, L_A)
        args = lambda e: (e["spec_noborder"], jnp.float32(e["h"]), e["A"]["Uhat"], e["A"]["pin"])
    else:
        ents = list(ents_all)

        def one(key, th, beta, sp, h):
            sp = dict(sp, beta=beta)
            link_fn, init = jc.make_window_link(kern, sp, h, NN, NC, TOL)
            return jc.orbit_window_step(key, init(th), link_fn, L_B)
        args = lambda e: (e["spec_noborder"], jnp.float32(e["h"]))
    n_extra = len(args(ents[0]))
    step = jax.jit(jax.vmap(one, in_axes=(0, 0, 0) + (None,) * n_extra))
    enames = [e["name"] for e in ents]

    def move(key, TH, bts, active):
        k0, k1 = jax.random.split(key)
        i = int(jax.random.randint(k0, (), 0, len(ents)))          # fixed menu probabilities
        idx = np.flatnonzero(active)
        th1, disp, ok = step(jax.random.split(k1, len(idx)), TH[idx],
                             jnp.asarray(bts[idx], jnp.float32), *args(ents[i]))
        disp = np.asarray(disp)
        return TH.at[idx].set(th1), {"entry": enames[i], "moved": int(np.sum(disp != 0)),
                                     "abs_disp": float(np.mean(np.abs(disp))),
                                     "any_link": float(np.mean(np.asarray(ok)))}
    return move, enames


# ---- runs: the same start for every arm; compile outside the budget; save after each arm ----
sig = inspect.signature(jpt.replica_exchange).parameters
kw = {k: v for k, v in base["settings"].items()
      if k in sig and k not in ("transport", "reestimate_after", "exchange")}
kw.update(batch_size=32, trace_every=1, keep_every=10**6, keep_ladder_every=None, exchange=False,
          checkpoint_path=None, independence=False)
B_start = np.asarray(start["betas"]); act = np.arange(len(B_start)) > 0
TH_start = jnp.asarray(start["state"]["theta"], jnp.float32)
out = {}
if os.path.exists(OUT):
    with open(OUT, "rb") as f:
        prev = pickle.load(f)
    if np.array_equal(prev.get("chain_slots"), chain_slots) and np.array_equal(prev.get("origin"), origin):
        out = prev["out"]
        print(f"resuming: arms already saved {list(out)}")
t_cell = time.time()
for arm in ARMS:
    if arm in out:
        continue
    move = None
    if arm in ("A", "B"):
        move, enames = make_extra(arm)
        t = time.time(); move(jax.random.PRNGKey(1), TH_start, B_start, act)   # compile outside the budget
        print(f"arm {arm}: {len(enames)} menu entries; extra move compiled in {time.time() - t:.0f} s")
    extra = dict(extra_move=move, shared_slices=(arm == "S"))
    t = time.time()
    jpt.run_replica_exchange(obs_list, model, sm, spatial_priors, continue_from=start, num_sweeps=1,
                             verbose=0, **extra, **kw)                       # compile the kernels
    print(f"arm {arm}: kernels ready in {time.time() - t:.0f} s")
    res = jpt.run_replica_exchange(obs_list, model, sm, spatial_priors, continue_from=start,
                                   num_sweeps=10**6, time_budget=ARM_MIN * 60, **extra, **kw)
    comp = np.array([sum(g[4] for g in gs if g[5]) for gs in res["groups"]])
    out[arm] = {"S": np.asarray(res["summaries"])[:, 1:], "V": np.asarray(res["V"])[:, 1:],
                "sec": np.asarray(res["seconds"]) - comp, "extra_sec": np.asarray(res["extra_seconds"]),
                "extra_info": res["extra_info"], "acc": np.asarray(res["acceptance"])[:, 1:]}
    print(f"arm {arm}: {len(out[arm]['sec'])} sweeps, median {np.median(out[arm]['sec']):.2f} s/sweep "
          f"(extra move {np.median(out[arm]['extra_sec']):.2f} s); cell {(time.time() - t_cell) / 3600:.2f} h")
    with open(OUT, "wb") as f:
        pickle.dump({"out": out, "origin": origin, "chain_slots": chain_slots, "slots": SLOTS,
                     "names": names}, f)

# ---- reading: origin-group difference against matched sweep seconds ----
Sp = np.asarray(base["summaries"])[:, SLOTS].reshape(-1, len(names))
sdS = np.where(Sp.std(0) > 0, Sp.std(0), np.nan)
Vp = np.asarray(base["V"])[:, SLOTS].ravel(); sdV = np.std(Vp[np.isfinite(Vp)])
r, k = origin > 0, origin < 0
floor = np.sqrt(1 / r.sum() + 1 / k.sum())
t_end = min(np.sum(o["sec"]) for o in out.values())
shared = [j for j, n in enumerate(names) if "[" not in n]
spatial = [j for j, n in enumerate(names) if "[" in n]
S0 = out[ARMS[0]]["S"][0]
top = np.argsort(-np.abs((S0[r].mean(0) - S0[k].mean(0)) / sdS))[:5]   # largest at the start
print(f"\nmatched to {t_end / 60:.1f} min of sweep time; independent-draw noise floor ~{floor:.2f} sd")
print("difference (reference-origin minus beta=1-origin, slot sd), running mean over 5 sweeps")
cols = ["V"] + [names[j] for j in top]
summary = {}
for arm, o in out.items():
    t = np.cumsum(o["sec"])
    dV = (o["V"][:, r].mean(1) - o["V"][:, k].mean(1)) / sdV
    dS = (o["S"][:, r].mean(1) - o["S"][:, k].mean(1)) / sdS            # (n, n_summ)
    sm5 = lambda x: np.convolve(x, np.ones(5) / 5, mode="same")
    i_end = min(max(int(np.searchsorted(t, t_end, side="right")) - 1, 0), len(t) - 1)
    print(f"  {arm:4s} ({', '.join(cols)}); {i_end + 1} sweeps in the matched time")
    for frac in (0.0, 0.25, 0.5, 1.0):
        i = min(max(int(np.searchsorted(t, frac * t_end, side="right")) - 1, 0), len(t) - 1)
        print(f"        {frac:4.0%}: " + " ".join(f"{sm5(x)[i]:+.2f}" for x in [dV] + [dS[:, j] for j in top]))
    end = {j: sm5(dS[:, j])[i_end] for j in range(len(names))}
    worst = lambda js: max(((abs(end[j]), names[j]) for j in js if np.isfinite(end[j])), default=(np.nan, "-"))
    w_sh, w_sp, w_V = worst(shared), worst(spatial), abs(sm5(dV)[i_end])
    w_all = max([w_sh, w_sp, (w_V, "V")], key=lambda x: np.nan_to_num(x[0], nan=-1))
    summary[arm] = {"worst": w_all, "shared": w_sh, "spatial": w_sp, "V": w_V,
                    "s_per_sweep": float(np.median(o["sec"]))}
    print(f"        at the matched end, slowest start dependence: overall {w_all[0]:.2f} ({w_all[1]}); "
          f"shared {w_sh[0]:.2f} ({w_sh[1]}), field levels {w_sp[0]:.2f} ({w_sp[1]}), V {w_V:.2f}; "
          f"{np.median(o['sec']):.2f} s/sweep")
    if arm in ("A", "B"):
        info = [x for x in o["extra_info"] if x]
        moved = np.mean([x["moved"] for x in info]) / len(origin)
        by = {}
        for x in info:
            by.setdefault(x["entry"], []).append(x["moved"] / len(origin))
        print(f"        extra move: chains moved per sweep {moved:.2f}; by entry "
              + ", ".join(f"{n} {np.mean(v):.2f}" for n, v in by.items()))
print(f"\nreading: an arm helps if its slowest start dependence at the matched end is clearly below the "
      f"base's (differences below ~{np.sqrt(2) * floor:.2f} sd between arms are noise); the noise floor "
      f"for one difference is ~{floor:.2f} sd")
with open(OUT, "wb") as f:
    pickle.dump({"out": out, "origin": origin, "chain_slots": chain_slots, "slots": SLOTS,
                 "names": names, "summary": summary, "t_end": t_end}, f)
