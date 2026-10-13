# === U2 start pool at beta = 1 from independent starts (GPU, ~10-20 min; TNG galaxy) ===
# Why: at beta = 1 the pilot has no second start set. Without tours every beta = 1 state descends
# from the pilot's cold start (the reference optimum), and the plan's "reference-origin" states sit
# at beta 0.007-0.03, ~90 window spacings away. Codex (review2 2.1) asks for independently
# initialized starts per window. This cell relaxes the multistart optima unrestrained at beta = 1
# (the pilot's own beta = 1 step size, metric and leapfrog count, no swaps) and saves the end states
# as u_{TAG}_pool0.npy, which the scan cell's "plan" stage then uses as start set 0
# ("independent-origin"); start set 1 stays the pilot's beta = 1 states.
# Reported: V and the scan's CV per chain against the pilot's beta = 1 distribution, early vs late.
# Unsettled chains are not a failure of anything: they say the pool needs more sweeps (or the
# adapt stage's settling must absorb it).
import os, glob, time, pickle, numpy as np
import spased.fitting.jax_pt as jpt

REF = None              # path of saved multistart optima; None: search the usual names below
RUN_MULTISTART = False  # True: compute them now (run_multistart_optimize, the documented step 1) and
                        # save as ref_{TAG}.pkl; GPU time unknown on this image -> ask before a long run
N_STARTS, N_CHAINS, N_RELAX, BUDGET_MIN = 10, 16, 150, 25
with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pt = pickle.load(f)
if REF is None:
    found = [p for p in (f"ref_{TAG}.pkl", f"ref_{TAG}_native.pkl") if os.path.exists(p)]
    REF = found[0] if found else None
if REF is None and RUN_MULTISTART:
    from spased.fitting.jax_sampling import run_multistart_optimize
    model.set_parameters(pt["theta_ref"])
    t0 = time.time()
    ref = run_multistart_optimize(obs_list, model, sm, spatial_priors=spatial_priors,
                                  n_starts=N_STARTS, set_best=False)
    REF = f"ref_{TAG}.pkl"
    with open(REF, "wb") as f:
        pickle.dump({"distinct": [{k: r[k] for k in ("theta_map", "log_posterior")}
                                  for r in ref["distinct"]],
                     "n_distinct": ref["n_distinct"],
                     "optima_lnp": [r["log_posterior"] for r in ref["distinct"]]}, f)
    print(f"multistart: {(time.time() - t0) / 60:.1f} min, {ref['n_distinct']} distinct optima; saved {REF}")
if REF is None:
    cand = sorted(set(glob.glob(f"*{TAG}*.pkl")) - {f"pt_pilot_{TAG}.pkl"})
    raise FileNotFoundError(
        f"no multistart optima for TAG={TAG!r} (looked for ref_{TAG}.pkl, ref_{TAG}_native.pkl). "
        f"Set REF to the file that holds them (a run_multistart_optimize result, or a dict with an "
        f"(n, ndim) array), or RUN_MULTISTART = True. .pkl files here with '{TAG}' in the name: {cand}")
with open(REF, "rb") as f:
    ref = pickle.load(f)
model.set_parameters(pt["theta_ref"])
# optima: a run_multistart_optimize result ("distinct" entries with theta_map) or a saved array
if "distinct" in ref:
    opt = np.stack([np.asarray(r["theta_map"], float) for r in ref["distinct"]])
elif "results" in ref:
    opt = np.stack([np.asarray(r["theta_map"], float) for r in ref["results"]])
else:
    cand = [k for k, v in ref.items() if np.ndim(v) == 2 and np.shape(v)[1] == model.ndim]
    assert cand, f"no optima in {REF}; keys: {list(ref)}"
    opt = np.asarray(ref[cand[0]], float)
    print(f"optima from {REF}['{cand[0]}']")
print(f"{len(opt)} optima; {N_CHAINS} chains cycle through them")
N = int(pt["n_replicas"])
theta = opt[np.arange(N_CHAINS) % len(opt)]
start = jpt.fixed_temperature_start(pt, np.full(N_CHAINS, N - 1), theta, phase="production")
s_ = pt["settings"]
kw = {k: s_[k] for k in ("local_kernel", "metric", "metric_rank", "hmc_length_scale",
                         "hmc_length_quantile", "hmc_jitter", "n_local", "max_tree_depth",
                         "target_acceptance", "batch_size") if k in s_}
res = jpt.run_replica_exchange(obs_list, model, sm, spatial_priors, continue_from=start,
                               exchange=False, independence=False, num_sweeps=N_RELAX,
                               trace_every=1, keep_every=10, keep_ladder_every=10,
                               time_budget=60 * BUDGET_MIN, **kw)

P = None
if os.path.exists(f"u_{TAG}_plan.pkl"):
    with open(f"u_{TAG}_plan.pkl", "rb") as f:
        P = pickle.load(f)
names = list(pt["summary_names"])
j = P["cv"] if P else int(np.argmax([n == "tau[outer]" for n in names]))
V = np.asarray(res["V"], float)[:, 1:]
S = np.asarray(res["summaries"], float)[:, 1:, j]
Vp = np.asarray(pt["V"], float)[int(0.2 * len(pt["V"])):, -1]
Sp = np.asarray(pt["top_summaries"], float)[int(0.2 * len(pt["top_summaries"])):, j]
n = len(V)
q = max(n // 5, 1)
zV = lambda x: (x - Vp.mean()) / Vp.std()
zS = lambda x: (x - Sp.mean()) / Sp.std()
print(f"\n{n} sweeps at beta = 1, {np.median(res['seconds']):.2f} s/sweep; against the pilot's beta = 1 "
      f"(V {Vp.mean():.1f} +- {Vp.std():.1f}, {names[j]} {Sp.mean():.4g} +- {Sp.std():.4g}):")
print("   chain  optimum  z(V) first/last fifth   z(CV) first/last fifth")
for c in range(N_CHAINS):
    print(f"   {c:5d} {c % len(opt):8d}   {zV(V[:q, c].mean()):+7.2f} / {zV(V[-q:, c].mean()):+7.2f}"
          f"        {zS(S[:q, c].mean()):+7.2f} / {zS(S[-q:, c].mean()):+7.2f}")
settled = np.abs(zV(V[-q:].mean(0))) < 2
print(f"chains within 2 sd of the pilot's beta = 1 V in the last fifth: {settled.sum()} / {N_CHAINS}")
pool = np.asarray(res["state"]["theta"])[1:]
np.save(f"u_{TAG}_pool0.npy", pool)
with open(f"u_{TAG}_pool_run.pkl", "wb") as f:
    pickle.dump(res, f)
print(f"saved u_{TAG}_pool0.npy ({len(pool)} states) and u_{TAG}_pool_run.pkl; rerun the scan cell's "
      "'plan' stage to use them (delete the .npy to go back to the pilot-only pools)")
