# === U2 start pool at beta = 1 from independent starts (GPU, ~10 min multistart + 10-20 min; TNG) ===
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

REF = None              # path of saved multistart optima (e.g. the pt_reference_theta file); None:
                        # search the usual names below
RUN_MULTISTART = True   # compute them now (run_multistart_optimize from dispersed starts, ~10 min) and
                        # save as ref_{TAG}.pkl; used only when no optima file exists
N_STARTS, N_CHAINS, N_RELAX, BUDGET_MIN = 10, 16, 150, 25
with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pt = pickle.load(f)
if REF is None:
    found = [p for p in (f"ref_{TAG}.pkl", f"ref_{TAG}_native.pkl")
             + tuple(sorted(glob.glob(f"pt_reference_theta*{TAG}*"))) if os.path.exists(p)]
    REF = found[0] if found else None
if REF is None and RUN_MULTISTART:
    from spased.fitting.jax_sampling import run_multistart_optimize, make_map_starts
    model.set_parameters(pt["theta_ref"])
    t0 = time.time()
    # dispersed starts only: the current point is the pilot's reference, where start set 1 comes from
    starts = make_map_starts(model, n_starts=N_STARTS, include_current=False)
    ref = run_multistart_optimize(obs_list, model, sm, starts=starts,
                                  spatial_priors=spatial_priors, set_best=False)
    REF = f"ref_{TAG}.pkl"
    with open(REF, "wb") as f:
        # every start's own optimum (independent sources for the pool), plus the grouping summary
        pickle.dump({"results": [{k: r[k] for k in ("label", "theta_map", "log_posterior")}
                                 for r in ref["results"]],
                     "n_distinct": ref["n_distinct"],
                     "optima_lnp": [r["log_posterior"] for r in ref["distinct"]],
                     "include_current": False}, f)
    print(f"multistart: {(time.time() - t0) / 60:.1f} min, {len(ref['results'])} optima from dispersed "
          f"starts ({ref['n_distinct']} distinct); saved {REF}")
if REF is None:
    cand = sorted(set(glob.glob(f"*{TAG}*.pkl")) - {f"pt_pilot_{TAG}.pkl"})
    raise FileNotFoundError(
        f"no multistart optima for TAG={TAG!r} (looked for ref_{TAG}.pkl, ref_{TAG}_native.pkl). "
        f"Set REF to the file that holds them (a run_multistart_optimize result, or a dict with an "
        f"(n, ndim) array), or RUN_MULTISTART = True. .pkl files here with '{TAG}' in the name: {cand}")
if REF.endswith((".npy", ".npz")):
    ref = np.load(REF, allow_pickle=True)
    ref = dict(ref) if isinstance(ref, np.lib.npyio.NpzFile) else {"array": ref}
else:
    with open(REF, "rb") as f:
        ref = pickle.load(f)
    if not isinstance(ref, dict):
        ref = {"array": np.asarray(ref)}
model.set_parameters(pt["theta_ref"])


def find_optima(d, path=""):
    """Optima in a saved object: run_multistart_optimize entries ('results' preferred: every
    start's own optimum; else 'distinct'), or an (n, ndim) array; one level of nesting."""
    for key in ("results", "distinct"):
        if key in d and len(d[key]) and isinstance(d[key][0], dict) and "theta_map" in d[key][0]:
            labels = [r.get("label", "") for r in d[key]]
            return np.stack([np.asarray(r["theta_map"], float) for r in d[key]]), labels, path + key
    for k, v in d.items():
        if np.ndim(v) == 2 and np.shape(v)[1] == model.ndim:
            return np.asarray(v, float), [""] * len(v), path + str(k)
    for k, v in d.items():
        if isinstance(v, dict):
            out = find_optima(v, path + f"{k}/")
            if out is not None:
                return out
    return None


hit = find_optima(ref)
print(f"{REF}: keys {list(ref)}")
assert hit is not None, (f"no optima in {REF} (one theta of length ndim is the reference alone, not a "
                         "multistart); set RUN_MULTISTART = True with REF = None instead")
opt, labels, where = hit
assert opt.shape[1] == model.ndim, f"{REF}: optima of length {opt.shape[1]}, model ndim {model.ndim}"
# drop the current-point start and anything at the pilot's reference (start set 1 comes from there)
scale = np.asarray(model.layout.prior_scales(), float)
d_ref = np.sqrt(np.mean(((opt - np.asarray(pt["theta_ref"])) / scale) ** 2, axis=1))
indep = np.array([lab != "current" for lab in labels]) & (d_ref > 0.05)
print(f"optima from {where}: {len(opt)}; distance to the pilot's reference (RMS prior scales) "
      f"{np.round(d_ref, 3).tolist()}; kept {indep.sum()} independent ones")
opt = opt[indep]
assert len(opt), "no optimum independent of the pilot's reference: set RUN_MULTISTART = True, REF = None"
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
