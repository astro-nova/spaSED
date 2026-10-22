# === SMC1 (GPU, gated): the SMC screen, stage S0 (design and review: todo/smc_screen_design.md) ===
# Runs only when the plan authorizes it (after the next K3 checkpoint, if the hybrid stays start-dependent) and the
# GPU is free (one GPU job at a time). Uses P2's exploration ladder as the frozen pilot (step sizes, metrics,
# integration times, preconditioner bands): same target and preconditioners, model.theta = P2's reference. On the
# reworked code, run SYNC0 [POST] first: P2's pilot is only valid there if it PASSes.
# Needs the notebook setup (obs_list, model with its emulator, sm, spatial_priors) and WD = the P2 work directory.
# S0: one population, N = 128, fixed K = 20 full sweeps per step, CESS* 0.8, resampling at ESS < 0.5 N, to beta = 0.06
# (past the front), cap 1.5 GPU h. Region labels (P2's frozen leaves) are evaluation only.
# Pre-stated S0 -> S1 reading (design): reach beta = 0.06 within the cap; bookkeeping checks pass; mutation moves the
# weight-dominating families (movement and duplicate spread, not acceptance alone); projected S1 cost <= 6 GPU h per
# population. No standalone root-count gate. Bring the projection to the user before S1.

import os, pickle, time
import numpy as np
from spased.dev import jax_smc2 as smc
from spased.fitting.production import run_production_ladder
try:                                            # reading P2's frozen regions (labels only)
    from spased.fitting import pipeline as pl
except ImportError:
    from spased.dev import p2_pipeline_frozen as pl

WD = WD if "WD" in globals() else "../data/manda-agn/obj800993163492677125/pipeline_test"
S0 = dict(n_particles=128, k_sweeps=20, cess_target=0.8, ess_resample=0.5, beta_end=0.06, seed=20261022)
BUDGET_S0_H = 1.5
CKPT = os.path.join(WD, "smc_s0.pkl")


def load(name):
    with open(os.path.join(WD, name), "rb") as f:
        return pickle.load(f)


# %% [0] setup (CPU): pilot, preconditioners, reference point, lane runner, labels
pilot = load("explore.pkl")
PCS = load("preconditioners.pkl")
ST = load("pipeline_state.pkl")
assert "q = prior" in str(pilot.get("reference", "")), f"pilot reference {pilot.get('reference')!r}: not the full prior"
model.set_parameters(np.asarray(ST["init"]["theta_ref"], float))      # the pilot's centring reference


def run_lanes(start, n, deadline):
    tb = None if deadline is None else max(deadline - time.time(), 30.0)
    return run_production_ladder(obs_list, model, sm, spatial_priors, preconditioners=PCS, continue_from=start,
                                 num_sweeps=int(n), exchange=False, region=None, trace_every=1, keep_every=10 ** 9,
                                 keep_ladder_every=None, independence=False, time_budget=tb, batch_size=16,
                                 verbose=0)


P = ST["partition"].get("p2b", {}).get("original") or ST["partition"]
LEAVES = list(P["leaves"])


def labeler(S, V):
    lab = np.full(len(V), -1)
    for l in LEAVES:
        lab[pl._inside(P["regions"][l], np.asarray(S, float), np.asarray(V, float))] = l
    return lab


mutate = smc.lane_mutator(pilot, run_lanes)
init = smc.exact_prior_init(model, spatial_priors, smc.lane_evaluator(pilot, run_lanes))
print(f"pilot: {len(pilot['betas'])} slots, bands {np.round(pilot['band_betas'], 4).tolist()}, independence "
      f"eligible for beta <= {mutate.beta_independence:.3g}; S0 settings {S0}")

# %% [1] S0 (GPU; rerun to continue until it reports done or a stop)
st = smc.smc_run(init, mutate, labeler=labeler, summary_scale=np.asarray(pilot["state"]["sd_ref"], float),
                 checkpoint_path=CKPT, time_budget=3600 * BUDGET_S0_H, verbose=1, **S0)
print(f"S0 status: {st['status']}; beta {st['beta']:.4g}; steps {st['step']}; log Z {st['log_Z']:.3f}; "
      f"GPU seconds {st['seconds']:.0f}")
model.set_parameters(np.asarray(ST["init"]["theta_ref"], float))

# %% [2] S0 report and the S1 projection (CPU)
st = smc.load_smc_checkpoint(CKPT)
R = st["records"]
names = list(pilot["summary_names"])
print("step  beta        dbeta      CESS  ESS before  resampled  families  largest  acc   leapfrog  indep.acc  "
      "slowest summaries at sweep 20 (corr)  labels: mass / count")
for r in R:
    dg = r.get("diag") or {}
    mv = r.get("movement") or {}
    slow = ""
    if 20 in mv:
        c = mv[20]["corr"]
        o = np.argsort(-np.nan_to_num(c, nan=-1))[:3]
        slow = ", ".join(f"{names[j]} {c[j]:.2f}" for j in o)
    lab = r.get("labels") or {}
    print(f"{r['step']:4d}  {r['beta_new']:.4e}  {r['delta']:.3e}  {r['cess']:.2f}  {r['ess_before']:9.1f}  "
          f"{str(r['resampled']):9s}  {r['n_roots']:8d}  {r['largest_family']:.2f}  {dg.get('acceptance', np.nan):.2f}  "
          f"{dg.get('n_leapfrog', np.nan):8.1f}  {dg.get('independence_acceptance', np.nan):9.2f}  {slow:36s}  "
          + " ".join(f"{l}:{v['mass']:.2f}/{v['count']}" for l, v in sorted(lab.items())))
sec_step = np.median([r["seconds"] for r in R]) if R else np.nan
sec_ps = sec_step / (S0["n_particles"] * S0["k_sweeps"]) if R else np.nan
# remaining path 0.06 -> 1 from the pilot's V spread per slot (as SMC0), at CESS* 0.8
Vp = np.asarray(pilot["V"], float)
b = np.asarray(pilot["betas"], float)
sig = Vp.std(0)
m_rest = sum((b[k + 1] - b[k]) * 0.5 * (sig[k] + sig[k + 1]) / np.sqrt(-np.log(0.8))
             for k in range(1, len(b) - 1) if b[k] >= S0["beta_end"])
steps_full = len(R) + m_rest
h_s1 = steps_full * S0["k_sweeps"] * 256 * sec_ps / 3600
print(f"\nmeasured: {sec_step:.1f} s per step at N = {S0['n_particles']}, K = {S0['k_sweeps']} "
      f"({sec_ps * 1e3:.2f} ms per particle-sweep); S0 used {st['seconds'] / 3600:.2f} GPU h for {len(R)} steps")
print(f"projected S1 per population (N = 256 to beta = 1): ~{steps_full:.0f} steps ({len(R)} measured + "
      f"{m_rest:.0f} from the pilot's V spread, Gaussian approximation) -> ~{h_s1:.1f} GPU h (rule: <= 6)")
print("reading (pre-stated): " + ("S0 -> S1 go on cost; check movement / duplicate spread above, then ask the user"
                                  if st["status"] == "done" and h_s1 <= 6 else
                                  "no go as configured (stop / unfinished / projection over the cap)"))
