# NRPT with the shared physical kernel on a scene (design todo/nrpt_shared_kernel.md, D1-D5 by the user 2026-11-19;
# driver spased.dev.nrpt_physical; CPU tests tests/dev/test_nrpt_physical.py). Its own tuning only: nothing from the
# production replica exchange (no pt_pilot_*.pkl ladders or steps) and nothing from the SMC runs.
# Needs: the notebook setup + stages 1-3 (`initial`, `config`, WORKDIR) and scene_target_cell.py [S0] (`target`; formerly smc_standalone_toy_cell.py [S0],
# any VARIANT; despite the file name it builds the notebook's image). GPU. One GPU job at a time.
# Read against (criteria, nrpt_shared_kernel.md): SMC-S affine_scalable on TNG (beta 1.4e-3 in 1.3 h, P 40-80 from beta
# ~1e-3; history 2026-11-18/19), the untempered control (did not equilibrate in 3 h from stage 3's start), the old TNG
# NRPT pilot (Lambda 50.7, 0 round trips). Round trips: system rate <~ 1 / (2 + 4 Lambda) per sweep near N ~ 2 Lambda.
import os
import numpy as np
from spased.dev import nrpt_physical as nr

# %% [N0] settings (cost / memory settings marked; the method's numbers are the design's)
N_PATH = os.path.join(WORKDIR, "nrpt_physical.pkl")      # a clean run: delete the patch-2 run's file first (settings differ)
N_PATCH = None              # from the probe (scalable_metric_tng_probe_cell, 2026-11-20): kappa_ritz and GB per patch
assert N_PATCH is not None, "set N_PATCH from the patch probe (M1 at 2 / 3 / 4: ~0.30 / 0.06 / 0.02 GB per metric)"
NS = nr.NRPTSettings(
    n_rounds=10,            # Pigeons.jl default (to confirm); warmup 2 + 4 + ... + 1024 = 2046 sweeps
    n_chains_initial=10,    # Pigeons.jl default; the ladder adapts to N = ceil(2 Lambda) + 1 from round 1 (D3)
    n_production=None,      # None: 2^n_rounds = 1024 frozen sweeps
    max_collisions=7,       # D4 proposal (to confirm): ~one gradient of reflections per drift on TNG
    kind="m1", patch=N_PATCH,
    batch_size=16,          # rungs per kernel call (resident slots are gathered per call: memory B x one metric)
    resident=True,          # all metric slots on the device, batches sorted by L (refused with a message if they
                            # do not fit: then a coarser patch, metric_bands, or resident=False)
    metric_bands=None,      # None: one metric per rung (D1); K: at most K slots (bands of adjacent rungs)
    rungs_per_band=None,    # or: every n adjacent rungs share one metric (user 2026-11-20); at most one of the two
    record_warmup=True,     # per-sweep V / replica indices / summaries / lineage origins in warmup (version 23c)
    snapshot_every=None,    # all-rung state snapshots every n production sweeps (storage; plan: 128 on the AGN run)
    seed=int(config.basic.seed))
init_theta = np.asarray(initial.starts[-1], np.float32)          # stage 3's reference: the cold rungs' start
print(f"[N0] settings {NS.to_dict()}; ndim {target['ndim']}")
print("[N0] memory: N ~ 100 metric slots on TNG if Lambda ~ 50 (resident: N x the probe's GB per metric must fit "
      "the device's free memory; the driver checks and refuses otherwise)")

# %% [N1] run (GPU; resumable; N1_CAP_H the wall cap of this call; the round lines report N, Lambda, build and
# transfer time: bring round 1-3's lines before a long call)
N1_CAP_H = None
assert N1_CAP_H is not None, "set N1_CAP_H (hours for this call)"
stn = nr.run_nrpt(target, NS, init_theta=init_theta, checkpoint_path=N_PATH, time_budget=3600 * N1_CAP_H)
print(f"[N1] status {stn['status']}; phase {stn['phase']}, round {stn['round']}, sweep {stn['sweep']}; N "
      f"{len(stn['betas'])}; work {stn['seconds'] / 3600:.2f} h (metric transfers {stn['transfer_seconds'] / 3600:.2f} h)")
for r_ in stn["rounds"]:
    print(f"  round {r_['round']:2d}: N {r_['N']:4d} -> {r_['N_next']:4d}, Lambda {r_['Lambda']:7.2f}, local acceptance "
          f"{np.nanmean(r_['local_acceptance']):.2f}, {r_['seconds'] / 60:.1f} min (builds {r_['build_seconds'] / 60:.1f}, "
          f"transfers {r_['transfer_seconds'] / 60:.1f}), fallbacks {r_['metric_fallbacks']}")

# %% [N2] reading (CPU): rounds, production (round trips, pair rejection, cold-rung tau and ESS per total hour)
rep_n = nr.nrpt_report(nr.load_checkpoint(N_PATH), target)

# %% [N2b] warmup reading (CPU): the last finished round per rung (where Lambda sits along beta; whether the step
# distributions are small: local acceptance near 1 with short mean eps x L means the rungs barely move)
st_ = nr.load_checkpoint(N_PATH)
r_ = [q for q in st_["rounds"] if not q.get("pilot_only")][-1]   # from 2026-11-23b the last round is a pilot half only
b_, rej_ = np.asarray(r_["betas"]), np.asarray(r_["rejection"])
cum_ = np.concatenate([[0.0], np.cumsum(rej_)])
print(f"round {r_['round']}: N {r_['N']}, Lambda {r_['Lambda']:.2f}; rejection min / median / max "
      f"{rej_.min():.2f} / {np.median(rej_):.2f} / {rej_.max():.2f}")
for f in (0.25, 0.5, 0.75):
    k_ = int(np.searchsorted(cum_, f * cum_[-1]))
    print(f"  {f:.0%} of Lambda by beta {b_[min(k_, len(b_) - 1)]:.3g}")
# E[eps L] (recorded from VERSION 2026-11-23a; older checkpoints only have E[eps] E[L], marked "*": not the mean
# integration time under the joint distribution, review 2026-11-23)
if r_.get("mean_T") is not None:
    T_ = np.array([np.nan if v is None else v for v in r_["mean_T"]], float)
    t_lab_ = "E[eps L]"
else:
    T_ = np.array([np.nan if r_["mean_eps"][k] is None else r_["mean_eps"][k] * r_["mean_L"][k]
                   for k in range(r_["N"])])
    t_lab_ = "E[e]E[L]*"
mv_ = r_.get("movement")
print(f"{'rung':>4s} {'beta':>9s} {'rej':>5s} {'acc':>5s} {'ediv':>6s} {'cap':>6s} {'mean eps':>9s} {'mean L':>7s} "
      f"{t_lab_:>9s} {'E jump2':>8s}")
for k in list(range(1, r_["N"], max(1, r_["N"] // 20))) + [r_["N"] - 1]:
    e_, l_ = r_["mean_eps"][k], r_["mean_L"][k]
    ed_ = np.nan if r_["energy_div"] is None else r_["energy_div"][k]
    cp_ = np.nan if r_["cap"] is None else r_["cap"][k]
    print(f"{k:4d} {b_[k]:9.3g} {rej_[k - 1]:5.2f} {r_['local_acceptance'][k]:5.2f} {ed_:6.3f} {cp_:6.3f} "
          f"{np.nan if e_ is None else e_:9.4f} {np.nan if l_ is None else l_:7.1f} {T_[k]:9.3f} "
          f"{np.nan if mv_ is None else mv_[k]:8.3f}")
# every rung, not every 4th: the most-rejecting pairs and the shortest trajectories of the round, with the next
# round's pilot range (eps_max of the rung nearest in beta)
n_att_ = max(1, 2 ** r_["round"] // 4)          # tuned half 2^r / 2 sweeps; DEO: each pair on every other one
print(f"pairs with the largest rejection (binomial SE at {n_att_} attempts ~ {np.sqrt(0.25 / n_att_):.2f}, "
      "larger when swaps are autocorrelated):")
for k in np.argsort(-rej_)[:6]:
    print(f"  pair {k:3d}-{k + 1:3d}  beta {b_[k]:.3g}-{b_[k + 1]:.3g}  rejection {rej_[k]:.2f}")
print("rungs with the shortest eps x L (median {:.2f}):".format(np.nanmedian(T_[1:])))
nb_ = np.asarray(st_["betas"])
for k in np.argsort(np.where(np.isfinite(T_), T_, np.inf)[1:])[:6] + 1:
    m_ = int(np.argmin(np.abs(np.log(nb_[1:]) - np.log(b_[k])))) + 1
    print(f"  rung {k:3d}  beta {b_[k]:.3g}  eps x L {T_[k]:.3f}  mean eps {r_['mean_eps'][k]:.4f}  acc "
          f"{r_['local_acceptance'][k]:.2f}; next round's eps_max there {st_['eps_max'][m_]:.4f}")

# %% [N2d] freeze check (CPU, after production; runs BEFORE VERSION 2026-11-23a only, which kept each rung's (eps, L)
# distribution from the last round but ran it with metrics REBUILT at that round's end; from 2026-11-23a production
# keeps the last round's ladder, metrics and steps, and this comparison is like for like). Per rung: the last
# round's tuned-half acceptance at the nearest beta (its steps, previous metric) vs production's (new metric).
# Diagnostic, not causal (review 2026-11-23): the betas and state histories differ as well as the metric.
st_ = nr.load_checkpoint(N_PATH)
rl_ = st_["rounds"][-1]
acc_p_ = np.mean(np.stack(st_["prod"]["acc"]), axis=0)
bp_ = np.asarray(st_["betas"])
rows_ = []
for k in range(1, len(bp_)):
    m = int(np.argmin(np.abs(np.log(np.asarray(rl_["betas"])[1:]) - np.log(bp_[k])))) + 1
    rows_.append((acc_p_[k] - rl_["local_acceptance"][m], k, m))
d_ = np.array([r[0] for r in rows_])
print(f"production minus round {rl_['round']} acceptance over {len(d_)} rungs: median {np.median(d_):+.2f}, "
      f"min {d_.min():+.2f}, max {d_.max():+.2f}")
print("largest drops (production rung, beta, round-10 rung, acceptance round -> production):")
for dd, k, m in sorted(rows_)[:10]:
    print(f"  rung {k:3d} beta {bp_[k]:.3g} <- rung {m:3d}: {rl_['local_acceptance'][m]:.2f} -> {acc_p_[k]:.2f}")

# %% [N3] TOY ONLY: the cold rung against the truth and the SMC-S reference (criteria: posterior equal to the toy
# references; truth |z|). Summaries (galaxy-wide means and regional means) per production sweep of the cold rung
# vs the final population of SMC-S affine_scalable_shear (passed the toy 2026-11-18). Needs the toy cell's _NAME,
# WORKDIR and the toy notebook's TRUTH_SHARED.
from spased.dev import smc_mutation as sm
stn = nr.load_checkpoint(N_PATH)
S_nr = np.stack(stn["prod"]["S"])[:, -1, :].astype(np.float64)            # (sweeps, n_summ), cold rung
pop_ref = sm.final_population(sm.load_checkpoint(os.path.join(WORKDIR, _NAME["affine_scalable_shear"] + ".pkl")))
S_ref = nr._summaries(target, np.asarray(pop_ref["theta"], np.float64))
names_n = nr.summary_names(target)
q_nr = np.percentile(S_nr, [16, 50, 84], axis=0)
q_ref = np.percentile(S_ref, [16, 50, 84], axis=0)
print(f"{'summary':22s} {'NRPT median [16, 84]':>28s} {'SMC-S median [16, 84]':>28s} {'d / half-width':>14s} {'truth z':>8s}")
for i, nm in enumerate(names_n):
    hw = 0.5 * (q_ref[2, i] - q_ref[0, i])
    tru = next((v for k, v in TRUTH_SHARED.items() if nm in (k, f"mean {k}")), None)
    hw_n = 0.5 * (q_nr[2, i] - q_nr[0, i])
    z = "" if tru is None else f"{(tru - q_nr[1, i]) / hw_n:+8.2f}"
    print(f"{nm:22s} {q_nr[1, i]:9.3f} [{q_nr[0, i]:7.3f}, {q_nr[2, i]:7.3f}] {q_ref[1, i]:9.3f} [{q_ref[0, i]:7.3f}, "
          f"{q_ref[2, i]:7.3f}] {(q_nr[1, i] - q_ref[1, i]) / hw:+14.2f} {z}")
print(f"interval width ratio NRPT / SMC-S: {np.round((q_nr[2] - q_nr[0]) / (q_ref[2] - q_ref[0]), 2).tolist()}")
