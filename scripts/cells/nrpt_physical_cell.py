# NRPT with the shared physical kernel on a scene (design todo/nrpt_shared_kernel.md, D1-D5 by the user 2026-11-19;
# driver spased.dev.nrpt_physical; CPU tests tests/dev/test_nrpt_physical.py). Its own tuning only: nothing from the
# production replica exchange (no pt_pilot_*.pkl ladders or steps) and nothing from the SMC runs.
# Needs: the notebook setup + stages 1-3 (`initial`, `config`, WORKDIR) and scene_target_cell.py [S0] (`target`; formerly scripts/archive/cells/smc_standalone_toy_cell.py [S0],
# any VARIANT; despite the file name it builds the notebook's image). GPU. One GPU job at a time.
# Read against (criteria, nrpt_shared_kernel.md): SMC-S affine_scalable on TNG (beta 1.4e-3 in 1.3 h, P 40-80 from beta
# ~1e-3; history 2026-11-18/19), the untempered control (did not equilibrate in 3 h from stage 3's start), the old TNG
# NRPT pilot (Lambda 50.7, 0 round trips). Round trips: system rate <~ 1 / (2 + 4 Lambda) per sweep near N ~ 2 Lambda.
import os
import numpy as np
from spased.dev import nrpt_physical as nr

# %% [N0] settings (cost / memory settings marked; the method's numbers are the design's)
N_PATH = os.path.join(WORKDIR, "nrpt_physical.pkl")      # a clean run: delete the patch-2 run's file first (settings differ)
N_PATCH = None              # from the probe (scripts/archive/cells/scalable_metric_tng_probe_cell, 2026-11-20): kappa_ritz and GB per patch
assert N_PATCH is not None, "set N_PATCH from the patch probe (M1 at 2 / 3 / 4: ~0.30 / 0.06 / 0.02 GB per metric)"
NS = nr.NRPTSettings(
    n_rounds=10,            # Pigeons.jl default (to confirm); warmup 2 + 4 + ... + 1024 = 2046 sweeps
    n_chains_initial=10,    # Pigeons.jl default; the ladder adapts to N = ceil(2 Lambda) + 1 from round 1 (D3)
    n_production=None,      # None: 2^n_rounds = 1024 frozen sweeps; raise it and rerun the cell on the same
                            # N_PATH to extend a finished run (exact continuation of the frozen chain)
    max_collisions=7,       # D4 proposal (to confirm): ~one gradient of reflections per drift on TNG
    kind="m1", patch=N_PATCH,
    batch_size=16,          # rungs per kernel call (resident slots are gathered per call: memory B x one metric)
    resident=True,          # all metric slots on the device, batches sorted by L (refused with a message if they
                            # do not fit: then a coarser patch, metric_bands, or resident=False)
    metric_bands=None,      # None: one metric per rung (D1); K: at most K slots (bands of adjacent rungs)
    rungs_per_band=None,    # or: every n adjacent rungs share one metric (user 2026-11-20); at most one of the two
    record_warmup=True,     # per-sweep V / replica indices / summaries / lineage origins in warmup (version 23c)
    snapshot_every=None,    # all-rung state snapshots every n production sweeps (storage; plan: 128 on the AGN run)
    step_limit="none",      # 2026-11-25a (user): diverging transitions are rejected; "pilot_divergence" = the old
                            # rescaling (L unbounded: 104 s per sweep on the AGN host's front rungs)
    fill=True,              # 2026-11-25a (user): lockstep filling, floor(L_cap / L) transitions per rung and sweep
    seed=int(config.seed if hasattr(config, "seed") else config.basic.seed))   # FitConfig or the six-stage config
init_theta = np.asarray(initial.starts[-1], np.float32)          # stage 3's reference: the cold rungs' start
print(f"[N0] settings {NS.to_dict()}; ndim {target['ndim']}")
print("[N0] memory: N ~ 100 metric slots on TNG if Lambda ~ 50 (resident: N x the probe's GB per metric must fit "
      "the device's free memory; the driver checks and refuses otherwise)")

# %% [N0s] (instead of [N0], 2026-11-23; plan step 3) a SECOND START for the start-dependence test: the same method
# settings as a finished run (FIRST_PATH), started from the coldest final state of its hot lineage across its front
# (on TNG: young / dusty). A start-dependence diagnostic under the benchmark rule, not a method input. Run [N1] after
# this cell, NOT [N0] (its init_theta line would overwrite the start).
FIRST_PATH = os.path.join(WORKDIR, "nrpt_physical.pkl")
st1 = nr.load_checkpoint(FIRST_PATH)
rep1, swap1 = np.stack(st1["prod"]["rep"]), np.stack(st1["prod"]["swap"])
sp1 = nr.ladder_split(rep1, swap1, n_null=4)                      # ~1 min CPU
a1, b1 = sp1["bands"][0]["a"], sp1["bands"][0]["b"]
lin1, _ = nr.lineage_sides(rep1, a1, b1)
k_hot = max(k for k in range(1, len(st1["betas"])) if lin1[-1, k] == -1)   # coldest hot-lineage final state
init_theta = np.asarray(st1["theta"][k_hot], np.float32)
import dataclasses as _dc
_fields = {f.name for f in _dc.fields(nr.NRPTSettings)}
_s1 = {k: v for k, v in st1["settings"].items() if k in _fields}
_s1.update(snapshot_every=128, record_warmup=True)
NS = nr.NRPTSettings(**_s1)
N_PATH = os.path.join(WORKDIR, "nrpt_physical_start2.pkl")       # a new file: the first run stays untouched
print(f"[N0s] front rungs {a1}-{b1} (beta {st1['betas'][a1]:.3g}-{st1['betas'][b1]:.3g}, p_rel "
      f"{sp1['bands'][0]['p_rel']:.2g}); start = final state of rung {k_hot} (beta {st1['betas'][k_hot]:.3g}), "
      f"hot lineage; N_PATH {N_PATH} (exists: {os.path.exists(N_PATH)})")
print(f"[N0s] settings {NS.to_dict()}")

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
for k in sorted(set(range(1, r_["N"], max(1, r_["N"] // 20))) | {r_["N"] - 1}):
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

# %% [N2s] second-start reading (CPU; after [N0s] + [N1] on TNG; plan step 3). The run's question: is beta = 1 old /
# clear again from a young / dusty start? TAGE_CUT is [O3]'s gap boundary on run 1 (a benchmark label: evaluation
# only, no method input). (1) cold rung of both runs; (2) per rung: beta, origin shares, young fraction, mean tage /
# dust2, acceptance by production half (a drop in the second half = the state changed under the frozen kernel);
# (3) warmup: when the start's copies at cold beta left young / dusty (record_warmup).
TAGE_CUT = 3.69
st1_ = nr.load_checkpoint(os.path.join(WORKDIR, "nrpt_physical.pkl"))
st2_ = nr.load_checkpoint(os.path.join(WORKDIR, "nrpt_physical_start2.pkl"))
nm_ = nr.summary_names(target)
it_, id_ = nm_.index("mean tage"), nm_.index("mean dust2")
S1_, S2_ = np.stack(st1_["prod"]["S"]), np.stack(st2_["prod"]["S"])       # (sweeps, N, n_summ)
b2_ = np.asarray(st2_["betas"])
q1_, q2_ = (np.percentile(S_[:, -1], [16, 50, 84], axis=0) for S_ in (S1_, S2_))
print("(1) cold rung: run 1 (stage-3 start) | run 2 (young / dusty start): median [16, 84]; d = shift / run-1 half-width")
for i, n in enumerate(nm_):
    hw_ = 0.5 * (q1_[2, i] - q1_[0, i])
    print(f"  {n:18s} {q1_[1, i]:8.3f} [{q1_[0, i]:8.3f}, {q1_[2, i]:8.3f}] | {q2_[1, i]:8.3f} [{q2_[0, i]:8.3f}, "
          f"{q2_[2, i]:8.3f}]  d {(q2_[1, i] - q1_[1, i]) / hw_:+6.2f}")
print(f"  young fraction at beta = 1: run 1 {np.mean(S1_[:, -1, it_] < TAGE_CUT):.3f}, run 2 "
      f"{np.mean(S2_[:, -1, it_] < TAGE_CUT):.3f}")
O_ = nr.origin_profile(st2_)
A_ = np.stack(st2_["prod"]["acc"]).astype(float)
V_ = np.stack(st2_["prod"]["V"]).astype(np.float64)
h_ = len(A_) // 2
print("(2) run 2 per rung: origin shares (start / initial draws / rung-0 draws), young fraction, mean tage and dust2 "
      "median [5, 95], acceptance 1st / 2nd half, V median 1st / 2nd half")
for k in sorted(set(range(0, len(b2_), 4)) | set(range(54, 66)) | {len(b2_) - 1}):
    t5, t50, t95 = np.percentile(S2_[:, k, it_], [5, 50, 95])
    d5, d50, d95 = np.percentile(S2_[:, k, id_], [5, 50, 95])
    print(f"  {k:3d} beta {b2_[k]:9.3g}  origin {O_[k, 0]:.2f}/{O_[k, 1]:.2f}/{O_[k, 2]:.2f}  young "
          f"{np.mean(S2_[:, k, it_] < TAGE_CUT):.2f}  tage {t50:5.2f} [{t5:5.2f}, {t95:5.2f}]  dust2 {d50:5.2f} "
          f"[{d5:5.2f}, {d95:5.2f}]  acc {A_[:h_, k].mean():.2f}/{A_[h_:, k].mean():.2f}  V "
          f"{np.median(V_[:h_, k]):10.1f}/{np.median(V_[h_:, k]):10.1f}")
print("(3) warmup, per round: rungs held by start copies, young fraction among them, and the coldest young rung "
      "(last sweep of the round)")
for w_ in st2_.get("warm", []):
    if not w_["S"]:
        continue
    o_, s_, bw_ = np.asarray(w_["origin"][-1]), np.asarray(w_["S"][-1]), np.asarray(w_["betas"])
    held_ = np.where(o_ == 0)[0]
    yng_ = np.where(s_[:, it_] < TAGE_CUT)[0]
    cold_y = f"rung {yng_.max()} (beta {bw_[yng_.max()]:.3g})" if len(yng_) else "none"
    yf_ = np.mean(s_[held_, it_] < TAGE_CUT) if len(held_) else np.nan
    print(f"  round {w_['round']:2d}: N {len(bw_):3d}, start copies {len(held_):3d} rungs, young among them {yf_:.2f}; "
          f"coldest young {cold_y}; beta = 1 tage {s_[-1, it_]:.2f}")

# %% [N2s-any] second-start reading WITHOUT a benchmark label (CPU; after [N0s] + [N1]; any image, e.g. the AGN
# host, which has no gap cut like TNG's TAGE_CUT). Is beta = 1 the same state from both starts? (1) cold rung of both
# runs: V and every summary, median [16, 84], d = median shift / run-1 half-width, each run's ESS (batch means, every
# production sweep) and the shift's rough Monte Carlo sd in the same units (1.25 sqrt(1/ESS1 + 1/ESS2): the median's
# Gaussian inefficiency, half-width ~ sd); |d| well beyond it = a different state, within it = not distinguished at
# these ESS. (2) per rung of run 2 and run 1's nearest beta: origin shares (start / initial draws / rung-0 draws),
# median tage (if a summary) and median V (the untempered log-likelihood; nearest beta, so roughly comparable).
st1_ = nr.load_checkpoint(os.path.join(WORKDIR, "nrpt_physical.pkl"))
st2_ = nr.load_checkpoint(os.path.join(WORKDIR, "nrpt_physical_start2.pkl"))
nm_ = nr.summary_names(target)
S1_, S2_ = (np.stack(s_["prod"]["S"]).astype(np.float64) for s_ in (st1_, st2_))     # (sweeps, N, n_summ)
V1_, V2_ = (np.stack(s_["prod"]["V"]).astype(np.float64) for s_ in (st1_, st2_))
b1_, b2_ = np.asarray(st1_["betas"]), np.asarray(st2_["betas"])
print(f"production sweeps: run 1 {len(S1_)} (N {len(b1_)}), run 2 {len(S2_)} (N {len(b2_)})")


def _ess_(x):
    t = nr.tau_batch_means(x)
    return len(x) / (2.0 * t) if np.isfinite(t) and t > 0 else np.nan


print("(1) beta = 1: run 1 | run 2, median [16, 84]; d = shift / run-1 half-width; ESS run 1 / run 2; MC sd of d")
for n, x1, x2 in [("V", V1_[:, -1], V2_[:, -1])] + [(n, S1_[:, -1, i], S2_[:, -1, i]) for i, n in enumerate(nm_)]:
    q1, q2 = np.percentile(x1, [16, 50, 84]), np.percentile(x2, [16, 50, 84])
    hw, e1, e2 = 0.5 * (q1[2] - q1[0]), _ess_(x1), _ess_(x2)
    d = (q2[1] - q1[1]) / hw if hw > 0 else np.nan
    print(f"  {n:20s} {q1[1]:10.3f} [{q1[0]:10.3f}, {q1[2]:10.3f}] | {q2[1]:10.3f} [{q2[0]:10.3f}, {q2[2]:10.3f}]  "
          f"d {d:+7.2f}  ESS {e1:6.1f} / {e2:6.1f}  MC sd {1.25 * np.sqrt(1 / e1 + 1 / e2):5.2f}")
O1_, O2_ = nr.origin_profile(st1_), nr.origin_profile(st2_)
it_ = nm_.index("mean tage") if "mean tage" in nm_ else None
print("(2) per rung: run 2 | run 1 at the nearest beta: origin shares start / initial / rung-0, median tage, median V")
for k in sorted(set(range(1, len(b2_), 2)) | {len(b2_) - 1}):
    m = int(np.argmin(np.abs(np.log(b1_[1:]) - np.log(b2_[k])))) + 1
    tg = "" if it_ is None else f"tage {np.median(S2_[:, k, it_]):7.3f} | {np.median(S1_[:, m, it_]):7.3f}  "
    print(f"  {k:3d} beta {b2_[k]:8.3g} | {m:3d} beta {b1_[m]:8.3g}  origin {O2_[k, 0]:.2f}/{O2_[k, 1]:.2f}/"
          f"{O2_[k, 2]:.2f} | {O1_[m, 0]:.2f}/{O1_[m, 1]:.2f}/{O1_[m, 2]:.2f}  {tg}V {np.median(V2_[:, k]):10.1f} | "
          f"{np.median(V1_[:, m]):10.1f}")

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
