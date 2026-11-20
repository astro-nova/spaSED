# NRPT with the shared physical kernel on a scene (design todo/nrpt_shared_kernel.md, D1-D5 by the user 2026-11-19;
# driver spased.dev.nrpt_physical; CPU tests tests/dev/test_nrpt_physical.py). Its own tuning only: nothing from the
# production replica exchange (no pt_pilot_*.pkl ladders or steps) and nothing from the SMC runs.
# Needs: the notebook setup + stages 1-3 (`initial`, `config`, WORKDIR) and smc_standalone_toy_cell.py [S0] (`target`,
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
