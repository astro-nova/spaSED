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
N_PATH = os.path.join(WORKDIR, "nrpt_physical.pkl")
NS = nr.NRPTSettings(
    n_rounds=10,            # Pigeons.jl default (to confirm); warmup 2 + 4 + ... + 1024 = 2046 sweeps
    n_chains_initial=10,    # Pigeons.jl default; the ladder adapts to N = ceil(2 Lambda) + 1 from round 1 (D3)
    n_production=None,      # None: 2^n_rounds = 1024 frozen sweeps
    max_collisions=7,       # D4 proposal (to confirm): ~one gradient of reflections per drift on TNG
    kind="m1", patch=2,     # M1, finest cells (~0.3 GB per rung on TNG; patch 3 ~5x less memory, kappa unmeasured)
    batch_size=16,          # rungs per kernel call (memory)
    resident_batches=0,     # batches kept on the device (memory vs transfer time; set from round 1's report)
    seed=int(config.basic.seed))
init_theta = np.asarray(initial.starts[-1], np.float32)          # stage 3's reference: the cold rungs' start
print(f"[N0] settings {NS.to_dict()}; ndim {target['ndim']}")
print("[N0] memory: host ~0.3 GB per rung for the stacked M1 metrics (N ~ 100 on TNG if Lambda ~ 50: ~30 GB); "
      "device: one batch (~5 GB at 16 rungs) unless resident_batches > 0")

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
