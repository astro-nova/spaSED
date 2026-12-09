# SMC kernel throughput on TNG versus batch size (todo/scaling_plan.md: the short benchmark before SMC is parked;
# user 2026-11-23). GPU, ~10-20 min incl. compilation (one compilation per batch size). TIMING ONLY: no sampling result
# is produced or used; the starting states and the step size come from the finished NRPT run only to place the chains
# in a realistic region (beta 1) and are not a tuning input to any sampler.
# Question: does the time per chain-gradient of SMC's own kernel (physical reflective HMC, the stage's shared scalable
# M1 metric) fall with the batch size (then a large M costs less than linearly), or is the GPU saturated at ~16 chains
# per call (the AGN host's 2026-10 measurement: ~1.55 ms per chain-gradient, no gain beyond B ~ 16)? Also: kernel
# time vs plain likelihood-gradient time (the metric and reflection overhead), host conversion time, and the Python
# batch loop's overhead in SMC's _hmc_call.
# Needs: the TNG notebook setup + smc_standalone_toy_cell.py [S0] (`target`), N_PATH (the finished TNG NRPT run).
# One GPU job at a time: run when nothing else uses the GPU.
import os
import time
import numpy as np
import jax
import jax.numpy as jnp
from spased.dev import smc_mutation as sm
from spased.dev import nrpt_physical as nr

# %% [T0] settings and the stage metric (SMC's kind: one shared scalable metric for all chains)
S_T = sm.SMCSettings(coordinates="physical_reflective", metric="affine_scalable", scalable_kind="m1",
                     max_collisions="ndim", step_limit="pilot_divergence", batch_size=16)
BATCHES = (8, 16, 32, 64)            # chains per kernel call; larger ones may run out of device memory (recorded)
L_FIX = 20                           # leapfrog steps per transition, equal for all chains (no lockstep waste)
N_REP = 3                            # timed calls per batch size after compilation
BETA_T = 1.0
dt_ = sm._float_dtype()
stn_t = nr.load_checkpoint(N_PATH)
X0 = np.asarray(np.stack(stn_t["prod"]["cold"]), np.float32)               # NRPT cold states (placement only)
d_c = stn_t["dist"][-1]
EPS_T = float(d_c["p"] @ d_c["eps"])                                        # a realistic step size (timing only)
t0 = time.perf_counter()
met_t, minfo_t = sm._affine_scalable_metric(target, S_T, {"theta": X0},
                                            {"logW": np.full(len(X0), -np.log(len(X0))), "beta_new": BETA_T})
t_build = time.perf_counter() - t0
kern_t = sm._kernel(target, S_T, 0, False)
sig_t, U_t, s_t = (jax.tree_util.tree_map(lambda x: jnp.asarray(x, dt_), a) for a in met_t)
grad_t = jax.jit(jax.vmap(jax.grad(target["V_theta"])))
print(f"[T0] ndim {target['ndim']}, {len(X0)} placement states, eps {EPS_T:.4g}, L {L_FIX}; metric build "
      f"{t_build:.1f} s; device {jax.devices()[0]}")


def _keys(n, salt):
    base = jax.random.PRNGKey(1000 + salt)
    return jax.vmap(lambda i: jax.random.fold_in(base, i))(jnp.arange(n))


# %% [T1] time per chain-gradient versus batch size
rows_t = []
for B in BATCHES:
    idx = np.arange(B) % len(X0)
    th = jnp.asarray(X0[idx], dt_)
    eps = jnp.full(B, EPS_T, dt_)
    Lb = jnp.full(B, L_FIX, jnp.int32)
    row = {"B": B}
    try:
        t0 = time.perf_counter()
        out = kern_t(_keys(B, 0), th, eps, Lb, jnp.int32(L_FIX), jnp.asarray(BETA_T, dt_), sig_t, U_t, s_t)
        jax.block_until_ready(out)
        row["compile_s"] = time.perf_counter() - t0
        dev, host = [], []
        for r in range(N_REP):
            t0 = time.perf_counter()
            out = kern_t(_keys(B, r + 1), th, eps, Lb, jnp.int32(L_FIX), jnp.asarray(BETA_T, dt_), sig_t, U_t, s_t)
            jax.block_until_ready(out)
            t1 = time.perf_counter()
            _ = [np.asarray(o) for o in out]                                   # what _hmc_call does per batch
            host.append(time.perf_counter() - t1)
            dev.append(t1 - t0)
        row["call_ms"] = 1e3 * float(np.median(dev))
        row["kernel_ms_per_chain_grad"] = row["call_ms"] / (B * L_FIX)
        row["host_ms_per_call"] = 1e3 * float(np.median(host))
        g = grad_t(th)
        jax.block_until_ready(g)                                               # compile
        tg = []
        for r in range(N_REP):
            t0 = time.perf_counter()
            jax.block_until_ready(grad_t(th))
            tg.append(time.perf_counter() - t0)
        row["grad_ms_per_chain"] = 1e3 * float(np.median(tg)) / B
        ms = jax.devices()[0].memory_stats() or {}
        row["peak_GB"] = ms.get("peak_bytes_in_use", 0) / 1e9
        row["acc"] = float(np.mean(np.asarray(out[3])))
    except Exception as err:                                                   # e.g. RESOURCE_EXHAUSTED
        row["error"] = f"{type(err).__name__}: {str(err)[:120]}"
    rows_t.append(row)
    print(f"[T1] B {B}: " + ", ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}"
                                       for k, v in row.items() if k != "B"), flush=True)

# %% [T2] SMC's Python batch loop: one _hmc_call over M = 256 chains at B = 16 vs the device time it implies
ok16 = [r for r in rows_t if r["B"] == 16 and "call_ms" in r]
if ok16:
    M_T = 256
    idx = np.arange(M_T) % len(X0)
    t0 = time.perf_counter()
    sm._hmc_call(kern_t, _keys(M_T, 99), X0[idx], np.full(M_T, EPS_T), np.full(M_T, L_FIX), BETA_T, met_t, 16)
    tot = time.perf_counter() - t0
    dev_only = (M_T // 16) * ok16[0]["call_ms"] / 1e3
    print(f"[T2] _hmc_call, M {M_T}, B 16: {tot:.2f} s; implied device time {dev_only:.2f} s; loop / transfer "
          f"overhead {100 * (tot - dev_only) / tot:.0f}%")

# %% [T3] reading (CPU): throughput ratio to B = 16 and the per-stage cost it implies (~100 stages, A1)
base = next((r for r in rows_t if r["B"] == 16 and "kernel_ms_per_chain_grad" in r), None)
for r in rows_t:
    if "kernel_ms_per_chain_grad" in r and base:
        print(f"  B {r['B']:3d}: {r['kernel_ms_per_chain_grad']:.3f} ms per chain-gradient in the kernel "
              f"(x{base['kernel_ms_per_chain_grad'] / r['kernel_ms_per_chain_grad']:.2f} throughput vs B 16); "
              f"likelihood gradient alone {r['grad_ms_per_chain']:.3f} ms; metric + reflections "
              f"{100 * (1 - r['grad_ms_per_chain'] / r['kernel_ms_per_chain_grad']):.0f}% of the kernel")
best = min((r for r in rows_t if "kernel_ms_per_chain_grad" in r), key=lambda r: r["kernel_ms_per_chain_grad"],
           default=None)
if best:
    t_cg = best["kernel_ms_per_chain_grad"] / 1e3
    for EL in (30, 50):                                    # E[L] range (TNG SMC-S early stages ~25-48; NRPT ~40-50)
        print(f"  E[L] {EL}: per stage (P 20) M 256 {256 * 20 * EL * t_cg / 60:.1f} min, M 512 "
              f"{512 * 20 * EL * t_cg / 60:.1f}, M 1024 {1024 * 20 * EL * t_cg / 60:.1f}, M 2048 "
              f"{2048 * 20 * EL * t_cg / 60:.1f} min; x ~100 stages (A1): M 512 {100 * 512 * 20 * EL * t_cg / 3600:.0f} h, "
              f"M 2048 {100 * 2048 * 20 * EL * t_cg / 3600:.0f} h (kernel time only, best B {best['B']})")
