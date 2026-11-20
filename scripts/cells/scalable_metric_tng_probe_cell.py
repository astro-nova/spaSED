# === GT: scalable-metric probe on the TNG galaxy (cost and geometry at size; no sampling) ===
# Design: todo/physical_kernel.md § Scalable metric (review 2026-11-18, step 3: "measure corrected M1 at the intended
# image size"); code: spased/dev/scalable_metric.py (M1 + collective decoupling; toy: history 2026-11-18).
# Needs only the notebook setup cell with TAG = "tng" (obs_list, sm = the ModelComponents, spatial_priors, model with
# its emulator) and the old pilot file pt_pilot_tng.pkl for its reference theta (theta_ref), used as the probe's
# centre: a DIAGNOSTIC choice, never a method input (no TNG run with the current set-up exists yet). One GPU job.
#
# Question: does M1 (per-pixel blocks + dense 2 x 2-cell coarse level + decoupling) hold at 69 x 69 x 5 (d 23,805,
# coarse ~6,125^2), and what does a reflection cost against a gradient? B0 (DCT) alongside as the cheap reference.
# [T0] setup; [T1] diagnostic populations: exact prior draws (beta 0) and block-Laplace draws around theta_ref at
# beta 0.01 / 0.1 / 1 (independent per-pixel Gaussians from the per-pixel blocks of Q + beta G at theta_ref:
# run-derived widths, no free scale; the betas are diagnostic, not settings); [T2] builds: seconds per step, probes,
# coarse condition and memory, the decoupling's CG (iterations, kappa_ritz = the remaining kappa against the dense
# metric's conditional contrast geometry, regression error estimates), the collective check, device peak memory;
# [T3] operation costs at beta 1 against one gradient of the tempered density, batched as the SMC runs (16 chains):
# apply, solve, apply_T(e_i) (a wall normal) and apply after it (= one collision), so a transition costs about
# L (gradient + apply) + collisions (apply_T + apply); projections to 80 x 80 (M1's coarse part scales as n_c^2).
# Results -> scalable_tng_probe.json. Tens of minutes at most (compilation dominates).
# Rerun 2026-11-20 for NRPT's memory (history): M1 at patch 2 / 3 / 4 (coarse cells of 2 x 2 / 3 x 3 / 4 x 4 pixels;
# ~0.30 / 0.06 / 0.02 GB per metric) and B0, WITHOUT the shear (parked on TNG; NRPT runs without it): kappa_ritz and
# costs per arm; [T3] times each arm's operations.

# %% [T0] setup
import json, os, pickle, time
import numpy as np
import jax
import jax.numpy as jnp
from spased.dev import physical_kernel as pk
from spased.dev import scalable_metric as smet
from spased.dev import smc_mutation as smc
from spased.dev.jax_smc2 import SMCStop
from spased.fitting.prior_draws import draw_exact_prior, _as_prior_set

assert TAG == "tng", "this probe is for the TNG galaxy (TAG = 'tng')"
OUT_T = "scalable_tng_probe_patch.json"
ARMS_T = [("m1", 2), ("m1", 3), ("m1", 4), ("b0", 2)]       # (kind, patch); patch matters for M1 only
PROBE_SHEAR = False                                         # the shear is parked on TNG (history 2026-11-19)
BATCH_T = smc.SMCSettings().batch_size                 # chains per call, as the SMC runs (a hardware setting)
with open("pt_pilot_tng.pkl", "rb") as f:
    theta_ref_t = np.asarray(pickle.load(f)["theta_ref"], float)
assert theta_ref_t.shape == (model.ndim,), (theta_ref_t.shape, model.ndim)
model.set_parameters(theta_ref_t)
sp_t = _as_prior_set(spatial_priors)
t0 = time.time()
_lp, _, _ = model.build_log_posterior_fn(obs_list, sm, spatial_priors=sp_t, u_ref="init")
_phys = _lp.physical
parts_t = smc._scene_metric_parts(obs_list, model, sm, sp_t)
st_t = smet.scene_structure(obs_list, model, sm, parts_t)
lo_t, hi_t = model.layout.bounds()
space_t = pk.make_space(_phys.log_prior, _phys.log_likelihood, lo_t, hi_t, model.ndim,
                        metric_parts=dict(parts_t, structure=st_t), collective=smc.collective_directions(model),
                        shear=pk.scene_shear(obs_list, model, sm) if PROBE_SHEAR else None)
_cells = smet._m1_cells(st_t, 2, reach=(1, 1))              # the continuity probes' colouring
n_c_t = _cells["n_cells"] * st_t["n_b"]
print(f"TNG: {st_t['n_y']} x {st_t['n_x']} x {st_t['n_b']} slots {st_t['slot_names']} (q {np.round(st_t['q'], 3).tolist()}), "
      f"{st_t['n_s']} shared, d {model.ndim}; reach {st_t['reach']}; M1 coarse n_c {n_c_t} "
      f"({2 * n_c_t ** 2 * 4 / 2 ** 20:.0f} MB float32 for its two factors), {_cells['n_colours']} cell colours for the continuity probes; "
      f"shear on {space_t['shear']['names'] if space_t['shear'] else None}; setup {time.time() - t0:.0f} s")
_n80 = 80 * 80
_nc80 = (40 * 40) * st_t["n_b"]
print(f"80 x 80 projection: d {_n80 * st_t['n_b']}, M1 n_c {_nc80} ({2 * _nc80 ** 2 * 4 / 2 ** 20:.0f} MB), "
      f"coarse apply x{(_nc80 / n_c_t) ** 2:.2f} of TNG's")

# %% [T1] diagnostic populations
rng_t = np.random.default_rng(20261118)
pops_t = []
_prior_t, _acc = draw_exact_prior(model, sp_t, 4096, rng_t)
pops_t.append(("exact prior draws", 0.0, np.asarray(_prior_t, np.float32)))
_th_ref_j = jnp.asarray(theta_ref_t, jnp.float32)
_jac, _ = smet._local_jacobians(space_t, st_t, _th_ref_j, pk.to_w(space_t, _th_ref_j), np.random.default_rng(0))
_Gpp = np.einsum("pf,pfi,pfj->pij", smet._response_diag(st_t), _jac["g"], _jac["g"])
_Qd = np.zeros_like(_Gpp)
_Qd[:, np.arange(st_t["n_b"]), np.arange(st_t["n_b"])] = st_t["degree"][:, None] * st_t["q"][None, :]
_span = np.asarray(hi_t) - np.asarray(lo_t)
for b_ in (0.01, 0.1, 1.0):
    Lb = np.linalg.cholesky(_Qd + b_ * _Gpp)                          # per-pixel precision blocks at theta_ref
    xi = rng_t.standard_normal((1024, st_t["n_pix"], st_t["n_b"]))
    dX = np.linalg.solve(np.swapaxes(Lb, 1, 2)[None], xi[..., None])[..., 0]   # L^{-T} xi: covariance P^{-1}
    th = np.repeat(theta_ref_t[None], 1024, axis=0)
    th[:, st_t["pix_idx"]] += dX
    th = np.clip(th, np.asarray(lo_t) + 1e-6 * _span, np.asarray(hi_t) - 1e-6 * _span)
    pops_t.append((f"block-Laplace at theta_ref", b_, th.astype(np.float32)))
for lab, b_, th in pops_t:
    print(f"{lab:28s} beta {b_:6.3g}  n {len(th)}")

# %% [T2] builds (GPU): cost and geometry per population and kind
probe_rows = []
_metrics = {}
for lab, b_, th in pops_t:
    row = {"population": lab, "beta": b_}
    for kind, patch in ARMS_T:
        arm = f"{kind}/p{patch}" if kind == "m1" else kind
        try:
            jax.block_until_ready(jnp.zeros(1))
            t0 = time.time()
            (M, c, u), info = smet.build_structured_metric(space_t, th, np.ones(len(th)), b_, kind=kind,
                                                           patch=patch, map_batch=BATCH_T)
            jax.block_until_ready(M["dU"])
            wall = time.time() - t0
        except SMCStop as e:
            row[arm] = {"stop": str(e)}
            print(f"{lab} beta {b_}: {arm} STOP: {e}")
            continue
        ops = smet.make_structured_ops(st_t, kind, patch)(M)
        coll = smet.collective_check(ops, smet._collective_rows(st_t))
        _, Ca = smet._population_moments(space_t, st_t, th, np.full(len(th), 1.0 / len(th)), BATCH_T)   # in w
        dec = info["decoupling"] or {}
        try:
            peak = jax.devices()[0].memory_stats().get("peak_bytes_in_use", None)
        except Exception:
            peak = None
        row[arm] = {"metric_GB": sum(np.asarray(v).nbytes for v in M.values()) / 1e9, "wall_s": wall, "build_seconds": info["build_seconds"], "n_probes": info.get("n_probes"),
                     "coarse_seconds": info.get("coarse_seconds"),
                     "coarse_condition": info.get("coarse_condition"), "coarse_MB": info.get("coarse_MB_float32"),
                     "B_max_block_condition": info.get("B_max_block_condition"),
                     "K_max_block_condition": info.get("K_max_block_condition"),
                     "cg_iterations": dec.get("iterations"), "kappa_ritz": dec.get("kappa_ritz"),
                     "mu_before_est": dec.get("mu_candidate_estimate"), "mu_after_est": dec.get("mu_estimate"),
                     "collective_rel_err": float(np.max(np.abs(coll - Ca)) / np.max(np.abs(Ca))),
                     "locality": [info.get("photometry_locality_residual"), info.get("shear_locality_residual")],
                     "response_mismatch": info.get("response_mismatch_noise_units"),
                     "device_peak_GB": None if peak is None else peak / 2 ** 30}
        if b_ == 1.0:
            _metrics[arm] = (kind, patch, M, c, u)
        r_ = row[arm]
        print(f"{lab} beta {b_:5.3g} | {arm}: {r_['metric_GB']:.3f} GB, build {wall:6.1f} s (probes {r_['n_probes']}, coarse cond "
              f"{r_['coarse_condition']}, {r_['coarse_MB']} MB); decoupling CG {r_['cg_iterations']} it, kappa_ritz "
              f"{r_['kappa_ritz']:.3g}, mu est {r_['mu_before_est']:.3g} -> {r_['mu_after_est']:.2g}; collective "
              f"{r_['collective_rel_err']:.2g}; peak {r_['device_peak_GB']}")
        bs = {k_: round(v_, 2) for k_, v_ in r_["build_seconds"].items()}
        print(f"      steps (s): {bs}" + ("" if not r_["coarse_seconds"] else
                                         f"; coarse: {r_['coarse_seconds']}"))
    probe_rows.append(row)
with open(OUT_T, "w") as f:
    json.dump({"rows": probe_rows}, f, indent=1, default=float)

# %% [T3] operation costs at beta 1 against one gradient (GPU, batched as the SMC runs)


def _time(fn, *args, reps=5):
    out = fn(*args)
    jax.block_until_ready(out)                           # compile
    t0 = time.time()
    for _ in range(reps):
        out = fn(*args)
    jax.block_until_ready(out)
    return (time.time() - t0) / reps


_b1 = jnp.asarray(1.0, jnp.float32)
_dens = lambda th: space_t["log_q"](th) + _b1 * space_t["V"](th)
_grad = jax.jit(jax.vmap(jax.grad(_dens)))
_TH = jnp.asarray(pops_t[-1][2][:BATCH_T])
t_grad = _time(_grad, _TH)
cost_rows = {"batch": BATCH_T, "gradient_s": t_grad}
print(f"one gradient of log q + V, {BATCH_T} chains: {t_grad * 1e3:.1f} ms")
for arm, (kind, patch, M, c, u) in _metrics.items():
    ofn = smet.make_structured_ops(st_t, kind, patch)
    Z = jnp.asarray(np.random.default_rng(1).standard_normal((BATCH_T, model.ndim)), jnp.float32)
    idx = jnp.asarray(np.random.default_rng(2).integers(0, model.ndim, BATCH_T), jnp.int32)
    f_apply = jax.jit(jax.vmap(lambda z, M_: ofn(M_)["apply"](z), in_axes=(0, None)))
    f_solve = jax.jit(jax.vmap(lambda x, M_: ofn(M_)["solve"](x), in_axes=(0, None)))
    f_coll = jax.jit(jax.vmap(lambda i, M_: ofn(M_)["apply"](ofn(M_)["row"](i)), in_axes=(0, None)))
    r_ = {"apply_s": _time(f_apply, Z, M), "solve_s": _time(f_solve, Z, M), "collision_s": _time(f_coll, idx, M)}
    r_.update({k.replace("_s", "_per_gradient"): v / t_grad for k, v in list(r_.items())})
    cost_rows[arm] = r_
    print(f"{arm}: apply {r_['apply_s'] * 1e3:.2f} ms ({r_['apply_per_gradient']:.3f} gradients), solve "
          f"{r_['solve_s'] * 1e3:.2f} ms, one collision (apply_T(e_i) + apply) {r_['collision_s'] * 1e3:.2f} ms "
          f"({r_['collision_per_gradient']:.3f} gradients)")
    if arm == "m1/p2":
        print(f"   80 x 80 projection of M1's coarse part: x{(_nc80 / n_c_t) ** 2:.2f} (the rest scales ~ with d, "
              f"x{_n80 / st_t['n_pix']:.2f}, as does the gradient)")
with open(OUT_T, "w") as f:
    json.dump({"rows": probe_rows, "costs": cost_rows}, f, indent=1, default=float)
