# === GT: scalable-metric probe at size (cost and geometry; no sampling) ===
# Design: todo/physical_kernel.md § Scalable metric; code: spased/dev/scalable_metric.py (M1 + collective decoupling).
# Rewritten 2026-11-20 for the pipeline notebook: needs only stages 1-3 (`initial`) and scene_target_cell.py (formerly smc_standalone_toy_cell.py)
# [S0] (`target`, any VARIANT; it builds the notebook's image). No TAG setup, no pt_pilot file. One GPU job.
#
# Question (2026-11-20, NRPT's memory; history): how much does M1 lose with coarser coarse cells? Arms: M1 at patch
# 2 / 3 / 4 (coarse cells of 2 x 2 / 3 x 3 / 4 x 4 pixels; ~0.30 / 0.06 / 0.02 GB per metric on TNG) and B0 (DCT), all
# WITHOUT the shear (parked on TNG; NRPT runs without it).
# [T0] setup from `target`; [T1] diagnostic populations: exact prior draws (beta 0) and block-Laplace draws around
# stage 3's reference (initial.starts[-1], the cold rungs' start in NRPT: a DIAGNOSTIC centre, never a method input) at
# beta 0.01 / 0.1 / 1 (independent per-pixel Gaussians from the per-pixel blocks of Q + beta G there, and the free
# shared parameters from a Gaussian with precision beta G_ss + the prior box's (12 / width^2): run-derived widths; the
# betas are diagnostic, not settings; fixed 2026-11-24: the shared parameters were held at the reference, which made
# the collective covariance singular with free shared parameters, e.g. the AGN host's); [T2] builds per population and arm: GB per metric, seconds,
# coarse condition, the decoupling's CG (iterations, kappa_ritz = the remaining kappa against the dense metric's
# conditional contrast geometry), the collective check, device peak memory; [T3] operation costs at beta 1 against
# one gradient, batched as the samplers run: apply, solve, one collision (apply_T(e_i) + apply).
# Results -> WORKDIR/scalable_probe_patch.json (per image). Tens of minutes (compilation dominates).

# %% [T0] setup (from the pipeline notebook's `target` and `initial`)
import json, os, time
import numpy as np
import jax
import jax.numpy as jnp
from spased.dev import physical_kernel as pk
from spased.dev import scalable_metric as smet
from spased.dev import smc_mutation as smc
from spased.dev.jax_smc2 import SMCStop

OUT_T = os.path.join(WORKDIR, "scalable_probe_patch.json")   # per image (was the shared cwd until 2026-11-23)
ARMS_T = [("m1", 2), ("m1", 3), ("m1", 4), ("b0", 2)]       # (kind, patch); patch matters for M1 only
BATCH_T = smc.SMCSettings().batch_size                      # chains per call, as the samplers run (hardware setting)
space_t = smc._space(target, False)                         # no shear
st_t = space_t["metric_parts"]["structure"]
d_t = int(target["ndim"])
lo_t, hi_t = np.asarray(space_t["lo"], float), np.asarray(space_t["hi"], float)
theta_ref_t = np.asarray(initial.starts[-1], float)        # stage 3's reference (diagnostic centre)
assert theta_ref_t.shape == (d_t,), (theta_ref_t.shape, d_t)
print(f"{st_t['n_y']} x {st_t['n_x']} x {st_t['n_b']} slots {st_t['slot_names']} (q {np.round(st_t['q'], 3).tolist()}), "
      f"{st_t['n_s']} shared, d {d_t}; reach {st_t['reach']}")
if "model" in globals():                    # which parameters are slots and which are shared (e.g. a parametric AGN)
    _lab_t = model.theta_labels()
    print(f"  shared: {[_lab_t[i] for i in np.asarray(st_t['shared_idx'], int)]}")
    print(f"  derived (generated, not sampled): {list(model.layout.derived_names)}")
for kind, patch in ARMS_T:
    if kind == "m1":
        cells = smet._m1_cells(st_t, patch, reach=(1, 1))
        n_c = cells["n_cells"] * st_t["n_b"]
        print(f"  M1 patch {patch}: coarse n_c {n_c} ({2 * n_c ** 2 * 4 / 1e9:.3f} GB float32 for its two factors), "
              f"{cells['n_colours']} cell colours for the continuity probes")

# %% [T1] diagnostic populations
rng_t = np.random.default_rng(20261120)
pops_t = [("exact prior draws", 0.0, np.asarray(target["sample_reference"](rng_t, 4096), np.float32))]
_th_ref_j = jnp.asarray(theta_ref_t, jnp.float32)
_jac, _ = smet._local_jacobians(space_t, st_t, _th_ref_j, pk.to_w(space_t, _th_ref_j), np.random.default_rng(0))
_Gpp = np.einsum("pf,pfi,pfj->pij", smet._response_diag(st_t), _jac["g"], _jac["g"])
_Qd = np.zeros_like(_Gpp)
_Qd[:, np.arange(st_t["n_b"]), np.arange(st_t["n_b"])] = st_t["degree"][:, None] * st_t["q"][None, :]
_span = hi_t - lo_t
_sh = np.asarray(st_t["shared_idx"], int)
if len(_sh):                                                          # shared Gauss-Newton curvature, exact image
    _ap = jax.jit(st_t["apply_L"])                                    # response (PSF, resampling, noise weights)
    _Js = np.stack([np.asarray(_ap(jnp.asarray(_jac["h"][:, :, a].reshape(st_t["n_y"], st_t["n_x"], -1),
                                               jnp.float32)), np.float64) for a in range(len(_sh))], axis=1)
    _Gss = _Js.T @ _Js
    _Pbox = np.diag(12.0 / _span[_sh] ** 2)                           # the prior box's variance as the prior part
for b_ in (0.01, 0.1, 1.0):
    Lb = np.linalg.cholesky(_Qd + b_ * _Gpp)                          # per-pixel precision blocks at the centre
    xi = rng_t.standard_normal((1024, st_t["n_pix"], st_t["n_b"]))
    dX = np.linalg.solve(np.swapaxes(Lb, 1, 2)[None], xi[..., None])[..., 0]   # L^{-T} xi: covariance P^{-1}
    th = np.repeat(theta_ref_t[None], 1024, axis=0)
    th[:, st_t["pix_idx"]] += dX
    if len(_sh):
        Ls = np.linalg.cholesky(b_ * _Gss + _Pbox)
        th[:, _sh] += np.linalg.solve(Ls.T, rng_t.standard_normal((len(_sh), 1024))).T
    th = np.clip(th, lo_t + 1e-6 * _span, hi_t - 1e-6 * _span)
    pops_t.append(("block-Laplace at stage 3's reference", b_, th.astype(np.float32)))
for lab, b_, th in pops_t:
    print(f"{lab:38s} beta {b_:6.3g}  n {len(th)}")

# %% [T2] builds (GPU): cost and geometry per population and arm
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
        _, Ca = smet._population_moments(space_t, st_t, th, np.full(len(th), 1.0 / len(th)), BATCH_T)
        dec = info["decoupling"] or {}
        try:
            peak = jax.devices()[0].memory_stats().get("peak_bytes_in_use", None)
        except Exception:
            peak = None
        row[arm] = {"metric_GB": sum(np.asarray(v).nbytes for v in M.values()) / 1e9, "wall_s": wall,
                    "build_seconds": info["build_seconds"], "n_probes": info.get("n_probes"),
                    "coarse_seconds": info.get("coarse_seconds"), "coarse_condition": info.get("coarse_condition"),
                    "cg_iterations": dec.get("iterations"), "kappa_ritz": dec.get("kappa_ritz"),
                    "mu_before_est": dec.get("mu_candidate_estimate"), "mu_after_est": dec.get("mu_estimate"),
                    "collective_rel_err": float(np.max(np.abs(coll - Ca)) / np.max(np.abs(Ca))),
                    "device_peak_GB": None if peak is None else peak / 1e9}
        if b_ == 1.0:
            _metrics[arm] = (kind, patch, M)
        r_ = row[arm]
        print(f"{lab} beta {b_:5.3g} | {arm}: {r_['metric_GB']:.3f} GB, build {wall:6.1f} s (coarse cond "
              f"{r_['coarse_condition']}); decoupling CG {r_['cg_iterations']} it, kappa_ritz {r_['kappa_ritz']:.3g}; "
              f"collective {r_['collective_rel_err']:.2g}; peak {r_['device_peak_GB']}")
    probe_rows.append(row)
with open(OUT_T, "w") as f:
    json.dump({"rows": probe_rows}, f, indent=1, default=float)


# %% [T3] operation costs at beta 1 against one gradient (GPU, batched as the samplers run)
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
for arm, (kind, patch, M) in _metrics.items():
    ofn = smet.make_structured_ops(st_t, kind, patch)
    Z = jnp.asarray(np.random.default_rng(1).standard_normal((BATCH_T, d_t)), jnp.float32)
    idx = jnp.asarray(np.random.default_rng(2).integers(0, d_t, BATCH_T), jnp.int32)
    f_apply = jax.jit(jax.vmap(lambda z, M_: ofn(M_)["apply"](z), in_axes=(0, None)))
    f_solve = jax.jit(jax.vmap(lambda x, M_: ofn(M_)["solve"](x), in_axes=(0, None)))
    f_coll = jax.jit(jax.vmap(lambda i, M_: ofn(M_)["apply"](ofn(M_)["row"](i)), in_axes=(0, None)))
    r_ = {"apply_s": _time(f_apply, Z, M), "solve_s": _time(f_solve, Z, M), "collision_s": _time(f_coll, idx, M)}
    r_.update({k.replace("_s", "_per_gradient"): v / t_grad for k, v in list(r_.items())})
    cost_rows[arm] = r_
    print(f"{arm}: apply {r_['apply_s'] * 1e3:.2f} ms ({r_['apply_per_gradient']:.3f} gradients), solve "
          f"{r_['solve_s'] * 1e3:.2f} ms, one collision (apply_T(e_i) + apply) {r_['collision_s'] * 1e3:.2f} ms "
          f"({r_['collision_per_gradient']:.3f} gradients)")
with open(OUT_T, "w") as f:
    json.dump({"rows": probe_rows, "costs": cost_rows}, f, indent=1, default=float)
