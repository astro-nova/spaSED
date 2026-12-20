# Read-only implementation audit after smc_standalone_toy_cell.py [S8] setup.
# Needs target, st8, pd8, th8, S8_ARMS (and model for [SA3]). Uses the SAME pending stage and seeds.
# No sampling, retuning, checkpoint writes, or changes to the target.
# Run on the machine holding the TNG checkpoint; JAX is required.
# Finite-difference steps below are diagnostic probes, not sampler settings.

# %% [SA0] reproduce the shear metric and inspect coordinate round trips
import json
import numpy as np
import jax
import jax.numpy as jnp
from spased.dev import physical_kernel as pk
from spased.dev import scalable_metric as smet
from spased.dev import smc_mutation as sm

sa_settings = S8_ARMS["M1 shear"]
sa_space = sm._space(target, True)
sa_structure = sa_space["metric_parts"]["structure"]
sa_metric, sa_info = sm._stage_metric(target, sa_settings, st8, pd8)
# The metric (~300 MB for M1 on TNG) is a jit ARGUMENT, as in the kernel: closing over it would embed it as
# compile-time constants (slow, possibly failing compilation). (Edit 2026-11-18 on review of this cell.)
sa_make_ops = smet.make_structured_ops(sa_structure, sa_settings.scalable_kind, int(sa_settings.scalable_patch))
sa_M = jax.tree_util.tree_map(jnp.asarray, sa_metric[0])
sa_c = jnp.asarray(sa_metric[1])
sa_lo, sa_hi = np.asarray(sa_space["lo"]), np.asarray(sa_space["hi"])
sa_idx = sa_space["shear"]["idx"]
sa_report = {"beta": float(pd8["beta_new"]), "n_seeds": len(th8)}


def sa_round_trip(M, theta):
    ops = sa_make_ops(M)
    w = pk.to_w(sa_space, theta)
    plain = pk.to_theta(sa_space, w)
    z = ops["solve"](w - sa_c)
    through_metric = pk.to_theta(sa_space, sa_c + ops["apply"](z))
    return plain, through_metric


# Sequential device mapping bounds memory independently of the number of seeds.
sa_plain, sa_full = map(np.asarray, jax.jit(
    lambda M, th: jax.lax.map(lambda t: sa_round_trip(M, t), th)
)(sa_M, jnp.asarray(th8)))
sa_original = np.asarray(th8)
# Wall margins of the amplitudes at the seeds, to compare with the round-trip errors: a reconstruction error
# larger than a pixel's margin can put it outside its box without any dynamics.
sa_margin = np.minimum(sa_original[:, sa_idx] - sa_lo[sa_idx], sa_hi[sa_idx] - sa_original[:, sa_idx])
sa_report["amplitude_wall_margin"] = {
    "smallest_per_seed_quantiles_5_50_95": np.percentile(sa_margin.min(axis=1), [5, 50, 95]).tolist(),
    "pixels_within_1e-3_per_seed_mean": float(np.mean(np.sum(sa_margin < 1e-3, axis=1))),
}
for label, recovered in (("shear_only", sa_plain), ("shear_and_metric", sa_full)):
    outside = (recovered < sa_lo) | (recovered > sa_hi)
    originally_inside = (sa_original >= sa_lo) & (sa_original <= sa_hi)
    new_outside = outside & originally_inside
    sa_report[label] = {
        "max_abs_round_trip_error": float(np.max(np.abs(recovered - sa_original))),
        "new_outside_coordinates": int(new_outside.sum()),
        "seeds_with_new_outside_amplitude": int(new_outside[:, sa_idx].any(axis=1).sum()),
        "finite": bool(np.isfinite(recovered).all()),
        "max_abs_amplitude_round_trip_error": float(np.max(np.abs(recovered - sa_original)[:, sa_idx])),
        "seeds_with_amplitude_margin_below_its_error": int(np.sum(
            (sa_margin < np.abs(recovered - sa_original)[:, sa_idx]).any(axis=1))),
    }

# %% [SA1] check amplitude independence and the derivative actually used by HMC
sa_w = sa_c
sa_theta = pk.to_theta(sa_space, sa_w)
sa_g = jax.jit(lambda w: pk.shear_offset(sa_space, w))
sa_rng = np.random.default_rng(808)  # reproducible diagnostic directions, as in S8
sa_span = sa_hi - sa_lo
sa_scale = np.where(np.isfinite(sa_span), sa_span,
                    np.maximum(np.abs(np.asarray(sa_theta)), 1.0))
sa_amplitude_direction = np.zeros_like(sa_scale)
sa_amplitude_direction[sa_idx] = sa_scale[sa_idx]
sa_amp_jvp = jax.jvp(sa_g, (sa_w,), (jnp.asarray(sa_amplitude_direction, sa_w.dtype),))[1]
sa_report["amplitude_derivative_max_abs"] = float(jnp.max(jnp.abs(sa_amp_jvp)))

# Independent normalization check for TNG's single stellar logmass amplitude.
# The accompanying linearity residual must be small before interpreting the
# flux-formula error: other additive components need a component-specific flux.
if sa_space["shear"]["names"] == ["logmass"] and sa_structure["pixel_phot"] is not None:
    ref = sa_theta.at[sa_space["shear"]["idx_j"]].set(
        sa_space["shear"]["x_d_j"].astype(sa_theta.dtype))
    direction = jnp.zeros_like(ref).at[sa_space["shear"]["idx_j"]].set(1.0)
    flux, derivative = jax.jvp(sa_structure["pixel_phot"], (ref,), (direction,))
    flux, derivative = np.asarray(flux, float), np.asarray(derivative, float)
    weights = smet._response_diag(sa_structure)  # cached by the metric build
    response = np.sum(weights * (np.log(10.0) * flux) ** 2, axis=1)
    expected = 0.5 * np.log10(np.maximum(response, pk._S_FLOOR)) - np.log10(np.log(10.0))
    sa_report["single_logmass_flux_check"] = {
        "amplitude_linearity_relative_error": float(
            np.linalg.norm(derivative - np.log(10.0) * flux)
            / max(np.linalg.norm(derivative), np.finfo(float).tiny)),
        "offset_formula_max_abs_error": float(np.max(np.abs(np.asarray(sa_g(sa_w)) - expected))),
    }

sa_direction = sa_rng.choice([-1.0, 1.0], len(sa_scale)) * sa_scale
sa_direction[sa_idx] = 0.0
sa_direction = jnp.asarray(sa_direction, sa_w.dtype)
sa_ad = np.asarray(jax.jvp(sa_g, (sa_w,), (sa_direction,))[1], dtype=float)
# Keep both finite-difference endpoints inside all non-amplitude physical bounds.
sa_nonzero = np.asarray(sa_direction) != 0
sa_distance = np.minimum(np.asarray(sa_theta) - sa_lo, sa_hi - np.asarray(sa_theta))
sa_h_bound = np.min(sa_distance[sa_nonzero] / np.abs(np.asarray(sa_direction)[sa_nonzero]))
sa_h = min(float(np.cbrt(np.finfo(np.asarray(sa_w).dtype).eps)), 0.25 * float(sa_h_bound))
sa_report["shear_directional_derivative"] = []
if np.isfinite(sa_h) and sa_h > 0:
    for h in (2 * sa_h, sa_h, sa_h / 2):
        fd = (np.asarray(sa_g(sa_w + h * sa_direction), dtype=float)
              - np.asarray(sa_g(sa_w - h * sa_direction), dtype=float)) / (2 * h)
        sa_report["shear_directional_derivative"].append({
            "step": h,
            "relative_l2_error": float(np.linalg.norm(fd - sa_ad)
                                       / max(np.linalg.norm(sa_ad), np.finfo(float).tiny)),
            "max_abs_error": float(np.max(np.abs(fd - sa_ad))),
        })
else:
    sa_report["derivative_skip"] = "metric centre is not interior in the probed coordinates"

# Separately assemble the chain rule in w and compare with autodiff through the
# full density. This avoids the kernel's clipping guard; only interior points
# have the smooth force being tested here.
sa_beta = float(pd8["beta_new"])
sa_density = lambda th: sa_space["log_q"](th) + sa_beta * sa_space["V"](th)
sa_grad_theta = jax.grad(sa_density)(sa_theta)
_, sa_pullback = jax.vjp(lambda w: pk.to_theta(sa_space, w), sa_w)
sa_chain_rule = sa_pullback(sa_grad_theta)[0]
sa_direct = jax.grad(lambda w: sa_density(pk.to_theta(sa_space, w)))(sa_w)
sa_report["force_chain_rule_max_abs_error"] = float(jnp.max(jnp.abs(sa_chain_rule - sa_direct)))
sa_report["force_finite"] = bool(jnp.all(jnp.isfinite(sa_direct)))

# %% [SA2] zero-time transition: detect a numerical move or a boundary flag before any dynamics. One leapfrog step
# of eps = 0 (L = 1): with L = 0 the loop does not run and the boundary rule is never evaluated, so the flag would be
# 0 by construction; with L = 1 the drift is zero and the boundary is checked at the reconstructed initial point.
sa_kernel = sm._kernel(target, sa_settings, pd8["band"], False)
sa_keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(808), i))(
    jnp.arange(len(th8)))
sa_zero = sm._hmc_call(sa_kernel, sa_keys, th8, np.zeros(len(th8)),
                       np.ones(len(th8), dtype=int), sa_beta, sa_metric, sa_settings.batch_size)
sa_report["zero_length_transition"] = {
    "max_abs_state_change": float(np.max(np.abs(np.asarray(sa_zero[0]) - sa_original))),
    "max_abs_energy_error": float(np.max(np.abs(sa_zero[2]))),
    "boundary_flags": int(np.sum(sa_zero[11])),
    "zero_time_collisions": int(np.sum(sa_zero[8])),
    "accepted": int(np.sum(sa_zero[5])),
}
print(json.dumps(sa_report, indent=2))

# %% [SA3] direct check of the coupling (review 2026-11-18): the logmass continuity energy along galaxy-wide moves.
# For each non-amplitude field with a galaxy-wide direction (uniform shift of the field) and each seed: move the field
# by +/- delta (the weighted pre-selection population's sd of that field's grid mean: the size of move the collective
# metric proposes), clipped to the box (the same phi' for both coordinates). Without the shear logmass is unchanged
# (Delta E = 0 by construction). In the shear coordinates at fixed w, m'' = m - (g(phi') - g(phi)): report the
# logmass continuity energy change Delta E (nats; the prior's own neighbour terms, 4-neighbour as in ContinuityPrior),
# the logmass pixels pushed out of their box, and the sd of neighbour differences of Delta g against sigma_logmass.
# A uniform shift leaves the moved field's own continuity energy unchanged, so the coordinates differ only by this.
_sp = getattr(model.spatial_priors, "priors", model.spatial_priors)
_cp = next(p_ for p_ in _sp if type(p_).__name__ == "ContinuityPrior")
sa_ny, sa_nx = int(sa_structure["n_y"]), int(sa_structure["n_x"])
sa_q_m = np.broadcast_to(np.asarray(_cp.precision("logmass", model.layout), float).reshape(-1)[0]
                         if np.size(_cp.precision("logmass", model.layout)) == 1
                         else np.asarray(_cp.precision("logmass", model.layout), float).reshape(sa_ny, sa_nx),
                         (sa_ny, sa_nx))
sa_m_idx = np.arange(model.layout.ndim)[model.layout.theta_index["logmass"]]
assert np.array_equal(np.sort(sa_m_idx), np.sort(sa_idx)), "SA3 assumes logmass is the only sheared amplitude"


def sa_cont_energy(m):
    f = m.reshape(sa_ny, sa_nx)
    return 0.5 * (np.sum(sa_q_m[1:, :] * (f[1:, :] - f[:-1, :]) ** 2)
                  + np.sum(sa_q_m[:, 1:] * (f[:, 1:] - f[:, :-1]) ** 2))


sa_D = np.asarray(target["collective"]["directions"], float)
sa_names = list(target["collective"]["names"])
sa_Wp = np.exp(np.asarray(pd8["logW"], float) - np.max(pd8["logW"]))
sa_Wp /= sa_Wp.sum()
sa_Cpop = np.asarray(st8["theta"], np.float64) @ (sa_D / sa_D.sum(axis=1, keepdims=True)).T
sa_sd = np.sqrt(np.maximum(sa_Wp @ (sa_Cpop - sa_Wp @ sa_Cpop) ** 2, 0.0))
sa_gb = jax.jit(jax.vmap(lambda th: pk.shear_offset(sa_space, th)))
sa_g0 = np.asarray(sa_gb(jnp.asarray(th8)), float)
sa_E0 = np.array([sa_cont_energy(sa_original[i, sa_m_idx]) for i in range(len(th8))])
sa_report["collective_coupling"] = {}
for k, name in enumerate(sa_names):
    d_k = sa_D[k] > 0
    if np.any(d_k[sa_idx]) or d_k.sum() < 2:
        continue                                         # the amplitude's own level, or a shared value
    for sign in (1.0, -1.0):
        th_p = np.clip(sa_original + sign * sa_sd[k] * d_k[None, :], sa_lo, sa_hi).astype(np.float32)
        dg = np.asarray(sa_gb(jnp.asarray(th_p)), float) - sa_g0
        m_pp = sa_original[:, sa_m_idx] - dg
        dE = np.array([sa_cont_energy(m_pp[i]) for i in range(len(th8))]) - sa_E0
        out = np.sum((m_pp < sa_lo[sa_m_idx]) | (m_pp > sa_hi[sa_m_idx]), axis=1)
        dgf = dg.reshape(-1, sa_ny, sa_nx)
        nd = np.concatenate([(dgf[:, 1:, :] - dgf[:, :-1, :]).reshape(len(th8), -1),
                             (dgf[:, :, 1:] - dgf[:, :, :-1]).reshape(len(th8), -1)], axis=1)
        sa_report["collective_coupling"][f"{name} {'+' if sign > 0 else '-'}{sa_sd[k]:.3g}"] = {
            "delta_E_logmass_quantiles_5_50_95": np.percentile(dE, [5, 50, 95]).tolist(),
            "logmass_pixels_out_of_box_mean": float(out.mean()), "seeds_with_any_out": int(np.sum(out > 0)),
            "mean_abs_delta_g": float(np.mean(np.abs(dg))),
            "neighbour_sd_delta_g_over_sigma_m": float(np.mean(np.std(nd, axis=1)) * np.sqrt(np.mean(sa_q_m))),
        }
print(json.dumps(sa_report["collective_coupling"], indent=2))

# Diagnostic interpretation:
# - Amplitude derivative must vanish; otherwise the declared triangular map is wrong.
# - Inverse errors must be considered relative to actual wall margins. Newly
#   out-of-bounds amplitudes BEFORE dynamics would implicate numerical reconstruction.
# - Finite differences should agree over a usable step range. Tiny steps can lose
#   precision; a single noisy finite difference does not establish a gradient bug.
# - The flux-normalization check tests g's per-pixel constant only: an error there shifts w by a phi-independent
#   amount per pixel and cannot change the dynamics; the derivative checks are the ones that bear on mixing.
# - A zero-time transition should change the physical state only by rounding, with no boundary flags.
# These checks do not prove trajectory reversibility or establish mixing quality.
#
# Next causal ablation: a fresh target with the same amplitude indices but g(theta) = 0 (identity coordinates, the
# reject-on-amplitude-exit rule kept), its own metric and pilot: implemented as the [S8] arm "M1 zero shear"
# (smc_standalone_toy_cell.py; its own target copy and compiled caches).
