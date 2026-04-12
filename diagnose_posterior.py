"""
Diagnostic: evaluate log_posterior and its gradient at the initial position.
Checks for NaN, inf, and extreme gradient values.

Usage: add your model setup before this, or paste into your fitting script
right after build_log_posterior_fn returns.
"""
import jax
import jax.numpy as jnp
import numpy as np


def diagnose_log_posterior(log_posterior_fn, theta_init, model,
                           inverse_mass_matrix=None):
    """Run diagnostics on the log posterior function.

    Parameters
    ----------
    log_posterior_fn : callable
        The log posterior function returned by build_log_posterior_fn.
    theta_init : jnp.ndarray
        Initial parameter vector.
    model : JaxSceneModel
        The model (used for theta_index to label parameters).
    inverse_mass_matrix : ndarray, optional
        Adapted inverse mass matrix from warmup. If provided, also
        simulates a leapfrog step with the mass matrix.
    """
    theta = jnp.array(theta_init, dtype=jnp.float32)

    # 1. Evaluate log posterior
    lnp = log_posterior_fn(theta)
    print(f"log_posterior at init: {float(lnp):.6e}")
    print(f"  is finite: {bool(jnp.isfinite(lnp))}")

    # 2. Evaluate gradient
    grad_fn = jax.grad(log_posterior_fn)
    g = grad_fn(theta)

    n_nan = int(jnp.sum(jnp.isnan(g)))
    n_inf = int(jnp.sum(jnp.isinf(g)))
    g_abs = jnp.abs(jnp.where(jnp.isfinite(g), g, 0.0))
    print(f"\nGradient: {g.shape}")
    print(f"  NaN: {n_nan}, Inf: {n_inf}")
    print(f"  |grad| range: [{float(jnp.min(g_abs)):.3e}, {float(jnp.max(g_abs)):.3e}]")

    # 3. Per-parameter breakdown
    print(f"\nPer-parameter gradient stats:")
    for name, inds in model.theta_index.items():
        gi = g[inds]
        vals = theta[inds]
        n_bad = int(jnp.sum(~jnp.isfinite(gi)))
        gmax = float(jnp.max(jnp.abs(jnp.where(jnp.isfinite(gi), gi, 0.0))))
        vmin = float(jnp.min(vals))
        vmax = float(jnp.max(vals))
        flag = " *** " if n_bad > 0 or gmax > 1e4 else ""
        print(f"  {name:20s}  vals=[{vmin:.3e}, {vmax:.3e}]  "
              f"|grad|_max={gmax:.3e}  bad={n_bad}{flag}")

    # 4. Simulate leapfrog steps
    key = jax.random.PRNGKey(42)
    momentum = jax.random.normal(key, theta.shape)

    def _leapfrog_check(eps, inv_mass, label):
        """One leapfrog step, report energy error."""
        # NUTS leapfrog: q' = q + eps * M^{-1} p,  p' = p - eps * grad(q')
        if inv_mass is not None:
            theta_new = theta + eps * inv_mass * momentum
        else:
            theta_new = theta + eps * momentum
        lnp_new = log_posterior_fn(theta_new)
        g_new = grad_fn(theta_new)
        if inv_mass is not None:
            momentum_new = momentum - eps * g_new
            ke_init = 0.5 * jnp.sum(momentum**2 * inv_mass)
            ke_new = 0.5 * jnp.sum(momentum_new**2 * inv_mass)
        else:
            momentum_new = momentum - eps * g_new
            ke_init = 0.5 * jnp.sum(momentum**2)
            ke_new = 0.5 * jnp.sum(momentum_new**2)
        energy_init = -lnp + ke_init
        energy_new = -lnp_new + ke_new
        delta_e = float(energy_new - energy_init)
        has_nan = bool(jnp.any(jnp.isnan(g_new)))
        print(f"  [{label}] eps={eps:.1e}  delta_E={delta_e:.3e}  "
              f"grad_nan={has_nan}"
              f"  {'*** DIVERGENT' if abs(delta_e) > 1000 or has_nan else 'ok'}")

    print(f"\nLeapfrog energy conservation (identity mass matrix):")
    for eps in [0.01, 0.001, 0.0001]:
        _leapfrog_check(eps, None, "identity")

    if inverse_mass_matrix is not None:
        inv_mass = jnp.array(inverse_mass_matrix, dtype=jnp.float32)
        print(f"\nLeapfrog energy conservation (adapted mass matrix):")
        for eps in [0.01, 0.001, 0.0001]:
            _leapfrog_check(eps, inv_mass, "adapted")

    # 5. Check speculator transforms specifically
    print(f"\nSpeculator transform checks:")
    for name in ["dust2", "fagn", "agn_tau"]:
        if name in model.theta_index:
            vals = theta[model.theta_index[name]]
            vmin = float(jnp.min(vals))
            print(f"  {name}: min={vmin:.6e}"
                  f"{'  *** NEAR ZERO - sqrt gradient singular' if name == 'dust2' and vmin < 0.01 else ''}"
                  f"{'  *** NEGATIVE - sqrt produces NaN' if name == 'dust2' and vmin < 0 else ''}")
