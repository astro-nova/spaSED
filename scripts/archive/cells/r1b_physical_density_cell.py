# === R1b (AGN host, beta = 1; GPU minutes): basin test of the PHYSICAL density, preconditioned (bound-handling question) ===
# R1 (2026-10-15) closed the resolution ladder on this benchmark (basins separate at lambda = 0 for 1x/2x/4x FWHM bins),
# but its physical-theta test did not converge: plain L-BFGS-B in prior-scaled theta hit 3000 iterations from both starts
# (no preconditioning over 16k parameters with very different posterior widths), so its 2245-nat "dip" is an artefact.
# Same question, well conditioned: the physical posterior composed with the sampler's bijection, p_phys(theta(z)) in the
# pilot metric's z = the sampler density WITHOUT its log-Jacobian. A smooth bijection preserves the basin structure of the
# function on the interior, so this tests exactly whether the log-Jacobian creates or deepens the second basin. Modes at
# a bound appear as coordinates running off in z; counted at the converged modes (theta within BOUND_TOL prior scales).
# Reading (pre-stated; R1's rule): MERGED -> bound handling is the line (the resolution ladder is already closed here);
# SEPARATE -> both closed on this benchmark; ambiguous -> report. INVALID if a restart moves more than the floor or a
# solve hits MAXITER. POST-RUN (2026-10-15): read SEPARATE under the old check, but the H restart moved 418 > floor 13.6,
# so under the extended check the result is INVALID: the physical-density question is undecided.
# Run AFTER the R1 cell in the same session (uses lp, con, fwd0, zL, zH, basin_test, solve, MAXITER, scale, lo_t, hi_t,
# res10). Saves r1b_agn_physical.pkl.
import pickle, numpy as np, jax, jax.numpy as jnp

assert TAG == "agn"
for _v in ("lp", "con", "fwd0", "zL", "zH", "basin_test", "MAXITER", "scale", "lo_t", "hi_t", "res10"):
    assert _v in globals(), f"run the R1 cell first in this session ({_v} missing)"
BOUND_TOL = 1e-3
OUT11 = "r1b_agn_physical.pkl"
vg_pz = jax.jit(jax.value_and_grad(lambda z: lp.physical(con(fwd0(z)))))
th_of = jax.jit(lambda z: con(fwd0(z)))
vg_pz(jnp.asarray(zL, jnp.float32))[0].block_until_ready()
print("=== basin test: physical density through the bijection, in metric z (no log-Jacobian) ===")
t = basin_test("physical via z", vg_pz, (zL, zH))
at_bound = []
for m in t["modes"]:
    th = np.asarray(th_of(jnp.asarray(m, jnp.float32)), float)
    near = ((th - lo_t) / scale <= BOUND_TOL) | ((hi_t - th) / scale <= BOUND_TOL)
    at_bound.append(int(near.sum()))
valid = not t["verdict"].startswith("INVALID") and max(t["iters"]) < MAXITER
print(f"   parameters within {BOUND_TOL} prior scales of a bound at the modes: L {at_bound[0]}, H {at_bound[1]} "
      f"(sampler-density modes, for comparison: ", end="")
cmp_ = []
for m in res10["tests"]["control (sampler, lambda 1)"]["modes"]:
    th = np.asarray(th_of(jnp.asarray(m, jnp.float32)), float)
    cmp_.append(int((((th - lo_t) / scale <= BOUND_TOL) | ((hi_t - th) / scale <= BOUND_TOL)).sum()))
print(f"L {cmp_[0]}, H {cmp_[1]})")
reading = ("INVALID (iteration cap reached)" if not valid else
           {"MERGED": "bound handling is the line", "SEPARATE": "both closed on this benchmark"}.get(t["verdict"],
                                                                                                  "ambiguous: report"))
print(f"\n=== reading (pre-stated) ===\n   {t['verdict']} -> {reading}")
with open(OUT11, "wb") as f:
    pickle.dump(dict(test={k: v for k, v in t.items() if k != "modes"}, at_bound=at_bound, at_bound_sampler=cmp_,
                     valid=valid, reading=reading), f)
print(f"saved {OUT11}")
