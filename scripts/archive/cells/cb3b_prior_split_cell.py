# === CB3b (AGN host, beta = 1; seconds; small JAX evaluations): branch difference split by term, and gamma* ===
# User decision (2026-10-15, final): the branches are a benchmark; methods must be general and take no inputs from them.
# This split is CONTEXT ONLY (it does not choose between the spatial-prior-strength and data-resolution screens; on
# another source the barrier could be of either kind). gamma* is also a generic prior-sensitivity indicator.
# From the saved conditional modes of the fold check (cb3a_agn_route.pkl; forward = L-branch, backward = H-branch) at the
# 9 checkpoints: forward - backward split into
#   ln L (the physical log likelihood);
#   the 1-D parameter priors (layout.build_log_prior);
#   each spatial prior; for a GMRF each smoothed field separately (pure neighbour differences, so a field's term is the
#     prior evaluated with every other smoothed field set to a constant: exact);
#   the sampler-coordinate log-Jacobian (the sampler prior part minus the physical prior; with the amplitude map).
# The sum of the terms is checked against the total sampler ln pi difference.
# gamma*: holding both modes fixed, scale only the GMRF terms by gamma; then Delta(gamma) = Delta_rest + gamma Delta_GMRF
# is linear and the mode heights are equal at gamma* = -Delta_rest / Delta_GMRF (none if both have the same sign). An
# indicator of prior sensitivity from MODE HEIGHTS (first order: the modes would move with gamma), not weights.
# Needs model (with the pilot's emulator), obs_list, sm, spatial_priors; pt_pilot_agn.pkl, c2c_agn_relax.pkl,
# cb3a_agn_route.pkl. Saves cb3b_agn_prior_split.pkl.
import pickle, numpy as np, jax, jax.numpy as jnp
import spased.dev.jax_pt_dev as jpt
from spased.fitting.prior_draws import _as_prior_set

assert TAG == "agn"
OUT8 = "cb3b_agn_prior_split.pkl"
with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pt = pickle.load(f)
with open("c2c_agn_relax.pkl", "rb") as f:
    C = pickle.load(f)
with open("cb3a_agn_route.pkl", "rb") as f:
    R6 = pickle.load(f)
assert getattr(model, "emulator", None) is not None, "set model.emulator (the pilot's emulator) first"
model.set_parameters(pt["theta_ref"])
lay = model.layout

pc = pt["preconditioners"][int(np.asarray(C["band_of_slot"])[1])]
pset = _as_prior_set(spatial_priors)
lp, con, uncon = model.build_log_posterior_fn(
    obs_list, sm, spatial_priors=pset, mass_chol=pc.get("mass_chol"),
    shared_coupling=pc.get("shared_coupling"), coarse_correction=pc.get("coarse_correction"),
    amplitude_map=pc.get("amplitude_map"), u_ref="init")
sg0, U0, s0 = (np.asarray(C["state"]["metric"][k], np.float32)[1] for k in ("sig", "U", "s"))
fwd0, _ = jpt._metric_maps(jnp.asarray(sg0), jnp.asarray(U0), jnp.asarray(s0))
priors = list(pset.priors) if pset is not None else []
lnp_1d = jax.jit(lay.build_log_prior())


def terms(z):
    """Per-term log densities at one mode (z in the pilot metric's coordinates)."""
    zj = jnp.asarray(z, jnp.float32)
    a, v = (float(x) for x in lp.log_prior_and_likelihood(fwd0(zj)))
    th = con(fwd0(zj))
    params = lay.unpack(th)
    out = {"lnL": float(lp.physical.log_likelihood(th)), "1-D priors": float(lnp_1d(th)), "sampler total": a + v,
           "sampler prior": a, "physical prior": float(lp.physical.log_prior(th))}
    for k, P in enumerate(priors):
        cls = type(P).__name__
        smooth = getattr(P, "smoothing", None)
        if "GMRF" in cls and smooth:
            names = [n for n in lay.spatial_names if smooth.get(n, 0.0) != 0.0 and lay.is_free(n)]
            for n in names:
                only = {key: (val if key == n or key not in names else jnp.zeros_like(val))
                        for key, val in params.items()}
                out[f"GMRF {n}"] = float(P.log_prior(only, lay))
            out[f"GMRF total ({k})"] = float(P.log_prior(params, lay))
        else:
            out[f"{cls} ({k})"] = float(P.log_prior(params, lay))
    out["log-Jacobian"] = out["sampler prior"] - out["physical prior"]
    return out


MZ = R6["modes_z"]
rows = []
for c in R6["settings"]["CHECK"]:
    zf, zb = MZ["forward"].get(round(c, 6)), MZ["backward"].get(round(c, 6))
    if zf is None or zb is None:
        continue
    tf, tb = terms(zf), terms(zb)
    d = {k: tf[k] - tb[k] for k in tf}
    gm = [k for k in d if k.startswith("GMRF ") and not k.startswith("GMRF total")]
    d_gmrf = sum(d[k] for k in gm)
    d_tot = d["sampler total"]
    d_rest = d_tot - d_gmrf
    parts_sum = d["lnL"] + d["1-D priors"] + sum(d[k] for k in d if k.startswith("GMRF total")) + \
        sum(d[k] for k in d if " (" in k and not k.startswith("GMRF")) + d["log-Jacobian"]
    gstar = (-d_rest / d_gmrf) if d_gmrf != 0 and d_rest * d_gmrf < 0 else np.nan
    rows.append(dict(t=c, delta=d, d_gmrf=d_gmrf, d_rest=d_rest, gamma_star=gstar, closure=d_tot - parts_sum,
                     gmrf_fields_vs_total=d_gmrf - sum(d[k] for k in d if k.startswith("GMRF total"))))
keys = ["lnL", "1-D priors"] + sorted(k for k in rows[0]["delta"] if k.startswith("GMRF ") and "total" not in k) + \
    [k for k in rows[0]["delta"] if " (" in k and not k.startswith("GMRF")] + ["log-Jacobian", "sampler total"]
print("forward (L-branch) - backward (H-branch) at the fold-check checkpoints (mode heights, nats):")
print("   t     " + "".join(f"{k[:14]:>15s}" for k in keys) + "   GMRF sum   gamma*")
for r in rows:
    print(f"   {r['t']:.2f}  " + "".join(f"{r['delta'][k]:+15.2f}" for k in keys)
          + f"  {r['d_gmrf']:+9.2f}   " + (f"{r['gamma_star']:.2f}" if np.isfinite(r["gamma_star"]) else "none"))
print(f"   closure (total - sum of terms) max {max(abs(r['closure']) for r in rows):.2e}; GMRF per-field sum - GMRF total "
      f"max {max(abs(r['gmrf_fields_vs_total']) for r in rows):.2e}")
share = np.median([abs(r["d_gmrf"]) / (abs(r["d_gmrf"]) + abs(r["delta"]["lnL"])) for r in rows])
lean = ("mostly GMRF" if share > 0.6 else "mostly likelihood" if share < 0.4 else "mixed")
print(f"\nmedian |GMRF| / (|GMRF| + |lnL|) {share:.2f} ({lean}); context only: it does not choose between the screens")
with open(OUT8, "wb") as f:
    pickle.dump(dict(rows=rows, keys=keys, gmrf_share=float(share), lean=lean), f)
print(f"saved {OUT8}")
