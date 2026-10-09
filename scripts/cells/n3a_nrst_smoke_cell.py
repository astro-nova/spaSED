# === N3a: NRST smoke run on the TNG galaxy (GPU, ~25 min) ===
# Converts the TNG pilot to simulated tempering (16 chains, levels at edge rejection 0.5, BAR weights,
# per-level settings inherited) and runs a short weight round, a frozen validation and 50 production
# sweeps. Checks: compilation, seconds per sweep with per-chain leapfrog counts (S3a measured 2.94 s
# for 16 chains with the batch-quantile rule; per-chain counts run each batch to its longest lane), the
# conversion, and that weights and chains move. Not a test of exploration (too short).
import pickle, numpy as np
import spased.fitting.jax_pt as jpt
import spased.fitting.jax_st as jst

assert TAG == "tng"
assert jpt.DRIVER_REVISION >= "2026-10-09b", jpt.DRIVER_REVISION
assert getattr(model, "emulator", None) is not None, "set model.emulator as for the pilot"
with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pt = pickle.load(f)
s_ = pt["settings"]
print(f"pilot: {pt['n_replicas']} replicas, kernel {s_.get('local_kernel')}, metric {s_.get('metric')}, "
      f"batch {s_.get('batch_size')}, revision {s_.get('driver_revision')}, "
      f"{len(pt['seconds'])} production sweeps at median {np.median(pt['seconds']):.1f} s")
model.set_parameters(pt["theta_ref"])

start = jst.st_start_from_pt(pt, n_chains=16, edge_rejection=0.5)
e = start["start_info"]["edges"]
print("kept pilot slots:", start["start_info"]["pt_slots"].tolist())
print("edge rejection:", np.round(e["rejection"], 2).tolist())
print("ln(up/down) per edge (weight error at conversion):",
      np.round(np.log(e["accept_up"] / e["accept_down"]), 2).tolist())
print("chain levels:", start["level"].tolist(), "| states from", start["start_info"]["state_source"])

# rerun after N3a's first try: BAR weight rounds (default; occupancy SA degraded good weights when
# chains are slower than the ladder) and two batches of 8 sorted by level (one batch of 16 had
# lockstep efficiency 0.35)
res = jst.run_simulated_tempering(obs_list, model, sm, spatial_priors, start=start,
                                  weight_rounds=(32, 64), weight_method="bar", validate_sweeps=64,
                                  num_sweeps=50, batch_size=8, keep_every=5,
                                  time_budget=30 * 60, checkpoint_path=f"st_smoke_{TAG}.pkl")

t = res["timing"]
print(f"\ntiming: setup {t['setup'] / 60:.1f} min, compile {t['compile'] / 60:.1f} min, "
      f"weights + validation {t['warmup'] / 60:.1f} min, production {t['production'] / 60:.1f} min")
if len(res.get("seconds", [])):
    sec = np.asarray(res["seconds"], float)[2:]
    nl = np.asarray(res["n_leapfrog"], float)[2:]
    g = [sw for sw in res["groups"][2:]]
    lmax = np.array([max(x[2] for x in sw) for sw in g if sw])
    work = nl.sum(axis=1)
    eff = work / np.array([sum(x[0] * x[2] for x in sw) for sw in g if sw])
    print(f"production: median {np.median(sec):.2f} s/sweep (first try, 1 batch of 16: 3.51; S3a: 2.94); "
          f"leapfrog per sweep: batch max median {np.median(lmax):.0f}, per chain median "
          f"{np.median(nl[nl > 0]):.0f}; lockstep efficiency {np.median(eff):.2f}")
lev_all = np.concatenate([r["trace"]["level"] for r in res["rounds"]]
                         + ([np.asarray(res["level"])] if len(res.get("level", [])) else []))
span = lev_all.max(axis=0) - lev_all.min(axis=0)
print(f"levels visited per chain over the run (range): {span.tolist()} of {res['n_levels']}")
c0 = np.asarray(start["c"], float)
for r in res["rounds"]:
    if r["kind"] == "adapt":
        print(f"weight round: moved max {r['delta_c_max']:.2f} / rms {r['delta_c_rms']:.2f} nat; "
              f"BAR draws per level min {int(r['bar_samples'].min())} (effective "
              f"{r['bar_ess'].min():.0f}); now vs conversion: max "
              f"|c - c0| {np.max(np.abs(r['c_end'] - c0)):.2f} nat")
v = res["validation"]
if v is not None:
    lo = v["log_occupancy_implied"]
    print(f"validation {'passed' if v['passed'] else 'failed: ' + '; '.join(v['reasons'])}; ends reached "
          f"{v['ends_reached']}; implied "
          f"occupancy {np.exp(lo.min()):.2f} - {np.exp(lo.max()):.2f} x uniform; edges tested "
          f"{int(v['edge_tested'].sum())}/{len(v['edge_tested'])}")
jst.st_report(res)
