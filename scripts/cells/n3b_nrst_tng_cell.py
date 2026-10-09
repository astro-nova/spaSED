# === N3b: NRST screen on the TNG galaxy (GPU, 3 h; after the N3a rerun looks sane) ===
# Converts the TNG pilot (16 chains, edge rejection 0.5, BAR weights), adapts the weights by BAR rounds,
# validates them frozen, then runs production; hourly resumable calls (rerun the cell after a crash:
# it resumes from the checkpoint). The NRPT benchmark is historical: the pilot's production records
# from the same starting snapshot, at the pilot's revision (2026-10-06c, 22.1 s/sweep), compared with
# and without the 1.13x execution speedup measured since (design note section 7).
# Screen (design note section 7, TNG galaxy): pass = >= 3 tours, more than NRPT's matched prefix, and
# the validation passed; fail = 0-1 tours or weights_unsettled. The ESS ratio is reported, not gated.
import os, time, pickle, numpy as np
import spased.fitting.jax_pt as jpt
import spased.fitting.jax_st as jst

assert TAG == "tng"
assert jpt.DRIVER_REVISION >= "2026-10-09a", jpt.DRIVER_REVISION
assert getattr(model, "emulator", None) is not None, "set model.emulator as for the pilot"
CK, TOTAL_HOURS, CALL_MIN = f"st_screen_{TAG}.pkl", 3.0, 60
with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pt = pickle.load(f)
model.set_parameters(pt["theta_ref"])
t_cell = time.time()

if os.path.exists(CK):
    with open(CK, "rb") as f:
        cur = pickle.load(f)
    start = None
    print(f"resuming from {CK}: phase {cur['state']['phase']}, "
          f"{cur['state']['elapsed'] / 3600:.2f} h used")
else:
    cur = None
    start = jst.st_start_from_pt(pt, n_chains=16, edge_rejection=0.5)
kw = dict(weight_rounds=(64, 128, 256), weight_method="bar", validate_sweeps=256,
          num_sweeps=100000, batch_size=8, keep_every=5, keep_ladder_every=100,
          checkpoint_every=100, checkpoint_path=CK)
while True:
    used_h = 0.0 if cur is None else float(cur["state"]["elapsed"]) / 3600
    left_min = 60 * (TOTAL_HOURS - used_h)
    if left_min < 3:
        break
    cur = jst.run_simulated_tempering(obs_list, model, sm, spatial_priors,
                                      start=start if cur is None else None, continue_from=cur,
                                      time_budget=60 * min(CALL_MIN, left_min), **kw)
    start = None
    print(f"[N3b {(time.time() - t_cell) / 3600:.1f} h this cell] phase {cur['state']['phase']}, "
          f"{cur['state']['elapsed'] / 3600:.2f} h used, tours {cur.get('tours', 0)}", flush=True)

jst.st_report(cur)
v = cur["validation"]
if v is not None:
    print(f"validation: {'passed' if v['passed'] else 'FAILED: ' + '; '.join(v['reasons'])}; tested edges "
          f"{v['tested_fraction']:.2f}; ends reached {v['ends_reached']}")
for tf in (1.0, 1.13):
    print(f"\n--- NRPT benchmark (pilot records{', times / 1.13' if tf != 1 else ''}) ---")
    cmp = jst.compare_tempering(pt, cur, timing_factor=tf)
with open(f"n3b_{TAG}_compare.pkl", "wb") as f:
    pickle.dump(cmp, f)
t = cmp["tours"]
passed = (t["st"] >= 3 and t["st"] > t["pt"] and v is not None and v["passed"])
failed = t["st"] <= 1 or cur.get("weights_unsettled")
print(f"\nN3b screen (TNG galaxy): {'PASS' if passed else 'FAIL' if failed else 'INCONCLUSIVE'} "
      f"(NRST tours {t['st']}, NRPT prefix {t['pt']}; validation "
      f"{'passed' if v is not None and v['passed'] else 'not passed'})")
