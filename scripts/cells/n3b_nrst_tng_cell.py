# === N3b: NRST screen on the TNG galaxy (GPU, 3 h; after the N3a rerun looks sane) ===
# Converts the TNG pilot (16 chains, edge rejection 0.5, BAR weights), adapts the weights by BAR rounds,
# validates them frozen, then runs production; hourly resumable calls (rerun the cell after a crash:
# it resumes from the checkpoint). The NRPT benchmark is historical: the pilot's production records
# from the same starting snapshot, at the pilot's revision (2026-10-06c, 22.1 s/sweep), compared with
# and without the 1.13x execution speedup measured since (design note section 7).
# Screen, revised 2026-10-09 after the N3a diagnosis (plan Phase 3c): pass = >= 3 tours and more than
# NRPT's matched prefix; fail = 0-1 tours. The validation is reported, not gated (its directional
# statistic needs stationarity, which a short window on slow chains does not have), and no extension
# round runs. The ESS ratio and origin memory at beta 0.01-0.1 (review2) are reported.
# Expected from the diagnosis: ~2-3 tours in 3 h (walk at ~0.4x ideal diffusion), i.e. likely inconclusive.
import os, time, pickle, numpy as np
import spased.fitting.jax_pt as jpt
import spased.fitting.jax_st as jst

assert TAG == "tng"
assert jpt.DRIVER_REVISION >= "2026-10-09b", jpt.DRIVER_REVISION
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
kw = dict(weight_rounds=(64, 128, 256), weight_method="bar", validate_sweeps=128, max_extensions=0,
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
passed = t["st"] >= 3 and t["st"] > t["pt"]
failed = t["st"] <= 1
print(f"\nN3b screen (TNG galaxy): {'PASS' if passed else 'FAIL' if failed else 'INCONCLUSIVE'} "
      f"(NRST tours {t['st']}, NRPT prefix {t['pt']}; validation, reported only: "
      f"{'passed' if v is not None and v['passed'] else 'not passed'})")

# origin memory at beta 0.01-0.1 (review2): per production summary record, each chain's last end
# visited (0 = reference, 1 = beta = 1) from the full level trace; summaries standardized per level,
# then the origin-group difference per summary
B_LO, B_HI = 0.01, 0.1
betas = np.asarray(cur["betas"], float)
K = len(betas)
lev_all = [np.asarray(rd["trace"]["level"]) for rd in cur["rounds"]] + [np.asarray(cur["level"])]
n_warm = sum(len(x) for x in lev_all[:-1])
L = np.concatenate(lev_all).astype(int)
last = np.full(L.shape[1], -1)
last_at = np.empty_like(L)
for i in range(len(L)):
    last[L[i] == 0] = 0
    last[L[i] == K - 1] = 1
    last_at[i] = last
Ssum = np.asarray(cur["summaries"], float)                   # (n_rec, M, n_summ)
sw = np.asarray(cur["summary_sweeps"], int)
lv = np.asarray(cur["summary_levels"], int)
org = last_at[n_warm + sw]
names = list(cur["summary_names"])
band = (betas[lv] >= B_LO) & (betas[lv] <= B_HI) & (org >= 0)
if band.sum() < 20:
    print(f"origin memory at beta {B_LO}-{B_HI}: too few records ({band.sum()})")
else:
    Z = np.full(Ssum.shape, np.nan)
    for k in np.unique(lv[band]):
        m = band & (lv == k)
        mu, sd = Ssum[m].mean(0), Ssum[m].std(0)
        Z[m] = (Ssum[m] - mu) / np.where(sd > 0, sd, np.nan)
    z0, z1 = Z[band & (org == 0)], Z[band & (org == 1)]
    print(f"origin memory at beta {B_LO}-{B_HI}: {len(z0)} reference-origin / {len(z1)} beta=1-origin "
          f"records (summaries standardized per level)")
    if len(z0) >= 10 and len(z1) >= 10:
        d = np.nanmean(z0, 0) - np.nanmean(z1, 0)
        for j in np.argsort(-np.abs(np.nan_to_num(d)))[:6]:
            print(f"   {names[j]:>24}: {d[j]:+.2f} sd")
    else:
        print("   one origin group has < 10 records: memory not assessable")
