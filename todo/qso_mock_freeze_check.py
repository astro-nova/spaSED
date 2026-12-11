# Where does the cold metric's offset appear? (review of todo/qso_mock_cold_slow_mode.md, 2026-12-10; numpy only)
# Projects the cold metric's source centre, the warmup rounds' top rungs, the snapshots (round ends, freeze) and early
# production onto ONE fixed PC1 axis. Run after qso_mock_cold_checks.py in the same namespace (uses st_n, X1, coll,
# frozen_cold, d, pcS, top, cols, mu_s, sd_s, e_q).
import numpy as np

st = st_n
# the axis: the summary-based PC1 proxy, in units of the cold rung's production sd, production mean = 0
m0, s0 = pcS[:, top].mean(), pcS[:, top].std()
za = coll(X1) @ d                                                  # full states: the metric-coordinate PC1 score
b1, b0 = np.polyfit(za, pcS[:, top], 1)                            # calibrated onto the summary axis on production
print(f"axis: cold-rung production mean 0, sd 1; full-state calibration r = {np.corrcoef(za, pcS[:, top])[0, 1]:.4f}")


def on_axis_full(X):
    return (b0 + b1 * (coll(np.atleast_2d(np.asarray(X, np.float64))) @ d) - m0) / s0


def on_axis_summ(S_):
    return ((((np.asarray(S_, np.float64)[..., cols] - mu_s) / sd_s) @ e_q) - m0) / s0


# 1. the cold metric's source
slot, rung, N, c_a, Ca = frozen_cold(st)
c = st["sources"][slot][1][0]
beta_src = float(st["betas"][rung])
print(f"\ncold metric: slot {slot} (rungs {np.flatnonzero(np.asarray(st['slot_of']) == slot).tolist()}), built at rung "
      f"{rung} (beta {beta_src:.4g}); centre {on_axis_full(c)[0]:+.2f}, its sd along the axis "
      f"{abs(b1) * np.sqrt(d @ Ca @ d) / s0:.2f}")

# 2. warmup rounds: the top two rungs and the rung nearest the slot's build beta, pilot half vs tuned half
print(f"\n{'round':>5s} {'N':>3s} {'sweeps':>6s} | {'cold: pilot':>11s} {'tuned':>6s} {'last 10%':>8s} | "
      f"{'N-2: tuned':>10s} | {'src rung':>8s} {'tuned':>6s}")
for w in st.get("warm", []):
    if not w["S"]:
        continue
    S_w = np.stack(w["S"]); n, Nw, _ = S_w.shape
    h = n // 2
    z = on_axis_summ(S_w)                                          # (n, Nw)
    k_src = int(np.argmin(np.abs(np.asarray(w["betas"]) - beta_src)))
    tun = z[h:] if n > h else z[:0]
    f = lambda x: f"{x.mean():+.2f}" if len(x) else "  n/a"
    print(f"{w['round']:5d} {Nw:3d} {n:6d} | {f(z[:h, -1]):>11s} {f(tun[:, -1]):>6s} {f(z[-max(1, n // 10):, -1]):>8s} | "
          f"{f(tun[:, -2]):>10s} | {k_src:8d} {f(tun[:, k_src]):>6s}")
if not st.get("warm"):
    print("  (no warmup records: record_warmup was off)")

# 3. snapshots (full states): round ends, the freeze, the first production snapshots
print()
n_prod = 0
for sn in st.get("snaps", []):
    if sn["label"].startswith("production"):
        n_prod += 1
        if n_prod > 3:
            continue
    th, Nn = sn["theta"], len(sn["betas"])
    v = on_axis_full(th[[Nn - 2, Nn - 1]])
    print(f"snapshot {sn['label']:30s} N {Nn:3d}: rung N-2 {v[0]:+6.2f}, cold {v[1]:+6.2f}")

# 4. early production at the cold rung
zp = (pcS[:, top] - m0) / s0
print("\nproduction cold rung: " + ", ".join(f"sweeps 0-{k - 1} {zp[:k].mean():+.2f}" for k in (1, 16, 64, 256, 1024)))
