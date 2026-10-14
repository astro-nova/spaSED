# === U3 follow-up (CPU, seconds): the next slow direction at a fixed CV ===
# U3's settle run (u3_agn_settle.pkl): in windows 4-14 the pilot-side chains stay at CV ~78-83 under the
# restraint while the U1-side chains sit at the centres, so the CV alone does not convert one configuration
# into the other. The generic rule's next step: what still separates the two start sets within a window,
# with the CV itself excluded (jax_umbrella.quench_direction(strata=windows, exclude=CV)).
# Fitted on sweeps 50-125 of the settle run, held out on 125-200. Also printed: the first direction without
# exclusion (expected to be ~ the CV), and per window the start-set difference along the new direction.
# Reading: a large held-out ratio -> a second summary-level coordinate (a 2-D CV or a second ladder
# dimension is possible); a small one -> what holds the configurations apart is not in the summary
# features (spatial patterns), pointing to driven moves with relaxation (NCMC) or richer features.
import pickle, numpy as np
import spased.fitting.jax_umbrella as ju

assert TAG == "agn"
with open("u3_agn_settle.pkl", "rb") as f:
    res = pickle.load(f)
with open("u3_agn_plan.pkl", "rb") as f:
    P = pickle.load(f)
names = list(res["summary_names"])
J = len(names)
S, cvc, c, k, win, grp = ju._run_arrays(res)
S = S[:, :, :J]                                  # the summaries (the CV column dropped)
w_cv = np.asarray(P["cv"], float)
fit, hold = S[50:125], S[125:200]
toward = grp == 1                                # + toward the U1-side starts

q1 = ju.quench_direction(fit, strata=win, toward=toward, late=0.0)
m_end = hold.mean(0)
mc = m_end.copy()
for g in np.unique(win):
    mc[win == g] -= m_end[win == g].mean(0)
r1 = np.corrcoef(mc @ q1["weights"], mc @ w_cv)[0, 1]
print(f"first direction at fixed window (no exclusion): ratios {np.round(q1['ratios'][:4], 1).tolist()}; "
      f"correlation of its start-set differences with the CV's: {r1:+.2f}")

q2 = ju.quench_direction(fit, strata=win, toward=toward, late=0.0, exclude=w_cv)
r_ho, top_ho = ju.ratio_along(hold, q2["weights"], strata=win, late=0.0)
print(f"next direction (CV excluded): ratios {np.round(q2['ratios'][:4], 1).tolist()} (in-sample; 16 windows x 2 "
      f"chains against {int(q2['used'].sum())} features, so inflated); held out on sweeps 125-200: {r_ho:.1f} "
      f"(that half's own top {top_ho:.1f})")
top = np.argsort(-np.abs(np.nan_to_num(q2["corr"])))[:8]
print("   carried by (correlation of within-window start-set differences): "
      + ", ".join(f"{names[j]} {q2['corr'][j]:+.2f}" for j in top))
p2 = hold.mean(0) @ q2["weights"]
pcv = hold.mean(0) @ w_cv
ds = float(P["spacing"])
print("per window, held-out half: CV position (s - c)/ds set 0 | set 1, and set 1 - set 0 along the next "
      "direction (within-chain sd)")
for g in range(int(win.max()) + 1):
    i0, i1 = np.flatnonzero((win == g) & (grp == 0))[0], np.flatnonzero((win == g) & (grp == 1))[0]
    print(f"   window {g:2d}: {(pcv[i0] - c[i0]) / ds:+6.2f} | {(pcv[i1] - c[i1]) / ds:+6.2f}   "
          f"{p2[i1] - p2[i0]:+7.2f}")
