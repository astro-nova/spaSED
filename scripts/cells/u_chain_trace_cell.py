# === U1/U2: block-mean trace of flagged chains (CPU, seconds) ===
# After analyze_umbrella_run reports a drifting chain (e.g. "dust2[outer] (w12g0)"): the summary's
# block means over the kept sweeps for both chains of that window, with the window's pooled sd.
# A steady trend that is still moving = slow relaxation (extend); a single excursion that returns =
# a stationary chain with a heavy tail; a level that sits apart from its partner = a slow coordinate.
import pickle, numpy as np
import spased.fitting.jax_umbrella as ju

SUMMARY, WINDOW, SETTLE, BLOCK = "dust2[outer]", 12, 200, 25
with open(f"u_{TAG}_scan.pkl", "rb") as f:
    res = pickle.load(f)
S, cv, c, k, win, grp = ju._run_arrays(res, SETTLE)
j = list(res["summary_names"]).index(SUMMARY)
ch = np.flatnonzero(win == WINDOW)
x = S[:, ch, j]                                             # (n, 2)
nb = len(x) // BLOCK
bm = x[:nb * BLOCK].reshape(nb, BLOCK, len(ch)).mean(1)
sd = x.std()
acc = np.asarray(res["acceptance"], float)[SETTLE:, 1:][:, ch].mean(0)
print(f"{SUMMARY}, window {WINDOW}: {len(x)} sweeps after {SETTLE}; pooled sd {sd:.4g}; acceptance "
      + ", ".join(f"g{grp[c_]} {a:.2f}" for c_, a in zip(ch, acc)))
print("block (sweeps)   " + "   ".join(f"g{grp[c_]} (z vs window mean)" for c_ in ch))
m = x.mean()
for b in range(nb):
    print(f"{b * BLOCK:5d}-{(b + 1) * BLOCK - 1:<5d}   "
          + "   ".join(f"{bm[b, i]:+.4f} ({(bm[b, i] - m) / sd:+.2f})" for i in range(len(ch))))
slope = [np.polyfit(np.arange(nb), bm[:, i], 1)[0] * nb / sd for i in range(len(ch))]
print("linear trend over the kept sweeps (sd units, whole run): "
      + ", ".join(f"g{grp[c_]} {s_:+.2f}" for c_, s_ in zip(ch, slope)))
