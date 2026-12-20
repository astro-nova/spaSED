# === Umbrella scan (CPU, seconds): which restrained chains make a stage slow? ===
# After a stage stopped at its budget with low lockstep (one lane's long NUTS trees hold the batch).
# Reads the scan checkpoint (u_umbrella_scan_cell.py's CK_A; set SCAN as there) and prints per chain:
# window, start set, |CV - centre| in spacings now, NUTS/HMC leapfrog per sweep in the current warmup
# round (median, max), divergences, acceptance, step size. Needs `model` (summary matrix) only.
import pickle, numpy as np
from spased.fitting.diagnostics import summary_matrix

SCAN = "U3"
PRE = "u3" if SCAN == "U3" else "u"
with open(f"{PRE}_{TAG}_scan.pkl", "rb") as f:
    ck = pickle.load(f)
with open(f"{PRE}_{TAG}_plan.pkl", "rb") as f:
    P = pickle.load(f)
A, _ = summary_matrix(model)
b = ck["bias"]
w = np.asarray(b["cv_weights"], float)[:, 0] if b.get("cv") is None else np.eye(A.shape[1])[:, int(b["cv"][0])]
th = np.asarray(ck["state"]["theta"], float)[1:]
s_now = th @ (A @ w)
c, win, grp = np.asarray(b["center"])[1:, 0], np.asarray(b["window"])[1:], np.asarray(b["group"])[1:]
ds = float(P["spacing"])
warm = ck["state"].get("warm") or {}
tr = warm.get("trace") or {}
nl = np.asarray(tr.get("n_leapfrog", []), float)
print(f"{PRE}_{TAG}_scan.pkl: phase {ck['state']['phase']}, warmup round {warm.get('round')}, "
      f"{len(nl)} sweeps in this round's trace")
if nl.size:
    nl = nl[:, 1:]
    dv = np.asarray(tr["divergent"], float)[:, 1:]
    acc = np.asarray(tr["acceptance"], float)[:, 1:]
    eps = np.asarray(tr["step_size"], float)[-1, 1:]
    sec = np.asarray(tr["seconds"], float)
    print(f"   seconds per sweep: median {np.median(sec):.1f}, max {sec.max():.1f}")
    order = np.argsort(-nl.max(axis=0))
    print("   chain window set  (s-c)/ds  leapfrog med/max  divergent  acc   eps")
    for i in order:
        print(f"   {i + 1:5d} {win[i]:6d} {grp[i]:3d}  {(s_now[i] - c[i]) / ds:+8.2f}   {np.median(nl[:, i]):6.0f} / "
              f"{nl[:, i].max():4.0f}   {dv[:, i].mean():6.2f}  {np.nanmean(acc[:, i]):.2f}  {eps[i]:.3g}")
    hot = order[:max(1, int(np.sum(nl.max(axis=0) >= 0.9 * nl.max())))]
    print(f"   chains at >= 90% of the max tree: {(hot + 1).tolist()} (windows {win[hot].tolist()}, "
          f"sets {grp[hot].tolist()})")
else:
    print("   no warmup trace in the checkpoint (production phase?)")
print("start-set positions now, (s - c)/ds per window (set 0 | set 1):")
for k in range(int(win.max()) + 1):
    i0, i1 = np.flatnonzero((win == k) & (grp == 0)), np.flatnonzero((win == k) & (grp == 1))
    print(f"   window {k:2d} (c {c[i0[0]]:6.1f}): {(s_now[i0[0]] - c[i0[0]]) / ds:+6.2f} | "
          f"{(s_now[i1[0]] - c[i1[0]]) / ds:+6.2f}")
