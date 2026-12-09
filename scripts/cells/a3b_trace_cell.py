# === A3b follow-up (CPU, seconds): what the large cold gap and B's dust2 gap are, in physical units ===
# Reads a3b_agn.pkl (+ pt_pilot_agn.pkl for the pilot's own beta = 1 range). No model needed.
# Per arm and summary: group means and chain ranges over time (+1 / -1 origin), chains that end on the
# other group's side (crossings), V by group, and the pilot's beta = 1 range of the same summary
# (does the pilot at beta = 1 ever visit the -1 group's level?).
import pickle, numpy as np

assert TAG == "agn"
with open("a3b_agn.pkl", "rb") as f:
    d = pickle.load(f)
out, names = d["out"], list(d["names"])
with open("pt_pilot_agn.pkl", "rb") as f:
    pil = pickle.load(f)
S1 = np.asarray(pil["summaries"])[:, -1]                    # the pilot's beta = 1 slot over its run
V1 = np.asarray(pil["V"])[:, -1]
n_g = 12
cold_origin = np.r_[np.ones(n_g, int), -np.ones(n_g, int)]  # cold starts: pilot beta = 1, then U1 states
hot_origin = np.asarray(d["hot_origin"])


def show(arm, keys, origin, n_marks=6):
    o = out[arm]
    S, V, t = np.asarray(o["S"]), np.asarray(o["V"]), np.cumsum(o["sec"]) / 60
    marks = np.linspace(0, len(S) - 1, n_marks).astype(int)
    p, m = origin > 0, origin < 0
    print(f"\n--- {arm} ({len(S)} sweeps, {t[-1]:.0f} min): +1 mean (range) | -1 mean (range)")
    for k in keys + ["V"]:
        X = V if k == "V" else S[:, :, names.index(k)]
        ref = V1 if k == "V" else S1[:, names.index(k)]
        ref = ref[np.isfinite(ref)]
        print(f"  {k}   [pilot beta=1: {np.percentile(ref, 2.5):+.3f} .. {np.percentile(ref, 97.5):+.3f}, "
              f"median {np.median(ref):+.3f}]")
        for i in marks:
            a, b = X[i, p], X[i, m]
            print(f"    {t[i]:5.1f} min: {a.mean():+9.3f} ({a.min():+.3f}..{a.max():+.3f}) | "
                  f"{b.mean():+9.3f} ({b.min():+.3f}..{b.max():+.3f})")
        mid = 0.5 * (X[0, p].mean() + X[0, m].mean())
        side0, side1 = np.sign(X[0] - mid), np.sign(X[-50:].mean(0) - mid)
        print(f"    chains on the other side at the end (last 50 sweeps): "
              f"{int(np.sum((side0 != side1) & p))}/{p.sum()} of +1, {int(np.sum((side0 != side1) & m))}/{m.sum()} of -1")


for arm in ("cold_real", "cold_mock"):
    if arm in out:
        show(arm, ["logzsol[core]", "logzsol[outer]", "dust1", "dust_index"], cold_origin)
for arm in ("B", "base"):
    if arm in out:
        show(arm, ["dust2[mid]", "dust2[core]"], hot_origin)
