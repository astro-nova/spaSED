# === SR1c (CPU minutes, numpy + scipy only; standalone, no GPU): the L|M ratio from SR1's late-window data ===
# DEVIATION from SR1's pre-stated protocol (user, 2026-10-16: no further long GPU run). SR1 ran ~2000 sweeps per part
# (10.8 GPU h); every start-group difference is consistent with 0 (anchors d +0.40 +- 0.63 / +0.17 +- 1.20; children L
# +0.32 +- 0.44, M +0.48 +- 0.44), but no part passed its first-stated gate (D_ANC 0.5 unreachable; round trips ~40x
# below the NRPT rate), so no fresh production window exists. This cell estimates from the LATE WINDOW instead
# (reviewer, 2026-10-16: "late-window", not "settled": dropping the first half removes early transients but does not
# establish stationarity):
#   window: the second half of each part's records (the rule the gates used). The run stopped on budget, not on a
#     favourable gate, so the window was not selected for agreement, but it is not a fresh post-gate window;
#   estimator as SR1's analysis: ln(m_L/m_M) = logit p(L | P, beta_a) + sum BAR_L(beta_a -> 1) - sum BAR_M(beta_a -> 1),
#     pooled over each child's two ladders; paired bootstrap (moving blocks within ladders, lanes at the anchors; the
#     same resample for both anchors); repetitions = ladders A of both children vs ladders B;
#   block-length sensitivity (SC1(B): lane offsets persist ~70-320 sweeps): BLK 50 and 200;
#   TIME-WINDOW CHECK (reviewer): the third vs the fourth quarter of every record, separately: anchor ln-odds, each
#     child's ladder sum, and D per anchor (block bootstrap within each quarter); DRIFT if any Q4 - Q3 difference
#     exceeds 2 se.
# Reading (stated before this cell runs): INTERNALLY CONSISTENT if the two anchors agree (paired, 2 sigma), the two
# repetitions agree (2 sigma), at both block lengths, and no DRIFT; then D +- se (anchor 0.0254, the larger se of the two
# block lengths) and, if D - 2 se > 4.6, a PROVISIONAL "L dominates, w_M <= 1 / (1 + e^{D - 2 se})". Limits (reviewer):
# the two anchor routes share most of the integration path and the A/B repetitions share the anchors, so agreement
# cannot detect every shared bias; neither bootstrap covers unobserved regions or remaining drift. These are weights of
# the FROZEN regions L and M within P (H's weight is not included).
# Run: python scripts/cells/sr1c_settled_estimate_cell.py   (from the directory holding sr1_agn_state.pkl). Saves
# sr1c_agn_settled.pkl.
import pickle, shutil, numpy as np
from scipy.optimize import brentq
from scipy.special import expit

N_BOOT, SEED = 300, 91
rng = np.random.default_rng(SEED)
shutil.copy("sr1_agn_state.pkl", "sr1_agn_state_copy.pkl")
with open("sr1_agn_state_copy.pkl", "rb") as f:
    ST = pickle.load(f)

# ---- node label (L vs M) from the frozen constraint stored with the M ladders ----
cons = ST["ladders"][("M", "A")]["region"]["constraints"]
node = {k: np.asarray([cons[1][k]], float) for k in ("mu", "sd", "Q", "w", "c", "side")}       # node QDA, side +1 = M


def is_M(S_, V_):
    x = np.concatenate([np.asarray(S_, float), np.asarray(V_, float)[:, None]], axis=1)
    z = (x[:, None, :] - node["mu"]) / node["sd"]
    q = np.einsum("nkf,kfg,nkg->nk", z, node["Q"], z)
    return np.all(node["side"] * (q + np.sum(node["w"] * z, -1) + node["c"]) > 0, axis=-1)


def bar(l0_0, l1_0, l0_1, l1_1):
    n0, n1 = len(l0_0), len(l0_1)
    wF, wR = l1_0 - l0_0, l0_1 - l1_1
    M_ = np.log(n0 / n1)
    g = lambda Cv: np.sum(expit(wF - Cv - M_)) - np.sum(expit(wR + Cv + M_))
    c0 = 0.5 * (np.median(wF) - np.median(wR))
    return brentq(g, c0 - 200, c0 + 200)


def ladder_sum(Vs, bl, k0=0):
    s = 0.0
    for k in range(k0, len(bl) - 1):
        v0 = np.concatenate([v[:, k] for v in Vs])
        v1 = np.concatenate([v[:, k + 1] for v in Vs])
        s += bar(bl[k] * v0, bl[k + 1] * v0, bl[k] * v1, bl[k + 1] * v1)
    return s


def blocks(n, blk):
    st_ = rng.integers(0, max(n - blk, 0) + 1, int(np.ceil(n / blk)))
    return np.concatenate([np.arange(a, a + blk) for a in st_])[:n]


def logit_L(lab):
    p = 1.0 - lab.mean()
    return float(np.log(p / (1 - p))) if 0 < p < 1 else np.nan


# ---- windows: second half of each part ----
A_ = ST["anchor"]
ra = A_["res"]
na = len(ra["V"])
sw_a = np.arange(na // 2, na)
S_a, V_a = np.asarray(ra["summaries"], float)[sw_a], np.asarray(ra["V"], float)[sw_a]
slot_a = sorted(set(int(s) for s in A_["slot"]))
lab_a = {}
for s in slot_a:
    cols = np.flatnonzero(A_["slot"] == s) + 1
    S_ = S_a[:, cols]
    lab_a[s] = is_M(S_.reshape(-1, S_.shape[-1]), V_a[:, cols].reshape(-1)).reshape(len(sw_a), len(cols))
bl = np.asarray(ST["ladders"][("L", "A")]["betas"], float)[1:]
b_anchor = {s: float(np.asarray(ra["betas"], float)[np.flatnonzero(A_["slot"] == s)[0] + 1]) for s in slot_a}
k_of = {s: int(np.argmin(np.abs(bl - b_anchor[s]))) for s in slot_a}
Vw = {}
for (c, g), res in ST["ladders"].items():
    V_ = np.asarray(res["V"], float)[:, 1:]
    Vw[(c, g)] = V_[len(V_) // 2:]
print(f"windows: anchors sweeps {sw_a[0]}..{sw_a[-1]} ({len(slot_a)} anchors at beta "
      f"{[round(b_anchor[s], 4) for s in slot_a]}); ladders " + ", ".join(f"{c}{g} {len(v)}" for (c, g), v in Vw.items())
      + f" sweeps; anchor rungs in the ladder {k_of}")


def estimate(lab_s, Vs, groups=("A", "B")):
    return {s: logit_L(lab_s[s]) + ladder_sum([Vs[("L", g)] for g in groups], bl, k_of[s])
            - ladder_sum([Vs[("M", g)] for g in groups], bl, k_of[s]) for s in slot_a}


D = estimate(lab_a, Vw)
reps = {g: estimate(lab_a, Vw, (g,)) for g in "AB"}
s0, s1 = slot_a[0], slot_a[-1]
out = {"D": D, "reps": reps, "anchor_beta": b_anchor, "p_L": {s: float(1 - lab_a[s].mean()) for s in slot_a},
       "by_blk": {}}
print("\n=== ln(m_L / m_M), frozen regions L and M at beta = 1 (late window; deviation from the protocol) ===")
for s in slot_a:
    sums = {c: ladder_sum([Vw[(c, g)] for g in "AB"], bl, k_of[s]) for c in "LM"}
    print(f"   anchor beta {b_anchor[s]:.4f}: p(L | P) {1 - lab_a[s].mean():.3f} (logit {logit_L(lab_a[s]):+.2f}); ladder sums "
          f"L {sums['L']:.2f}, M {sums['M']:.2f}; D = {D[s]:+.2f}; repetitions A {reps['A'][s]:+.2f}, B {reps['B'][s]:+.2f}")
ok_all = True
for blk in (50, 200):
    boots, brep = [], []
    for _ in range(N_BOOT):
        lab_b = {s: lab_a[s][:, rng.integers(0, lab_a[s].shape[1], lab_a[s].shape[1])] for s in slot_a}
        V_b = {k: v[blocks(len(v), blk)] for k, v in Vw.items()}
        boots.append(estimate(lab_b, V_b))
        brep.append({g: estimate(lab_b, V_b, (g,)) for g in "AB"})
    se = {s: float(np.std([b[s] for b in boots])) for s in slot_a}
    se_d = float(np.std([b[s0] - b[s1] for b in boots]))
    se_r = float(np.std([b["A"][s0] - b["B"][s0] for b in brep]))
    ag_a, ag_r = abs(D[s0] - D[s1]) <= 2 * se_d, abs(reps["A"][s0] - reps["B"][s0]) <= 2 * se_r
    ok_all &= ag_a and ag_r
    out["by_blk"][blk] = dict(se=se, se_diff=se_d, se_rep=se_r, agree_anchors=bool(ag_a), agree_reps=bool(ag_r))
    print(f"   block {blk} sweeps: se " + ", ".join(f"{b_anchor[s]:.4f}: {se[s]:.2f}" for s in slot_a)
          + f"; anchors |{D[s0] - D[s1]:+.2f}| <= 2 x {se_d:.2f}: {ag_a}; repetitions |{reps['A'][s0] - reps['B'][s0]:+.2f}|"
          f" <= 2 x {se_r:.2f}: {ag_r}")
# ---- time-window check: third vs fourth quarter ----
print("\n=== time-window check: third vs fourth quarter of every record (block 50 bootstrap within each quarter) ===")


def quarter(q):
    """Anchor labels and ladder V of quarter q (2 = third, 3 = fourth) of each part's full record."""
    lab_q = {}
    for s in slot_a:
        cols = np.flatnonzero(A_["slot"] == s) + 1
        sw = np.arange(q * na // 4, (q + 1) * na // 4)
        S_ = np.asarray(ra["summaries"], float)[sw][:, cols]
        lab_q[s] = is_M(S_.reshape(-1, S_.shape[-1]), np.asarray(ra["V"], float)[sw][:, cols].reshape(-1)).reshape(
            len(sw), len(cols))
    V_q = {}
    for k, res in ST["ladders"].items():
        V_ = np.asarray(res["V"], float)[:, 1:]
        n_ = len(V_)
        V_q[k] = V_[q * n_ // 4:(q + 1) * n_ // 4]
    return lab_q, V_q


def parts(lab_s, Vs):
    o = {}
    for s in slot_a:
        o[f"anchor ln-odds {b_anchor[s]:.4f}"] = logit_L(lab_s[s])
        for c in "LM":
            o[f"ladder sum {c} from {b_anchor[s]:.4f}"] = ladder_sum([Vs[(c, g)] for g in "AB"], bl, k_of[s])
        o[f"D at {b_anchor[s]:.4f}"] = (o[f"anchor ln-odds {b_anchor[s]:.4f}"] + o[f"ladder sum L from {b_anchor[s]:.4f}"]
                                         - o[f"ladder sum M from {b_anchor[s]:.4f}"])
    return o


drift = False
qv, qse = {}, {}
for q in (2, 3):
    lab_q, V_q = quarter(q)
    qv[q] = parts(lab_q, V_q)
    bs = []
    for _ in range(100):
        lab_b = {s: lab_q[s][:, rng.integers(0, lab_q[s].shape[1], lab_q[s].shape[1])] for s in slot_a}
        bs.append(parts(lab_b, {k: v[blocks(len(v), 50)] for k, v in V_q.items()}))
    qse[q] = {k: float(np.nanstd([b[k] for b in bs])) for k in qv[q]}
for k in qv[2]:
    dq = qv[3][k] - qv[2][k]
    s_ = float(np.hypot(qse[2][k], qse[3][k]))
    flag = np.isfinite(dq) and abs(dq) > 2 * s_
    drift |= bool(flag)
    print(f"   {k}: Q3 {qv[2][k]:+.2f} +- {qse[2][k]:.2f}, Q4 {qv[3][k]:+.2f} +- {qse[3][k]:.2f}; Q4 - Q3 {dq:+.2f} +- {s_:.2f}"
          + ("  <- DRIFT" if flag else ""))
out["quarters"] = dict(Q3=qv[2], Q4=qv[3], se3=qse[2], se4=qse[3], drift=bool(drift))

se_max = max(out["by_blk"][b]["se"][s0] for b in (50, 200))
print("\n=== reading (stated before the run) ===")
if ok_all and not drift:
    msg = (f"INTERNALLY CONSISTENT: ln(m_L / m_M) = {D[s0]:+.2f} +- {se_max:.2f} (anchor {b_anchor[s0]:.4f}; late window, "
           f"frozen regions within P)")
    if abs(D[s0]) - 2 * se_max > 4.6:
        msg += (f"; PROVISIONAL dominance: {'L' if D[s0] > 0 else 'M'}, w_minor <= "
                f"{1 / (1 + np.exp(abs(D[s0]) - 2 * se_max)):.1e} (does not cover unobserved regions or remaining drift)")
    print("   " + msg)
else:
    print("   NOT INTERNALLY CONSISTENT: " + "; ".join(f"block {b}: anchors agree {v['agree_anchors']}, repetitions agree "
                                                      f"{v['agree_reps']}" for b, v in out["by_blk"].items())
          + f"; drift between quarters: {drift}")
out.update(consistent=bool(ok_all and not drift), se_max=se_max)
with open("sr1c_agn_settled.pkl", "wb") as f:
    pickle.dump(out, f)
print("saved sr1c_agn_settled.pkl")
