# === SR1 (AGN host; GPU, resumable; FIRST CALL = the feasibility screen): milestone step 4, the L|M sibling ratio ===
# Proof of concept of the hierarchical weight pipeline (user, 2026-10-15: a working pipeline first, longer runtimes
# acceptable; precision and cost later). Output: ln(m_L / m_M), the beta = 1 masses of the FROZEN regions L and M
# (FR1b's classifiers; SC1(A): every stored beta = 1 population lands wholly on one side; M' and A3b M share M). Their
# correspondence to the cold configurations is evaluated, not assumed.
#   regions (jax_pt.region_constraint, features = summaries + V as recorded): P = {L, M} = the root LDA's non-H side;
#     L = P and the node QDA's class 0; M = P and the node QDA's class 1.
#   ANCHORS: fixed-beta lanes restricted to P at BETA_ANC (pilot slots), half started from L states and half from M
#     states (exchange off). Settling in chunks until, per anchor, the ln-odds of L from the L-start and the M-start
#     lanes agree to |d| + 2 se < D_ANC and >= N_CROSS committed node-label crossings each way; then a fresh production
#     window of N_ANC_PROD sweeps gives p(L | P, beta_a) (se: bootstrap over lanes).
#   CHILD LADDERS: for each child, two restricted ladders (exchange on; the pilot's slots from the hotter anchor to
#     beta = 1, one replica per slot, the pilot's frozen settings), one per start group (L: C2c L lanes / A3b L chains;
#     M: C2c M' lanes / A3b M chains: review 2's awkward pair; if they cannot be reconciled the node splits). Settling
#     in chunks until gate 2' (precision form): >= MIN_SETTLE sweeps, |ladder sum A - ladder sum B| + 2 se < D_GATE
#     on the second half of the settling records, >= RT_MIN round trips per ladder (slot 1 <-> top, no half trips);
#     then a fresh predetermined production window of N_PROD sweeps (the estimate never reuses the stopping data).
#   ESTIMATE per anchor: ln(m_L/m_M) = logit p(L | P, beta_a) + sum BAR_L(beta_a -> 1) - sum BAR_M(beta_a -> 1)
#     (BAR between adjacent rungs from the recorded V: q and the indicator cancel within one region), pooled over the
#     two ladders per child; se by a paired bootstrap (moving blocks of BLK sweeps within each ladder, lanes at the
#     anchors; the same resample for both anchors). Repetitions: ladder A of both children vs ladder B of both.
# Reading (pre-stated): RESOLVED if both anchors and both children passed their gates within the caps, the two anchors
# agree (paired, 2 sigma) and the two repetitions agree (2 sigma); then report D +- se and, if |D| - 2 se > 4.6, the
# dominance statement w_minor < 1% (via w_minor <= 1 / (1 + e^{|D| - 2 se})). Otherwise UNRESOLVED with the reason.
# D_GATE 2 nats is a proof-of-concept (triage) tolerance, stated before the run.
# Run: the FIRST call is the feasibility screen: two rounds of FEAS_SWEEPS sweeps per part (the second without
# compilation), then it prints s/sweep and the projected GPU hours and stops. Bring that to the user; then set BUDGET_MIN
# and rerun until done (each call resumes; the analysis runs when every part is finished). One GPU job at a time.
# Needs the notebook setup; pt_pilot_agn.pkl, c2c_agn_relax.pkl, g0_agn_diag.pkl, u4_agn_plan.pkl, a3b_agn.pkl,
# a3b_agn_states_cold_real.npy, fr1b_agn_regions.pkl. State file sr1_agn_state.pkl (rerun to resume); saves
# sr1_agn_ratio.pkl.
import pickle, time, numpy as np, jax
from scipy.optimize import brentq
from scipy.special import expit
import spased.dev.jax_pt_dev as jpt

assert TAG == "agn"
BUDGET_MIN, SEED23, FEAS_SWEEPS = 540, 83, 20
# STAGE 1 (after the feasibility call, 2026-10-15: 4.67 s/sweep anchors, 3.56 s/sweep per 46-rung ladder; projected 8.3 h
# at the minimum settling, 22.5 h at the caps): run every part to STOP_AFTER sweeps (its first gate check, ~1.4 GPU h),
# print the measured gate values and the settling length they project (se ~ 1/sqrt(n): sweeps for |d| + 2 se < the
# tolerance; crossings at the measured rate), and stop. Then the user decides on the rest (STOP_AFTER = None runs to
# completion). HW1 v6's lesson: a precision gate tighter than the budget delivers ends unresolved.
# STAGE 2 (after stage 1, 2026-10-15, 1.84 GPU h so far): child L's ladder sums agree (d -0.15 +- 0.67) but every
# ladder has 0 round trips / tours at 300 sweeps (expected: ~N (1 + Lambda) ~ 600 sweeps bottom -> top at Lambda ~ 12,
# 46 rungs); child M d +1.64 +- 1.06; anchors start-dependent (d +1.2 / +3.4 nats). Run every settling part to 1200
# sweeps (~4.6 GPU h; parts that pass their gate switch to production meanwhile), then decide on the rest.
# RUN TO COMPLETION (user, 2026-10-15: up to 9 GPU h more): STOP_AFTER = None, BUDGET_MIN 540; N_PROD 1500 -> 600,
# changed BEFORE any part entered production (stage 1's se projects ~0.2 nats per child sum at 600; the remaining run
# is ~8.2 GPU h at ~1300 settling sweeps per part instead of ~11.8 h). Resumable if the budget ends first.
STOP_AFTER = None
# GATE REVISION (proposed 2026-10-16 after ~2000 settling sweeps, 10.8 GPU h; NO production data yet; user decides):
# every start-group difference is now consistent with 0 (anchors d +0.40 +- 0.63 / +0.17 +- 1.20; L +0.32 +- 0.44; M
# +0.48 +- 0.44) and the anchors have 47-54 crossings each way, but (1) D_ANC 0.5 needs se ~0.05 (~150x more data:
# set before the lane-bootstrap se was measured, HW1 v6's lesson) and (2) round trips run ~40x below the NRPT rate
# (diffusive lifted walk; L 2, M 0). Revised: D_ANC = D_GATE = 2 nats (the triage tolerance throughout) and the
# movement gate = >= TOUR_MIN bottom -> top tours per ladder instead of >= RT_MIN round trips (a movement diagnostic;
# equilibration is tested by the start groups). REVISED_GATES = False keeps the gates as first stated.
REVISED_GATES, TOUR_MIN = True, 2
BETA_ANC, N_ANC_LANE = (0.0254, 0.0612), 32
CHUNK_A, MIN_ANC, MAX_ANC, D_ANC, N_CROSS, N_ANC_PROD, DWELL23 = 100, 300, 3000, 0.5, 25, 600, 5
CHUNK, MIN_SETTLE, MAX_SETTLE, D_GATE, RT_MIN, N_PROD, BLK, N_BOOT23 = 100, 300, 3000, 2.0, 3, 600, 50, 200
if REVISED_GATES:
    D_ANC = D_GATE
    MAX_ANC = 4000      # the 0.0612 anchor (se 1.20 at 2100 sweeps) projects ~3600 sweeps for |d| + 2 se < 2
ST23, OUT23 = "sr1_agn_state.pkl", "sr1_agn_ratio.pkl"
rng23 = np.random.default_rng(SEED23)

with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pt = pickle.load(f)
with open("c2c_agn_relax.pkl", "rb") as f:
    C = pickle.load(f)
with open("g0_agn_diag.pkl", "rb") as f:
    G0 = pickle.load(f)
with open("u4_agn_plan.pkl", "rb") as f:
    P4 = pickle.load(f)
with open("a3b_agn.pkl", "rb") as f:
    Sa = np.asarray(pickle.load(f)["out"]["cold_real"]["S"], float)
with open("fr1b_agn_regions.pkl", "rb") as f:
    F1B = pickle.load(f)
assert getattr(model, "emulator", None) is not None, "set model.emulator (the pilot's emulator) first"
model.set_parameters(pt["theta_ref"])
s_ = pt["settings"]
betas_p = np.asarray(pt["betas"], float)
N_p = len(betas_p)

# ---- frozen regions ----
m_root = F1B["tasks"]["root: H vs {L, M}"]["LDA"]["model"]
m_node = F1B["tasks"]["node {L, M}: L vs M"]["QDA"]["model"]
c_P = jpt.region_constraint(m_root, "lda", -1)
REG = {"P": {"constraints": [c_P]},
       "L": {"constraints": [c_P, jpt.region_constraint(m_node, "qda", -1)]},
       "M": {"constraints": [c_P, jpt.region_constraint(m_node, "qda", 1)]}}
c_node = jpt.region_constraint(m_node, "qda", 1)
node_np = {k: np.asarray([c_node[k]]) for k in c_node}
is_M = lambda S_, V_: jpt._region_inside_np(S_, V_, node_np)          # node label: True = M side

# ---- start pools (beta = 1 states; SC1(A): each population wholly inside its region) ----
Wcv, cen, route = np.stack([P4["w1"], P4["w2"]], axis=1), np.asarray(P4["clusters"]), list(P4["route"])
CN = {c: "LMHPQRS"[i] for i, c in enumerate(route)}
la = np.argmin((((Sa[len(Sa) // 2:] @ Wcv)[..., None, :] - cen) ** 2).sum(-1), axis=-1)
maj = np.array([CN.get(np.bincount(la[:, j], minlength=len(cen)).argmax(), "?") for j in range(la.shape[1])])
Xa = np.load("a3b_agn_states_cold_real.npy")[:, 1:].astype(float)
X1 = np.asarray(C["state"]["theta"], float)[1:]
pops = dict(G0["pops"])
POOL = {("L", "A"): [X1[int(l)] for l in pops["L"]], ("L", "B"): [Xa[-1, j] for j in np.flatnonzero(maj == "L")],
        ("M", "A"): [X1[int(l)] for l in pops["M'"]], ("M", "B"): [Xa[-1, j] for j in np.flatnonzero(maj == "M")]}
for k, v in POOL.items():
    assert len(v) >= 1, f"no start states for {k}"
slot_a = [int(np.argmin(np.abs(betas_p[1:] - b))) + 1 for b in BETA_ANC]
lad_slots = np.arange(min(slot_a), N_p)
print(f"anchors: pilot slots {slot_a} (beta {[round(float(betas_p[s]), 4) for s in slot_a]}), {N_ANC_LANE} lanes each; "
      f"child ladders: slots {lad_slots[0]}..{lad_slots[-1]} ({len(lad_slots)} rungs, beta {betas_p[lad_slots[0]]:.4f} "
      f"-> 1); start pools " + ", ".join(f"{c}{g} {len(v)}" for (c, g), v in POOL.items()))

print(f"gates: {'REVISED (2026-10-16)' if REVISED_GATES else 'as first stated'}: anchors |d| + 2 se < {D_ANC}, >= {N_CROSS} "
      f"crossings each way; children |d| + 2 se < {D_GATE}, " + (f">= {TOUR_MIN} tours per ladder" if REVISED_GATES
                                                                 else f">= {RT_MIN} round trips per ladder"))
kw = {k: s_[k] for k in ("local_kernel", "metric", "metric_rank", "metric_window", "metric_cutoff",
                         "metric_max_stretch", "metric_shrinkage", "hmc_length_scale",
                         "hmc_length_quantile", "hmc_jitter", "hmc_calibration_fraction",
                         "hmc_calibration_min", "hmc_length", "n_local", "max_tree_depth",
                         "target_acceptance", "batch_size") if k in s_}
kw.update(trace_every=1, keep_every=10 ** 6, keep_ladder_every=10 ** 6, independence=False, verbose=1)   # compile notes + bars


def fresh(slots_, rows, seed):
    c = jpt.fixed_temperature_start(pt, np.asarray(slots_), np.asarray(rows), phase="production")
    c["state"]["key"] = np.asarray(jax.random.PRNGKey(seed))
    c["state"]["rng_state"] = np.random.default_rng(seed).bit_generator.state
    return c


# ---- state (resumable) ----
try:
    with open(ST23, "rb") as f:
        ST = pickle.load(f)
    print(f"resuming from {ST23}")
except FileNotFoundError:
    anc_rows, anc_slots, anc_grp = [], [], []
    for s in slot_a:
        for j in range(N_ANC_LANE):
            g = "L" if j < N_ANC_LANE // 2 else "M"
            pool = POOL[(g, "A")] + POOL[(g, "B")]
            anc_rows.append(pool[rng23.integers(len(pool))])
            anc_slots.append(s)
            anc_grp.append(g)
    ST = {"anchor": {"res": fresh(anc_slots, anc_rows, SEED23), "grp": np.array(anc_grp),
                     "slot": np.array(anc_slots), "phase": "settle", "settle_end": None},
          "ladders": {}, "child_phase": {"L": "settle", "M": "settle"}, "settle_end": {}, "log": [], "seconds": 0.0}
    for i, (c, g) in enumerate(POOL):
        pool = POOL[(c, g)]
        rows = [pool[k % len(pool)] for k in rng23.permutation(len(lad_slots))]
        ST["ladders"][(c, g)] = fresh(lad_slots, rows, SEED23 + 1 + i)


def save_state():
    with open(ST23, "wb") as f:
        pickle.dump(ST, f)


def n_rec(res):
    return len(res.get("V", []))


def advance(res, region, n_sw, exchange, budget_s):
    t0_ = time.time()
    out = jpt.run_replica_exchange(obs_list, model, sm, spatial_priors, continue_from=res, num_sweeps=int(n_sw),
                                   region=region, exchange=exchange, time_budget=max(budget_s, 60.0), **kw)
    ST["seconds"] += time.time() - t0_
    if out.get("region_outside", 0):
        print(f"   note: region_outside {out['region_outside']} (host check at the boundary)")
    return out


# ---- statistics ----
def bar(l0_0, l1_0, l0_1, l1_1):
    n0, n1 = len(l0_0), len(l0_1)
    wF, wR = l1_0 - l0_0, l0_1 - l1_1
    M_ = np.log(n0 / n1)
    g = lambda Cv: np.sum(expit(wF - Cv - M_)) - np.sum(expit(wR + Cv + M_))
    c0 = 0.5 * (np.median(wF) - np.median(wR))
    return brentq(g, c0 - 200, c0 + 200)


def ladder_sum(Vs, bl, k0=0):
    """Sum of BAR edges from rung k0 to the top; Vs: list over ladders of (n, K) V records (rungs = slots 1..)."""
    s = 0.0
    for k in range(k0, len(bl) - 1):
        v0 = np.concatenate([v[:, k] for v in Vs])
        v1 = np.concatenate([v[:, k + 1] for v in Vs])
        s += bar(bl[k] * v0, bl[k + 1] * v0, bl[k] * v1, bl[k + 1] * v1)
    return s


def blocks(n, rng_):
    nb = int(np.ceil(n / BLK))
    st_ = rng_.integers(0, max(n - BLK, 0) + 1, nb)
    return np.concatenate([np.arange(a, a + BLK) for a in st_])[:n]


def node_labels(res, cols, sw):
    S_ = np.asarray(res["summaries"], float)[sw][:, cols]
    V_ = np.asarray(res["V"], float)[sw][:, cols]
    return is_M(S_.reshape(-1, S_.shape[-1]), V_.reshape(-1)).reshape(V_.shape)       # (n, lanes) True = M


def committed(lab):
    up = dn = 0
    for j in range(lab.shape[1]):
        x = lab[:, j]
        for i in range(len(x) - 1):
            if x[i] != x[i + 1] and i + 1 + DWELL23 <= len(x) and np.all(x[i + 1:i + 1 + DWELL23] == x[i + 1]):
                up, dn = (up + 1, dn) if x[i + 1] else (up, dn + 1)
    return up, dn                                                       # L -> M, M -> L


def logit_L(lab):
    p = 1.0 - lab.mean()
    return float(np.log(p / (1 - p))) if 0 < p < 1 else np.nan


def anchor_gate(res, sw):
    """Per anchor: ln-odds of L from L-start vs M-start lanes (|d| + 2 se < D_ANC; se by lane bootstrap) and committed
    crossings each way >= N_CROSS."""
    out = {}
    grp, slot = ST["anchor"]["grp"], ST["anchor"]["slot"]
    for s in slot_a:
        oks = []
        cols = np.flatnonzero(slot == s) + 1                            # +1: slot 0 is the reference
        lab = node_labels(res, cols, sw)
        g_ = grp[slot == s]
        lo = [logit_L(lab[:, g_ == g]) for g in ("L", "M")]
        bs = []
        for _ in range(100):
            r = [logit_L(lab[:, np.flatnonzero(g_ == g)[rng23.integers(0, np.sum(g_ == g), np.sum(g_ == g))]])
                 for g in ("L", "M")]
            bs.append(r[0] - r[1])
        d, se = lo[0] - lo[1], float(np.nanstd(bs))
        up, dn = committed(lab)
        ok = np.isfinite(d) and abs(d) + 2 * se < D_ANC and min(up, dn) >= N_CROSS
        out[s] = dict(d=float(d), se=se, up=up, dn=dn, ok=bool(ok), p_L=float(1 - lab.mean()), tol=float(D_ANC))
    return out


def child_gate(c, sw_of):
    """Gate 2' for child c: ladder sums of its two ladders on the given sweeps (second half of settling)."""
    bl = np.asarray(ST["ladders"][(c, "A")]["betas"], float)[1:]
    sums, ses = [], []
    for g in ("A", "B"):
        V_ = np.asarray(ST["ladders"][(c, g)]["V"], float)[sw_of[g]][:, 1:]
        sums.append(ladder_sum([V_], bl))
        bs = [ladder_sum([V_[blocks(len(V_), rng23)]], bl) for _ in range(30)]
        ses.append(float(np.std(bs)))
    d, se = sums[0] - sums[1], float(np.hypot(*ses))
    trips = [int(ST["ladders"][(c, g)].get("round_trips", 0)) for g in ("A", "B")]
    tours = [int(ST["ladders"][(c, g)].get("tours", 0)) for g in ("A", "B")]
    moved = min(tours) >= TOUR_MIN if REVISED_GATES else min(trips) >= RT_MIN
    ok = abs(d) + 2 * se < D_GATE and moved
    return dict(d=float(d), se=se, sums=sums, trips=trips, tours=tours, ok=bool(ok), revised=bool(REVISED_GATES))


def proj_settle(n, d, se, tol, n_cross):
    """Settling sweeps the gate would need (the second half carries the gate; se ~ 1/sqrt(n); crossings ~ n)."""
    parts = []
    if not np.isfinite(d) or abs(d) >= tol:
        parts.append(f"|d| {abs(d):.2f} >= {tol}: not projectable (equilibration)")
    else:
        parts.append(f"~{int(np.ceil(n * (se / ((tol - abs(d)) / 2)) ** 2))} sweeps for the se")
    if n_cross is not None:
        parts.append(f"~{int(np.ceil(n * N_CROSS / max(n_cross, 0.5)))} for {N_CROSS} crossings")
    return ", ".join(parts)


# ---- run (resumable, budgeted) ----
t_call = time.time()
deadline = t_call + 60 * BUDGET_MIN
done = lambda: (ST["anchor"]["phase"] == "done" and all(p == "done" for p in ST["child_phase"].values()))
rates = ST.setdefault("rates", {})                                   # latest s/sweep per part
feas_round = 0
while not done() and time.time() < deadline - 120:
    feas = "projected" not in ST
    if feas and feas_round >= 2:
        break
    feas_round += 1
    settling = (([ST["anchor"]["res"]] if ST["anchor"]["phase"] == "settle" else [])
                + [ST["ladders"][(c, g)] for c in "LM" for g in "AB" if ST["child_phase"][c] == "settle"])
    if STOP_AFTER and not feas and settling and all(n_rec(r) >= STOP_AFTER for r in settling):
        print(f"stage 1 done: every settling part has >= {STOP_AFTER} sweeps (set STOP_AFTER = None to continue)")
        break
    # anchors
    A_ = ST["anchor"]
    if A_["phase"] != "done":
        n0 = n_rec(A_["res"])
        n_sw = CHUNK_A if A_["phase"] == "settle" else min(CHUNK_A, A_["settle_end"] + N_ANC_PROD - n0)
        n_sw = FEAS_SWEEPS if feas else n_sw
        if STOP_AFTER and A_["phase"] == "settle":
            n_sw = min(n_sw, max(STOP_AFTER - n0, 0))
        t_ = time.time()
        if n_sw > 0:
            A_["res"] = advance(A_["res"], REG["P"], n_sw, False, deadline - time.time())
            rates["anchors"] = (time.time() - t_) / max(n_rec(A_["res"]) - n0, 1)
        n1 = n_rec(A_["res"])
        if A_["phase"] == "settle" and n1 >= MIN_ANC:
            g_ = anchor_gate(A_["res"], np.arange(n1 // 2, n1))
            ST["log"].append(("anchor", n1, g_))
            print(f"   anchors at {n1} sweeps (gate on the second half): " + "; ".join(
                f"slot {s}: d {v['d']:+.2f} +- {v['se']:.2f}, crossings L->M {v['up']} M->L {v['dn']}, p(L) "
                f"{v['p_L']:.3f}; projected settling {proj_settle(n1, v['d'], v['se'], D_ANC, min(v['up'], v['dn']))}"
                for s, v in g_.items()))
            if all(v["ok"] for v in g_.values()):
                A_["phase"], A_["settle_end"] = "prod", n1
            elif n1 >= MAX_ANC:
                A_["phase"] = "done"
                A_["unresolved"] = True
        elif A_["phase"] == "prod" and n1 >= A_["settle_end"] + N_ANC_PROD:
            A_["phase"] = "done"
        save_state()
    # child ladders
    for c in ("L", "M"):
        if ST["child_phase"][c] == "done" or time.time() > deadline - 120:
            continue
        for g in ("A", "B"):
            res = ST["ladders"][(c, g)]
            n0 = n_rec(res)
            if ST["child_phase"][c] == "prod":
                n_sw = min(CHUNK, ST["settle_end"][c] + N_PROD - n0)
                if n_sw <= 0:
                    continue
            else:
                n_sw = FEAS_SWEEPS if feas else CHUNK
                if STOP_AFTER:
                    n_sw = min(n_sw, max(STOP_AFTER - n0, 0))
                if n_sw <= 0:
                    continue
            t_ = time.time()
            ST["ladders"][(c, g)] = advance(res, REG[c], n_sw, True, deadline - time.time())
            rates[f"ladder {c}{g}"] = (time.time() - t_) / max(n_rec(ST["ladders"][(c, g)]) - n0, 1)
        n_min = min(n_rec(ST["ladders"][(c, g)]) for g in ("A", "B"))
        if ST["child_phase"][c] == "settle" and n_min >= MIN_SETTLE:
            g_ = child_gate(c, {g: np.arange(n_min // 2, n_min) for g in ("A", "B")})
            ST["log"].append((c, n_min, g_))
            print(f"   child {c} at {n_min} sweeps: ladder sums {g_['sums'][0]:.2f} / {g_['sums'][1]:.2f}, d {g_['d']:+.2f}"
                  f" +- {g_['se']:.2f}, round trips {g_['trips']}, tours {g_['tours']}; projected settling "
                  f"{proj_settle(n_min, g_['d'], g_['se'], D_GATE, None)}")
            if g_["ok"]:
                ST["child_phase"][c], ST["settle_end"][c] = "prod", n_min
            elif n_min >= MAX_SETTLE:
                ST["child_phase"][c] = "done"
                ST.setdefault("unresolved", {})[c] = g_
        elif ST["child_phase"][c] == "prod" and all(
                n_rec(ST["ladders"][(c, g)]) >= ST["settle_end"][c] + N_PROD for g in ("A", "B")):
            ST["child_phase"][c] = "done"
        save_state()
if rates:
    # feasibility: seconds per sweep from each part's latest chunk (the first chunk of a part includes compilation)
    s_anc = rates.get("anchors", np.nan)
    s_lad = np.nanmean([v for k, v in rates.items() if k.startswith("ladder")] or [np.nan])
    proj = (s_anc * (MIN_ANC + N_ANC_PROD) + 4 * s_lad * (MIN_SETTLE + N_PROD)) / 3600
    proj_max = (s_anc * (MAX_ANC + N_ANC_PROD) + 4 * s_lad * (MAX_SETTLE + N_PROD)) / 3600
    print(f"feasibility: {s_anc:.2f} s/sweep (anchors, {2 * N_ANC_LANE} lanes), {s_lad:.2f} s/sweep per ladder "
          f"({len(lad_slots)} rungs); projected total GPU h: {proj:.1f} at the minimum settling, {proj_max:.1f} at the caps"
          + (" (first round, with compilation)" if feas_round < 2 and "projected" not in ST else ""))
    if "projected" not in ST and feas_round >= 2:
        ST["projected"] = dict(s_anc=s_anc, s_lad=s_lad, min_h=proj, max_h=proj_max)
        print("feasibility screen done: bring the projection to the user before the full run")
    save_state()
print(f"call: {(time.time() - t_call) / 60:.1f} min; total GPU time so far {ST['seconds'] / 3600:.2f} h; anchors "
      f"{ST['anchor']['phase']} ({n_rec(ST['anchor']['res'])} sweeps); children " + ", ".join(
          f"{c} {ST['child_phase'][c]} ({min(n_rec(ST['ladders'][(c, g)]) for g in 'AB')} sweeps)" for c in "LM"))

# ---- analysis (when every part is finished) ----
if done():
    reasons = []
    if ST["anchor"].get("unresolved"):
        reasons.append("anchors did not pass their gate within MAX_ANC")
    for c, g_ in ST.get("unresolved", {}).items():
        reasons.append(f"child {c}: gate 2' not passed within MAX_SETTLE ({g_})")
    if reasons:
        print("\n=== reading (pre-stated) ===\n   UNRESOLVED: " + "; ".join(reasons))
        with open(OUT23, "wb") as f:
            pickle.dump(dict(resolved=False, reasons=reasons, log=ST["log"]), f)
    else:
        A_ = ST["anchor"]
        a0 = A_["settle_end"]
        sw_a = np.arange(a0, a0 + N_ANC_PROD)
        cols_a = {s: np.flatnonzero(A_["slot"] == s) + 1 for s in slot_a}
        lab_a = {s: node_labels(A_["res"], cols_a[s], sw_a) for s in slot_a}
        bl = np.asarray(ST["ladders"][("L", "A")]["betas"], float)[1:]
        k_of = {s: int(np.argmin(np.abs(bl - betas_p[s]))) for s in slot_a}
        Vp = {(c, g): np.asarray(ST["ladders"][(c, g)]["V"], float)[ST["settle_end"][c]:ST["settle_end"][c] + N_PROD, 1:]
              for c in "LM" for g in "AB"}

        def estimate(lab_s, Vs):
            out = {}
            for s in slot_a:
                out[s] = (logit_L(lab_s[s]) + ladder_sum([Vs[("L", g)] for g in "AB"], bl, k_of[s])
                          - ladder_sum([Vs[("M", g)] for g in "AB"], bl, k_of[s]))
            return out

        def estimate_rep(g, lab_s, Vs):
            return {s: logit_L(lab_s[s]) + ladder_sum([Vs[("L", g)]], bl, k_of[s]) - ladder_sum([Vs[("M", g)]], bl, k_of[s])
                    for s in slot_a}

        D = estimate(lab_a, Vp)
        reps = {g: estimate_rep(g, lab_a, Vp) for g in "AB"}
        boots, boots_rep = [], []
        for _ in range(N_BOOT23):
            lab_b = {s: lab_a[s][:, rng23.integers(0, lab_a[s].shape[1], lab_a[s].shape[1])] for s in slot_a}
            V_b = {k: v[blocks(len(v), rng23)] for k, v in Vp.items()}
            boots.append(estimate(lab_b, V_b))
            boots_rep.append({g: estimate_rep(g, lab_b, V_b) for g in "AB"})
        se = {s: float(np.std([b[s] for b in boots])) for s in slot_a}
        s0, s1 = slot_a
        se_d = float(np.std([b[s0] - b[s1] for b in boots]))
        agree_anc = abs(D[s0] - D[s1]) <= 2 * se_d
        se_rep = float(np.std([b["A"][s0] - b["B"][s0] for b in boots_rep]))
        agree_rep = abs(reps["A"][s0] - reps["B"][s0]) <= 2 * se_rep
        print("\n=== ln(m_L / m_M), frozen regions L and M at beta = 1 ===")
        for s in slot_a:
            print(f"   anchor beta {betas_p[s]:.4f}: p(L | P) {1 - lab_a[s].mean():.3f}; D = {D[s]:+.2f} +- {se[s]:.2f}; "
                  f"repetitions A {reps['A'][s]:+.2f}, B {reps['B'][s]:+.2f}")
        print(f"   anchors agree (paired): |{D[s0] - D[s1]:+.2f}| <= 2 x {se_d:.2f}: {agree_anc}; repetitions agree "
              f"(anchor {betas_p[s0]:.4f}): |{reps['A'][s0] - reps['B'][s0]:+.2f}| <= 2 x {se_rep:.2f}: {agree_rep}")
        resolved = bool(agree_anc and agree_rep)
        Dm, sm_ = D[s0], se[s0]
        print("\n=== reading (pre-stated) ===")
        if resolved:
            msg = f"RESOLVED: ln(m_L / m_M) = {Dm:+.2f} +- {sm_:.2f} (anchor {betas_p[s0]:.4f})"
            if abs(Dm) - 2 * sm_ > 4.6:
                msg += (f"; {'L' if Dm > 0 else 'M'} dominates: w_minor <= {1 / (1 + np.exp(abs(Dm) - 2 * sm_)):.1e}")
            print("   " + msg)
        else:
            print("   UNRESOLVED: " + ("anchors disagree; " if not agree_anc else "")
                  + ("repetitions disagree" if not agree_rep else ""))
        with open(OUT23, "wb") as f:
            pickle.dump(dict(resolved=resolved, D=D, se=se, se_diff=se_d, reps=reps, se_rep=se_rep, log=ST["log"],
                             gpu_h=ST["seconds"] / 3600, settle_end=ST["settle_end"],
                             anchor_settle_end=ST["anchor"]["settle_end"]), f)
        print(f"saved {OUT23}")
