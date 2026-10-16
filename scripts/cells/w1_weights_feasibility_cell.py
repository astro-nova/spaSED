# === W1 (AGN host; CPU minutes + a few JAX evaluations): feasibility and cost of configuration weights by restricted ===
# === integration from the mixing temperature (no sampling)                                                          ===
# User decision (2026-10-15): computed configuration weights are acceptable when the configurations are discovered
# automatically (ladder / quench rule), not by multistart. Review proposal: anchor the weights at a hot rung beta0 where
# configurations switch freely (occupancy ratio), then integrate ln Z within each configuration's automatically defined
# region up to beta = 1 with region-restricted fixed-beta chains (BAR / MBAR between adjacent rungs), and later use the
# measured weights as a weight-preserving tilt in the NRPT ladder (beta = 1 untilted, so exact).
# Regions: the automatic quench rule's configurations = Voronoi cells of U4's cluster centres in its two-CV plane
# (summaries @ (w1, w2)), the same rule that labels L/M/H. Everything below is from stored records:
#   1. does the region classifier separate the benchmark branches? labels of the fold check's forward (L-branch) and
#      backward (H-branch) modes at each checkpoint (they share b; if they get the same label, a region contains both
#      branches and restricted chains inherit the slow mixing);
#   2. the anchor: per pilot rung, occupancy by region, label switches per recorded sweep, first-half vs second-half
#      occupancy (batch-means SE); candidate beta0 = the highest rung BELOW the front (user 4c; first version picked
#      0.0169, inside it) with every region >= MIN_COUNT records, halves within 2 SE and origin groups agreeing (origin =
#      the last ladder end a replica visited, from `identity`; not testable where only one group is present);
#   3. the rung requirement: per rung and region, mean and sd of V (= ln L: the pilot's reference is the exact prior);
#      BAR overlap needs sd(Delta beta * V) ~ 1, so n_rungs ~ integral of sd_A(V) d beta from beta0 to 1 (pooled sd where
#      a region is unoccupied, flagged);
#   4. the error and GPU cost: Var ln(Z_A / Z_B) ~ sum over the two regions of n_rungs * 2 tau / n_sweeps (+ the anchor
#      variance), for tau in TAUS and n_sweeps in SWEEPS; seconds per sweep scaled from G2a (44 fixed-beta lanes ~3 s).
# Reading: feasible if (1) separates the branches, (2) finds a beta0, and (4) reaches a sd <= TARGET_SD nats within
# MAX_HOURS of GPU at tau = 100; otherwise report which condition fails. A region-restriction option in the driver (lane
# density -inf outside the lane's Voronoi cell; exact for the restricted target) would be needed for the runs.
# Needs model (with the pilot's emulator), obs_list, sm, spatial_priors; pt_pilot_agn.pkl, c2c_agn_relax.pkl,
# u4_agn_plan.pkl, cb3a_agn_route.pkl. Saves w1_agn_feasibility.pkl.
import pickle, numpy as np, jax, jax.numpy as jnp
import spased.fitting.jax_pt as jpt
from spased.fitting.prior_draws import _as_prior_set
from spased.fitting.diagnostics import summary_matrix

assert TAG == "agn"
OCC_MIN, SWITCH_MIN, TARGET_SD, MAX_HOURS = 0.05, 0.02, 5.0, 3.0
TAUS, SWEEPS, SEC_PER_LANE_SWEEP, N_BATCH = (30, 100, 300), (250, 500, 1000), 3.0 / 44, 10
OUT12 = "w1_agn_feasibility.pkl"

with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pt = pickle.load(f)
with open("c2c_agn_relax.pkl", "rb") as f:
    C = pickle.load(f)
with open("u4_agn_plan.pkl", "rb") as f:
    P4 = pickle.load(f)
with open("cb3a_agn_route.pkl", "rb") as f:
    R6 = pickle.load(f)
Wcv, cen, route = np.stack([P4["w1"], P4["w2"]], axis=1), np.asarray(P4["clusters"]), list(P4["route"])
CN = {c: "LMHPQRS"[i] for i, c in enumerate(route)}
names_c = [CN.get(c, str(c)) for c in range(len(cen))]
label_of = lambda S: np.argmin((((S @ Wcv)[..., None, :] - cen) ** 2).sum(-1), axis=-1)
model.set_parameters(pt["theta_ref"])
A_sum, _ = summary_matrix(model)
print("pilot record keys: " + ", ".join(sorted(k for k in pt if not k.startswith("_")))[:400])

# ---- 1. does the classifier separate the benchmark branches? ----
pc = pt["preconditioners"][int(np.asarray(C["band_of_slot"])[1])]
lp, con, _ = model.build_log_posterior_fn(
    obs_list, sm, spatial_priors=_as_prior_set(spatial_priors), mass_chol=pc.get("mass_chol"),
    shared_coupling=pc.get("shared_coupling"), coarse_correction=pc.get("coarse_correction"),
    amplitude_map=pc.get("amplitude_map"), u_ref="init")
sg0, U0, s0 = (np.asarray(C["state"]["metric"][k], np.float32)[1] for k in ("sig", "U", "s"))
fwd0, _ = jpt._metric_maps(jnp.asarray(sg0), jnp.asarray(U0), jnp.asarray(s0))
th_of = jax.jit(lambda z: con(fwd0(z)))
MZ = R6["modes_z"]
print("\n=== 1. region labels of the fold-check branch modes (forward = L-branch, backward = H-branch) ===")
sep_ok = []
for c in R6["settings"]["CHECK"]:
    zf, zb = MZ["forward"].get(round(c, 6)), MZ["backward"].get(round(c, 6))
    if zf is None or zb is None:
        continue
    Sf = np.asarray(th_of(jnp.asarray(zf, jnp.float32)), float) @ A_sum
    Sb = np.asarray(th_of(jnp.asarray(zb, jnp.float32)), float) @ A_sum
    lf, lb = int(label_of(Sf)), int(label_of(Sb))
    sep_ok.append(lf != lb)
    print(f"   t = {c:.2f}: forward {names_c[lf]}, backward {names_c[lb]}; CV forward {np.round(Sf @ Wcv, 1).tolist()}, "
          f"backward {np.round(Sb @ Wcv, 1).tolist()}")
branches_separated = all(sep_ok)
print(f"   branches separated by the region classifier at every checkpoint: {branches_separated} "
      f"({sum(sep_ok)} of {len(sep_ok)})")

# ---- 2./3. the pilot ladder: occupancy, switching and V by rung and region ----
betas = np.asarray(pt["betas"], float)
V = np.asarray(pt["V"], float)                                           # (n_sweeps, N)
if "summaries" in pt and len(pt["summaries"]):
    S = np.asarray(pt["summaries"], float)                               # (n_rec, N, J)
    rec_sweeps = np.asarray(pt.get("summary_sweeps", np.arange(len(S))), int)
else:
    TH = np.asarray(pt["ladder_samples"], float)                         # (n_rec, N, ndim)
    S = TH @ A_sum
    rec_sweeps = np.asarray(pt.get("ladder_sweeps", np.arange(len(TH))), int)
lab = label_of(S)                                                        # (n_rec, N)
Vr = V[np.clip(rec_sweeps, 0, len(V) - 1)]
n_rec, N = lab.shape
nr = len(cen)
print(f"\n=== 2./3. pilot ladder: {N} rungs, {n_rec} recorded sweeps; occupancy, switches, V by region ===")
rows = []
for k in range(N):
    l_k, v_k = lab[:, k], Vr[:, k]
    occ = np.bincount(l_k, minlength=nr) / n_rec
    h = n_rec // 2
    o1, o2 = np.bincount(l_k[:h], minlength=nr) / max(h, 1), np.bincount(l_k[h:], minlength=nr) / max(n_rec - h, 1)
    bm = np.array_split(np.arange(n_rec), N_BATCH)
    occ_b = np.array([np.bincount(l_k[b], minlength=nr) / len(b) for b in bm])
    se = occ_b.std(0, ddof=1) / np.sqrt(N_BATCH)
    switch = float(np.mean(l_k[1:] != l_k[:-1])) if n_rec > 1 else 0.0
    stats = {r: (float(v_k[l_k == r].mean()), float(v_k[l_k == r].std())) if np.sum(l_k == r) > 2 else None
             for r in range(nr)}
    rows.append(dict(beta=betas[k], occ=occ, se=se, halves_ok=bool(np.all(np.abs(o1 - o2) <= 2 * np.sqrt(2) * se + 1e-9)),
                     switch=switch, V_sd_pooled=float(v_k.std()), stats=stats))
for r in rows[::max(1, N // 24)] + [rows[-1]]:
    print(f"   beta {r['beta']:.4f}: occupancy " + ", ".join(f"{names_c[i]} {r['occ'][i]:.2f}" for i in range(nr))
          + f"; switches/rec {r['switch']:.3f}; halves agree {r['halves_ok']}; sd V pooled {r['V_sd_pooled']:.1f}")
# anchor rule (user, 2026-10-15, 4c): beta0 BELOW the front (where the configuration axis collapses, A3f ~0.018) and
# where origin memory is gone: occupancy must agree across time halves AND across origin groups (the last ladder end each
# replica visited, tracked from `identity`); regions need >= MIN_COUNT records (the anchor variance covers small ones)
MIN_COUNT = 20
dmax = np.array([0.0] + [float(np.max(np.abs(rows[k]["occ"] - rows[k - 1]["occ"]))) for k in range(1, N)])
k_front = int(np.argmax(dmax))
k_lo = k_front
while k_lo > 0 and dmax[k_lo] > 0.05:
    k_lo -= 1
print(f"   front: largest occupancy change per rung {dmax[k_front]:.2f} at beta {betas[k_front]:.4f}; front starts below "
      f"beta {betas[k_lo]:.4f}")
ident = np.asarray(pt["identity"], int)                                 # (n_sweeps, N): replica at each slot
last_end = np.full(int(ident.max()) + 1, -1)
origin = np.full((len(ident), N), -1)
for s_ in range(len(ident)):
    last_end[ident[s_, 0]], last_end[ident[s_, -1]] = 0, 1              # 0 = reference end, 1 = beta = 1 end
    origin[s_] = last_end[ident[s_]]
org = origin[np.clip(rec_sweeps, 0, len(origin) - 1)]                   # (n_rec, N)
cands = []
for k in range(k_lo):
    r = rows[k]
    counts = np.bincount(lab[:, k], minlength=nr)
    o_ok, o_note = True, "one origin group only (not testable)"
    groups = [g for g in (0, 1) if np.sum(org[:, k] == g) >= MIN_COUNT]
    if len(groups) == 2:
        oc = [np.bincount(lab[org[:, k] == g, k], minlength=nr) / np.sum(org[:, k] == g) for g in groups]
        o_ok = bool(np.all(np.abs(oc[0] - oc[1]) <= 3 * np.sqrt(2) * r["se"] + 1e-9))
        o_note = "origin groups " + ("agree" if o_ok else "DISAGREE")
    r["origin_ok"], r["origin_note"] = o_ok, o_note
    if np.all(counts >= MIN_COUNT) and r["halves_ok"] and o_ok:
        cands.append(r)
for r in rows[max(0, k_lo - 6):k_lo]:
    print(f"   below the front, beta {r['beta']:.4f}: occupancy " + ", ".join(f"{names_c[i]} {r['occ'][i]:.3f}" for i in range(nr))
          + f"; halves agree {r['halves_ok']}; {r.get('origin_note', '')}")
beta0 = max(r["beta"] for r in cands) if cands else None
print(f"   candidate beta0 (below the front; every region >= {MIN_COUNT} records; halves and origin groups agree): {beta0}")

# ---- rung requirement and anchor variance ----
res12 = {"branches_separated": branches_separated, "rows": rows, "beta0": beta0, "names": names_c}
if beta0 is not None:
    r0 = next(r for r in rows if r["beta"] == beta0)
    up = sorted([r for r in rows if r["beta"] >= beta0], key=lambda r: r["beta"])
    bb = np.array([r["beta"] for r in up])
    n_rungs, flagged = {}, {}
    for i in range(nr):
        sd = np.array([r["stats"][i][1] if r["stats"][i] is not None else r["V_sd_pooled"] for r in up])
        flagged[names_c[i]] = int(sum(r["stats"][i] is None for r in up))
        n_rungs[names_c[i]] = float(np.trapz(sd, bb)) if len(bb) > 1 else 1.0
    anc_var = {names_c[i]: float((r0["se"][i] / max(r0["occ"][i], 1e-9)) ** 2) for i in range(nr)}
    print(f"\n=== rung requirement from beta0 = {beta0:.4f} to 1 (integral of sd(V) d beta; BAR overlap ~1 per rung) ===")
    for i in range(nr):
        print(f"   {names_c[i]}: ~{n_rungs[names_c[i]]:.0f} rungs (pooled sd used at {flagged[names_c[i]]} of {len(up)} "
              f"pilot rungs); anchor var of ln occupancy {anc_var[names_c[i]]:.3g}")
    # ---- 4. error and cost table for each pair of regions ----
    print("\n=== 4. sd of ln(Z_A / Z_B) [nats] and GPU hours (one chain per rung; lanes = sum of both regions' rungs) ===")
    table = {}
    for i in range(nr):
        for j in range(i + 1, nr):
            a, b = names_c[i], names_c[j]
            lanes = int(np.ceil(n_rungs[a]) + np.ceil(n_rungs[b]))
            for tau in TAUS:
                for ns in SWEEPS:
                    var = (n_rungs[a] + n_rungs[b]) * 2 * tau / ns + anc_var[a] + anc_var[b]
                    hours = (ns * lanes * SEC_PER_LANE_SWEEP + 300) / 3600
                    table[(a, b, tau, ns)] = (float(np.sqrt(var)), float(hours))
            print(f"   {a} vs {b} ({lanes} lanes): " + "; ".join(
                f"tau {tau}: " + ", ".join(f"{ns} sw {table[(a, b, tau, ns)][0]:.1f} nat / {table[(a, b, tau, ns)][1]:.1f} h"
                                         for ns in SWEEPS) for tau in TAUS))
    res12.update(n_rungs=n_rungs, anchor_var=anc_var, table=table)
    ok_cost = any(table[k][0] <= TARGET_SD and table[k][1] <= MAX_HOURS for k in table if k[2] == 100)
else:
    ok_cost = False
print(f"\n=== reading ===\n   branches separated {branches_separated}; beta0 found {beta0 is not None}; sd <= {TARGET_SD} nats "
      f"within {MAX_HOURS} GPU h at tau 100: {ok_cost} -> {'FEASIBLE' if branches_separated and beta0 is not None and ok_cost else 'NOT YET: see the failing condition'}")
res12["feasible"] = bool(branches_separated and beta0 is not None and ok_cost)
with open(OUT12, "wb") as f:
    pickle.dump(res12, f)
print(f"saved {OUT12}")
