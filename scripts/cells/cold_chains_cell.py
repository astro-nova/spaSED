# Untempered control (review 2026-11-19; todo/nrpt_shared_kernel.md D6): independent chains at beta = 1 with the
# shared physical kernel and a per-chain M1 metric (no shear), from stage 3's dispersed starts. Does tempering earn its
# cost with this kernel? Read: agreement of galaxy-wide / regional summaries across starts (chains that each mix fast
# but sit in different regions => the metric fixed local sampling, global exploration still open), residual drift,
# ESS per total hour (adaptation included). Agreement is evidence, not proof of completeness; starts are not weights.
# History to read it against: the historical TNG fit had two beta = 1 regions (A tage ~1.5 / dust2 ~2; B tage ~7.8 /
# dust2 ~0.3, physical lnP +1500 better), crossings A -> B only (history §3.2); a later batched run from 4 optima found
# one region at beta = 1 (R-hat 1.05, §3.3). Not a gate for global exploration (CLAUDE.md).
#
# Needs: the notebook setup + stages 1-3 (`initial`, `model`, `config`, WORKDIR) and smc_standalone_toy_cell.py [S0]
# (`target`, any VARIANT; nothing of SMC's runs is used). GPU. [C1] resumes from WORKDIR/cold_m1.pkl.
#
# Method (no new sampler framework; the kernel's own pieces):
# - chains: stage 3's starts (initial.starts, distinct optima of the multistart; highest posterior last), repeated
#   cyclically to fill one batch of C_CHAINS (chains from the same start differ by their random streams);
# - kernel: physical_kernel.make_affine_kernel(per_chain_metric=True) with the scalable M1 operations, collision cap C_CAP;
# - warmup: rounds r = 1..C_ROUNDS of 2^r transitions (Syed et al.'s doubling). First half of a round: pilot transitions
#   (eps ~ U(0, eps_max), L ~ U{1..L_max}; round 1 the published eps_initial / L_max_initial), scored pooled over the
#   chains (each chain has its own metric, so z units are comparable) by SMC-S's pretune_update (Buchholz et al.) and
#   the pilot-divergence step limit; second half: tuned transitions from that categorical distribution. After each
#   round every chain's metric is rebuilt from its own tuned-half states (kept if their collective covariance is not
#   numerically positive definite). Round 0's metric: at the chain's start, with the collective covariance
#   (U^T H0 U)^-1 (H0 = continuity + Gauss-Newton at beta = 1, U the uniform-shift directions: the curvature along
#   the collective directions, a conditional and so a narrow scale; replaced from samples after the first rounds);
# - production: everything frozen, transitions until the call's cap or C_PROD; per-sweep summaries recorded.
# The checkpoint stores what rebuilds each metric (its states or start), not the ~290 MB factors.
import os, time, pickle
import numpy as np
import jax, jax.numpy as jnp
from tqdm.auto import tqdm
from spased.dev import smc_mutation as sm
from spased.dev import physical_kernel as pk
from spased.dev import scalable_metric as smet

# %% [C0] setup (GPU, minutes: one M1 build per chain at its start)
C_PATH = os.path.join(WORKDIR, "cold_m1.pkl")
C_CHAINS = 16          # chains (memory: ~0.3 GB of M1 per chain on TNG, mostly two dense coarse factors)
C_GROUP = 4            # chains per kernel call / stacked metric block (memory only: smaller contiguous blocks)
C_CAP = 7              # D4 proposal (collision cap per drift: ~1 gradient of reflections on TNG); user to confirm
C_ROUNDS = 7           # warmup rounds 2^1..2^7 = 254 transitions (a cost setting; user to confirm)
C_PROD = 2000          # production transitions at most (the call's time cap usually binds first)
C_SEED = int(config.seed if hasattr(config, "seed") else config.basic.seed)   # FitConfig or the six-stage config
S_c = sm.SMCSettings(coordinates="physical_reflective", metric="affine_scalable", scalable_kind="m1",
                     chain_length_monitor="V+collective+regions", max_collisions=C_CAP,
                     step_limit="pilot_divergence")      # carries the published pretuning defaults only
space_c = sm._space(target, False)
st_c = space_c["metric_parts"]["structure"]
kern_c = pk.make_affine_kernel(space_c, S_c.divergence_threshold, C_CAP, per_chain_metric=True,
                               ops_fn=smet.make_structured_ops(st_c, "m1", 2))
starts_c = np.asarray(initial.starts, np.float32)
chain_start = np.arange(C_CHAINS) % len(starts_c)
Cmat = sm._collective_matrix(target)                  # theta -> galaxy-wide coordinates
print(f"[C0] {len(starts_c)} stage-3 starts -> {C_CHAINS} chains (start of each: {chain_start.tolist()}); "
      f"ndim {target['ndim']}; collective {target['collective']['names']}; regions {target['summary_names']}")


def gpu_gb():
    """(in use, limit) of the first device in GB (None when the backend reports no statistics)."""
    ms = jax.devices()[0].memory_stats() or {}
    return (ms.get("bytes_in_use", 0) / 1e9, ms.get("bytes_limit", 0) / 1e9) if ms else (None, None)


print(f"[C0] device memory in use / limit (GB): {gpu_gb()}; the stacked M1 metrics need ~0.29 GB per chain on TNG "
      f"(~{0.29 * C_CHAINS:.1f} GB for {C_CHAINS} chains) plus the builds' and the kernel's working memory")


def metric_at_start(theta0):
    """Round-0 metric at a start: collective covariance (U^T H0 U)^-1 from H0 at theta0 (beta = 1)."""
    c0 = np.asarray(theta0, np.float64)
    k = len(st_c["shared_idx"]) + st_c["n_b"]
    _, _, parts = smet.build_structured_metric(space_c, None, None, 1.0, kind="m1", moments=(c0, np.eye(k)),
                                               return_parts=True, map_batch=S_c.batch_size)
    Dc = np.asarray(parts["Dc"], np.float64)                       # (k, d): shared values, grid means
    U = Dc.T / np.sum(Dc * Dc, axis=1)[None, :]                    # uniform shifts: Dc U = I
    HU = np.stack([np.asarray(parts["h0"](jnp.asarray(U[:, j], jnp.float32)), np.float64) for j in range(k)], 1)
    Hc = U.T @ HU
    Ca0 = np.linalg.inv(0.5 * (Hc + Hc.T))
    return smet.build_structured_metric(space_c, None, None, 1.0, kind="m1", moments=(c0, Ca0),
                                        map_batch=S_c.batch_size)


def metric_from_states(X):
    return smet.build_structured_metric(space_c, np.asarray(X, np.float32), np.ones(len(X)), 1.0, kind="m1",
                                        map_batch=S_c.batch_size)


def build_metrics(src, fallback=None):
    """Per-chain metrics from their sources (('start', theta) or ('states', X)), stacked on the device. With
    ``fallback`` (the previous sources): a chain whose states give no numerically positive-definite collective
    covariance (SMCStop in the build) keeps its previous source. Returns (stacked M, c, infos, sources used, kept)."""
    Ms, cs, infos, used, kept = [], [], [], [], 0
    for i, (kind_, X) in enumerate(tqdm(src, desc="[C] M1 builds")):
        try:
            (M, c, _), info = metric_at_start(X) if kind_ == "start" else metric_from_states(X)
            used.append((kind_, X))
        except sm.SMCStop:
            if fallback is None:
                raise
            kind_, X = fallback[i]
            (M, c, _), info = metric_at_start(X) if kind_ == "start" else metric_from_states(X)
            used.append((kind_, X))
            kept += 1
        Ms.append({k_: np.asarray(v, np.float32) for k_, v in M.items()})
        cs.append(np.asarray(c, np.float32))
        infos.append(info)
    need = sum(m[k_].nbytes for m in Ms for k_ in m) / 1e9
    print(f"[C] stacking {len(Ms)} metrics in groups of {C_GROUP}: {need:.2f} GB; device in use / limit (GB) "
          f"{gpu_gb()}")
    groups = []
    for g0 in range(0, len(Ms), C_GROUP):
        gm = Ms[g0:g0 + C_GROUP]
        groups.append(({k_: jnp.asarray(np.stack([m[k_] for m in gm])) for k_ in gm[0]},
                       jnp.asarray(np.stack(cs[g0:g0 + C_GROUP]))))
    return groups, None, infos, used, kept


def keys_c(tag, j):
    base = jax.random.fold_in(jax.random.PRNGKey(C_SEED), tag * 1_000_000 + j)
    return jax.vmap(lambda i: jax.random.fold_in(base, i))(jnp.arange(C_CHAINS))


def transition(th, eps, L, keys, groups, _unused=None):
    """One transition of every chain, one kernel call per group of C_GROUP chains (each with its own L_cap)."""
    th, eps, L = np.asarray(th, np.float32), np.asarray(eps, np.float32), np.asarray(L, np.int32)
    outs = []
    for gi, (Mg, cg) in enumerate(groups):
        sl = slice(gi * C_GROUP, gi * C_GROUP + len(cg))
        out = kern_c(keys[sl], jnp.asarray(th[sl]), jnp.asarray(eps[sl]), jnp.asarray(L[sl]),
                     jnp.int32(int(np.max(L[sl]))), jnp.float32(1.0), Mg, cg, jnp.zeros(1, jnp.float32))
        outs.append([np.asarray(o) for o in out])
    return [np.concatenate([o[k] for o in outs]) for k in range(len(outs[0]))]


def summaries(th):
    th = np.asarray(th, np.float64)
    S = sm._summaries(target, th)
    return np.concatenate([th @ Cmat, np.asarray(S, np.float64)], axis=1) if S is not None else th @ Cmat


SUMM_NAMES = [f"mean {n}" for n in target["collective"]["names"]] + list(target["summary_names"] or [])


# %% [C1] warmup + production (GPU; resumable; set C1_CAP_H, the wall cap of this call)
C1_CAP_H = None
assert C1_CAP_H is not None, "set C1_CAP_H (hours for this call)"
t_call = time.time()
if os.path.exists(C_PATH):
    cs_ = pickle.load(open(C_PATH, "rb"))
else:
    cs_ = {"th": starts_c[chain_start].copy(), "src": [("start", starts_c[i]) for i in chain_start],
           "round": 0, "eps_max": float(S_c.epsilon_initial), "L_max": int(S_c.L_max_initial), "dist": None,
           "rounds": [], "prod": {"S": [], "V": [], "acc": [], "ediv": [], "cap": [], "coll": [], "maxd": []},
           "j": 0, "seconds": 0.0, "seconds_builds": 0.0}
t_mark = [time.time()]                    # cs_["seconds"]: all work of every call (builds included)
t0 = time.time()
Mst = cst = None                          # release a previous call's metrics before building (device memory)
Mst, cst, _, _, _ = build_metrics(cs_["src"])                         # the current metrics (rebuilt on resume)
cs_["seconds_builds"] += time.time() - t0


def save():
    cs_["seconds"] += time.time() - t_mark[0]
    t_mark[0] = time.time()
    pickle.dump(cs_, open(C_PATH + ".tmp", "wb"), protocol=4)
    os.replace(C_PATH + ".tmp", C_PATH)


deadline = t_call + 3600 * C1_CAP_H
th = cs_["th"]
while cs_["round"] < C_ROUNDS and time.time() < deadline:                # ---- warmup rounds
    r = cs_["round"] + 1
    n_r = 2 ** r
    n_pil = n_r // 2
    rng = np.random.default_rng([C_SEED, 7, r])
    P = {"eps": [], "L": [], "dH": [], "acc": [], "j2": [], "ediv": []}
    for j in tqdm(range(n_pil), desc=f"[C1] round {r}: pilot"):
        eps = rng.uniform(0.0, cs_["eps_max"], C_CHAINS)
        L = rng.integers(1, cs_["L_max"] + 1, C_CHAINS)
        out = transition(th, eps, L, keys_c(r, j), Mst, cst)
        th = out[0]
        for k_, v in (("eps", eps), ("L", L), ("dH", out[2]), ("acc", out[3]), ("j2", out[4]),
                      ("ediv", pk.energy_divergent(out))):
            P[k_].append(np.asarray(v))
    P = {k_: np.concatenate(v) for k_, v in P.items()}
    dist, pr = sm.pretune_update(P["eps"], P["L"], P["dH"], P["acc"], P["j2"], cs_["L_max"], S_c)
    eps_s = sm.pilot_step_limit(P["eps"], P["ediv"].astype(bool))
    if eps_s is not None:
        dist = sm.limit_step_distribution(dist, eps_s)
    tuned = [[] for _ in range(C_CHAINS)]
    acc_t = []
    for j in tqdm(range(n_r - n_pil), desc=f"[C1] round {r}: tuned"):
        idx = rng.choice(len(dist["p"]), size=C_CHAINS, p=dist["p"])
        out = transition(th, dist["eps"][idx], dist["L"][idx], keys_c(r, 10_000 + j), Mst, cst)
        th = out[0]
        acc_t.append(out[5].astype(float))
        for i in range(C_CHAINS):
            tuned[i].append(th[i].copy())
    t0 = time.time()
    Mst = cst = None                      # the old stacked metrics off the device before the new ones are stacked
    Mst, cst, infos, cs_["src"], kept = build_metrics([("states", np.stack(tuned[i])) for i in range(C_CHAINS)],
                                                      fallback=cs_["src"])
    cs_["seconds_builds"] += time.time() - t0
    cs_.update(th=th, round=r, eps_max=float(pr["eps_next"]), L_max=int(pr["L_max_next"]), dist=dist)
    cs_["rounds"].append({"round": r, "pilot_acceptance": float(np.mean(P["acc"])),
                          "pilot_energy_div": int(P["ediv"].sum()), "step_limit": eps_s,
                          "selected_mean_eps": float(dist["p"] @ dist["eps"]),
                          "selected_mean_L": float(dist["p"] @ dist["L"]),
                          "tuned_acceptance_per_chain": np.mean(acc_t, axis=0).round(2).tolist(),
                          "metrics_kept": kept,
                          "kappa_ritz": [((inf.get("decoupling") or {}).get("kappa_ritz")) for inf in infos]})
    save()
    rr = cs_["rounds"][-1]
    print(f"[C1] round {r} ({n_r} transitions): pilot acc {rr['pilot_acceptance']:.2f}, energy div "
          f"{rr['pilot_energy_div']}, step limit {eps_s}, selected mean eps {rr['selected_mean_eps']:.3g}, "
          f"L {rr['selected_mean_L']:.1f}; tuned acceptance per chain {rr['tuned_acceptance_per_chain']}; "
          f"metrics kept {kept}")
if cs_["round"] >= C_ROUNDS:                                             # ---- production (frozen)
    dist = cs_["dist"]
    pr_ = cs_["prod"]
    bar = tqdm(total=C_PROD, initial=cs_["j"], desc="[C1] production")
    while cs_["j"] < C_PROD and time.time() < deadline:
        j = cs_["j"]
        rng = np.random.default_rng([C_SEED, 8, j])
        idx = rng.choice(len(dist["p"]), size=C_CHAINS, p=dist["p"])
        out = transition(th, dist["eps"][idx], dist["L"][idx], keys_c(99, j), Mst, cst)
        th = out[0]
        pr_["S"].append(summaries(th).astype(np.float32))
        pr_["V"].append(out[1].astype(np.float64))
        pr_["acc"].append(out[5].astype(bool))
        pr_["ediv"].append(pk.energy_divergent(out))
        pr_["cap"].append(out[10].astype(bool))
        pr_["coll"].append(out[7].astype(np.int32))
        pr_["maxd"].append(out[9].astype(np.int32))
        cs_["j"] = j + 1
        cs_["th"] = th
        bar.update(1)
        if cs_["j"] % 50 == 0:
            save()
    bar.close()
    save()
print(f"[C1] round {cs_['round']} / {C_ROUNDS}, production {cs_['j']} / {C_PROD}; work {cs_['seconds'] / 3600:.2f} h "
      f"(metric builds {cs_['seconds_builds'] / 60:.1f} min)")

# %% [C2] reading (CPU): agreement across starts, drift, ESS per total hour
pr_ = cs_["prod"]
assert len(pr_["S"]) >= 20, "run [C1] into production first"
S_ = np.stack(pr_["S"], axis=1).astype(np.float64)                   # (chains, sweeps, n_summ)
V_ = np.stack(pr_["V"], axis=1)
n_p = S_.shape[1]
hrs = cs_["seconds"] / 3600
print(f"production {n_p} transitions x {C_CHAINS} chains; total work {hrs:.2f} h incl. warmup and builds; "
      f"acceptance {np.mean(pr_['acc']):.2f}, energy div {np.mean(pr_['ediv']):.2%}, cap {np.mean(pr_['cap']):.2%}, "
      f"collisions {np.mean(pr_['coll']):.1f} / transition (max per drift {int(np.max(pr_['maxd']))})")
print(f"per-chain acceptance {np.mean(pr_['acc'], axis=0).round(2).tolist()}")
from spased.fitting.diagnostics import split_rhat
print(f"{'summary':22s} {'tau':>6s} {'ESS/h':>8s} {'R-hat':>6s} {'drift':>6s}  per-start means (sd units of the pooled sd)")
names_ = ["V"] + SUMM_NAMES
for q, nm in enumerate(names_):
    X = V_ if q == 0 else S_[:, :, q - 1]
    sd = X.std()
    tau = sm.tau_geyer_ims(X)
    ess = C_CHAINS * n_p / (2 * tau) if np.isfinite(tau) and tau > 0 else np.nan
    h = n_p // 2
    drift = np.max(np.abs(X[:, h:].mean(1) - X[:, :h].mean(1))) / sd if sd > 0 else np.nan
    by_start = [X[chain_start == s_].mean() for s_ in range(len(starts_c))]
    z = (np.array(by_start) - X.mean()) / sd if sd > 0 else np.full(len(by_start), np.nan)
    print(f"{nm:22s} {tau:6.1f} {ess / hrs:8.1f} {split_rhat(X):6.3f} {drift:6.2f}  {np.round(z, 2).tolist()}")
