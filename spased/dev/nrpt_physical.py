"""
nrpt_physical.py -- non-reversible parallel tempering with the shared physical kernel (development).

Design and decisions: ``todo/nrpt_shared_kernel.md`` (D1-D5 by the user 2026-11-19, reviewed). Its own driver: not the
production replica exchange (``spased.fitting.jax_pt``) and none of its tuned settings or ladders; nothing from the SMC
runs. Shared low-level pieces only: the target (``smc_mutation.scene_target`` / ``make_target``), the physical kernel
(``physical_kernel.make_affine_kernel`` with per-chain metric and beta), the scalable metric
(``scalable_metric.build_structured_metric``), Buchholz et al.'s pilot rule (``smc_mutation.pretune_update`` and the
pilot step limit) and NRPT's ladder helpers (``jax_pt._first_ladder``, ``_respace_ladder``, ``_nearest_slots``: Syed et
al.'s algorithm).

- **Rung 0 (beta = 0):** a fresh exact draw of q every sweep (an exact transition for pi_0 = q).
- **Rungs k >= 1:** one transition per sweep of the reflective HMC in physical coordinates with the rung's metric
  slot (D1: one M1 per rung; or, with ``metric_bands``, one per band of adjacent rungs built at its middle rung) and
  randomized (eps, L) from the rung's own distribution (D2). Slots are resident on the device (or copied from the host
  per batch); each sweep's batches are the rungs sorted by L (exact: every rung keeps its own key, eps, L and metric).
- **Swaps:** deterministic even-odd (DEO; even pairs on even sweeps), acceptance min(1, exp((b_{k+1} - b_k)(V_k -
  V_{k+1}))); the pair rejection is estimated by 1 - mean acceptance probability.
- **Warmup:** rounds r = 1..n_rounds of 2^r sweeps (Syed et al.'s doubling). First half: pilot transitions (eps ~
  U(0, eps_max), L ~ U{1..L_max}, per rung; round 1 the published epsilon_initial / L_max_initial); second half:
  tuned transitions from the rung's categorical distribution (Buchholz et al.'s scores, the pilot-divergence step
  limit). At the round's end, from its tuned half: Lambda = sum of pair rejections, N = ceil(2 Lambda) + 1 (D3,
  Syed et al. via the Pigeons.jl docs), the ladder respaced to equal rejection, each rung's metric rebuilt from the
  states its source rung held (kept when they give no positive-definite collective covariance), states and tuning
  carried to the new rungs by nearest beta.
- **Production:** everything frozen; per sweep V, swap acceptance, local acceptance, numerical rejections, collisions,
  replica indices (round trips), every rung's summaries; the cold state every ``keep_every`` sweeps.
- **Stop / resume:** a wall budget per call, checked before every sweep; checkpoints at round ends, every
  ``checkpoint_every`` production sweeps and on stop. Random streams are counter-based (seed, round, sweep, purpose),
  so a resumed run continues exactly. Metrics are rebuilt from their sources on resume (not pickled: ~0.3 GB each).
"""

import dataclasses
import os
import pickle
import time
from typing import Optional

import numpy as np
import jax
import jax.numpy as jnp

from ..utils.jax_dtype import float_dtype as _float_dtype
from . import physical_kernel as pk
from .jax_smc2 import SMCStop

__all__ = ["NRPTSettings", "run_nrpt", "load_checkpoint", "nrpt_report", "round_trips", "VERSION"]

VERSION = "2026-11-20a"     # metric slots (per rung or bands), resident, L-sorted batches

_R_REF, _R_INIT, _R_PILOT, _R_TUNED, _R_SWAP, _R_PROD = range(6)


@dataclasses.dataclass
class NRPTSettings:
    """Settings and their sources (todo/nrpt_shared_kernel.md).

    ``n_rounds`` 10 and ``n_chains_initial`` 10: the Pigeons.jl defaults (to be confirmed by the user); the ladder size
    adapts from the second round (D3). ``n_production``: frozen sweeps after warmup (None: 2^n_rounds, the length of
    one more round). ``n_reference``: exact prior draws for the first ladder (its hot rungs and their first metrics;
    initial schedule only). ``max_collisions``: the per-drift cap (D4; 7 proposed, about one gradient of reflections on
    TNG). ``kind`` / ``patch``: the scalable metric (M1; patch 2 the finest, larger only for memory). The pilot rule's
    defaults are Buchholz et al.'s (``smc_mutation.SMCSettings``). ``batch_size``: rungs per kernel call (memory /
    speed). ``resident``: every metric slot stacked on the device once per round and each sweep's batches formed by
    sorting the rungs by L (less lockstep waste); False: metrics stay on the host and are copied per batch.
    ``metric_bands``: None = one metric per rung (D1); an int K = K metrics, each shared by a band of adjacent rungs
    (equal-size groups; the rungs are equally spaced in swap rejection, so each band covers the same part of Lambda)
    and built at the band's middle rung from that rung's own states (user, 2026-11-20: an option against memory;
    each rung keeps its own eps / L). ``rungs_per_band``: the same with the band size fixed instead of the number
    of bands (K = ceil((N - 1) / rungs_per_band) as N adapts; user 2026-11-20: "every 3 rungs share a metric"). At
    most one of the two. Memory / build-time settings, not statistical ones."""
    n_rounds: int = 10
    n_chains_initial: int = 10
    n_production: Optional[int] = None
    n_reference: int = 1024
    max_collisions: Optional[int] = 7
    kind: str = "m1"
    patch: int = 2
    batch_size: int = 16
    resident: bool = True
    metric_bands: Optional[int] = None
    rungs_per_band: Optional[int] = None
    keep_every: int = 10
    checkpoint_every: int = 50
    divergence_threshold: float = 1000.0
    seed: int = 0

    def __post_init__(self):
        if self.n_rounds < 1 or self.n_chains_initial < 3 or self.batch_size < 1:
            raise ValueError("n_rounds >= 1, n_chains_initial >= 3, batch_size >= 1")
        if self.kind not in ("m1", "b0", "m2"):
            raise ValueError("kind: 'm1', 'b0' or 'm2'")
        if self.metric_bands is not None and int(self.metric_bands) < 1:
            raise ValueError("metric_bands: None or an int >= 1")
        if self.rungs_per_band is not None and int(self.rungs_per_band) < 1:
            raise ValueError("rungs_per_band: None or an int >= 1")
        if self.metric_bands is not None and self.rungs_per_band is not None:
            raise ValueError("set metric_bands or rungs_per_band, not both")

    def bands(self, N):
        """The number of metric slots for N rungs (None: one per rung)."""
        if self.rungs_per_band is not None:
            return int(-(-(N - 1) // int(self.rungs_per_band)))
        return None if self.metric_bands is None else int(self.metric_bands)

    def to_dict(self):
        return dataclasses.asdict(self)

    @property
    def production_sweeps(self):
        return int(self.n_production) if self.n_production is not None else 2 ** int(self.n_rounds)


def _pilot_settings():
    from .smc_mutation import SMCSettings
    return SMCSettings(coordinates="physical_reflective", metric="affine_scalable", step_limit="pilot_divergence")


def _gpu_gb():
    """(in use, limit) of the first device in GB, or (None, None) when the backend reports no statistics."""
    ms = jax.devices()[0].memory_stats() or {}
    return (round(ms.get("bytes_in_use", 0) / 1e9, 2), round(ms.get("bytes_limit", 0) / 1e9, 2)) if ms else (None, None)


def _V_batched(V_fn, X, batch, dtype):
    """V of states ``X`` (n, d) in padded batches of ``batch`` (one compiled shape; device memory bounded as in
    SMC-S's ``_batched``: one vectorized call over all states needs the whole population's forward model at once)."""
    X = np.asarray(X, np.float32)
    out = np.empty(len(X))
    for i in range(0, len(X), batch):
        blk = X[i:i + batch]
        nb = len(blk)
        if nb < batch:
            blk = np.concatenate([blk, np.repeat(blk[-1:], batch - nb, axis=0)])
        out[i:i + nb] = np.asarray(V_fn(jnp.asarray(blk, dtype)), np.float64)[:nb]
    return out


def _rng(s, *tag):
    return np.random.default_rng([int(s.seed)] + [int(t) for t in tag])


def _keys(s, tag, n):
    base = jax.random.PRNGKey(int(s.seed))
    for t in tag:
        base = jax.random.fold_in(base, int(t))
    return jax.vmap(lambda i: jax.random.fold_in(base, i))(jnp.arange(n))


def load_checkpoint(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _save(path, st):
    if path is None:
        return
    with open(path + ".tmp", "wb") as f:
        pickle.dump(st, f, protocol=4)
    os.replace(path + ".tmp", path)


# ---------------------------------------------------------------------------
# metrics per rung
# ---------------------------------------------------------------------------

def _assign_slots(N, bands):
    """Metric slot of every rung (rung 0: -1) and the rung each slot is built at (its middle rung): one slot per rung
    when ``bands`` is None or >= N - 1, else ``bands`` equal-size groups of adjacent rungs."""
    rungs = np.arange(1, N)
    slot_of = np.full(N, -1, int)
    if bands is None or int(bands) >= N - 1:
        slot_of[1:] = np.arange(N - 1)
        return slot_of, rungs.copy()
    groups = np.array_split(rungs, int(bands))
    slot_rung = np.array([g[len(g) // 2] for g in groups], int)
    for j, g in enumerate(groups):
        slot_of[g] = j
    return slot_of, slot_rung


class _Metrics:
    """The metric slots (one per rung, or per band of adjacent rungs), each built at ``betas[slot_rung[j]]`` from its
    source: ("reference", (states, V)) (exact prior draws, weighted at that beta), ("moments", (c, C_a)) (the build
    moments, from which the build is exact, as SMC-S's replay), ("states", states) or ("start", theta). With
    ``fallback`` (per slot): a slot whose source gives no numerically positive-definite collective covariance
    (SMCStop) is built from its fallback. ``self.sources``: every slot's source as its exact float64 moments (small;
    what the checkpoint keeps); ``self.n_fallback`` the number of fallbacks. Resident (``s.resident``): all slots
    stacked on the device (refused with a message when they do not fit); otherwise kept on the host and copied per
    batch (timed in ``transfer_seconds``)."""

    def __init__(self, space, s, betas, slot_rung, sources, verbose=True, fallback=None):
        from tqdm.auto import tqdm
        from .scalable_metric import build_structured_metric
        self.space, self.s = space, s
        st = space["metric_parts"]["structure"]
        self.k = len(st["shared_idx"]) + st["n_b"]
        per, cs, info = [], [], []
        self.sources, self.n_fallback = [], 0
        t0 = time.perf_counter()
        it = range(len(slot_rung))
        for j in (tqdm(it, desc="[nrpt] metrics", leave=False) if verbose else it):
            beta = betas[int(slot_rung[j])]
            try:
                (M, c, _), inf, mom = self._build(build_structured_metric, beta, sources[j])
            except SMCStop:
                if fallback is None or fallback[j] is None:
                    raise
                (M, c, _), inf, mom = self._build(build_structured_metric, beta, fallback[j])
                self.n_fallback += 1
            self.sources.append(("moments", mom))     # the exact float64 moments the metric was built from
            per.append({kk: np.asarray(v, np.float32) for kk, v in M.items()})
            cs.append(np.asarray(c, np.float32))
            info.append(inf)
        self.build_seconds = time.perf_counter() - t0
        self.info = info
        self.n_slots = len(per)
        self.nbytes_per_metric = sum(v.nbytes for v in per[0].values()) if per else 0
        self.transfer_seconds = 0.0
        self.resident = bool(s.resident)
        if self.resident:
            need = self.n_slots * self.nbytes_per_metric / 1e9
            used, lim = _gpu_gb()
            if lim is not None and need > lim - used:
                raise SMCStop(f"nrpt: {self.n_slots} resident metrics need {need:.2f} GB, the device has "
                              f"{lim - used:.2f} GB free: use a coarser patch, metric_bands, or resident=False")
            self.Mst = {kk: jnp.asarray(np.stack([m[kk] for m in per])) for kk in per[0]}
            self.cst = jnp.asarray(np.stack(cs))
            del per
        else:
            self.per, self.cs = per, cs

    def get(self, slots):
        """The stacked metric of ``slots`` (an int array, one per chain of a batch) on the device."""
        idx = np.asarray(slots, int)
        if self.resident:
            ij = jnp.asarray(idx)
            return {kk: jnp.take(v, ij, axis=0) for kk, v in self.Mst.items()}, jnp.take(self.cst, ij, axis=0)
        t0 = time.perf_counter()
        Md = {kk: jnp.asarray(np.stack([self.per[i][kk] for i in idx])) for kk in self.per[0]}
        cd = jnp.asarray(np.stack([self.cs[i] for i in idx]))
        jax.block_until_ready((Md, cd))                            # every array (the copies are asynchronous)
        self.transfer_seconds += time.perf_counter() - t0
        return Md, cd

    def _moments(self, X, w):
        """(c, C_a) of weighted states as the build computes them (no shear here: w = theta)."""
        st = self.space["metric_parts"]["structure"]
        X = np.asarray(X, np.float64)
        w = np.asarray(w, np.float64) / np.sum(w)
        a = np.concatenate([X[:, np.asarray(st["shared_idx"], int)],
                            X[:, np.asarray(st["pix_idx"], int)].mean(axis=1)], axis=1)
        sw2 = float(np.sum(w ** 2))
        if not 1.0 - sw2 > np.finfo(np.float64).eps:
            raise SMCStop("nrpt: degenerate weights for the rung's moments")
        s1 = w @ a
        Ca = ((a * w[:, None]).T @ a - np.outer(s1, s1)) / (1.0 - sw2)
        return w @ X, 0.5 * (Ca + Ca.T)

    def _build(self, build, beta, src):
        """The rung's metric at ``beta`` from its source, always through explicit float64 moments (c, C_a), so a
        rebuild from the stored moments (resume) gives the same metric. Returns (metric, info, moments)."""
        kind_, X = src
        s = self.s
        if kind_ == "moments":
            if X is None:
                raise SMCStop("nrpt: fewer than two states for the rung's moments")
            mom = (np.asarray(X[0], np.float64), np.asarray(X[1], np.float64))
        elif kind_ == "reference":
            th, Vr = X
            lw = float(beta) * np.asarray(Vr, np.float64)
            mom = self._moments(th, np.exp(lw - lw.max()))
        elif kind_ == "states":
            mom = self._moments(X, np.ones(len(X)))
        else:
            # at a single start: the collective covariance from the curvature along the uniform shifts, (U^T H0 U)^-1
            c0 = np.asarray(X, np.float64)
            _, _, parts = build(self.space, None, None, float(beta), kind=s.kind, patch=int(s.patch),
                                moments=(c0, np.eye(self.k)), return_parts=True, map_batch=s.batch_size)
            Dc = np.asarray(parts["Dc"], np.float64)
            U = Dc.T / np.sum(Dc * Dc, axis=1)[None, :]
            HU = np.stack([np.asarray(parts["h0"](jnp.asarray(U[:, j], _float_dtype())), np.float64)
                           for j in range(self.k)], 1)
            Hc = U.T @ HU
            ev = np.linalg.eigvalsh(0.5 * (Hc + Hc.T))
            if not ev.min() > 0:
                raise SMCStop(f"nrpt: the curvature along the collective directions at the start is not positive "
                              f"definite at beta {beta:.3g} (eigenvalues {ev.tolist()})")
            mom = (c0, np.linalg.inv(0.5 * (Hc + Hc.T)))
        met, info = build(self.space, None, None, float(beta), kind=s.kind, patch=int(s.patch), moments=mom,
                          map_batch=s.batch_size)
        return met, info, mom


# ---------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------

def _summaries(target, theta):
    from .smc_mutation import _summaries as _s, _collective_matrix
    th = np.asarray(theta, np.float64)
    C = th @ _collective_matrix(target)
    S = _s(target, th)
    return C if S is None else np.concatenate([C, np.asarray(S, np.float64)], axis=1)


def summary_names(target):
    return ([f"mean {n}" for n in target["collective"]["names"]] + list(target.get("summary_names") or []))


def round_trips(index_history, n_rungs):
    """Round trips 0 -> N-1 -> 0 per replica from the rung -> replica index records ``(sweeps, N)``."""
    idx = np.asarray(index_history)
    n_rep = int(idx.max()) + 1 if idx.size else 0
    up = np.zeros(n_rep, bool)            # reached the top since the last bottom visit
    seen_bottom = np.zeros(n_rep, bool)
    trips = np.zeros(n_rep, int)
    for row in idx:
        b, t = int(row[0]), int(row[n_rungs - 1])
        if up[b] and seen_bottom[b]:
            trips[b] += 1
        up[b], seen_bottom[b] = False, True
        if seen_bottom[t]:
            up[t] = True
    return int(trips.sum()), trips


def _swap(theta, V, rep, betas, parity, rng):
    """DEO swaps of the pairs (k, k+1), k = parity, parity + 2, ...; returns acceptance probabilities (N-1, NaN when
    not attempted) and applies accepted swaps in place."""
    N = len(betas)
    a = np.full(N - 1, np.nan)
    u = rng.uniform(size=N - 1)
    for k in range(int(parity), N - 1, 2):
        with np.errstate(over="ignore", invalid="ignore"):
            lr = (betas[k + 1] - betas[k]) * (V[k] - V[k + 1])
        p = 1.0 if lr >= 0 else (float(np.exp(lr)) if np.isfinite(lr) else 0.0)
        a[k] = p
        if u[k] < p:
            theta[[k, k + 1]] = theta[[k + 1, k]]
            V[[k, k + 1]] = V[[k + 1, k]]
            rep[[k, k + 1]] = rep[[k + 1, k]]
    return a


def run_nrpt(target, settings=None, init_theta=None, checkpoint_path=None, time_budget=None, verbose=1,
             progress=True, stop_after_sweeps=None):
    """NRPT with the shared physical kernel on ``target`` (``smc_mutation.make_target`` / ``scene_target``: needs
    ``V_theta``, ``sample_reference``, the physical box (``slice``), ``metric_parts`` with a scalable ``structure`` and
    ``collective`` directions). ``init_theta``: the physical start of the rungs the reference draws do not support
    (stage 3's reference on a scene). Resumes from ``checkpoint_path`` when it exists (settings and version must
    match). ``time_budget`` seconds for this call; ``stop_after_sweeps`` (testing) stops after that many sweeps.
    Returns the state dict (``status`` "done" / "stopped", ``rounds``, ``prod``, ``betas`` ...)."""
    from tqdm.auto import tqdm
    from .smc_mutation import _space, pretune_update, pilot_step_limit, limit_step_distribution
    from ..fitting.jax_pt import _first_ladder, _respace_ladder, _nearest_slots
    from .scalable_metric import make_structured_ops
    s = settings or NRPTSettings()
    ps = _pilot_settings()
    t_call = time.time()
    deadline = None if time_budget is None else t_call + float(time_budget)
    dtype = _float_dtype()
    space = _space(target, False)
    st_ = (space.get("metric_parts") or {}).get("structure")
    if st_ is None:
        raise ValueError("run_nrpt: the target has no metric_parts['structure'] (the scalable metric)")
    cap = None if s.max_collisions is None else int(s.max_collisions)
    kern = pk.make_affine_kernel(space, s.divergence_threshold, cap, per_chain_metric=True, per_chain_beta=True,
                                 ops_fn=make_structured_ops(st_, s.kind, int(s.patch)))
    V_fn = jax.jit(jax.vmap(target["V_theta"]))
    d = int(target["ndim"])
    B = int(s.batch_size)
    n_summ = len(summary_names(target))
    k_col = len(st_["shared_idx"]) + st_["n_b"]
    sh_idx, px_idx = np.asarray(st_["shared_idx"], int), np.asarray(st_["pix_idx"], int)

    def collective(x):
        """The build's collective coordinates of states ``x`` (n, d): shared values and grid means per slot."""
        x = np.asarray(x, np.float64)
        return np.concatenate([x[:, sh_idx], x[:, px_idx].mean(axis=1)], axis=1)

    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        st = load_checkpoint(checkpoint_path)
        if st["settings"] != s.to_dict() or st["version"] != VERSION:
            raise SMCStop("nrpt checkpoint: settings or version differ")
        if st["status"] == "done":
            return st
    else:
        st = None
    t_unit = time.time()
    if st is None:                                                  # ---- first ladder and states
        rng = _rng(s, _R_REF, 0)
        Xr = np.asarray(target["sample_reference"](rng, int(s.n_reference)), np.float32)
        Vr = _V_batched(V_fn, Xr, B, dtype)
        fl = _first_ladder(Vr, int(s.n_chains_initial), 0.5, k_col + 2)   # D3: pair rejection 1/2 (N ~ 2 Lambda)
        if fl is None:
            betas = np.concatenate([[0.0], np.geomspace(min(0.1, 1.0 / max(np.std(Vr), 1e-300)), 1.0,
                                                        int(s.n_chains_initial) - 1)])
            n_hot = 0
        else:
            betas, n_hot = fl
        N = len(betas)
        theta = np.zeros((N, d), np.float32)
        sources = [None] * N
        rng = _rng(s, _R_INIT, 0)
        theta[0] = Xr[0]
        for k in range(1, N):
            lw = betas[k] * Vr
            w = np.exp(lw - lw.max())
            w /= w.sum()
            if k <= n_hot:
                theta[k] = Xr[rng.choice(len(Xr), p=w)]
                sources[k] = ("reference", (Xr, Vr))
            else:
                if init_theta is None:
                    raise ValueError("run_nrpt: init_theta is needed for the rungs the reference draws do not support")
                theta[k] = np.asarray(init_theta, np.float32)
                sources[k] = ("start", np.asarray(init_theta, np.float32))
        V = _V_batched(V_fn, theta, B, dtype)
        slot_of, slot_rung = _assign_slots(N, s.bands(N))
        st = {"version": VERSION, "settings": s.to_dict(), "status": "running", "betas": betas, "theta": theta,
              "V": V, "rep": np.arange(N), "sources": [sources[int(r_)] for r_ in slot_rung],
              "slot_of": slot_of, "slot_rung": slot_rung, "round": 1, "sweep": 0, "phase": "pilot",
              "eps_max": np.full(N, float(ps.epsilon_initial)), "L_max": np.full(N, int(ps.L_max_initial), int),
              "dist": [None] * N, "buf": None, "rounds": [], "prod": None, "seconds": 0.0, "n_hot_initial": n_hot,
              "transfer_seconds": 0.0}
    metrics = _Metrics(space, s, st["betas"], st["slot_rung"], st["sources"], verbose=bool(verbose))
    st["sources"] = metrics.sources                                # exact moments (small; resumes rebuild from them)
    if verbose:
        print(f"[nrpt] N {len(st['betas'])}, {metrics.n_slots} metric slots of {metrics.nbytes_per_metric / 1e9:.3f} GB "
              f"({'resident on the device' if metrics.resident else 'on the host'}), built in "
              f"{metrics.build_seconds:.0f} s; batch {B}; device in use / limit (GB) {_gpu_gb()}")
    st["seconds"] += time.time() - t_unit
    t_unit = time.time()
    n_sweeps_call = 0

    prof = {"sweep": 0.0, "transfer": 0.0, "n": 0, "lockstep": [], "byN": {}}   # this call's costs (printed on stop)

    def stop(status="stopped"):
        st["status"] = status
        st["seconds"] += time.time() - t_unit
        _save(checkpoint_path, st)
        if verbose and prof["n"]:
            n_ = prof["n"]
            print(f"[nrpt] this call: {n_} sweeps, {prof['sweep'] / n_:.2f} s per sweep on average over N "
                  f"{min(prof['byN'])}-{max(prof['byN'])} in the rungs' transitions, of which metric transfers "
                  f"{prof['transfer'] / n_:.2f} s; lockstep efficiency (sum L / (batch x largest L)) "
                  f"{np.mean(prof['lockstep']):.2f}; batch {B} ({'L-sorted' if metrics.resident else 'host'}); "
                  f"device in use / limit (GB) {_gpu_gb()}")
            print("[nrpt] per N in this call: " + "; ".join(
                f"N {k}: {v[1]} sweeps, {v[0] / v[1]:.2f} s per sweep ({-(-(k - 1) // B)} calls)"
                for k, v in sorted(prof["byN"].items())))

    bar = None
    while True:
        betas, theta, V, rep = st["betas"], st["theta"], st["V"], st["rep"]
        N = len(betas)
        r = st["round"]
        prod = st["phase"] == "production"
        n_r = s.production_sweeps if prod else 2 ** r
        n_pil = 0 if prod else n_r // 2
        if st["sweep"] == 0 and not prod and st["buf"] is None:
            st["buf"] = {"pilot": {k: [] for k in ("eps", "L", "dH", "acc", "j2", "ediv")},
                         "mom": {"n": np.zeros(N), "sx": np.zeros((N, d)), "sa": np.zeros((N, k_col)),
                                 "saa": np.zeros((N, k_col, k_col))},
                         "swap": [], "acc": [], "ediv": [], "cap": [],
                         "transfer0": st["transfer_seconds"], "t0": st["seconds"]}
        if prod and st["prod"] is None:
            st["prod"] = {"V": [], "swap": [], "acc": [], "ediv": [], "cap": [], "coll": [], "maxd": [], "rep": [],
                          "S": [], "cold": [], "transfer0": st["transfer_seconds"], "t0": st["seconds"]}
        if bar is None and progress:
            bar = tqdm(total=n_r, initial=st["sweep"], desc=f"[nrpt] {'production' if prod else f'round {r}'} (N {N})")
        if st["sweep"] >= n_r:                                     # ---- end of a round / of production
            if bar is not None:
                bar.close()
                bar = None
            if prod:
                st["seconds"] += time.time() - t_unit
                t_unit = time.time()
                st["status"] = "done"
                _save(checkpoint_path, st)
                return st
            st["seconds"] += time.time() - t_unit                  # this round's sweeps, before its record
            t_unit = time.time()
            metrics = None                                         # release the old slots before the new build
            st, metrics = _end_round(target, space, s, st, None, _respace_ladder, _nearest_slots, verbose)
            st["seconds"] += time.time() - t_unit
            t_unit = time.time()
            _save(checkpoint_path, st)
            continue
        if (deadline is not None and time.time() > deadline) or (
                stop_after_sweeps is not None and n_sweeps_call >= int(stop_after_sweeps)):
            if bar is not None:
                bar.close()
            stop()
            return st
        j = st["sweep"]
        pilot = (not prod) and j < n_pil
        tag = (_R_PROD, j) if prod else ((_R_PILOT if pilot else _R_TUNED), r, j)
        rng = _rng(s, *tag)
        # (eps, L) per rung
        eps = np.zeros(N)
        L = np.ones(N, int)
        for k in range(1, N):
            if pilot or st["dist"][k] is None:
                eps[k] = rng.uniform(0.0, st["eps_max"][k])
                L[k] = rng.integers(1, int(st["L_max"][k]) + 1)
            else:
                dk = st["dist"][k]
                i = rng.choice(len(dk["p"]), p=dk["p"])
                eps[k], L[k] = dk["eps"][i], dk["L"][i]
        # rung 0: an exact draw of q
        x0 = np.asarray(target["sample_reference"](rng, 1), np.float32)
        theta[0] = x0[0]
        V[0] = float(_V_batched(V_fn, x0, B, dtype)[0])           # the same compiled batch shape
        # rungs 1..N-1 in batches
        keys = _keys(s, tag, N)
        out_all = None
        t_sweep = time.perf_counter()
        order = 1 + np.argsort(L[1:], kind="stable")                # rungs by L: less lockstep waste per call
        for b0 in range(0, N - 1, B):
            ks = order[b0:b0 + B]
            nb = len(ks)
            pad = np.concatenate([ks, np.repeat(ks[-1:], B - nb)])
            Md, cd = metrics.get(st["slot_of"][pad])
            out = kern(keys[pad], jnp.asarray(theta[pad], dtype), jnp.asarray(eps[pad], dtype),
                       jnp.asarray(L[pad], jnp.int32), jnp.int32(int(L[pad].max())),
                       jnp.asarray(betas[pad], dtype), Md, cd, jnp.zeros(1, dtype))
            out = [np.asarray(o)[:nb] for o in out]                   # synchronizes: kernel time ends here
            prof["lockstep"].append(float(np.sum(L[ks])) / (B * float(L[pad].max())))
            if out_all is None:
                out_all = [np.zeros((N,) + o.shape[1:], o.dtype) for o in out]
            for q, o in enumerate(out):
                out_all[q][ks] = o
        theta[1:] = out_all[0][1:]
        V[1:] = out_all[1][1:].astype(np.float64)
        out_all[5][0] = True                                        # rung 0: an exact draw (always "accepted")
        ediv = pk.energy_divergent(out_all)
        ediv[0] = False
        dt_sweep = time.perf_counter() - t_sweep
        prof["sweep"] += dt_sweep
        prof["transfer"] += metrics.transfer_seconds
        prof["n"] += 1
        bn = prof["byN"].setdefault(N, [0.0, 0])
        bn[0] += dt_sweep
        bn[1] += 1
        st["transfer_seconds"] += metrics.transfer_seconds
        metrics.transfer_seconds = 0.0
        a = _swap(theta, V, rep, betas, j % 2, _rng(s, _R_SWAP, *tag))
        if not np.all(np.isfinite(V)):
            stop("stopped: non-finite V")
            return st
        if prod:
            P = st["prod"]
            P["V"].append(V.copy())
            P["swap"].append(a)
            P["acc"].append(out_all[5].astype(bool))
            P["ediv"].append(ediv)
            P["cap"].append(out_all[10].astype(bool))
            P["coll"].append(out_all[7].astype(np.int32))
            P["maxd"].append(out_all[9].astype(np.int32))
            P["rep"].append(rep.astype(np.int16))
            P["S"].append(_summaries(target, theta).astype(np.float32))
            if j % int(s.keep_every) == 0:
                P["cold"].append(theta[-1].copy())
        else:
            bu = st["buf"]
            if pilot:
                for kk, v in (("eps", eps), ("L", L), ("dH", out_all[2]), ("acc", out_all[3]), ("j2", out_all[4]),
                              ("ediv", ediv)):
                    bu["pilot"][kk].append(np.asarray(v))
            else:
                mo = bu["mom"]
                x = theta[1:].astype(np.float64)
                ac = collective(x)
                mo["n"][1:] += 1
                mo["sx"][1:] += x
                mo["sa"][1:] += ac
                mo["saa"][1:] += ac[:, :, None] * ac[:, None, :]
                bu["swap"].append(a)
                bu["acc"].append(out_all[5].astype(bool))
                bu["ediv"].append(ediv)
                bu["cap"].append(out_all[10].astype(bool))
            if pilot and j == n_pil - 1:                            # end of the pilot half: per-rung distributions
                pil = {kk: np.stack(v) for kk, v in bu["pilot"].items()}     # (n_pil, N)
                for k in range(1, N):
                    try:
                        dk, info = pretune_update(pil["eps"][:, k], pil["L"][:, k], pil["dH"][:, k],
                                                  pil["acc"][:, k], pil["j2"][:, k], int(st["L_max"][k]), ps)
                    except SMCStop:                                 # every pilot score zero: the pilot draws, uniform
                        dk = {"eps": pil["eps"][:, k], "L": pil["L"][:, k].astype(int),
                              "p": np.full(n_pil, 1.0 / n_pil)}
                        info = {"eps_next": float(st["eps_max"][k]), "L_max_next": int(st["L_max"][k])}
                    try:
                        eps_s = pilot_step_limit(pil["eps"][:, k], pil["ediv"][:, k].astype(bool))
                    except SMCStop:                                 # the smallest pilot step diverged: halve the range
                        eps_s = 0.5 * float(np.min(pil["eps"][:, k]))
                    if eps_s is not None:
                        dk = limit_step_distribution(dk, eps_s)
                    st["dist"][k] = dk
                    st["eps_max"][k] = float(info["eps_next"])
                    st["L_max"][k] = int(info["L_max_next"])
        st["sweep"] = j + 1
        n_sweeps_call += 1
        if bar is not None:
            bar.update(1)
        if prod and st["sweep"] % int(s.checkpoint_every) == 0:
            st["seconds"] += time.time() - t_unit
            t_unit = time.time()
            _save(checkpoint_path, st)


def _end_round(target, space, s, st, metrics, respace, nearest, verbose):
    """Ladder, metrics and tuning for the next round from this round's tuned half."""
    bu = st["buf"]
    betas = st["betas"]
    N = len(betas)
    A = np.stack(bu["swap"]) if bu["swap"] else np.full((1, N - 1), np.nan)
    with np.errstate(invalid="ignore"):
        rej = 1.0 - np.nanmean(A, axis=0)
    rej = np.where(np.isfinite(rej), rej, 1.0)                     # never attempted in the half: counted as rejected
    Lam = float(np.sum(rej))
    acc = np.mean(np.stack(bu["acc"]), axis=0) if bu["acc"] else np.full(N, np.nan)
    rec = {"round": st["round"], "N": N, "betas": betas.copy(), "rejection": rej, "Lambda": Lam,
           "local_acceptance": acc,
           "energy_div": np.mean(np.stack(bu["ediv"]), axis=0) if bu["ediv"] else None,
           "cap": np.mean(np.stack(bu["cap"]), axis=0) if bu["cap"] else None,
           "mean_eps": [None if d_ is None else float(d_["p"] @ d_["eps"]) for d_ in st["dist"]],
           "mean_L": [None if d_ is None else float(d_["p"] @ d_["L"]) for d_ in st["dist"]],
           "transfer_seconds": st["transfer_seconds"] - bu["transfer0"],
           "seconds": st["seconds"] - bu["t0"]}
    last = st["round"] >= int(s.n_rounds)
    N_new = max(3, int(np.ceil(2.0 * Lam)) + 1)                   # D3
    new = respace(betas, rej, N_new)
    mp = nearest(new, betas)
    mo = bu["mom"]
    st["theta"] = st["theta"][mp].copy()
    st["V"] = st["V"][mp].copy()
    st["rep"] = np.arange(len(new))
    st["eps_max"] = st["eps_max"][mp].copy()
    st["L_max"] = st["L_max"][mp].copy()
    st["dist"] = [st["dist"][m] for m in mp]
    def moments(m):
        n = mo["n"][m]
        if n < 2:
            return ("moments", None)                             # too few states: the fallback is used
        c = mo["sx"][m] / n
        ma = mo["sa"][m] / n
        Ca = (mo["saa"][m] / n - np.outer(ma, ma)) / (1.0 - 1.0 / n)   # unbiased (uniform weights)
        return ("moments", (c, 0.5 * (Ca + Ca.T)))
    slot_of, slot_rung = _assign_slots(len(new), s.bands(len(new)))
    src = [moments(mp[int(r_)]) for r_ in slot_rung]               # each slot from its rung's source rung's states
    fb = [st["sources"][int(st["slot_of"][mp[int(r_)]])] for r_ in slot_rung]
    st["betas"] = new
    metrics = None                                                  # free the old metrics first (memory)
    metrics = _Metrics(space, s, new, slot_rung, src, verbose=bool(verbose), fallback=fb)
    st["sources"], n_fb = metrics.sources, metrics.n_fallback
    st["slot_of"], st["slot_rung"] = slot_of, slot_rung
    rec.update(N_next=len(new), metric_fallbacks=n_fb, build_seconds=metrics.build_seconds)
    st["rounds"].append(rec)
    st["buf"] = None
    st["sweep"] = 0
    if last:
        st["phase"] = "production"
    else:
        st["round"] += 1
    if verbose:
        print(f"[nrpt] round {rec['round']}: N {N} -> {len(new)}, Lambda {Lam:.2f}, mean pair rejection "
              f"{np.mean(rej):.2f}, local acceptance {np.nanmean(acc):.2f}, metric fallbacks {n_fb}, builds "
              f"{metrics.build_seconds:.0f} s, transfers {rec['transfer_seconds']:.0f} s of {rec['seconds']:.0f} s")
    return st, metrics


def nrpt_report(st, target=None, verbose=True):
    """Rounds table; production: round trips, swap rejection, cold-rung tau / ESS per total hour of V and the
    summaries, numerical reliability, transfer share. Returns a dict."""
    from .smc_mutation import tau_geyer_ims
    out = {"rounds": [{k: r_[k] for k in ("round", "N", "Lambda", "N_next", "metric_fallbacks", "build_seconds",
                                          "transfer_seconds", "seconds")} for r_ in st["rounds"]]}
    if verbose:
        for r_ in out["rounds"]:
            print(f"round {r_['round']:2d}: N {r_['N']:4d} -> {r_['N_next']:4d}, Lambda {r_['Lambda']:7.2f}, "
                  f"{r_['seconds'] / 60:6.1f} min (builds {r_['build_seconds'] / 60:.1f}, transfers "
                  f"{r_['transfer_seconds'] / 60:.1f}), metric fallbacks {r_['metric_fallbacks']}")
    P = st.get("prod")
    if not P or not P["V"]:
        return out
    N = len(st["betas"])
    n = len(P["V"])
    hrs = st["seconds"] / 3600
    hrs_p = max(st["seconds"] - P["t0"], 1e-9) / 3600                 # production only (warmup excluded)
    trips, _ = round_trips(np.stack(P["rep"]), N)
    A = np.stack(P["swap"])
    with np.errstate(invalid="ignore"):
        rej = 1.0 - np.nanmean(A, axis=0)
    S = np.stack(P["S"])                                            # (sweeps, N, n_summ)
    Vc = np.stack(P["V"])[:, -1]
    names = ["V"] + (summary_names(target) if target is not None else [f"s{i}" for i in range(S.shape[2])])
    taus = {}
    for q, nm in enumerate(names):
        x = Vc if q == 0 else S[:, -1, q - 1]
        t = tau_geyer_ims(x[None, :].astype(np.float64))
        ess = n / (2 * t) if np.isfinite(t) and t > 0 else np.nan
        taus[nm] = (t, ess / hrs, ess / hrs_p)
    acc_r = np.mean(np.stack(P["acc"]), axis=0)
    so, sr = np.asarray(st["slot_of"]), np.asarray(st["slot_rung"])
    shared = [k for k in range(1, N) if np.sum(so == so[k]) > 1]
    if shared:                                                      # metric mismatch check: band edges vs middles
        mid = [k for k in shared if sr[so[k]] == k]
        edge = [k for k in shared if sr[so[k]] != k]
        out["band_acceptance"] = {"middle": float(np.mean(acc_r[mid])), "edge": float(np.mean(acc_r[edge])),
                                  "n_slots": int(len(sr))}
    out.update(production_sweeps=n, total_hours=hrs, production_hours=hrs_p, round_trips=trips,
               cap_per_rung=np.mean(np.stack(P["cap"]), axis=0), Lambda=float(np.sum(rej)),
               rejection=rej, cold=taus, local_acceptance=np.mean(np.stack(P["acc"]), axis=0),
               energy_div=float(np.mean(np.stack(P["ediv"]))), cap=float(np.mean(np.stack(P["cap"]))),
               max_collisions_per_drift=int(np.max(np.stack(P["maxd"]))),
               transfer_hours=(st["transfer_seconds"] - P["transfer0"]) / 3600)
    if verbose:
        print(f"production {n} sweeps, N {N}, {hrs:.2f} h in all ({hrs_p:.2f} h production); round trips {trips} "
              f"(replica labels reset at production start: ~N (2 + 4 Lambda) sweeps per replica trip); Lambda "
              f"{out['Lambda']:.2f}; pair rejection {np.round(rej, 2).tolist()}")
        print(f"local acceptance {np.round(out['local_acceptance'], 2).tolist()}; energy div {out['energy_div']:.2%},"
              f" cap {out['cap']:.2%}, max collisions per drift {out['max_collisions_per_drift']}; metric transfers "
              f"{out['transfer_hours']:.2f} h of production")
        print(f"cap rejections per rung {np.round(out['cap_per_rung'], 3).tolist()}")
        if out.get("band_acceptance"):
            ba = out["band_acceptance"]
            print(f"metric bands: {ba['n_slots']} slots; local acceptance at band middles {ba['middle']:.3f}, at "
                  f"band edges {ba['edge']:.3f} (a clear gap: the shared metric fits the edges worse)")
        print(f"{'cold rung':22s} {'tau':>8s} {'ESS/h all':>10s} {'ESS/h prod':>11s}")
        for nm, (t, e, ep) in taus.items():
            print(f"{nm:22s} {t:8.1f} {e:10.2f} {ep:11.2f}")
    return out
