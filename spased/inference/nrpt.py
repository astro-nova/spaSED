"""
nrpt.py -- non-reversible parallel tempering with the physical kernel (the pipeline's sampler).

Copied from ``spased.dev.nrpt_physical`` (VERSION 2026-11-25a, design ``todo/nrpt_shared_kernel.md``) on 2026-12-17.
The sampling is the same: the same random streams, step rule, ladder adaptation and frozen production, so a run
started with the development driver and one started here are the same chain. What differs is around it:

- **Records** (:mod:`spased.inference.records`): every per-sweep record (V, swaps, acceptance, replica indices,
  summaries, named quantities, lineages, cold states, snapshots) is appended to ``<run>.records.h5``; the
  checkpoint holds only what continues the run. :func:`load_checkpoint` attaches the records (the development
  layout: ``st["prod"]["V"]`` ...) for analysis.
- **Warmup as its own step:** ``run_nrpt(..., stop_at_freeze=True)`` stops when ladder, metrics and steps are
  frozen (status ``"frozen"``); the next call continues with production.
- **Named quantities:** a target with ``quantity_fn`` (:func:`spased.inference.target.scene_target`
  ``quantities=``) has them recorded for every rung and sweep (``Q``).
- **Execution settings** (``resident``, ``checkpoint_every``, ``record_warmup``, ``keep_every``,
  ``snapshot_every``) may change on resume; the production length always may (a finished run asked for more
  sweeps continues exactly).
- **Fixed-temperature chains** (:func:`run_fixed_beta`) are bound to their parent run, target and exact starts by
  content.

Checkpoints of the development driver (records inside the pickle) are read by :func:`load_checkpoint` for
analysis; continue them with ``spased.dev.nrpt_physical``.

The algorithm (unchanged; Syed et al. 2021, Buchholz et al. 2021):

- **Rung 0 (beta = 0):** a fresh exact draw of q every sweep.
- **Rungs k >= 1:** reflective HMC in physical coordinates with the rung's metric slot (one M1 per rung, or per
  band of adjacent rungs) and randomized (eps, L) from the rung's own distribution; batches of rungs sorted by L;
  ``fill``: floor(L_cap / L) transitions per rung and sweep in the lockstep time.
- **Swaps:** deterministic even-odd, acceptance min(1, exp((b_{k+1} - b_k)(V_k - V_{k+1}))).
- **Warmup:** rounds r = 1..n_rounds of max(2^r, ``min_round_sweeps``) sweeps; first half pilot transitions (eps ~ U(0, eps_max),
  L ~ U{1..L_max}); second half tuned transitions from the rung's categorical distribution. At the end of every
  round but the last: Lambda = sum of pair rejections, N = ceil(2 Lambda) + 1, ladder respaced, metrics rebuilt
  from the round's tuned-half moments, states carried by nearest beta.
- **Production:** from the last round's pilot half, with that round's ladder, metric slots and step distributions
  frozen together; ``n_production`` sweeps from the freeze, extendable.
- **Explore, then sample** (:func:`run_chains`, the workflow's default since 2026-12-24, :class:`RunSettings`): the ladder's
  production is the exploration; chains at beta = 1 then start from its cold states with its frozen cold kernel, no swaps.
"""

import dataclasses
import hashlib
import json
import os
import pickle
import time
import warnings
from typing import Optional

import numpy as np
import jax
import jax.numpy as jnp

from ..utils.jax_dtype import float_dtype as _float_dtype
from . import physical_kernel as pk
from .errors import SamplerStop
from .records import open_records
from .tuning import PilotRule, pretune_update, pilot_step_limit, limit_step_distribution
from .ladder import first_ladder, respace_ladder, nearest_slots, round_trips, ladder_split, lineage_sides
from .autocorr import tau_geyer_ims, tau_tukey_hanning, tau_batch_means
from .target import physical_space, summaries as _summaries, summary_names, quantities as _quantities

__all__ = ["NRPTSettings", "run_nrpt", "load_checkpoint", "records_path", "nrpt_report", "round_trips",
           "tau_batch_means", "ladder_split", "lineage_sides", "run_fixed_beta", "rebuild_rung_kernel",
           "run_chains", "load_chains", "RunSettings", "chain_starts", "origin_profile", "run_digest", "summary_names",
           "VERSION", "STORAGE_VERSION"]

VERSION = "2026-11-25a"        # the sampling algorithm (= spased.dev.nrpt_physical's)
STORAGE_VERSION = "2026-12-17a"   # records outside the checkpoint (this module)

_TIME_KEYS = ("ref", "kernel", "swap", "record", "tune", "ckpt")


def _time_bucket():
    return {**{k: 0.0 for k in _TIME_KEYS}, "n": 0, "calls": 0, "padded": 0, "lockstep": 0.0, "steps": 0}


_R_REF, _R_INIT, _R_PILOT, _R_TUNED, _R_SWAP, _R_PROD, _R_FIXED, _R_NULL = range(8)
_R_REBUILT_PILOT = 8


@dataclasses.dataclass
class NRPTSettings:
    """Settings of :func:`run_nrpt` and their sources (todo/nrpt_shared_kernel.md; fields shared with the development
    driver's, whose defaults for ``coordinates`` and ``max_collisions`` differ).

    Method: ``n_rounds`` 10 and ``n_chains_initial`` 10 (Pigeons.jl defaults, to be confirmed by the user);
    ``n_reference`` 1024 exact prior draws for the first ladder; ``max_collisions`` 100 (user, 2026-12-24; 7
    before); ``kind`` / ``patch``: the scalable metric (M1; patch 2 the finest, larger only for memory);
    ``batch_size``: rungs per kernel call (memory; with ``fill`` it also sets which rungs share a lockstep, so it is
    part of the run's identity); ``metric_bands`` / ``rungs_per_band``: share metric slots between adjacent rungs
    (memory); ``divergence_threshold`` 1000 (recorded); ``step_rule`` "buchholz" (or "dual_averaging" with the
    user's ``target_accept``; ``da_*`` the published values); ``step_limit`` "none"; ``fill`` True; ``seed``.
    ``min_round_sweeps`` 32 (user, 2026-12-22): every warmup round resizes the ladder from its own swap rates, and rounds
    of 2 and 4 sweeps, with one or two swaps per pair, could shrink it until it lost its link to the prior. 2: rounds
    of 2^r sweeps, as every run before the setting; those runs keep them and stay resumable and extendable.
    ``coordinates``: "declared" (default, user 2026-12-24): the parameters whose component declares
    ``Parameter(coordinate="log")``, if any, move in their logarithm inside the HMC kernel and its metric, with the exact
    Jacobian, so priors and posterior are the same. States, swaps, V and every record stay physical; the metric's
    stored moments are those of the sampled variables. "physical": every parameter as it is, as every run before the
    setting.

    Length: ``n_production`` (None: 2^n_rounds) may change on any call, a finished run included.

    Execution (may change on resume; sampling does not depend on them): ``resident`` (metric slots on the device),
    ``checkpoint_every``, ``keep_every`` (cold states kept), ``snapshot_every`` (all-rung snapshots),
    ``record_warmup`` (per-sweep warmup records)."""
    n_rounds: int = 10
    n_chains_initial: int = 10
    n_production: Optional[int] = None
    n_reference: int = 1024
    max_collisions: Optional[int] = 100
    kind: str = "m1"
    patch: int = 2
    batch_size: int = 16
    resident: bool = True
    metric_bands: Optional[int] = None
    rungs_per_band: Optional[int] = None
    keep_every: int = 10
    checkpoint_every: int = 50
    snapshot_every: Optional[int] = None
    record_warmup: bool = True
    divergence_threshold: float = 1000.0
    seed: int = 0
    step_rule: str = "buchholz"
    target_accept: Optional[float] = None
    da_gamma: float = 0.05
    da_t0: float = 10.0
    da_kappa: float = 0.75
    step_limit: str = "none"
    fill: bool = True
    min_round_sweeps: int = 32
    coordinates: str = "declared"

    def __post_init__(self):
        if self.coordinates not in ("physical", "declared"):
            raise ValueError("coordinates: 'physical' or 'declared'")
        if int(self.min_round_sweeps) < 2:
            raise ValueError("min_round_sweeps >= 2")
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
        if self.step_rule not in ("buchholz", "dual_averaging"):
            raise ValueError("step_rule: 'buchholz' or 'dual_averaging'")
        if self.step_rule == "dual_averaging":
            if self.target_accept is None or not 0.0 < float(self.target_accept) < 1.0:
                raise ValueError("dual_averaging needs target_accept in (0, 1) (no default: the user's choice)")
        elif self.target_accept is not None:
            raise ValueError("target_accept applies to step_rule='dual_averaging' only")
        if self.step_limit not in ("none", "pilot_divergence"):
            raise ValueError("step_limit: 'none' or 'pilot_divergence'")
        if int(self.keep_every) < 1 or int(self.checkpoint_every) < 1:
            raise ValueError("keep_every and checkpoint_every must be >= 1")

    @property
    def dual_averaging(self):
        return self.step_rule == "dual_averaging"

    def round_sweeps(self, r):
        """Sweeps of warmup round ``r`` (1-based), pilot and tuned half together."""
        return max(2 ** int(r), int(self.min_round_sweeps))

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


@dataclasses.dataclass
class RunSettings(NRPTSettings):
    """The settings of a fit: the ladder's (:class:`NRPTSettings`) and what follows it.

    ``production`` "chains" (explore, then sample): the frozen ladder runs for ``n_explore`` sweeps (None: 2^n_rounds),
    then ``n_chains`` chains (None: ``batch_size``, one full kernel call) sample at beta = 1 for ``n_production`` sweeps
    (:func:`run_chains`). "ladder": ``n_production`` sweeps of the ladder, as every run before the setting."""
    production: str = "chains"
    n_explore: Optional[int] = None
    n_chains: Optional[int] = None

    def __post_init__(self):
        super().__post_init__()
        if self.production not in ("chains", "ladder"):
            raise ValueError("production: 'chains' or 'ladder'")
        if self.production == "ladder":
            if self.n_explore is not None or self.n_chains is not None:
                raise ValueError("n_explore and n_chains apply to production='chains' only")
            return
        if self.chains < 2 or self.explore_sweeps < self.chains:
            raise ValueError(f"production='chains': at least two chains and one exploring sweep per chain (n_chains {self.chains}, "
                             f"n_explore {self.explore_sweeps})")

    @property
    def chains(self):
        return int(self.batch_size if self.n_chains is None else self.n_chains)

    @property
    def explore_sweeps(self):
        return 2 ** int(self.n_rounds) if self.n_explore is None else int(self.n_explore)

    def ladder(self):
        """The ladder's settings: its production is the exploration when chains follow."""
        d = {f.name: getattr(self, f.name) for f in dataclasses.fields(NRPTSettings)}
        if self.production == "chains":
            d["n_production"] = self.explore_sweeps
        return NRPTSettings(**d)

    def identity(self):
        out = _identity_settings(self.ladder().to_dict())
        if self.production == "chains":
            out.update(production="chains", n_explore=self.explore_sweeps, n_chains=self.chains)
        return out


# Execution settings (may change on resume: sampling and random streams do not depend on them) and the length.
EXECUTION_SETTINGS = ("keep_every", "snapshot_every", "resident", "checkpoint_every", "record_warmup")
LENGTH_SETTINGS = ("n_production",)


def _identity_settings(d):
    """The settings that define a run. ``min_round_sweeps`` 2 and ``coordinates`` "physical", what every run before
    those settings existed did, are left out, so those runs keep their identity."""
    return {k: v for k, v in d.items() if k not in EXECUTION_SETTINGS + LENGTH_SETTINGS
            and not (k == "min_round_sweeps" and int(v) == 2) and not (k == "coordinates" and v == "physical")}


def _da_init(dist, s):
    """Dual-averaging state per rung (Hoffman & Gelman 2014, Algorithm 5), started at each rung's pilot
    distribution's mean selected step."""
    N = len(dist)
    eps0 = np.array([np.nan if d_ is None else float(d_["p"] @ d_["eps"]) for d_ in dist])
    ok = np.isfinite(eps0) & (eps0 > 0)
    le = np.where(ok, np.log(np.where(ok, eps0, 1.0)), np.nan)
    return {"mu": le + np.log(10.0), "Hbar": np.zeros(N), "logeps": le, "logeps_bar": np.zeros(N), "m": 0,
            "eps0": eps0}


def _da_update(da, accp, s):
    da["m"] += 1
    m = da["m"]
    a = np.clip(np.nan_to_num(np.asarray(accp, np.float64), nan=0.0), 0.0, 1.0)
    eta = 1.0 / (m + float(s.da_t0))
    da["Hbar"] = (1.0 - eta) * da["Hbar"] + eta * (float(s.target_accept) - a)
    da["logeps"] = da["mu"] - np.sqrt(m) / float(s.da_gamma) * da["Hbar"]
    w = m ** (-float(s.da_kappa))
    da["logeps_bar"] = w * da["logeps"] + (1.0 - w) * da["logeps_bar"]


def _gpu_gb():
    """(in use, limit) of the first device in GB, or (None, None)."""
    ms = jax.devices()[0].memory_stats() or {}
    return (round(ms.get("bytes_in_use", 0) / 1e9, 2), round(ms.get("bytes_limit", 0) / 1e9, 2)) if ms else (None, None)


def _V_batched(V_fn, X, batch, dtype):
    """V of states ``X`` (n, d) in padded batches of ``batch`` (one compiled shape)."""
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


# ---------------------------------------------------------------------------
# checkpoint and records
# ---------------------------------------------------------------------------

def records_path(checkpoint_path):
    """The records file of a checkpoint (``run.pkl`` -> ``run.records.h5``)."""
    return None if checkpoint_path is None else os.path.splitext(str(checkpoint_path))[0] + ".records.h5"


def _save(path, st, store):
    """Flush the records, then write the checkpoint atomically with the record counts it continues from."""
    if path is None:
        return
    store.flush()
    st["record_counts"] = store.counts()
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(st, f, protocol=4)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _is_legacy(st):
    return "storage" not in st


_PROD_FIELDS = ("V", "swap", "acc", "ntr", "accp", "j2", "T", "ediv", "cap", "coll", "maxd", "rep", "S", "Q",
                "origin", "birth")
_WARM_FIELDS = ("V", "rep", "S", "Q", "origin", "birth", "coll", "maxd", "cap", "L", "ntr")


def attach_records(st, store):
    """``st`` with its records in the development layout (``st["prod"][field]`` arrays over sweeps,
    ``st["prod"]["cold"]`` / ``["cold_sweep"]``, ``st["warm"]`` per round, ``st["snaps"]``), read from ``store``."""
    st = dict(st)
    if st.get("prod") is not None:
        P = dict(st["prod"])
        rec = store.read("production") or {}
        for k in _PROD_FIELDS:
            if k in rec:
                P[k] = rec[k]
            elif k != "Q":
                P[k] = np.zeros((0,))
        cold = store.read("cold") or {}
        P["cold"] = cold.get("theta", np.zeros((0, int(st["theta"].shape[1])), np.float32))
        P["cold_sweep"] = cold.get("sweep", np.zeros(0, int))
        st["prod"] = P
    warm = []
    for name in store.streams("warmup/"):
        rec = store.read(name) or {}
        a = store.attrs(name)
        w = {"round": int(a.get("round", 0)), "betas": np.asarray(a.get("betas", []), float)}
        w.update({k: rec[k] for k in _WARM_FIELDS if k in rec})
        warm.append(w)
    st["warm"] = sorted(warm, key=lambda w: w["round"])
    snaps = []
    for name in store.blobs("snapshots/"):
        b = store.read_blob(name)
        a = b.pop("attrs")
        snaps.append({"label": a.get("label"), "gsweep": int(a.get("gsweep", 0)), **b})
    st["snaps"] = sorted(snaps, key=lambda s_: s_["gsweep"])
    return st


def load_checkpoint(path, records=True):
    """A run's state. ``records``: attach its records (:func:`attach_records`; the development layout). A
    development-driver checkpoint (records inside it) is returned as it is."""
    with open(path, "rb") as f:
        st = pickle.load(f)
    if _is_legacy(st) or not records:
        return st
    rp = records_path(path)
    from .records import RecordStore
    return attach_records(st, RecordStore(rp)) if os.path.exists(rp) else st


def _adopt_production_length(st, s, verbose):
    """Resume with this call's ``n_production`` (never below the production sweeps done); a finished run asked for
    more reopens. Logged in ``st["length_changes"]``."""
    old_s = _run_settings(st)
    old, new = old_s.production_sweeps, s.production_sweeps
    if old == new:
        st["settings"]["n_production"] = s.n_production
        return
    prod = st["phase"] == "production"
    if prod and new < int(st["sweep"]):
        raise ValueError(f"run_nrpt: n_production {new} is below the {int(st['sweep'])} production sweeps already done")
    st.setdefault("length_changes", []).append(
        {"old": old, "new": new, "production_sweep": int(st["sweep"]) if prod else None})
    st["settings"]["n_production"] = s.n_production
    if st["status"] == "done" and new > int(st["sweep"]):
        st["status"] = "running"
    if verbose:
        print(f"[nrpt] production length {old} -> {new} sweeps" + (f" ({int(st['sweep'])} done)" if prod else ""))


def _adopt_execution_settings(st, s):
    """Resume with this call's execution settings (each change logged in ``st["recording_changes"]``)."""
    new = s.to_dict()
    for k in EXECUTION_SETTINGS:
        if st["settings"].get(k) != new[k]:
            st.setdefault("recording_changes", []).append(
                {"setting": k, "old": st["settings"].get(k), "new": new[k],
                 "production_sweep": int(st["sweep"]) if st["phase"] == "production" else None})
            st["settings"][k] = new[k]


# ---------------------------------------------------------------------------
# metrics per rung
# ---------------------------------------------------------------------------

def _assign_slots(N, bands):
    """Metric slot of every rung (rung 0: -1) and the rung each slot is built at (its middle rung)."""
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
    """The metric slots, each built at ``betas[slot_rung[j]]`` from its source: ("reference", (states, V)),
    ("moments", (c, C_a)), ("states", states) or ("start", theta). ``fallback`` per slot: used when the source
    gives no positive-definite collective covariance. ``self.sources``: every slot's exact float64 build moments
    (what the checkpoint keeps). Resident: all slots stacked on the device; otherwise copied per batch."""

    def __init__(self, space, s, betas, slot_rung, sources, verbose=True, fallback=None):
        from ..utils.progress import tqdm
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
            except SamplerStop:
                if fallback is None or fallback[j] is None:
                    raise
                (M, c, _), inf, mom = self._build(build_structured_metric, beta, fallback[j])
                self.n_fallback += 1
            self.sources.append(("moments", mom))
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
                raise SamplerStop(f"nrpt: {self.n_slots} resident metrics need {need:.2f} GB, the device has "
                                  f"{lim - used:.2f} GB free: use a coarser patch, metric_bands, or resident=False")
            self.Mst = {kk: jnp.asarray(np.stack([m[kk] for m in per])) for kk in per[0]}
            self.cst = jnp.asarray(np.stack(cs))
            del per
        else:
            self.per, self.cs = per, cs

    def get(self, slots):
        idx = np.asarray(slots, int)
        if self.resident:
            ij = jnp.asarray(idx)
            return {kk: jnp.take(v, ij, axis=0) for kk, v in self.Mst.items()}, jnp.take(self.cst, ij, axis=0)
        t0 = time.perf_counter()
        Md = {kk: jnp.asarray(np.stack([self.per[i][kk] for i in idx])) for kk in self.per[0]}
        cd = jnp.asarray(np.stack([self.cs[i] for i in idx]))
        jax.block_until_ready((Md, cd))
        self.transfer_seconds += time.perf_counter() - t0
        return Md, cd

    def _moments(self, X, w):
        """(c, C_a) of weighted physical states, in the sampled variables w (theta itself, or its logarithm where
        declared)."""
        st = self.space["metric_parts"]["structure"]
        X = pk._map_to_w(self.space, X)
        w = np.asarray(w, np.float64) / np.sum(w)
        a = np.concatenate([X[:, np.asarray(st["shared_idx"], int)],
                            X[:, np.asarray(st["pix_idx"], int)].mean(axis=1)], axis=1)
        sw2 = float(np.sum(w ** 2))
        if not 1.0 - sw2 > np.finfo(np.float64).eps:
            raise SamplerStop("nrpt: degenerate weights for the rung's moments")
        s1 = w @ a
        Ca = ((a * w[:, None]).T @ a - np.outer(s1, s1)) / (1.0 - sw2)
        return w @ X, 0.5 * (Ca + Ca.T)

    def _build(self, build, beta, src):
        kind_, X = src
        s = self.s
        if kind_ == "moments":
            if X is None:
                raise SamplerStop("nrpt: fewer than two states for the rung's moments")
            mom = (np.asarray(X[0], np.float64), np.asarray(X[1], np.float64))
        elif kind_ == "reference":
            th, Vr = X
            lw = float(beta) * np.asarray(Vr, np.float64)
            mom = self._moments(th, np.exp(lw - lw.max()))
        elif kind_ == "states":
            mom = self._moments(X, np.ones(len(X)))
        else:
            # at a single start: the collective covariance from the curvature along the uniform shifts plus the
            # prior box's precision, (U^T H0 U + diag(12 / width^2))^-1
            c0 = pk._map_to_w(self.space, np.asarray(X, np.float64)[None])[0]
            _, _, parts = build(self.space, None, None, float(beta), kind=s.kind, patch=int(s.patch),
                                moments=(c0, np.eye(self.k)), return_parts=True, map_batch=s.batch_size)
            Dc = np.asarray(parts["Dc"], np.float64)
            U = Dc.T / np.sum(Dc * Dc, axis=1)[None, :]
            HU = np.stack([np.asarray(parts["h0"](jnp.asarray(U[:, j], _float_dtype())), np.float64)
                           for j in range(self.k)], 1)
            Hc = U.T @ HU
            st_ = self.space["metric_parts"]["structure"]
            span = np.asarray(self.space["hi_w"], np.float64) - np.asarray(self.space["lo_w"], np.float64)
            width = np.concatenate([span[np.asarray(st_["shared_idx"], int)],
                                    np.median(span[np.asarray(st_["pix_idx"], int)], axis=0)])
            Hc = Hc + np.diag(np.where(np.isfinite(width), 12.0 / width ** 2, 0.0))
            ev = np.linalg.eigvalsh(0.5 * (Hc + Hc.T))
            if not ev.min() > 0:
                raise SamplerStop(f"nrpt: the curvature along the collective directions at the start is not "
                                  f"positive definite at beta {beta:.3g} (eigenvalues {ev.tolist()})")
            mom = (c0, np.linalg.inv(0.5 * (Hc + Hc.T)))
        met, info = build(self.space, None, None, float(beta), kind=s.kind, patch=int(s.patch), moments=mom,
                          map_batch=s.batch_size)
        return met, info, mom


# ---------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------

def _swap(theta, V, rep, betas, parity, rng, carry=()):
    """DEO swaps of the pairs (k, k+1), k = parity, parity + 2, ...; returns acceptance probabilities (N-1, NaN
    when not attempted) and applies accepted swaps in place (also to every array in ``carry``)."""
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
            for c_ in carry:
                c_[[k, k + 1]] = c_[[k + 1, k]]
    return a


def _compiled(target, s, space):
    """The compiled kernel and V, cached on the target (key = what they depend on)."""
    from .scalable_metric import make_structured_ops
    st_ = space["metric_parts"]["structure"]
    cap = None if s.max_collisions is None else int(s.max_collisions)
    cache_ = target.setdefault("_nrpt_compiled", {})
    key_ = (float(s.divergence_threshold), cap, str(s.kind), int(s.patch), bool(s.fill),
            str(s.coordinates))
    if key_ not in cache_:
        cache_[key_] = (pk.make_affine_kernel(space, s.divergence_threshold, cap, per_chain_metric=True,
                                              per_chain_beta=True, ops_fn=make_structured_ops(st_, s.kind,
                                                                                              int(s.patch)),
                                              fill=bool(s.fill)),
                        jax.jit(jax.vmap(target["V_theta"])))
    return cache_[key_]


def _ediv(out_all, s):
    return np.asarray(out_all[14], bool).copy() if s.fill else pk.energy_divergent(out_all)


def _accepted(out_all, s):
    if s.fill:
        return np.asarray(out_all[13], np.float32) / np.maximum(np.asarray(out_all[12], np.float32), 1.0)
    return np.asarray(out_all[5], bool)


# Target parts the run does not use (the preconditioner bands of other samplers).
_UNUSED_TARGET_PARTS = ("preconditioners",)
_V_RECOMPUTE_TOL = 1e-4


def _check_resumed_target(target, st, V_fn, B, dtype, verbose):
    """A resumed run must have the posterior it was started with: every recorded part it uses must match; with only
    a combined fingerprint that differs, V recomputed at the checkpoint's states must equal the stored V."""
    fp, parts = target.get("fingerprint"), target.get("fingerprint_parts")
    old_fp, old_parts = st.get("target_fingerprint"), st.get("target_parts")
    if old_parts is not None and parts is not None:
        diff = sorted(k for k in set(old_parts) | set(parts)
                      if k not in _UNUSED_TARGET_PARTS and old_parts.get(k) != parts.get(k))
        if diff:
            raise SamplerStop(f"nrpt checkpoint: the target differs from the one this run was started with in {diff} "
                              "(model incl. its reference state, data, components, spatial priors); a resumed run "
                              "must use the same")
    elif old_fp is not None and fp is not None and old_fp != fp:
        V_old = np.asarray(st["V"], np.float64)
        V_new = _V_batched(V_fn, st["theta"], B, dtype)
        ok = np.isclose(V_new, V_old, rtol=_V_RECOMPUTE_TOL, atol=_V_RECOMPUTE_TOL)
        if not ok.all():
            fin = np.isfinite(V_old) & np.isfinite(V_new)
            dmax = float(np.max(np.abs(V_new - V_old)[fin])) if fin.any() else float("nan")
            raise SamplerStop(f"nrpt checkpoint: V at the checkpoint's {len(V_old)} states differs by up to "
                              f"{dmax:.4g}: the target is not the one this run was started with")
    if old_fp is None:
        st["target_fingerprint"] = fp
    if old_parts is None and parts is not None:
        st["target_parts"] = parts


def _snapshot(st, store, label):
    """All rungs' states (float32) with their betas, V and lineage origins, labelled (a records blob)."""
    k = int(st.get("n_snaps", 0))
    store.put_blob(f"snapshots/{k:05d}", {"betas": np.asarray(st["betas"]), "theta": np.asarray(st["theta"], np.float32),
                                          "V": np.asarray(st["V"]), "origin": np.asarray(st["origin"]),
                                          "birth": np.asarray(st["birth"])},
                   label=label, gsweep=int(st.get("gsweep", 0)))
    st["n_snaps"] = k + 1
    st["last_snapshot"] = label


def run_nrpt(target, settings=None, init_theta=None, checkpoint_path=None, time_budget=None, verbose=1,
             progress=True, stop_after_sweeps=None, stop_at_freeze=False, starts_at=None):
    """NRPT with the physical kernel on ``target`` (:func:`spased.inference.target.scene_target` /
    :func:`~spased.inference.target.make_target`; needs the physical box, ``metric_parts`` with the scalable
    ``structure`` and ``collective`` directions).

    ``init_theta``: the start of the rungs the reference draws do not support. ``checkpoint_path``: resumes when it
    exists (identity settings and VERSION must match; execution settings and ``n_production`` may change); the
    records go to :func:`records_path`. ``time_budget``: seconds for this call. ``stop_at_freeze``: stop when
    ladder, metrics and steps are frozen (status ``"frozen"``; a run already in production returns at once).
    ``stop_after_sweeps`` (testing) stops after that many sweeps. ``starts_at``: production sweeps whose beta = 1 state is
    kept whatever ``keep_every`` (the starts of :func:`run_chains`; :func:`chain_starts` reads them).

    Returns the state dict with its records attached (``status`` "done", "frozen" or "stopped...")."""
    from ..utils.progress import tqdm
    s = settings or NRPTSettings()
    ps = PilotRule()
    t_call = time.time()
    deadline = None if time_budget is None else t_call + float(time_budget)
    dtype = _float_dtype()
    space = physical_space(target, False, s.coordinates)
    st_ = (space.get("metric_parts") or {}).get("structure")
    if st_ is None:
        raise ValueError("run_nrpt: the target has no metric_parts['structure'] (the scalable metric)")
    kern, V_fn = _compiled(target, s, space)
    log_names = list(target["log_coordinates"]["names"]) if space.get("log") is not None else None
    if log_names is not None and verbose:
        print(f"[nrpt] sampled in their logarithm (priors unchanged): {', '.join(log_names)}")
    d = int(target["ndim"])
    B = int(s.batch_size)
    k_col = len(st_["shared_idx"]) + st_["n_b"]
    sh_idx, px_idx = np.asarray(st_["shared_idx"], int), np.asarray(st_["pix_idx"], int)
    has_q = target.get("quantity_fn") is not None
    store = open_records(records_path(checkpoint_path))

    def collective(x):
        x = np.asarray(x, np.float64)
        return np.concatenate([x[:, sh_idx], x[:, px_idx].mean(axis=1)], axis=1)

    def done(st):
        return attach_records(st, store)

    st = None
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        st = load_checkpoint(checkpoint_path, records=False)
        if _is_legacy(st):
            raise SamplerStop("nrpt checkpoint: written by the development driver (records inside the checkpoint); "
                              "continue it with spased.dev.nrpt_physical, or start a new run here")
        if _identity_settings(st["settings"]) != _identity_settings(s.to_dict()) or st["version"] != VERSION:
            raise SamplerStop("nrpt checkpoint: settings or version differ")
        if st.get("log_coordinates") != log_names:
            raise SamplerStop(f"nrpt checkpoint: this run samples {st.get('log_coordinates')} in their logarithm, the "
                              f"components now declare {log_names}; restore the declarations or start a new run")
        store.truncate(st.get("record_counts") or {})
        _adopt_execution_settings(st, s)
        _adopt_production_length(st, s, verbose)
        _check_resumed_target(target, st, V_fn, B, dtype, verbose)
        if bool(st.get("has_quantities", False)) != has_q or (
                has_q and list(st.get("quantity_names") or []) != list(target.get("quantity_names") or [])):
            raise SamplerStop(f"nrpt checkpoint: the run records the quantities {st.get('quantity_names')}; give the "
                              f"target the same (it has {target.get('quantity_names')})")
        if st["status"] == "done" or (stop_at_freeze and st["phase"] == "production"):
            return done(st)
    t_unit = time.time()
    if st is None:                                                  # ---- first ladder and states
        rng = _rng(s, _R_REF, 0)
        Xr = np.asarray(target["sample_reference"](rng, int(s.n_reference)), np.float32)
        Vr = _V_batched(V_fn, Xr, B, dtype)
        fl = first_ladder(Vr, int(s.n_chains_initial), 0.5, k_col + 2)    # D3: pair rejection 1/2 (N ~ 2 Lambda)
        if fl is None:
            betas = np.concatenate([[0.0], np.geomspace(min(0.1, 1.0 / max(np.std(Vr), 1e-300)), 1.0,
                                                        int(s.n_chains_initial) - 1)])
            n_hot = 0
        else:
            betas, n_hot = fl
        N = len(betas)
        theta = np.zeros((N, d), np.float32)
        sources = [None] * N
        origin = np.zeros(N, np.int8)
        origin[0] = 1
        rng = _rng(s, _R_INIT, 0)
        theta[0] = Xr[0]
        for k in range(1, N):
            lw = betas[k] * Vr
            w = np.exp(lw - lw.max())
            w /= w.sum()
            if k <= n_hot:
                theta[k] = Xr[rng.choice(len(Xr), p=w)]
                sources[k] = ("reference", (Xr, Vr))
                origin[k] = 1
            else:
                if init_theta is None:
                    raise ValueError("run_nrpt: init_theta is needed for the rungs the reference draws do not support")
                theta[k] = np.asarray(init_theta, np.float32)
                sources[k] = ("start", np.asarray(init_theta, np.float32))
        V = _V_batched(V_fn, theta, B, dtype)
        slot_of, slot_rung = _assign_slots(N, s.bands(N))
        st = {"version": VERSION, "storage": STORAGE_VERSION, "settings": s.to_dict(), "status": "running",
              "betas": betas, "theta": theta, "V": V, "rep": np.arange(N),
              "sources": [sources[int(r_)] for r_ in slot_rung], "slot_of": slot_of, "slot_rung": slot_rung,
              "round": 1, "sweep": 0, "phase": "pilot", "eps_max": np.full(N, float(ps.epsilon_initial)),
              "L_max": np.full(N, int(ps.L_max_initial), int), "dist": [None] * N, "buf": None, "rounds": [],
              "prod": None, "seconds": 0.0, "n_hot_initial": n_hot, "transfer_seconds": 0.0, "origin": origin,
              "birth": np.full(N, -1, np.int32), "gsweep": 0, "n_snaps": 0,
              "target_fingerprint": target.get("fingerprint"), "target_parts": target.get("fingerprint_parts"),
              "has_quantities": has_q, "quantity_names": target.get("quantity_names"),
              "summary_names": summary_names(target), "init_theta_sha256": (
                  None if init_theta is None else _sha(np.asarray(init_theta, np.float32)))}
        if log_names is not None:
            st["log_coordinates"] = log_names
        store.truncate({})
    if starts_at is not None:
        st["starts_at"] = [int(j) for j in starts_at]
    keep_also = set(st.get("starts_at") or ())
    metrics = _Metrics(space, s, st["betas"], st["slot_rung"], st["sources"], verbose=bool(verbose))
    st["sources"] = metrics.sources
    if verbose:
        print(f"[nrpt] N {len(st['betas'])}, {metrics.n_slots} metric slots of {metrics.nbytes_per_metric / 1e9:.3f} GB "
              f"({'resident on the device' if metrics.resident else 'on the host'}), built in "
              f"{metrics.build_seconds:.0f} s; batch {B}; device in use / limit (GB) {_gpu_gb()}")
    st["seconds"] += time.time() - t_unit
    t_unit = time.time()
    n_sweeps_call = 0
    prof = {"sweep": 0.0, "transfer": 0.0, "n": 0, "lockstep": [], "byN": {}}

    def stop(status="stopped"):
        st["status"] = status
        st["seconds"] += time.time() - t_unit
        _save(checkpoint_path, st, store)
        if verbose and prof["n"]:
            n_ = prof["n"]
            print(f"[nrpt] this call: {n_} sweeps, {prof['sweep'] / n_:.2f} s per sweep on average over N "
                  f"{min(prof['byN'])}-{max(prof['byN'])} in the rungs' transitions, of which metric transfers "
                  f"{prof['transfer'] / n_:.2f} s; lockstep efficiency (sum L / (batch x largest L)) "
                  f"{np.mean(prof['lockstep']):.2f}; batch {B}; device in use / limit (GB) {_gpu_gb()}")

    bar = None
    while True:
        betas, theta, V, rep = st["betas"], st["theta"], st["V"], st["rep"]
        N = len(betas)
        r = st["round"]
        prod = st["phase"] == "production"
        n_r = s.production_sweeps if prod else s.round_sweeps(r)
        n_pil = 0 if prod else n_r // 2
        if st["sweep"] == 0 and not prod and st["buf"] is None:
            st["buf"] = {"pilot": {k: [] for k in ("eps", "L", "dH", "acc", "j2", "ediv")},
                         "mom": {"n": np.zeros(N), "sx": np.zeros((N, d)), "sa": np.zeros((N, k_col)),
                                 "saa": np.zeros((N, k_col, k_col))},
                         "swap": [], "acc": [], "ediv": [], "cap": [], "accp": [], "j2": [], "T": [], "ntr": [],
                         "time": {"pilot": _time_bucket(), "tuned": _time_bucket()},
                         "transfer0": st["transfer_seconds"], "t0": st["seconds"]}
            if s.record_warmup:
                store.set_attrs(f"warmup/round_{r:02d}", round=int(r), betas=np.asarray(betas))
        if prod and st["prod"] is None:
            st["prod"] = {"time": _time_bucket(), "transfer0": st["transfer_seconds"], "t0": st["seconds"]}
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
                if st.get("last_snapshot") != f"production sweep {st['sweep']}":
                    _snapshot(st, store, "end")
                _save(checkpoint_path, st, store)
                return done(st)
            st["seconds"] += time.time() - t_unit
            t_unit = time.time()
            if s.dual_averaging and r >= int(s.n_rounds):          # DA: the last round's second half calibrated eps
                _freeze_for_production(st, store, n_r, verbose, s)
                _save(checkpoint_path, st, store)
                if stop_at_freeze:
                    stop("frozen")
                    return done(st)
                continue
            metrics = None
            st, metrics = _end_round(target, space, s, st, store, verbose)
            st["seconds"] += time.time() - t_unit
            t_unit = time.time()
            _save(checkpoint_path, st, store)
            continue
        if (deadline is not None and time.time() > deadline) or (
                stop_after_sweeps is not None and n_sweeps_call >= int(stop_after_sweeps)):
            if bar is not None:
                bar.close()
            stop()
            return done(st)
        j = st["sweep"]
        pilot = (not prod) and j < n_pil
        tag = (_R_PROD, j) if prod else ((_R_PILOT if pilot else _R_TUNED), r, j)
        da_on = s.dual_averaging and not prod and not pilot and st.get("da") is not None
        tb = st["prod"]["time"] if prod else st["buf"]["time"]["pilot" if pilot else "tuned"]
        t_c = time.perf_counter()
        rng = _rng(s, *tag)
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
                if da_on and np.isfinite(st["da"]["logeps"][k]):
                    eps[k] = float(np.exp(st["da"]["logeps"][k]))
        x0 = np.asarray(target["sample_reference"](rng, 1), np.float32)
        theta[0] = x0[0]
        V[0] = float(_V_batched(V_fn, x0, B, dtype)[0])
        st["origin"][0], st["birth"][0] = 2, int(st["gsweep"])
        keys = _keys(s, tag, N)
        out_all = None
        t_sweep = time.perf_counter()
        tb["ref"] += t_sweep - t_c
        order = 1 + np.argsort(L[1:], kind="stable")
        ls_sweep = []
        for b0 in range(0, N - 1, B):
            ks = order[b0:b0 + B]
            nb = len(ks)
            pad = np.concatenate([ks, np.repeat(ks[-1:], B - nb)])
            Md, cd = metrics.get(st["slot_of"][pad])
            out = kern(keys[pad], jnp.asarray(theta[pad], dtype), jnp.asarray(eps[pad], dtype),
                       jnp.asarray(L[pad], jnp.int32), jnp.int32(int(L[pad].max())),
                       jnp.asarray(betas[pad], dtype), Md, cd, jnp.zeros(1, dtype))
            out = [np.asarray(o)[:nb] for o in out]
            ls_sweep.append(float(np.sum(L[ks])) / (B * float(L[pad].max())))
            tb["calls"] += 1
            tb["padded"] += B - nb
            if out_all is None:
                out_all = [np.zeros((N,) + o.shape[1:], o.dtype) for o in out]
            for q, o in enumerate(out):
                out_all[q][ks] = o
        theta[1:] = out_all[0][1:]
        V[1:] = out_all[1][1:].astype(np.float64)
        out_all[5][0] = True
        if s.fill:
            out_all[12][0], out_all[13][0] = 1, 1
        ntr = np.asarray(out_all[12], np.int32).copy() if s.fill else np.ones(N, np.int32)
        ediv = _ediv(out_all, s)
        ediv[0] = False
        dt_sweep = time.perf_counter() - t_sweep
        prof["lockstep"].extend(ls_sweep)
        tb["kernel"] += dt_sweep
        tb["lockstep"] += float(np.mean(ls_sweep))
        tb["steps"] += int(np.sum(L[1:] * ntr[1:]))
        tb["n"] += 1
        prof["sweep"] += dt_sweep
        prof["transfer"] += metrics.transfer_seconds
        prof["n"] += 1
        bn = prof["byN"].setdefault(N, [0.0, 0])
        bn[0] += dt_sweep
        bn[1] += 1
        st["transfer_seconds"] += metrics.transfer_seconds
        metrics.transfer_seconds = 0.0
        t_c = time.perf_counter()
        parity = (j + int(st.get("parity0", 0))) % 2 if prod else j % 2
        a = _swap(theta, V, rep, betas, parity, _rng(s, _R_SWAP, *tag), carry=(st["origin"], st["birth"]))
        tb["swap"] += time.perf_counter() - t_c
        if not np.all(np.isfinite(V)):
            stop("stopped: non-finite V")
            return done(st)
        t_c = time.perf_counter()
        accp = np.clip(out_all[3].astype(np.float32), 0.0, 1.0)
        j2 = out_all[4].astype(np.float32)
        TL = (eps * L).astype(np.float32)
        accp[0], j2[0], TL[0] = 1.0, np.nan, np.nan
        record_q = has_q and (prod or s.record_warmup)
        Qrow = (_quantities(target, theta).astype(np.float32) if record_q else None)
        if prod:
            row = {"V": V.copy(), "swap": a, "acc": _accepted(out_all, s), "ntr": ntr, "accp": accp, "j2": j2,
                   "T": TL, "ediv": ediv, "cap": out_all[10].astype(bool), "coll": out_all[7].astype(np.int32),
                   "maxd": out_all[9].astype(np.int32), "rep": rep.astype(np.int16),
                   "S": _summaries(target, theta).astype(np.float32), "origin": st["origin"].copy(),
                   "birth": st["birth"].copy()}
            if Qrow is not None:
                row["Q"] = Qrow
            store.append("production", row)
            if j % int(s.keep_every) == 0 or j in keep_also:
                store.append("cold", {"theta": theta[-1].copy(), "sweep": np.int64(j)})
            if s.snapshot_every is not None and (j + 1) % int(s.snapshot_every) == 0:
                _snapshot(st, store, f"production sweep {j + 1}")
            tb["record"] += time.perf_counter() - t_c
        else:
            bu = st["buf"]
            if s.record_warmup:
                row = {"V": V.astype(np.float64).copy(), "rep": rep.astype(np.int16),
                       "S": _summaries(target, theta).astype(np.float32), "origin": st["origin"].copy(),
                       "birth": st["birth"].copy(), "coll": out_all[7].astype(np.int32),
                       "maxd": out_all[9].astype(np.int32), "cap": out_all[10].astype(bool),
                       "L": np.asarray(L, np.int32), "ntr": ntr}
                if Qrow is not None:
                    row["Q"] = Qrow
                store.append(f"warmup/round_{r:02d}", row)
            if pilot:
                for kk, v in (("eps", eps), ("L", L), ("dH", out_all[2]), ("acc", out_all[3]), ("j2", out_all[4]),
                              ("ediv", ediv)):
                    bu["pilot"][kk].append(np.asarray(v))
            else:
                mo = bu["mom"]
                x = pk._map_to_w(space, theta[1:])                   # the sampled variables (theta by default)
                ac = collective(x)
                mo["n"][1:] += 1
                mo["sx"][1:] += x
                mo["sa"][1:] += ac
                mo["saa"][1:] += ac[:, :, None] * ac[:, None, :]
                bu["swap"].append(a)
                bu["acc"].append(_accepted(out_all, s))
                bu["ntr"].append(ntr)
                bu["accp"].append(accp)
                bu["j2"].append(j2)
                bu["T"].append(TL)
                bu["ediv"].append(ediv)
                bu["cap"].append(out_all[10].astype(bool))
                if da_on:
                    _da_update(st["da"], accp, s)
            tb["record"] += time.perf_counter() - t_c
            t_c = time.perf_counter()
            if pilot and j == n_pil - 1:                            # end of the pilot half: per-rung distributions
                pil = {kk: np.stack(v) for kk, v in bu["pilot"].items()}
                for k in range(1, N):
                    try:
                        dk, info = pretune_update(pil["eps"][:, k], pil["L"][:, k], pil["dH"][:, k],
                                                  pil["acc"][:, k], pil["j2"][:, k], int(st["L_max"][k]), ps)
                    except SamplerStop:
                        dk = {"eps": pil["eps"][:, k], "L": pil["L"][:, k].astype(int),
                              "p": np.full(n_pil, 1.0 / n_pil)}
                        info = {"eps_next": float(st["eps_max"][k]), "L_max_next": int(st["L_max"][k])}
                    eps_s = None
                    if s.step_limit == "pilot_divergence":
                        try:
                            eps_s = pilot_step_limit(pil["eps"][:, k], pil["ediv"][:, k].astype(bool))
                        except SamplerStop:
                            eps_s = 0.5 * float(np.min(pil["eps"][:, k]))
                    if eps_s is not None:
                        dk = limit_step_distribution(dk, eps_s)
                    st["dist"][k] = dk
                    st["eps_max"][k] = float(info["eps_next"])
                    st["L_max"][k] = int(info["L_max_next"])
                if s.dual_averaging:
                    st["da"] = _da_init(st["dist"], s)
                tb["tune"] += time.perf_counter() - t_c
        st["sweep"] = j + 1
        st["gsweep"] = int(st["gsweep"]) + 1
        n_sweeps_call += 1
        if pilot and j == n_pil - 1 and r >= int(s.n_rounds) and not s.dual_averaging:   # the last pilot: freeze
            st["seconds"] += time.time() - t_unit
            t_unit = time.time()
            _freeze_for_production(st, store, n_pil, verbose, s)
            _save(checkpoint_path, st, store)
            if bar is not None:
                bar.close()
                bar = None
            if stop_at_freeze:
                stop("frozen")
                return done(st)
            continue
        if bar is not None:
            bar.update(1)
        if st["sweep"] % int(s.checkpoint_every) == 0 and (prod or s.record_warmup):
            st["seconds"] += time.time() - t_unit
            t_unit = time.time()
            t_c = time.perf_counter()
            if prod:
                _save(checkpoint_path, st, store)
            else:
                store.flush()                                       # bounded memory; the checkpoint is at round ends
            tb["ckpt"] += time.perf_counter() - t_c


def origin_profile(st):
    """Per rung, the fraction of production sweeps whose state descends from each origin: (N, 3) for 0 = a copy of
    ``init_theta``, 1 = an initial reference draw, 2 = a rung-0 exact draw made during the run."""
    O = np.asarray(st["prod"]["origin"]).astype(int)
    return np.stack([(O == c).mean(axis=0) for c in range(3)], axis=1)


def _mean_rows(rows, N):
    if rows is None or len(rows) == 0:
        return np.full(N, np.nan)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.stack(list(rows)).astype(np.float64), axis=0)


def _movement(rows_accp, rows_j2, N):
    if rows_accp is None or len(rows_accp) == 0:
        return np.full(N, np.nan)
    return _mean_rows([a * b for a, b in zip(rows_accp, rows_j2)], N)


def _round_record(st, sweeps):
    """The finished (or frozen) round's record from its buffer."""
    bu = st["buf"]
    N = len(st["betas"])
    if bu["swap"]:
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rej = 1.0 - np.nanmean(np.stack(bu["swap"]), axis=0)
        rej = np.where(np.isfinite(rej), rej, 1.0)
        Lam = float(np.sum(rej))
    else:
        rej, Lam = None, np.nan
    pil = {kk: np.stack(v) for kk, v in bu["pilot"].items()} if bu["pilot"]["eps"] else None
    da = st.get("da")
    return {"round": st["round"], "N": N, "betas": st["betas"].copy(), "rejection": rej, "Lambda": Lam,
            "local_acceptance": np.mean(np.stack(bu["acc"]), axis=0) if bu["acc"] else np.full(N, np.nan),
            "acc_prob": _mean_rows(bu.get("accp", []), N),
            "movement": _movement(bu.get("accp", []), bu.get("j2", []), N),
            "realised_T": _mean_rows(bu.get("T", []), N),
            "energy_div": np.mean(np.stack(bu["ediv"]), axis=0) if bu["ediv"] else None,
            "cap": np.mean(np.stack(bu["cap"]), axis=0) if bu["cap"] else None,
            "pilot_acc_prob": None if pil is None else np.mean(np.clip(pil["acc"], 0, 1), axis=0),
            "mean_eps": [None if d_ is None else float(d_["p"] @ d_["eps"]) for d_ in st["dist"]],
            "mean_L": [None if d_ is None else float(d_["p"] @ d_["L"]) for d_ in st["dist"]],
            "mean_T": [None if d_ is None else float(d_["p"] @ (np.asarray(d_["eps"]) * np.asarray(d_["L"])))
                       for d_ in st["dist"]],
            "da_eps": None if da is None else np.exp(da["logeps_bar"]),
            "da_eps0": None if da is None else da["eps0"],
            "da_steps": None if da is None else int(da["m"]),
            "time": bu.get("time"), "sweeps": int(sweeps),
            "transfer_seconds": st["transfer_seconds"] - bu["transfer0"], "seconds": st["seconds"] - bu["t0"]}


def _freeze_for_production(st, store, sweeps, verbose, s):
    """The end of the last round's calibration: ladder, metrics and steps frozen together; production starts with
    the next sweep (no relabelling; the DEO parity keeps alternating)."""
    N = len(st["betas"])
    if s.dual_averaging and st.get("da") is not None:
        eps_f = np.exp(st["da"]["logeps_bar"])
        for k in range(1, N):
            d_ = st["dist"][k]
            if d_ is not None and np.isfinite(eps_f[k]):
                st["dist"][k] = {"eps": np.full(len(d_["L"]), float(eps_f[k])), "L": np.asarray(d_["L"]),
                                 "p": np.asarray(d_["p"])}
    rec = _round_record(st, sweeps)
    rec.update(N_next=N, N_proposed=None, metric_fallbacks=0, build_seconds=0.0, frozen=True,
               pilot_only=not s.dual_averaging)
    _snapshot(st, store, f"freeze (round {rec['round']})")
    st["rounds"].append(rec)
    st["buf"] = None
    st["sweep"] = 0
    st["parity0"] = int(sweeps % 2)
    st["phase"] = "production"
    st["frozen_at"] = {"gsweep": int(st["gsweep"]), "seconds": float(st["seconds"])}
    if verbose:
        what = ("pilot half" if not s.dual_averaging else "round incl. dual-averaging calibration")
        print(f"[nrpt] round {rec['round']}: {what} ({sweeps} sweeps, {rec['seconds']:.0f} s) done; ladder (N {N}), "
              f"metrics and step distributions frozen")


def _end_round(target, space, s, st, store, verbose):
    """Ladder, metrics and tuning for the next round from this round's tuned half."""
    rec = _round_record(st, s.round_sweeps(st["round"]))
    bu = st["buf"]
    betas = st["betas"]
    N = len(betas)
    rej, Lam, acc = rec["rejection"], rec["Lambda"], rec["local_acceptance"]
    if rej is None:
        raise RuntimeError("nrpt: a round without tuned-half swaps cannot respace the ladder")
    if st["round"] >= int(s.n_rounds):
        raise RuntimeError("nrpt: the last round ends in _freeze_for_production")
    N_new = max(3, int(np.ceil(2.0 * Lam)) + 1)                   # D3
    _snapshot(st, store, f"round {st['round']} end")
    new = respace_ladder(betas, rej, N_new)
    mp = nearest_slots(new, betas)
    mo = bu["mom"]
    st["origin"] = st["origin"][mp].copy()
    st["birth"] = st["birth"][mp].copy()
    st["theta"] = st["theta"][mp].copy()
    st["V"] = st["V"][mp].copy()
    st["rep"] = np.arange(len(new))
    st["eps_max"] = st["eps_max"][mp].copy()
    st["L_max"] = st["L_max"][mp].copy()
    st["dist"] = [st["dist"][m] for m in mp]

    def moments(m):
        n = mo["n"][m]
        if n < 2:
            return ("moments", None)
        c = mo["sx"][m] / n
        ma = mo["sa"][m] / n
        Ca = (mo["saa"][m] / n - np.outer(ma, ma)) / (1.0 - 1.0 / n)
        return ("moments", (c, 0.5 * (Ca + Ca.T)))
    slot_of, slot_rung = _assign_slots(len(new), s.bands(len(new)))
    src = [moments(mp[int(r_)]) for r_ in slot_rung]
    fb = [st["sources"][int(st["slot_of"][mp[int(r_)]])] for r_ in slot_rung]
    st["betas"] = new
    metrics = _Metrics(space, s, new, slot_rung, src, verbose=bool(verbose), fallback=fb)
    st["sources"], n_fb = metrics.sources, metrics.n_fallback
    st["slot_of"], st["slot_rung"] = slot_of, slot_rung
    rec.update(N_next=len(new), metric_fallbacks=n_fb, build_seconds=metrics.build_seconds)
    st["rounds"].append(rec)
    st["buf"] = None
    st["da"] = None
    st["sweep"] = 0
    st["round"] += 1
    if verbose:
        print(f"[nrpt] round {rec['round']}: N {N} -> {len(new)}, Lambda {Lam:.2f}, mean pair rejection "
              f"{np.mean(rej):.2f}, local acceptance {np.nanmean(acc):.2f}, metric fallbacks {n_fb}, builds "
              f"{metrics.build_seconds:.0f} s, transfers {rec['transfer_seconds']:.0f} s of {rec['seconds']:.0f} s")
    return st, metrics


def _time_lines(tb, label, N, B):
    if not tb or not tb.get("n"):
        return None
    n = tb["n"]
    parts = ", ".join(f"{k} {tb[k] / n:.2f}" for k in _TIME_KEYS)
    tot = sum(tb[k] for k in _TIME_KEYS) / n
    return (f"  {label:16s} {n:5d} sweeps, {tot:6.2f} s per sweep ({parts}); kernel calls {tb['calls'] / n:.1f} per "
            f"sweep, padded slots {tb['padded'] / max(tb['calls'] * B, 1):.1%}, lockstep {tb['lockstep'] / n:.2f}")


def nrpt_report(st, target=None, verbose=True):
    """Rounds table and production diagnostics of a run (with its records attached: :func:`load_checkpoint`):
    round trips, swap rejection, acceptance, E[eps L], numerical reliability, origin profile, and cold-rung tau
    of V, every summary and every named quantity by three estimators with the ESS from the largest. Returns a
    dict; prints the tables with ``verbose``."""
    B = int(st["settings"].get("batch_size", 16))
    out = {"rounds": [{k: r_.get(k) for k in ("round", "N", "Lambda", "N_next", "N_proposed", "metric_fallbacks",
                                              "build_seconds", "transfer_seconds", "seconds", "time", "frozen",
                                              "pilot_only", "sweeps")}
                      for r_ in st["rounds"]]}
    P = st.get("prod")
    warm_s = sum(float(r_["seconds"]) + float(r_["build_seconds"]) for r_ in st["rounds"])
    if P:
        warm_s = float(P["t0"])
    out["warmup_hours"] = warm_s / 3600
    if verbose:
        for r_ in out["rounds"]:
            nsw = r_.get("sweeps") or 2 ** int(r_["round"])
            if r_.get("pilot_only"):
                print(f"round {r_['round']:2d}: N {r_['N']:4d}, pilot half only ({nsw} sweeps, "
                      f"{r_['seconds'] / 60:.1f} min): ladder, metrics and steps frozen here")
            else:
                print(f"round {r_['round']:2d}: N {r_['N']:4d} -> {r_['N_next']:4d}, Lambda {r_['Lambda']:7.2f}, "
                      f"{nsw} sweeps, {r_['seconds'] / 60:6.1f} min (builds {r_['build_seconds'] / 60:.1f}, "
                      f"transfers {r_['transfer_seconds'] / 60:.1f}), metric fallbacks {r_['metric_fallbacks']}")
            tr_ = r_.get("time") or {}
            for ph in ("pilot", "tuned"):
                ln = _time_lines(tr_.get(ph), f"{ph} half", r_["N"], B)
                if ln:
                    print(ln)
        n_w = sum(r_.get("sweeps") or 2 ** int(r_["round"]) for r_ in st["rounds"])
        print(f"warmup: {n_w} sweeps, {out['warmup_hours']:.2f} h incl. builds")
    if not P or P.get("V") is None or len(P["V"]) == 0:
        return out
    N = len(st["betas"])
    n = len(P["V"])
    hrs = st["seconds"] / 3600
    hrs_p = max(st["seconds"] - P["t0"], 1e-9) / 3600
    trips, _ = round_trips(np.stack(P["rep"]), N)
    A = np.stack(P["swap"])
    with np.errstate(invalid="ignore"):
        rej = 1.0 - np.nanmean(A, axis=0)
    S = np.stack(P["S"])
    Vc = np.stack(P["V"])[:, -1]
    names = (st.get("summary_names") or (summary_names(target) if target is not None else
                                         [f"s{i}" for i in range(S.shape[2])]))
    series = [("V", Vc)] + [(nm, S[:, -1, q]) for q, nm in enumerate(names)]
    if P.get("Q") is not None and len(P["Q"]):
        Q = np.stack(P["Q"])
        series += [(f"quantity {nm}", Q[:, -1, q]) for q, nm in enumerate(st.get("quantity_names") or [])]
    taus = {}
    for nm, x in series:
        x = np.asarray(x, np.float64)
        tg, tth, tbm = tau_geyer_ims(x[None, :]), tau_tukey_hanning(x[None, :]), tau_batch_means(x)
        fin = [t for t in (tg, tth, tbm) if np.isfinite(t) and t > 0]
        tmax = max(fin) if fin else np.nan
        ess = n / (2 * tmax) if np.isfinite(tmax) else np.nan
        taus[nm] = {"geyer": tg, "tukey_hanning": tth, "batch_means": tbm, "ess": ess, "ess_per_hour": ess / hrs,
                    "ess_per_production_hour": ess / hrs_p}
    acc_r = np.mean(np.stack(P["acc"]), axis=0)
    mean_T = [np.nan if d_ is None else float(d_["p"] @ (np.asarray(d_["eps"]) * np.asarray(d_["L"])))
              for d_ in st["dist"]]
    out.update(production_sweeps=n, total_hours=hrs, production_hours=hrs_p, round_trips=trips,
               cap_per_rung=np.mean(np.stack(P["cap"]), axis=0), Lambda=float(np.sum(rej)),
               rejection=rej, cold=taus, local_acceptance=acc_r,
               acc_prob=_mean_rows(P.get("accp"), N), mean_T=np.asarray(mean_T),
               movement=_movement(P.get("accp"), P.get("j2"), N),
               energy_div=float(np.mean(np.stack(P["ediv"]))), cap=float(np.mean(np.stack(P["cap"]))),
               max_collisions_per_drift=int(np.max(np.stack(P["maxd"]))),
               transfer_hours=(st["transfer_seconds"] - P["transfer0"]) / 3600, production_time=P.get("time"))
    if P.get("origin") is not None and len(P["origin"]):
        out["origin_profile"] = origin_profile(st)
    if verbose:
        print(f"production {n} sweeps, N {N}, {hrs:.2f} h in all ({out['warmup_hours']:.2f} h warmup incl. builds, "
              f"{hrs_p:.2f} h production); round trips {trips}; Lambda {out['Lambda']:.2f}")
        if "origin_profile" in out:
            fin = np.asarray(P["origin"][-1], int)
            print(f"lineage origins at the end: {int(np.sum(fin == 0))} rungs descend from the start, "
                  f"{int(np.sum(fin == 1))} from the initial reference draws, {int(np.sum(fin == 2))} from rung-0 "
                  "draws made during the run")
        ln = _time_lines(P.get("time"), "production", N, B)
        if ln:
            print(ln)
        print(f"energy div {out['energy_div']:.2%}, cap {out['cap']:.2%}, max collisions per drift "
              f"{out['max_collisions_per_drift']}")
        print(f"{'cold rung':28s} {'tau Geyer':>9s} {'tau TH':>7s} {'tau BM':>7s} {'ESS':>7s} {'ESS/h all':>10s} "
              f"{'ESS/h prod':>11s}   (ESS from the largest tau; Geyer assumes reversibility)")
        for nm, t in taus.items():
            print(f"{nm:28s} {t['geyer']:9.1f} {t['tukey_hanning']:7.1f} {t['batch_means']:7.1f} {t['ess']:7.0f} "
                  f"{t['ess_per_hour']:10.2f} {t['ess_per_production_hour']:11.2f}")
    return out


# ---------------------------------------------------------------------------
# after a run: fixed-beta chains with the frozen production kernel
# ---------------------------------------------------------------------------

def _run_settings(st):
    fields = {f.name for f in dataclasses.fields(NRPTSettings)}
    return NRPTSettings(**{"min_round_sweeps": 2, "coordinates": "physical", **{k: v for k, v in st["settings"].items() if k in fields}})


def _sha(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a))
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()[:20]


def run_digest(st):
    """The identity of a run's frozen production kernel and target: settings (identity part), VERSION, target
    parts, ladder, metric slots and their build moments, and step distributions (content hash)."""
    h = hashlib.sha256()
    h.update(json.dumps({"version": st.get("version"), "settings": _identity_settings(st["settings"]),
                         "target": st.get("target_parts") or st.get("target_fingerprint")},
                        sort_keys=True, default=str).encode())
    parts = [np.asarray(st["betas"]), np.asarray(st["slot_of"]), np.asarray(st["slot_rung"])]
    for src in st["sources"]:
        if src[1] is not None:
            parts += [np.asarray(src[1][0], np.float64), np.asarray(src[1][1], np.float64)]
    for d_ in st["dist"]:
        if d_ is not None:
            parts += [np.asarray(d_["eps"], np.float64), np.asarray(d_["L"]), np.asarray(d_["p"], np.float64)]
    h.update(_sha(*parts).encode())
    return h.hexdigest()[:20]


def _kernel_digest(kernel):
    h = hashlib.sha256()
    c, Ca = kernel["source"][1]
    for a in (c, Ca, kernel["dist"]["eps"], kernel["dist"]["L"], kernel["dist"]["p"]):
        h.update(np.ascontiguousarray(np.asarray(a, np.float64)).tobytes())
    h.update(f"{int(kernel['rung'])},{int(kernel['build_rung'])}".encode())
    return h.hexdigest()[:16]


def rebuild_rung_kernel(target, st, rung, states, theta0, n_pilot=None, seed=0, verbose=1, progress=True):
    """A rebuilt production kernel for rung ``rung`` of a FINISHED run ``st``: the run's own construction with a
    different metric source (the uniform-weight moments of ``states``) and a fresh Buchholz pilot started at
    ``theta0`` (C, d). A diagnostic arm for :func:`run_fixed_beta` (``kernel=``), not a sampler setting.
    Returns the kernel dict with its content ``digest``."""
    from ..utils.progress import tqdm
    from .target import check_same_target
    s = _run_settings(st)
    if st.get("status") != "done":
        raise ValueError("rebuild_rung_kernel: needs a finished run")
    if s.dual_averaging:
        raise ValueError("rebuild_rung_kernel: Buchholz runs only")
    check_same_target(target, st.get("target_parts"))
    rung = int(rung)
    if not 1 <= rung < len(st["betas"]):
        raise ValueError("rebuild_rung_kernel: rung in 1..N-1")
    states = np.asarray(states, np.float64)
    theta0 = np.asarray(theta0, np.float32)
    if states.ndim != 2 or len(states) < 2 or theta0.ndim != 2 or states.shape[1] != theta0.shape[1]:
        raise ValueError("rebuild_rung_kernel: states (n >= 2, d) and theta0 (C, d)")
    ps = PilotRule()
    n_pil = int(n_pilot) if n_pilot is not None else s.round_sweeps(s.n_rounds) // 2
    if n_pil < 1:
        raise ValueError("rebuild_rung_kernel: n_pilot >= 1")
    space = physical_space(target, False, s.coordinates)
    kern, _ = _compiled(target, s, space)
    dtype = _float_dtype()
    B = int(s.batch_size)
    C = len(theta0)
    beta = float(st["betas"][rung])
    build_rung = int(st["slot_rung"][int(st["slot_of"][rung])])
    t0 = time.perf_counter()
    metrics = _Metrics(space, s, st["betas"], np.array([build_rung]), [("states", states)], verbose=bool(verbose))
    build_seconds = time.perf_counter() - t0
    eps_max, L_max = float(st["eps_max"][rung]), int(st["L_max"][rung])
    rec = {k: [] for k in ("eps", "L", "dH", "acc", "j2", "ediv")}
    th = theta0.copy()
    n_sw = -(-n_pil // C)
    t0 = time.perf_counter()
    bar = tqdm(total=n_sw, desc="[nrpt rebuilt pilot]") if progress else None
    for j in range(n_sw):
        rng = np.random.default_rng([int(s.seed), _R_REBUILT_PILOT, int(seed), j])
        eps = rng.uniform(0.0, eps_max, C)
        L = rng.integers(1, L_max + 1, C)
        keys = _keys(s, (_R_REBUILT_PILOT, int(seed), j), C)
        order = np.argsort(L, kind="stable")
        out_all = None
        for b0 in range(0, C, B):
            ks = order[b0:b0 + B]
            nb = len(ks)
            pad = np.concatenate([ks, np.repeat(ks[-1:], B - nb)])
            Md, cd = metrics.get(np.zeros(B, int))
            out = kern(keys[pad], jnp.asarray(th[pad], dtype), jnp.asarray(eps[pad], dtype),
                       jnp.asarray(L[pad], jnp.int32), jnp.int32(int(L[pad].max())), jnp.full(B, beta, dtype),
                       Md, cd, jnp.zeros(1, dtype))
            out = [np.asarray(o)[:nb] for o in out]
            if out_all is None:
                out_all = [np.zeros((C,) + o.shape[1:], o.dtype) for o in out]
            for q, o in enumerate(out):
                out_all[q][ks] = o
        th = out_all[0].astype(np.float32)
        for kk, v in (("eps", eps), ("L", L), ("dH", out_all[2]), ("acc", out_all[3]), ("j2", out_all[4]),
                      ("ediv", _ediv(out_all, s))):
            rec[kk].append(np.asarray(v))
        if bar is not None:
            bar.update(1)
    if bar is not None:
        bar.close()
    pil = {kk: np.concatenate(v)[:n_pil] for kk, v in rec.items()}
    try:
        dk, info = pretune_update(pil["eps"], pil["L"], pil["dH"], pil["acc"], pil["j2"], L_max, ps)
    except SamplerStop:
        dk = {"eps": pil["eps"], "L": pil["L"].astype(int), "p": np.full(n_pil, 1.0 / n_pil)}
        info = {"eps_next": eps_max, "L_max_next": L_max}
    if s.step_limit == "pilot_divergence":
        try:
            eps_s = pilot_step_limit(pil["eps"], pil["ediv"].astype(bool))
        except SamplerStop:
            eps_s = 0.5 * float(np.min(pil["eps"]))
        dk = limit_step_distribution(dk, eps_s)
    pilot_seconds = time.perf_counter() - t0
    kernel = {"rung": rung, "beta": beta, "build_rung": build_rung, "build_beta": float(st["betas"][build_rung]),
              "source": metrics.sources[0], "dist": dk, "pilot": pil,
              "eps_max": eps_max, "L_max": L_max, "eps_max_next": float(info["eps_next"]),
              "L_max_next": int(info["L_max_next"]), "build_seconds": build_seconds, "pilot_seconds": pilot_seconds,
              "n_pilot": n_pil, "n_states": len(states), "parent": run_digest(st)}
    kernel["digest"] = _kernel_digest(kernel)
    if verbose:
        p = np.asarray(dk["p"])
        print(f"[nrpt rebuilt] rung {rung} (beta {beta:.4g}): metric built at rung {build_rung} from {len(states)} "
              f"states ({build_seconds:.0f} s); pilot {n_pil} draws over {C} chains ({pilot_seconds:.0f} s); selected "
              f"E[eps L] {p @ (dk['eps'] * dk['L']):.3g}")
    return kernel


def _fixed_beta_sweep(kern, metrics, slots, dists, rungs, betas, theta, s, seed, j, dtype):
    """Sweep ``j`` of chains at the fixed ``rungs``: each draws its step and length from its rung's distribution and moves with
    the metric in ``slots``. Random numbers depend only on ``(s.seed, seed, j)``. Returns ``(kernel outputs per chain, eps, L)``."""
    B, C = int(s.batch_size), len(rungs)
    rng = np.random.default_rng([int(s.seed), _R_FIXED, int(seed), j])
    eps, L = np.zeros(C), np.ones(C, int)
    for c, k in enumerate(rungs):
        dk = dists[k]
        i = rng.choice(len(dk["p"]), p=dk["p"])
        eps[c], L[c] = dk["eps"][i], dk["L"][i]
    keys = _keys(s, (_R_FIXED, int(seed), j), C)
    order = np.argsort(L, kind="stable")
    out_all = None
    for b0 in range(0, C, B):
        ks = order[b0:b0 + B]
        nb = len(ks)
        pad = np.concatenate([ks, np.repeat(ks[-1:], B - nb)])
        Md, cd = metrics.get(slots[pad])
        out = kern(keys[pad], jnp.asarray(theta[pad], dtype), jnp.asarray(eps[pad], dtype),
                   jnp.asarray(L[pad], jnp.int32), jnp.int32(int(L[pad].max())),
                   jnp.asarray(betas[rungs[pad]], dtype), Md, cd, jnp.zeros(1, dtype))
        out = [np.asarray(o)[:nb] for o in out]
        if out_all is None:
            out_all = [np.zeros((C,) + o.shape[1:], o.dtype) for o in out]
        for q, o in enumerate(out):
            out_all[q][ks] = o
    return out_all, eps, L


def run_fixed_beta(target, st, rungs, theta0, n_sweeps, seed=0, checkpoint_path=None, time_budget=None, verbose=1,
                   progress=True, stop_after_sweeps=None, kernel=None):
    """Chains at fixed rungs of a FINISHED run ``st``, each with exactly that rung's production kernel (or a
    :func:`rebuild_rung_kernel` result), without swaps: a diagnostic of the run's own kernel, not a sampler.

    The checkpoint's identity (refused when it differs): the parent run (:func:`run_digest`), the target's
    fingerprint parts, the rungs, the seed, the exact starts (content hash of ``theta0``) and the kernel's digest.
    Not the length: a checkpoint asked for more sweeps continues exactly (streams depend only on (seed, sweep)).
    Returns the record dict (``status`` "done" / "stopped")."""
    from ..utils.progress import tqdm
    from .target import check_same_target
    s = _run_settings(st)
    if st.get("status") != "done":
        raise ValueError("run_fixed_beta: needs a finished run (frozen production kernel)")
    check_same_target(target, st.get("target_parts"))
    rungs = np.asarray(rungs, int)
    theta0 = np.asarray(theta0, np.float32)
    if rungs.ndim != 1 or len(rungs) != len(theta0) or rungs.min() < 1 or rungs.max() >= len(st["betas"]):
        raise ValueError("run_fixed_beta: rungs (C,) in 1..N-1 and theta0 (C, d)")
    if kernel is not None and np.any(rungs != int(kernel["rung"])):
        raise ValueError(f"run_fixed_beta: the rebuilt kernel is for rung {kernel['rung']} only")
    if kernel is not None and _kernel_digest(kernel) != kernel["digest"]:
        raise ValueError("run_fixed_beta: the kernel's contents differ from its digest")
    parent = run_digest(st)
    if kernel is not None and kernel.get("parent") not in (None, parent):
        raise ValueError("run_fixed_beta: the rebuilt kernel belongs to another run")
    space = physical_space(target, False, s.coordinates)
    kern, V_fn = _compiled(target, s, space)
    dtype = _float_dtype()
    B = int(s.batch_size)
    C = len(rungs)
    betas = np.asarray(st["betas"], np.float64)
    n_sweeps = int(n_sweeps)
    sig = {"parent": parent, "target": json.dumps(st.get("target_parts"), sort_keys=True, default=str),
           "rungs": rungs.tolist(), "seed": int(seed), "starts": _sha(theta0),
           "kernel": None if kernel is None else kernel["digest"], "version": VERSION}
    fx = None
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        with open(checkpoint_path, "rb") as f:
            fx = pickle.load(f)
        old = fx.get("signature")
        if not isinstance(old, dict):
            raise SamplerStop("run_fixed_beta checkpoint: written by the development driver (its identity cannot "
                              "be verified here); continue it with spased.dev.nrpt_physical or start a new one")
        diff = sorted(k for k in set(old) | set(sig) if old.get(k) != sig.get(k))
        if diff:
            raise SamplerStop(f"run_fixed_beta checkpoint: {diff} differ from this call's")
        if n_sweeps < int(fx["sweep"]):
            raise ValueError(f"run_fixed_beta: n_sweeps {n_sweeps} is below the {int(fx['sweep'])} sweeps already done")
        if n_sweeps != int(fx["n_sweeps"]):
            fx.setdefault("length_changes", []).append({"old": int(fx["n_sweeps"]), "new": n_sweeps,
                                                        "sweep": int(fx["sweep"])})
            fx["n_sweeps"] = n_sweeps
        if int(fx["sweep"]) >= n_sweeps:
            fx["status"] = "done"
            return fx
    if fx is None:
        fx = {"version": VERSION, "signature": sig, "n_sweeps": n_sweeps, "rungs": rungs, "betas": betas[rungs],
              "theta0": theta0.copy(), "theta": theta0.copy(), "V": _V_batched(V_fn, theta0, B, dtype), "sweep": 0,
              "status": "running", "seconds": 0.0,
              "rec": {k: [] for k in ("V", "S", "Q", "accp", "ediv", "cap", "eps", "L", "ntr")}}
    if kernel is None:
        for k in np.unique(rungs):
            if st["dist"][k] is None:
                raise ValueError(f"run_fixed_beta: rung {k} has no frozen step distribution")
        metrics = _Metrics(space, s, st["betas"], st["slot_rung"], st["sources"], verbose=bool(verbose))
        slots = np.asarray(st["slot_of"])[rungs]
        dists = st["dist"]
    else:
        metrics = _Metrics(space, s, st["betas"], np.array([int(kernel["build_rung"])]), [kernel["source"]],
                           verbose=bool(verbose))
        slots = np.zeros(C, int)
        dists = {int(kernel["rung"]): kernel["dist"]}
    t0 = time.time()
    deadline = None if time_budget is None else t0 + float(time_budget)
    bar = tqdm(total=int(n_sweeps), initial=fx["sweep"], desc="[nrpt fixed-beta]") if progress else None
    n_call = 0

    def save():
        if checkpoint_path is not None:
            tmp = checkpoint_path + ".tmp"
            with open(tmp, "wb") as f:
                pickle.dump(fx, f, protocol=4)
            os.replace(tmp, checkpoint_path)

    while fx["sweep"] < int(n_sweeps):
        if (deadline is not None and time.time() > deadline) or (
                stop_after_sweeps is not None and n_call >= int(stop_after_sweeps)):
            break
        n_call += 1
        j = fx["sweep"]
        out_all, eps, L = _fixed_beta_sweep(kern, metrics, slots, dists, rungs, betas, fx["theta"], s, seed, j, dtype)
        fx["theta"] = out_all[0].astype(np.float32)
        fx["V"] = out_all[1].astype(np.float64)
        R = fx["rec"]
        R["V"].append(fx["V"].copy())
        R["S"].append(_summaries(target, fx["theta"]).astype(np.float32))
        if target.get("quantity_fn") is not None:
            R["Q"].append(_quantities(target, fx["theta"]).astype(np.float32))
        R["accp"].append(np.clip(out_all[3].astype(np.float32), 0.0, 1.0))
        R["ediv"].append(_ediv(out_all, s))
        R["cap"].append(out_all[10].astype(bool))
        R["eps"].append(eps.astype(np.float32))
        R["L"].append(L.astype(np.int32))
        R["ntr"].append(np.asarray(out_all[12], np.int32).copy() if s.fill else np.ones(C, np.int32))
        fx["sweep"] = j + 1
        if bar is not None:
            bar.update(1)
        if fx["sweep"] % int(s.checkpoint_every) == 0:
            fx["seconds"] += time.time() - t0
            t0 = time.time()
            save()
    if bar is not None:
        bar.close()
    fx["seconds"] += time.time() - t0
    fx["status"] = "done" if fx["sweep"] >= int(n_sweeps) else "stopped"
    save()
    return fx


# ---------------------------------------------------------------------------
# explore, then sample
# ---------------------------------------------------------------------------

def start_sweeps(n_explore, n_chains):
    """The exploration's production sweeps whose beta = 1 states start the chains: evenly spaced, first to last."""
    return np.linspace(0, int(n_explore) - 1, int(n_chains)).astype(int)


def chain_starts(st):
    """``(n_chains, ndim)`` starts of :func:`run_chains`: the beta = 1 states at ``st["starts_at"]``."""
    if st.get("starts_at") is None:
        raise ValueError("chain_starts: the run kept no starts (run_nrpt(starts_at=...))")
    sweeps = np.asarray(st["prod"]["cold_sweep"], int)
    at = np.searchsorted(sweeps, st["starts_at"])
    if at.max(initial=0) >= len(sweeps) or np.any(sweeps[at] != st["starts_at"]):
        raise SamplerStop("chain_starts: the exploration has not reached every start")
    return np.asarray(st["prod"]["cold"], np.float32)[at]


def run_chains(target, st, starts, n_sweeps, checkpoint_path=None, time_budget=None, keep_every=10, checkpoint_every=50,
               verbose=1, progress=True, stop_after_sweeps=None):
    """The second half of "explore, then sample": chains at beta = 1 from ``starts`` ``(C, ndim)``, with the frozen cold kernel
    (metric, step sizes, lengths) of the finished ladder ``st`` and no swaps. The transitions are those of
    :func:`run_fixed_beta` with seed 0; here the states are kept and the records live outside the checkpoint.

    Resumable, and a finished run asked for more sweeps continues exactly. Refused when the ladder, the starts or the target
    are not those it began with. Chains that never leave the solution they started in are not weighted against each other:
    :func:`~spased.inference.autocorr.assess_trace` then finds them apart. Returns the state with its records
    (:func:`load_chains`)."""
    from ..utils.progress import tqdm
    from .target import check_same_target
    s = _run_settings(st)
    if st.get("status") != "done":
        raise ValueError("run_chains: needs a finished exploration (frozen kernel)")
    check_same_target(target, st.get("target_parts"))
    starts = np.asarray(starts, np.float32)
    if starts.ndim != 2 or starts.shape[1] != int(target["ndim"]):
        raise ValueError("run_chains: starts (C, ndim)")
    C, n_sweeps, top = len(starts), int(n_sweeps), len(st["betas"]) - 1
    if st["dist"][top] is None:
        raise ValueError("run_chains: the coldest rung has no frozen step distribution")
    space = physical_space(target, False, s.coordinates)
    kern, V_fn = _compiled(target, s, space)
    dtype = _float_dtype()
    store = open_records(records_path(checkpoint_path))
    sig = {"parent": run_digest(st), "starts": _sha(starts), "version": VERSION}
    fx = None
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        with open(checkpoint_path, "rb") as f:
            fx = pickle.load(f)
        diff = sorted(k for k in sig if fx["signature"].get(k) != sig[k])
        if diff:
            raise SamplerStop(f"run_chains checkpoint: {diff} differ from this call's (another ladder or other starts)")
        if n_sweeps < int(fx["sweep"]):
            raise ValueError(f"run_chains: n_sweeps {n_sweeps} is below the {int(fx['sweep'])} sweeps already done")
        store.truncate(fx["record_counts"])
        fx["n_sweeps"] = n_sweeps
    if fx is None:
        store.truncate({})
        fx = {"version": VERSION, "storage": STORAGE_VERSION, "signature": sig, "n_chains": C, "n_sweeps": n_sweeps, "sweep": 0,
              "theta": starts.copy(), "V": _V_batched(V_fn, starts, int(s.batch_size), dtype), "status": "running", "seconds": 0.0}
    t0 = time.time()
    deadline = None if time_budget is None else t0 + float(time_budget)
    n_call, stopped = 0, None

    def save(status):
        nonlocal t0
        fx["status"] = status
        fx["seconds"] += time.time() - t0
        t0 = time.time()
        _save(checkpoint_path, fx, store)

    if fx["sweep"] < n_sweeps:
        slot = int(st["slot_of"][top])
        metrics = _Metrics(space, s, st["betas"], np.array([int(st["slot_rung"][slot])]), [st["sources"][slot]], verbose=False)
        rungs, slots, betas = np.full(C, top), np.zeros(C, int), np.asarray(st["betas"], np.float64)
        if verbose:
            print(f"[nrpt] {C} chains at beta = 1 from the ladder's cold states, sweep {fx['sweep']} of {n_sweeps}")
        bar = tqdm(total=n_sweeps, initial=fx["sweep"], desc=f"[nrpt] {C} chains at beta = 1") if progress else None
        while fx["sweep"] < n_sweeps:
            if (deadline is not None and time.time() > deadline) or (
                    stop_after_sweeps is not None and n_call >= int(stop_after_sweeps)):
                stopped = "stopped"
                break
            j = fx["sweep"]
            out, eps, L = _fixed_beta_sweep(kern, metrics, slots, st["dist"], rungs, betas, fx["theta"], s, 0, j, dtype)
            V = out[1].astype(np.float64)
            if not np.all(np.isfinite(V)):
                stopped = "stopped: non-finite V"
                break
            fx["theta"], fx["V"] = out[0].astype(np.float32), V
            row = {"V": V, "S": _summaries(target, fx["theta"]).astype(np.float32), "acc": np.asarray(_accepted(out, s), np.float32),
                   "accp": np.clip(out[3].astype(np.float32), 0.0, 1.0), "ediv": _ediv(out, s), "cap": out[10].astype(bool),
                   "eps": eps.astype(np.float32), "L": L.astype(np.int32)}
            if target.get("quantity_fn") is not None:
                row["Q"] = _quantities(target, fx["theta"]).astype(np.float32)
            store.append("chains", row)
            if j % int(keep_every) == 0:
                store.append("states", {"theta": fx["theta"].copy(), "sweep": np.int64(j)})
            fx["sweep"] = j + 1
            n_call += 1
            if bar is not None:
                bar.update(1)
            if fx["sweep"] % int(checkpoint_every) == 0:
                save("running")
        if bar is not None:
            bar.close()
    save(stopped or "done")
    return _with_chain_records(fx, store)


def _with_chain_records(fx, store):
    states = store.read("states") or {}
    d = fx["theta"].shape[1]
    return dict(fx, rec=store.read("chains") or {}, kept=states.get("theta", np.zeros((0, fx["n_chains"], d), np.float32)),
                kept_sweep=np.asarray(states.get("sweep", np.zeros(0, int)), int))


def load_chains(path):
    """The chains of :func:`run_chains`: ``rec`` (per sweep and chain: V, S, Q, acceptance, divergences ...), ``kept``
    ``(n, n_chains, ndim)`` states and their ``kept_sweep``."""
    from .records import RecordStore
    with open(path, "rb") as f:
        fx = pickle.load(f)
    return _with_chain_records(fx, RecordStore(records_path(path)))
