"""
engine.py -- the global-sampling engine behind pipeline stages 4-6.

The stage functions (:mod:`spased.dev.regional.stages`) drive one engine per
work directory; its bookkeeping is ``restart/pipeline_state.pkl`` and one
resumable driver checkpoint per sampler run. Every completed sweep of every
run (all temperatures, warmup and production) goes to the stage's HDF5
store (:class:`~spased.fitting.storage.SampleStore`); the engine reads
states from there instead of keeping thinned snapshots.

- warmup (stage 4): the exploration ladder's adaptation (``warmup``), from
  the initialization's starts, with frozen settings at its end;
- exploration (stage 5): the ladder's production, fixed-beta discovery lanes
  at rungs chosen from its communication profile (own states and quenches
  from hotter rungs), kinetic sets per rung (spectral-gap rule, a single set
  allowed), heating lanes from every beta = 1 candidate and beta = 1
  confirmation lanes for candidates held by few lanes, the tree from
  measured crossings, frozen region constraints (held out by lane; a split
  that cannot be validated -> incomplete; a collapsed root -> one coarse
  region checked in stage 6);
- sampling (stage 6): per split, anchor lanes (child log-odds); per node,
  two restricted ladders (edge-wise BAR); chunked settling with pre-stated
  gates, then fresh production windows; region weights with bootstrap
  uncertainty and per-sample weights, or an explicit incomplete result.

All numerical rules come from the resolved sampling configuration
(:meth:`SamplingConfig.engine_settings`); nothing has a hidden default here.
"""

import os
import pickle
import time
import zlib

import numpy as np

from . import hierarchy as H
from .msm import kinetic_sets
from .production import run_production_ladder, sampler_manifest
from .jax_pt import fixed_temperature_start, region_constraint, _region_inside_np
from ...fitting.storage import SampleStore, read_run

__all__ = ["Engine"]

_STAGES = ("warmup", "explore", "discover", "heat", "freeze", "estimate", "combine", "done")
# settings of the heating lanes: restart_from="heat" reruns them only when one of these changes
_HEAT_SETTINGS = ("n_heat_lanes", "n_disc", "disc_burn", "pool_stride", "seed")
# the stage file each engine step writes its sweeps to
_STAGE_OF = {"warmup": "warmup", "explore": "exploration", "discover": "exploration",
             "heat": "exploration", "freeze": "exploration", "estimate": "sampling",
             "combine": "sampling", "done": "sampling"}


def _save(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def _load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _reseed(start, seed, tag):
    """Own random streams for a run started by ``fixed_temperature_start``, which copies
    the source run's JAX key and host generator: both from ``(seed, tag)``, so runs with
    different tags (e.g. the two ladders of a segment) are independent, not coupled."""
    ss = np.random.SeedSequence([int(seed), zlib.crc32(str(tag).encode())])
    k_jax, k_host = ss.spawn(2)
    start["state"]["key"] = k_jax.generate_state(2).astype(np.uint32)
    start["state"]["rng_state"] = np.random.default_rng(k_host).bit_generator.state
    return start


def _n_rec(res):
    return len(res.get("V", [])) if res is not None else 0


def _stack(cons):
    return {k: np.stack([np.asarray(c[k], float) for c in cons]) for k in
            ("mu", "sd", "Q", "w", "c", "side")}


def _inside(cons, S, V):
    """States inside the region ``cons`` (a list of constraints; [] = all)."""
    V = np.asarray(V, float)
    if not cons:
        return np.isfinite(V)
    return _region_inside_np(S, V, _stack(cons))


def _with_zero_v(kind, m):
    """A split classifier fitted on the summaries, extended by the V feature
    with zero weight (the region constraints read summaries + V)."""
    m = dict(m)
    m["mu"] = np.append(np.asarray(m["mu"], float), 0.0)
    m["sd"] = np.append(np.asarray(m["sd"], float), 1.0)
    if kind == "lda":
        m["w"] = np.append(np.asarray(m["w"], float), 0.0)
    else:
        cl = []
        for mean, P, ld, lp in m["cl"]:
            P2 = np.zeros((P.shape[0] + 1,) * 2)
            P2[:-1, :-1] = P
            cl.append((np.append(mean, 0.0), P2, ld, lp))
        m["cl"] = cl
    return m


class Engine:
    """The resumable global-sampling engine of one work directory.

    Parameters
    ----------
    observations, model, sps, spatial_priors :
        The prepared scene (model-grid observations, the model, its spectral
        components and spatial priors).
    restart_dir : str
        Bookkeeping and driver checkpoints.
    stage_files : dict
        ``{"warmup", "exploration", "sampling"}`` -> HDF5 stage files that
        receive every sweep.
    settings : dict
        :meth:`SamplingConfig.engine_settings` (the rules of stages 5-6).
    production : dict
        :meth:`SamplingConfig.production_settings` (kernel, ladder, warmup,
        preconditioner bands).
    init : dict, optional
        ``{"seeds", "log_posterior", "theta_ref"}`` from the initialization
        (stored at the first call; later calls read it back).
    storage : dict
        ``{"flush_every", "min_free_gb"}``.
    """

    def __init__(self, observations, model, sps, spatial_priors, restart_dir, stage_files,
                 settings, production, init=None, storage=None, time_budget=None, verbose=1):
        self.obs, self.model, self.sps, self.priors = observations, model, sps, spatial_priors
        self.dir = restart_dir
        os.makedirs(restart_dir, exist_ok=True)
        self.files = dict(stage_files)
        self.storage = dict(storage or {})
        self.production = dict(production)
        self.state_path = os.path.join(restart_dir, "pipeline_state.pkl")
        self.t0 = time.time()
        self.deadline = None if time_budget is None else self.t0 + float(time_budget)
        self.verbose = verbose
        if os.path.exists(self.state_path):
            self.ST = _load(self.state_path)
            self.S = self.ST["settings"]
        else:
            if init is None:
                raise ValueError("Engine: a new run needs the initialization's starts")
            self.S = dict(settings)
            self.ST = {"version": 2, "settings": self.S, "stage": "warmup", "seconds": 0.0,
                       "log": [], "init": dict(init), "runs": {}}
        self.rng = np.random.default_rng(int(self.S["seed"]))
        # chunk calls of stage 6 show their own (transient) bar with the measured time left
        self.chunk_progress = "transient" if verbose else False

    def restart(self, stage, settings):
        """Rerun from ``stage`` ("discover", "heat", "freeze" or "estimate") on
        the stored exploration and discovery data, with ``settings`` applied:
        everything computed from that stage on is discarded, except that
        "heat" keeps a stored heating run unless a heating setting changes
        (the confirmation lanes and the tree are redone)."""
        order = ("discover", "heat", "freeze", "estimate")
        if stage not in order:
            raise ValueError(f"restart_from must be one of {order}")
        if _STAGES.index(self.ST["stage"]) < _STAGES.index(stage):
            raise ValueError(f"restart_from={stage!r}: the run has not reached that stage yet "
                             f"(it is at {self.ST['stage']!r})")
        i = order.index(stage)
        P = self.ST.get("partition", {})
        if i <= 0:
            self.ST.pop("partition", None)
        if i <= 1:
            old = self.ST["settings"]
            if i == 0 or any(settings.get(k, old.get(k)) != old.get(k) for k in _HEAT_SETTINGS):
                self.ST.pop("heat", None)
            self.ST.pop("confirm", None)
            for k in ("tree", "rung_label_counts", "incomplete", "label_clf", "confirm_labels"):
                P.pop(k, None)
        if i <= 2:
            for k in ("nodes", "root", "regions", "splits", "collapsed", "leaves", "coarse_root",
                      "unvalidated"):
                P.pop(k, None)
            if "kinetic" in P:                       # the discovery result, not a later collapse
                P["single"] = P["kinetic"][-1]["n_sets"] == 1
        # an "estimate" restart keeps the regions, so the ladder rows since they froze keep
        # counting toward ladder_patience (no second wait before restricted runs)
        for k in ("parts", "dominance", "checks") + (("freeze_row",) if i <= 2 else ()):
            self.ST.pop(k, None)
        self.ST["log"] = []
        if os.path.exists(self.path("pipeline_result.pkl")):
            os.remove(self.path("pipeline_result.pkl"))
        self.ST["settings"].update(settings)
        self.ST.setdefault("restarts", []).append({"stage": stage, "settings": dict(settings),
                                                   "time": time.time()})
        self.ST["stage"] = stage
        self.note(f"restart from stage {stage!r} with {sorted(settings) or 'the stored settings'}")
        _save(self.state_path, self.ST)

    # ---- helpers ----------------------------------------------------------
    def note(self, msg):
        if self.verbose:
            print(f"[pipeline] {msg}", flush=True)

    def path(self, name):
        return os.path.join(self.dir, name)

    def remaining(self):
        return np.inf if self.deadline is None else self.deadline - time.time()

    def save(self):
        self.ST["seconds"] = self.ST.get("seconds", 0.0)
        _save(self.state_path, self.ST)

    @staticmethod
    def run_name(file):
        return os.path.splitext(os.path.basename(file))[0]

    def run_files(self):
        """The stage files that may hold sweeps of a run, in stage order."""
        return [self.files[k] for k in ("warmup", "exploration", "sampling") if k in self.files]

    def stage_file(self):
        return self.files[_STAGE_OF[self.ST["stage"]]]

    def ladder(self, file, continue_from, num_sweeps, **kw):
        """One sampler call, resumable through ``file``; every sweep goes to
        the current stage's HDF5 store."""
        run = self.run_name(file)
        store = SampleStore(self.stage_file(), run, previous_files=self.run_files(),
                            min_free_bytes=int(float(self.storage.get("min_free_gb", 2.0))
                                               * 1024 ** 3),
                            flush_every=int(self.storage.get("flush_every", 16)))
        args = dict(self.production)
        args.update(kw)
        args.setdefault("keep_every", 10 ** 9)          # the store keeps every sweep
        args.setdefault("keep_ladder_every", None)
        args.setdefault("rng_seed", int(self.S["seed"]))
        args.pop("final_report", None)
        budget = self.remaining()
        t = time.time()
        res = run_production_ladder(
            self.obs, self.model, self.sps, self.priors, continue_from=continue_from,
            num_sweeps=int(num_sweeps), checkpoint_path=self.path(file),
            time_budget=None if not np.isfinite(budget) else max(budget, 30.0),
            verbose=self.verbose, sweep_store=store, final_report=False, **args)
        self.ST["seconds"] += time.time() - t
        self.ST.setdefault("runs", {})[run] = file
        if not os.path.exists(self.path(file)):           # the driver checkpoints; a start file
            _save(self.path(file), res)                  # replaced before any sweep is saved
        if res.get("stop_reason") == "disk":
            self.ST["paused"] = "disk"
        return res

    # ---- states from the store ------------------------------------------------
    def states(self, run, prod_index, slots=None):
        """Physical states of ``run`` at production sweeps ``prod_index``
        (repeats allowed), every slot or ``slots``: ``(len(prod_index),
        [n_slots,] ndim)`` float32."""
        want = np.asarray(prod_index, int).reshape(-1)
        if want.size == 0:
            return np.zeros((0, self.model.ndim), np.float32)
        u = np.unique(want)
        rec = read_run(self.run_files(), run, ("theta",), prod_index=u, slots=slots)
        if rec["theta"] is None:
            raise RuntimeError(f"run {run!r}: no stored states at the requested production "
                               "sweeps (stage files moved or deleted?)")
        got = np.asarray(rec["prod_index"], int)
        pos = {int(j): k for k, j in enumerate(got)}
        missing = [int(j) for j in u if int(j) not in pos]
        if missing:
            raise RuntimeError(f"run {run!r}: production sweeps {missing[:5]} missing from the "
                               "stage files")
        return np.asarray(rec["theta"])[[pos[int(j)] for j in want]]

    def out_of_time(self, margin=60.0):
        return self.remaining() < margin

    # ---- stage 4: warmup -----------------------------------------------------
    def warmup(self):
        """The exploration ladder's adaptation from the initialization's
        starts: preconditioner bands at the reference, ladder rounds, step
        sizes; frozen at the end (production phase with no sweeps yet)."""
        from .jax_pt import build_tempered_preconditioners
        f = "explore.pkl"
        res = _load(self.path(f)) if os.path.exists(self.path(f)) else None
        if res is None:
            pc = self.ST.get("preconditioner_settings") or {}
            self.note("stage 4: preconditioner bands at the reference "
                      f"(beta {list(pc.get('betas', ()))})")
            t = time.time()
            pcs = build_tempered_preconditioners(self.obs, self.model, self.sps, self.priors,
                                                 verbose=self.verbose, **pc)
            self.ST["seconds"] += time.time() - t
            self.ST["preparation_seconds"] = time.time() - t
            res = self.ladder(f, None, 0, init_theta=self.ST["init"]["seeds"],
                              preconditioners=pcs, trace_every=1)
        elif res["state"]["phase"] == "warmup":
            res = self.ladder(f, res, 0, trace_every=1)
        if res.get("stopped_early") or res["state"]["phase"] != "production":
            return False
        _save(self.path("warmup_end.pkl"), res)
        self.ST["stage"] = "explore"
        self.save()
        return True

    # ---- stage 5: exploration ---------------------------------------------------
    def explore(self):
        S = self.S
        f = "explore.pkl"
        res = _load(self.path(f))
        need = S["n_explore"] - _n_rec(res)
        if need > 0:
            self.note(f"stage 5: exploration ladder ({need} production sweeps to go)")
            res = self.ladder(f, res, need, trace_every=1)
            if res.get("stopped_early") or _n_rec(res) < S["n_explore"]:
                return False
        if "discovery" not in self.ST:
            self.ST["discovery"] = self.discovery_start(res)
            self.save()
        D = self.ST["discovery"]
        dres = _load(self.path(D["file"]))
        need = S["n_disc"] - _n_rec(dres)
        if need > 0:
            self.note(f"stage 5: discovery lanes at beta {np.round(D['rung_betas'], 4).tolist()} "
                      f"({need} sweeps to go)")
            dres = self.ladder(D["file"], dres, need, exchange=False, region=None, trace_every=1,
                               independence=False)
            if dres.get("stopped_early") or _n_rec(dres) < S["n_disc"]:
                return False
        self.ST["stage"] = "discover"
        self.save()
        return True

    def discovery_start(self, res):
        """Discovery rungs and lane starts from the exploration ladder's own states."""
        S = self.S
        betas = np.asarray(res["betas"], float)
        N = len(betas)
        rej = np.nan_to_num(np.asarray(res["rejection"], float), nan=1.0)
        cum = np.concatenate([[0.0], np.cumsum(rej)])
        frac = cum / max(cum[-1], 1e-12)
        slots = sorted({int(np.argmin(np.abs(frac[1:] - q))) + 1 for q in S["disc_fractions"]}
                       | {N - 1})
        n_rows = _n_rec(res)
        n_l = int(S["n_disc_lanes"])
        lane_slot, rows, kind = [], [], []
        seeds = np.asarray(self.ST["init"]["seeds"], float)
        for i, s in enumerate(slots):
            src = slots[i - 1] if i > 0 else 1
            n_seed = min(len(seeds), n_l // 4) if s == N - 1 else 0
            n_q = 0 if src == s else (n_l - n_seed) // 2
            n_own = n_l - n_seed - n_q
            # own states and quenches spread over the exploration ladder's production
            for th in self.states("explore", np.linspace(0, n_rows - 1, n_own).round().astype(int),
                                  slots=s):
                rows.append(th); kind.append("own")
            for th in self.states("explore", np.linspace(0, n_rows - 1, n_q).round().astype(int),
                                  slots=src):
                rows.append(th); kind.append("quench")
            for k in range(n_seed):
                rows.append(seeds[-1 - k]); kind.append("seed")
            lane_slot += [s] * n_l
        start = _reseed(fixed_temperature_start(res, np.asarray(lane_slot), np.asarray(rows),
                                                phase="production"), S["seed"], "discovery")
        file = "discovery.pkl"
        _save(self.path(file), start)
        return {"file": file, "slots": slots, "rung_betas": betas[slots].tolist(),
                "lane_slot": np.asarray(lane_slot), "lane_kind": np.asarray(kind)}

    # ---- stage 5: discovery and freezing -------------------------------------
    def frames(self, which="discovery", with_states=True):
        """Records after burn-in of the discovery lanes (or the heating lanes,
        ``which="heat"``, or the confirmation lanes, ``which="confirm"``):
        features ``(n_t, lanes, F)`` (the summaries, then V) and the pooled
        states (every ``pool_stride`` sweeps after burn-in; the store keeps
        every sweep) with their summaries, V, lanes and sweeps."""
        S = self.S
        D = self.ST[which]
        dres = _load(self.path(D["file"]))
        burn = int(S["disc_burn"])
        Sm = np.asarray(dres["summaries"], float)[:, 1:]
        V = np.asarray(dres["V"], float)[:, 1:]
        X = np.concatenate([Sm, V[..., None]], axis=2)[burn:]
        sw = np.arange(burn, len(V), max(1, int(S["pool_stride"])))
        if not with_states:
            return X, None
        LS = (self.states(self.run_name(D["file"]), sw)[:, 1:] if len(sw)
              else np.zeros((0, V.shape[1], self.model.ndim), np.float32))
        kept = {"theta": LS, "S": Sm[sw], "V": V[sw], "sweep": sw,
                "lane": np.broadcast_to(np.arange(LS.shape[1]), LS.shape[:2])}
        return X, kept

    def discover(self):
        """Kinetic sets per rung; the beta = 1 sets are the candidate leaves.
        One set at beta = 1 -> one region. Otherwise the heating stage
        decides where the candidates merge (single-lane candidates, e.g. one
        slow lane, merge at a cold rung or collapse at freezing)."""
        S, D = self.S, self.ST["discovery"]
        X, _ = self.frames(with_states=False)
        slot_of_lane = D["lane_slot"]
        kin, labels = [], []
        rungs = D["slots"]
        if self.verbose:
            try:
                from tqdm.auto import tqdm
                rungs = tqdm(D["slots"], desc="stage 5: kinetic sets per rung")
            except ImportError:
                pass
        for s in rungs:
            cols = np.flatnonzero(slot_of_lane == s)
            ks = kinetic_sets([X[:, c] for c in cols], lag=S["msm_lag"], tica_lag=S["tica_lag"],
                              n_micro=S["n_micro"], gap_min=S["gap_min"],
                              min_component_share=S["min_component_share"], seed=S["seed"])
            lab = np.stack(ks["labels"], axis=1)
            lanes_per_set = [int(np.sum(np.any(lab == k, axis=0))) for k in range(ks["n_sets"])]
            kin.append({k: ks[k] for k in ("n_sets", "gap", "split_by", "weak", "shares")}
                       | {"timescales": np.asarray(ks["timescales"])[:6],
                          "lanes_per_set": lanes_per_set})
            labels.append(lab)
            self.note(f"stage 5: beta {self.ST['discovery']['rung_betas'][len(kin) - 1]:.4g}: "
                      f"{ks['n_sets']} kinetic set(s) (gap {ks['gap']:.1f}, split by "
                      f"{ks['split_by']}, lanes per set {lanes_per_set}), weak candidates {ks['weak']}")
        part = {"kinetic": kin, "leaf_labels_top": labels[-1]}
        if kin[-1]["n_sets"] == 1:
            part.update(single=True, leaves=[0], regions={0: []}, root=0,
                        tree={"nodes": {0: {"children": (), "leaves": [0], "anchor_rung": None}},
                              "roots": [0]})
            self.note("stage 5: one kinetic set at beta = 1: one region, no weighting")
            self.ST["stage"] = "freeze"
        else:
            part["single"] = False
            self.ST["stage"] = "heat"
        self.ST["partition"] = part
        self.save()

    def candidate_pools(self):
        """The kept beta = 1 discovery states of every candidate (by its
        kinetic-set label)."""
        S, D, P = self.S, self.ST["discovery"], self.ST["partition"]
        _, kept = self.frames()
        cols_top = np.flatnonzero(D["lane_slot"] == D["slots"][-1])
        burn = int(S["disc_burn"])
        lab_top = P["leaf_labels_top"]                          # (n_t after burn, top lanes)
        pools = {k: [] for k in range(P["kinetic"][-1]["n_sets"])}
        for i, sw in enumerate(kept["sweep"]):
            for j, c in enumerate(cols_top):
                k = int(lab_top[sw - burn, j])
                if k >= 0:
                    pools[k].append(kept["theta"][i, c])
        return pools

    def heat_start(self):
        """Heating lanes: n_heat_lanes per beta = 1 candidate at every hotter
        discovery rung, started from that candidate's kept beta = 1 states."""
        S, D = self.S, self.ST["discovery"]
        pools = self.candidate_pools()
        exp = _load(self.path("explore.pkl"))
        n_h = int(S["n_heat_lanes"])
        lane_slot, rows, cand = [], [], []
        for s in D["slots"][:-1]:
            for k, pool in pools.items():
                if not pool:
                    continue
                for m in range(n_h):
                    rows.append(pool[(m * max(1, len(pool) // n_h)) % len(pool)])
                    lane_slot.append(s)
                    cand.append(k)
        if not rows:
            return None
        start = _reseed(fixed_temperature_start(exp, np.asarray(lane_slot), np.asarray(rows),
                                                phase="production"), S["seed"], "heat")
        file = "heat.pkl"
        _save(self.path(file), start)
        return {"file": file, "lane_slot": np.asarray(lane_slot), "lane_cand": np.asarray(cand),
                "pool_sizes": {k: len(v) for k, v in pools.items()}}

    def confirm_start(self):
        """Confirmation lanes at beta = 1: a candidate held by fewer than
        min_candidate_lanes discovery lanes gets new lanes from its kept
        states up to that number, so its split can be validated on held-out
        lanes. They are new trajectories, not copies of stored frames: a
        candidate that is no metastable state drains out of them."""
        S, D, P = self.S, self.ST["discovery"], self.ST["partition"]
        pools = self.candidate_pools()
        lanes = P["kinetic"][-1]["lanes_per_set"]
        rows, cand = [], []
        for k, pool in pools.items():
            n_new = max(0, int(S["min_candidate_lanes"]) - int(lanes[k]))
            if not pool or not n_new:
                continue
            for m in np.linspace(0, len(pool) - 1, n_new).round().astype(int):
                rows.append(pool[m])
                cand.append(k)
        if not rows:
            return None
        exp = _load(self.path("explore.pkl"))
        start = _reseed(fixed_temperature_start(exp, np.full(len(rows), D["slots"][-1]),
                                                np.asarray(rows), phase="production"),
                        S["seed"], "confirm")
        file = "confirm.pkl"
        _save(self.path(file), start)
        return {"file": file, "lane_cand": np.asarray(cand),
                "lanes_before": [int(x) for x in lanes]}

    def run_lanes(self, rec, what):
        """Fixed-beta lanes (no exchange) of ``rec`` to n_disc sweeps; False if
        stopped (time budget)."""
        S = self.S
        res = _load(self.path(rec["file"]))
        need = S["n_disc"] - _n_rec(res)
        if need > 0:
            self.note(f"stage 5: {what} ({need} sweeps to go)")
            res = self.ladder(rec["file"], res, need, exchange=False, region=None, trace_every=1,
                              independence=False)
            if res.get("stopped_early") or _n_rec(res) < S["n_disc"]:
                return False
        return True

    def heat(self):
        """The heating screen (GPU) and the beta = 1 confirmation lanes, then
        the tree from the crossings of every lane at every rung (discovery,
        heating and confirmation lanes), with candidate labels from a
        summaries-only classifier (summaries mean the same at every
        temperature; V does not)."""
        S, D, P = self.S, self.ST["discovery"], self.ST["partition"]
        if "heat" not in self.ST:
            self.ST["heat"] = self.heat_start()
            self.save()
        Hs = self.ST["heat"]
        if Hs is not None and not self.run_lanes(
                Hs, f"heating lanes: {len(Hs['lane_slot'])} lanes from the {len(Hs['pool_sizes'])} "
                    f"beta = 1 candidates at beta {np.round(D['rung_betas'][:-1], 4).tolist()}"):
            return False
        if "confirm" not in self.ST:
            self.ST["confirm"] = self.confirm_start()
            self.save()
        Cs = self.ST["confirm"]
        if Cs is not None and not self.run_lanes(
                Cs, f"confirmation lanes at beta = 1: new lanes per candidate "
                    f"{dict(zip(*np.unique(Cs['lane_cand'], return_counts=True)))} (discovery lanes "
                    f"{Cs['lanes_before']}, at least {S['min_candidate_lanes']} each)"):
            return False
        X, _ = self.frames(with_states=False)
        Xh = self.frames("heat", with_states=False)[0] if Hs is not None else None
        Xc = self.frames("confirm", with_states=False)[0] if Cs is not None else None
        n_sets = P["kinetic"][-1]["n_sets"]
        cols_top = np.flatnonzero(D["lane_slot"] == D["slots"][-1])
        Xt = X[:, cols_top, :-1].reshape(-1, X.shape[2] - 1)
        yt = P["leaf_labels_top"].reshape(-1)
        ok = yt >= 0
        clf = H.multiclass_qda_fit(Xt[ok], yt[ok])
        rung_labels, counts = [], []
        for r, s in enumerate(D["slots"]):
            Xs = X[:, np.flatnonzero(D["lane_slot"] == s), :-1]
            top = r == len(D["slots"]) - 1
            Xe = Xc if top else (None if Xh is None else Xh[:, np.flatnonzero(Hs["lane_slot"] == s)])
            if Xe is not None:
                n_t = min(len(Xs), len(Xe))
                Xs = np.concatenate([Xs[:n_t], Xe[:n_t, :, :-1]], axis=1)
            lab = H.multiclass_qda_predict(clf, Xs.reshape(-1, Xs.shape[2])).reshape(Xs.shape[:2])
            rung_labels.append(lab)
            counts.append(np.bincount(lab.ravel(), minlength=n_sets).tolist())
        tree = H.build_tree(list(range(n_sets)), rung_labels, D["rung_betas"],
                            n_cross=S["n_cross"], dwell=S["dwell"])
        # the confirmation lanes' labels (columns after the discovery lanes at the top rung)
        # enter the held-out validation at freezing; the classifier labels coarse-root mixing
        P.update(tree=tree, rung_label_counts=counts, label_clf=clf,
                 confirm_labels=None if Xc is None else rung_labels[-1][:, len(cols_top):])
        if len(tree["roots"]) > 1:
            P["incomplete"] = (f"{len(tree['roots'])} groups of beta = 1 candidates never "
                               "communicate at any discovery rung (heating lanes included)")
            self.note(f"stage 5: INCOMPLETE: {P['incomplete']}")
        self.ST["stage"] = "freeze"
        self.save()
        return True

    def freeze(self):
        """Frozen split classifiers on the summaries only (the V feature gets
        zero weight, so a region means the same at every temperature),
        validated held-out by lane on the beta = 1 discovery and confirmation
        lanes. A split whose validation is impossible (a child in one lane
        fold) makes the result incomplete; a split that fails it collapses
        to one coarse leaf; a collapsed root is one coarse region whose
        mixing stage 6 checks."""
        S, D, P = self.S, self.ST["discovery"], self.ST["partition"]
        if P["single"] or P.get("incomplete"):
            self.ST["stage"] = "combine" if P["single"] else "done"
            self.save()
            return
        if "label_clf" not in P:
            raise RuntimeError("stage 5 (heat) of this run predates the confirmation lanes: "
                               "rerun it with restart_from='heat' (a stored heating run is kept)")
        X, _ = self.frames(with_states=False)
        cols_top = np.flatnonzero(D["lane_slot"] == D["slots"][-1])
        Xt, yt = X[:, cols_top, :-1], P["leaf_labels_top"]
        if P.get("confirm_labels") is not None:
            Xc = self.frames("confirm", with_states=False)[0][..., :-1]
            n_t = min(len(Xt), len(Xc))
            Xt = np.concatenate([Xt[:n_t], Xc[:n_t]], axis=1)
            yt = np.concatenate([yt[:n_t], P["confirm_labels"][:n_t]], axis=1)
        lane = np.broadcast_to(np.arange(yt.shape[1]), yt.shape).reshape(-1)
        Xt, yt = Xt.reshape(-1, Xt.shape[2]), yt.reshape(-1)
        nodes = {k: dict(v) for k, v in P["tree"]["nodes"].items()}
        root = P["tree"]["roots"][0]
        regions, splits, collapsed, unvalidated, leaves = {}, {}, {}, {}, []

        def visit(n, cons):
            regions[n] = list(cons)
            ch = nodes[n]["children"]
            if not ch:
                leaves.append(n)
                return
            A, B = nodes[ch[0]]["leaves"], nodes[ch[1]]["leaves"]
            sel = np.isin(yt, A + B)
            y = np.isin(yt[sel], B).astype(int)
            kind, m, acc = H.freeze_split(Xt[sel], y, lane[sel], S["acc_min"])
            if kind is None and all(np.isnan(a).any() and np.all(a[np.isfinite(a)] >= S["acc_min"])
                                    for a in (np.asarray(v, float) for v in acc.values())):
                # only the missing folds fail it: not validated, not shown to overlap
                n_lanes = [len(np.unique(lane[sel][y == g])) for g in (0, 1)]
                unvalidated[n] = (f"split of node {n} ({A} vs {B}) cannot be validated on held-out "
                                  f"lanes: beta = 1 lanes per child {n_lanes}, a child lies in one "
                                  f"lane fold (held-out accuracy {acc})")
                leaves.append(n)
                return
            if kind is None:
                collapsed[n] = acc
                nodes[n]["children"] = ()
                leaves.append(n)
                self.note(f"stage 5: split of node {n} not frozen (held-out accuracy {acc}): "
                          "one coarse leaf")
                return
            m = _with_zero_v(kind, m)
            splits[n] = {"kind": kind, "model": m, "accuracy": acc,
                         "anchor_slot": int(D["slots"][nodes[n]["anchor_rung"]]),
                         "constraint": region_constraint(m, kind, 1)}
            visit(ch[0], cons + [region_constraint(m, kind, -1)])
            visit(ch[1], cons + [splits[n]["constraint"]])

        visit(root, [])
        P.update(nodes=nodes, root=root, regions=regions, splits=splits, collapsed=collapsed,
                 leaves=leaves)
        if unvalidated:
            P["unvalidated"] = "; ".join(unvalidated.values())
            self.note(f"stage 5: INCOMPLETE: {P['unvalidated']}")
            self.ST["stage"] = "done"
        elif len(leaves) == 1:
            P["coarse_root"] = True
            self.note("stage 5: the root split did not freeze: one coarse region; stage 6 checks "
                      "that the exploration ladder mixes between its candidates")
            self.ST["stage"] = "estimate"
        else:
            self.note(f"stage 5: {len(leaves)} frozen leaves, {len(splits)} splits")
            self.ST["stage"] = "estimate"
        self.save()

    # ---- stage 6: one concurrent loop ----------------------------------------
    # The exploration ladder keeps running (frozen settings); every part (each
    # split's anchor, each node's segment) is estimated from its records where
    # they pass the part's gate, and restricted runs start alongside only where
    # the ladder falls short. Each round: one chunk of the ladder and of every
    # active restricted run, then every part is re-evaluated, then (once every
    # needed part has settled) a dominance check. A settled part collects n_prod
    # fresh sweeps for its final estimate.

    def parent_of(self, n):
        for p, v in self.ST["partition"]["nodes"].items():
            if n in v["children"]:
                return p
        return None

    def leaves_under(self, n):
        ch = self.ST["partition"]["nodes"][n]["children"]
        return [n] if not ch else self.leaves_under(ch[0]) + self.leaves_under(ch[1])

    def needed(self, key):
        """A part is needed while some kept (not negligible) leaf lies under it."""
        dom = self.ST.get("dominance")
        if not dom or not dom.get("dropped"):
            return True
        return any(l not in dom["dropped"] for l in self.leaves_under(key[1]))

    def ladder_frames(self):
        """The exploration ladder's production records: summaries and V of every
        slot per production sweep (row = production index; states are read
        from the store when needed)."""
        ex = _load(self.path("explore.pkl"))
        Sm = np.asarray(ex["summaries"], float)
        rows = np.asarray(ex["summary_sweeps"], int)
        V = np.asarray(ex["V"], float)[rows]
        return {"S": Sm, "V": V, "rows": rows, "betas": np.asarray(ex["betas"], float),
                "tours": int(ex.get("tours", 0)),
                "round_trips": int(ex.get("round_trips", 0))}

    def slots_of(self, key, N):
        P = self.ST["partition"]
        if key[0] == "anchor":
            return P["splits"][key[1]]["anchor_slot"], None
        p = self.parent_of(key[1])
        s0 = P["splits"][p]["anchor_slot"]
        s1 = P["splits"][key[1]]["anchor_slot"] if key[1] in P["splits"] else N - 1
        return s0, s1

    def ladder_data(self, key, E, lo, hi):
        """A part's data from the exploration ladder rows [lo, hi) and its gate
        on the two time halves of that window."""
        S, P = self.S, self.ST["partition"]
        sel = np.arange(lo, min(hi, len(E["rows"])))
        info = {"rows": (int(lo), int(sel[-1]) + 1 if len(sel) else int(lo))}
        if len(sel) < 2:
            return False, dict(info, coverage=False, reason="no rows"), None
        mid = sel[len(sel) // 2]
        if key[0] in ("anchor", "mix"):
            n = key[1]
            if key[0] == "anchor":
                # the frozen split at its anchor slot, inside the parent
                slot, _ = self.slots_of(key, len(E["betas"]))
                c0 = P["regions"][P["nodes"][n]["children"][0]][-1]
                Sa, Va = E["S"][sel, slot], E["V"][sel, slot]
                inp = _inside(P["regions"][n], Sa, Va)
                lab = _inside([c0], Sa[inp], Va[inp])
                why = "too few in-parent states at the anchor slot"
            else:
                # a collapsed (coarse) region: its candidates at beta = 1, labelled by the
                # candidate classifier, sides as in its unfrozen split; the ladder must move
                # between them with a stable share
                slot = len(E["betas"]) - 1
                tn = P["tree"]["nodes"]
                A, B = (tn[c]["leaves"] for c in tn[n]["children"])
                Sa, Va = E["S"][sel, slot], E["V"][sel, slot]
                k = H.multiclass_qda_predict(P["label_clf"], Sa)
                inp = _inside(P["regions"][n], Sa, Va) & np.isin(k, A + B)
                lab = np.isin(k[inp], A)
                why = "too few beta = 1 states of its candidates"
            t = sel[inp]
            half = t < mid
            cov = (len(lab) >= S["ladder_min_frames"]
                   and min(int(half.sum()), int((~half).sum())) >= S["ladder_min_frames"] // 2)
            info.update(frames=int(len(lab)), coverage=bool(cov))
            data = {"kind": "series", "lab": lab, "t": t}
            if not cov:
                return False, dict(info, reason=why), data
            into, out = H.committed_crossings(lab.astype(int)[:, None], [0], [1], S["dwell"])
            lo_ = [H.log_odds(lab[h]) for h in (half, ~half)]
            bs = []
            for _ in range(100):
                bs.append(H.log_odds(lab[half][H.moving_blocks(int(half.sum()), S["block"], self.rng)])
                          - H.log_odds(lab[~half][H.moving_blocks(int((~half).sum()), S["block"],
                                                                  self.rng)]))
            d, se = lo_[0] - lo_[1], float(np.nanstd(bs))
            ok = bool(np.isfinite(d) and np.isfinite(se) and abs(d) + 2 * se < S["anchor_tol"]
                      and min(into, out) >= S["n_cross"])
            info.update(d=float(d), se=se, into_child=into, out_of_child=out,
                        log_odds=H.log_odds(lab))
            return ok, info, data
        s0, s1 = self.slots_of(key, len(E["betas"]))
        reg = P["regions"][key[1]]
        Vk, tk = [], []
        for k in range(s0, s1 + 1):
            ins = _inside(reg, E["S"][sel, k], E["V"][sel, k])
            Vk.append(E["V"][sel[ins], k])
            tk.append(sel[ins])
        betas = E["betas"][s0:s1 + 1]
        counts = [len(v) for v in Vk]
        h_counts = [min(int(np.sum(t < mid)), int(np.sum(t >= mid))) for t in tk]
        cov = min(counts) >= S["ladder_min_frames"] and min(h_counts) >= S["ladder_min_frames"] // 2
        info.update(min_frames=int(min(counts)), slots=(int(s0), int(s1)), coverage=bool(cov))
        data = {"kind": "ragged", "V": Vk, "t": tk, "betas": betas}
        if not cov:
            return False, dict(info, reason="too few in-region states at some slot"), data
        halves = [[v[t < mid] for v, t in zip(Vk, tk)], [v[t >= mid] for v, t in zip(Vk, tk)]]
        sums = [H.ladder_sum_ragged(h, betas) for h in halves]
        n_t = int(sel[-1]) + 1
        bs = []
        for _ in range(30):
            cnt = np.bincount(H.moving_blocks(n_t, S["block"], self.rng), minlength=n_t)
            r = []
            for h_lo, h_hi in ((0, mid), (mid, n_t)):
                Vh = [np.repeat(v[(t >= h_lo) & (t < h_hi)], cnt[t[(t >= h_lo) & (t < h_hi)]])
                      for v, t in zip(Vk, tk)]
                r.append(H.ladder_sum_ragged(Vh, betas) if all(len(x) for x in Vh) else np.nan)
            bs.append(r[0] - r[1])
        d, se = sums[0] - sums[1], float(np.nanstd(bs))
        ov = H.ladder_min_overlap(Vk, betas)
        ok = bool(np.isfinite(se) and abs(d) + 2 * se < S["ladder_tol"] and ov >= S["overlap_min"])
        info.update(d=float(d), se=se, halves=sums, min_overlap=ov)
        return ok, info, data

    def start_states(self):
        """Kept lane states for restricted-run starts (discovery, heating and
        confirmation lanes): theta, summaries, V, the beta each was kept at,
        and a lane id unique across the three runs."""
        D = self.ST["discovery"]
        rung_beta = dict(zip(D["slots"], D["rung_betas"]))
        out = {k: [] for k in ("theta", "S", "V", "beta", "lane")}
        off = 0
        for which in ("discovery", "heat", "confirm"):
            rec = self.ST.get(which)
            if rec is None:
                continue
            _, kept = self.frames(which)
            lane_slot = (rec["lane_slot"] if which != "confirm"
                         else np.full(len(rec["lane_cand"]), D["slots"][-1]))
            lane = kept["lane"].reshape(-1)
            out["theta"].append(kept["theta"].reshape(-1, kept["theta"].shape[-1]))
            out["S"].append(kept["S"].reshape(-1, kept["S"].shape[-1]))
            out["V"].append(kept["V"].reshape(-1))
            out["beta"].append(np.array([rung_beta[s] for s in lane_slot], float)[lane])
            out["lane"].append(lane + off)
            off += kept["theta"].shape[1]
        return {k: np.concatenate(v) for k, v in out.items()}

    def nearest_colder(self, q, beta, sb):
        """Indices of ``q`` kept at the hottest rung not hotter than ``beta``
        (a colder state relaxes quickly when heated; a hotter one at a cold
        slot can freeze the fixed-length kernel: P2, acceptance 0); the
        coldest available if none."""
        ok = q[sb[q] >= beta - 1e-9]
        if len(ok) == 0:
            ok = q[sb[q] == sb[q].max()]
        return ok[sb[ok] == sb[ok].min()]

    def start_runs(self, key, part):
        """Restricted runs for one part, started from kept lane states inside
        its region, each at a slot no colder than where it was kept (anchors:
        lanes at the anchor slot restricted to the node, half from each
        child; segments: two ladders from alternate lanes of every rung). A
        coarse root has none: only the exploration ladder samples it."""
        S, P = self.S, self.ST["partition"]
        if key[0] == "mix":
            part["runs_failed"] = ("no restricted alternative: the coarse root is the whole "
                                   "posterior, sampled by the exploration ladder only")
            return
        exp = _load(self.path("explore.pkl"))
        N = len(exp["betas"])
        bex = np.asarray(exp["betas"], float)
        st = self.start_states()
        th, Sk, Vk, sb, lane = st["theta"], st["S"], st["V"], st["beta"], st["lane"]
        s0, s1 = self.slots_of(key, N)
        if key[0] == "anchor":
            n = key[1]
            c0, c1 = P["nodes"][n]["children"]
            pools = []
            for c in (c0, c1):
                q = np.flatnonzero(_inside(P["regions"][c], Sk, Vk))
                pools.append(self.nearest_colder(q, bex[s0], sb) if len(q) else q)
            if min(len(q) for q in pools) == 0:
                part["runs_failed"] = "no start states in a child"
                return
            n_l = int(S["n_anchor_lanes"])
            grp = np.repeat([0, 1], [n_l // 2, n_l - n_l // 2])
            rows = np.stack([th[self.rng.choice(pools[g])] for g in grp])
            f = f"anchor_{n}.pkl"
            start = _reseed(fixed_temperature_start(exp, np.full(n_l, s0), rows,
                                                    phase="production"), S["seed"], f)
            _save(self.path(f), start)
            part.update(runs={"files": [f], "group": grp, "settle_end": None, "phase": "settle",
                              "top": s0 == N - 1})
            return
        c = key[1]
        pool = np.flatnonzero(_inside(P["regions"][c], Sk, Vk))
        if len(pool) == 0:
            part["runs_failed"] = "no start states inside"
            return
        # start groups: the lanes of every rung dealt alternately, so both groups hold states
        # from every rung that has two or more lanes in the region
        grp_of = {}
        for b in np.unique(sb[pool]):
            for r, l in enumerate(np.unique(lane[pool][sb[pool] == b])):
                grp_of[l] = r % 2
        gl = np.array([grp_of[l] for l in lane[pool]])
        groups = [pool[gl == g] for g in (0, 1)]
        if min(len(g) for g in groups) == 0:
            perm = self.rng.permutation(pool)
            groups = [perm[::2], perm[1::2]] if len(pool) > 1 else [pool, pool]
        slots = np.arange(s0, s1 + 1)
        files = []
        for g, q in zip("AB", groups):
            rows = np.stack([th[self.rng.choice(self.nearest_colder(q, bex[k], sb))] for k in slots])
            f = f"segment_{c}_{g}.pkl"
            # A and B need independent streams: their agreement is a gate
            start = _reseed(fixed_temperature_start(exp, slots, rows, phase="production"),
                            S["seed"], f)
            _save(self.path(f), start)
            files.append(f)
        part.update(runs={"files": files, "settle_end": None, "phase": "settle"})

    def setup_parts(self):
        P = self.ST["partition"]
        E = self.ladder_frames()
        N = len(E["betas"])
        parts = {}
        for n in P["splits"]:
            parts[("anchor", n)] = {"phase": "collect", "source": None, "warnings": []}
        if P.get("coarse_root"):
            parts[("mix", P["root"])] = {"phase": "collect", "source": None, "warnings": []}
        for c in P["regions"]:
            if self.parent_of(c) is None:
                continue
            s0, s1 = self.slots_of(("segment", c), N)
            parts[("segment", c)] = ({"phase": "done", "source": "empty", "empty": True, "warnings": []}
                                     if s1 <= s0 else
                                     {"phase": "collect", "source": None, "warnings": [],
                                      "leaf": c in P["leaves"]})
        self.ST["parts"] = parts
        self.ST.setdefault("freeze_row", len(E["rows"]))      # kept by an "estimate" restart
        self.ST["checks"] = 0
        self.save()

    def run_kw(self, key, runs):
        S, P = self.S, self.ST["partition"]
        prod = runs["phase"] == "prod"
        region = (P["regions"][key[1]] if key[0] == "anchor" else P["regions"][key[1]])
        return dict(exchange=key[0] == "segment",
                    region={"constraints": region} if region else None, trace_every=1,
                    independence=False)

    def runs_gate(self, key, runs, results, sw):
        S = self.S
        if key[0] == "anchor":
            lab = self.anchor_labels(key[1], results[0], sw)
            return H.anchor_gate(lab, runs["group"], tol=S["anchor_tol"], n_cross=S["n_cross"],
                                 dwell=S["dwell"], rng=self.rng)
        Vs = [np.asarray(r["V"], float)[sw][:, 1:] for r in results]
        betas = np.asarray(results[0]["betas"], float)[1:]
        return H.ladder_gate(Vs[0], Vs[1], betas, [int(r.get("tours", 0)) for r in results],
                             tol=S["ladder_tol"], min_tours=S["min_tours"], blk=S["block"],
                             rng=self.rng, overlap_min=S["overlap_min"])

    def anchor_labels(self, n, res, sw):
        """True where an anchor lane of node ``n`` is in its first child."""
        P = self.ST["partition"]
        c0 = P["regions"][P["nodes"][n]["children"][0]][-1]
        Sm = np.asarray(res["summaries"], float)[sw][:, 1:]
        V = np.asarray(res["V"], float)[sw][:, 1:]
        return _inside([c0], Sm.reshape(-1, Sm.shape[-1]), V.reshape(-1)).reshape(V.shape)

    def dominance_pending(self):
        """True while the first dominance check is still to come (settled runs
        wait for it, so a negligible region spends no production sweeps)."""
        if self.S["dominance_tol"] <= 0 or self.ST.get("dominance") is not None:
            return False
        return not any(p.get("unresolved") for k, p in self.ST["parts"].items() if self.needed(k))

    def max_checks(self):
        S = self.S
        return int(np.ceil((S["max_settle"] + S["n_prod"]) / S["chunk"])) + 1

    def estimate(self):
        """The concurrent loop (see the block comment above)."""
        S = self.S
        if "parts" not in self.ST:
            self.setup_parts()
        parts = self.ST["parts"]
        f0 = int(self.ST["freeze_row"])
        live = lambda: {k: p for k, p in parts.items() if p["phase"] != "done" and self.needed(k)}
        # one status line for the loop: completed sweeps, elapsed time, the remaining
        # allowance and what is still being checked; no global percentage (the
        # settling length is not known in advance). Each chunk shows its own bar.
        bar = None
        if self.verbose:
            try:
                from tqdm.auto import tqdm
                bar = tqdm(total=None, unit=" sweeps",
                           desc="6/6 Sampling & results: sweeps completed over all samplers")
            except ImportError:
                pass
        counts = {"rows": int(self.ST["freeze_row"])}
        if os.path.exists(self.path("explore.pkl")):
            counts["rows"] = _n_rec(_load(self.path("explore.pkl")))

        def advance_bar(n_sw=0):
            if bar is None:
                return
            bar.update(int(n_sw))
            needed = [k for k in parts if self.needed(k)]
            settling = [f"{k[0]} {k[1]}" for k in needed if parts[k]["source"] is None
                        and parts[k]["phase"] != "done"]
            prod = [f"{k[0]} {k[1]}" for k in needed if parts[k]["phase"] == "prod"]
            rem = self.remaining()
            bar.set_postfix_str(
                f"settling: {', '.join(settling) or 'none'}; fresh windows: "
                f"{', '.join(prod) or 'none'}; elapsed {(time.time() - self.t0) / 60:.0f} min"
                + (f"; allowance left {rem / 60:.0f} min" if np.isfinite(rem) else ""),
                refresh=True)

        try:
            return self._estimate_loop(parts, f0, live, advance_bar, counts)
        finally:
            if bar is not None:
                bar.close()

    def _estimate_loop(self, parts, f0, live, advance_bar, counts):
        S = self.S
        advance_bar(0)
        while live():
            if self.out_of_time():
                return False
            # -- 1. the exploration ladder, while some live part may still use it
            ex = _load(self.path("explore.pkl"))
            extra = _n_rec(ex) - f0
            lv = live().values()
            settling = any(p["source"] is None for p in lv)
            collecting = any(p["source"] == "ladder" for p in lv)
            if collecting or (settling and extra < S["max_settle"] + S["n_prod"]):
                n_before = _n_rec(ex)
                ex = self.ladder("explore.pkl", ex, S["chunk"], trace_every=1,
                                 progress=self.chunk_progress)
                counts["rows"] = _n_rec(ex)
                advance_bar(_n_rec(ex) - n_before)
                if ex.get("stopped_early"):
                    self.save()
                    return False
                extra = _n_rec(ex) - f0
            ladder_capped = extra >= S["max_settle"] + S["n_prod"]
            # -- 2. restricted runs alongside, where started
            for key, part in live().items():
                runs = part.get("runs")
                if not runs or runs["phase"] == "done" or part["source"] == "ladder":
                    continue
                results = [_load(self.path(f)) for f in runs["files"]]
                n = min(_n_rec(r) for r in results)
                target = (runs["settle_end"] + S["n_prod"]) if runs["phase"] == "prod" else n + S["chunk"]
                if runs["phase"] == "prod" and self.dominance_pending():
                    target = n                                   # settled: wait for the first check
                kw = self.run_kw(key, runs)
                for f, r in zip(runs["files"], results):
                    if _n_rec(r) < target:
                        r2 = self.ladder(f, r, min(S["chunk"], target - _n_rec(r)),
                                         progress=self.chunk_progress, **kw)
                        runs.setdefault("n", {})[f] = _n_rec(r2)
                        advance_bar(_n_rec(r2) - _n_rec(r))
                    if self.out_of_time():
                        self.save()
                        return False
            # -- 3. re-evaluate every live part
            E = self.ladder_frames()
            n_rows = len(E["rows"])
            for key, part in live().items():
                if part["source"] in (None, "ladder") and part["phase"] == "collect":
                    ok, info, _ = self.ladder_data(key, E, 0, n_rows)
                    part["ladder_gate"] = info
                    if ok:
                        part.update(source="ladder", phase="prod", settle_row=n_rows)
                        if part.get("runs"):
                            part["runs"]["phase"] = "done"            # the ladder settled first
                        self.note(f"stage 6: {key[0]} {key[1]} settled on the exploration ladder "
                                  f"(row {n_rows})")
                    elif not part.get("runs") and not part.get("runs_failed") and (
                            not info.get("coverage") and extra >= S["chunk"]
                            or extra >= S["ladder_patience"]):
                        self.start_runs(key, part)
                        self.note(f"stage 6: {key[0]} {key[1]}: restricted runs alongside "
                                  f"({info.get('reason', 'ladder gate not passed')})")
                if part["source"] == "ladder" and part["phase"] == "prod":
                    if n_rows >= part["settle_row"] + S["n_prod"]:
                        part["phase"] = "done"
                    if E["round_trips"] == 0 and "no ladder round trips" not in part["warnings"]:
                        part["warnings"].append("no ladder round trips")
                runs = part.get("runs")
                if runs and part["source"] in (None, "runs") and runs["phase"] != "done":
                    results = [_load(self.path(f)) for f in runs["files"]]
                    n = min(_n_rec(r) for r in results)
                    self.check_frozen(key, part, results)
                    if runs["phase"] == "settle" and n >= S["min_settle"]:
                        g = self.runs_gate(key, runs, results, np.arange(n // 2, n))
                        self.ST["log"].append((key, n, g))
                        why = self.futile(key)
                        if g["ok"]:
                            runs.update(phase="prod", settle_end=n)
                            part.update(source="runs", phase="prod")
                            part["warnings"] += g.get("warnings", [])
                            self.note(f"stage 6: {key[0]} {key[1]} settled on restricted runs ({n} sweeps)")
                        elif n >= S["max_settle"]:
                            runs["phase"] = "done"
                            runs["unresolved"] = f"gate not passed: {g}"
                        elif why:
                            runs["phase"] = "done"
                            runs["unresolved"] = why
                            part.update(phase="done", unresolved=why)
                            self.note(f"stage 6: {key[0]} {key[1]} UNRESOLVED ({why})")
                    elif runs["phase"] == "prod" and n >= runs["settle_end"] + S["n_prod"]:
                        runs["phase"] = "done"
                        part["phase"] = "done"
                # unresolved: no source settled and both routes exhausted
                runs_out = (not part.get("runs") and part.get("runs_failed")) or (
                    part.get("runs") and part["runs"].get("unresolved"))
                if part["source"] is None and ladder_capped and runs_out:
                    part.update(phase="done", unresolved=part.get("runs_failed")
                                or part["runs"].get("unresolved"))
                elif part["source"] is None and ladder_capped and not part.get("runs") and \
                        not part.get("runs_failed"):
                    self.start_runs(key, part)
            # an unresolved needed part makes the result incomplete: stop sampling
            gone = [f"{k[0]} {k[1]}" for k, p in parts.items() if p.get("unresolved") and self.needed(k)]
            if gone:
                self.note(f"stage 6: {gone} unresolved: the result will be incomplete; stopping the loop")
                break
            # -- 4. dominance: once every needed part has settled, every round
            if (S["dominance_tol"] > 0 and all(p["source"] in ("ladder", "runs", "empty")
                                              for k, p in parts.items() if self.needed(k))
                    and not any(p.get("unresolved") for k, p in parts.items() if self.needed(k))):
                self.dominance_check()
            advance_bar(0)
            self.save()
        self.ST["stage"] = "combine"
        self.save()
        return True

    def futile(self, key):
        """A reason when a restricted part's gate is hopeless: over its last
        futility_checks gate checks the disagreement stayed beyond
        futility_nats (|d| - 2 se) and did not shrink below futility_ratio of
        where the window began (no trend toward agreement); else None."""
        S = self.S
        m = int(S["futility_checks"])
        gs = [g for k, _, g in self.ST["log"] if k == key][-m:]
        if m <= 0 or len(gs) < m:
            return None
        d = np.array([abs(g.get("d", np.nan)) for g in gs], float)
        se = np.array([g.get("se", np.nan) for g in gs], float)
        if not (np.all(np.isfinite(d)) and np.all(np.isfinite(se))):
            return None
        if np.all(d - 2 * se > S["futility_nats"]) and d[-1] >= S["futility_ratio"] * d[0]:
            return (f"futile: |d| {d[0]:.1f} -> {d[-1]:.1f} nats over the last {m} checks "
                    f"(se {se[-1]:.2f}), beyond {S['futility_nats']:g} with no trend")
        return None

    def check_frozen(self, key, part, results):
        """Slots (ladders) or lanes (anchors) whose acceptance stayed below 1%
        over the last chunk: replicas the fixed-length kernel cannot move
        (e.g. started far from equilibrium). Recorded and warned once."""
        S = self.S
        frozen = {}
        for f, r in zip(part["runs"]["files"], results):
            acc = np.asarray(r.get("acceptance", []), float)
            if acc.ndim != 2 or len(acc) < S["chunk"]:
                continue
            a = np.nanmean(acc[-int(S["chunk"]):, 1:], axis=0)
            idx = np.flatnonzero(a < 0.01)
            if len(idx):
                frozen[f] = idx.tolist()
        part["frozen"] = frozen
        if frozen and "frozen replicas (acceptance < 1%)" not in part["warnings"]:
            part["warnings"].append("frozen replicas (acceptance < 1%)")
            self.note(f"stage 6: {key[0]} {key[1]}: frozen replicas {frozen}")

    def dominance_check(self):
        """Leaves whose combined beta = 1 weight bound stays below dominance_tol,
        with the error allowance spread over the planned checks (z from
        dominance_alpha / max_checks); parts only they need stop."""
        S = self.S
        from scipy.stats import norm
        self.ST["checks"] = int(self.ST.get("checks", 0)) + 1
        z = float(norm.isf(S["dominance_alpha"] / self.max_checks()))
        data = self.collect("current")
        lz = None if data is None else self.log_z_from(data)
        if lz is None:
            if self.ST.get("dominance") is None:
                self.ST["dominance"] = {"dropped": [], "w_up": {}, "omitted_upper": 0.0,
                                        "skipped": "estimates incomplete at the first check"}
            return
        boots = [b for b in (self.log_z_from(data, rng=np.random.default_rng(int(S["seed"]) + 50 + i))
                             for i in range(int(S["dominance_boot"]))) if b is not None]
        dom = H.dominance(lz, boots, tol=S["dominance_tol"], z=z)
        prev = set((self.ST.get("dominance") or {}).get("dropped", []))
        dom["dropped"] = sorted(set(dom["dropped"]) | prev)     # a dropped leaf stays dropped
        dom.update(check=self.ST["checks"], log_z=lz)
        self.ST["dominance"] = dom
        new = set(dom["dropped"]) - prev
        if new:
            for key, part in self.ST["parts"].items():
                if part["phase"] != "done" and not self.needed(key):
                    part.update(phase="done", skipped="negligible")
                    if part.get("runs"):
                        part["runs"]["phase"] = "done"
            self.note(f"stage 6: check {dom['check']} (z {z:.2f}): negligible at beta = 1: leaves "
                      f"{sorted(new)} (combined bound {dom['omitted_upper']:.2g}); their sampling stops")

    # ---- estimates ----------------------------------------------------------
    def collect(self, window, fraction=1.0):
        """Per part, the data of its estimate. ``"current"``: everything so far
        (ladder: all rows; restricted runs: the second half of their records);
        ``"final"``: the fresh windows after settling (ladder rows
        [settle_row, settle_row + n_prod), runs [settle_end, settle_end +
        n_prod)); ``fraction`` < 1 keeps the first part of every final window
        (estimates against sampling time). None if a needed part has no data.
        Final cold samples are references ``{"run", "prod_index", "slot"}``
        into the store."""
        S, P = self.S, self.ST["partition"]
        n_fin = max(2, int(round(float(fraction) * S["n_prod"])))
        E = self.ladder_frames()
        data = {}
        for key, part in self.ST["parts"].items():
            if part.get("empty") or part.get("skipped"):
                continue
            if part["source"] is None:
                if self.needed(key):
                    return None
                continue
            if part["source"] == "ladder":
                lo = 0 if window == "current" else part["settle_row"]
                hi = len(E["rows"]) if window == "current" else part["settle_row"] + n_fin
                _, _, d = self.ladder_data(key, E, lo, hi)
                data[key] = d
                continue
            runs = part["runs"]
            rs = [_load(self.path(f)) for f in runs["files"]]
            n = min(_n_rec(r) for r in rs)
            se_ = int(runs["settle_end"])
            sw = (np.arange(n // 2, n) if window == "current"
                  else np.arange(se_, min(n, se_ + n_fin)))
            if key[0] == "anchor":
                data[key] = {"kind": "lanes", "lab": self.anchor_labels(key[1], rs[0], sw)}
                if window == "final" and runs.get("top"):
                    # beta = 1 anchor lanes: every lane state of the window, by child
                    lab = self.anchor_labels(key[1], rs[0], sw)          # (n_t, lanes)
                    pi = np.broadcast_to(sw[:, None], lab.shape)
                    sl = np.broadcast_to(np.arange(1, lab.shape[1] + 1)[None, :], lab.shape)
                    ch = P["nodes"][key[1]]["children"]
                    run = self.run_name(runs["files"][0])
                    for c, m in ((ch[0], lab), (ch[1], ~lab)):
                        data[("anchor_samples", c)] = {"run": np.full(int(m.sum()), run),
                                                       "prod_index": pi[m], "slot": sl[m]}
            else:
                d = {"kind": "ladders", "V": [np.asarray(r["V"], float)[sw][:, 1:] for r in rs],
                     "betas": np.asarray(rs[0]["betas"], float)[1:]}
                if window == "final":
                    top = len(rs[0]["betas"]) - 1
                    d["samples"] = [{"run": np.full(len(sw), self.run_name(f)),
                                     "prod_index": sw.copy(), "slot": np.full(len(sw), top)}
                                    for f in runs["files"]]
                data[key] = d
        return data

    def log_z_from(self, data, rng=None, which=None):
        """Leaf ln Z at beta = 1 (relative to the root at its anchor);
        ``rng``: one bootstrap replicate of the whole calculation (lanes at run
        anchors, moving blocks in run ladders, ONE moving-block resample of the
        exploration ladder's rows shared by every ladder part); ``which``: run
        ladders A / B only (repetitions)."""
        S, P, parts = self.S, self.ST["partition"], self.ST["parts"]
        counts = None
        if rng is not None:
            tmax = [int(d["t"].max()) for d in data.values() if isinstance(d, dict)
                    and d.get("kind") == "series" and len(d["t"])]
            tmax += [int(t.max()) for d in data.values() if isinstance(d, dict)
                     and d.get("kind") == "ragged" for t in d["t"] if len(t)]
            n_t = max(tmax + [0]) + 1
            counts = np.bincount(H.moving_blocks(n_t, S["block"], rng), minlength=n_t)
        alp, seg = {}, {}
        for n in P["splits"]:
            d = data.get(("anchor", n))
            if d is None:
                if self.needed(("anchor", n)):
                    return None
                continue
            lab = d["lab"]
            if rng is not None:
                lab = (lab[:, rng.integers(0, lab.shape[1], lab.shape[1])] if d["kind"] == "lanes"
                       else np.repeat(lab, counts[d["t"]]))
            if np.size(lab) == 0:
                return None
            p0 = float(np.clip(np.mean(lab), 1e-12, 1 - 1e-12))
            alp[n] = (np.log(p0), np.log1p(-p0))
        for c in P["regions"]:
            if c == P["root"]:
                continue
            part = parts.get(("segment", c), {})
            if part.get("empty"):
                seg[c] = 0.0
                continue
            d = data.get(("segment", c))
            if d is None:
                if part.get("skipped") or not self.needed(("segment", c)):
                    seg[c] = None
                    continue
                return None
            if d["kind"] == "ragged":
                Vs = d["V"] if rng is None else [np.repeat(v, counts[t]) for v, t in zip(d["V"], d["t"])]
                if any(len(v) == 0 for v in Vs):
                    return None
                seg[c] = H.ladder_sum_ragged(Vs, d["betas"])
            else:
                Vs = d["V"] if which is None else [d["V"][which]]
                if rng is not None:
                    Vs = [v[H.moving_blocks(len(v), S["block"], rng)] for v in Vs]
                seg[c] = H.ladder_sum(Vs, d["betas"])
        return H.leaf_log_z({"nodes": P["nodes"]}, P["root"], alp, seg)

    def leaf_samples(self, leaf, data, E, fraction=1.0):
        """References to the cold samples of a kept leaf (every eligible
        sweep, with repeats): its restricted ladders' final windows; the
        exploration ladder's beta = 1 stream in the final window, classified
        into the leaf (segment from the ladder, an empty segment under a
        ladder anchor, or a coarse root's mixing window); else the beta = 1
        anchor lanes classified into it. ``{"run", "prod_index", "slot"}``
        arrays, in time order per run."""
        S, P, parts = self.S, self.ST["partition"], self.ST["parts"]
        part = parts.get(("segment", leaf), {})
        d = data.get(("segment", leaf))
        if part.get("source") == "runs" and d is not None:
            return {k: np.concatenate([x[k] for x in d["samples"]])
                    for k in ("run", "prod_index", "slot")}
        src = part if part.get("source") == "ladder" else (
            parts.get(("anchor", self.parent_of(leaf)), {}) if part.get("empty")
            else parts.get(("mix", leaf), {}))
        if src.get("source") == "ladder":
            n_fin = max(2, int(round(float(fraction) * S["n_prod"])))
            lo, hi = src["settle_row"], min(src["settle_row"] + n_fin, len(E["rows"]))
            r = np.arange(lo, hi)
            top = len(E["betas"]) - 1
            ins = _inside(P["regions"][leaf], E["S"][r, top], E["V"][r, top])
            return {"run": np.full(int(ins.sum()), "explore"), "prod_index": r[ins],
                    "slot": np.full(int(ins.sum()), top)}
        empty = {"run": np.zeros(0, "<U32"), "prod_index": np.zeros(0, int),
                 "slot": np.zeros(0, int)}
        return data.get(("anchor_samples", leaf), empty)

    # ---- stage 6: combination ------------------------------------------------------------
    def combine(self):
        S, P = self.S, self.ST["partition"]
        model = self.model
        exp = _load(self.path("explore.pkl"))
        result = {"status": "done", "partition": self.partition_summary(),
                  "settings": dict(S), "init": {k: v for k, v in self.ST["init"].items()
                                                if k != "info"},
                  "gpu_seconds": self.ST["seconds"]}
        if P["single"]:
            # one kinetic set at beta = 1 (discovery found one candidate): the exploration
            # ladder's beta = 1 stream over its exploration production (every sweep); its
            # round trips stay a warning, as for every part. This single-set shortcut is
            # the current measured behaviour; removing it needs validation.
            n = _n_rec(exp)
            top = len(exp["betas"]) - 1
            refs = {"run": np.full(n, "explore"), "prod_index": np.arange(n),
                    "slot": np.full(n, top)}
            warn = ({"exploration ladder": ["no ladder round trips"]}
                    if int(exp.get("round_trips", 0)) == 0 else {})
            result.update(complete=True, leaves=[0], weights={0: 1.0},
                          weight_quantiles={0: [1.0, 1.0, 1.0]}, log_z={0: 0.0},
                          sample_refs=refs, sample_leaf=np.zeros(n, int),
                          sample_weight=np.full(n, 1.0 / max(n, 1)), warnings=warn,
                          single_set_shortcut=True)
        else:
            result.update(self.weights())
        man = sampler_manifest(exp, model=model)
        man["partition"] = {"single": P["single"], "coarse_root": bool(P.get("coarse_root")),
                            "leaves": result.get("leaves"),
                            "collapsed": sorted(P.get("collapsed", {}))}
        man["weights"] = {"complete": result.get("complete"), "weights": result.get("weights"),
                          "weight_quantiles": result.get("weight_quantiles"),
                          "negligible": result.get("negligible", {}),
                          "omitted_upper": result.get("omitted_upper", 0.0),
                          "sources": result.get("sources", {}),
                          "unresolved": result.get("unresolved", [])}
        result["manifest"] = man
        _save(self.path("pipeline_result.pkl"), result)
        self.ST["stage"] = "done"
        self.save()
        return result

    def partition_summary(self):
        """Every partition key the stages produced (kinetic sets, tree, regions,
        splits, collapsed nodes, leaves, the incomplete reason)."""
        P = self.ST.get("partition", {})
        return {k: P[k] for k in ("kinetic", "single", "tree", "nodes", "root", "regions",
                                  "splits", "collapsed", "coarse_root", "leaves", "incomplete",
                                  "unvalidated") if k in P}

    def conditional_samples(self):
        """When probabilities are unresolved: the exploration ladder's beta = 1
        stream (every production sweep) classified into the frozen leaves,
        as references with leaf labels and no weights (conditional results
        only, never a normalized global posterior)."""
        P = self.ST["partition"]
        E = self.ladder_frames()
        top = len(E["betas"]) - 1
        r = np.arange(len(E["rows"]))
        lab = np.full(len(r), -1)
        for leaf in P.get("leaves", []):
            ins = _inside(P["regions"][leaf], E["S"][r, top], E["V"][r, top])
            lab[ins & (lab < 0)] = leaf
        ok = lab >= 0
        return {"conditional_refs": {"run": np.full(int(ok.sum()), "explore"),
                                     "prod_index": r[ok], "slot": np.full(int(ok.sum()), top)},
                "conditional_leaf": lab[ok]}

    def weights(self):
        S, P, parts = self.S, self.ST["partition"], self.ST["parts"]
        dom = self.ST.get("dominance") or {"dropped": []}
        unresolved = {f"{k[0]} {k[1]}": p["unresolved"] for k, p in parts.items()
                      if p.get("unresolved") and self.needed(k)}
        data = None if unresolved else self.collect("final")
        lz = None if data is None else self.log_z_from(data)
        if lz is None:
            out = H.combine_weights({}, [], {}, unresolved=list(unresolved) or ["missing parts"])
            out["unresolved_reasons"] = unresolved
            out.update(self.conditional_samples())
            return out
        it = range(int(S["n_boot"]))
        if self.verbose:
            try:
                from tqdm.auto import tqdm
                it = tqdm(it, desc="stage 6: bootstrap of the whole calculation")
            except ImportError:
                pass
        boots = [b for b in (self.log_z_from(data, rng=np.random.default_rng(int(S["seed"]) + 100 + i))
                             for i in it) if b is not None]
        reps = {g: self.log_z_from(data, which=i) for i, g in enumerate("AB")}
        drop = set(dom.get("dropped", []))
        lz = {l: v for l, v in lz.items() if l not in drop}
        boots = [{l: v for l, v in b.items() if l not in drop} for b in boots]
        E = self.ladder_frames()
        kept = [l for l in P["leaves"] if l in lz]
        refs, sleaf = [], []
        for leaf in kept:
            r = self.leaf_samples(leaf, data, E)
            refs.append(r)
            sleaf.append(np.full(len(r["prod_index"]), leaf))
        n_s = {leaf: len(x["prod_index"]) for leaf, x in zip(kept, refs)}
        out = H.combine_weights(lz, boots, n_s)
        sw_leaf = out["sample_weight"]
        sleaf = np.concatenate(sleaf) if sleaf else np.zeros(0, int)
        sample_refs = ({k: np.concatenate([r[k] for r in refs]) for k in ("run", "prod_index",
                                                                          "slot")}
                       if refs else None)
        out.update(sample_refs=sample_refs, sample_leaf=sleaf,
                   sample_weight=np.array([sw_leaf[l] for l in sleaf]),
                   log_z_boot_sd={l: float(np.std([b[l] for b in boots])) for l in lz},
                   repetitions=reps, leaves=kept,
                   negligible={l: dom.get("w_up", {}).get(l) for l in dom.get("dropped", [])},
                   omitted_upper=float(dom.get("omitted_upper", 0.0)), dominance=dom,
                   sources={f"{k[0]} {k[1]}": p.get("source") for k, p in parts.items()},
                   warnings={f"{k[0]} {k[1]}": p["warnings"] for k, p in parts.items()
                             if p.get("warnings")})
        return out

    # ---- stability of the estimates --------------------------------------------
    def window_estimates(self, fractions, n_boot=30):
        """The complete probability calculation repeated on the first
        ``fraction`` of every final window (estimates against sampling time;
        final weights are never reused for an earlier window). Per fraction:
        ``weights``, ``weight_quantiles`` (bootstrap 16/50/84),
        ``sample_refs``, ``sample_leaf``, ``sample_weight``; None where an
        estimate is not available."""
        S, P = self.S, self.ST.get("partition", {})
        out = []
        if P.get("single"):
            exp = _load(self.path("explore.pkl"))
            n = _n_rec(exp)
            top = len(exp["betas"]) - 1
            for f in fractions:
                m = max(2, int(round(f * n)))
                out.append({"fraction": float(f), "weights": {0: 1.0},
                            "weight_quantiles": {0: [1.0, 1.0, 1.0]},
                            "sample_refs": {"run": np.full(m, "explore"),
                                            "prod_index": np.arange(m),
                                            "slot": np.full(m, top)},
                            "sample_leaf": np.zeros(m, int),
                            "sample_weight": np.full(m, 1.0 / m)})
            return out
        if "parts" not in self.ST:
            return [None for _ in fractions]
        dom = self.ST.get("dominance") or {"dropped": []}
        drop = set(dom.get("dropped", []))
        E = self.ladder_frames()
        for f in fractions:
            data = self.collect("final", fraction=f)
            lz = None if data is None else self.log_z_from(data)
            if lz is None:
                out.append(None)
                continue
            boots = [b for b in (self.log_z_from(data, rng=np.random.default_rng(
                int(S["seed"]) + 500 + i)) for i in range(int(n_boot))) if b is not None]
            lz = {l: v for l, v in lz.items() if l not in drop}
            boots = [{l: v for l, v in b.items() if l not in drop} for b in boots]
            kept = [l for l in P["leaves"] if l in lz]
            refs = [self.leaf_samples(l, data, E, fraction=f) for l in kept]
            n_s = {l: len(r["prod_index"]) for l, r in zip(kept, refs)}
            w = H.combine_weights(lz, boots, n_s)
            sleaf = (np.concatenate([np.full(n_s[l], l) for l in kept]) if kept
                     else np.zeros(0, int))
            out.append({"fraction": float(f), "weights": w.get("weights"),
                        "weight_quantiles": w.get("weight_quantiles"),
                        "sample_refs": ({k: np.concatenate([r[k] for r in refs])
                                         for k in ("run", "prod_index", "slot")}
                                        if refs else None),
                        "sample_leaf": sleaf,
                        "sample_weight": np.array([w["sample_weight"][l] for l in sleaf])})
        return out

    # ---- driver -------------------------------------------------------------
    _UNTIL = {"warmup": ("explore",), "exploration": ("estimate", "combine", "done"),
              "sampling": ("done",)}

    def run(self, until="sampling"):
        """Run (or continue) up to the end of a pipeline stage: ``"warmup"``,
        ``"exploration"`` (discovery, heating, freezing) or ``"sampling"``
        (probabilities and the combined result). Returns ``{"status":
        "finished" | "stopped", "stage", "reason"}`` (plus the combined
        result when sampling finishes)."""
        model = self.model
        model.set_parameters(self.ST["init"]["theta_ref"])
        steps = {"warmup": self.warmup, "explore": self.explore, "discover": self.discover,
                 "heat": self.heat, "freeze": self.freeze, "estimate": self.estimate}
        stop_at = self._UNTIL[until]
        while self.ST["stage"] not in stop_at and self.ST["stage"] not in ("combine", "done"):
            if self.out_of_time():
                break
            ok = steps[self.ST["stage"]]()
            if ok is False:
                break
            if self.ST.get("paused"):
                break
        if until == "sampling" and self.ST["stage"] == "combine":
            res = self.combine()
            return {"status": "finished", "stage": "done", "result": res}
        if self.ST["stage"] in stop_at or (until != "sampling"
                                           and self.ST["stage"] in ("combine", "done")):
            self.save()
            out = {"status": "finished", "stage": self.ST["stage"]}
            if until == "sampling":
                p = self.path("pipeline_result.pkl")
                if os.path.exists(p):
                    out["result"] = _load(p)
                else:
                    P = self.ST.get("partition", {})
                    out["result"] = {"status": "done", "complete": False,
                                     "reason": P.get("incomplete") or P.get("unvalidated"),
                                     "partition": self.partition_summary()}
            return out
        self.save()
        reason = ("too little free disk space" if self.ST.pop("paused", None) == "disk"
                  else "time allowance")
        self.note(f"stopped in step '{self.ST['stage']}' ({reason}); call the stage again to "
                  "continue")
        self.save()
        return {"status": "stopped", "stage": self.ST["stage"], "reason": reason}
