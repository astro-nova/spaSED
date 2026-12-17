"""
p2_pipeline_frozen.py -- FROZEN copy of spased/fitting/pipeline.py at commit 6d0ddb8 (2026-10-21/22),
kept so the P2 / P2b work directories (pipeline_state.pkl, explore.pkl, discovery/heat/confirm/segment/anchor
pickles) stay readable after the six-stage rework removed run_scene_pipeline. For reading stored runs
(the K1-K3, P2b, SMC0 cells use _Pipeline(None, ...).frames / ladder_frames / start_states and _inside);
not maintained, not part of the production path. Original module docstring follows.

pipeline.py -- the resumable global-sampling pipeline for a scene (v1).

``run_scene_pipeline`` runs the five stages of ``todo/cleanup_review.md``
(C4-C6) with every rule fixed in :data:`PIPELINE_SETTINGS`:

1. initialization: integrated photometry -> one-zone nested sampling ->
   seeds spread over its modes -> lifted to resolved states (amplitudes
   fitted through the resolved likelihood); the best is the reference point;
2. exploration: the production ladder, then fixed-beta discovery lanes at
   rungs chosen from the ladder's communication profile (own states and
   quenches from hotter rungs);
3. discovery and freezing: kinetic sets per rung (spectral-gap rule, a
   single set allowed), leaves at beta = 1, heating lanes from every
   candidate and beta = 1 confirmation lanes for candidates held by few
   lanes, the tree from measured crossings, frozen region constraints
   (held-out by lane; a split that cannot be validated -> incomplete; a
   collapsed root -> one coarse region gated in stage 4);
4. estimation: per split, anchor lanes (child log-odds); per node, two
   restricted ladders (edge-wise BAR); chunked settling with pre-stated
   gates, then fresh production windows; leaves keep their beta = 1 states;
5. combination: region weights with bootstrap uncertainty and per-sample
   weights, or an explicit incomplete result.

Everything is stored under ``workdir``: ``pipeline_state.pkl`` (the
bookkeeping), one result file per sampler run (resumable checkpoints), and
``pipeline_result.pkl`` at the end. Each call continues where the last
stopped within ``time_budget``.
"""

import os
import pickle
import time

import numpy as np

from .regional import hierarchy as H
from .regional.msm import kinetic_sets
from .regional.production import run_production_ladder, sampler_manifest
from .regional.jax_pt import fixed_temperature_start, region_constraint, _region_inside_np

__all__ = ["PIPELINE_SETTINGS", "run_scene_pipeline", "load_pipeline_result"]

PIPELINE_SETTINGS = {
    # stage 1: initialization
    "integrated": True, "n_seeds": 8, "error_floor": 0.02, "nlive": 500, "dlogz": 0.1,
    "maxcall": None, "lift_maxiter": 300,
    # stage 2: exploration and discovery runs
    # ladder snapshots hold every replica's full state (AGN: ~80 x 16k floats, ~5 MB each):
    # few are needed (discovery starts), so keep them sparse
    "n_explore": 1000, "keep_ladder_every": 50, "keep_every": 5,
    "disc_fractions": (0.25, 0.5, 0.75), "n_disc_lanes": 16, "n_disc": 400, "disc_burn": 150,
    "disc_keep_every": 25,
    # stage 3: discovery and freezing
    "msm_lag": 10, "tica_lag": 10, "n_micro": 60, "gap_min": 10.0, "min_component_share": 0.05,
    "n_cross": 20, "dwell": 5, "acc_min": 0.98, "n_heat_lanes": 8,
    # beta = 1 lanes per candidate for held-out validation: candidates held by fewer discovery
    # lanes get confirmation lanes (new trajectories from their kept states) up to this number
    "min_candidate_lanes": 4,
    # stage 4 (one concurrent loop): the exploration ladder continues; restricted runs start
    # alongside where it falls short (no coverage after one chunk, or no gate after
    # ladder_patience sweeps); gates on the estimate (agreement, overlap), round trips a
    # warning; dominance checks every round once all needed parts settled: combined bound
    # <= dominance_tol, overall error allowance dominance_alpha (3 sigma) over the checks
    "ladder_min_frames": 100, "ladder_patience": 1000, "overlap_min": 0.03,
    "dominance_tol": 0.003, "dominance_alpha": 0.00135, "dominance_boot": 100,
    "n_anchor_lanes": 32, "chunk": 100, "min_settle": 300, "max_settle": 3000,
    "anchor_tol": 2.0, "ladder_tol": 2.0, "min_tours": 2, "n_prod": 600, "sample_every": 5,
    # futility: a restricted part whose |d| - 2 se stays beyond futility_nats over its last
    # futility_checks gate checks without shrinking below futility_ratio is unresolved early
    "futility_checks": 5, "futility_nats": 10.0, "futility_ratio": 0.75,
    # stage 5: uncertainty
    "block": 50, "n_boot": 200,
    "seed": 0,
}

_STAGES = ("init", "explore", "discover", "heat", "freeze", "estimate", "combine", "done")
# settings of the heating lanes: restart_from="heat" reruns them only when one of these changes
_HEAT_SETTINGS = ("n_heat_lanes", "n_disc", "disc_burn", "disc_keep_every", "seed")


def _save(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def _load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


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


def load_pipeline_result(workdir):
    """The final result of a finished pipeline (``pipeline_result.pkl``)."""
    return _load(os.path.join(workdir, "pipeline_result.pkl"))


class _Pipeline:

    def __init__(self, observations, model, sps, spatial_priors, workdir, settings, ladder_kwargs,
                 time_budget, verbose, init_draws=None, restart_from=None):
        self.obs, self.model, self.sps, self.priors = observations, model, sps, spatial_priors
        self.dir = workdir
        os.makedirs(workdir, exist_ok=True)
        self.state_path = os.path.join(workdir, "pipeline_state.pkl")
        self.t0 = time.time()
        self.deadline = None if time_budget is None else self.t0 + float(time_budget)
        self.verbose = verbose
        if os.path.exists(self.state_path):
            self.ST = _load(self.state_path)
            new = dict(PIPELINE_SETTINGS, **(settings or {}))
            # settings added in later versions: their defaults
            for k, v in PIPELINE_SETTINGS.items():
                self.ST["settings"].setdefault(k, v)
            changed = {k for k in new if self.ST["settings"].get(k) != new[k]}
            if restart_from is not None:
                self.restart(restart_from, settings or {})
            elif changed and settings:
                self.note(f"settings differ from the stored run ({sorted(changed)}); the stored "
                          "ones are kept (restart_from=<stage> applies new settings from there)")
            self.S = self.ST["settings"]
        else:
            self.S = dict(PIPELINE_SETTINGS, **(settings or {}))
            self.ST = {"version": 1, "settings": self.S, "stage": "init", "seconds": 0.0,
                       "log": []}
        self.ladder_kwargs = dict(ladder_kwargs or {})
        self.init_draws = init_draws
        self.rng = np.random.default_rng(int(self.S["seed"]))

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

    def ladder(self, file, continue_from, num_sweeps, **kw):
        """One sampler call, resumable through ``file``."""
        args = {k: v for k, v in self.ladder_kwargs.items()
                if k not in ("verbose", "checkpoint_path", "time_budget", "num_sweeps",
                             "continue_from")}
        args.update(kw)
        budget = self.remaining()
        t = time.time()
        res = run_production_ladder(
            self.obs, self.model, self.sps, self.priors, continue_from=continue_from,
            num_sweeps=int(num_sweeps), checkpoint_path=self.path(file),
            time_budget=None if not np.isfinite(budget) else max(budget, 30.0),
            verbose=self.verbose, **args)
        self.ST["seconds"] += time.time() - t
        if not os.path.exists(self.path(file)):           # the driver checkpoints; a start file
            _save(self.path(file), res)                  # replaced before any sweep is saved
        return res

    def out_of_time(self, margin=60.0):
        return self.remaining() < margin

    # ---- stage 1 ------------------------------------------------------------
    def initialize(self):
        from .integrated import (integrated_observations, one_zone_model, nested_draws,
                                 select_seeds, lift, fit_amplitudes)
        S, model = self.S, self.model
        theta0 = np.asarray(model.theta, float).copy()
        seeds, lnps, info = [], [], {}
        if S["integrated"]:
            try:
                obs1, info["bands"] = integrated_observations(self.obs, model, S["error_floor"])
                model1 = one_zone_model(model)
                model1.emulator = getattr(model, "emulator", None)
                if self.init_draws is not None:
                    draws = np.asarray(self.init_draws, float)
                    if draws.ndim != 2 or draws.shape[1] != model1.ndim:
                        raise ValueError(f"init_draws: shape {draws.shape}, the one-zone model has "
                                         f"{model1.ndim} free parameters")
                    info["nested"] = {"source": "init_draws (supplied)", "logz": np.nan,
                                      "ncall": 0}
                else:
                    draws, info["nested"] = nested_draws(model1, obs1, self.sps, nlive=S["nlive"],
                                                         dlogz=S["dlogz"], maxcall=S["maxcall"],
                                                         seed=S["seed"], verbose=self.verbose)
                idx = select_seeds(draws, S["n_seeds"], seed=S["seed"])
                info.update(n_draws=len(draws), seed_draws=draws[idx])
                starts = np.stack([lift(model, model1, d, self.sps) for d in draws[idx]])
                self.note(f"stage 1: {len(starts)} seeds from {len(draws)} integrated draws; fitting "
                          "their amplitude fields (one compilation, then every seed)")
                seeds, lnps = fit_amplitudes(model, self.obs, self.sps, starts, self.priors,
                                             maxiter=S["lift_maxiter"], progress=bool(self.verbose))
                seeds, lnps = list(seeds), list(lnps)
            except (ImportError, NotImplementedError) as err:
                info["integrated_skipped"] = f"{type(err).__name__}: {err}"
                self.note(f"stage 1: integrated initialization skipped ({info['integrated_skipped']})")
        if not seeds:
            model.set_parameters(theta0)
            self.note("stage 1: one seed, the configured state; fitting its amplitude fields")
            seeds, lnps = fit_amplitudes(model, self.obs, self.sps, theta0[None], self.priors,
                                         maxiter=S["lift_maxiter"], progress=bool(self.verbose))
            seeds, lnps = list(seeds), list(lnps)
        order = np.argsort(lnps)                       # highest last (coldest replicas)
        seeds, lnps = np.asarray(seeds)[order], np.asarray(lnps)[order]
        self.ST["init"] = {"seeds": seeds, "log_posterior": lnps, "theta_ref": seeds[-1].copy(),
                           "info": info}
        model.set_parameters(seeds[-1])
        self.ST["stage"] = "explore"
        self.save()

    # ---- stage 2 ------------------------------------------------------------
    def explore(self):
        S = self.S
        f = "explore.pkl"
        res = _load(self.path(f)) if os.path.exists(self.path(f)) else None
        in_prod = res is not None and res["state"]["phase"] == "production"
        need = S["n_explore"] - (_n_rec(res) if in_prod else 0)
        if need > 0:
            self.note(f"stage 2: exploration ladder ({need} production sweeps to go)")
            res = self.ladder(f, res, need, init_theta=self.ST["init"]["seeds"] if res is None else None,
                              keep_ladder_every=S["keep_ladder_every"], keep_every=S["keep_every"],
                              trace_every=1)
            if res.get("stopped_early") or _n_rec(res) < S["n_explore"]:
                return False
        if "discovery" not in self.ST:
            self.ST["discovery"] = self.discovery_start(res)
            self.save()
        D = self.ST["discovery"]
        dres = _load(self.path(D["file"]))
        need = S["n_disc"] - _n_rec(dres)
        if need > 0:
            self.note(f"stage 2: discovery lanes at beta {np.round(D['rung_betas'], 4).tolist()} "
                      f"({need} sweeps to go)")
            dres = self.ladder(D["file"], dres, need, exchange=False, region=None, trace_every=1,
                               keep_ladder_every=S["disc_keep_every"], keep_every=10 ** 9,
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
        LS = np.asarray(res["ladder_samples"], float)
        n_l = int(S["n_disc_lanes"])
        lane_slot, rows, kind = [], [], []
        seeds = np.asarray(self.ST["init"]["seeds"], float)
        for i, s in enumerate(slots):
            src = slots[i - 1] if i > 0 else 1
            n_seed = min(len(seeds), n_l // 4) if s == N - 1 else 0
            n_q = 0 if src == s else (n_l - n_seed) // 2
            n_own = n_l - n_seed - n_q
            for k in np.linspace(0, len(LS) - 1, n_own).round().astype(int):
                rows.append(LS[k, s]); kind.append("own")
            for k in np.linspace(0, len(LS) - 1, n_q).round().astype(int):
                rows.append(LS[k, src]); kind.append("quench")
            for k in range(n_seed):
                rows.append(seeds[-1 - k]); kind.append("seed")
            lane_slot += [s] * n_l
        start = fixed_temperature_start(res, np.asarray(lane_slot), np.asarray(rows),
                                        phase="production")
        start["state"]["key"] = np.asarray(np.random.default_rng(S["seed"] + 1).integers(
            0, 2 ** 31, 2), dtype=np.uint32)
        file = "discovery.pkl"
        _save(self.path(file), start)
        return {"file": file, "slots": slots, "rung_betas": betas[slots].tolist(),
                "lane_slot": np.asarray(lane_slot), "lane_kind": np.asarray(kind)}

    # ---- stage 3 ------------------------------------------------------------
    def frames(self, which="discovery"):
        """Records after burn-in of the discovery lanes (or the heating lanes,
        ``which="heat"``, or the confirmation lanes, ``which="confirm"``):
        features ``(n_t, lanes, F)`` (the summaries, then V) and the kept
        states with their summaries, V, lanes and sweeps."""
        S = self.S
        D = self.ST[which]
        dres = _load(self.path(D["file"]))
        burn = int(S["disc_burn"])
        Sm = np.asarray(dres["summaries"], float)[:, 1:]
        V = np.asarray(dres["V"], float)[:, 1:]
        X = np.concatenate([Sm, V[..., None]], axis=2)[burn:]
        sw = np.asarray(dres.get("ladder_sweeps", []), int)
        keep = sw >= burn
        LS = np.asarray(dres["ladder_samples"], np.float32)[keep][:, 1:]
        kept = {"theta": LS, "S": Sm[sw[keep]], "V": V[sw[keep]], "sweep": sw[keep],
                "lane": np.broadcast_to(np.arange(LS.shape[1]), LS.shape[:2])}
        return X, kept

    def discover(self):
        """Kinetic sets per rung; the beta = 1 sets are the candidate leaves.
        One set at beta = 1 -> one region. Otherwise the heating stage
        decides where the candidates merge (single-lane candidates, e.g. one
        slow lane, merge at a cold rung or collapse at freezing)."""
        S, D = self.S, self.ST["discovery"]
        X, _ = self.frames()
        slot_of_lane = D["lane_slot"]
        kin, labels = [], []
        rungs = D["slots"]
        if self.verbose:
            try:
                from tqdm.auto import tqdm
                rungs = tqdm(D["slots"], desc="stage 3: kinetic sets per rung")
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
            self.note(f"stage 3: beta {self.ST['discovery']['rung_betas'][len(kin) - 1]:.4g}: "
                      f"{ks['n_sets']} kinetic set(s) (gap {ks['gap']:.1f}, split by "
                      f"{ks['split_by']}, lanes per set {lanes_per_set}), weak candidates {ks['weak']}")
        part = {"kinetic": kin, "leaf_labels_top": labels[-1]}
        if kin[-1]["n_sets"] == 1:
            part.update(single=True, leaves=[0], regions={0: []}, root=0,
                        tree={"nodes": {0: {"children": (), "leaves": [0], "anchor_rung": None}},
                              "roots": [0]})
            self.note("stage 3: one kinetic set at beta = 1: one region, no weighting")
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
        start = fixed_temperature_start(exp, np.asarray(lane_slot), np.asarray(rows),
                                        phase="production")
        start["state"]["key"] = np.asarray(np.random.default_rng(S["seed"] + 2).integers(
            0, 2 ** 31, 2), dtype=np.uint32)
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
        start = fixed_temperature_start(exp, np.full(len(rows), D["slots"][-1]), np.asarray(rows),
                                        phase="production")
        start["state"]["key"] = np.asarray(np.random.default_rng(S["seed"] + 3).integers(
            0, 2 ** 31, 2), dtype=np.uint32)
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
            self.note(f"stage 3: {what} ({need} sweeps to go)")
            res = self.ladder(rec["file"], res, need, exchange=False, region=None, trace_every=1,
                              keep_ladder_every=S["disc_keep_every"], keep_every=10 ** 9,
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
        X, _ = self.frames()
        Xh = self.frames("heat")[0] if Hs is not None else None
        Xc = self.frames("confirm")[0] if Cs is not None else None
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
            self.note(f"stage 3: INCOMPLETE: {P['incomplete']}")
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
        mixing stage 4 checks."""
        S, D, P = self.S, self.ST["discovery"], self.ST["partition"]
        if P["single"] or P.get("incomplete"):
            self.ST["stage"] = "combine" if P["single"] else "done"
            self.save()
            return
        if "label_clf" not in P:
            raise RuntimeError("stage 3 (heat) of this run predates the confirmation lanes: "
                               "rerun it with restart_from='heat' (a stored heating run is kept)")
        X, _ = self.frames()
        cols_top = np.flatnonzero(D["lane_slot"] == D["slots"][-1])
        Xt, yt = X[:, cols_top, :-1], P["leaf_labels_top"]
        if P.get("confirm_labels") is not None:
            Xc = self.frames("confirm")[0][..., :-1]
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
                self.note(f"stage 3: split of node {n} not frozen (held-out accuracy {acc}): "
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
            self.note(f"stage 3: INCOMPLETE: {P['unvalidated']}")
            self.ST["stage"] = "done"
        elif len(leaves) == 1:
            P["coarse_root"] = True
            self.note("stage 3: the root split did not freeze: one coarse region; stage 4 checks "
                      "that the exploration ladder mixes between its candidates")
            self.ST["stage"] = "estimate"
        else:
            self.note(f"stage 3: {len(leaves)} frozen leaves, {len(splits)} splits")
            self.ST["stage"] = "estimate"
        self.save()

    # ---- stage 4: one concurrent loop ----------------------------------------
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
        slot per recorded row, and its beta = 1 samples with their rows."""
        ex = _load(self.path("explore.pkl"))
        Sm = np.asarray(ex["summaries"], float)
        rows = np.asarray(ex["summary_sweeps"], int)
        V = np.asarray(ex["V"], float)[rows]
        ss = np.asarray(ex["sample_sweeps"], int)
        ok = np.isin(ss, rows)
        return {"S": Sm, "V": V, "rows": rows, "betas": np.asarray(ex["betas"], float),
                "samples": np.asarray(ex["samples"], np.float32)[ok],
                "sample_rows": np.searchsorted(rows, ss[ok]), "tours": int(ex.get("tours", 0)),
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
            start = fixed_temperature_start(exp, np.full(n_l, s0), rows, phase="production")
            f = f"anchor_{n}.pkl"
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
            start = fixed_temperature_start(exp, slots, rows, phase="production")
            f = f"segment_{c}_{g}.pkl"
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
                    independence=False,
                    keep_ladder_every=S["sample_every"] if (prod and runs.get("top")) else None,
                    keep_every=(S["sample_every"] if (prod and key[0] == "segment"
                                                      and key[1] in P["leaves"]) else 10 ** 9))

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

    def projected_remaining(self, extra, n_rows):
        """Sweeps still projected for this loop, summed over the samplers: the
        exploration ladder (to the slowest live part's fresh window, at the
        minimum settling) and every active restricted run (each ladder or lane
        set: minimum settling + n_prod)."""
        S, parts = self.S, self.ST["parts"]
        lad, runs_rem = 0, 0
        for k, p in parts.items():
            if p["phase"] == "done" or not self.needed(k):
                continue
            if p["source"] is None:
                lad = max(lad, max(0, S["min_settle"] - extra) + S["n_prod"])
            elif p["source"] == "ladder":
                lad = max(lad, p["settle_row"] + S["n_prod"] - n_rows)
            r = p.get("runs")
            if r and r["phase"] != "done" and p["source"] in (None, "runs"):
                n = min(r.get("n", {}).get(f, 0) for f in r["files"])
                rem = (r["settle_end"] + S["n_prod"] - n if r["phase"] == "prod"
                       else max(0, S["min_settle"] - n) + S["n_prod"])
                runs_rem += max(rem, 0) * len(r["files"])
        return int(lad + runs_rem)

    def estimate(self):
        """The concurrent loop (see the block comment above)."""
        S = self.S
        if "parts" not in self.ST:
            self.setup_parts()
        parts = self.ST["parts"]
        f0 = int(self.ST["freeze_row"])
        live = lambda: {k: p for k, p in parts.items() if p["phase"] != "done" and self.needed(k)}
        bar = None
        if self.verbose:
            try:
                from tqdm.auto import tqdm
                bar = tqdm(total=1, desc="stage 4 (sweeps over all samplers, projected at the "
                                         "minimum settling)")
            except ImportError:
                pass
        done_sw = [0]
        counts = {"rows": int(self.ST["freeze_row"])}
        if os.path.exists(self.path("explore.pkl")):
            counts["rows"] = _n_rec(_load(self.path("explore.pkl")))

        def advance_bar(n_sw=0):
            if bar is None:
                return
            done_sw[0] += int(n_sw)
            rem = self.projected_remaining(counts["rows"] - f0, counts["rows"])
            bar.total = done_sw[0] + rem
            bar.n = done_sw[0]
            n_set = sum(p["source"] is not None for k, p in parts.items() if self.needed(k))
            n_run = sum(bool(p.get("runs")) and p["runs"]["phase"] != "done"
                        for k, p in parts.items() if self.needed(k))
            bar.set_postfix(refresh=False, settled=f"{n_set}/{sum(self.needed(k) for k in parts)}",
                            restricted_runs=n_run,
                            dropped=len((self.ST.get("dominance") or {}).get("dropped", [])))
            bar.refresh()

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
                                 keep_ladder_every=None, keep_every=S["keep_every"],
                                 progress=False)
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
                        r2 = self.ladder(f, r, min(S["chunk"], target - _n_rec(r)), progress=False, **kw)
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
                        self.note(f"stage 4: {key[0]} {key[1]} settled on the exploration ladder "
                                  f"(row {n_rows})")
                    elif not part.get("runs") and not part.get("runs_failed") and (
                            not info.get("coverage") and extra >= S["chunk"]
                            or extra >= S["ladder_patience"]):
                        self.start_runs(key, part)
                        self.note(f"stage 4: {key[0]} {key[1]}: restricted runs alongside "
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
                            self.note(f"stage 4: {key[0]} {key[1]} settled on restricted runs ({n} sweeps)")
                        elif n >= S["max_settle"]:
                            runs["phase"] = "done"
                            runs["unresolved"] = f"gate not passed: {g}"
                        elif why:
                            runs["phase"] = "done"
                            runs["unresolved"] = why
                            part.update(phase="done", unresolved=why)
                            self.note(f"stage 4: {key[0]} {key[1]} UNRESOLVED ({why})")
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
                self.note(f"stage 4: {gone} unresolved: the result will be incomplete; stopping the loop")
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
            self.note(f"stage 4: {key[0]} {key[1]}: frozen replicas {frozen}")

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
            self.note(f"stage 4: check {dom['check']} (z {z:.2f}): negligible at beta = 1: leaves "
                      f"{sorted(new)} (combined bound {dom['omitted_upper']:.2g}); their sampling stops")

    # ---- estimates ----------------------------------------------------------
    def collect(self, window):
        """Per part, the data of its estimate. ``"current"``: everything so far
        (ladder: all rows; restricted runs: the second half of their records);
        ``"final"``: the fresh windows after settling (ladder rows
        [settle_row, settle_row + n_prod), runs [settle_end, settle_end +
        n_prod)). None if a needed part has no data."""
        S, P = self.S, self.ST["partition"]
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
                hi = len(E["rows"]) if window == "current" else part["settle_row"] + S["n_prod"]
                _, _, d = self.ladder_data(key, E, lo, hi)
                data[key] = d
                continue
            runs = part["runs"]
            rs = [_load(self.path(f)) for f in runs["files"]]
            n = min(_n_rec(r) for r in rs)
            se_ = int(runs["settle_end"])
            sw = (np.arange(n // 2, n) if window == "current"
                  else np.arange(se_, min(n, se_ + S["n_prod"])))
            if key[0] == "anchor":
                data[key] = {"kind": "lanes", "lab": self.anchor_labels(key[1], rs[0], sw)}
                if window == "final" and runs.get("top") and len(rs[0].get("ladder_samples", [])):
                    lsw = np.asarray(rs[0]["ladder_sweeps"], int)
                    ok = lsw >= se_
                    th = np.asarray(rs[0]["ladder_samples"], np.float32)[ok][:, 1:]
                    lab = self.anchor_labels(key[1], rs[0], lsw[ok])
                    ch = P["nodes"][key[1]]["children"]
                    data[("anchor_samples", ch[0])] = th[lab]
                    data[("anchor_samples", ch[1])] = th[~lab]
            else:
                d = {"kind": "ladders", "V": [np.asarray(r["V"], float)[sw][:, 1:] for r in rs],
                     "betas": np.asarray(rs[0]["betas"], float)[1:]}
                if window == "final":
                    d["samples"] = [np.asarray(r["samples"], np.float32)[
                        np.asarray(r["sample_sweeps"]) >= se_] for r in rs]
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

    def leaf_samples(self, leaf, data, E):
        """Cold samples of a kept leaf: its restricted ladder's final window; the
        exploration ladder's beta = 1 stream in the final window, classified
        into the leaf (segment from the ladder, an empty segment under a
        ladder anchor, or a coarse root's mixing window); else the beta = 1
        anchor lanes classified into it."""
        S, P, parts = self.S, self.ST["partition"], self.ST["parts"]
        part = parts.get(("segment", leaf), {})
        d = data.get(("segment", leaf))
        if part.get("source") == "runs" and d is not None:
            return np.concatenate(d["samples"])
        src = part if part.get("source") == "ladder" else (
            parts.get(("anchor", self.parent_of(leaf)), {}) if part.get("empty")
            else parts.get(("mix", leaf), {}))
        if src.get("source") == "ladder":
            lo, hi = src["settle_row"], src["settle_row"] + S["n_prod"]
            r = E["sample_rows"]
            w = (r >= lo) & (r < hi)
            top = len(E["betas"]) - 1
            ins = _inside(P["regions"][leaf], E["S"][r[w], top], E["V"][r[w], top])
            return E["samples"][w][ins]
        return data.get(("anchor_samples", leaf), np.zeros((0, self.model.ndim), np.float32))

    # ---- stage 5 ------------------------------------------------------------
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
            # ladder's beta = 1 stream; its round trips stay a warning, as for every part
            smp = np.asarray(exp["samples"], np.float32)
            warn = ({"exploration ladder": ["no ladder round trips"]}
                    if int(exp.get("round_trips", 0)) == 0 else {})
            result.update(complete=True, leaves=[0], weights={0: 1.0},
                          weight_quantiles={0: [1.0, 1.0, 1.0]}, log_z={0: 0.0},
                          samples=smp, sample_leaf=np.zeros(len(smp), int),
                          sample_weight=np.full(len(smp), 1.0 / max(len(smp), 1)), warnings=warn)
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
            return out
        it = range(int(S["n_boot"]))
        if self.verbose:
            try:
                from tqdm.auto import tqdm
                it = tqdm(it, desc="stage 5: bootstrap of the whole calculation")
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
        samples, sleaf = [], []
        for leaf in kept:
            smp = self.leaf_samples(leaf, data, E)
            samples.append(smp)
            sleaf.append(np.full(len(smp), leaf))
        n_s = {leaf: len(x) for leaf, x in zip(kept, samples)}
        out = H.combine_weights(lz, boots, n_s)
        sw_leaf = out["sample_weight"]
        sleaf = np.concatenate(sleaf) if sleaf else np.zeros(0, int)
        out.update(samples=np.concatenate(samples) if samples else None, sample_leaf=sleaf,
                   sample_weight=np.array([sw_leaf[l] for l in sleaf]),
                   log_z_boot_sd={l: float(np.std([b[l] for b in boots])) for l in lz},
                   repetitions=reps, leaves=kept,
                   negligible={l: dom.get("w_up", {}).get(l) for l in dom.get("dropped", [])},
                   omitted_upper=float(dom.get("omitted_upper", 0.0)), dominance=dom,
                   sources={f"{k[0]} {k[1]}": p.get("source") for k, p in parts.items()},
                   warnings={f"{k[0]} {k[1]}": p["warnings"] for k, p in parts.items()
                             if p.get("warnings")})
        return out

    # ---- driver -------------------------------------------------------------
    def run(self, stop_after=None):
        model = self.model
        if self.ST["stage"] != "init":
            model.set_parameters(self.ST["init"]["theta_ref"])
        steps = {"init": self.initialize, "explore": self.explore, "discover": self.discover,
                 "heat": self.heat,
                 "freeze": self.freeze, "estimate": self.estimate}
        while self.ST["stage"] not in ("combine", "done"):
            stage = self.ST["stage"]
            if self.out_of_time():
                break
            if stop_after is not None and _STAGES.index(stage) > _STAGES.index(stop_after):
                self.save()
                return {"status": "stopped", "stage": stage, "state_file": self.state_path,
                        "reason": f"stop_after={stop_after!r}"}
            ok = steps[stage]()
            if ok is False:
                break
        if self.ST["stage"] == "combine":
            return self.combine()
        if self.ST["stage"] == "done":
            p = self.path("pipeline_result.pkl")
            if os.path.exists(p):
                return _load(p)
            ex = _load(self.path("explore.pkl")) if os.path.exists(self.path("explore.pkl")) else None
            P = self.ST.get("partition", {})
            return {"status": "done", "complete": False,
                    "reason": P.get("incomplete") or P.get("unvalidated"),
                    "partition": self.partition_summary(),
                    "manifest": sampler_manifest(ex, model=self.model) if ex else None}
        self.save()
        self.note(f"stopped in stage '{self.ST['stage']}' (time budget); call again to continue")
        return {"status": "stopped", "stage": self.ST["stage"], "state_file": self.state_path}


def run_scene_pipeline(observations, model, sps, spatial_priors=None, workdir="pipeline",
                       settings=None, ladder_kwargs=None, time_budget=None, stop_after=None,
                       init_draws=None, restart_from=None, verbose=1):
    """Run (or continue) the global-sampling pipeline for a scene.

    Parameters
    ----------
    observations, model, sps, spatial_priors :
        The scene. Set ``model.emulator`` first; ``model.theta`` is the
        initialization's starting point (its configured state when nested
        sampling is unavailable).
    workdir : str
        Directory for the state file and every sampler checkpoint; calling
        again with the same ``workdir`` continues the run.
    settings : dict, optional
        Overrides of :data:`PIPELINE_SETTINGS` (fixed at the first call).
    ladder_kwargs : dict, optional
        Passed to every :func:`~spased.dev.regional.production.run_production_ladder`
        call (e.g. ``batch_size``, ``warmup_rounds``).
    time_budget : float, optional
        Seconds for this call; the pipeline stops resumably when it runs out.
    restart_from : {"discover", "heat", "freeze", "estimate"}, optional
        Rerun from this stage on the stored exploration and discovery data,
        with ``settings`` applied from there; later results are discarded
        (the GPU stages before it are not repeated; "heat" keeps a stored
        heating run unless a heating setting changes and redoes the
        confirmation lanes and the tree).
    init_draws : (n, ndim_one_zone) array, optional
        Equal-weight draws of the one-zone model from an earlier nested fit
        (columns in the one-zone model's theta order: the scene's free
        parameters in declaration order), used instead of running dynesty.
        Only read by stage 1.
    stop_after : {"init", "explore", "discover", "heat", "freeze", "estimate"}, optional
        Stop (resumably) once this stage is finished, e.g. ``"init"`` for a
        cost screen before the sampler runs.

    Returns
    -------
    dict
        ``status`` ``"stopped"`` (call again) or ``"done"``. When done:
        ``complete``; ``weights`` (per leaf region), ``weight_quantiles``
        (16/50/84 over the bootstrap of the whole calculation), ``log_z``,
        ``repetitions`` (ladders A vs B), ``samples`` (retained beta = 1
        states of every leaf), ``sample_leaf``, ``sample_weight`` (``w_i /
        n_i``: the primary output), ``partition`` (kinetic sets, tree,
        frozen regions), ``unresolved`` / ``unresolved_reasons``, ``warnings``
        and the ``manifest``. An unresolved part (a coarse root whose ladder
        never mixes between its candidates included), a split that cannot be
        validated or a disconnected group gives ``complete=False`` and no
        normalized weights.
    """
    pipe = _Pipeline(observations, model, sps, spatial_priors, workdir, settings, ladder_kwargs,
                     time_budget, verbose, init_draws=init_draws, restart_from=restart_from)
    return pipe.run(stop_after=stop_after)
