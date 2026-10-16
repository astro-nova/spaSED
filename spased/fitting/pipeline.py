"""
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
   single set allowed), leaves at beta = 1, the tree from measured
   crossings, frozen region constraints (held-out by lane);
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

from . import hierarchy as H
from .msm import kinetic_sets
from .production import run_production_ladder, sampler_manifest
from .jax_pt import fixed_temperature_start, region_constraint, _region_inside_np

__all__ = ["PIPELINE_SETTINGS", "run_scene_pipeline", "load_pipeline_result"]

PIPELINE_SETTINGS = {
    # stage 1: initialization
    "integrated": True, "n_seeds": 8, "error_floor": 0.02, "nlive": 500, "dlogz": 0.1,
    "maxcall": None, "lift_maxiter": 300,
    # stage 2: exploration and discovery runs
    "n_explore": 1000, "keep_ladder_every": 10, "keep_every": 5,
    "disc_fractions": (0.25, 0.5, 0.75), "n_disc_lanes": 16, "n_disc": 400, "disc_burn": 150,
    "disc_keep_every": 10,
    # stage 3: discovery and freezing
    "msm_lag": 10, "tica_lag": 10, "n_micro": 60, "gap_min": 10.0, "min_component_share": 0.05,
    "n_cross": 20, "dwell": 5, "acc_min": 0.98,
    # stage 4: parts from the exploration ladder where good enough (extended once if short),
    # restricted runs elsewhere; one planned dominance check
    "ladder_reuse": True, "ladder_min_frames": 100, "explore_extend": 500,
    "dominance_tol": 0.003, "dominance_z": 3.0, "dominance_boot": 100,
    "n_anchor_lanes": 32, "chunk": 100, "min_settle": 300, "max_settle": 3000,
    "anchor_tol": 2.0, "ladder_tol": 2.0, "min_tours": 2, "n_prod": 600, "sample_every": 5,
    # stage 5: uncertainty
    "block": 50, "n_boot": 200,
    "seed": 0,
}

_STAGES = ("init", "explore", "discover", "freeze", "estimate", "combine", "done")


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


def load_pipeline_result(workdir):
    """The final result of a finished pipeline (``pipeline_result.pkl``)."""
    return _load(os.path.join(workdir, "pipeline_result.pkl"))


class _Pipeline:

    def __init__(self, observations, model, sps, spatial_priors, workdir, settings, ladder_kwargs,
                 time_budget, verbose, init_draws=None):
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
            changed = {k for k in new if self.ST["settings"].get(k) != new[k]}
            if changed and settings:
                self.note(f"settings differ from the stored run ({sorted(changed)}); the stored "
                          "ones are kept (start a new workdir to change them)")
            self.S = self.ST["settings"]
        else:
            self.S = dict(PIPELINE_SETTINGS, **(settings or {}))
            self.ST = {"version": 1, "settings": self.S, "stage": "init", "seconds": 0.0,
                       "log": []}
        self.ladder_kwargs = dict(ladder_kwargs or {})
        self.init_draws = init_draws
        self.rng = np.random.default_rng(int(self.S["seed"]))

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
        _save(self.path(file), res)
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
                for d in draws[idx]:
                    th, lp = lift(model, model1, d, self.obs, self.sps, self.priors,
                                  maxiter=S["lift_maxiter"])
                    seeds.append(th)
                    lnps.append(lp)
                self.note(f"stage 1: {len(seeds)} seeds lifted from {len(draws)} integrated draws "
                          f"(ln Z_int {info['nested']['logz']:.1f}, not a weight)")
            except (ImportError, NotImplementedError) as err:
                info["integrated_skipped"] = f"{type(err).__name__}: {err}"
                self.note(f"stage 1: integrated initialization skipped ({info['integrated_skipped']})")
        if not seeds:
            model.set_parameters(theta0)
            th, lp = fit_amplitudes(model, self.obs, self.sps, self.priors, S["lift_maxiter"])
            seeds, lnps = [th], [lp]
            self.note("stage 1: one seed, the configured state with fitted amplitudes")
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
    def frames(self):
        """Discovery records after burn-in: features ``(n_t, lanes, F)`` and
        the kept states with their summaries, V and lanes."""
        S, D = self.S, self.ST["discovery"]
        dres = _load(self.path(D["file"]))
        burn = int(S["disc_burn"])
        Sm = np.asarray(dres["summaries"], float)[:, 1:]
        V = np.asarray(dres["V"], float)[:, 1:]
        X = np.concatenate([Sm, V[..., None]], axis=2)[burn:]
        sw = np.asarray(dres.get("ladder_sweeps", []), int)
        keep = sw >= burn
        LS = np.asarray(dres["ladder_samples"], np.float32)[keep][:, 1:]
        kept = {"theta": LS, "S": Sm[sw[keep]], "V": V[sw[keep]],
                "lane": np.broadcast_to(np.arange(LS.shape[1]), LS.shape[:2])}
        return X, kept

    def discover(self):
        S, D = self.S, self.ST["discovery"]
        X, _ = self.frames()
        slot_of_lane = D["lane_slot"]
        kin, labels = [], []
        for s in D["slots"]:
            cols = np.flatnonzero(slot_of_lane == s)
            ks = kinetic_sets([X[:, c] for c in cols], lag=S["msm_lag"], tica_lag=S["tica_lag"],
                              n_micro=S["n_micro"], gap_min=S["gap_min"],
                              min_component_share=S["min_component_share"], seed=S["seed"])
            kin.append({k: ks[k] for k in ("n_sets", "gap", "split_by", "weak", "shares")}
                       | {"timescales": np.asarray(ks["timescales"])[:6]})
            labels.append(np.stack(ks["labels"], axis=1))
            self.note(f"stage 3: beta {self.ST['discovery']['rung_betas'][len(kin) - 1]:.4g}: "
                      f"{ks['n_sets']} kinetic set(s) (gap {ks['gap']:.1f}, split by "
                      f"{ks['split_by']}), weak candidates {ks['weak']}")
        part = {"kinetic": kin, "leaf_labels_top": labels[-1]}
        top = kin[-1]
        if top["n_sets"] == 1:
            part.update(single=True, leaves=[0], regions={0: []}, root=0,
                        tree={"nodes": {0: {"children": (), "leaves": [0], "anchor_rung": None}},
                              "roots": [0]})
            self.note("stage 3: one kinetic set at beta = 1: one region, no weighting")
        else:
            cols_top = np.flatnonzero(slot_of_lane == D["slots"][-1])
            Xt, yt = X[:, cols_top].reshape(-1, X.shape[2]), labels[-1].reshape(-1)
            ok = yt >= 0
            clf = H.multiclass_qda_fit(Xt[ok], yt[ok])
            rung_labels = []
            for s in D["slots"]:
                cols = np.flatnonzero(slot_of_lane == s)
                Xs = X[:, cols]
                rung_labels.append(H.multiclass_qda_predict(clf, Xs.reshape(-1, X.shape[2]))
                                   .reshape(Xs.shape[:2]))
            tree = H.build_tree(list(range(top["n_sets"])), rung_labels, D["rung_betas"],
                                n_cross=S["n_cross"], dwell=S["dwell"])
            part.update(single=False, tree=tree, rung_label_counts=[
                np.bincount(r.ravel(), minlength=top["n_sets"]).tolist() for r in rung_labels])
            if len(tree["roots"]) > 1:
                part.update(incomplete=f"{len(tree['roots'])} groups of beta = 1 sets never "
                                       f"communicate at any discovery rung")
                self.note(f"stage 3: INCOMPLETE: {part['incomplete']}")
        self.ST["partition"] = part
        self.ST["stage"] = "freeze"
        self.save()

    def freeze(self):
        S, D, P = self.S, self.ST["discovery"], self.ST["partition"]
        if P["single"] or P.get("incomplete"):
            self.ST["stage"] = "combine" if P["single"] else "done"
            self.save()
            return
        X, _ = self.frames()
        cols_top = np.flatnonzero(D["lane_slot"] == D["slots"][-1])
        Xt = X[:, cols_top].reshape(-1, X.shape[2])
        yt = P["leaf_labels_top"].reshape(-1)
        lane = np.broadcast_to(np.arange(len(cols_top)), P["leaf_labels_top"].shape).reshape(-1)
        nodes = {k: dict(v) for k, v in P["tree"]["nodes"].items()}
        root = P["tree"]["roots"][0]
        regions, splits, collapsed, leaves = {}, {}, {}, []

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
            if kind is None:
                collapsed[n] = acc
                nodes[n]["children"] = ()
                leaves.append(n)
                self.note(f"stage 3: split of node {n} not frozen (held-out accuracy {acc}): "
                          "one coarse leaf")
                return
            splits[n] = {"kind": kind, "model": m, "accuracy": acc,
                         "anchor_slot": int(D["slots"][nodes[n]["anchor_rung"]]),
                         "constraint": region_constraint(m, kind, 1)}
            visit(ch[0], cons + [region_constraint(m, kind, -1)])
            visit(ch[1], cons + [splits[n]["constraint"]])

        visit(root, [])
        P.update(nodes=nodes, root=root, regions=regions, splits=splits, collapsed=collapsed,
                 leaves=leaves)
        if len(leaves) == 1:
            P["single"] = True
            self.note("stage 3: no split froze: one region, no weighting")
            self.ST["stage"] = "combine"
        else:
            self.note(f"stage 3: {len(leaves)} frozen leaves, {len(splits)} splits")
            self.ST["stage"] = "estimate"
        self.save()

    # ---- stage 4 ------------------------------------------------------------
    def parent_of(self, n):
        for p, v in self.ST["partition"]["nodes"].items():
            if n in v["children"]:
                return p
        return None

    def leaves_under(self, n):
        ch = self.ST["partition"]["nodes"][n]["children"]
        return [n] if not ch else self.leaves_under(ch[0]) + self.leaves_under(ch[1])

    def ladder_frames(self):
        """The exploration ladder's production records: summaries and V of every
        slot per recorded sweep (rows), and its beta = 1 samples with their rows."""
        ex = _load(self.path("explore.pkl"))
        Sm = np.asarray(ex["summaries"], float)
        rows = np.asarray(ex["summary_sweeps"], int)
        V = np.asarray(ex["V"], float)[rows]
        ss = np.asarray(ex["sample_sweeps"], int)
        ok = np.isin(ss, rows)
        return {"S": Sm, "V": V, "rows": rows, "betas": np.asarray(ex["betas"], float),
                "samples": np.asarray(ex["samples"], np.float32)[ok],
                "sample_rows": np.searchsorted(rows, ss[ok])}

    def ladder_anchor(self, n, slot, E):
        """Child log-odds of split ``n`` from the exploration ladder at its anchor
        slot: the slot's in-parent states over time (labels by the frozen split).
        Gate: >= ladder_min_frames states, >= n_cross committed crossings each way
        along the slot's sequence, halves agreement |d| + 2 se < anchor_tol."""
        S, P = self.S, self.ST["partition"]
        c0 = P["regions"][P["nodes"][n]["children"][0]][-1]
        Sa, Va = E["S"][:, slot], E["V"][:, slot]
        inp = _inside(P["regions"][n], Sa, Va)
        lab = _inside([c0], Sa[inp], Va[inp])
        t = np.flatnonzero(inp)
        info = {"frames": int(len(lab))}
        if len(lab) < S["ladder_min_frames"]:
            return False, dict(info, reason="too few in-parent states at the anchor slot"), None
        into, out = H.committed_crossings(lab.astype(int)[:, None], [0], [1], S["dwell"])
        half = t < np.median(t)
        if min(int(half.sum()), int((~half).sum())) < max(2, S["ladder_min_frames"] // 2):
            return False, dict(info, reason="too few states in a time half"), None
        lo = [H.log_odds(lab[h]) for h in (half, ~half)]
        bs = []
        for _ in range(100):
            r = [H.log_odds(lab[h][H.moving_blocks(int(h.sum()), S["block"], self.rng)])
                 for h in (half, ~half)]
            bs.append(r[0] - r[1])
        d, se = lo[0] - lo[1], float(np.nanstd(bs))
        ok = bool(np.isfinite(d) and np.isfinite(se) and abs(d) + 2 * se < S["anchor_tol"]
                  and min(into, out) >= S["n_cross"])
        info.update(d=float(d), se=se, into_child=into, out_of_child=out, log_odds=H.log_odds(lab))
        return ok, info, {"kind": "series", "lab": lab, "t": t}

    def ladder_segment(self, c, s0, s1, E):
        """Restricted ladder sum of node ``c`` from the exploration ladder's
        in-region states at every slot s0..s1. Gate: >= ladder_min_frames per
        slot (>= half of it in each time half), halves agreement |d| + 2 se <
        ladder_tol."""
        S, P = self.S, self.ST["partition"]
        reg = P["regions"][c]
        Vk, tk = [], []
        for k in range(s0, s1 + 1):
            ins = _inside(reg, E["S"][:, k], E["V"][:, k])
            Vk.append(E["V"][ins, k])
            tk.append(np.flatnonzero(ins))
        betas = E["betas"][s0:s1 + 1]
        counts = [len(v) for v in Vk]
        info = {"min_frames": int(min(counts)), "slots": (int(s0), int(s1))}
        t_mid = np.median(np.arange(len(E["rows"])))
        halves = [[v[t < t_mid] for v, t in zip(Vk, tk)], [v[t >= t_mid] for v, t in zip(Vk, tk)]]
        if min(counts) < S["ladder_min_frames"] or min(len(v) for h in halves for v in h) < \
                S["ladder_min_frames"] // 2:
            return False, dict(info, reason="coverage: too few in-region states at some slot"), None
        sums = [H.ladder_sum_ragged(h, betas) for h in halves]
        n_rows = len(E["rows"])
        bs = []
        for _ in range(30):
            cnt = np.bincount(H.moving_blocks(n_rows, S["block"], self.rng), minlength=n_rows)
            r = []
            for lo_, hi_ in ((0, t_mid), (t_mid, np.inf)):
                Vh = [np.repeat(v[(t >= lo_) & (t < hi_)], cnt[t[(t >= lo_) & (t < hi_)]])
                      for v, t in zip(Vk, tk)]
                r.append(H.ladder_sum_ragged(Vh, betas) if all(len(x) for x in Vh) else np.nan)
            bs.append(r[0] - r[1])
        d, se = sums[0] - sums[1], float(np.nanstd(bs))
        ok = bool(abs(d) + 2 * se < S["ladder_tol"])
        info.update(d=float(d), se=se, halves=sums)
        return ok, info, {"kind": "ragged", "V": Vk, "t": tk, "betas": betas}

    def evaluate_ladder_parts(self):
        """Every anchor and segment from the exploration ladder where its gates
        pass; the others are listed for restricted runs."""
        P = self.ST["partition"]
        E = self.ladder_frames()
        N = len(E["betas"])
        ev = {}
        for n, sp in P["splits"].items():
            ok, info, data = self.ladder_anchor(n, sp["anchor_slot"], E)
            ev[("anchor", n)] = {"ok": ok, "info": info, "data": data}
        for c in P["regions"]:
            p = self.parent_of(c)
            if p is None:
                continue
            s0 = P["splits"][p]["anchor_slot"]
            s1 = P["splits"][c]["anchor_slot"] if c in P["splits"] else N - 1
            if s1 <= s0:
                ev[("segment", c)] = {"ok": True, "empty": True, "info": {}, "data": None}
                continue
            ok, info, data = self.ladder_segment(c, s0, s1, E)
            ev[("segment", c)] = {"ok": ok, "info": info, "data": data, "slots": (s0, s1)}
        return ev

    def setup_parts(self):
        """Parts of stage 4: from the exploration ladder where it is good enough
        (extended once by explore_extend sweeps if some part is short), restricted
        runs elsewhere."""
        S, P = self.S, self.ST["partition"]
        if S["ladder_reuse"]:
            ev = self.evaluate_ladder_parts()
            short = [k for k, v in ev.items() if not v["ok"]]
            if short and int(S["explore_extend"]) > 0 and not self.ST.get("explore_extended"):
                self.note(f"stage 4: {len(short)} part(s) short on the exploration ladder "
                          f"({short}); extending it by {S['explore_extend']} sweeps")
                ex = _load(self.path("explore.pkl"))
                target = self.ST.setdefault("explore_target", _n_rec(ex) + int(S["explore_extend"]))
                need = target - _n_rec(ex)
                if need > 0:
                    ex = self.ladder("explore.pkl", ex, need, trace_every=1,
                                     keep_ladder_every=S["keep_ladder_every"],
                                     keep_every=S["keep_every"])
                    if ex.get("stopped_early") or _n_rec(ex) < target:
                        self.save()
                        return False
                self.ST["explore_extended"] = True
                ev = self.evaluate_ladder_parts()
        else:
            ev = {}
        exp = _load(self.path("explore.pkl"))
        N = len(exp["betas"])
        _, kept = self.frames()
        th = kept["theta"].reshape(-1, kept["theta"].shape[-1])
        Sk = kept["S"].reshape(-1, kept["S"].shape[-1])
        Vk = kept["V"].reshape(-1)
        lane = kept["lane"].reshape(-1)
        parts = {}
        for n, sp in P["splits"].items():
            e = ev.get(("anchor", n))
            if e is not None and e["ok"]:
                parts[("anchor", n)] = {"phase": "done", "source": "ladder", "data": e["data"],
                                        "gate": e["info"]}
                continue
            c0, c1 = P["nodes"][n]["children"]
            pools = [np.flatnonzero(_inside(P["regions"][c], Sk, Vk)) for c in (c0, c1)]
            if min(len(q) for q in pools) == 0:
                parts[("anchor", n)] = {"phase": "done", "unresolved": "no start states in a child"}
                continue
            n_l = int(S["n_anchor_lanes"])
            grp = np.repeat([0, 1], [n_l // 2, n_l - n_l // 2])
            rows = np.stack([th[self.rng.choice(pools[g])] for g in grp])
            start = fixed_temperature_start(exp, np.full(n_l, sp["anchor_slot"]), rows,
                                            phase="production")
            f = f"anchor_{n}.pkl"
            _save(self.path(f), start)
            # an anchor at beta = 1 also supplies its children's cold samples when
            # their restricted segments are empty
            parts[("anchor", n)] = {"phase": "settle", "source": "runs", "files": [f], "group": grp,
                                    "region": P["regions"][n], "settle_end": None,
                                    "top": sp["anchor_slot"] == N - 1,
                                    "ladder_gate": (e or {}).get("info")}
        for c in P["regions"]:
            p = self.parent_of(c)
            if p is None:
                continue
            s0 = P["splits"][p]["anchor_slot"]
            s1 = P["splits"][c]["anchor_slot"] if c in P["splits"] else N - 1
            if s1 <= s0:
                parts[("segment", c)] = {"phase": "done", "empty": True, "source": "empty"}
                continue
            e = ev.get(("segment", c))
            if e is not None and e["ok"]:
                parts[("segment", c)] = {"phase": "done", "source": "ladder", "data": e["data"],
                                         "gate": e["info"], "leaf": c in P["leaves"]}
                continue
            pool = np.flatnonzero(_inside(P["regions"][c], Sk, Vk))
            if len(pool) == 0:
                parts[("segment", c)] = {"phase": "done", "unresolved": "no start states inside"}
                continue
            groups = [pool[lane[pool] % 2 == g] for g in (0, 1)]
            if min(len(g) for g in groups) == 0:
                perm = self.rng.permutation(pool)
                groups = [perm[::2], perm[1::2]] if len(pool) > 1 else [pool, pool]
            slots = np.arange(s0, s1 + 1)
            files = []
            for g, q in zip("AB", groups):
                rows = np.stack([th[q[k % len(q)]] for k in self.rng.permutation(len(slots))])
                start = fixed_temperature_start(exp, slots, rows, phase="production")
                f = f"segment_{c}_{g}.pkl"
                _save(self.path(f), start)
                files.append(f)
            parts[("segment", c)] = {"phase": "settle", "source": "runs", "files": files,
                                     "region": P["regions"][c], "leaf": c in P["leaves"],
                                     "settle_end": None, "ladder_gate": (e or {}).get("info")}
        self.ST["parts"] = parts
        n_lad = sum(p.get("source") == "ladder" for p in parts.values())
        n_run = sum(p.get("source") == "runs" for p in parts.values())
        self.note(f"stage 4: {n_lad} part(s) from the exploration ladder, {n_run} restricted run(s)")
        self.save()
        return True

    def anchor_labels(self, n, res, sw):
        """True where an anchor lane of node ``n`` is in its first child."""
        P = self.ST["partition"]
        c0 = P["regions"][P["nodes"][n]["children"][0]][-1]
        Sm = np.asarray(res["summaries"], float)[sw][:, 1:]
        V = np.asarray(res["V"], float)[sw][:, 1:]
        return _inside([c0], Sm.reshape(-1, Sm.shape[-1]), V.reshape(-1)).reshape(V.shape)

    def gate(self, key, part, results, sw):
        S = self.S
        if key[0] == "anchor":
            lab = self.anchor_labels(key[1], results[0], sw)
            return H.anchor_gate(lab, part["group"], tol=S["anchor_tol"], n_cross=S["n_cross"],
                                 dwell=S["dwell"], rng=self.rng)
        Vs = [np.asarray(r["V"], float)[sw][:, 1:] for r in results]
        betas = np.asarray(results[0]["betas"], float)[1:]
        return H.ladder_gate(Vs[0], Vs[1], betas, [int(r.get("tours", 0)) for r in results],
                             tol=S["ladder_tol"], min_tours=S["min_tours"], blk=S["block"],
                             rng=self.rng)

    def needed(self, key):
        """A part is needed while some kept (not negligible) leaf lies under it."""
        dom = self.ST.get("dominance")
        if not dom:
            return True
        return any(l not in dom["dropped"] for l in self.leaves_under(key[1]))

    def dominance_check(self):
        """One planned check once every part has a settled estimate over the whole
        anchor-to-beta = 1 path: leaves whose combined weight upper bound stays
        below dominance_tol are negligible; parts only they need stop."""
        S = self.S
        data = self.collect("settle")
        if data is None:
            self.ST["dominance"] = {"dropped": [], "w_up": {}, "skipped": "estimates incomplete"}
            return
        lz = self.log_z_from(data)
        if lz is None:
            self.ST["dominance"] = {"dropped": [], "w_up": {}, "skipped": "estimates incomplete"}
            return
        boots = [b for b in (self.log_z_from(data, rng=np.random.default_rng(int(S["seed"]) + 50 + i))
                             for i in range(int(S["dominance_boot"]))) if b is not None]
        dom = H.dominance(lz, boots, tol=S["dominance_tol"], z=S["dominance_z"])
        dom["log_z_settle"] = lz
        self.ST["dominance"] = dom
        if dom["dropped"]:
            for key, part in self.ST["parts"].items():
                if part["phase"] != "done" and not self.needed(key):
                    part["phase"], part["skipped"] = "done", "negligible"
            self.note(f"stage 4: negligible at beta = 1: leaves {dom['dropped']} (combined weight "
                      f"<= {dom['omitted_upper']:.2g}); their refinement stops")
        else:
            self.note("stage 4: dominance check: no leaf negligible within "
                      f"{S['dominance_tol']:g}")

    def estimate(self):
        S = self.S
        if "parts" not in self.ST:
            if self.setup_parts() is False:
                return False
        parts = self.ST["parts"]
        while not all(p["phase"] == "done" for p in parts.values()):
            if self.out_of_time():
                return False
            if ("dominance" not in self.ST and S["dominance_tol"] > 0
                    and all(p["phase"] in ("prod", "done") for p in parts.values())):
                if any(p.get("unresolved") for p in parts.values()):
                    self.ST["dominance"] = {"dropped": [], "w_up": {},
                                            "skipped": "unresolved parts: no dominance check"}
                else:
                    self.dominance_check()
                self.save()
                continue
            for key, part in parts.items():
                if part["phase"] == "done":
                    continue
                results = [_load(self.path(f)) for f in part["files"]]
                n = min(_n_rec(r) for r in results)
                prod = part["phase"] == "prod"
                if prod and "dominance" not in self.ST and S["dominance_tol"] > 0:
                    continue            # settled: wait for the dominance check
                more = (min(S["chunk"], part["settle_end"] + S["n_prod"] - n) if prod
                        else S["chunk"])
                kw = dict(exchange=key[0] == "segment", region=({"constraints": part["region"]}
                                                                if part["region"] else None),
                          trace_every=1, independence=False,
                          keep_ladder_every=S["sample_every"] if (prod and part.get("top")) else None,
                          keep_every=S["sample_every"] if (prod and part.get("leaf")) else 10 ** 9)
                new = []
                for f, r in zip(part["files"], results):
                    if more > 0 and _n_rec(r) < n + more:
                        r = self.ladder(f, r, n + more - _n_rec(r), **kw)
                    new.append(r)
                    if self.out_of_time():
                        break
                if any(r.get("stopped_early") for r in new) or self.out_of_time():
                    self.save()
                    return False
                n = min(_n_rec(r) for r in new)
                if not prod and n >= S["min_settle"]:
                    g = self.gate(key, part, new, np.arange(n // 2, n))
                    self.ST["log"].append((key, n, g))
                    self.note(f"stage 4: {key[0]} {key[1]} at {n} sweeps: "
                              + ", ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}"
                                          for k, v in g.items()))
                    if g["ok"]:
                        part["phase"], part["settle_end"] = "prod", n
                    elif n >= S["max_settle"]:
                        part["phase"], part["unresolved"] = "done", f"gate not passed: {g}"
                elif prod and n >= part["settle_end"] + S["n_prod"]:
                    part["phase"] = "done"
                self.save()
        self.ST["stage"] = "combine"
        self.save()
        return True

    # ---- estimates ----------------------------------------------------------
    def collect(self, window):
        """Per part, the data of its estimate: ``"settle"`` (second half of a
        restricted run's settling) or ``"prod"`` (its production window).
        Parts from the ladder carry their data; skipped (negligible) parts give
        none. None if a needed part has no data (unresolved)."""
        S, P = self.S, self.ST["partition"]
        data = {}
        for key, part in self.ST["parts"].items():
            if part.get("empty") or part.get("skipped"):
                continue
            if part.get("unresolved"):
                if self.needed(key):
                    return None
                continue
            if part.get("source") == "ladder":
                data[key] = part["data"]
                continue
            rs = [_load(self.path(f)) for f in part["files"]]
            n = min(_n_rec(r) for r in rs)
            se_ = int(part["settle_end"])
            sw = (np.arange(se_ // 2, se_) if window == "settle"
                  else np.arange(se_, min(n, se_ + S["n_prod"])))
            if key[0] == "anchor":
                data[key] = {"kind": "lanes", "lab": self.anchor_labels(key[1], rs[0], sw)}
                if window == "prod" and part.get("top") and len(rs[0].get("ladder_samples", [])):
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
                if window == "prod":
                    d["samples"] = [np.asarray(r["samples"], np.float32)[
                        np.asarray(r["sample_sweeps"]) >= se_] for r in rs]
                data[key] = d
        return data

    def log_z_from(self, data, rng=None, which=None):
        """Leaf ln Z at beta = 1 (relative to the root at its anchor) from the
        collected data; ``rng``: one bootstrap replicate of the whole calculation
        (lanes at run anchors, moving blocks in run ladders, and ONE moving-block
        resample of the exploration ladder's time shared by every part taken from
        it); ``which``: 0 / 1 = run ladders A / B only (repetitions)."""
        S, P, parts = self.S, self.ST["partition"], self.ST["parts"]
        counts = None
        if rng is not None:
            n_t = max([len(d["lab"]) and int(d["t"].max()) + 1 for d in data.values()
                       if isinstance(d, dict) and d.get("kind") == "series"]
                      + [int(max(t.max() for t in d["t"] if len(t))) + 1 for d in data.values()
                         if isinstance(d, dict) and d.get("kind") == "ragged"] + [1])
            counts = np.bincount(H.moving_blocks(n_t, S["block"], rng), minlength=n_t)
        alp, seg = {}, {}
        for n in P["splits"]:
            d = data.get(("anchor", n))
            if d is None:
                if self.needed(("anchor", n)) and not parts.get(("anchor", n), {}).get("skipped"):
                    return None
                continue
            lab = d["lab"]
            if rng is not None:
                lab = (lab[:, rng.integers(0, lab.shape[1], lab.shape[1])] if d["kind"] == "lanes"
                       else np.repeat(lab, counts[d["t"]]))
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
        """Cold samples of a kept leaf: its restricted ladder's production
        window; from the exploration ladder's beta = 1 stream (classified into
        the leaf) when its segment came from the ladder, or when its segment is
        empty and its parent's anchor came from the ladder; else the beta = 1
        anchor lanes' states classified into it."""
        P, parts = self.ST["partition"], self.ST["parts"]
        part = parts.get(("segment", leaf), {})
        d = data.get(("segment", leaf))
        if part.get("source") == "runs" and d is not None:
            return np.concatenate(d["samples"])
        from_ladder = part.get("source") == "ladder" or (
            part.get("empty") and parts.get(("anchor", self.parent_of(leaf)), {}).get("source") == "ladder")
        if from_ladder:
            r = E["sample_rows"]
            top = len(E["betas"]) - 1
            ins = _inside(P["regions"][leaf], E["S"][r, top], E["V"][r, top])
            return E["samples"][ins]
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
            smp = np.asarray(exp["samples"], np.float32)
            result.update(complete=True, leaves=[0], weights={0: 1.0},
                          weight_quantiles={0: [1.0, 1.0, 1.0]}, log_z={0: 0.0},
                          samples=smp, sample_leaf=np.zeros(len(smp), int),
                          sample_weight=np.full(len(smp), 1.0 / max(len(smp), 1)))
        else:
            result.update(self.weights())
        man = sampler_manifest(exp, model=model)
        man["partition"] = {"single": P["single"], "leaves": result.get("leaves"),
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
                                  "splits", "collapsed", "leaves", "incomplete") if k in P}

    def weights(self):
        S, P, parts = self.S, self.ST["partition"], self.ST["parts"]
        dom = self.ST.get("dominance") or {"dropped": []}
        unresolved = {f"{k[0]} {k[1]}": p["unresolved"] for k, p in parts.items()
                      if p.get("unresolved") and self.needed(k)}
        data = self.collect("prod")
        lz = None if (data is None or unresolved) else self.log_z_from(data)
        if lz is None:
            out = H.combine_weights({}, [], {}, unresolved=list(unresolved) or ["missing parts"])
            out["unresolved_reasons"] = unresolved
            return out
        boots = [b for b in (self.log_z_from(data, rng=np.random.default_rng(int(S["seed"]) + 100 + i))
                             for i in range(int(S["n_boot"]))) if b is not None]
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
                   omitted_upper=float(dom.get("omitted_upper", 0.0)),
                   dominance=dom,
                   sources={f"{k[0]} {k[1]}": p.get("source") for k, p in parts.items()})
        return out

    # ---- driver -------------------------------------------------------------
    def run(self, stop_after=None):
        model = self.model
        if self.ST["stage"] != "init":
            model.set_parameters(self.ST["init"]["theta_ref"])
        steps = {"init": self.initialize, "explore": self.explore, "discover": self.discover,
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
            return {"status": "done", "complete": False,
                    "reason": self.ST.get("partition", {}).get("incomplete"),
                    "partition": self.partition_summary()}
        self.save()
        self.note(f"stopped in stage '{self.ST['stage']}' (time budget); call again to continue")
        return {"status": "stopped", "stage": self.ST["stage"], "state_file": self.state_path}


def run_scene_pipeline(observations, model, sps, spatial_priors=None, workdir="pipeline",
                       settings=None, ladder_kwargs=None, time_budget=None, stop_after=None,
                       init_draws=None, verbose=1):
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
        Passed to every :func:`~spased.fitting.production.run_production_ladder`
        call (e.g. ``batch_size``, ``warmup_rounds``).
    time_budget : float, optional
        Seconds for this call; the pipeline stops resumably when it runs out.
    init_draws : (n, ndim_one_zone) array, optional
        Equal-weight draws of the one-zone model from an earlier nested fit
        (columns in the one-zone model's theta order: the scene's free
        parameters in declaration order), used instead of running dynesty.
        Only read by stage 1.
    stop_after : {"init", "explore", "discover", "freeze", "estimate"}, optional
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
        frozen regions), ``unresolved`` / ``unresolved_reasons`` and the
        ``manifest``. An unresolved leaf or a disconnected group gives
        ``complete=False`` and no normalized weights.
    """
    pipe = _Pipeline(observations, model, sps, spatial_priors, workdir, settings, ladder_kwargs,
                     time_budget, verbose, init_draws=init_draws)
    return pipe.run(stop_after=stop_after)
