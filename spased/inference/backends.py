"""
backends.py -- the interface between the fitting workflow and a sampler.

The workflow (:func:`spased.fitting.warmup`, :func:`spased.fitting.fit`) knows nothing about a particular sampler:
it asks a :class:`SamplerBackend` to build its target, to adapt (warmup, ending with everything frozen), to sample
(production, extendable), and to hand back its states as a :class:`~spased.inference.samples.SampleSet` plus its
own diagnostics. A sampler joins the workflow by implementing this interface and registering itself
(:func:`register_backend`); its settings are the ``sampler.<name>`` section of the inference configuration.

Backends: ``"nrpt"`` (:class:`NRPTBackend`, :mod:`spased.inference.nrpt`).
"""

import dataclasses
import os

import numpy as np

from .samples import SampleSet

__all__ = ["SamplerBackend", "NRPTBackend", "get_backend", "register_backend", "BACKENDS"]


class SamplerBackend:
    """What a sampler provides to the workflow. A run lives in its own directory ``run_dir`` (checkpoint and
    records); everything below reads or writes there.

    Required methods
    ----------------
    settings(section, execution, seed) -> settings
        The sampler's settings from its configuration section (identity: numerical method), the execution
        settings (memory, cadence) and the seed.
    identity(settings) -> dict
        The settings that define the run (fingerprinted); execution settings and the production length excluded.
    target(model, observations, reference_theta, quantities, section, verbose) -> Target
    warmup(target, settings, start, run_dir, time_budget, verbose) -> dict
        Adapt until everything is frozen: ``{"status": "frozen" | "stopped ...", "state": ...}``. Resumable.
    sample(target, settings, start, run_dir, time_budget, verbose) -> dict
        Production with the frozen settings until ``settings``' length: ``{"status": "done" | "stopped ...",
        "state": ...}``. Resumable; a larger length extends a finished run.
    with_length(settings, n, at_least) -> settings / length(settings) -> int
        The production length (``n`` None: the sampler's default; never below ``at_least``, the sweeps done).
    mark_frozen(run_dir) / archive_production(run_dir, dest)
        Keep the run's state at the freeze; move the production done since to ``dest`` and return the run to its
        freeze (production restarts from there).
    state(run_dir) -> state or None
        The run's state with its records (for reports), without the target.
    warmup_summary(state) -> dict
    sample_set(state, label) -> SampleSet
    diagnostics(state) -> dict
        The sampler's own production diagnostics (for the report's appendix).
    """

    name = None
    reversible = False

    def settings(self, section, execution, seed):
        raise NotImplementedError

    def identity(self, settings):
        raise NotImplementedError

    def target(self, model, observations, reference_theta, quantities, section, verbose=1):
        raise NotImplementedError

    def warmup(self, target, settings, start, run_dir, time_budget=None, verbose=1):
        raise NotImplementedError

    def sample(self, target, settings, start, run_dir, time_budget=None, verbose=1):
        raise NotImplementedError

    def with_length(self, settings, n, at_least=0):
        raise NotImplementedError

    def length(self, settings):
        raise NotImplementedError

    def production_cost(self, settings, N):
        """Production's cost in sweeps of the last warmup round (``N`` temperatures), for the projection; None: unknown."""
        return self.length(settings)

    def mark_frozen(self, run_dir):
        raise NotImplementedError

    def archive_production(self, run_dir, dest):
        raise NotImplementedError

    def state(self, run_dir):
        raise NotImplementedError

    def warmup_summary(self, state):
        raise NotImplementedError

    def sample_set(self, state, label=""):
        raise NotImplementedError

    def diagnostics(self, state):
        raise NotImplementedError


class NRPTBackend(SamplerBackend):
    """Non-reversible parallel tempering with the physical kernel (:mod:`spased.inference.nrpt`): the ladder adapts and
    explores, then chains at beta = 1 sample (``production: chains``), or the ladder itself does (``ladder``)."""

    name = "nrpt"
    reversible = False
    CHECKPOINT = "nrpt.pkl"
    CHAINS = "chains.pkl"
    EXECUTION = ("resident", "checkpoint_every", "keep_every", "snapshot_every", "record_warmup")
    TARGET_KEYS = ("tempered_continuity",)

    def _path(self, run_dir):
        return os.path.join(run_dir, self.CHECKPOINT)

    def _chains(self, run_dir):
        return os.path.join(run_dir, self.CHAINS)

    def settings(self, section, execution, seed):
        from .nrpt import RunSettings
        fields = {f.name for f in dataclasses.fields(RunSettings)}
        method = {k: v for k, v in section.items() if k not in self.TARGET_KEYS}
        # a configuration saved before a setting existed: what its run did
        for name, before in (("min_round_sweeps", 2), ("coordinates", "physical"), ("production", "ladder")):
            method.setdefault(name, before)
        unknown = sorted(set(method) - fields)
        if unknown:
            raise KeyError(f"sampler.nrpt: unknown settings {unknown}")
        bad = sorted(set(method) & set(self.EXECUTION + ("seed",)))
        if bad:
            raise KeyError(f"sampler.nrpt: {bad} are execution settings or the seed (ExecutionConfig / "
                           "InferenceConfig.seed), not method settings")
        ex = {k: getattr(execution, k) for k in self.EXECUTION if getattr(execution, k, None) is not None}
        return RunSettings(**method, **ex, seed=int(seed))

    def identity(self, settings):
        return settings.identity()

    def target(self, model, observations, reference_theta, quantities, section, verbose=1):
        from .target import scene_target
        return scene_target(model, observations, reference_theta,
                            tempered_continuity=section.get("tempered_continuity") or (),
                            quantities=quantities, verbose=verbose)

    def warmup(self, target, settings, start, run_dir, time_budget=None, verbose=1):
        from .nrpt import run_nrpt
        os.makedirs(run_dir, exist_ok=True)
        st = run_nrpt(target, settings.ladder(), init_theta=start, checkpoint_path=self._path(run_dir),
                      time_budget=time_budget, verbose=verbose, stop_at_freeze=True)
        status = "frozen" if st["phase"] == "production" else st["status"]
        return {"status": status, "state": st}

    def sample(self, target, settings, start, run_dir, time_budget=None, verbose=1):
        import time
        from .nrpt import run_nrpt, run_chains, chain_starts, start_sweeps
        t0 = time.time()
        chains = settings.production == "chains"
        st = run_nrpt(target, settings.ladder(), init_theta=start, checkpoint_path=self._path(run_dir),
                      time_budget=time_budget, verbose=verbose,
                      starts_at=start_sweeps(settings.explore_sweeps, settings.chains) if chains else None)
        if not chains:
            return {"status": st["status"], "state": st, "seconds": st["seconds"]}
        if st["status"] != "done":
            return {"status": f"{st['status']} while exploring, sweep {st['sweep']} of {settings.explore_sweeps}", "state": st,
                    "seconds": st["seconds"]}
        fx = run_chains(target, st, chain_starts(st), settings.production_sweeps, checkpoint_path=self._chains(run_dir),
                        time_budget=None if time_budget is None else time_budget - (time.time() - t0),
                        keep_every=settings.keep_every, checkpoint_every=settings.checkpoint_every, verbose=verbose)
        return {"status": fx["status"], "state": dict(st, chains=fx), "seconds": st["seconds"] + fx["seconds"]}

    def production_cost(self, settings, N):
        if settings.production == "ladder" or N < 2:
            return settings.production_sweeps
        calls = lambda n: -(-n // int(settings.batch_size))              # kernel calls per sweep
        return settings.explore_sweeps + settings.production_sweeps * calls(settings.chains) / calls(N - 1)

    def with_length(self, settings, n, at_least=0):
        default = dataclasses.replace(settings, n_production=None).production_sweeps
        if n is None:
            n = max(default, int(at_least))
        elif int(n) < int(at_least):
            raise ValueError(f"n_production {n} is below the {at_least} production sweeps already done (read the "
                             "first ones from the records instead)")
        return dataclasses.replace(settings, n_production=int(n))

    def length(self, settings):
        return int(settings.production_sweeps)

    FROZEN = "frozen.pkl"

    def mark_frozen(self, run_dir):
        """Keep the checkpoint at the freeze (production sweep 0) as ``frozen.pkl``; an existing one is kept, and
        a checkpoint already past the freeze is never recorded as it."""
        import pickle
        import shutil
        dest = os.path.join(run_dir, self.FROZEN)
        if os.path.exists(dest):
            return
        with open(self._path(run_dir), "rb") as f:
            st = pickle.load(f)
        if st.get("phase") == "production" and int(st.get("sweep", -1)) == 0:
            shutil.copy2(self._path(run_dir), dest)

    def archive_production(self, run_dir, dest):
        """Copy the checkpoint and records to ``dest``, then put the checkpoint back to the freeze (its record
        counts truncate the records to the freeze when production resumes)."""
        import shutil
        from .nrpt import records_path
        frozen = os.path.join(run_dir, self.FROZEN)
        if not os.path.exists(frozen):
            raise RuntimeError("this run has no saved freeze (frozen.pkl): rerun its warmup instead")
        os.makedirs(dest, exist_ok=True)
        cp, ch = self._path(run_dir), self._chains(run_dir)
        for p in (cp, records_path(cp)):
            if os.path.exists(p):
                shutil.copy2(p, os.path.join(dest, os.path.basename(p)))
        for p in (ch, records_path(ch)):
            if os.path.exists(p):
                shutil.move(p, os.path.join(dest, os.path.basename(p)))
        shutil.copy2(frozen, cp)

    def state(self, run_dir):
        from .nrpt import load_checkpoint, load_chains
        p, c = self._path(run_dir), self._chains(run_dir)
        if not os.path.exists(p):
            return None
        st = load_checkpoint(p)
        return dict(st, chains=load_chains(c)) if os.path.exists(c) else st

    def warmup_summary(self, st):
        """Rounds (N, Lambda, acceptance, cost), the freeze, and per round the beta = 1 traces of the named
        quantities and summaries (from the warmup records)."""
        rounds = []
        for r in st["rounds"]:
            rounds.append({"round": int(r["round"]), "N": int(r["N"]), "N_next": r.get("N_next"),
                           "Lambda": float(r["Lambda"]) if np.isfinite(r.get("Lambda", np.nan)) else None,
                           "pilot_only": bool(r.get("pilot_only")), "sweeps": r.get("sweeps"),
                           "minutes": float(r["seconds"]) / 60.0, "build_minutes": float(r.get("build_seconds", 0)) / 60,
                           "metric_fallbacks": int(r.get("metric_fallbacks", 0)),
                           "acceptance_median": float(np.nanmedian(np.asarray(r["local_acceptance"])[1:]))
                           if len(r["local_acceptance"]) > 1 else None,
                           "energy_divergence": (float(np.nanmean(np.asarray(r["energy_div"])[1:]))
                                                 if r.get("energy_div") is not None else None),
                           "cap_rejection": (float(np.nanmean(np.asarray(r["cap"])[1:]))
                                             if r.get("cap") is not None else None)})
        names_q = list(st.get("quantity_names") or [])
        names_s = list(st.get("summary_names") or [])
        traces = {}
        for w in st.get("warm", []):
            for key, names in (("Q", names_q), ("S", names_s)):
                X = w.get(key)
                if X is None or len(X) == 0:
                    continue
                X = np.asarray(X)
                for i, nm in enumerate(names):
                    traces.setdefault(nm, []).append(X[:, -1, i])
            if w.get("V") is not None and len(w["V"]):
                traces.setdefault("V", []).append(np.asarray(w["V"])[:, -1])
        full = [r for r in st["rounds"] if r.get("rejection") is not None]
        last = ({"round": int(full[-1]["round"]), "betas": np.asarray(full[-1]["betas"]),
                 "rejection": np.asarray(full[-1]["rejection"]),
                 "local_acceptance": np.asarray(full[-1]["local_acceptance"])} if full else {})
        return {"rounds": rounds, "frozen": st.get("phase") == "production", "last_round": last,
                "N": int(len(st["betas"])), "betas": np.asarray(st["betas"]),
                "Lambda": rounds[-2]["Lambda"] if len(rounds) > 1 else None,
                "hours": float(st["seconds"]) / 3600.0, "frozen_at": st.get("frozen_at"),
                "n_hot_initial": st.get("n_hot_initial"),
                "warmup_traces": {k: np.concatenate(v) for k, v in traces.items()},
                "warmup_round_lengths": [len(np.asarray(w.get("V", []))) for w in st.get("warm", [])],
                "quantity_names": names_q, "summary_names": names_s,
                "settings": dict(st["settings"]), "version": st.get("version")}

    def sample_set(self, st, label=""):
        if st.get("chains") is not None or st.get("starts_at") is not None:
            return self._chain_samples(st, label)             # an exploration alone is not yet a posterior sample
        P = st.get("prod")
        if not P or P.get("V") is None or len(P["V"]) == 0:
            return None
        V = np.asarray(P["V"])
        T = len(V)
        traces = {"V": V[:, -1].astype(np.float64)}
        qn, sn = list(st.get("quantity_names") or []), list(st.get("summary_names") or [])
        if P.get("Q") is not None and len(P["Q"]):
            Q = np.asarray(P["Q"])
            traces.update({nm: Q[:, -1, i].astype(np.float64) for i, nm in enumerate(qn)})
        else:
            qn = []
        S = np.asarray(P["S"])
        if not sn:
            sn = [f"summary {i}" for i in range(S.shape[2])]
        traces.update({nm: S[:, -1, i].astype(np.float64) for i, nm in enumerate(sn)})
        prov = {"sampler": "nrpt", "version": st.get("version"), "storage": st.get("storage", "development driver"),
                "settings": dict(st["settings"]), "target_parts": st.get("target_parts"),
                "init_theta_sha256": st.get("init_theta_sha256"), "status": st.get("status"),
                "production_sweeps": T, "N": int(len(st["betas"])), "hours": float(st["seconds"]) / 3600.0}
        return SampleSet(theta=np.asarray(P["cold"]), sweep=np.asarray(P["cold_sweep"]), traces=traces,
                         trace_sweep=np.arange(T), quantity_names=qn, summary_names=sn, kind="posterior",
                         label=label or f"NRPT beta = 1: {len(P['cold'])} kept states of {T} production sweeps",
                         provenance=prov, reversible=False)

    def _chain_samples(self, st, label):
        """The chains at beta = 1 (explore, then sample), one after the other."""
        fx = st.get("chains")
        if fx is None or not len(fx["rec"].get("V", ())):
            return None
        R, (T, C) = fx["rec"], np.shape(fx["rec"]["V"])
        flat = lambda x: np.asarray(x).T.reshape(-1).astype(np.float64)              # (T, C) -> chain after chain
        qn, sn = list(st.get("quantity_names") or []) if "Q" in R else [], list(st.get("summary_names") or [])
        traces = {"V": flat(R["V"])}
        traces.update({nm: flat(R["Q"][:, :, i]) for i, nm in enumerate(qn)})
        traces.update({nm: flat(R["S"][:, :, i]) for i, nm in enumerate(sn)})
        kept = np.asarray(fx["kept"])
        K = len(kept)
        prov = {"sampler": "nrpt", "version": st.get("version"), "storage": fx["storage"], "settings": dict(st["settings"]),
                "production": "chains at beta = 1 from the ladder's cold states, its frozen kernel, no swaps",
                "target_parts": st.get("target_parts"), "init_theta_sha256": st.get("init_theta_sha256"),
                "status": fx["status"], "production_sweeps": T, "n_chains": C, "exploration_sweeps": int(st["sweep"]),
                "N": int(len(st["betas"])), "hours": float(st["seconds"] + fx["seconds"]) / 3600.0}
        return SampleSet(theta=np.swapaxes(kept, 0, 1).reshape(K * C, -1), sweep=np.tile(fx["kept_sweep"], C),
                         chain=np.repeat(np.arange(C), K), traces=traces, trace_sweep=np.tile(np.arange(T), C),
                         trace_chain=np.repeat(np.arange(C), T), quantity_names=qn, summary_names=sn, kind="posterior",
                         label=label or f"{C} chains at beta = 1: {K * C} kept states of {T} sweeps each", provenance=prov,
                         reversible=True)

    def diagnostics(self, st):
        """Production diagnostics (small: scalars and per-rung arrays; the ladder's are those of the exploration when chains
        follow, which have their own under ``chains``): round trips, Lambda, pair rejection,
        local acceptance, energy divergences, cap rejections, the lineage origin of every rung at the end."""
        from .nrpt import nrpt_report
        rep = nrpt_report(st, verbose=False)
        keep = ("production_sweeps", "total_hours", "production_hours", "round_trips", "Lambda", "rejection",
                "local_acceptance", "acc_prob", "energy_div", "cap", "max_collisions_per_drift", "warmup_hours")
        out = {k: rep[k] for k in keep if k in rep}
        P = st.get("prod") or {}
        if P.get("origin") is not None and len(P["origin"]):
            out["origin_final"] = np.asarray(P["origin"][-1])
        out["temperatures"] = int(len(st["betas"]))
        fx = st.get("chains")
        if fx is not None and len(fx["rec"].get("V", ())):
            acc = np.mean(fx["rec"]["accp"], axis=0)
            out["chains"] = {"n_chains": int(fx["n_chains"]), "sweeps": int(fx["sweep"]), "hours": float(fx["seconds"]) / 3600.0,
                             "acceptance": float(acc.mean()), "acceptance_lowest": float(acc.min()),
                             "energy_div": float(np.mean(fx["rec"]["ediv"])), "cap": float(np.mean(fx["rec"]["cap"]))}
        return out


BACKENDS = {"nrpt": NRPTBackend()}


def register_backend(backend):
    """Make ``backend`` (a :class:`SamplerBackend`) available to the workflow as ``backend.name``."""
    if not isinstance(backend, SamplerBackend) or not backend.name:
        raise TypeError("register_backend: a SamplerBackend with a name")
    BACKENDS[backend.name] = backend
    return backend


def get_backend(name):
    try:
        return BACKENDS[name]
    except KeyError:
        raise ValueError(f"unknown sampler {name!r}; available: {sorted(BACKENDS)}") from None
