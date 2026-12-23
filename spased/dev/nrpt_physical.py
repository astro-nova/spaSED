"""
nrpt_physical.py -- non-reversible parallel tempering with the shared physical kernel (development).

Design and decisions: ``todo/nrpt_shared_kernel.md`` (D1-D5 by the user 2026-11-19, reviewed). Its own driver: not the
production replica exchange (``spased.dev.regional.jax_pt``) and none of its tuned settings or ladders; nothing from the SMC
runs. Shared low-level pieces only: the target (``smc_mutation.scene_target`` / ``make_target``), the physical kernel
(``physical_kernel.make_affine_kernel`` with per-chain metric and beta), the scalable metric
(``scalable_metric.build_structured_metric``), Buchholz et al.'s pilot rule (``smc_mutation.pretune_update`` and the
pilot step limit) and NRPT's ladder helpers (``jax_pt._first_ladder``, ``_respace_ladder``, ``_nearest_slots``: Syed et
al.'s algorithm).

- **Rung 0 (beta = 0):** a fresh exact draw of q every sweep (an exact transition for pi_0 = q).
- **Rungs k >= 1:** transitions of the reflective HMC in physical coordinates with the rung's metric slot (D1: one M1
  per rung; or, with ``metric_bands``, one per band of adjacent rungs built at its middle rung) and randomized (eps, L)
  from the rung's own distribution (D2). Slots are resident on the device (or copied from the host per batch); each
  sweep's batches are the rungs sorted by L (exact: every rung keeps its own key, eps, L and metric). ``fill`` (default
  since 2026-11-25a, user): a rung makes floor(L_cap / L) transitions per sweep, L_cap its batch's largest L, using
  the lockstep steps it would otherwise idle through (the count depends on the L draws only: exact); otherwise one.
- **Swaps:** deterministic even-odd (DEO; even pairs on even sweeps), acceptance min(1, exp((b_{k+1} - b_k)(V_k -
  V_{k+1}))); the pair rejection is estimated by 1 - mean acceptance probability.
- **Warmup:** rounds r = 1..n_rounds of 2^r sweeps (Syed et al.'s doubling). First half: pilot transitions (eps ~
  U(0, eps_max), L ~ U{1..L_max}, per rung; round 1 the published epsilon_initial / L_max_initial); second half:
  tuned transitions from the rung's categorical distribution (Buchholz et al.'s scores; ``step_limit``: "none" (default
  since 2026-11-25a) or the earlier "pilot_divergence" rescaling). At the end of every round but the last, from its tuned half: Lambda = sum of pair rejections, N =
  ceil(2 Lambda) + 1 (D3, Syed et al. via the Pigeons.jl docs), the ladder respaced to equal rejection, each rung's
  metric rebuilt from the states its source rung held (kept when they give no positive-definite collective
  covariance), states and tuning carried to the new rungs by nearest beta.
- **Production:** starts right after the LAST round's pilot half (review 2026-11-23), with that round's ladder,
  metric slots and the step distributions just calibrated under them, frozen together (the old tuned half adapted
  nothing more). The chain continues across the boundary (no relabelling; DEO parity keeps alternating);
  ``n_production`` counts sweeps from the freeze. Per sweep: V, swap acceptance, local acceptance and acceptance probability,
  squared jump, eps x L, numerical rejections, collisions, replica indices (round trips), every rung's summaries; the
  cold state every ``keep_every`` sweeps. Time per phase is recorded by component (kernel, reference draw, swaps,
  records, tuning, checkpoints) with kernel calls and padded slots per sweep.
- **Stop / resume:** a wall budget per call, checked before every sweep; checkpoints at round ends, every
  ``checkpoint_every`` production sweeps and on stop. Random streams are counter-based (seed, round, sweep, purpose),
  so a resumed run continues exactly. Metrics are rebuilt from their sources on resume (not pickled: ~0.3 GB each).
  ``n_production`` may change on resume, a finished run included (more sweeps continue the frozen chain exactly).
"""

import dataclasses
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
from .jax_smc2 import SMCStop

__all__ = ["NRPTSettings", "run_nrpt", "load_checkpoint", "nrpt_report", "round_trips", "tau_batch_means",
           "tau_profile", "tau_resolved",
           "ladder_split", "lineage_sides", "run_fixed_beta", "origin_profile", "VERSION"]

VERSION = "2026-12-20c"     # 20c: retry validation counts numerical failures of the final trajectory (first-stage
                            # failures without a retry + retries that diverged or hit the collision cap; user
                            # 2026-12-20, mock v2 replay); 20b: second review (validation as exact rate bounds against validation_max_runaway,
                            # finite positive held-out movement, retry outcome counts, clock before production,
                            # retry movement in esj, filled-kernel event counts); 20a: review fixes (validation
                            # stream, calibration status, unified freeze, retry validation, dtype-consistent capping, paired objective, production_fill); 18a:
                            # step_ceiling ("capped" / "retry", todo/stiffness_remedy_design.md; default "none" =
                            # the 25a chain); 25a: lockstep filling (fill) and step_limit "none" by default (user
                            # 2026-11-25); 24a: the prior box's precision in the collective moments; 23c: origins,
                            # warmup records, snapshots

_TIME_KEYS = ("ref", "kernel", "swap", "record", "tune", "ckpt")


def _time_bucket():
    """Per-phase cost record: seconds by component, sweeps, kernel calls, padded slots, summed lockstep."""
    return {**{k: 0.0 for k in _TIME_KEYS}, "n": 0, "calls": 0, "padded": 0, "lockstep": 0.0, "steps": 0}


def tau_batch_means(x):
    """Autocorrelation time of one chain ``x`` (P,) by non-overlapping batch means, in the convention of
    ``smc_mutation.tau_geyer_ims`` (tau = v_inf / (2 Var); an uncorrelated chain has 1/2). Batch size
    b = floor(sqrt(P)) (Flegal & Jones 2010, the n^(1/2) rule); valid for nonreversible kernels (no reversibility
    assumption, unlike Geyer's initial sequences). NaN when undefined (fewer than 2 batches, constant chain)."""
    x = np.asarray(x, np.float64).reshape(-1)
    P = len(x)
    b = int(np.floor(np.sqrt(P)))
    a = P // b if b >= 1 else 0
    v = float(np.var(x, ddof=1)) if P > 1 else np.nan
    if a < 2 or not np.isfinite(v) or v <= 0:
        return np.nan
    m = x[:a * b].reshape(a, b).mean(axis=1)
    return float(b * np.var(m, ddof=1) / (2.0 * v))

def tau_resolved(taus, batches):
    """Whether a batch-length profile (``taus`` at doubling lengths, ``batches`` per chain at each) has stopped
    growing: the largest-length estimate is within its own relative sampling noise sqrt(2 / (m - 1)) (m its batches)
    of the estimate at a quarter of its length, i.e. no growth beyond noise over a fourfold increase. The comparison
    over one doubling alone is too permissive with few batches (82% at m = 4: it passed X2's 56.7 -> 85.5 after a
    steady rise from 5.8; review 2026-12-17); estimates at short lengths are biased low, so they are not used.
    False with fewer than three finite estimates. A profile judged resolved does not by itself certify convergence."""
    t = [float(v) for v in taus]
    if len(t) < 3 or not all(np.isfinite(t[-3:])):
        return False
    return bool(t[-1] <= t[-3] * (1.0 + np.sqrt(2.0 / (int(batches[-1]) - 1))))


def tau_profile(x, min_batches=4):
    """The autocorrelation time by batch means at doubling batch lengths b = 2, 4, ... while every chain keeps at least
    ``min_batches`` batches (the readiness design's feasibility guard), for one chain ``x`` (P,) or several (C, P)
    (tau_b = b var(batch means) / (2 var), averaged over chains; the driver's convention). A long correlation time
    shows as tau_b still rising at the largest b (review 2026-12-17: the sqrt(P) bandwidth of the single estimators
    caps them near sqrt(P) / 2). ``resolved``: :func:`tau_resolved`. A rising profile is evidence of unresolved
    sampling (``tau_max`` then understates tau and the ESS from it overstates the precision; not a guaranteed bound).
    Returns ``{"lengths", "batches", "tau", "tau_max", "resolved"}``."""
    X = np.atleast_2d(np.asarray(x, np.float64))
    P = X.shape[1]
    v = np.var(X, axis=1, ddof=1)
    lengths, batches, taus = [], [], []
    b = 2
    while P // b >= int(min_batches):
        m_ = P // b
        bm = X[:, P - m_ * b:].reshape(X.shape[0], m_, b).mean(axis=2)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = b * np.var(bm, axis=1, ddof=1) / (2.0 * v)
        lengths.append(b)
        batches.append(m_)
        taus.append(float(np.nanmean(np.where(v > 0, t, np.nan))))
        b *= 2
    ok = [t for t in taus if np.isfinite(t)]
    return {"lengths": lengths, "batches": batches, "tau": taus, "tau_max": max(ok) if ok else np.nan,
            "resolved": tau_resolved(taus, batches)}


_R_REF, _R_INIT, _R_PILOT, _R_TUNED, _R_SWAP, _R_PROD, _R_FIXED, _R_NULL = range(8)
_R_REBUILT_PILOT = 8          # rebuild_rung_kernel's pilot (2026-12-10)
_R_RECAL = 9                  # readiness recalibration pilots (2026-12-17)
_R_CALIB = 10                 # step-ceiling calibration (2026-12-18a)
_R_RETRY = 11                 # (reserved; the retry stage reuses the first stage's keys, the uniform by fold_in)
_R_VALIDATION = 12            # the step-ceiling validation window: its own streams, disjoint from production
_R_METRIC = 14                # which of a slot's metrics each rung uses in a sweep (n_metrics > 1, 2026-12-23)
_R_HELDOUT = 13               # the held-out fallback evaluation at the end of the validation window


@dataclasses.dataclass
class NRPTSettings:
    """Settings and their sources (todo/nrpt_shared_kernel.md).

    ``n_rounds`` 10 and ``n_chains_initial`` 10: the Pigeons.jl defaults (to be confirmed by the user); the ladder size
    adapts from the second round (D3). ``n_production``: frozen sweeps from the freeze after the last round's pilot
    half (None: 2^n_rounds; warmup is then rounds 1..n_rounds-1 in full plus the last round's pilot half; with
    ``step_rule="dual_averaging"`` the last round runs in full, its second half being the step calibration). It may
    change when a run resumes, a finished run included: call ``run_nrpt`` again on the checkpoint with a larger
    ``n_production`` to sample production further (logged in ``st["length_changes"]``; not below the sweeps done).
    ``n_reference``: exact prior draws for the first ladder (its hot rungs and their first metrics; initial schedule
    only). ``max_collisions``: the per-drift cap (D4; 7 proposed, about one gradient of reflections on
    TNG). ``kind`` / ``patch``: the scalable metric (M1; patch 2 the finest, larger only for memory). The pilot rule's
    defaults are Buchholz et al.'s (``smc_mutation.SMCSettings``). ``batch_size``: rungs per kernel call (memory /
    speed). ``resident``: every metric slot stacked on the device once per round and each sweep's batches formed by
    sorting the rungs by L (less lockstep waste); False: metrics stay on the host and are copied per batch.
    ``metric_bands``: None = one metric per rung (D1); an int K = K metrics, each shared by a band of adjacent rungs
    (equal-size groups; the rungs are equally spaced in swap rejection, so each band covers the same part of Lambda)
    and built at the band's middle rung from that rung's own states (user, 2026-11-20: an option against memory;
    each rung keeps its own eps / L). ``rungs_per_band``: the same with the band size fixed instead of the number
    of bands (K = ceil((N - 1) / rungs_per_band) as N adapts; user 2026-11-20: "every 3 rungs share a metric"). At
    most one of the two. Memory / build-time settings, not statistical ones.

    Recording (2026-11-23, after the TNG front; storage only, sampling unchanged): every state carries its lineage
    origin (0 = a copy of ``init_theta``, 1 = an initial reweighted reference draw, 2 = a rung-0 exact draw made
    during the run) and the global sweep of that founding event, through kernel steps, swaps and respacing.
    ``record_warmup``: per-sweep V, replica indices, summaries and origins in every warmup round (``st["warm"]``).
    ``snapshot_every``: all rungs' states every that many production sweeps (``st["snaps"]``; None: only at round
    ends, the freeze and the end; ~N x ndim x 4 bytes each). ``keep_every`` and ``snapshot_every`` are storage only
    and may change when a run resumes (user 2026-11-25; every other setting must match): the cold states' production
    sweeps are in ``st["prod"]["cold_sweep"]``, each change in ``st["recording_changes"]``.

    ``step_rule`` (stage-2 experiment, review 2026-11-23): "buchholz" (default, D2: the tuned half draws (eps, L) from
    the pilot's categorical distribution) or "dual_averaging": the pilot half as before; the tuned half keeps the
    pilot distribution's L (drawn from it, so L's distribution is the pilot-learned one, unchanged) and sets eps per rung
    by Hoffman & Gelman's (2014, Sec. 3.2) dual averaging of the Metropolis acceptance probability toward
    ``target_accept`` (the user's 0.90 / 0.85 for the comparison; no default), started at the pilot distribution's
    mean selected step (mu = log(10 eps0)); ``da_gamma`` 0.05, ``da_t0`` 10, ``da_kappa`` 0.75 are the published
    values (also Stan's). At the end of the last round eps is frozen at the averaged iterate, with L's distribution,
    the ladder and the metrics of that round (no rebuild), and production starts.

    ``step_limit`` (2026-11-25a, user): "none" (default): the pilot's selected (eps, L) are used as selected; a
    transition whose energy diverges is rejected like any other (exact), so a rare state stiffer than its rung's metric
    costs only its own rejections. "pilot_divergence" (the rule before 2026-11-25a): every selected step above the
    largest pilot step below the smallest diverging one is shrunk to it with eps L kept, i.e. L multiplied without bound
    (AGN host run 2: L up to 25,177 on the front rungs, 104 s per sweep). ``fill`` (2026-11-25a, user; default True):
    lockstep filling, floor(L_cap / L) transitions per rung and sweep (``physical_kernel.make_affine_kernel(fill=)``);
    per-sweep records then summarize them (``acc``: the accepted fraction; ``accp`` / ``j2``: means; ``ntr``: the
    number); the pilot rule scores each rung's (eps, L) by those means.

    ``readiness`` (2026-12-17; design todo/nrpt_readiness.md): the warmup readiness check at the last pilot
    (Buchholz only), two tests reported with their p-value and sigma (:func:`spased.dev.readiness.check`): a trend in
    the collective coordinates at the cold rung (Spearman on batch means) and the metric's centre against the states
    at its build rung (Mahalanobis in the metric's covariance, chi-square). Beyond ``readiness_warn_sigma`` the run warns, beyond
    ``readiness_sigma`` it acts (2 and 3: the user's levels, 2026-12-17). "off" (default): as before. "diagnostic": the tests (and the earlier seven scores) recorded in
    ``st["readiness"]`` and warnings printed; the same chain as "off". "active": a drift or an off-centre metric
    rebuilds the cold slot from the window's late half (drift) or whole window (centre only) at its build beta, the
    ladder kept, and a fresh pilot of the same length recalibrates every rung and is the next window (repeated within
    ``readiness_extra_sweeps``); otherwise freeze. Invalid (immobile coordinates, rank deficiency) or still failing
    with the budget spent: ``status`` "warmup unresolved", no production; resume with a larger
    ``readiness_extra_sweeps`` to continue, or ``readiness_accept=True`` to freeze anyway with the warnings kept in
    ``st["readiness_warning"]``. The budget and ``readiness_accept`` may change on resume.

    ``step_ceiling`` (2026-12-18a, revised 20a and 20b after review; todo/stiffness_remedy_design.md;
    :mod:`spased.dev.step_calibration`): "none" (default) is the 25a chain. Otherwise, during the last pilot every
    ``calibration_every``-th sweep's entering states are kept per rung (in the checkpoint), and every exit from the final
    pilot (the ordinary freeze or a resumed accepted readiness check) calibrates once: per rung a status and, when
    resolved, a ceiling eps_cap strictly below 2 / sqrt(max lambda) (Lanczos, ``calibration_lanczos`` iterations,
    every calibration state's eigenpair within ``calibration_resid_tol``), chosen among ``calibration_candidates``
    halvings by the paired movement objective (design § 3.2). An unresolved rung stops the run before production when
    ``calibration_on_fail`` is "stop"; "warn" continues for diagnosis (no ceiling at that rung; recorded in
    ``st["calibration_warning"]``; not eligible for adoption). "capped": the frozen distribution's larger steps become
    the capped pairs (``step_calibration.cap_pair``, the kernel dtype). "retry": the distribution is kept and a
    rejected transition with eps > eps_cap is retried once at the capped pair by delayed rejection
    (:func:`spased.dev.physical_kernel.make_retry_kernel`), production without filling. A validation window of
    ``validation_sweeps`` sweeps (default: the last pilot's length; its own random streams) follows the freeze; its
    reserved states give the held-out fallback evaluation (20b, :func:`_close_validation`: one-sided exact bounds at
    ``validation_sigma``, the readiness level reused as a draft, on the held-out runaway rate and, for "retry", on the
    final transitions' runaways, against ``validation_max_runaway``, the user's tolerable rate -- unset, every verdict
    is "unresolved"; finite positive held-out movement and a resolved calibration are required; Fisher's test against
    the calibration counts is a diagnostic only); its draws are discarded and production continues from its end. ``calibration_on_fail``: "stop" (status "calibration
    unresolved") or "warn". ``production_fill`` (20a; may change on resume): production's filling policy (None: as
    ``fill``, off for "retry"), for the filling control branched from one frozen state.

    ``coordinates`` (2026-12-22): "physical" (default, the chain unchanged) or "declared": the parameters whose component
    declares ``Parameter(coordinate="log")`` move in their logarithm inside the HMC kernel and its metric, with the exact
    Jacobian, so priors and posterior are the same. States, swaps, V and every record stay physical; the metric's stored
    moments are those of the sampled variables.

    ``n_metrics`` (2026-12-23, default 1: the chain unchanged): metrics per slot. Each rung uses one of its slot's metrics per sweep, drawn
    at random without looking at the state (a mixture of exact kernels). From round 2 on they are the covariances of k-means groups of the
    states the slot's rungs held in the last tuned half; a group too small for one uses the slot's ordinary metric. The step distribution is
    tuned over all of them together. For posteriors whose tight direction turns or narrows from place to place (todo/history.md, 2026-12-23).
    ``min_round_sweeps`` (2026-12-22, user): warmup round r has max(2^r, this) sweeps. Each round resizes and respaces
    the ladder from its second half's swap rates, and with rounds of 2 and 4 sweeps those rested on one or two swaps per
    pair: most one-zone runs collapsed to 3-6 temperatures and one never got its link to the prior back. 32 (the user's
    choice) gives 8 swaps per pair; it adds ~100 sweeps. 2: the rounds as before (what older checkpoints resume with)."""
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
    readiness: str = "off"
    readiness_sigma: float = 3.0
    readiness_warn_sigma: float = 2.0
    readiness_accept: bool = False
    readiness_extra_sweeps: Optional[int] = None
    step_ceiling: str = "none"
    calibration_every: int = 16
    calibration_candidates: int = 6
    calibration_lanczos: int = 40
    calibration_resid_tol: float = 1e-2
    validation_sweeps: Optional[int] = None
    validation_sigma: float = 3.0
    calibration_on_fail: str = "stop"
    production_fill: Optional[bool] = None
    validation_max_runaway: Optional[float] = None
    coordinates: str = "physical"
    min_round_sweeps: int = 32
    n_metrics: int = 1

    def __post_init__(self):
        if int(self.min_round_sweeps) < 2:
            raise ValueError("min_round_sweeps >= 2")
        if int(self.n_metrics) < 1:
            raise ValueError("n_metrics >= 1")
        if int(self.n_metrics) > 1 and (self.step_ceiling != "none" or self.readiness != "off"):
            raise ValueError("n_metrics > 1 runs with step_ceiling='none' and readiness='off' only: both rebuild or calibrate one "
                             "metric per slot")
        if self.coordinates not in ("physical", "declared"):
            raise ValueError("coordinates: 'physical' or 'declared'")
        if self.coordinates == "declared" and (self.step_ceiling != "none" or self.readiness != "off"):
            raise ValueError("coordinates='declared' runs with step_ceiling='none' and readiness='off' only (one change "
                             "at a time; the calibration and readiness code works in physical coordinates)")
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
        if self.readiness not in READINESS_MODES:
            raise ValueError(f"readiness: one of {READINESS_MODES}")
        if self.readiness != "off" and self.step_rule == "dual_averaging":
            raise ValueError("readiness: Buchholz runs only (dual averaging needs its own fixed-step validation window, "
                             "todo/nrpt_readiness.md; not implemented)")
        if not (float(self.readiness_sigma) > 0 and float(self.readiness_warn_sigma) > 0):
            raise ValueError("readiness_sigma / readiness_warn_sigma: positive numbers of sigma")
        if self.readiness_extra_sweeps is not None and int(self.readiness_extra_sweeps) < 0:
            raise ValueError("readiness_extra_sweeps: None or >= 0")
        if self.step_ceiling not in ("none", "capped", "retry"):
            raise ValueError("step_ceiling: 'none', 'capped' or 'retry'")
        if self.step_ceiling != "none":
            if self.step_rule != "buchholz":
                raise ValueError("step_ceiling: Buchholz runs only (the ceiling caps its frozen distributions)")
            if int(self.calibration_every) < 1 or int(self.calibration_candidates) < 1 or int(self.calibration_lanczos) < 2:
                raise ValueError("calibration_every >= 1, calibration_candidates >= 1, calibration_lanczos >= 2")
            if self.calibration_on_fail not in ("stop", "warn"):
                raise ValueError("calibration_on_fail: 'stop' or 'warn'")
            if self.validation_sweeps is not None and int(self.validation_sweeps) < 1:
                raise ValueError("validation_sweeps: None (the last pilot's length) or >= 1")
        if self.step_ceiling == "retry" and self.production_fill:
            raise ValueError("step_ceiling 'retry' runs production without filling (production_fill None or False)")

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


def _pilot_settings():
    from .smc_mutation import SMCSettings
    return SMCSettings(coordinates="physical_reflective", metric="affine_scalable", step_limit="pilot_divergence")


def _da_init(dist, s):
    """Dual-averaging state per rung (Hoffman & Gelman 2014, Algorithm 5), started at each rung's pilot distribution's
    mean selected step eps0: mu = log(10 eps0), H_bar = 0, log eps = log eps0, log eps_bar = 0, m = 0."""
    N = len(dist)
    eps0 = np.array([np.nan if d_ is None else float(d_["p"] @ d_["eps"]) for d_ in dist])
    ok = np.isfinite(eps0) & (eps0 > 0)
    le = np.where(ok, np.log(np.where(ok, eps0, 1.0)), np.nan)
    return {"mu": le + np.log(10.0), "Hbar": np.zeros(N), "logeps": le, "logeps_bar": np.zeros(N), "m": 0,
            "eps0": eps0}


def _da_update(da, accp, s):
    """One dual-averaging step for every rung from this sweep's acceptance probabilities ``accp`` (N,)."""
    da["m"] += 1
    m = da["m"]
    a = np.clip(np.nan_to_num(np.asarray(accp, np.float64), nan=0.0), 0.0, 1.0)
    eta = 1.0 / (m + float(s.da_t0))
    da["Hbar"] = (1.0 - eta) * da["Hbar"] + eta * (float(s.target_accept) - a)
    da["logeps"] = da["mu"] - np.sqrt(m) / float(s.da_gamma) * da["Hbar"]
    w = m ** (-float(s.da_kappa))
    da["logeps_bar"] = w * da["logeps"] + (1.0 - w) * da["logeps_bar"]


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


# Storage-only settings (user 2026-11-25): a resume may change them; sampling and random streams do not depend on them.
RECORDING_SETTINGS = ("keep_every", "snapshot_every")
# The production length (user 2026-12-10): a resume may change it, a finished run included. Production is frozen and
# its random streams depend only on (seed, sweep), so a run extended from P to P' sweeps is the run of P' sweeps.
LENGTH_SETTINGS = ("n_production", "readiness_extra_sweeps", "readiness_accept", "calibration_on_fail",
                   "production_fill")
READINESS_MODES = ("off", "diagnostic", "active")


def _with_defaults(d):
    """Stored settings completed with the defaults of fields added later (a checkpoint written before a setting
    existed resumes with that setting's default)."""
    return {**NRPTSettings().to_dict(), "min_round_sweeps": 2, **d}


def _without_recording(d):
    return {k: v for k, v in d.items() if k not in RECORDING_SETTINGS + LENGTH_SETTINGS}


def _adopt_production_length(st, s, verbose):
    """Resume with this call's ``n_production``. Refused below the production sweeps already done; a finished run asked
    for more reopens and continues. Each change is logged in ``st["length_changes"]`` (production sweep or None
    before production, old and new lengths)."""
    old_s = NRPTSettings(**{k: v for k, v in st["settings"].items()
                            if k in {f.name for f in dataclasses.fields(NRPTSettings)}})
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
        print(f"[nrpt] production length {old} -> {new} sweeps"
              + (f" ({int(st['sweep'])} done)" if prod else ""))


def _adopt_readiness_budget(st, s, verbose):
    """Resume with this call's readiness budget and acceptance (they may change, like n_production; logged)."""
    for key in ("readiness_extra_sweeps", "readiness_accept", "calibration_on_fail", "production_fill"):
        old, new = st["settings"].get(key), getattr(s, key)
        if old != new:
            st.setdefault("length_changes", []).append({"setting": key, "old": old, "new": new})
            st["settings"][key] = new
            if verbose:
                print(f"[nrpt] {key}: {old} -> {new}")


def _adopt_recording_settings(st, s):
    """Resume with this call's storage settings. Each change is logged in ``st["recording_changes"]`` (production
    sweep, old, new); the cold states' production sweeps go to ``prod["cold_sweep"]`` (back-filled for checkpoints
    written before the record existed: every ``keep_every`` sweeps from 0 under the stored setting)."""
    new = s.to_dict()
    P = st.get("prod")
    if P is not None and "cold_sweep" not in P:
        P["cold_sweep"] = [i * int(st["settings"]["keep_every"]) for i in range(len(P["cold"]))]
    for k in RECORDING_SETTINGS:
        if st["settings"].get(k) != new[k]:
            st.setdefault("recording_changes", []).append(
                {"setting": k, "old": st["settings"].get(k), "new": new[k],
                 "production_sweep": int(st["sweep"]) if P is not None else None})
            st["settings"][k] = new[k]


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


def _group_moments(a, whole, K, rng):
    """``K`` metric sources for one slot (``n_metrics``, 2026-12-23) from the collective coordinates ``a`` (n, k) of the states its rungs
    held: k-means in ``a`` whitened, one covariance per group. The centre is the slot's (``whole`` = (c, C_a)), shifted by the group's
    collective mean by the caller. Returns ``[(mean shift (k,), C_a) or None]``: None (use ``whole``) for a group without a numerically
    positive-definite covariance. Every kernel is exact whatever its metric; the groups only affect efficiency."""
    n, k = a.shape
    if n < 2 * K * (k + 1):
        return [None] * K
    sd = np.linalg.cholesky(np.cov(a.T) + 1e-10 * np.diag(np.var(a, axis=0) + 1e-300))
    U = np.linalg.solve(sd, (a - a.mean(axis=0)).T).T
    m = U[rng.choice(n, K, replace=False)]
    for _ in range(100):
        g = ((U[:, None] - m) ** 2).sum(axis=-1).argmin(axis=1)
        new = np.stack([U[g == j].mean(axis=0) if np.any(g == j) else m[j] for j in range(K)])
        if np.array_equal(new, m):
            break
        m = new
    out = []
    for j in range(K):
        x = np.unique(a[g == j], axis=0)
        if len(x) < 2 * (k + 1):
            out.append(None)
            continue
        C = np.cov(a[g == j].T)
        d_ = np.sqrt(np.diag(C))
        ok = np.all(d_ > 0) and np.linalg.eigvalsh(C / np.outer(d_, d_)).min() > 1e-8
        out.append((a[g == j].mean(axis=0) - whole[0], 0.5 * (C + C.T)) if ok else None)
    return out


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

    def replace_slot(self, j, beta, source):
        """Rebuild slot ``j`` at ``beta`` from ``source`` (the readiness rebuild, 2026-12-17); the other slots are
        untouched. Raises :class:`SMCStop` when the source gives no valid metric (the slot is then unchanged)."""
        from .scalable_metric import build_structured_metric
        t0 = time.perf_counter()
        (M, c, _), inf, mom = self._build(build_structured_metric, beta, source)
        M = {kk: np.asarray(v, np.float32) for kk, v in M.items()}
        c = np.asarray(c, np.float32)
        j = int(j)
        if self.resident:
            self.Mst = {kk: v.at[j].set(jnp.asarray(M[kk])) for kk, v in self.Mst.items()}
            self.cst = self.cst.at[j].set(jnp.asarray(c))
        else:
            self.per[j], self.cs[j] = M, c
        self.sources[j] = ("moments", mom)
        self.info[j] = inf
        dt = time.perf_counter() - t0
        self.build_seconds += dt
        return dt

    def _moments(self, X, w):
        """(c, C_a) of weighted physical states as the build computes them, in the sampled variables w (theta itself,
        or its logarithm where declared)."""
        st = self.space["metric_parts"]["structure"]
        X = pk._map_to_w(self.space, X)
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
            # at a single start: the collective covariance from the curvature along the uniform shifts plus the prior
            # box's precision, (U^T H0 U + diag(12 / width^2))^-1
            c0 = pk._map_to_w(self.space, np.asarray(X, np.float64)[None])[0]
            _, _, parts = build(self.space, None, None, float(beta), kind=s.kind, patch=int(s.patch),
                                moments=(c0, np.eye(self.k)), return_parts=True, map_batch=s.batch_size)
            Dc = np.asarray(parts["Dc"], np.float64)
            U = Dc.T / np.sum(Dc * Dc, axis=1)[None, :]
            HU = np.stack([np.asarray(parts["h0"](jnp.asarray(U[:, j], _float_dtype())), np.float64)
                           for j in range(self.k)], 1)
            Hc = U.T @ HU
            # the prior box bounds every collective coordinate (variance at most width^2 / 12, a uniform's): its
            # precision as the prior part, so a coordinate the data do not constrain at the start (a flat-prior
            # shared parameter, e.g. dust1 without young stars) gets the box's spread, not an infinite one
            # (2026-11-24, the first scene with free shared parameters; TopHat curvature is 0 inside the box)
            st_ = self.space["metric_parts"]["structure"]
            span = np.asarray(self.space["hi_w"], np.float64) - np.asarray(self.space["lo_w"], np.float64)
            width = np.concatenate([span[np.asarray(st_["shared_idx"], int)],
                                    np.median(span[np.asarray(st_["pix_idx"], int)], axis=0)])
            Hc = Hc + np.diag(np.where(np.isfinite(width), 12.0 / width ** 2, 0.0))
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


def _swap(theta, V, rep, betas, parity, rng, carry=()):
    """DEO swaps of the pairs (k, k+1), k = parity, parity + 2, ...; returns acceptance probabilities (N-1, NaN when
    not attempted) and applies accepted swaps in place (also to every array in ``carry``: per-state records that
    travel with the state, e.g. lineage origins)."""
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
    """The compiled kernel and V, cached on the target dict (scope = this target object; key = what they depend on),
    so repeated runs on one target (seeds, variants, fixed-beta chains) compile once."""
    from .scalable_metric import make_structured_ops
    st_ = space["metric_parts"]["structure"]
    cap = None if s.max_collisions is None else int(s.max_collisions)
    cache_ = target.setdefault("_nrpt_compiled", {})
    key_ = (float(s.divergence_threshold), cap, str(s.kind), int(s.patch), bool(s.fill))
    if s.coordinates != "physical":
        key_ = key_ + (s.coordinates,)
    if key_ not in cache_:
        cache_[key_] = (pk.make_affine_kernel(space, s.divergence_threshold, cap, per_chain_metric=True,
                                              per_chain_beta=True, ops_fn=make_structured_ops(st_, s.kind,
                                                                                              int(s.patch)),
                                              fill=bool(s.fill)),
                        jax.jit(jax.vmap(target["V_theta"])))
    return cache_[key_]


def _retry_compiled(target, s, space):
    """The delayed-rejection retry kernel (per-chain metric and beta), cached on the target like :func:`_compiled`."""
    from .scalable_metric import make_structured_ops
    st_ = space["metric_parts"]["structure"]
    cap = None if s.max_collisions is None else int(s.max_collisions)
    cache_ = target.setdefault("_nrpt_compiled", {})
    key_ = ("retry", float(s.divergence_threshold), cap, str(s.kind), int(s.patch))
    if key_ not in cache_:
        cache_[key_] = pk.make_retry_kernel(space, s.divergence_threshold, cap,
                                            ops_fn=make_structured_ops(st_, s.kind, int(s.patch)))
    return cache_[key_]


def _calib_compiled(target, s, space):
    """The calibration kernel: the ordinary kernel without filling, returning the proposal (2026-12-20a)."""
    from .scalable_metric import make_structured_ops
    st_ = space["metric_parts"]["structure"]
    cap = None if s.max_collisions is None else int(s.max_collisions)
    cache_ = target.setdefault("_nrpt_compiled", {})
    key_ = ("calib", float(s.divergence_threshold), cap, str(s.kind), int(s.patch))
    if key_ not in cache_:
        cache_[key_] = pk.make_affine_kernel(space, s.divergence_threshold, cap, per_chain_metric=True,
                                             per_chain_beta=True, ops_fn=make_structured_ops(st_, s.kind, int(s.patch)),
                                             fill=False, return_proposal=True)
    return cache_[key_]


def _retry_stage(rkern, st, out_all, eps, L, keys, theta, betas, metrics, dtype, B):
    """Single-retry delayed rejection for one sweep (todo/stiffness_remedy_design.md § 4): the rungs whose first
    transition (no filling) was rejected with eps > the rung's eps_cap (compared in the kernel dtype) retry once at
    the capped pair (:func:`spased.dev.step_calibration.cap_pair`) from the same phase point; accepted retries overwrite
    ``out_all`` 0 (theta), 1 (V) and 5 (accepted). ``theta``: the entering states. alpha_1 enters in logs from the first
    stage's energy error (output 2). Returns (per-rung record, {"actual": leapfrog steps of the retries and ghosts,
    "padded": steps of every lane of the retry calls, "calls"})."""
    from . import step_calibration as sc
    N = len(betas)
    ft = np.dtype(dtype).type
    cap_eps = np.asarray(st["ceiling"]["eps_cap"], float)
    Lmax = np.asarray(st["L_max_pilot"], int)
    acc1 = np.asarray(out_all[5], bool)
    elig = np.zeros(N, bool)
    L2 = np.ones(N, int)
    e2 = np.zeros(N)
    for k in range(1, N):
        if acc1[k] or not np.isfinite(cap_eps[k]):
            continue
        e_, l_, changed, _ = sc.cap_pair(eps[k], L[k], cap_eps[k], Lmax[k], ft)
        if changed:
            elig[k], e2[k], L2[k] = True, e_, l_
    rec = {"elig": elig.copy(), "take": np.zeros(N, bool), "adm": np.zeros(N, bool), "div": np.zeros(N, bool),
           "gadm": np.zeros(N, bool), "gdiv": np.zeros(N, bool), "la2": np.full(N, np.nan, np.float32),
           "lord": np.full(N, np.nan, np.float32), "la1y": np.full(N, np.nan, np.float32),
           "cap": np.zeros(N, bool), "gcap": np.zeros(N, bool), "L2": np.zeros(N, np.int32),
           "coll": np.zeros(N, np.int32), "gcoll": np.zeros(N, np.int32), "j2": np.full(N, np.nan, np.float32),
           "acc1": acc1.copy(), "num1": np.asarray(out_all[6], bool).copy()}
    cost = {"actual": 0, "padded": 0, "calls": 0}
    ks_all = np.where(elig)[0]
    if not len(ks_all):
        return rec, cost
    rec["L2"][ks_all] = L2[ks_all]
    dH = np.asarray(out_all[2], np.float64)
    log_a1 = np.where(np.isfinite(dH), np.minimum(0.0, -dH), -np.inf)
    order = ks_all[np.argsort(np.maximum(L[ks_all], L2[ks_all]), kind="stable")]
    for b0 in range(0, len(order), B):
        ks = order[b0:b0 + B]
        nb = len(ks)
        pad = np.concatenate([ks, np.repeat(ks[-1:], B - nb)])
        Lc = int(max(L[pad].max(), L2[pad].max()))
        Md, cd = metrics.get(st["slot_of"][pad])
        o = rkern(keys[pad], jnp.asarray(theta[pad], dtype), jnp.asarray(eps[pad], dtype),
                  jnp.asarray(L[pad], jnp.int32), jnp.asarray(e2[pad], dtype), jnp.asarray(L2[pad], jnp.int32),
                  jnp.int32(Lc), jnp.asarray(betas[pad], dtype), Md, cd, jnp.asarray(log_a1[pad], dtype))
        o = [np.asarray(x)[:nb] for x in o]
        cost["actual"] += int(np.sum(L2[ks] + L[ks]))
        cost["padded"] += 2 * B * Lc                              # retry + ghost loops run to L_cap on every lane
        cost["calls"] += 1
        take = o[2].astype(bool)
        out_all[0][ks[take]] = o[0][take]
        out_all[1][ks[take]] = o[1][take]
        out_all[5][ks[take]] = True
        for name, q in (("take", 2), ("adm", 5), ("div", 6), ("gadm", 7), ("gdiv", 8), ("cap", 12), ("gcap", 13)):
            rec[name][ks] = o[q].astype(bool)
        for name, q in (("la2", 3), ("lord", 4), ("la1y", 9), ("j2", 16)):
            rec[name][ks] = o[q].astype(np.float32)
        rec["coll"][ks] = o[14].astype(np.int32)
        rec["gcoll"][ks] = o[15].astype(np.int32)
    return rec, cost


def _calibrate_ceiling(st, s, target, space, metrics, verbose):
    """The per-rung step ceiling at the freeze (:mod:`spased.dev.step_calibration`); "capped" also caps the frozen
    step distributions (the uncapped ones kept in ``st["dist_uncapped"]``). Stored in ``st["ceiling"]``. Returns the
    unresolved rungs ({rung: reason})."""
    from . import step_calibration as sc
    from .scalable_metric import make_structured_ops
    t0 = time.perf_counter()
    X = np.stack(st["calib"]["X"])                                  # (n_c, N, d)
    N = len(st["betas"])
    ft = np.dtype(_float_dtype()).type
    st_ = space["metric_parts"]["structure"]
    ops_fn = make_structured_ops(st_, s.kind, int(s.patch))
    cache_ = target.setdefault("_nrpt_compiled", {})
    kl = ("calib_lanczos", int(s.calibration_lanczos), str(s.kind), int(s.patch))
    if kl not in cache_:
        cache_[kl] = (sc.lanczos_fn(space, ops_fn, int(s.calibration_lanczos)), sc.to_z_fn(space, ops_fn))
    lan, toz = cache_[kl]
    res = sc.calibrate(_calib_compiled(target, s, space), lan, toz, metrics.get, np.asarray(st["slot_of"]),
                       np.asarray(st["betas"]), X, st["dist"], np.asarray(st["L_max_pilot"], int), range(1, N),
                       lambda tag, n: _keys(s, (_R_CALIB,) + tuple(tag), n), _rng(s, _R_CALIB, 0),
                       int(s.batch_size), int(s.calibration_candidates), sc.collective_fn(st_), _float_dtype(),
                       float(s.calibration_resid_tol))
    st["dist_uncapped"] = [None if d_ is None else {k_: np.asarray(v).copy() for k_, v in d_.items()} for d_ in st["dist"]]
    caps = {}
    if s.step_ceiling == "capped":
        for k in range(1, N):
            if res["status"][k] == sc.STATUS_OK:
                st["dist"][k], caps[k] = sc.cap_distribution(st["dist"][k], res["eps_cap"][k],
                                                             int(st["L_max_pilot"][k]), ft)
    res["capped_mass"] = caps
    res["mode"] = s.step_ceiling
    res["n_states"] = int(X.shape[0])
    res["seconds"] = time.perf_counter() - t0
    st["ceiling"] = res
    st["calib"] = {"n": int(X.shape[0]), "round": st["calib"].get("round")}   # the states are not kept (size)
    bad = sc.unresolved_rungs(res, range(1, N))
    if verbose:
        ec = res["eps_cap"][1:]
        fin = np.isfinite(ec)
        print(f"[nrpt] step ceiling ({s.step_ceiling}): {res['n_states']} calibration states per rung, "
              f"{res['seconds']:.0f} s; resolved rungs {int(fin.sum())} of {N - 1}"
              + (f"; eps_cap {np.min(ec[fin]):.3g}-{np.max(ec[fin]):.3g}" if fin.any() else "")
              + (f"; UNRESOLVED {bad}" if bad else ""))
    return bad


def _freeze_with_ceiling(st, s, sweeps, target, space, metrics, verbose):
    """Every exit from the final pilot (the ordinary freeze and a resumed accepted readiness check) goes through
    here: with a step ceiling, calibrate once on the final pilot's states and metric, then freeze. Returns False when
    a required rung is unresolved and ``calibration_on_fail`` is "stop" (the caller stops before any production)."""
    ok = True
    if s.step_ceiling != "none":
        if st.get("ceiling") is None:
            bad = _calibrate_ceiling(st, s, target, space, metrics, verbose)
            if bad:
                st["calibration_unresolved"] = bad
                st.setdefault("calibration_warning", []).append(f"unresolved calibration at rungs {sorted(bad)}")
                ok = s.calibration_on_fail != "stop"
        st["validated"] = False
    _freeze_for_production(st, sweeps, verbose, s)
    return ok


def _held_out_fallback(st, s, target, space, metrics):
    """The capped fallback evaluated directly on the validation window's reserved states (design § 3.2 item 5):
    one ordinary transition per state at the capped pair of an original pair from the uncapped frozen distribution,
    fresh streams; per rung the runaway count, the paired movement objective (``step_calibration.paired_scores``),
    and, from each state's lambda_max in the rung's metric, the same numbers for typical and stiff states (stiff =
    own stability limit below eps_top), the unresolved eigenpairs and the states beyond the calibration's largest
    lambda."""
    from . import step_calibration as sc
    from .scalable_metric import make_structured_ops
    Xv = st.get("val_states") or []
    N = len(st["betas"])
    out = {"n": 0, "k_runaway": np.zeros(N, int), "alpha": np.full(N, np.nan), "objective": np.full(N, np.nan),
           "error": [None] * N, "classes": [None] * N, "lambda_unresolved": np.zeros(N, int),
           "beyond_coverage": np.zeros(N, int)}
    if not Xv:
        return out
    X = np.stack(Xv)                                                # (n_v, N, d)
    n_v = X.shape[0]
    out["n"] = int(n_v)
    ft = np.dtype(_float_dtype()).type
    dtype = _float_dtype()
    kern = _calib_compiled(target, s, space)
    st_ = space["metric_parts"]["structure"]
    coll = sc.collective_fn(st_)
    cache_ = target.setdefault("_nrpt_compiled", {})
    kl = ("calib_lanczos", int(s.calibration_lanczos), str(s.kind), int(s.patch))
    if kl not in cache_:
        ops_fn = make_structured_ops(st_, s.kind, int(s.patch))
        cache_[kl] = (sc.lanczos_fn(space, ops_fn, int(s.calibration_lanczos)), sc.to_z_fn(space, ops_fn))
    lan, toz = cache_[kl]
    rng = _rng(s, _R_HELDOUT, 0)
    ce = st["ceiling"]
    dists = st.get("dist_uncapped") or st["dist"]
    rungs = [k for k in range(1, N) if ce["status"][k] == sc.STATUS_OK]
    chains = [(k, i) for k in rungs for i in range(n_v)]
    if not chains:
        return out
    keys = _keys(s, (_R_HELDOUT,), len(chains))
    lkeys = _keys(s, (_R_HELDOUT, 1), len(chains))
    B = int(s.batch_size)
    rows = {k: [] for k in rungs}
    betas = np.asarray(st["betas"])
    for b0 in range(0, len(chains), B):
        ch = chains[b0:b0 + B]
        pad = ch + [ch[-1]] * (B - len(ch))
        kidx = np.minimum(np.arange(b0, b0 + B), len(chains) - 1)
        ks = np.array([c_[0] for c_ in pad])
        prs = []
        for k, i in pad:
            dk = dists[k]
            p = np.asarray(dk["p"], float)
            j = rng.choice(len(p), p=p / p.sum())
            prs.append(sc.cap_pair(float(dk["eps"][j]), int(dk["L"][j]), ce["eps_cap"][k], int(st["L_max_pilot"][k]), ft))
        eps = np.array([q[0] for q in prs])
        Ls = np.array([q[1] for q in prs], int)
        Md, cd = metrics.get(st["slot_of"][ks])
        th0 = np.stack([X[i, k] for k, i in pad])
        o = kern(keys[kidx], jnp.asarray(th0, dtype), jnp.asarray(eps, dtype), jnp.asarray(Ls, jnp.int32),
                 jnp.int32(int(Ls.max())), jnp.asarray(betas[ks], dtype), Md, cd, jnp.zeros(1, dtype))
        o = [np.asarray(x_) for x_ in o]
        l_, r_, _ = lan(toz(jnp.asarray(th0, dtype), Md, cd), lkeys[kidx], Md, cd, jnp.asarray(betas[ks], dtype))
        l_, r_ = np.asarray(l_, np.float64), np.asarray(r_, np.float64)
        for t, (k, i) in enumerate(ch):
            rows[k].append((i, float(o[3][t]), bool(o[6][t]), int(Ls[t]), o[12][t].astype(np.float64), l_[t], r_[t]))
    for k in rungs:
        r_ = rows[k]
        ii = np.array([x[0] for x in r_])
        al = np.array([x[1] for x in r_])
        run = np.array([x[2] for x in r_])
        Ls = np.array([x[3] for x in r_], float)
        lam = np.array([x[5] for x in r_])
        res = np.array([x[6] for x in r_])
        out["k_runaway"][k] = int(run.sum())
        out["alpha"][k] = float(al.mean())
        A0 = coll(X[:, k])
        var = np.var(A0, axis=0, ddof=1)
        dA = coll(np.stack([x[4] for x in r_])) - A0[ii]
        try:
            _, out["objective"][k] = sc.paired_scores(al, dA, Ls, var)
        except ValueError as e:
            out["error"][k] = str(e)
        okl = np.isfinite(lam) & np.isfinite(res) & (res <= float(s.calibration_resid_tol))
        out["lambda_unresolved"][k] = int((~okl).sum())
        lam_cal = np.asarray(ce["lambda"][k], float)
        out["beyond_coverage"][k] = int(np.sum(okl & (lam > np.nanmax(lam_cal))))
        with np.errstate(divide="ignore", invalid="ignore"):
            stiff = okl & (2.0 / np.sqrt(np.where(lam > 0, lam, np.nan)) < float(ce["eps_top"][k]))
        cls = {}
        mv = np.where((np.nan_to_num(al) > 0)[:, None], np.nan_to_num(al)[:, None] * np.nan_to_num(dA) ** 2, 0.0)
        mv = (mv / np.where(var > 0, var, np.inf)).sum(axis=1)
        for lab, m in (("typical", okl & ~stiff), ("stiff", stiff), ("unresolved curvature", ~okl)):
            cls[lab] = {"n": int(m.sum()), "runaway": float(run[m].mean()) if m.any() else np.nan,
                        "alpha": float(al[m].mean()) if m.any() else np.nan,
                        "movement": float(mv[m].mean()) if m.any() else np.nan,
                        "work": float(Ls[m].mean()) if m.any() else np.nan}
        out["classes"][k] = cls
    return out


def _close_validation(st, s, n_val, verbose, held_out=None):
    """End of the reserved validation window (review 2026-12-20). Per rung, every condition below must hold for "pass";
    a violated bound gives "fail", missing information "unresolved":
      - the calibration resolved;
      - a held-out fallback sample exists, not every held-out eigenpair is unresolved, and its paired movement
        objective is finite and positive (an immobile or invalid fallback cannot establish exploration);
      - the held-out runaway count passes ``step_calibration.rate_verdict`` against ``validation_max_runaway`` (the
        user's tolerable rate; without it the verdict is unresolved) at the ``validation_sigma`` level;
      - some final transition in the window accepted, and with retries (no filling: per transition) the final
        runaways pass the same rate verdict. A final runaway is a numerical failure of the trajectory that decided
        the transition, as the capped arm counts it (user 2026-12-20): a first-stage failure (energy flag or
        collision cap) without a retry, or a retry with an energy flag or at the collision cap. A completed retry
        rejected in the ordinary way is not a runaway: its work is charged to movement. The earlier count
        (first-stage failures not rescued by an accepted retry) is kept as ``unrescued_first_stage_failure``.
    Fisher's exact test against the calibration counts is kept as a diagnostic. Recorded per rung: first-stage
    numerical failures, rescues of numerical failures, accepted and failed retries after ordinary rejections, retry
    and ghost integration failures, expected reverse-correction losses, final acceptance, the held-out classes. The
    window's draws are discarded (the chain continues from its end state). Returns whether every rung passed."""
    from . import step_calibration as sc
    P = st["prod"]
    N = len(st["betas"])
    ce = st.get("ceiling") or {}
    status = ce.get("status") or [None] * N
    num1 = np.stack(P["ediv"]).astype(bool) | np.stack(P["cap"]).astype(bool)     # (n, N) first stage
    acc_final = np.stack(P["acc"]).astype(float)
    n = num1.shape[0]
    diag = {"n": int(n), "first_stage_failure": num1.sum(axis=0), "final_acceptance": acc_final.mean(axis=0)}
    rescued = np.zeros_like(num1)
    retry = bool(P.get("r_elig"))
    if retry:
        el = np.stack(P["r_elig"]).astype(bool)
        tk = np.stack(P["r_take"]).astype(bool)
        adm = np.stack(P["r_adm"]).astype(bool)
        gadm = np.stack(P["r_gadm"]).astype(bool) if P.get("r_gadm") else np.ones(el.shape, bool)
        lord = np.stack(P["r_lord"]).astype(float) if P.get("r_lord") else np.full(el.shape, np.nan)
        la2 = np.stack(P["r_la2"]).astype(float) if P.get("r_la2") else np.full(el.shape, np.nan)
        n1 = np.stack(P["r_num1"]).astype(bool) if P.get("r_num1") else num1
        rescued = el & tk & n1
        with np.errstate(invalid="ignore", over="ignore"):
            loss = np.where(el & adm, np.exp(np.nan_to_num(lord, nan=-np.inf)) - np.exp(np.nan_to_num(la2, nan=-np.inf)), 0.0)
        rcap = np.stack(P["r_cap"]).astype(bool) if P.get("r_cap") else np.zeros(el.shape, bool)
        retry_failed = el & (np.stack(P["r_div"]).astype(bool) | rcap)
        final_runaway = (num1 & ~el) | retry_failed
        diag.update(retry_eligible=el.sum(axis=0), rescues_of_numerical_failures=rescued.sum(axis=0),
                    unrescued_first_stage_failure=(num1 & ~rescued).sum(axis=0),
                    retry_numerical_failure=retry_failed.sum(axis=0), retry_capped=(el & rcap).sum(axis=0),
                    accepted_after_ordinary_rejection=(el & tk & ~n1).sum(axis=0),
                    failed_after_ordinary_rejection=(el & ~tk & ~n1).sum(axis=0),
                    retry_inadmissible=(el & ~adm).sum(axis=0),
                    retry_energy_flag=(el & np.stack(P["r_div"]).astype(bool)).sum(axis=0),
                    ghost_inadmissible=(el & adm & ~gadm).sum(axis=0),
                    reverse_correction_expected_losses=loss.sum(axis=0))
    else:
        final_runaway = num1
    diag["final_runaway"] = final_runaway.sum(axis=0)
    ho = held_out or {"n": 0}
    max_r, sig = s.validation_max_runaway, float(s.validation_sigma)
    verdict, reason = ["pass"] + [None] * (N - 1), [None] * N
    p_fisher = np.full(N, np.nan)
    bounds = [None] * N
    for k in range(1, N):
        if status[k] != sc.STATUS_OK:
            verdict[k], reason[k] = "unresolved", f"calibration {status[k]}"
            continue
        if not ho.get("n"):
            verdict[k], reason[k] = "unresolved", "no held-out fallback sample"
            continue
        if ho.get("lambda_unresolved") is not None and int(ho["lambda_unresolved"][k]) >= int(ho["n"]):
            verdict[k], reason[k] = "unresolved", "every held-out eigenpair unresolved"
            continue
        obj = float(ho["objective"][k]) if ho.get("objective") is not None else np.nan
        if not (np.isfinite(obj) and obj > 0):
            verdict[k], reason[k] = "unresolved", f"held-out movement not finite and positive ({obj}; {(ho.get('error') or [None] * N)[k]})"
            continue
        if not acc_final[:, k].sum() > 0:
            verdict[k], reason[k] = "unresolved", "no accepted transition in the window"
            continue
        p_fisher[k] = sc.validation_test(ce["k_runaway"][k], ce["n_cal"], ho["k_runaway"][k], ho["n"], sig)[0]
        v1, b1, r1 = sc.rate_verdict(ho["k_runaway"][k], ho["n"], max_r, sig)
        bounds[k] = {"held_out": b1}
        vs, rs = [v1], [f"held-out fallback: {r1}"]
        if retry:
            v2, b2, r2 = sc.rate_verdict(int(final_runaway[:, k].sum()), n, max_r, sig)
            bounds[k]["final"] = b2
            vs.append(v2)
            rs.append(f"final transitions: {r2}")
        verdict[k] = "fail" if "fail" in vs else ("unresolved" if "unresolved" in vs else "pass")
        reason[k] = "; ".join(rs)
    ok = np.array([v == "pass" for v in verdict])
    summ = {**diag, "held_out": ho, "verdict": verdict, "reason": reason, "bounds": bounds, "p_fisher": p_fisher,
            "pass": ok, "pass_all": bool(np.all(ok[1:])), "max_runaway": max_r, "sigma": sig,
            "min_transitions_for_pass": sc.min_transitions_for(max_r, sig)}
    st["validation"] = summ
    st["validated"] = True
    st["prod"] = None                                               # discarded: production starts afresh
    st["sweep"] = 0
    st["parity0"] = int((int(st.get("parity0", 0)) + n) % 2)        # DEO alternation continues
    st.pop("val_states", None)
    if verbose:
        bad = {k: (verdict[k], reason[k]) for k in range(1, N) if verdict[k] != "pass"}
        print(f"[nrpt] validation ({n} sweeps; held-out fallback {ho.get('n', 0)} states per rung; tolerable runaway "
              f"rate {max_r}): {'pass' if summ['pass_all'] else f'NOT PASSED at {len(bad)} rungs: {bad}'}")
    return summ["pass_all"]


def _ediv(out_all, s):
    """Energy divergences alone per chain (the filled kernel reports them directly: output 14)."""
    return np.asarray(out_all[14], bool).copy() if s.fill else pk.energy_divergent(out_all)


def _accepted(out_all, s):
    """The per-sweep acceptance record: accepted (bool) or, with ``fill``, the accepted fraction of the sweep's
    transitions."""
    if s.fill:
        return np.asarray(out_all[13], np.float32) / np.maximum(np.asarray(out_all[12], np.float32), 1.0)
    return np.asarray(out_all[5], bool)


# Target parts the NRPT run does not use: the preconditioner bands (jax_pt's tempered preconditioners; this kernel
# works in physical theta with its own metric). They are rebuilt on the GPU by every [S0] and are not bitwise
# reproducible, so they cannot decide whether a resumed run has the same posterior (2026-11-25).
_UNUSED_TARGET_PARTS = ("preconditioners",)
# V recomputed at the checkpoint's states must agree to float32 recomputation accuracy (relative / absolute): far
# below any change of data, model or emulator (V moves by >> 1 nat), above the rounding of a float32 chi^2 sum.
_V_RECOMPUTE_TOL = 1e-4


def _check_resumed_target(target, st, V_fn, B, dtype, verbose):
    """A resumed run must have the posterior it was started with (2026-11-24/25). With the parts recorded on both
    sides (``fingerprint_parts``: model with its reference state, data, components, spatial priors, preconditioners),
    every part the run uses must match. A checkpoint with only the combined fingerprint, when that differs: V is
    recomputed at the checkpoint's states and must equal the stored V (this covers model, data, emulator and the
    reference V is centred on; the scalar priors and spatial priors are in the model part, recorded from now on). A
    checkpoint without any record adopts this target."""
    fp, parts = target.get("fingerprint"), target.get("fingerprint_parts")
    old_fp, old_parts = st.get("target_fingerprint"), st.get("target_parts")
    if old_parts is not None and parts is not None:
        diff = sorted(k for k in set(old_parts) | set(parts)
                      if k not in _UNUSED_TARGET_PARTS and old_parts.get(k) != parts.get(k))
        if diff:
            raise SMCStop(f"nrpt checkpoint: the target differs from the one this run was started with in {diff} "
                          "(model incl. the stage-3 reference [S0] centres it on, data, components, spatial priors); "
                          "a resumed run must use the same")
    elif old_fp is not None and fp is not None and old_fp != fp:
        V_old = np.asarray(st["V"], np.float64)
        V_new = _V_batched(V_fn, st["theta"], B, dtype)
        ok = np.isclose(V_new, V_old, rtol=_V_RECOMPUTE_TOL, atol=_V_RECOMPUTE_TOL)
        fin = np.isfinite(V_old) & np.isfinite(V_new)
        dmax = float(np.max(np.abs(V_new - V_old)[fin])) if fin.any() else float("nan")
        if not ok.all():
            raise SMCStop(f"nrpt checkpoint: the target differs from the one this run was started with: V at the "
                          f"checkpoint's {len(V_old)} states differs by up to {dmax:.4g} ({int((~ok).sum())} states "
                          "outside the float32 recomputation tolerance; model, data, emulator or the stage-3 reference "
                          "[S0] centres it on); a resumed run must use the same")
        if verbose:
            print(f"[nrpt] resume: the target's fingerprint differs from the checkpoint's (it includes the GPU-built "
                  f"preconditioners, which this run does not use), but V at the checkpoint's {len(V_old)} states is "
                  f"the same (max |dV| {dmax:.3g}): resuming. Spatial / scalar priors are not covered by this check "
                  "(recorded per part from now on)")
    if old_fp is None:
        st["target_fingerprint"] = fp
    if old_parts is None and parts is not None:
        st["target_parts"] = parts


def _cold_band(st):
    """The rungs >= 1 sharing the cold rung's metric slot, the slot and its build rung."""
    N = len(st["betas"])
    slot = int(st["slot_of"][N - 1])
    return [k for k in range(1, N) if int(st["slot_of"][k]) == slot], slot, int(st["slot_rung"][slot])


def _ready_record(st, target, theta, V, j, n_pil, collective):
    """One post-swap observation per sweep of the last pilot at the cold band's rungs (readiness window): collective
    coordinates, linear summaries, V, and the full-state sums by half (the rebuild's centre)."""
    if j == 0 or st.get("ready") is None:
        band, slot, build = _cold_band(st)
        st["ready"] = {"round": int(st["round"]), "attempt": int(st.get("attempt", 0)), "band": band, "slot": slot,
                       "build": build, "a": [], "S": [], "V": [], "sx": np.zeros((2, len(band), theta.shape[1])),
                       "n": np.zeros(2, int)}
    rb = st["ready"]
    x = np.asarray(theta[rb["band"]], np.float64)
    rb["a"].append(collective(x))
    S = _summaries(target, theta[rb["band"]])
    rb["S"].append(None if S is None else np.asarray(S, np.float64))
    rb["V"].append(np.asarray(V[rb["band"]], np.float64).copy())
    h = 0 if j < n_pil // 2 else 1
    rb["sx"][h] += x
    rb["n"][h] += 1


def _readiness_look(st, s, target, collective, verbose):
    """The readiness statistics of the recorded window and the decision (``"diagnostic"`` unless the check is
    active); appended to ``st["readiness"]``. Returns the decision."""
    from . import readiness as rdm
    rb = st["ready"]
    A = np.stack(rb["a"])                                             # (W, n_band, k)
    W, _, k = A.shape
    rec = {"round": rb["round"], "attempt": rb["attempt"], "W": int(W), "band": list(rb["band"]),
           "build": int(rb["build"]), "slot": int(rb["slot"]), "gsweep": int(st["gsweep"]),
           "version": rdm.READINESS_VERSION, "mode": s.readiness}
    st.setdefault("readiness", []).append(rec)
    if W < 8 or W % 4:
        dec = "diagnostic" if s.readiness == "diagnostic" else "information_limited"
        rec.update(decision=dec, reasons=[f"a window of {W} sweeps is too short to assess"], T=None)
        return dec
    cn = list((target.get("collective") or {}).get("names") or [])
    names_a = cn if len(cn) == k else [f"collective {i}" for i in range(k)]
    has_S = rb["S"][0] is not None
    names_s = list(summary_names(target)) if has_S else []
    if has_S and len(names_s) != rb["S"][0].shape[1]:
        names_s = [f"summary {i}" for i in range(rb["S"][0].shape[1])]
    Vt = np.stack(rb["V"])
    _, (c, Ca) = st["sources"][rb["slot"]]
    ca = collective(np.asarray(c, np.float64)[None])[0]
    rungs, build, problems = [], None, []
    for ib, kr in enumerate(rb["band"]):
        cols, names, prod = [A[:, ib, :]], list(names_a), None
        if has_S:
            cols.append(np.stack([s_[ib] for s_ in rb["S"]]))
            names += names_s
        cols.append(Vt[:, ib:ib + 1])
        names.append("V")
        if kr == rb["build"]:
            try:
                Z = rdm.whiten(A[:, ib, :], ca, Ca)
                build = rdm.build_rung(Z)
                prod = list(range(len(names), len(names) + k))
                cols.append(Z)
                names += [f"z{i}" for i in range(k)]
            except ValueError as e:
                problems.append(f"build rung: {e}")
        rungs.append(rdm.within_rung(np.concatenate(cols, axis=1), names=[f"rung {kr}: {n_}" for n_ in names],
                                     pair_cols=list(range(k)), product_cols=prod))
    T, det = rdm.scores(rungs, build)                                # the seven scores: diagnostics only
    det["problems"] = problems + det["problems"]
    cold = rb["band"].index(len(st["betas"]) - 1)
    ib = rb["band"].index(rb["build"])
    chk = rdm.check(A[:, cold, :], A[:, ib, :], ca, Ca, names_a, float(s.readiness_sigma),
                    float(s.readiness_warn_sigma))
    if chk["invalid"]:
        dec = "invalid"
    elif chk["drift"]:
        dec = "drift"
    elif chk["off_centre"]:
        dec = "mismatch"
    else:
        dec = "ready"
    tr, ce = chk["trend"], chk["centre"]
    rec.update(decision=dec, reasons=chk["invalid"] + chk["warnings"], trend=tr, centre=ce,
               warnings=chk["warnings"], T=T, responsible=det["responsible"], short_record=det["short_record"],
               g_direction=None if build is None else np.asarray(build["g_direction"]),
               h_direction=None if build is None or build["h_direction"] is None else np.asarray(build["h_direction"]))
    if verbose:
        print(f"[nrpt] readiness (round {rb['round']}, attempt {rb['attempt']}, {s.readiness}): trend p "
              f"{tr.get('p_overall', np.nan):.2g} ({tr.get('sigma_overall', np.nan):.1f} sigma, worst {tr.get('worst')}); "
              f"metric centre p {ce.get('p', np.nan):.2g} ({ce.get('sigma', np.nan):.1f} sigma, "
              f"{ce.get('distance', np.nan):.1f} metric widths); -> {dec}")
        for w_ in chk["invalid"] + chk["warnings"]:
            print(f"[nrpt] readiness WARNING: {w_}")
    return dec


def _readiness_apply(st, s, metrics, dec, n_pil, verbose):
    """Act on an active check's decision: "freeze", "rebuild" (the cold slot rebuilt; a recalibration pilot follows)
    or "unresolved" (invalid, a failed rebuild, or the budget spent: then ``st["readiness_pending"]`` keeps a pending
    rebuild for a resume with a larger budget)."""
    if dec == "ready":
        if st.get("readiness") and st["readiness"][-1].get("warnings"):
            st["readiness_warning"] = list(st["readiness"][-1]["warnings"])
        return "freeze"
    if dec not in ("drift", "mismatch"):                              # invalid
        return _accept_or_stop(st, s, dec, verbose)
    budget = int(s.readiness_extra_sweeps or 0)
    used = int(st.get("readiness_extra_used", 0))
    if used + int(n_pil) > budget:
        st["readiness_pending"] = dec
        if verbose:
            print(f"[nrpt] readiness: {dec}, the budget is spent ({used} + {n_pil} > {budget} extra sweeps)")
        return _accept_or_stop(st, s, dec, verbose)
    rb = st["ready"]
    ib = rb["band"].index(rb["build"])
    A = np.stack(rb["a"])[:, ib, :]
    W = len(A)
    if dec == "drift":                                                # the late half: the latest states
        rows, c = A[W // 2:], rb["sx"][1, ib] / rb["n"][1]
    else:                                                             # a stable window: all of it
        rows, c = A, rb["sx"][:, ib].sum(axis=0) / rb["n"].sum()
    Ca = np.atleast_2d(np.cov(rows.T, ddof=1))
    Ca = 0.5 * (Ca + Ca.T)
    try:
        dt = metrics.replace_slot(rb["slot"], st["betas"][rb["build"]], ("moments", (c, Ca)))
    except SMCStop as e:
        st["readiness"][-1]["rebuild_failed"] = str(e)
        if verbose:
            print(f"[nrpt] readiness: the rebuild of slot {rb['slot']} failed ({e}): warmup unresolved")
        return "unresolved"
    st["sources"][rb["slot"]] = metrics.sources[rb["slot"]]
    st["readiness_extra_used"] = used + int(n_pil)
    st.pop("readiness_pending", None)
    st["readiness"][-1].update(rebuilt_from="late half" if dec == "drift" else "window", rebuild_seconds=dt)
    if verbose:
        print(f"[nrpt] readiness: {dec}: slot {rb['slot']} rebuilt at rung {rb['build']} from the "
              f"{'late half' if dec == 'drift' else 'whole window'} ({dt:.0f} s); a recalibration pilot of {n_pil} "
              f"sweeps follows ({st['readiness_extra_used']} of {budget} extra sweeps used)")
    return "rebuild"


def _accept_or_stop(st, s, dec, verbose):
    """A failing look with no rebuild left: freeze anyway when the user accepts (``readiness_accept``; the warnings
    kept in ``st["readiness_warning"]``), otherwise stop as "warmup unresolved"."""
    last = st["readiness"][-1] if st.get("readiness") else {}
    if s.readiness_accept:
        st["readiness_warning"] = [f"accepted by the user despite: {dec}"] + list(last.get("reasons", []))
        if verbose:
            print(f"[nrpt] readiness: {dec}; continuing to production as accepted (readiness_accept=True)")
        return "freeze"
    if verbose:
        print("[nrpt] warmup unresolved: resume with a larger readiness_extra_sweeps to rebuild again, or with "
              "readiness_accept=True to continue to production anyway")
    return "unresolved"


def _start_recalibration(st, n_pil, dec):
    """Close the assessed pilot as a round record and start a fresh pilot of the same length in the same round
    (ladder kept; the pilot draws its steps afresh from the previous pilot's next ranges)."""
    rec = _round_record(st, n_pil)
    rec.update(N_next=len(st["betas"]), N_proposed=None, metric_fallbacks=0, build_seconds=0.0, frozen=False,
               pilot_only=True, readiness_attempt=int(st.get("attempt", 0)), readiness_decision=dec)
    _snapshot(st, f"readiness rebuild (round {st['round']}, attempt {int(st.get('attempt', 0))})")
    st["rounds"].append(rec)
    st["buf"] = None
    st["ready"] = None
    st["sweep"] = 0
    st["attempt"] = int(st.get("attempt", 0)) + 1


def run_nrpt(target, settings=None, init_theta=None, checkpoint_path=None, time_budget=None, verbose=1,
             progress=True, stop_after_sweeps=None):
    """NRPT with the shared physical kernel on ``target`` (``smc_mutation.make_target`` / ``scene_target``: needs
    ``V_theta``, ``sample_reference``, the physical box (``slice``), ``metric_parts`` with a scalable ``structure`` and
    ``collective`` directions). ``init_theta``: the physical start of the rungs the reference draws do not support
    (stage 3's reference on a scene). Resumes from ``checkpoint_path`` when it exists (settings and version must
    match, except the storage settings and ``n_production``: a larger one extends a finished run). ``time_budget``
    seconds for this call; ``stop_after_sweeps`` (testing) stops after that many sweeps.
    Returns the state dict (``status`` "done" / "stopped", ``rounds``, ``prod``, ``betas`` ...)."""
    from ..utils.progress import tqdm
    from .smc_mutation import _space, pretune_update, pilot_step_limit, limit_step_distribution
    from .regional.jax_pt import _first_ladder, _respace_ladder, _nearest_slots
    s = settings or NRPTSettings()
    ps = _pilot_settings()
    t_call = time.time()
    deadline = None if time_budget is None else t_call + float(time_budget)
    dtype = _float_dtype()
    space = _space(target, False, s.coordinates)
    st_ = (space.get("metric_parts") or {}).get("structure")
    if st_ is None:
        raise ValueError("run_nrpt: the target has no metric_parts['structure'] (the scalable metric)")
    kern, V_fn = _compiled(target, s, space)
    log_names = list(target["log_coordinates"]["names"]) if s.coordinates == "declared" else None
    if log_names is not None and verbose:
        print(f"[nrpt] sampled in their logarithm (priors unchanged): {', '.join(log_names)}")
    retry_on = s.step_ceiling == "retry"
    pfill = (False if retry_on else bool(s.fill)) if s.production_fill is None else bool(s.production_fill)
    s_prod = dataclasses.replace(s, fill=pfill) if pfill != bool(s.fill) else s   # production's filling policy
    kern_prod = _compiled(target, s_prod, space)[0] if s_prod is not s else kern
    rkern = _retry_compiled(target, s, space) if retry_on else None
    d = int(target["ndim"])
    B = int(s.batch_size)
    K_m = int(s.n_metrics)                                         # metrics per slot: metric m of slot j is entry m * n_slots + j
    n_summ = len(summary_names(target))
    k_col = len(st_["shared_idx"]) + st_["n_b"]
    sh_idx, px_idx = np.asarray(st_["shared_idx"], int), np.asarray(st_["pix_idx"], int)

    def collective(x):
        """The build's collective coordinates of states ``x`` (n, d): shared values and grid means per slot."""
        x = np.asarray(x, np.float64)
        return np.concatenate([x[:, sh_idx], x[:, px_idx].mean(axis=1)], axis=1)

    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        st = load_checkpoint(checkpoint_path)
        if (_without_recording(_with_defaults(st["settings"])) != _without_recording(s.to_dict())
                or st["version"] != VERSION):
            raise SMCStop("nrpt checkpoint: settings or version differ")
        if st.get("log_coordinates") != log_names:
            raise SMCStop(f"nrpt checkpoint: this run samples {st.get('log_coordinates')} in their logarithm, the "
                          f"components now declare {log_names}; restore the declarations or start a new run")
        _adopt_recording_settings(st, s)
        _adopt_production_length(st, s, verbose)
        _adopt_readiness_budget(st, s, verbose)
        _check_resumed_target(target, st, V_fn, B, dtype, verbose)
        if st["status"] == "done":
            return st
        if st["status"] == "calibration unresolved":                 # a failed validation window (2026-12-18a)
            if s.calibration_on_fail == "warn":
                st["status"] = "running"
                st.setdefault("calibration_warning", []).append("validation failed; continued (calibration_on_fail="
                                                                "'warn' on resume)")
            else:
                if verbose:
                    print("[nrpt] calibration unresolved (validation failed); resume with calibration_on_fail='warn' "
                          "to continue to production anyway")
                return st
        if st["status"] == "warmup unresolved":
            pend = st.get("readiness_pending")
            n_pil_ = s.round_sweeps(st["round"]) // 2
            if pend is not None and int(st.get("readiness_extra_used", 0)) + n_pil_ <= int(s.readiness_extra_sweeps or 0):
                st["status"] = "running"                             # a pending rebuild within the larger budget
                st["readiness_redo"] = pend
            elif s.readiness_accept:                                 # the user continues to production anyway
                st["status"] = "running"
                st["readiness_redo"] = "accept"
            else:
                if verbose:
                    print(f"[nrpt] warmup unresolved ({st['readiness'][-1].get('decision') if st.get('readiness') else ''}"
                          f"); nothing to continue with this budget")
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
        origin = np.zeros(N, np.int8)                               # 0: a copy of init_theta (set below otherwise)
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
        st = {"version": VERSION, "settings": s.to_dict(), "status": "running", "betas": betas, "theta": theta,
              "V": V, "rep": np.arange(N), "sources": [sources[int(r_)] for r_ in slot_rung] * K_m,
              "slot_of": slot_of, "slot_rung": slot_rung, "round": 1, "sweep": 0, "phase": "pilot",
              "eps_max": np.full(N, float(ps.epsilon_initial)), "L_max": np.full(N, int(ps.L_max_initial), int),
              "dist": [None] * N, "buf": None, "rounds": [], "prod": None, "seconds": 0.0, "n_hot_initial": n_hot,
              "transfer_seconds": 0.0, "origin": origin, "birth": np.full(N, -1, np.int32), "gsweep": 0,
              "warm": [], "snaps": [], "target_fingerprint": target.get("fingerprint"),
              "target_parts": target.get("fingerprint_parts")}
        if log_names is not None:
            st["log_coordinates"] = log_names
    metrics = _Metrics(space, s, st["betas"], np.tile(st["slot_rung"], K_m), st["sources"], verbose=bool(verbose))
    st["sources"] = metrics.sources                                # exact moments (small; resumes rebuild from them)
    pend = st.pop("readiness_redo", None)
    if pend == "accept":                                           # resumed with readiness_accept: freeze now
        n_pil_ = s.round_sweeps(st["round"]) // 2
        _accept_or_stop(st, s, st.get("readiness_pending") or st["readiness"][-1]["decision"], verbose)
        st.pop("readiness_pending", None)
        if not _freeze_with_ceiling(st, s, n_pil_, target, space, metrics, verbose):
            st["status"] = "calibration unresolved"
            _save(checkpoint_path, st)
            return st
        _save(checkpoint_path, st)
    elif pend is not None:                                         # a resumed pending rebuild (larger budget)
        n_pil_ = s.round_sweeps(st["round"]) // 2
        if _readiness_apply(st, s, metrics, pend, n_pil_, verbose) == "rebuild":
            _start_recalibration(st, n_pil_, pend)
            _save(checkpoint_path, st)
        else:
            st["status"] = "warmup unresolved"
            _save(checkpoint_path, st)
            return st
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
        validating = prod and s.step_ceiling != "none" and not st.get("validated", True)
        n_val = int(s.validation_sweeps) if s.validation_sweeps is not None else s.round_sweeps(s.n_rounds) // 2
        n_r = (n_val if validating else s.production_sweeps) if prod else s.round_sweeps(r)
        n_pil = 0 if prod else n_r // 2
        if st["sweep"] == 0 and not prod and st["buf"] is None:
            st["buf"] = {"pilot": {k: [] for k in ("eps", "L", "dH", "acc", "j2", "ediv")},
                         "mom": {"n": np.zeros(N), "sx": np.zeros((N, d)), "sa": np.zeros((N, k_col)),
                                 "saa": np.zeros((N, k_col, k_col))},
                         "swap": [], "acc": [], "ediv": [], "cap": [], "accp": [], "j2": [], "T": [], "ntr": [],
                         "time": {"pilot": _time_bucket(), "tuned": _time_bucket()},
                         "transfer0": st["transfer_seconds"], "t0": st["seconds"]}
            if s.record_warmup:
                st["warm"].append({"round": int(r), "attempt": int(st.get("attempt", 0)),
                                   "betas": np.asarray(betas).copy(), "V": [], "rep": [], "S": [],
                                   "origin": [], "birth": [], "coll": [], "maxd": [], "cap": [], "L": [],
                                   "ntr": []})
        if prod and st["prod"] is None:
            st["prod"] = {"V": [], "swap": [], "acc": [], "ediv": [], "cap": [], "coll": [], "maxd": [], "rep": [],
                          "S": [], "cold": [], "accp": [], "j2": [], "T": [], "ntr": [], "time": _time_bucket(),
                          "origin": [], "birth": [], "transfer0": st["transfer_seconds"], "t0": st["seconds"]}
        if bar is None and progress:
            bar = tqdm(total=n_r, initial=st["sweep"],
                       desc=f"[nrpt] {('validation' if validating else 'production') if prod else f'round {r}'} (N {N})")
        if st["sweep"] >= n_r:                                     # ---- end of a round / of production
            if bar is not None:
                bar.close()
                bar = None
            if validating:                                         # the reserved window ends: check, discard
                st["seconds"] += time.time() - t_unit
                t_unit = time.time()
                t_ho = time.time()
                ho = _held_out_fallback(st, s, target, space, metrics)
                ok = _close_validation(st, s, n_val, verbose, held_out=ho)
                st.setdefault("stage_seconds", {})["held_out_and_close"] = time.time() - t_ho
                st["seconds"] += time.time() - t_unit                # before production's t0 (review 2026-12-20)
                t_unit = time.time()
                if not ok and s.calibration_on_fail == "stop":
                    st["status"] = "calibration unresolved"
                    _save(checkpoint_path, st)
                    return st
                _save(checkpoint_path, st)
                continue
            if prod:
                st["seconds"] += time.time() - t_unit
                t_unit = time.time()
                st["status"] = "done"
                ms_ = jax.devices()[0].memory_stats() or {}         # the process high-water mark (None on CPU)
                st["peak_memory_gb"] = round(ms_.get("peak_bytes_in_use", 0) / 1e9, 2) if ms_ else None
                if not st["snaps"] or st["snaps"][-1]["label"] != f"production sweep {st['sweep']}":
                    _snapshot(st, "end")
                _save(checkpoint_path, st)
                return st
            st["seconds"] += time.time() - t_unit                  # this round's sweeps, before its record
            t_unit = time.time()
            if s.dual_averaging and r >= int(s.n_rounds):          # DA: the last round's second half calibrated eps
                _freeze_for_production(st, n_r, verbose, s)
                _save(checkpoint_path, st)
                continue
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
        att = int(st.get("attempt", 0))                             # readiness recalibration pilots: own streams
        tag = ((_R_VALIDATION, j) if validating else (_R_PROD, j) if prod else (_R_RECAL, r, att, j) if (pilot and att > 0)
               else ((_R_PILOT if pilot else _R_TUNED), r, j))
        da_on = s.dual_averaging and not prod and not pilot and st.get("da") is not None
        tb = st["prod"]["time"] if prod else st["buf"]["time"]["pilot" if pilot else "tuned"]
        t_c = time.perf_counter()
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
                if da_on and np.isfinite(st["da"]["logeps"][k]):     # DA: L from the pilot's distribution, eps from DA
                    eps[k] = float(np.exp(st["da"]["logeps"][k]))
        slot_now = np.asarray(st["slot_of"])
        if K_m > 1:                                                  # each rung's metric, at random and without looking at its state: a
            pick = _rng(s, _R_METRIC, *tag).integers(K_m, size=N)     # mixture of exact kernels (own stream: the other draws are unchanged)
            slot_now = np.where(slot_now < 0, slot_now, slot_now + pick * len(st["slot_rung"]))
        # rung 0: an exact draw of q
        x0 = np.asarray(target["sample_reference"](rng, 1), np.float32)
        theta[0] = x0[0]
        V[0] = float(_V_batched(V_fn, x0, B, dtype)[0])           # the same compiled batch shape
        st["origin"][0], st["birth"][0] = 2, int(st["gsweep"])   # a fresh lineage founded by this exact draw
        if s.step_ceiling != "none" and pilot and r >= int(s.n_rounds):   # calibration states of the last pilot
            if j == 0 or st.get("calib") is None:
                st["calib"] = {"X": [], "round": int(r), "attempt": att}
            if j % int(s.calibration_every) == 0:
                st["calib"]["X"].append(np.asarray(theta, np.float32).copy())   # the entering states, every rung
        if validating:                                              # reserved states for the held-out fallback
            if j == 0:
                st["val_states"] = []
            if j % int(s.calibration_every) == 0:
                st.setdefault("val_states", []).append(np.asarray(theta, np.float32).copy())
        kern_now = kern_prod if prod else kern
        s_k = s_prod if prod else s
        # rungs 1..N-1 in batches
        keys = _keys(s, tag, N)
        out_all = None
        t_sweep = time.perf_counter()
        tb["ref"] += t_sweep - t_c                                  # (eps, L) draws + rung 0's exact draw and V
        order = 1 + np.argsort(L[1:], kind="stable")                # rungs by L: less lockstep waste per call
        ls_sweep = []
        for b0 in range(0, N - 1, B):
            ks = order[b0:b0 + B]
            nb = len(ks)
            pad = np.concatenate([ks, np.repeat(ks[-1:], B - nb)])
            Md, cd = metrics.get(slot_now[pad])
            out = kern_now(keys[pad], jnp.asarray(theta[pad], dtype), jnp.asarray(eps[pad], dtype),
                       jnp.asarray(L[pad], jnp.int32), jnp.int32(int(L[pad].max())),
                       jnp.asarray(betas[pad], dtype), Md, cd, jnp.zeros(1, dtype))
            out = [np.asarray(o)[:nb] for o in out]                   # synchronizes: kernel time ends here
            ls_sweep.append(float(np.sum(L[ks])) / (B * float(L[pad].max())))
            tb["calls"] += 1
            tb["padded"] += B - nb
            if out_all is None:
                out_all = [np.zeros((N,) + o.shape[1:], o.dtype) for o in out]
            for q, o in enumerate(out):
                out_all[q][ks] = o
        retry_rec = None
        if prod and retry_on:                                       # delayed rejection: the eligible chains only
            retry_rec, cost_r = _retry_stage(rkern, st, out_all, eps, L, keys, theta, betas, metrics, dtype, B)
            tb["steps"] += int(cost_r["actual"])
            tb["steps_retry"] = tb.get("steps_retry", 0) + int(cost_r["actual"])
            tb["steps_retry_padded"] = tb.get("steps_retry_padded", 0) + int(cost_r["padded"])
            tb["retry_calls"] = tb.get("retry_calls", 0) + int(cost_r["calls"])
        theta[1:] = out_all[0][1:]
        V[1:] = out_all[1][1:].astype(np.float64)
        out_all[5][0] = True                                        # rung 0: an exact draw (always "accepted")
        if s_k.fill:
            out_all[12][0], out_all[13][0] = 1, 1
        ntr = np.asarray(out_all[12], np.int32).copy() if s_k.fill else np.ones(N, np.int32)
        ediv = _ediv(out_all, s_k)
        ediv[0] = False
        dt_sweep = time.perf_counter() - t_sweep
        prof["lockstep"].extend(ls_sweep)
        tb["kernel"] += dt_sweep
        tb["lockstep"] += float(np.mean(ls_sweep))
        tb["steps"] += int(np.sum(L[1:] * ntr[1:]))                 # leapfrog steps (gradients) of the real rungs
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
        parity = (j + int(st.get("parity0", 0))) % 2 if prod else j % 2   # DEO alternation continues across the freeze
        a = _swap(theta, V, rep, betas, parity, _rng(s, _R_SWAP, *tag), carry=(st["origin"], st["birth"]))
        tb["swap"] += time.perf_counter() - t_c
        if not np.all(np.isfinite(V)):
            stop("stopped: non-finite V")
            return st
        t_c = time.perf_counter()
        # per transition: acceptance probability, the PROPOSAL's squared jump in z (0 for cap / boundary rejections;
        # acc_prob x jump2 is the expected squared jump, the pilot score's numerator), integration time eps x L
        accp = np.clip(out_all[3].astype(np.float32), 0.0, 1.0)
        j2 = out_all[4].astype(np.float32)
        TL = (eps * L).astype(np.float32)
        accp[0], j2[0], TL[0] = 1.0, np.nan, np.nan                  # rung 0: an exact draw, no trajectory
        if prod:
            P = st["prod"]
            P["V"].append(V.copy())
            P["swap"].append(a)
            P["acc"].append(_accepted(out_all, s_k))
            if retry_rec is not None:
                for kk_, vv_ in retry_rec.items():
                    P.setdefault("r_" + kk_, []).append(vv_)
            P["ntr"].append(ntr)
            P["accp"].append(accp)
            P["j2"].append(j2)
            # paired per chain (one transition per sweep without filling; with filling a product of the sweep's means)
            esj = (np.asarray(out_all[15], np.float64) if s_k.fill else accp * np.nan_to_num(j2))
            if retry_rec is not None:                               # the DR transition: + (1 - a1) a2 j2_retry
                with np.errstate(over="ignore"):
                    esj = esj + np.where(retry_rec["elig"], (1.0 - accp) * np.exp(np.nan_to_num(retry_rec["la2"], nan=-np.inf))
                                         * np.nan_to_num(retry_rec["j2"]), 0.0)
            P.setdefault("esj", []).append(np.asarray(esj, np.float32))
            if s_k.fill:                                            # per-transition event counts inside filled sweeps
                P.setdefault("n_ediv", []).append(np.asarray(out_all[16], np.int32))
                P.setdefault("n_cap", []).append(np.asarray(out_all[17], np.int32))
            P["T"].append(TL)
            P["ediv"].append(ediv)
            P["cap"].append(out_all[10].astype(bool))
            P["coll"].append(out_all[7].astype(np.int32))
            P["maxd"].append(out_all[9].astype(np.int32))
            P["rep"].append(rep.astype(np.int16))
            P["S"].append(_summaries(target, theta).astype(np.float32))
            P["origin"].append(st["origin"].copy())
            P["birth"].append(st["birth"].copy())
            if j % int(s.keep_every) == 0:
                P["cold"].append(theta[-1].copy())
                P.setdefault("cold_sweep", []).append(int(j))
            if s.snapshot_every is not None and (j + 1) % int(s.snapshot_every) == 0:
                _snapshot(st, f"{'validation' if validating else 'production'} sweep {j + 1}")
            tb["record"] += time.perf_counter() - t_c
        else:
            bu = st["buf"]
            if s.record_warmup:
                wr = st["warm"][-1]
                wr["V"].append(V.astype(np.float64).copy())
                wr["rep"].append(rep.astype(np.int16))
                wr["S"].append(_summaries(target, theta).astype(np.float32))
                wr["origin"].append(st["origin"].copy())
                wr["birth"].append(st["birth"].copy())
                wr["coll"].append(out_all[7].astype(np.int32))           # reflections per transition, per rung
                wr["maxd"].append(out_all[9].astype(np.int32))           # largest per drift
                wr["cap"].append(out_all[10].astype(bool))
                wr["L"].append(np.asarray(L, np.int32))
                wr.setdefault("ntr", []).append(ntr)
            if pilot and s.readiness != "off" and r >= int(s.n_rounds):    # the readiness window: the last pilot
                _ready_record(st, target, theta, V, j, n_pil, collective)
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
                if K_m > 1:
                    mo.setdefault("a", []).append(np.concatenate([np.full((1, k_col), np.nan), ac]))   # small: k_col per rung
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
                st["L_max_pilot"] = np.asarray(st["L_max"], int).copy()     # the L_max this pilot drew from
                pil = {kk: np.stack(v) for kk, v in bu["pilot"].items()}     # (n_pil, N)
                for k in range(1, N):
                    try:
                        dk, info = pretune_update(pil["eps"][:, k], pil["L"][:, k], pil["dH"][:, k],
                                                  pil["acc"][:, k], pil["j2"][:, k], int(st["L_max"][k]), ps)
                    except SMCStop:                                 # every pilot score zero: the pilot draws, uniform
                        dk = {"eps": pil["eps"][:, k], "L": pil["L"][:, k].astype(int),
                              "p": np.full(n_pil, 1.0 / n_pil)}
                        info = {"eps_next": float(st["eps_max"][k]), "L_max_next": int(st["L_max"][k])}
                    eps_s = None
                    if s.step_limit == "pilot_divergence":          # the rule before 2026-11-25a (L unbounded)
                        try:
                            eps_s = pilot_step_limit(pil["eps"][:, k], pil["ediv"][:, k].astype(bool))
                        except SMCStop:                             # the smallest pilot step diverged: halve the range
                            eps_s = 0.5 * float(np.min(pil["eps"][:, k]))
                    if eps_s is not None:
                        dk = limit_step_distribution(dk, eps_s)
                    st["dist"][k] = dk
                    st["eps_max"][k] = float(info["eps_next"])
                    st["L_max"][k] = int(info["L_max_next"])
                if s.dual_averaging:
                    st["da"] = _da_init(st["dist"], s)              # DA starts at each rung's pilot-selected step
                tb["tune"] += time.perf_counter() - t_c
        st["sweep"] = j + 1
        st["gsweep"] = int(st["gsweep"]) + 1
        n_sweeps_call += 1
        if pilot and j == n_pil - 1 and r >= int(s.n_rounds) and not s.dual_averaging:   # the last pilot: freeze
            st["seconds"] += time.time() - t_unit
            t_unit = time.time()
            act = "freeze"
            if s.readiness != "off":                                # the readiness check (2026-12-17)
                dec = _readiness_look(st, s, target, collective, verbose)
                if s.readiness == "active":
                    act = _readiness_apply(st, s, metrics, dec, n_pil, verbose)
                    if act == "rebuild":
                        _start_recalibration(st, n_pil, dec)
            if bar is not None:
                bar.close()
                bar = None
            if act == "unresolved":
                st["seconds"] += time.time() - t_unit
                st["status"] = "warmup unresolved"
                _save(checkpoint_path, st)
                return st
            if act == "freeze":
                if not _freeze_with_ceiling(st, s, n_pil, target, space, metrics, verbose):
                    st["seconds"] += time.time() - t_unit
                    st["status"] = "calibration unresolved"
                    _save(checkpoint_path, st)
                    return st
            st["seconds"] += time.time() - t_unit
            t_unit = time.time()
            _save(checkpoint_path, st)
            continue
        if bar is not None:
            bar.update(1)
        if prod and st["sweep"] % int(s.checkpoint_every) == 0:
            st["seconds"] += time.time() - t_unit
            t_unit = time.time()
            t_c = time.perf_counter()
            _save(checkpoint_path, st)
            tb["ckpt"] += time.perf_counter() - t_c


def _snapshot(st, label):
    """All rungs' states (float32) with their betas, V and lineage origins, labelled (storage only)."""
    st.setdefault("snaps", []).append({"label": label, "gsweep": int(st.get("gsweep", 0)),
                                       "betas": np.asarray(st["betas"]).copy(),
                                       "theta": np.asarray(st["theta"], np.float32).copy(),
                                       "V": np.asarray(st["V"]).copy(), "origin": np.asarray(st["origin"]).copy(),
                                       "birth": np.asarray(st["birth"]).copy()})


def origin_profile(st):
    """Per rung, the fraction of production sweeps whose state descends from each origin: (N, 3) for 0 = a copy of
    ``init_theta`` (the start), 1 = an initial reference draw, 2 = a rung-0 exact draw made during the run. A rung
    held mostly by origin 0 at the end of a run is still answered by its start (cf. the TNG front, 2026-11-23)."""
    O = np.stack(st["prod"]["origin"]).astype(int)
    return np.stack([(O == c).mean(axis=0) for c in range(3)], axis=1)


def _mean_rows(rows, N):
    """Per-rung mean over the recorded transitions (NaN-aware), or NaNs when none were recorded."""
    if not rows:
        return np.full(N, np.nan)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)             # all-NaN columns (rung 0) -> NaN
        return np.nanmean(np.stack(rows).astype(np.float64), axis=0)


def _movement(rows_accp, rows_j2, N):
    """Per-rung mean expected squared jump acc_prob x jump2 (in z; the pilot score's numerator)."""
    if not rows_accp:
        return np.full(N, np.nan)
    return _mean_rows([a * b for a, b in zip(rows_accp, rows_j2)], N)


def _round_record(st, sweeps):
    """The finished (or frozen) round's record from its buffer: swap rejection and Lambda from the tuned half (None /
    NaN when it has none), per-rung acceptance, acceptance probability, movement, eps x L, numerical rejections, the
    step distributions' E[eps], E[L], E[eps L], the pilot's mean acceptance probability, timing by half, and the
    dual-averaging result when that rule ran (eps per rung: the averaged iterate)."""
    bu = st["buf"]
    N = len(st["betas"])
    if bu["swap"]:
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rej = 1.0 - np.nanmean(np.stack(bu["swap"]), axis=0)
        rej = np.where(np.isfinite(rej), rej, 1.0)                 # never attempted in the half: counted as rejected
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
            # E[eps L] under the categorical distribution (not E[eps] E[L]; review 2026-11-23)
            "mean_T": [None if d_ is None else float(d_["p"] @ (np.asarray(d_["eps"]) * np.asarray(d_["L"])))
                       for d_ in st["dist"]],
            "da_eps": None if da is None else np.exp(da["logeps_bar"]),
            "da_eps0": None if da is None else da["eps0"],
            "da_steps": None if da is None else int(da["m"]),
            "time": bu.get("time"), "sweeps": int(sweeps),
            "transfer_seconds": st["transfer_seconds"] - bu["transfer0"], "seconds": st["seconds"] - bu["t0"]}


def _freeze_for_production(st, sweeps, verbose, s):
    """The end of the last round's calibration (review 2026-11-23). Buchholz: after its pilot half, whose step
    distributions were just set under this round's ladder and metric slots (the old tuned half adapted nothing more,
    so it was production in all but name). Dual averaging: after the full round, eps per rung frozen at the averaged
    iterate, L keeping the pilot's distribution. Ladder, metrics and steps are frozen together; production starts
    with the next sweep. The chain continues: no relabelling of replicas, the DEO parity keeps alternating
    (``parity0``). ``n_production`` counts sweeps from here. Any further discard is a settling question, to be
    justified separately (not done here)."""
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
    _snapshot(st, f"freeze (round {rec['round']})")
    st["rounds"].append(rec)
    st["buf"] = None
    st["sweep"] = 0
    st["parity0"] = int(sweeps % 2)
    st["phase"] = "production"
    if verbose:
        what = ("pilot half" if not s.dual_averaging else "round incl. dual-averaging calibration")
        print(f"[nrpt] round {rec['round']}: {what} ({sweeps} sweeps, {rec['seconds']:.0f} s) done; ladder (N {N}), "
              f"metrics and step distributions frozen; production starts")


def _end_round(target, space, s, st, metrics, respace, nearest, verbose):
    """Ladder, metrics and tuning for the next round from this round's tuned half (every round but the last, which
    ends in :func:`_freeze_for_production`)."""
    rec = _round_record(st, s.round_sweeps(st["round"]))
    bu = st["buf"]
    betas = st["betas"]
    N = len(betas)
    rej, Lam, acc = rec["rejection"], rec["Lambda"], rec["local_acceptance"]
    if rej is None:
        raise RuntimeError("nrpt: a round without tuned-half swaps cannot respace the ladder")
    last = st["round"] >= int(s.n_rounds)
    N_new = max(3, int(np.ceil(2.0 * Lam)) + 1)                   # D3
    if last:
        raise RuntimeError("nrpt: the last round ends in _freeze_for_production")
    _snapshot(st, f"round {st['round']} end")
    new = respace(betas, rej, N_new)
    mp = nearest(new, betas)
    mo = bu["mom"]
    st["origin"] = st["origin"][mp].copy()                          # copies keep their lineage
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
            return ("moments", None)                             # too few states: the fallback is used
        c = mo["sx"][m] / n
        ma = mo["sa"][m] / n
        Ca = (mo["saa"][m] / n - np.outer(ma, ma)) / (1.0 - 1.0 / n)   # unbiased (uniform weights)
        return ("moments", (c, 0.5 * (Ca + Ca.T)))
    slot_of, slot_rung = _assign_slots(len(new), s.bands(len(new)))
    src = [moments(mp[int(r_)]) for r_ in slot_rung]               # each slot from its rung's source rung's states
    fb = [st["sources"][int(st["slot_of"][mp[int(r_)]])] for r_ in slot_rung]
    K_m = int(s.n_metrics)
    if K_m > 1:                                                     # several metrics per slot, from the states of all its rungs
        structure, one, n_own = space["metric_parts"]["structure"], src, 0
        sh, px = np.asarray(structure["shared_idx"], int), np.asarray(structure["pix_idx"], int)
        a_all = np.stack(mo["a"])                                   # (sweeps, N, k)
        src = [None] * (K_m * len(slot_rung))
        for j in range(len(slot_rung)):
            olds = np.unique(mp[np.flatnonzero(slot_of == j)])
            olds = olds[olds > 0]
            whole = one[j][1]
            rng_ = _rng(s, _R_METRIC, st["round"], j)
            found = [None] * K_m if whole is None or not len(olds) else _group_moments(
                a_all[:, olds].reshape(-1, a_all.shape[-1]),
                (np.concatenate([whole[0][sh], whole[0][px].mean(axis=0)]), whole[1]), K_m, rng_)
            for m_, f_ in enumerate(found):
                if f_ is None:
                    src[m_ * len(slot_rung) + j] = one[j]
                    continue
                c = whole[0].copy()                                 # the slot's centre moved by the group's collective mean
                c[sh] += f_[0][:len(sh)]
                c[px] += f_[0][len(sh):][None, :]
                src[m_ * len(slot_rung) + j] = ("moments", (np.clip(c, np.asarray(space["lo_w"], float), np.asarray(space["hi_w"], float)), f_[1]))
                n_own += 1
        rec["metrics_from_groups"] = n_own
        fb = [st["sources"][int(st["slot_of"][mp[int(r_)]]) + m_ * len(st["slot_rung"])] for m_ in range(K_m) for r_ in slot_rung]
    st["betas"] = new
    metrics = None                                                  # free the old metrics first (memory)
    metrics = _Metrics(space, s, new, np.tile(slot_rung, K_m), src, verbose=bool(verbose), fallback=fb)
    st["sources"], n_fb = metrics.sources, metrics.n_fallback
    st["slot_of"], st["slot_rung"] = slot_of, slot_rung
    rec.update(N_next=len(new), metric_fallbacks=n_fb, build_seconds=metrics.build_seconds)
    st["rounds"].append(rec)
    st["buf"] = None
    st["da"] = None                                                 # DA restarts after the next pilot
    st["sweep"] = 0
    st["round"] += 1
    if verbose:
        print(f"[nrpt] round {rec['round']}: N {N} -> {len(new)}, Lambda {Lam:.2f}, mean pair rejection "
              f"{np.mean(rej):.2f}, local acceptance {np.nanmean(acc):.2f}, metric fallbacks {n_fb}, builds "
              f"{metrics.build_seconds:.0f} s, transfers {rec['transfer_seconds']:.0f} s of {rec['seconds']:.0f} s")
    return st, metrics


def _time_lines(tb, label, N, B):
    """One line of a phase's cost per sweep by component (None when the phase has no timing record)."""
    if not tb or not tb.get("n"):
        return None
    n = tb["n"]
    parts = ", ".join(f"{k} {tb[k] / n:.2f}" for k in _TIME_KEYS)
    tot = sum(tb[k] for k in _TIME_KEYS) / n
    return (f"  {label:16s} {n:5d} sweeps, {tot:6.2f} s per sweep ({parts}); kernel calls {tb['calls'] / n:.1f} per "
            f"sweep, padded slots {tb['padded'] / max(tb['calls'] * B, 1):.1%}, lockstep {tb['lockstep'] / n:.2f}")


def nrpt_report(st, target=None, verbose=True):
    """Rounds table with each round's cost by phase (pilot / tuned half: kernel, reference draw, swaps, records,
    tuning, checkpoints; kernel calls, padding, lockstep) and the warmup / production split; production: round trips,
    swap rejection, per-rung acceptance probability, E[eps L] and expected squared jump, numerical reliability,
    cold-rung tau by three estimators (Geyer's initial monotone sequence, reversible kernels only; Tukey-Hanning
    spectral; batch means, both valid for nonreversible kernels) and ESS per total / production hour from the largest
    of the three. Older checkpoints without the timing / movement records report what they have. Returns a dict."""
    from .smc_mutation import tau_geyer_ims, tau_tukey_hanning
    B = int(st["settings"].get("batch_size", 16))
    out = {"rounds": [{k: r_.get(k) for k in ("round", "N", "Lambda", "N_next", "N_proposed", "metric_fallbacks",
                                              "build_seconds", "transfer_seconds", "seconds", "time", "frozen",
                                              "pilot_only", "sweeps")}
                      for r_ in st["rounds"]]}
    P = st.get("prod")
    warm_s = sum(float(r_["seconds"]) + float(r_["build_seconds"]) for r_ in st["rounds"])
    if P:                                       # exact: the total time when production started (all of warmup)
        warm_s = float(P["t0"])
    out["warmup_hours"] = warm_s / 3600
    if verbose:
        for r_ in out["rounds"]:
            nsw = r_.get("sweeps") or 2 ** int(r_["round"])
            if r_.get("pilot_only"):
                print(f"round {r_['round']:2d}: N {r_['N']:4d}, pilot half only ({nsw} sweeps, "
                      f"{r_['seconds'] / 60:.1f} min): ladder, metrics and steps frozen here; production follows "
                      f"(its Lambda below)")
            else:
                print(f"round {r_['round']:2d}: N {r_['N']:4d} -> {r_['N_next']:4d}, Lambda {r_['Lambda']:7.2f}, "
                      f"{nsw} sweeps, {r_['seconds'] / 60:6.1f} min (builds {r_['build_seconds'] / 60:.1f}, "
                      f"transfers {r_['transfer_seconds'] / 60:.1f}), metric fallbacks {r_['metric_fallbacks']}")
            tr_ = r_.get("time") or {}
            for ph in ("pilot", "tuned"):
                ln = _time_lines(tr_.get(ph), f"{ph} half", r_["N"], B)
                if ln:
                    print(ln)
            if tr_:
                acc_s = sum(tr_[ph][k] for ph in ("pilot", "tuned") for k in _TIME_KEYS)
                print(f"  {'unattributed':16s} {(r_['seconds'] - acc_s) / 60:.1f} min of the round's "
                      f"{r_['seconds'] / 60:.1f} (Python overhead, progress bar)")
        lr_ = st["rounds"][-1] if st["rounds"] else {}
        if lr_.get("da_eps") is not None:
            ratio = np.asarray(lr_["da_eps"])[1:] / np.asarray(lr_["da_eps0"])[1:]
            print(f"dual averaging (target {st['settings'].get('target_accept')}, {lr_['da_steps']} steps in the last "
                  f"round): frozen eps / pilot-selected eps per rung median {np.nanmedian(ratio):.2f}, range "
                  f"{np.nanmin(ratio):.2f}-{np.nanmax(ratio):.2f}; calibration-window acceptance probability median "
                  f"{np.nanmedian(np.asarray(lr_['acc_prob'])[1:]):.2f}")
        n_w = sum(r_.get("sweeps") or 2 ** int(r_["round"]) for r_ in st["rounds"])
        print(f"warmup: {n_w} sweeps, {out['warmup_hours']:.2f} h incl. builds (rounds' share: "
              + ", ".join(f"{r_['round']}: {(r_['seconds'] + r_['build_seconds']) / max(warm_s, 1e-9):.0%}"
                          for r_ in out["rounds"]) + "; per-round minutes before 2026-11-22 recorded 0 for rounds "
              "finished within one call)")
    ce = st.get("ceiling")
    if ce is not None:                                              # step ceiling (2026-12-18a, 20a)
        Nc = len(st["betas"])
        out["ceiling"] = {k: ce.get(k) for k in ("status", "eps_limit", "eps_cap", "eps_top", "mass_above_cap",
                                                 "pred_runaway", "pred_runaway_uncapped", "lanczos_unresolved")}
        out["validation"] = st.get("validation")
        out["calibration_warning"] = st.get("calibration_warning")
        if verbose:
            print(f"step ceiling ({ce.get('mode')}): {ce.get('n_states')} calibration states per rung, "
                  f"{ce.get('seconds', 0) / 60:.1f} min; per rung (1..{Nc - 1}):")
            print("  status        " + " ".join("ok" if x == "ok" else "UNRES" for x in ce["status"][1:]))
            print("  eps_limit     " + " ".join(f"{x:.3g}" for x in ce["eps_limit"][1:]))
            print("  eps_cap       " + " ".join(f"{x:.3g}" for x in ce["eps_cap"][1:]))
            print("  eps_top       " + " ".join(f"{x:.3g}" for x in ce["eps_top"][1:]))
            print("  mass above    " + " ".join(f"{x:.2f}" for x in ce["mass_above_cap"][1:]))
            print("  runaway pred  " + " ".join(f"{x:.2f}" for x in ce["pred_runaway"][1:]) + "  (uncapped: "
                  + " ".join(f"{x:.2f}" for x in ce["pred_runaway_uncapped"][1:]) + ")")
            bad = {k: ce["status"][k] for k in range(1, Nc) if ce["status"][k] != "ok"}
            if bad:
                print(f"  UNRESOLVED calibration: {bad}")
            if st.get("calibration_warning"):
                print(f"  calibration warnings (diagnostic continuation, not eligible for adoption): "
                      f"{st['calibration_warning']}")
            va = st.get("validation")
            if va is not None:
                ho = va.get("held_out") or {}
                print(f"  validation ({va['n']} sweeps, discarded; held-out fallback {ho.get('n', 0)} states per "
                      f"rung): {'pass' if va['pass_all'] else 'NOT PASSED'}")
                print("    held-out runaway " + " ".join(str(int(x)) for x in np.asarray(ho.get("k_runaway", []))[1:])
                      + f" of {ho.get('n', 0)}; calibration " + " ".join(str(int(x)) for x in ce["k_runaway"][1:])
                      + f" of {ce.get('n_cal')}")
                if va.get("final_runaway") is not None:
                    print("    final-transition runaways " + " ".join(str(int(x)) for x in np.asarray(va["final_runaway"])[1:])
                          + f" of {va['n']}")
                if va.get("retry_eligible") is not None:
                    keys_ = ("retry_eligible", "rescues_of_numerical_failures", "accepted_after_ordinary_rejection",
                             "failed_after_ordinary_rejection", "retry_inadmissible", "retry_energy_flag",
                             "ghost_inadmissible", "reverse_correction_expected_losses")
                    print("    retries in the window (summed over sweeps; rungs 1..): " + "; ".join(
                        f"{k_.replace('_', ' ')} " + " ".join(f"{x:.3g}" for x in np.asarray(va[k_], float)[1:])
                        for k_ in keys_))
                print("    verdict       " + " ".join(str(v_) for v_ in (va.get("verdict") or [])[1:])
                      + f"  (tolerable rate {va.get('max_runaway')}, {va.get('sigma')} sigma; a pass needs >= "
                      f"{va.get('min_transitions_for_pass')} runaway-free transitions)")
                print("    Fisher p vs calibration (diagnostic) "
                      + " ".join(f"{x:.2g}" for x in np.asarray(va.get("p_fisher", []), float)[1:]))
                for k_, cl in enumerate(ho.get("classes") or []):
                    if cl:
                        print(f"    rung {k_} held-out: " + "; ".join(
                            f"{lab} n {c_['n']}: runaway {c_['runaway']:.2f}, alpha {c_['alpha']:.2f}, movement "
                            f"{c_['movement']:.3g}, work {c_['work']:.0f}" for lab, c_ in cl.items() if c_["n"]))
                rs = {k_: r_ for k_, r_ in enumerate(va.get("reason", [])) if r_ and k_ > 0}
                if rs:
                    print(f"    reasons: {rs}")
        if P and P.get("r_elig"):
            el = np.stack(P["r_elig"]).astype(bool)
            n_el = el.sum(axis=0)

            def frac(key, inv=False):
                x = np.stack(P[key]).astype(bool)
                x = ~x if inv else x
                with np.errstate(invalid="ignore", divide="ignore"):
                    return np.where(n_el > 0, (x & el).sum(axis=0) / np.maximum(n_el, 1), np.nan)

            def masked_mean(key):
                x = np.stack(P[key]).astype(float)
                with np.errstate(over="ignore"):
                    v = np.where(el, np.exp(np.nan_to_num(x, nan=-np.inf)), 0.0)
                return np.where(n_el > 0, v.sum(axis=0) / np.maximum(n_el, 1), np.nan)

            def any_mean(x):
                x = np.asarray(x, float)
                return float(np.mean(x[np.isfinite(x)])) if np.isfinite(x).any() else float("nan")

            out["retry"] = {"eligible_rate": el.mean(axis=0), "eligible_count": n_el, "accepted": frac("r_take"),
                            "inadmissible": frac("r_adm", True), "energy_flag": frac("r_div"),
                            "ghost_inadmissible": frac("r_gadm", True), "ghost_energy_flag": frac("r_gdiv"),
                            "alpha2_mean": masked_mean("r_la2"), "alpha_ordinary_mean": masked_mean("r_lord")}
            tp = P.get("time") or {}
            out["retry"].update(steps_actual=tp.get("steps_retry", 0), steps_padded=tp.get("steps_retry_padded", 0),
                                calls=tp.get("retry_calls", 0))
            if verbose:
                rr = out["retry"]
                print(f"retries (production): eligible per sweep, mean over rungs {np.mean(rr['eligible_rate'][1:]):.3f} "
                      f"(cold rung {rr['eligible_rate'][-1]:.3f}); of eligible: accepted {any_mean(rr['accepted'][1:]):.2f}, "
                      f"retry inadmissible {any_mean(rr['inadmissible'][1:]):.2f}, retry energy flag "
                      f"{any_mean(rr['energy_flag'][1:]):.2f}, ghost inadmissible {any_mean(rr['ghost_inadmissible'][1:]):.2f}, "
                      f"ghost energy flag {any_mean(rr['ghost_energy_flag'][1:]):.2f}; mean alpha_2 "
                      f"{any_mean(rr['alpha2_mean'][1:]):.2f} vs ordinary retry acceptance "
                      f"{any_mean(rr['alpha_ordinary_mean'][1:]):.2f} (the gap: the reverse correction); retry steps "
                      f"actual {rr['steps_actual']} vs padded {rr['steps_padded']} in {rr['calls']} calls")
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
        x = (Vc if q == 0 else S[:, -1, q - 1]).astype(np.float64)
        tg, tth, tbm = tau_geyer_ims(x[None, :]), tau_tukey_hanning(x[None, :]), tau_batch_means(x)
        prof = tau_profile(x)                                       # batch-length profile (review 2026-12-17)
        fin = [t for t in (tg, tth, tbm, prof["tau_max"]) if np.isfinite(t) and t > 0]
        tmax = max(fin) if fin else np.nan
        ess = n / (2 * tmax) if np.isfinite(tmax) else np.nan
        taus[nm] = {"geyer": tg, "tukey_hanning": tth, "batch_means": tbm, "profile": prof,
                    "resolved": prof["resolved"], "ess": ess, "ess_per_hour": ess / hrs,
                    "ess_per_production_hour": ess / hrs_p}
    acc_r = np.mean(np.stack(P["acc"]), axis=0)
    so, sr = np.asarray(st["slot_of"]), np.asarray(st["slot_rung"])
    shared = [k for k in range(1, N) if np.sum(so == so[k]) > 1]
    if shared:                                                      # band edges vs middles (acceptance only)
        mid = [k for k in shared if sr[so[k]] == k]
        edge = [k for k in shared if sr[so[k]] != k]
        out["band_acceptance"] = {"middle": float(np.mean(acc_r[mid])), "edge": float(np.mean(acc_r[edge])),
                                  "n_slots": int(len(sr))}
    mean_T = [np.nan if d_ is None else float(d_["p"] @ (np.asarray(d_["eps"]) * np.asarray(d_["L"])))
              for d_ in st["dist"]]
    out.update(production_sweeps=n, total_hours=hrs, production_hours=hrs_p, round_trips=trips,
               cap_per_rung=np.mean(np.stack(P["cap"]), axis=0), Lambda=float(np.sum(rej)),
               rejection=rej, cold=taus, local_acceptance=acc_r,
               acc_prob=_mean_rows(P.get("accp", []), N), mean_T=np.asarray(mean_T),
               movement=_movement(P.get("accp", []), P.get("j2", []), N),
               energy_div=float(np.mean(np.stack(P["ediv"]))), cap=float(np.mean(np.stack(P["cap"]))),
               max_collisions_per_drift=int(np.max(np.stack(P["maxd"]))),
               transfer_hours=(st["transfer_seconds"] - P["transfer0"]) / 3600, production_time=P.get("time"))
    if P.get("origin"):
        out["origin_profile"] = origin_profile(st)
    if verbose:
        print(f"production {n} sweeps, N {N}, {hrs:.2f} h in all ({out['warmup_hours']:.2f} h warmup incl. builds, "
              f"{hrs_p:.2f} h production); round trips {trips} (counted within production); Lambda "
              f"{out['Lambda']:.2f}; pair rejection {np.round(rej, 2).tolist()}")
        if P.get("origin"):
            fin = np.asarray(P["origin"][-1], int)
            held = np.where(fin == 0)[0]
            where = (f" (rungs {held.min()}-{held.max()}, beta {st['betas'][held.min()]:.3g}-{st['betas'][held.max()]:.3g})"
                     if len(held) else "")
            print(f"lineage origins at the end of production: {int(np.sum(fin == 0))} rungs descend from the start "
                  f"(init_theta){where}, {int(np.sum(fin == 1))} from the initial reference draws, "
                  f"{int(np.sum(fin == 2))} from rung-0 draws made during the run (the start still answers the rungs "
                  f"it holds)")
        ln = _time_lines(P.get("time"), "production", N, B)
        if ln:
            print(ln)
            acc_s = sum(P["time"][k] for k in _TIME_KEYS)
            print(f"  {'unattributed':16s} {(hrs_p * 3600 - acc_s) / 60:.1f} min of production's {hrs_p * 60:.1f}")
        print(f"local acceptance (realised) {np.round(acc_r, 2).tolist()}")
        if P.get("accp"):
            print(f"acceptance probability {np.round(out['acc_prob'], 2).tolist()} (median over rungs "
                  f"{np.nanmedian(out['acc_prob'][1:]):.2f}; target {st['settings'].get('target_accept') or 'none'})")
            print(f"expected squared jump in z (acc_prob x jump2) {np.round(out['movement'], 3).tolist()}")
        print(f"E[eps L] of the frozen step distributions {np.round(out['mean_T'], 3).tolist()}")
        print(f"energy div {out['energy_div']:.2%}, cap {out['cap']:.2%}, max collisions per drift "
              f"{out['max_collisions_per_drift']}; metric transfers {out['transfer_hours']:.2f} h of production")
        print(f"cap rejections per rung {np.round(out['cap_per_rung'], 3).tolist()}")
        if out.get("band_acceptance"):
            ba = out["band_acceptance"]
            print(f"metric bands: {ba['n_slots']} slots; local acceptance at band middles {ba['middle']:.3f}, at "
                  f"band edges {ba['edge']:.3f} (lower at the edges would mean the shared metric fits them worse)")
        print(f"{'cold rung':22s} {'tau Geyer':>9s} {'tau TH':>7s} {'tau BM':>7s} {'tau prof':>8s} {'ESS':>7s} "
              f"{'ESS/h all':>10s} {'ESS/h prod':>11s}   (ESS from the largest tau; Geyer assumes reversibility; "
              f"'tau prof': the largest of the batch-length profile; '<' = still rising: sampling unresolved, the ESS "
              f"overstates the precision)")
        for nm, t in taus.items():
            pr = t["profile"]
            flag = " " if t["resolved"] else "<"
            print(f"{nm:22s} {t['geyer']:9.1f} {t['tukey_hanning']:7.1f} {t['batch_means']:7.1f} "
                  f"{pr['tau_max']:7.1f}{flag} {t['ess']:7.0f} {t['ess_per_hour']:10.2f} "
                  f"{t['ess_per_production_hour']:11.2f}")
        unres = [nm for nm, t in taus.items() if not t["resolved"]]
        if unres:
            print(f"[report] correlation time unresolved (still rising with the batch length) for: {', '.join(unres)}")
    return out


# ---------------------------------------------------------------------------
# after a run: split detection (lineages) and fixed-beta chains with the frozen production kernel
# (user 2026-11-23, options 1 and 2 of the TNG origin-memory finding; history)
# ---------------------------------------------------------------------------

def _band_sides(pos, a, b):
    """Per replica and sweep, the side of band [a, b] it was last on: -1 (rung <= a, the hot side), +1 (rung >= b),
    0 (not yet at either). ``pos`` (T, R): the rung of each replica. Returns (last side (T, R) int8, the number of
    traversals: changes of the last side between -1 and +1, all replicas)."""
    s = np.where(pos <= a, -1, np.where(pos >= b, 1, 0)).astype(np.int8)
    T = len(s)
    idx = np.maximum.accumulate(np.where(s != 0, np.arange(T)[:, None], -1), axis=0)
    last = np.where(idx >= 0, np.take_along_axis(s, np.maximum(idx, 0), axis=0), 0).astype(np.int8)
    return last, int(np.sum((last[1:] != last[:-1]) & (last[:-1] != 0)))


def _positions(rep):
    """(T, N) rung -> replica records to (T, R) replica -> rung."""
    return np.argsort(np.asarray(rep, np.int64), axis=1)


def _null_index_process(rep0, attempted, acc, rng):
    """The replica index process with state-INDEPENDENT swaps: the run's DEO pattern (``attempted`` (T, N-1)) and
    each pair accepted with its mean acceptance probability ``acc`` (N-1,). Returns rung -> replica records (T, N)."""
    T, N = attempted.shape[0], len(rep0)
    out = np.empty((T, N), np.int64)
    rep = np.asarray(rep0, np.int64).copy()
    out[0] = rep
    for t in range(1, T):
        ks = np.where(attempted[t] & (rng.uniform(size=N - 1) < acc))[0]       # one parity: disjoint pairs
        r = rep.copy()
        r[ks], r[ks + 1] = rep[ks + 1], rep[ks]
        rep = r
        out[t] = rep
    return out


def ladder_split(rep, swap, n_null=8, seed=0):
    """Fronts in a ladder from the run's own records, without labels: a band of rungs [a, b] that no replica
    traverses (from rung <= a to rung >= b or back) although state-independent swaps with the same pair acceptance
    would traverse it often. ``rep`` (T, N): rung -> replica after each sweep; ``swap`` (T, N-1): swap acceptance
    probabilities (NaN where not attempted), e.g. ``st["prod"]["rep"]`` / ``st["prod"]["swap"]``.

    The null is the independent-swap index process (history §3.5's null; Syed et al.'s round-trip model): same DEO
    pattern and initial arrangement, pair k accepted with its mean acceptance probability; ``n_null`` Monte Carlo
    replicates (a precision setting) give the expected number of traversals of every band. A traversal of [a, b]
    implies traversals of every sub-band, so the counts are monotone and a *minimal* zero band is one whose two
    immediate sub-bands are traversed. The null is optimistic (real transport is slower everywhere, TNG 2026-11-23:
    ~0.2-0.4 of it at width 14), so each band is also judged against the run's own baseline: the median observed /
    null ratio over all bands of its width. Returns ``{"obs", "null", "p0", "ratio"}`` ((N, N), entry [a, b] for
    a < b; p0 = exp(-null)), ``"baseline"`` (N,) by width, and ``"bands"``: the minimal zero bands with
    ``expected_rel`` = baseline x null and ``p_rel`` = exp(-expected_rel) (the Poisson chance of no traversal at the
    run's typical transport), sorted by p_rel. Reading is the user's (no threshold here); a band with a tiny p_rel is
    a front: the replicas on its two sides are separate lineages (:func:`lineage_sides`)."""
    rep = np.asarray(rep, np.int64)
    swap = np.asarray(swap, np.float64)
    T, N = rep.shape
    attempted = np.isfinite(swap)
    acc = np.nan_to_num(np.nanmean(np.where(attempted, swap, np.nan), axis=0), nan=0.0)

    def counts(rp):
        pos = _positions(rp)
        c = np.full((N, N), -1, np.int64)
        for a in range(N - 1):
            for b in range(a + 1, N):
                c[a, b] = _band_sides(pos, a, b)[1]
        return c

    obs = counts(rep)
    rng = np.random.default_rng([int(seed), _R_NULL])
    null = np.mean([counts(_null_index_process(rep[0], attempted, acc, rng)) for _ in range(int(n_null))], axis=0)
    p0 = np.where(obs >= 0, np.exp(-np.maximum(null, 0.0)), np.nan)
    # the run's own baseline (2026-11-23, TNG [F0b]): real transport is slower than the independent-swap null
    # everywhere, so each band is judged against the median observed / null ratio of all bands of its width
    ratio = np.where((obs >= 0) & (null > 0), obs / np.where(null > 0, null, 1.0), np.nan)
    baseline = np.full(N, np.nan)
    for w in range(1, N):
        r_w = np.array([ratio[a, a + w] for a in range(N - w)])
        if np.isfinite(r_w).any():
            baseline[w] = float(np.nanmedian(r_w))
    bands = []
    for a in range(N - 1):
        for b in range(a + 1, N):
            if obs[a, b] != 0:
                continue
            sub_hot = (b - 1 == a) or obs[a, b - 1] > 0
            sub_cold = (a + 1 == b) or obs[a + 1, b] > 0
            if sub_hot and sub_cold:
                m_rel = float(null[a, b] * baseline[b - a]) if np.isfinite(baseline[b - a]) else 0.0
                bands.append({"a": a, "b": b, "null": float(null[a, b]), "p0": float(p0[a, b]),
                              "baseline": float(baseline[b - a]), "expected_rel": m_rel, "p_rel": float(np.exp(-m_rel))})
    bands.sort(key=lambda d: d["p_rel"])
    return {"obs": obs, "null": null, "p0": p0, "ratio": ratio, "baseline": baseline, "bands": bands,
            "pair_acceptance": acc, "sweeps": T}


def lineage_sides(rep, a, b):
    """The lineage of every rung's state for the band [a, b]: -1 if the replica holding it was last on the hot side
    (rung <= a), +1 on the cold side (rung >= b), 0 not yet seen at either. Returns (T, N) by rung (and (T, R) by
    replica)."""
    rep = np.asarray(rep, np.int64)
    last, _ = _band_sides(_positions(rep), a, b)
    return np.take_along_axis(last, rep, axis=1), last


def _run_settings(st):
    fields = {f.name for f in dataclasses.fields(NRPTSettings)}
    return NRPTSettings(**{k: v for k, v in _with_defaults(st["settings"]).items() if k in fields})


def _kernel_digest(kernel):
    """A content hash of a rebuilt kernel (its metric moments and step distribution), for checkpoint signatures."""
    import hashlib
    h = hashlib.sha256()
    c, Ca = kernel["source"][1]
    for a in (c, Ca, kernel["dist"]["eps"], kernel["dist"]["L"], kernel["dist"]["p"]):
        h.update(np.ascontiguousarray(np.asarray(a, np.float64)).tobytes())
    h.update(f"{int(kernel['rung'])},{int(kernel['build_rung'])}".encode())
    return h.hexdigest()[:16]


def rebuild_rung_kernel(target, st, rung, states, theta0, n_pilot=None, seed=0, verbose=1, progress=True,
                        moments=None):
    """A rebuilt production kernel for rung ``rung`` of a FINISHED run ``st``: the run's own construction (kind,
    patch, pilot rule and settings, step_limit) with a different metric source. A diagnostic arm for
    :func:`run_fixed_beta` (``kernel=``), not a sampler setting (todo/qso_mock_cold_slow_mode.md, 2026-12-10).

    Metric: built at the beta the run built that rung's slot at (``st["slot_rung"]``: with banded slots the band's
    middle rung, otherwise the rung itself), so that only the source differs from the frozen kernel, from the
    uniform-weight moments of ``states`` (n, d), as a round's tuned-half moments are (e.g. the run's production states
    at that rung). Steps: a Buchholz pilot under the run's rules: eps ~
    U(0, eps_max), L ~ U{1..L_max} with the run's frozen ranges for that rung (``st["eps_max"]``, ``st["L_max"]``: the
    ranges its last pilot handed on), then ``pretune_update`` with the run's pilot settings. ``n_pilot`` draws, pooled
    over chains started at ``theta0`` (C, d) and advancing as in the run's pilot; default the run's last pilot length
    (2**n_rounds / 2 draws, one chain per rung there). The pilot's chain states are discarded (the comparison restarts
    from ``theta0``). Dual-averaging runs are refused (their eps comes from the tuned half, not reproduced here).
    Reproducibility: the pilot's (eps, L) draws and the metric moments are exact; the kernel outputs, and so the
    selection weights, only to float32 rounding (the device is not bitwise reproducible), so a second call gives another
    ``digest``. ``moments`` (2026-12-17): ``(c, C_a)`` (full centre (d,), collective covariance (k, k)) in place of
    ``states`` (then None), e.g. from a fixed-beta run's recorded summaries when its full states were not kept. Save the kernel once and reuse it: a :func:`run_fixed_beta` checkpoint resumes only with its kernel.
    Returns {"rung", "beta", "build_rung", "build_beta", "source": ("moments", (c, C_a)), "dist", "pilot": per-draw
    records, "eps_max",
    "L_max", "eps_max_next", "L_max_next", "build_seconds", "pilot_seconds", "digest"}."""
    from ..utils.progress import tqdm
    from .smc_mutation import _space, pretune_update, pilot_step_limit, limit_step_distribution
    s = _run_settings(st)
    if st.get("status") != "done":
        raise ValueError("rebuild_rung_kernel: needs a finished run")
    if s.dual_averaging:
        raise ValueError("rebuild_rung_kernel: Buchholz runs only (dual averaging calibrates eps in a tuned half)")
    rung = int(rung)
    if not 1 <= rung < len(st["betas"]):
        raise ValueError("rebuild_rung_kernel: rung in 1..N-1")
    theta0 = np.asarray(theta0, np.float32)
    if moments is not None:
        if states is not None:
            raise ValueError("rebuild_rung_kernel: states or moments, not both")
        if s.coordinates != "physical":
            raise ValueError("rebuild_rung_kernel: give states, not moments, for a run in declared coordinates")
        c_m, Ca_m = np.asarray(moments[0], np.float64).reshape(-1), np.asarray(moments[1], np.float64)
        if theta0.ndim != 2 or c_m.shape[0] != theta0.shape[1] or Ca_m.ndim != 2 or Ca_m.shape[0] != Ca_m.shape[1]:
            raise ValueError("rebuild_rung_kernel: moments (c (d,), C_a (k, k)) and theta0 (C, d)")
        src = ("moments", (c_m, 0.5 * (Ca_m + Ca_m.T)))
        n_states = None
    else:
        states = np.asarray(states, np.float64)
        if states.ndim != 2 or len(states) < 2 or theta0.ndim != 2 or states.shape[1] != theta0.shape[1]:
            raise ValueError("rebuild_rung_kernel: states (n >= 2, d) and theta0 (C, d)")
        src = ("states", states)
        n_states = len(states)
    ps = _pilot_settings()
    n_pil = int(n_pilot) if n_pilot is not None else s.round_sweeps(s.n_rounds) // 2
    if n_pil < 1:
        raise ValueError("rebuild_rung_kernel: n_pilot >= 1")
    space = _space(target, False, s.coordinates)
    kern, _ = _compiled(target, s, space)
    dtype = _float_dtype()
    B = int(s.batch_size)
    C = len(theta0)
    beta = float(st["betas"][rung])
    build_rung = int(st["slot_rung"][int(st["slot_of"][rung])])          # as the run built this rung's slot
    t0 = time.perf_counter()
    metrics = _Metrics(space, s, st["betas"], np.array([build_rung]), [src], verbose=bool(verbose))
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
    pil = {kk: np.concatenate(v)[:n_pil] for kk, v in rec.items()}     # sweep-major: the first n_pil draws
    try:
        dk, info = pretune_update(pil["eps"], pil["L"], pil["dH"], pil["acc"], pil["j2"], L_max, ps)
    except SMCStop:                                                     # as run_nrpt: every pilot score zero
        dk = {"eps": pil["eps"], "L": pil["L"].astype(int), "p": np.full(n_pil, 1.0 / n_pil)}
        info = {"eps_next": eps_max, "L_max_next": L_max}
    if s.step_limit == "pilot_divergence":
        try:
            eps_s = pilot_step_limit(pil["eps"], pil["ediv"].astype(bool))
        except SMCStop:
            eps_s = 0.5 * float(np.min(pil["eps"]))
        dk = limit_step_distribution(dk, eps_s)
    pilot_seconds = time.perf_counter() - t0
    kernel = {"rung": rung, "beta": beta, "build_rung": build_rung, "build_beta": float(st["betas"][build_rung]),
              "source": metrics.sources[0], "dist": dk, "pilot": pil,
              "eps_max": eps_max, "L_max": L_max, "eps_max_next": float(info["eps_next"]),
              "L_max_next": int(info["L_max_next"]), "build_seconds": build_seconds, "pilot_seconds": pilot_seconds,
              "n_pilot": n_pil, "n_states": n_states}
    kernel["digest"] = _kernel_digest(kernel)
    if verbose:
        p = np.asarray(dk["p"])
        print(f"[nrpt rebuilt] rung {rung} (beta {beta:.4g}): metric built at rung {build_rung} (beta "
              f"{st['betas'][build_rung]:.4g}, as the run's slot) from "
              f"{'given moments' if n_states is None else f'{n_states} states'} ({build_seconds:.0f} s); "
              f"pilot {n_pil} draws over {C} chains ({pilot_seconds:.0f} s), eps range {eps_max:.3g}, L range "
              f"{L_max}; selected E[eps] {p @ dk['eps']:.3g}, E[L] {p @ dk['L']:.1f}, E[eps L] "
              f"{p @ (dk['eps'] * dk['L']):.3g}; pilot acceptance {np.mean(np.clip(pil['acc'], 0, 1)):.2f}, "
              f"divergences {int(np.sum(pil['ediv']))}")
    return kernel


def run_fixed_beta(target, st, rungs, theta0, n_sweeps, seed=0, checkpoint_path=None, time_budget=None, verbose=1,
                   progress=True, stop_after_sweeps=None, kernel=None):
    """Chains at fixed rungs of a FINISHED NRPT run ``st``, each with exactly that rung's production kernel (its frozen
    metric slot, rebuilt from the stored moments as on resume, and its frozen (eps, L) distribution), without swaps.
    A diagnostic of the run's own kernel (e.g. does a state from one lineage persist or decay at a rung the other
    lineage holds), not a sampler. ``rungs`` (C,) rung indices >= 1, ``theta0`` (C, d) starts. Counter-based random
    streams (seed, sweep): a stopped call resumes exactly from ``checkpoint_path``. Per sweep: V, summaries,
    acceptance probability, energy divergences, cap / boundary rejections, (eps, L) and transitions per chain.
    ``stop_after_sweeps`` (testing) stops this call after that many sweeps.
    Extendable (user 2026-12-11: production must always be extendable): ``n_sweeps`` is not part of the checkpoint's
    identity. A checkpoint (finished or not) asked for more sweeps continues; the streams depend only on (seed, sweep),
    so a run extended from n to n' sweeps is the run of n' sweeps. Fewer than the sweeps already done is refused (read
    the first n from the record instead). Each change is logged in ``fx["length_changes"]``.
    ``kernel`` (2026-12-10): a :func:`rebuild_rung_kernel` result used instead of the frozen kernel (every chain at
    its rung). The random streams do not depend on the kernel: the same seed gives both arms common random numbers.
    Returns the record dict (``status`` "done" / "stopped")."""
    from ..utils.progress import tqdm
    from .smc_mutation import _space
    s = _run_settings(st)
    if st.get("status") != "done":
        raise ValueError("run_fixed_beta: needs a finished run (frozen production kernel)")
    if int(s.n_metrics) > 1 and kernel is None:
        raise ValueError("run_fixed_beta: a run with several metrics per slot has no single frozen kernel per rung")
    rungs = np.asarray(rungs, int)
    theta0 = np.asarray(theta0, np.float32)
    if rungs.ndim != 1 or len(rungs) != len(theta0) or rungs.min() < 1 or rungs.max() >= len(st["betas"]):
        raise ValueError("run_fixed_beta: rungs (C,) in 1..N-1 and theta0 (C, d)")
    if kernel is not None and np.any(rungs != int(kernel["rung"])):
        raise ValueError(f"run_fixed_beta: the rebuilt kernel is for rung {kernel['rung']} only")
    if kernel is not None and _kernel_digest(kernel) != kernel["digest"]:
        raise ValueError("run_fixed_beta: the kernel's contents differ from its digest")
    space = _space(target, False, s.coordinates)
    kern, V_fn = _compiled(target, s, space)
    dtype = _float_dtype()
    B = int(s.batch_size)
    C = len(rungs)
    betas = np.asarray(st["betas"], np.float64)
    n_sweeps = int(n_sweeps)
    # the checkpoint's identity: rungs, seed, starts (and the kernel); not the length (extendable, 2026-12-11)
    sig = (rungs.tolist(), int(seed), float(np.sum(theta0, dtype=np.float64)))
    if kernel is not None:
        sig = sig + (kernel["digest"],)
    fx = None
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        fx = load_checkpoint(checkpoint_path)
        old_sig = tuple(fx.get("signature") or ())
        if "n_sweeps" not in fx and len(old_sig) >= 3:              # before 2026-12-11: the length was in the signature
            fx["n_sweeps"] = int(old_sig[2])
            old_sig = old_sig[:2] + old_sig[3:]
            fx["signature"] = old_sig
        if old_sig != sig:
            raise SMCStop("run_fixed_beta checkpoint: rungs, seed, starts or kernel differ")
        if n_sweeps < int(fx["sweep"]):
            raise ValueError(f"run_fixed_beta: n_sweeps {n_sweeps} is below the {int(fx['sweep'])} sweeps already done "
                             "(read the first sweeps from the record instead)")
        if n_sweeps != int(fx["n_sweeps"]):
            fx.setdefault("length_changes", []).append({"old": int(fx["n_sweeps"]), "new": n_sweeps,
                                                        "sweep": int(fx["sweep"])})
            if verbose:
                print(f"[nrpt fixed-beta] length {fx['n_sweeps']} -> {n_sweeps} sweeps ({int(fx['sweep'])} done)")
            fx["n_sweeps"] = n_sweeps
        if int(fx["sweep"]) >= n_sweeps:
            fx["status"] = "done"
            return fx
    if fx is None:
        fx = {"version": VERSION, "signature": sig, "n_sweeps": n_sweeps, "rungs": rungs, "betas": betas[rungs],
              "theta0": theta0.copy(), "theta": theta0.copy(), "V": _V_batched(V_fn, theta0, B, dtype), "sweep": 0,
              "status": "running", "seconds": 0.0, "rec": {"V": [], "S": [], "accp": [], "ediv": []}}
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
    for kk in ("cap", "eps", "L", "ntr"):                              # added 2026-12-10 (older records lack them)
        fx["rec"].setdefault(kk, [])
    t0 = time.time()
    deadline = None if time_budget is None else t0 + float(time_budget)
    bar = tqdm(total=int(n_sweeps), initial=fx["sweep"], desc="[nrpt fixed-beta]") if progress else None
    n_call = 0
    while fx["sweep"] < int(n_sweeps):
        if (deadline is not None and time.time() > deadline) or (
                stop_after_sweeps is not None and n_call >= int(stop_after_sweeps)):
            break
        n_call += 1
        j = fx["sweep"]
        rng = np.random.default_rng([int(s.seed), _R_FIXED, int(seed), j])
        eps, L = np.zeros(C), np.ones(C, int)
        for c, k in enumerate(rungs):
            dk = dists[k]
            i = rng.choice(len(dk["p"]), p=dk["p"])
            eps[c], L[c] = dk["eps"][i], dk["L"][i]
        keys = _keys(s, (_R_FIXED, int(seed), j), C)
        order = np.argsort(L, kind="stable")
        out_all = None
        th = fx["theta"]
        for b0 in range(0, C, B):
            ks = order[b0:b0 + B]
            nb = len(ks)
            pad = np.concatenate([ks, np.repeat(ks[-1:], B - nb)])
            Md, cd = metrics.get(slots[pad])
            out = kern(keys[pad], jnp.asarray(th[pad], dtype), jnp.asarray(eps[pad], dtype),
                       jnp.asarray(L[pad], jnp.int32), jnp.int32(int(L[pad].max())),
                       jnp.asarray(betas[rungs[pad]], dtype), Md, cd, jnp.zeros(1, dtype))
            out = [np.asarray(o)[:nb] for o in out]
            if out_all is None:
                out_all = [np.zeros((C,) + o.shape[1:], o.dtype) for o in out]
            for q, o in enumerate(out):
                out_all[q][ks] = o
        fx["theta"] = out_all[0].astype(np.float32)
        fx["V"] = out_all[1].astype(np.float64)
        fx["rec"]["V"].append(fx["V"].copy())
        fx["rec"]["S"].append(_summaries(target, fx["theta"]).astype(np.float32))
        fx["rec"]["accp"].append(np.clip(out_all[3].astype(np.float32), 0.0, 1.0))
        fx["rec"]["ediv"].append(_ediv(out_all, s))
        fx["rec"]["cap"].append(out_all[10].astype(bool))
        fx["rec"]["eps"].append(eps.astype(np.float32))
        fx["rec"]["L"].append(L.astype(np.int32))
        fx["rec"]["ntr"].append(np.asarray(out_all[12], np.int32).copy() if s.fill else np.ones(C, np.int32))
        fx["sweep"] = j + 1
        if bar is not None:
            bar.update(1)
        if checkpoint_path is not None and fx["sweep"] % int(s.checkpoint_every) == 0:
            fx["seconds"] += time.time() - t0
            t0 = time.time()
            _save(checkpoint_path, fx)
    if bar is not None:
        bar.close()
    fx["seconds"] += time.time() - t0
    fx["status"] = "done" if fx["sweep"] >= int(n_sweeps) else "stopped"
    _save(checkpoint_path, fx)
    return fx
