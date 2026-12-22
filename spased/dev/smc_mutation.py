"""
smc_mutation.py -- standalone waste-free SMC with adaptive HMC (development).

Design: ``todo/smc_standalone_design.md`` (revision 3, 2026-11-17). No replica-exchange driver, no ladder
warmup, no settings borrowed from another run: the sampler needs only the target (pipeline stages 1-3 for a
scene). The default is the published baseline:

- **Population:** Dau & Chopin (2022), waste-free SMC, Algorithm 2: M seeds by multinomial selection from the
  weighted population; each seed starts a chain; the seed and its P - 1 post-sweep states (P counts the seed)
  form the next population with equal weights.
- **Chain length:** Dau & Chopin §4.4: start every stage at P0 and double P until P > kappa * tau, where
  tau = v_inf / (2 Var) of V (equivalent to phi = log G) from the stage's own M chains, estimated with the M-chain
  autocovariances and Geyer's initial monotone sequence (§4.3; valid for reversible kernels).
- **Temperatures:** the next beta solves ESS(incremental weights) = alpha N (adaptive tempering as in the
  ``particles`` library; incoming weights are equal after every waste-free move, so CESS gives the same beta).
- **Mutation:** one HMC transition per sweep (fresh momentum, L leapfrog steps, Metropolis correction) with
  Buchholz, Chopin & Jacob (2021) pretuning, Algorithm 6, following the authors' code (``hsmc``,
  ``functions_smc_help.py``) where the paper is ambiguous: a discarded pilot transition per seed with
  eps ~ U[0, eps*] and L ~ U{1..L_max}; median regression without intercept of |dE| on eps^2 and
  eps* = max(sqrt(|log a*| / b), largest pilot eps with |dE| < |log a*|); score = Mahalanobis jump of the
  *proposal* x min(1, exp(-dH)) / L; the stage's (eps, L) distribution is categorical over the pilot values with
  probabilities proportional to the score (no jitter); L_max +-step when the resampled mass at L_max is above /
  below the two fractions. Inverse mass matrix = diagonal of the weighted particle covariance (Buchholz Eq. 4; in
  ``hsmc`` momentum ~ N(0, C^-1) and the position update uses C), estimated from the weighted population before
  selection in the band's coordinates.

HMC with momentum refresh and (eps, L) drawn independently of the state is reversible, so the default estimator
and the P rule apply as published. Fixed reparameterizations (a scene's preconditioner bands: amplitude map,
Gauss-Newton blocks, coarse correction) only change coordinates; the Jacobian is in the band's density.

**Extensions behind switches (off by default; design §4):** ``metric="structured"`` (diagonal + low rank from
positions and gradients, :func:`spased.dev.regional.jax_pt._fit_metric`), ``slices=True`` (collective slice sweep after
each HMC transition: the composition is invariant but nonreversible, so it requires ``variance="tukey_hanning"``),
``seed_selection="systematic"``, a fixed chain length, fixed (eps, L). Runs with any non-default switch are
extensions, never the baseline (``SMCSettings.is_baseline``).

Adaptive SMC: every kernel is pi_beta-invariant given its settings, but the settings are learned from the same
particles; the justification is asymptotic (Beskos, Jasra, Kantas & Thiery 2016), not finite-population exact.

Resume: the checkpoint holds the complete state; every random draw derives from (seed, stage, purpose, index),
so a resumed run in a fresh process repeats the uninterrupted one exactly in the same numerical environment.

Entry points: :class:`SMCSettings`, :func:`make_target` (any target from functions), :func:`scene_target`
(a :class:`~spased.models.Model` scene), :func:`run_smc`, :func:`final_population`, and the estimators
:func:`mchain_autocovariance`, :func:`tau_geyer_ims`, :func:`tau_tukey_hanning`.
"""

import dataclasses
import os
import pickle
import time
from typing import Optional, Union

import numpy as np
import jax
import jax.numpy as jnp

from ..utils.jax_dtype import float_dtype as _float_dtype
from .jax_smc2 import SMCStop, next_beta, reweight, multinomial_resample, systematic_resample
from . import physical_kernel as pk
from . import physical_kernel
from .physical_kernel import reflect_drift, affine_reflect_drift, affine_dense_covariance

__all__ = ["SMCSettings", "make_target", "scene_target", "run_smc", "final_population", "reflect_drift",
           "affine_reflect_drift", "affine_dense_covariance", "physical_kernel",
           "load_checkpoint", "mchain_autocovariance", "tau_geyer_ims", "tau_tukey_hanning",
           "median_regression_slope", "pretune_update", "pilot_step_limit", "limit_step_distribution",
           "replay_stage", "ALGORITHM_VERSION"]

ALGORITHM_VERSION = "2026-11-23a"   # pooled autocovariance divided by M P (Dau & Chopin §4.3); was M (P - k)

_SWITCHES = {"metric": ("diagonal", "structured", "collective", "affine_dense", "affine_scalable"),
             "variance": ("geyer_ims", "tukey_hanning"),
             "pretuning": ("buchholz_pr", "fixed"),
             "seed_selection": ("multinomial", "systematic"),
             "chain_length_monitor": ("V", "V+collective", "V+collective+regions"),
             "independence": ("off", "always", "until_zero"),
             "coordinates": ("sampler", "physical_reflective"),
             "step_limit": ("off", "pilot_divergence"),
             "shear_strength": ("full", "per_pixel", "pooled")}

# purposes of the counter-based random streams (seed, stage, purpose, index)
_R_INIT, _R_SELECT, _R_PILOT, _R_PILOT_KEY, _R_SWEEP, _R_SWEEP_KEY, _R_INDEP, _R_ORDER, _R_SLICE_KEY = range(9)


# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class SMCSettings:
    """Settings of :func:`run_smc` (the future ``smc`` section of the sampling config).

    Defaults and their sources (design §6): ``ess_target`` 0.5 (``particles`` ``AdaptiveTempering(ESSrmin=0.5)``;
    Buchholz et al.'s runs used 0.99); ``n_seeds`` 256 (this project: the SMC-T toy and the AGN screens; a
    cost/diversity choice); ``initial_chain_length`` 10 (``particles`` default ``len_chain``); ``kappa`` 5
    (Dau & Chopin §4.4); ``initial_draws`` M x P0 (Dau & Chopin Algorithm 2); ``epsilon_initial`` 0.1,
    ``target_acceptance`` 0.9 (Buchholz et al. paper and code); ``L_max_initial`` 100 (paper), ``L_max_step`` 5 and
    the fractions 0.1 / 0.05 (``hsmc`` code); ``divergence_threshold`` 1000 (BlackJAX convention, recorded only);
    ``batch_size`` 16 (GPU memory; hardware). Structured-metric numbers (16, 2, 30, 5) are the project's NRPT
    config values and need confirmation before that switch is used.
    """

    # population and tempering
    n_seeds: int = 256
    ess_target: float = 0.5
    beta_end: float = 1.0
    initial_draws: Optional[int] = None
    seed_selection: str = "multinomial"
    # chain length (Dau & Chopin 2022, §4.4)
    chain_length: Union[str, int] = "dau_chopin"
    initial_chain_length: int = 10
    kappa: float = 5.0
    variance: str = "geyer_ims"
    chain_length_monitor: str = "V"
    max_chain_length: Optional[int] = None
    # HMC pretuning (Buchholz, Chopin & Jacob 2021, Algorithm 6; hsmc code)
    pretuning: str = "buchholz_pr"
    epsilon_initial: float = 0.1
    target_acceptance: float = 0.9
    L_max_initial: int = 100
    L_max_step: int = 5
    L_max_upper_fraction: float = 0.1
    L_max_lower_fraction: float = 0.05
    fixed_epsilon: Optional[float] = None
    fixed_L: Optional[int] = None
    # extensions (off by default)
    metric: str = "diagonal"
    slices: bool = False
    # independence proposals from the exact reference q (extension; added 2026-11-17 after the near-prior stages
    # needed P 320-640): "off"; "always"; "until_zero" (switched off for the rest of the run after a stage in which
    # no proposal was accepted -- a rule without a tunable number, but a choice for the user to confirm)
    independence: str = "off"
    # slice moves along the galaxy-wide subspace in physical coordinates (extension; added 2026-11-17 after the
    # collective run's dust2 level kept tau 30-45 at every beta): per stage, the principal axes of the weighted
    # population's covariance of the collective coordinates, each scaled by the population sd along it (width 1 in
    # those units, a run-derived scale); Neal's stepping-out (at most ``collective_slice_max_steps`` widths; 8 is
    # the project's earlier slice default, to be confirmed) and shrinkage. Random axis order per sweep.
    collective_slices: bool = False
    collective_slice_max_steps: int = 8
    # coordinates of the HMC transition (extension; added 2026-11-17): "sampler" = the preconditioner bands'
    # unconstrained coordinates (bijections + amplitude map, with their log-Jacobians); "physical_reflective" =
    # physical theta with Buchholz's diagonal metric (per-coordinate scale from the weighted population) and exact
    # reflections at the prior box (Neal 2011, sec. 5.1): no Jacobian terms (the toy's energy limit came entirely
    # from them, history 2026-11-17)
    coordinates: str = "sampler"
    # step_limit (extension; added 2026-11-17 after the toy's fixed-beta test [S6]: steps limited to the pilot's
    # largest stable step gave 1.3-2.1x ESS/s on every monitored function at equal wall time): "off"; or
    # "pilot_divergence": per stage, eps_s = the largest pilot step below the smallest pilot step with an energy
    # divergence (cap rejections excluded), from that stage's own pilot (one transition per seed); every (eps, L) of
    # the stage's distribution keeps its integration time T = eps L with L' = ceil(T / min(eps, eps_s)),
    # eps' = T / L'. Inert when the pilot has no energy divergence; the run stops (incomplete calibration) when the
    # smallest pilot step diverged. An empirical limit, not a stability guarantee. The published tuning's eps* and
    # L_max updates for the next stage are unchanged. Not published: Buchholz et al. learn (eps, L) from the
    # population; this limiting rule is ours.
    step_limit: str = "off"
    # metric="affine_dense" (physical coordinates only; VALIDATION ONLY, never a pipeline option -- refused above
    # dense_max_ndim): theta = c + A z with A A^T = Sigma, Sigma^{-1} ~ Q (continuity, exact) + beta G (Gauss-Newton at
    # the population mean) on the complement of the collective subspace, and the population covariance on that
    # subspace (constant modes, shared parameters); reflections at the axis-aligned box with the metric
    # (earliest collision, repeated). max_collisions: None (no cap, the reference; counts are reported), an int, or
    # "ndim" (the number of free parameters): a cap per drift beyond which the whole proposal is rejected (exact: the
    # admissible set is reversal-invariant). "ndim" is a provisional runtime safeguard chosen as a cost limit
    # (2026-11-17, after a toy sweep stalled on three chains needing 7e3-1e5+ collisions), not a derived threshold;
    # cap rejections are reported separately. dense_max_ndim: memory / time guard of the dense validation metric.
    max_collisions: Optional[Union[int, str]] = None
    # amplitude_shear (extension; added 2026-11-17 after the toy's shear pre-check): with metric="affine_dense",
    # the kernel moves in w = theta except, for each declared log10 amplitude, u = m + g(phi) (g = log10 of the
    # component's noise-weighted flux response at a fixed amplitude: unit Jacobian, explicit inverse), so the
    # mass normalization follows the flux when the SFH, dust or metallicity change; amplitude bounds become curved
    # walls, enforced by rejecting the whole proposal (reversal-invariant). Shared kernel: spased.dev.physical_kernel
    # (design todo/physical_kernel.md).
    amplitude_shear: bool = False
    # shear_strength (extension, 2026-11-18; design todo/physical_kernel.md § Stage-adaptive shear strength, reviewed):
    # "full" (the shear above, s = 1), or a strength s fixed per stage from the weighted pre-selection population,
    # u = m + s g(phi): "per_pixel" s_e = -Cov(m_e, g_e) / Var(g_e) per amplitude entry, "pooled" one s per amplitude
    # field (summed moments). Var(g_e) unresolved in float32 -> s_e = 0; no clipping (any fixed s is exact). After TNG
    # stage 1: the full shear's coupling slowed the prior-dominated levels 20-50x (history). The amplitude walls
    # keep the rejection rule (review). s is the kernel's strength argument, stored with the metric and in replay
    # records; its diagnostics (quantiles, neighbour differences, root-family split halves) go to the stage record.
    shear_strength: str = "full"
    dense_max_ndim: int = 2000
    # metric="affine_scalable" (extension, 2026-11-18; design todo/physical_kernel.md § Scalable metric): the
    # structured, exactly invertible form of the affine metric for large grids (spased.dev.scalable_metric):
    # scalable_kind "m1" (per-pixel blocks + the exact coarse level of scalable_patch x scalable_patch cells; leading
    # after the toy geometry, review 2026-11-18), "b0" (DCT benchmark) or "m2" (CDF 5/3 lifting; parked); the
    # completion, collective correction and collective decoupling always on (the regression was the toy's dominant
    # error). scalable_patch 2: the finest aggregation (larger only for memory: a cost setting). The decoupling's CG
    # stops at the float32 floor (default rule, user 2026-11-18).
    scalable_kind: str = "m1"
    scalable_patch: int = 2
    # replay_dir (tests and development runs only, user 2026-11-18; never in the pipeline): a directory receiving one
    # stage_NNN.npz per committed stage with what replays its chains exactly (seed states, the metric or, for
    # affine_scalable, its build moments, the step distribution, beta, P): replay_stage(). Off when None.
    replay_dir: Optional[str] = None
    metric_rank: int = 16
    metric_cutoff: float = 2.0
    metric_max_stretch: float = 30.0
    metric_shrinkage: float = 5.0
    # numerics and randomness
    batch_size: int = 16
    divergence_threshold: float = 1000.0
    seed: int = 0

    def __post_init__(self):
        for k, allowed in _SWITCHES.items():
            if getattr(self, k) not in allowed:
                raise ValueError(f"{k}={getattr(self, k)!r}: one of {allowed}")
        if self.coordinates == "physical_reflective" and (
                self.metric not in ("diagonal", "affine_dense", "affine_scalable") or self.slices):
            raise ValueError("coordinates='physical_reflective' supports metric='diagonal', 'affine_dense' or "
                             "'affine_scalable' and no radial slices; collective slices and independence proposals "
                             "are allowed")
        if self.max_collisions is not None and not (self.max_collisions == "ndim" or (
                not isinstance(self.max_collisions, str) and int(self.max_collisions) >= 0)):
            raise ValueError("max_collisions: None, 'ndim' or an int >= 0")
        if self.step_limit != "off" and self.pretuning != "buchholz_pr":
            raise ValueError("step_limit needs pretuning='buchholz_pr' (it limits the pilot-derived distribution)")
        if self.shear_strength != "full" and not self.amplitude_shear:
            raise ValueError("shear_strength other than 'full' needs amplitude_shear=True")
        if self.amplitude_shear and self.metric not in ("affine_dense", "affine_scalable"):
            raise ValueError("amplitude_shear needs metric='affine_dense' or 'affine_scalable' "
                             "(coordinates='physical_reflective')")
        if self.metric in ("affine_dense", "affine_scalable") and self.coordinates != "physical_reflective":
            raise ValueError(f"metric={self.metric!r} needs coordinates='physical_reflective'")
        if self.scalable_kind not in ("m1", "m2", "b0") or int(self.scalable_patch) < 1:
            raise ValueError("scalable_kind: 'm1', 'm2' or 'b0'; scalable_patch >= 1")
        if self.slices and self.variance != "tukey_hanning":
            raise ValueError("slices=True makes the mutation kernel nonreversible: Geyer's estimator does not apply; "
                             "set variance='tukey_hanning' (design §4)")
        if self.variance == "tukey_hanning":
            import warnings
            warnings.warn("variance='tukey_hanning' with bandwidth floor(sqrt(P)) cannot report tau above ~1.5 at "
                          "P = 10 (observed 2026-11-17: the P rule could not see slow mixing); not for production use",
                          stacklevel=2)
        if not (isinstance(self.chain_length, str) and self.chain_length == "dau_chopin"):
            if isinstance(self.chain_length, str) or int(self.chain_length) < 2:
                raise ValueError("chain_length: 'dau_chopin' or a fixed int P >= 2 (P counts the seed)")
        if int(self.initial_chain_length) < 2:
            raise ValueError("initial_chain_length must be >= 2 (P counts the seed; tau needs >= 2 states)")
        if self.pretuning == "fixed" and (self.fixed_epsilon is None or self.fixed_L is None
                                          or self.fixed_epsilon <= 0 or int(self.fixed_L) < 1):
            raise ValueError("pretuning='fixed' needs fixed_epsilon > 0 and fixed_L >= 1")
        if not 0.0 < self.ess_target < 1.0:
            raise ValueError("ess_target must lie in (0, 1)")
        if not 0.0 < self.target_acceptance < 1.0:
            raise ValueError("target_acceptance must lie in (0, 1)")
        if int(self.n_seeds) < 2 or self.kappa <= 0 or self.epsilon_initial <= 0 or int(self.L_max_initial) < 1:
            raise ValueError("n_seeds >= 2, kappa > 0, epsilon_initial > 0 and L_max_initial >= 1 are required")
        if self.max_chain_length is not None and int(self.max_chain_length) < self.p0:
            raise ValueError("max_chain_length is below the initial chain length")

    @property
    def p0(self):
        """Chain length of a stage's first block (P counts the seed)."""
        return int(self.chain_length) if self.fixed_P else int(self.initial_chain_length)

    @property
    def fixed_P(self):
        return not (isinstance(self.chain_length, str) and self.chain_length == "dau_chopin")

    @property
    def n_initial(self):
        return int(self.initial_draws) if self.initial_draws is not None else int(self.n_seeds) * self.p0

    @property
    def is_baseline(self):
        """True when every switch is at its published-baseline value (design §4)."""
        return (self.metric == "diagonal" and not self.slices and self.variance == "geyer_ims"
                and self.pretuning == "buchholz_pr" and not self.fixed_P
                and self.seed_selection == "multinomial" and self.chain_length_monitor == "V"
                and self.independence == "off" and not self.collective_slices
                and self.coordinates == "sampler" and self.step_limit == "off")

    def to_dict(self):
        return dataclasses.asdict(self)

    def matches(self, stored):
        """True when ``stored`` (a checkpoint's settings) equals these settings; a key missing from ``stored``
        (written before that setting existed) matches when this value is its default."""
        cur = self.to_dict()
        defaults = SMCSettings().to_dict()
        if set(stored) - set(cur):
            return False
        return all(stored[k] == v if k in stored else v == defaults[k] for k, v in cur.items())


# ---------------------------------------------------------------------------
# estimators (host, float64)
# ---------------------------------------------------------------------------

def mchain_autocovariance(X):
    """Autocovariances ``gamma_k``, k = 0..P-1, pooled over M chains ``X`` ``(M, P)`` around the overall mean
    (Dau & Chopin 2022, §4.3, as displayed there): ``gamma_k = sum_m sum_t xc[m, t] xc[m, t + k] / (M P)``.
    (Before ALGORITHM_VERSION 2026-11-23a this divided by M (P - k), a deviation from the paper; corrected
    2026-11-23 after checking the paper's formula.)"""
    X = np.asarray(X, dtype=np.float64)
    M, P = X.shape
    xc = X - X.mean()
    n = 1 << int(np.ceil(np.log2(2 * P)))
    f = np.fft.rfft(xc, n=n, axis=1)
    acf = np.fft.irfft(f * np.conj(f), n=n, axis=1)[:, :P].sum(axis=0)
    return acf / (M * P)


def _tau(v, gamma0):
    if not (np.isfinite(v) and np.isfinite(gamma0)) or gamma0 <= 0 or v <= 0:
        return np.nan
    return float(v / (2.0 * gamma0))


def tau_geyer_ims(X):
    """Dau & Chopin's autocorrelation time ``tau = v_inf / (2 Var)`` of chains ``X`` ``(M, P)``, with v_inf from
    Geyer's (1992) initial monotone sequence on the pooled autocovariances (reversible kernels). With this
    convention an uncorrelated chain has tau = 1/2. NaN when undefined (constant statistic, non-positive
    estimate)."""
    g = mchain_autocovariance(X)
    n = len(g) // 2
    if n < 1:
        return np.nan
    G = g[0:2 * n:2] + g[1:2 * n:2]
    bad = np.flatnonzero(G <= 0)
    m = int(bad[0]) if bad.size else n
    if m == 0:
        return np.nan
    G = np.minimum.accumulate(G[:m])
    return _tau(-g[0] + 2.0 * G.sum(), g[0])


def tau_tukey_hanning(X):
    """Spectral (Tukey-Hanning window) version of :func:`tau_geyer_ims` for nonreversible kernels (Flegal & Jones
    2010), bandwidth ``b = floor(sqrt(P))`` (their n^(1/2) rule applied to the chain length). Extension; its
    calibration must be validated before it controls P (design §4)."""
    g = mchain_autocovariance(X)
    P = len(g)
    b = max(1, int(np.floor(np.sqrt(P))))
    k = np.arange(1, min(b, P))
    w = 0.5 * (1.0 + np.cos(np.pi * k / b))
    return _tau(g[0] + 2.0 * np.sum(w * g[k]), g[0])


def median_regression_slope(x, y):
    """Slope b of the median (least absolute deviation) regression ``y ~ b x`` without intercept, x >= 0: the
    weighted median of ``y / x`` with weights ``x`` (rows with x = 0 carry no information)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = (x > 0) & np.isfinite(y)
    if not ok.any():
        return np.nan
    r, w = y[ok] / x[ok], x[ok]
    o = np.argsort(r)
    c = np.cumsum(w[o])
    return float(r[o][np.searchsorted(c, 0.5 * c[-1])])


def pretune_update(eps, L, dH, acc_prob, jump2, L_max, s):
    """Buchholz et al. (2021) Algorithm 6 from one pilot transition per particle (``hsmc`` details): returns
    ``(dist, info)`` with the stage's categorical (eps, L) distribution ``dist = {"eps", "L", "p"}``, the next
    eps* and L_max in ``info``. Raises :class:`SMCStop` when every score is zero or non-finite."""
    eps, L = np.asarray(eps, float), np.asarray(L, int)
    target = abs(np.log(s.target_acceptance))
    absE = np.where(np.isfinite(dH), np.abs(dH), 1e6)
    absE = np.clip(absE, 0.0, 1e6)
    b = median_regression_slope(eps ** 2, absE)
    eps_reg = float(np.sqrt(target / b)) if np.isfinite(b) and b > 0 else np.inf
    below = absE < target
    eps_emp = float(eps[below].max()) if below.any() else float(eps.max())
    eps_next = max(eps_reg, eps_emp) if np.isfinite(eps_reg) else eps_emp
    with np.errstate(invalid="ignore", over="ignore"):              # inf jump x zero acceptance -> score 0
        score = np.asarray(jump2, float) * np.clip(np.asarray(acc_prob, float), 0.0, 1.0) / L
    score = np.where(np.isfinite(score) & (score > 0), score, 0.0)
    tot = score.sum()
    if not tot > 0:
        raise SMCStop("pretuning failed: every pilot score is zero or non-finite (incomplete calibration)")
    p = score / tot
    at_max = float(p[L == L_max].sum())
    L_next = int(L_max)
    if at_max > s.L_max_upper_fraction:
        L_next = L_max + int(s.L_max_step)
    elif at_max < s.L_max_lower_fraction and L_max - int(s.L_max_step) >= 1:
        L_next = L_max - int(s.L_max_step)
    info = {"slope": b, "eps_regression": eps_reg, "eps_empirical": eps_emp, "eps_next": float(eps_next),
            "L_max": int(L_max), "L_max_next": L_next, "mass_at_L_max": at_max,
            "pilot_acceptance": float(np.mean(np.clip(acc_prob, 0, 1))),
            "pilot_zero_scores": int(np.sum(score == 0)),
            "selected_mean_eps": float(p @ eps), "selected_mean_L": float(p @ L)}
    return {"eps": eps, "L": L, "p": p}, info


def pilot_step_limit(eps, energy_divergent):
    """``step_limit="pilot_divergence"``: the largest pilot step below the smallest pilot step whose transition had
    an energy divergence. None when no pilot transition diverged (the rule is inert). Raises :class:`SMCStop` when
    the smallest pilot step diverged (no smaller observed step: incomplete calibration, no fallback)."""
    eps = np.asarray(eps, float)
    div = np.asarray(energy_divergent, bool)
    if not div.any():
        return None
    e_div = float(eps[div].min())
    below = eps < e_div
    if not below.any():
        raise SMCStop(f"step limit: the smallest pilot step ({e_div:.3g}) had an energy divergence; no smaller "
                      "observed step (incomplete calibration)")
    return float(eps[below].max())


def limit_step_distribution(dist, eps_s):
    """Every (eps, L) of ``dist`` with eps > eps_s becomes (T / L', L') with T = eps L and L' = ceil(T / eps_s):
    the integration time is kept, the step is at most eps_s; entries with eps <= eps_s and the probabilities are
    unchanged."""
    eps, L = np.asarray(dist["eps"], float), np.asarray(dist["L"], int)
    over = eps > eps_s
    T = eps * L
    L2 = np.where(over, np.ceil(T / eps_s).astype(int), L)
    eps2 = np.where(over, T / L2, eps)
    return {"eps": eps2, "L": L2, "p": np.asarray(dist["p"], float)}


# ---------------------------------------------------------------------------
# targets
# ---------------------------------------------------------------------------

def collective_directions(model):
    """The galaxy-wide directions of a scene, from the model's structure (the same rule on every image): each
    free shared parameter (per component) and a uniform shift of each free spatial parameter (per component) over
    the whole grid. Returns ``{"names", "directions"}`` with ``directions`` ``(k, ndim)`` in physical
    coordinates (unit vectors and 0/1 indicators); the collective *coordinates* are the shared values and the grid
    means (:func:`_collective_matrix`)."""
    lay = model.layout
    n_pix = int(np.prod(lay.grid_shape))
    all_idx = np.arange(model.ndim)
    names, rows = [], []
    for name in list(lay.shared_names) + list(lay.spatial_names):
        if name not in model.theta_index:
            continue
        idx = all_idx[model.theta_index[name]].reshape(-1)
        if name in lay.spatial_names:
            n_comp = len(idx) // n_pix
            groups = [(idx[c::n_comp], c) for c in range(n_comp)]          # C order: pixel-major, components last
        else:
            n_comp = len(idx)
            groups = [(idx[c:c + 1], c) for c in range(n_comp)]
        for g, c in groups:
            r = np.zeros(model.ndim)
            r[g] = 1.0
            rows.append(r)
            names.append(name if n_comp == 1 else f"{name}[{c}]")
    return {"names": names, "directions": np.asarray(rows)}


def _collective_matrix(target):
    """``(ndim, k)``: physical theta -> collective coordinates (shared values, grid means)."""
    D = np.asarray(target["collective"]["directions"], np.float64)
    return (D / D.sum(axis=1, keepdims=True)).T


def make_target(bands, V_theta, sample_reference, ndim, band_betas=None, summary_matrix=None,
                summary_names=None, slice_cfg=None, fingerprint=None, reference="exact draws of q", extras=None,
                collective=None, metric_parts=None, shear=None):
    """A target for :func:`run_smc` from functions.

    ``bands``: list of ``{"to_u", "to_theta", "parts"}`` (JAX functions of one state): coordinates of each fixed
    reparameterization and ``parts(u) -> (log q(theta(u)) + log|J|, V_band(u))``; the band's V only drives the
    HMC dynamics and may differ from ``V_theta`` by a constant. ``band_betas``: the bands' temperatures (the band
    nearest the current beta in ln beta is used); one band needs none. ``V_theta(theta)``: the tempered log
    ratio V (SMC weights, records). ``sample_reference(rng, n)``: exact independent draws of q ``(n, ndim)``.
    ``slice_cfg``: the scene target's slice configuration (needed only with ``slices=True``). ``fingerprint``:
    a string identifying the target's contents (checked on resume). ``collective``: ``{"names", "directions"}``
    (:func:`collective_directions`), needed by ``metric="collective"`` and the ``"V+collective..."`` monitors;
    ``summary_matrix`` ``(ndim, n_summ)`` (physical theta -> summaries) is the ``"+regions"`` monitor.
    ``metric_parts`` (for ``metric="affine_dense"``): ``{"continuity": [{"idx": (n_y, n_x, n_comp) theta indices,
    "prec": (n_comp,) 1 / pixel_sigma^2}], "weighted_predictions": theta -> sqrt(w) * prediction (flat) or None}``.
    ``shear`` (for ``amplitude_shear=True``): ``{"idx", "x_d", "g", "names"}`` as in
    :func:`spased.dev.physical_kernel.make_space` (a scene's: :func:`spased.dev.physical_kernel.scene_shear`)."""
    if len(bands) > 1 and (band_betas is None or len(band_betas) != len(bands)):
        raise ValueError("several bands need their band_betas")
    if collective is not None:
        D = np.asarray(collective["directions"], np.float64)
        if D.ndim != 2 or D.shape[1] != int(ndim) or np.any(D.sum(axis=1) == 0):
            raise ValueError("collective directions: (k, ndim) rows with non-zero sums")
        collective = {"names": list(collective["names"]), "directions": D}
    return {"bands": list(bands), "band_betas": None if band_betas is None else [float(b) for b in band_betas],
            "V_theta": V_theta, "sample_reference": sample_reference, "ndim": int(ndim),
            "summary_matrix": None if summary_matrix is None else np.asarray(summary_matrix, np.float64),
            "summary_names": summary_names, "slice": slice_cfg, "fingerprint": fingerprint,
            "reference": reference, "extras": extras or {}, "collective": collective,
            "metric_parts": metric_parts, "shear": shear, "_compiled": {}}


def scene_target(observations, model, sps, spatial_priors=None, preconditioners=None,
                 precondition_betas=(1.0, 0.1, 0.01, 0.001), slices=False, slice_patterns_per_sweep=5,
                 slice_width=0.1, slice_max_steps=8, regions=None, verbose=1, tempered_continuity=None):
    """The target of a scene: the tempered density ``q exp(beta V)`` with q the exact joint prior (refused with
    the reason otherwise), the preconditioner bands built at ``model.theta`` (the stage-3 reference; built here
    when ``preconditioners`` is None), and the regional-mean summaries. Shared building blocks of
    :mod:`spased.dev.regional.jax_pt`; no replica exchange. Slice settings are only used with ``slices=True`` (an
    extension; the numbers are the project's NRPT defaults and need confirmation).

    ``tempered_continuity`` (2026-11-26): names of maps whose ContinuityPrior moves from q into V (tempered with
    the likelihood; the posterior is unchanged). q then holds those maps independent and uniform on their boxes,
    which is exactly sampleable when the box-truncated continuity map is not (a width that is not small against the
    box). The scalable metric's prior part follows: beta x that continuity precision, plus the box's precision."""
    from .regional.jax_pt import _cached_scene_target
    from ..fitting.prior_draws import _as_prior_set
    from ..utils.fingerprint import (fingerprint, model_fingerprint, observations_fingerprint,
                                     components_fingerprint)
    priors_arg = spatial_priors
    sp = _as_prior_set(spatial_priors)
    tempered = sorted(str(n) for n in (tempered_continuity or []))
    tg, extras = _cached_scene_target(
        observations, model, sps, priors_arg, sp, preconditioners, precondition_betas=precondition_betas,
        reference={"tempered_continuity": tempered} if tempered else "prior", slice_moves="auto",
        slice_patterns_per_sweep=slice_patterns_per_sweep, slice_width=slice_width,
        slice_max_steps=slice_max_steps, regions=regions, reuse_kernels=True, lvl=verbose)
    bands = [{"to_u": b["to_u"], "to_theta": b["to_theta"], "parts": b["parts"]} for b in tg["bands"]]
    fp = fingerprint(model_fingerprint(model, include_state=True), observations_fingerprint(observations),
                     components_fingerprint(sps), sp, extras["preconditioners"], bool(slices), *([tempered] if tempered else []))
    # per part, so a resumed sampler can ignore parts it does not use (the GPU-built preconditioners are not
    # bitwise reproducible between [S0] builds; NRPT does not use them: 2026-11-25)
    fp_parts = {"model": model_fingerprint(model, include_state=True),
                "observations": observations_fingerprint(observations), "components": components_fingerprint(sps),
                "spatial_priors": fingerprint(sp), "preconditioners": fingerprint(extras["preconditioners"]),
                "slices": str(bool(slices))}
    if tempered:                    # only then: targets without it keep their recorded parts (resumable)
        fp_parts["tempered_continuity"] = ",".join(tempered)
    tgt = make_target(bands, tg["V_theta"], tg["sample_reference"], model.ndim,
                       band_betas=[b["beta"] for b in tg["bands"]], summary_matrix=tg["summary_matrix"],
                       summary_names=tg["summary_names"], slice_cfg=tg["slice"], fingerprint=fp,
                       reference=extras["reference"],
                       extras={"preconditioners": extras["preconditioners"], "theta_ref": extras["theta_ref"]},
                       collective=collective_directions(model),
                       metric_parts=_scene_metric_parts(observations, model, sps, sp, with_structure=True,
                                                        tempered_continuity=tempered),
                       shear=pk.scene_shear(observations, model, sps))
    tgt["fingerprint_parts"] = fp_parts
    try:
        tgt["log_coordinates"] = scene_log_coordinates(model, sps)
    except ValueError as err:                       # only a run that asks for them needs them
        tgt["log_coordinates"], tgt["log_coordinates_error"] = None, str(err)
    return tgt


def _scene_metric_parts(observations, model, sps, sp, with_structure=False, tempered_continuity=()):
    """The continuity structure (indices and precisions per smoothed parameter) and the weighted predictions as a
    function of physical theta (through the bijection and back, so it is the forward model at theta), for the
    affine metric. ``"diag_prior"`` (2026-11-23): the exact curvature of a RadialDecayPrior with a fixed centre,
    r_i^2 / r_scale^2 per pixel on every component of each map it acts on (used by the scalable metric; the dense
    metric ignores it). A free centre makes it state-dependent and is not included (a warning).

    ``tempered_continuity`` (2026-11-26): maps whose continuity term the target tempers with the likelihood (in V,
    not q): their continuity blocks carry ``"tempered": True`` (curvature beta x precision). A map (component) with
    no curvature in q (no continuity prior in q, no radial prior; a uniform box) gets the box's precision
    12 / width^2 per pixel in ``"diag_prior"``: q's own inverse variance, as the NRPT start already uses for the
    galaxy-wide coordinates (2026-11-24). Without it such a map's prior part is 0 and the metric is singular at
    beta 0 (2026-11-26, a per-pixel AGN map without a spatial prior). A clipped Gaussian or Student t prior adds its own
    curvature, or its inverse variance on a map without continuity (:func:`spased.priors.prior_pixel_precision`)."""
    from ..priors.scales import prior_pixel_precision
    lay = model.layout
    n_y, n_x = lay.grid_shape
    all_idx = np.arange(model.ndim)
    tempered = {str(n) for n in (tempered_continuity or ())}
    cont = []
    for pr in (sp.priors if sp is not None else []):
        if type(pr).__name__ != "ContinuityPrior":
            continue
        for name in pr.pixel_sigma:
            if name not in model.theta_index:
                continue
            cont.append({"name": name, "idx": all_idx[model.theta_index[name]].reshape(n_y, n_x, -1),
                         "prec": np.asarray(pr.precision(name, lay), float), "tempered": name in tempered})
    radial_names = {n for pr in (sp.priors if sp is not None else []) if type(pr).__name__ == "RadialDecayPrior"
                    for n in pr.param_names}
    diag = []
    for name in lay.spatial_names:
        if name not in model.theta_index or name in radial_names:
            continue
        prior = lay.spec(name).prior
        if prior_pixel_precision(prior, True) is None:
            continue
        idx = all_idx[model.theta_index[name]].reshape(n_y * n_x, -1)
        nc = idx.shape[1]
        in_q = np.zeros(nc)
        for blk in cont:
            if blk["name"] == name and not blk["tempered"]:
                in_q = in_q + np.broadcast_to(np.asarray(blk["prec"], float).reshape(-1), (nc,))
        on_map = lambda v: np.broadcast_to(v, lay.spec(name).shape).reshape(n_y * n_x, nc)
        prec = np.where((in_q > 0)[None, :], on_map(prior_pixel_precision(prior, True)),
                        on_map(prior_pixel_precision(prior, False)))
        if prec.any():
            diag.append({"name": name, "prec": prec})
    for pr in (sp.priors if sp is not None else []):
        if type(pr).__name__ != "RadialDecayPrior":
            continue
        if pr.center is not None and any(isinstance(c, str) for c in pr.center):
            import warnings
            warnings.warn("RadialDecayPrior with a free centre: its curvature is not in the metric")
            continue
        cy, cx = ((n_y - 1) / 2.0, (n_x - 1) / 2.0) if pr.center is None else (float(pr.center[0]),
                                                                                 float(pr.center[1]))
        yy, xx = np.meshgrid(np.arange(n_y, dtype=float), np.arange(n_x, dtype=float), indexing="ij")
        w = ((yy - cy) ** 2 + (xx - cx) ** 2) / float(pr.r_scale) ** 2
        for name in pr.param_names:
            if name in model.theta_index and name in lay.spatial_names:
                nc = int(lay.spec(name).n)
                diag.append({"name": name, "prec": np.repeat(w.reshape(-1, 1), nc, axis=1)})
    lp, _, uncon = model.build_log_posterior_fn(observations, sps, spatial_priors=sp, u_ref="init")

    def wp(th):
        return jnp.concatenate([jnp.ravel(x) for x in lp.weighted_predictions(uncon(th))])
    parts = {"continuity": cont, "weighted_predictions": wp, "diag_prior": diag}
    if with_structure:
        from .scalable_metric import scene_structure
        parts["structure"] = scene_structure(observations, model, sps, parts)
    return parts


def _band_index(target, beta):
    """The band nearest ``beta`` (> 0) in ln beta; the end bands cover temperatures outside their range."""
    bb = target["band_betas"]
    if bb is None or len(bb) == 1:
        return 0
    return int(np.argmin(np.abs(np.log(np.asarray(bb)) - np.log(beta))))


# ---------------------------------------------------------------------------
# compiled pieces (cached on the target; never pickled)
# ---------------------------------------------------------------------------

def _metric_maps(sig, U, s):
    from .regional.jax_pt import _metric_maps as mm
    return mm(sig, U, s)


def _slice_finish(key, theta, b, cfg, V_theta):
    """Collective slice sweep in physical coordinates (as the driver's ``_finish_local``); returns the end state
    and V there."""
    from ..fitting.jax_sampling import _slice_sweep
    prepare = cfg.get("prepare")
    if prepare is not None:
        tables = prepare(theta)
        V_fn = lambda th: cfg["V_tables"](th, tables)
    else:
        V_fn = V_theta

    def dens(th):
        v = V_fn(th)
        return cfg["phys_log_ref"](th) + b * v, v

    theta, _, _, (_, v), _ = _slice_sweep(key, theta, cfg["patterns"], cfg["n_per"], dens, cfg["lo"], cfg["hi"],
                                          cfg["width"], cfg["max_steps"], has_aux=True, count=True)
    return theta, v


def _make_reflective_hmc(target, div_thr):
    """Vmapped HMC transition in physical theta with per-chain (eps, L): coordinates z = (theta - c) / sig
    (Buchholz's diagonal metric, centred at the population mean c for float32 precision), leapfrog with exact
    reflections at the prior box (the move box, a hair inside the bounds), density log q(theta) + beta V(theta)
    with no Jacobian terms. Same outputs as :func:`_make_hmc` (dH, jump2 of the proposal)."""
    cfg = target["slice"]
    if cfg is None:
        raise ValueError("coordinates='physical_reflective': the target has no physical configuration (box, log q)")
    V_theta, log_q = target["V_theta"], cfg["phys_log_ref"]
    lo, hi = cfg["lo"], cfg["hi"]

    def one(key, theta, eps, L, L_cap, b, sig, c, _unused):
        a_w, b_w = (lo - c) / sig, (hi - c) / sig

        def f(z):
            th = c + sig * z
            return log_q(th) + b * V_theta(th)

        vg = jax.value_and_grad(f)
        z0 = (theta - c) / sig
        lp0, g0 = vg(z0)
        k_p, k_u = jax.random.split(key)
        p0 = jax.random.normal(k_p, z0.shape, dtype=z0.dtype)
        H0 = -lp0 + 0.5 * jnp.sum(p0 * p0)

        def leap(i, carry):
            z, p, lp, g, err = carry
            act = i < L
            p1 = p + 0.5 * eps * g
            z1, p1 = reflect_drift(z, p1, eps, a_w, b_w)
            lp1, g1 = vg(z1)
            p1 = p1 + 0.5 * eps * g1
            e = (-lp1 + 0.5 * jnp.sum(p1 * p1)) - H0
            e = jnp.where(jnp.isnan(e), jnp.inf, e)
            return (jnp.where(act, z1, z), jnp.where(act, p1, p), jnp.where(act, lp1, lp),
                    jnp.where(act, g1, g), jnp.where(act, jnp.maximum(err, e), err))

        zL, pL, lpL, _, err = jax.lax.fori_loop(0, L_cap, leap, (z0, p0, lp0, g0, jnp.zeros((), z0.dtype)))
        dH = (-lpL + 0.5 * jnp.sum(pL * pL)) - H0
        dH = jnp.where(jnp.isnan(dH), jnp.inf, dH)
        acc_prob = jnp.exp(jnp.minimum(0.0, -dH))
        take = jnp.log(jax.random.uniform(k_u, dtype=z0.dtype)) < -dH
        jump2 = jnp.sum((zL - z0) ** 2)
        theta_new = jnp.where(take, jnp.clip(c + sig * zL, lo, hi), theta)
        return theta_new, V_theta(theta_new), dH, acc_prob, jump2, take, err > div_thr

    return jax.jit(jax.vmap(one, in_axes=(0, 0, 0, 0, None, None, None, None, None)))


def scene_log_coordinates(model, sps):
    """``{"names", "idx"}``: the free parameters whose component asks for log sampling (``Parameter.coordinate``) and
    their theta indices, or None. A lower prior bound at or below zero is refused by name."""
    declared = getattr(sps, "sampling_coordinates", dict)()
    names = [n for n, kind in declared.items() if kind == "log" and n in model.theta_index]
    if not names:
        return None
    lo, _ = model.layout.bounds()
    all_idx = np.arange(model.ndim)
    idx = [all_idx[model.theta_index[n]].reshape(-1) for n in names]
    for n, i in zip(names, idx):
        if not np.all(np.asarray(lo, float)[i] > 0):
            raise ValueError(f"Parameter '{n}' is declared coordinate=\"log\" but its prior reaches "
                             f"{float(np.min(np.asarray(lo, float)[i])):g}; give the prior a lower bound above zero, or run with "
                             "coordinates=\"physical\"")
    return {"names": names, "idx": np.concatenate(idx)}


def _space(target, shear=False, coordinates="physical"):
    """The target's physical space for :mod:`spased.dev.physical_kernel` (cached on the target), with or without
    the luminosity shear of its declared amplitudes. ``coordinates="declared"``: the parameters in
    ``target["log_coordinates"]`` are sampled in their logarithm (exact Jacobian; the same density)."""
    log = coordinates == "declared"
    if log and target.get("log_coordinates_error"):
        raise ValueError(target["log_coordinates_error"])
    if log and target.get("log_coordinates") is None:
        raise ValueError("coordinates='declared': no free parameter of this target declares a sampling coordinate "
                         "(Parameter(..., coordinate=\"log\") in its component); use coordinates='physical'")
    key = ("space", bool(shear), "log") if log else ("space", bool(shear))
    cache = target["_compiled"]
    if key not in cache:
        cfg = target["slice"]
        if cfg is None:
            raise ValueError("physical coordinates: the target has no physical configuration (box, log q)")
        if shear and target.get("shear") is None:
            raise ValueError("amplitude_shear=True: the target declares no amplitude parameters to shear")
        cache[key] = pk.make_space(cfg["phys_log_ref"], target["V_theta"], cfg["lo"], cfg["hi"], target["ndim"],
                                   metric_parts=target.get("metric_parts"), collective=target.get("collective"),
                                   shear=target.get("shear") if shear else None,
                                   log_idx=target["log_coordinates"]["idx"] if log else None)
    return cache[key]


_dense_ops = pk.dense_ops


def _continuity_dense(target, d):
    """Dense Q of the target's continuity priors (:func:`spased.dev.physical_kernel.continuity_dense`)."""
    return pk.continuity_dense(target.get("metric_parts"), d)


def _make_affine_reflective_hmc(target, div_thr, max_collisions, shear=False, strength_arg=False):
    """The shared affine reflective kernel (:func:`spased.dev.physical_kernel.make_affine_kernel`) on the target's
    space, one metric and beta for all chains (an SMC stage). VALIDATION ONLY (dense). ``strength_arg``: the
    metric tuple's third element is the stage's shear strength."""
    return pk.make_affine_kernel(_space(target, shear), div_thr, max_collisions, strength_arg=strength_arg)


def _stage_strength(target, s, st, pend):
    """The stage's shear strength (None for the full shear) from the weighted pre-selection population, with its
    diagnostics (:func:`spased.dev.physical_kernel.shear_strength`; split halves by root-family parity)."""
    if not s.amplitude_shear or s.shear_strength == "full":
        return None, None
    import time as _t
    t0 = _t.perf_counter()
    logW = np.asarray(pend["logW"], np.float64)
    W = np.exp(logW - logW.max())
    stc = (target.get("metric_parts") or {}).get("structure")
    grid = None if stc is None else (int(stc["n_y"]), int(stc["n_x"]))
    roots = st.get("roots")
    groups = None if roots is None else np.asarray(roots) % 2
    sv, info = pk.shear_strength(_space(target, True), st["theta"], W, kind=s.shear_strength, groups=groups,
                                 grid_shape=grid, batch=s.batch_size)
    info["seconds"] = _t.perf_counter() - t0
    return sv, info


def _affine_dense_metric(target, s, st, pend):
    """The stage's dense validation metric from the weighted pre-selection population
    (:func:`spased.dev.physical_kernel.build_affine_metric`; design §9 + review), in the kernel's coordinates
    (with ``amplitude_shear``: the luminosity shear)."""
    logW = np.asarray(pend["logW"], np.float64)
    sv, sinfo = _stage_strength(target, s, st, pend)
    met, info = pk.build_affine_metric(_space(target, s.amplitude_shear), st["theta"], np.exp(logW - logW.max()),
                                       pend["beta_new"], max_ndim=s.dense_max_ndim, strength=sv)
    if sinfo is not None:
        info["shear_strength"] = sinfo
    return met, info


def _write_replay(s, stage, pend, P):
    """The stage's replay record (development / tests only): everything that replays its chains exactly."""
    import os
    os.makedirs(s.replay_dir, exist_ok=True)
    d = pend["dist"]
    rec = {"stage": int(stage), "beta": float(pend["beta_new"]), "P": int(P), "band": int(pend["band"]),
           "seed_theta": np.asarray(pend["chain_theta"][0], np.float32),
           "seed_V": np.asarray(pend["chain_V"][0], float),
           "dist": {k_: np.asarray(v) for k_, v in d.items()}, "settings": s.to_dict(),
           "independence": bool(pend.get("independence", False))}
    if s.metric == "affine_scalable":                        # the build moments (the metric is rebuilt from them)
        rec["c"] = np.asarray(pend["metric"][1], np.float64)
        rec["Ca"] = np.asarray(pend["metric_info"]["Ca"], np.float64)
        if s.amplitude_shear and s.shear_strength != "full":    # the stage's shear strength (not rebuildable)
            rec["strength"] = np.asarray(pend["metric"][2], np.float32)
    else:
        rec["metric"] = pend["metric"]
    with open(os.path.join(s.replay_dir, f"stage_{int(stage):03d}.pkl"), "wb") as f:
        pickle.dump(rec, f, protocol=4)


def replay_stage(target, s, path):
    """Replay a committed stage's chains from its replay record (``SMCSettings.replay_dir``; development / tests):
    the same seeds, metric (for affine_scalable rebuilt from the stored moments), step distribution, beta and keys.
    Returns ``(theta (M, P, ndim), V (M, P))`` (chain-major; position 0 the seeds). HMC-only stages (no collective
    slices, no independence proposals); ``s`` must equal the run's settings."""
    with open(path, "rb") as f:
        rec = pickle.load(f)
    if rec["settings"] != s.to_dict():
        raise ValueError("replay_stage: the settings differ from the run's")
    if s.collective_slices or rec["independence"]:
        raise NotImplementedError("replay_stage: HMC-only stages")
    stage, M = rec["stage"], len(rec["seed_theta"])
    if "Ca" in rec:
        metric = _affine_scalable_metric(target, s, None, {"beta_new": rec["beta"]},
                                         moments=(rec["c"], rec["Ca"]), strength=rec.get("strength"))[0]
    else:
        metric = rec["metric"]
    kern = _kernel(target, s, rec["band"], s.slices)
    d = rec["dist"]
    th, V = rec["seed_theta"], rec["seed_V"]
    out_th, out_V = [th], [V]
    for j in range(1, rec["P"]):
        idx = _rng(s, stage, _R_SWEEP, j).choice(len(d["p"]), size=M, p=d["p"])
        out_h = _hmc_call(kern, _chain_keys(s, stage, _R_SWEEP_KEY, j, M), th, d["eps"][idx], d["L"][idx],
                          rec["beta"], metric, s.batch_size)
        th, V = np.asarray(out_h[0], np.float32), np.asarray(out_h[1], float)
        out_th.append(th)
        out_V.append(V)
    return np.stack(out_th, axis=1), np.stack(out_V, axis=1)


def _make_scalable_reflective_hmc(target, div_thr, max_collisions, kind, patch, shear, strength_arg=False):
    """The shared affine reflective kernel with the scalable metric's operations
    (:func:`spased.dev.scalable_metric.make_structured_ops`), one metric and beta for all chains."""
    from .scalable_metric import make_structured_ops
    space = _space(target, shear)
    st_ = (space.get("metric_parts") or {}).get("structure")
    if st_ is None:
        raise ValueError("metric='affine_scalable': the target has no metric_parts['structure'] (scene targets "
                         "build it; test targets: spased.dev.scalable_metric.make_structure)")
    return pk.make_affine_kernel(space, div_thr, max_collisions, ops_fn=make_structured_ops(st_, kind, patch),
                                 strength_arg=strength_arg)


def _affine_scalable_metric(target, s, st, pend, moments=None, strength=None):
    """The stage's scalable metric from the weighted pre-selection population (or from stored build moments and,
    with an adaptive shear, the stored strength): :func:`spased.dev.scalable_metric.build_structured_metric`,
    arrays kept as float32 NumPy (checkpointed). With an adaptive shear the strength is estimated first
    (:func:`_stage_strength`) and is the tuple's third element."""
    from .scalable_metric import build_structured_metric
    sinfo = None
    if moments is None:
        logW = np.asarray(pend["logW"], np.float64)
        theta, W = st["theta"], np.exp(logW - logW.max())
        strength, sinfo = _stage_strength(target, s, st, pend)
    else:
        theta = W = None
        if s.amplitude_shear and s.shear_strength != "full" and strength is None:
            raise ValueError("_affine_scalable_metric: an adaptive shear needs the stage's stored strength")
    (M, c, u), info = build_structured_metric(_space(target, s.amplitude_shear), theta, W, pend["beta_new"],
                                              kind=s.scalable_kind, patch=int(s.scalable_patch), moments=moments,
                                              map_batch=s.batch_size, strength=strength)
    if sinfo is not None:
        info["shear_strength"] = sinfo
    M = {k_: np.asarray(v, np.float32) for k_, v in M.items()}
    return (M, np.asarray(c, np.float32), np.asarray(u, np.float32)), info


def _make_collective_slice(target, max_steps):
    """Vmapped slice sweep along given physical directions (an argument: they change per stage): all directions
    once, in a random order, Neal's stepping-out (``max_steps`` widths) and shrinkage, the tempered physical
    density ``log q + beta V``. Returns ``(theta_new, V_new, n_evaluations)``. Shared parameters may move, so the
    emulator's conditional tables are not reused."""
    from ..fitting.jax_sampling import _slice_sweep
    cfg = target["slice"]
    if cfg is None:
        raise ValueError("collective_slices: the target has no physical slice configuration (box, reference density)")
    V_theta = target["V_theta"]

    def one(key, theta, b, patterns, width):
        def dens(th):
            v = V_theta(th)
            return cfg["phys_log_ref"](th) + b * v, v

        th, _, _, (_, v), n = _slice_sweep(key, theta, patterns, patterns.shape[0], dens, cfg["lo"], cfg["hi"],
                                           width, int(max_steps), has_aux=True, count=True)
        return th, v, n

    return jax.jit(jax.vmap(one, in_axes=(0, 0, None, None, None)))


def _collective_slice_patterns(target, st, pend):
    """The stage's slice directions in physical theta: principal axes of the weighted pre-selection population's
    covariance of the collective coordinates c = A theta (shared values, grid means), each scaled by the population
    sd along it. The physical displacement that moves c by ``v`` within the span of the directions D is
    ``D^T pinv(A D^T) v``; for disjoint directions (a scene: shared parameters, separate spatial fields)
    A D^T = I and this is ``D^T v`` (a uniform shift by d moves its grid mean by d)."""
    if target.get("collective") is None:
        raise ValueError("collective_slices: the target has no collective directions")
    W = np.exp(pend["logW"])
    W = W / W.sum()
    At = _collective_matrix(target)                                                       # (d, k) = A^T
    C = np.asarray(st["theta"], np.float64) @ At                                          # (N, k)
    Cc = C - W @ C
    cov = (Cc * W[:, None]).T @ Cc / max(1.0 - np.sum(W ** 2), 1e-300)
    lam, Vv = np.linalg.eigh(0.5 * (cov + cov.T))
    ok = np.isfinite(lam) & (lam > 1e-12 * max(np.max(np.abs(lam)), 1e-300))              # numerically non-zero
    D = np.asarray(target["collective"]["directions"], np.float64)                        # (k, d)
    T = D.T @ np.linalg.pinv(At.T @ D.T)                                                  # (d, k): c-displacement -> theta
    pats = (T @ (Vv[:, ok] * np.sqrt(lam[ok]))).T                                         # (k_ok, d)
    return pats.astype(np.float32), {"eigenvalues": lam.tolist(), "n_axes": int(ok.sum())}


def _make_hmc(target, k, slices, div_thr):
    """Vmapped single HMC transition in band k with per-chain (eps, L) (leapfrog steps beyond a chain's L are
    masked; the batch runs to ``L_cap``), metric ``u = sig * (z + U (s * U^T z))``, then optionally a slice
    sweep. Returns ``(theta_new, V_new, dH, acc_prob, jump2, accepted, divergent)``: dH and jump2 (squared
    distance in the metric coordinates, i.e. the Mahalanobis jump) refer to the *proposal*, before the
    Metropolis decision."""
    band = target["bands"][k]
    to_u, to_theta, parts = band["to_u"], band["to_theta"], band["parts"]
    V_theta = target["V_theta"]
    cfg = target["slice"]
    if slices and cfg is None:
        raise ValueError("slices=True: this target has no slice configuration")

    def one(key, theta, eps, L, L_cap, b, sig, U, s):
        fwd, inv = _metric_maps(sig, U, s)

        def f(z):
            a, v = parts(fwd(z))
            return a + b * v

        vg = jax.value_and_grad(f)
        z0 = inv(to_u(theta))
        lp0, g0 = vg(z0)
        k_p, k_u, k_s = jax.random.split(key, 3)
        p0 = jax.random.normal(k_p, z0.shape, dtype=z0.dtype)
        H0 = -lp0 + 0.5 * jnp.sum(p0 * p0)

        def leap(i, c):
            z, p, lp, g, err = c
            act = i < L
            p1 = p + 0.5 * eps * g
            z1 = z + eps * p1
            lp1, g1 = vg(z1)
            p1 = p1 + 0.5 * eps * g1
            e = (-lp1 + 0.5 * jnp.sum(p1 * p1)) - H0
            e = jnp.where(jnp.isnan(e), jnp.inf, e)
            return (jnp.where(act, z1, z), jnp.where(act, p1, p), jnp.where(act, lp1, lp),
                    jnp.where(act, g1, g), jnp.where(act, jnp.maximum(err, e), err))

        zL, pL, lpL, _, err = jax.lax.fori_loop(0, L_cap, leap, (z0, p0, lp0, g0, jnp.zeros((), z0.dtype)))
        dH = (-lpL + 0.5 * jnp.sum(pL * pL)) - H0
        dH = jnp.where(jnp.isnan(dH), jnp.inf, dH)
        acc_prob = jnp.exp(jnp.minimum(0.0, -dH))
        take = jnp.log(jax.random.uniform(k_u, dtype=z0.dtype)) < -dH
        jump2 = jnp.sum((zL - z0) ** 2)
        theta_new = jnp.where(take, to_theta(fwd(zL)), theta)
        if slices:
            theta_new, v_new = _slice_finish(k_s, theta_new, b, cfg, V_theta)
        else:
            v_new = V_theta(theta_new)
        return theta_new, v_new, dH, acc_prob, jump2, take, err > div_thr

    return jax.jit(jax.vmap(one, in_axes=(0, 0, 0, 0, None, None, None, None, None)))


def _compiled(target, name, k=None, slices=False, div_thr=1000.0):
    cache = target["_compiled"]
    key = (name, k, bool(slices), float(div_thr))
    if key in cache:
        return cache[key]
    if name == "hmc":
        fn = _make_hmc(target, k, slices, div_thr)
    elif name == "to_u":
        fn = jax.jit(jax.vmap(target["bands"][k]["to_u"]))
    elif name == "V":
        fn = jax.jit(jax.vmap(target["V_theta"]))
    elif name == "rhmc":
        fn = _make_reflective_hmc(target, div_thr)
    elif name in ("arhmc", "arhmc_shear", "arhmc_shear_s"):
        fn = _make_affine_reflective_hmc(target, div_thr, None if k is None else int(k),
                                         shear=name != "arhmc", strength_arg=name == "arhmc_shear_s")
    elif name.startswith("srhmc:"):                            # "srhmc:<kind>:<patch>:<shear 0 / 1 / s (adaptive)>"
        _, kind, patch, shear = name.split(":")
        fn = _make_scalable_reflective_hmc(target, div_thr, None if k is None else int(k), kind, int(patch),
                                           shear != "0", strength_arg=shear == "s")
    elif name == "cslice":
        fn = _make_collective_slice(target, int(k))
    elif name == "jvp":
        to_u = target["bands"][k]["to_u"]

        def jv(theta, D):
            return jax.vmap(lambda v: jax.jvp(to_u, (theta,), (v,))[1])(D)
        fn = jax.jit(jv)
    elif name == "grad":
        parts = target["bands"][k]["parts"]

        def g(u, b):
            return jax.grad(lambda x: (lambda a, v: a + b * v)(*parts(x)))(u)
        fn = jax.jit(jax.vmap(g, in_axes=(0, None)))
    else:
        raise KeyError(name)
    cache[key] = fn
    return fn


def _kernel(target, s, k, slices):
    """The stage's HMC kernel for the coordinates and metric in use."""
    if s.coordinates == "physical_reflective":
        if s.metric in ("affine_dense", "affine_scalable"):
            cap = int(target["ndim"]) if s.max_collisions == "ndim" else s.max_collisions
            sh_ = ("0" if not s.amplitude_shear else "1" if s.shear_strength == "full" else "s")
            name = ({"0": "arhmc", "1": "arhmc_shear", "s": "arhmc_shear_s"}[sh_] if s.metric == "affine_dense"
                    else f"srhmc:{s.scalable_kind}:{int(s.scalable_patch)}:{sh_}")
            return _compiled(target, name, cap, False, s.divergence_threshold)
        return _compiled(target, "rhmc", None, False, s.divergence_threshold)
    return _compiled(target, "hmc", k, slices, s.divergence_threshold)


def _batched(fn, args, batch_size, n, shared=()):
    """``fn(*[a[idx] for a in args], *shared)`` in padded batches of ``batch_size``; outputs concatenated (NumPy)."""
    outs = None
    for i in range(0, n, batch_size):
        idx = np.arange(i, min(n, i + batch_size))
        pidx = np.concatenate([idx, np.full(batch_size - len(idx), idx[-1])])
        res = fn(*[a[pidx] for a in args], *shared)
        res = res if isinstance(res, tuple) else (res,)
        res = [np.asarray(r)[:len(idx)] for r in res]
        outs = [[r] for r in res] if outs is None else [o + [r] for o, r in zip(outs, res)]
    out = tuple(np.concatenate(o) for o in outs)
    return out if len(out) > 1 else out[0]


def _hmc_call(kern, keys, theta, eps, L, b, metric, batch_size):
    """One HMC transition per chain; chains grouped by L (state-independent ordering) so each batch runs close
    to its own L. Outputs in the original chain order."""
    n = len(theta)
    dtype = _float_dtype()
    order = np.argsort(L, kind="stable")
    sig, U, s = (jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype), a) for a in metric)   # arrays or pytrees
    th = jnp.asarray(theta, dtype)
    res = None
    for i in range(0, n, batch_size):
        idx = order[i:i + batch_size]
        pidx = np.concatenate([idx, np.full(batch_size - len(idx), idx[-1])])
        out = kern(keys[pidx], th[pidx], jnp.asarray(eps[pidx], dtype), jnp.asarray(L[pidx], jnp.int32),
                   jnp.int32(int(L[idx].max())), jnp.asarray(b, dtype), sig, U, s)
        if res is None:
            res = [None] * len(out)
        for j, o in enumerate(out):
            o = np.asarray(o)[:len(idx)]
            if res[j] is None:
                res[j] = np.empty((n,) + o.shape[1:], o.dtype)
            res[j][idx] = o
    return tuple(res)


# ---------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------

def _rng(s, *tag):
    return np.random.default_rng([int(s.seed)] + [int(t) for t in tag])


def _chain_keys(s, stage, purpose, index, n):
    base = jax.random.PRNGKey(int(_rng(s, stage, purpose, index).integers(0, 2 ** 31 - 1)))
    return jax.vmap(lambda i: jax.random.fold_in(base, i))(jnp.arange(n))


def _summaries(target, theta):
    A = target["summary_matrix"]
    return None if A is None else np.asarray(theta, np.float64) @ A


def _save(path, st):
    if path is None:
        return
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(st, f, protocol=4)
    os.replace(tmp, path)


def load_checkpoint(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _weighted_variance(U, W):
    """Per-coordinate weighted variance with the reliability-weight correction of ``np.cov(aweights=W)``."""
    W = W / W.sum()
    mu = W @ U
    v = W @ (U - mu) ** 2
    return v / max(1.0 - np.sum(W ** 2), 1e-300)


def _stage_metric(target, s, st, pend):
    """Metric of the stage in the band's coordinates: Buchholz's diagonal (inverse mass = weighted particle
    variance of the pre-selection population), or the structured extension."""
    k = pend["band"]
    if s.coordinates == "physical_reflective" and s.metric == "affine_dense":
        return _affine_dense_metric(target, s, st, pend)
    if s.coordinates == "physical_reflective" and s.metric == "affine_scalable":
        return _affine_scalable_metric(target, s, st, pend)
    if s.coordinates == "physical_reflective":
        # Buchholz's diagonal in physical theta: per-coordinate weighted variance of the pre-selection population,
        # centred at its weighted mean; the kernel's metric tuple is (sig, centre, unused)
        W = np.exp(pend["logW"])
        W = W / W.sum()
        TH = np.asarray(st["theta"], np.float64)
        var = _weighted_variance(TH, W)
        if not np.all(np.isfinite(var)) or np.any(var <= 0):
            raise SMCStop(f"mass matrix: {int(np.sum(~(np.isfinite(var) & (var > 0))))} coordinate(s) with zero or "
                          "non-finite weighted variance")
        sig = np.sqrt(var).astype(np.float32)
        return ((sig, (W @ TH).astype(np.float32), np.zeros(1, np.float32)),
                {"kind": "physical diagonal", "fallback": None, "sig_min": float(sig.min()),
                 "sig_max": float(sig.max())})
    to_u = _compiled(target, "to_u", k)
    U_all = _batched(to_u, [jnp.asarray(st["theta"], _float_dtype())], s.batch_size, len(st["theta"]))
    var = _weighted_variance(np.asarray(U_all, np.float64), np.exp(pend["logW"]))
    info = {"kind": "diagonal", "fallback": None}
    if not np.all(np.isfinite(var)) or np.any(var <= 0):
        raise SMCStop(f"mass matrix: {int(np.sum(~(np.isfinite(var) & (var > 0))))} coordinate(s) with zero or "
                      "non-finite weighted variance")
    sig = np.sqrt(var).astype(np.float32)
    Um, sm = np.zeros((len(sig), 0), np.float32), np.zeros(0, np.float32)
    info.update(sig_min=float(sig.min()), sig_max=float(sig.max()))
    if s.metric == "collective":
        # a low-rank correction on the galaxy-wide subspace: the model's collective directions mapped into the
        # band's coordinates at the population's weighted mean (Jacobian-vector products), scaled by the diagonal;
        # shape and scale from the weighted population's covariance on that subspace (k x k, well determined)
        if target.get("collective") is None:
            raise ValueError("metric='collective': the target has no collective directions")
        W = np.exp(pend["logW"])
        W = W / W.sum()
        th_bar = W @ np.asarray(st["theta"], np.float64)
        D = np.asarray(target["collective"]["directions"], np.float64)
        Du = np.asarray(_compiled(target, "jvp", k)(jnp.asarray(th_bar, _float_dtype()),
                                                     jnp.asarray(D, _float_dtype())), np.float64)
        Dx = Du / sig[None, :]
        # orthonormal basis of the subspace the directions span (its rank may be below k, e.g. k > ndim or
        # dependent directions); basis vectors do not correspond one-to-one to the named directions
        Qs, sv, _ = np.linalg.svd(Dx.T, full_matrices=False)
        Q = Qs[:, sv > 1e-8 * sv.max()]
        Ux = (np.asarray(U_all, np.float64) - W @ np.asarray(U_all, np.float64)) / sig[None, :]
        Y = Ux @ Q
        Ck = (Y * W[:, None]).T @ Y / max(1.0 - np.sum(W ** 2), 1e-300)
        lam, Wv = np.linalg.eigh(0.5 * (Ck + Ck.T))
        if np.all(np.isfinite(lam)) and np.all(lam > 0) and np.all(np.isfinite(Q)):
            Um = (Q @ Wv).astype(np.float32)
            sm = (np.sqrt(lam) - 1.0).astype(np.float32)
            info.update(kind="collective", rank=int(Q.shape[1]), eigenvalues=lam.tolist(),
                        directions=list(target["collective"]["names"]))
        else:
            info.update(fallback=f"collective metric not fitted (eigenvalues {lam.tolist()}); Buchholz diagonal "
                                 "used")
    if s.metric == "structured":
        from .regional.jax_pt import _fit_metric
        seeds = np.unique(pend["seeds"])
        X = np.asarray(U_all, np.float64)[seeds]
        G = _batched(_compiled(target, "grad", k), [jnp.asarray(X, _float_dtype())], s.batch_size, len(X),
                     shared=(jnp.asarray(pend["beta_new"], _float_dtype()),))
        try:
            sg, Us, ss, finfo = _fit_metric(X, np.asarray(G, np.float64), int(s.metric_rank), s.metric_cutoff,
                                            s.metric_max_stretch, s.metric_shrinkage)
            ok = (np.all(np.isfinite(sg)) and np.all(sg > 0) and np.all(np.isfinite(Us))
                  and np.all(np.isfinite(ss)))
        except np.linalg.LinAlgError as err:
            ok, finfo = False, {"error": str(err)}
        if ok:
            sig, Um, sm = sg, Us, ss
            info.update(kind="structured", n_distinct=int(len(seeds)), eigenvalues=finfo.get("eigenvalues"),
                        sig_min=float(sg.min()), sig_max=float(sg.max()))
        else:
            info.update(fallback=f"structured metric not fitted ({finfo}); Buchholz diagonal used",
                        n_distinct=int(len(seeds)))
    return (sig, Um, sm), info


def _progress(bar, st):
    """Within-stage progress on the bar (the bar itself counts committed stages; the first call of a band also
    compiles its kernel)."""
    pend = st.get("pending")
    if bar is None or pend is None:
        return
    txt = f"beta {st['beta']:.3g} -> {pend['beta_new']:.3g}, {pend['phase']}"
    if pend["phase"] == "chains":
        txt += f": state {len(pend['chain_theta'])}/{pend['P_target']}"
        if pend.get("taus"):
            txt += f" (tau {pend['taus'][-1][1]:.2f} at P {pend['taus'][-1][0]}"
            txt += f", {pend['taus_detail'][-1]['limit']})" if pend.get("taus_detail") else ")"
    bar.set_postfix_str(txt)


def _independence_step(target, s, stage, j, theta, V, beta):
    """Independence Metropolis-Hastings from the reference q (exact draws): for pi_beta = q exp(beta V) the
    acceptance probability is min(1, exp(beta (V' - V))). Draws and uniforms come from the (seed, stage, sweep)
    stream, so a replay repeats them. Returns the new states, V and the number of accepted proposals."""
    M = len(theta)
    rr = _rng(s, stage, _R_INDEP, j)
    prop = np.asarray(target["sample_reference"](rr, M), np.float32)
    Vp = np.asarray(_batched(_compiled(target, "V"), [jnp.asarray(prop, _float_dtype())], s.batch_size, M), float)
    log_u = np.log(rr.uniform(size=M))
    with np.errstate(invalid="ignore", over="ignore"):
        take = np.isfinite(Vp) & (log_u < float(beta) * (Vp - np.asarray(V, float)))
    theta = np.where(take[:, None], prop, np.asarray(theta, np.float32))
    V = np.where(take, Vp, np.asarray(V, float))
    return theta, V, int(np.sum(take))


def _monitored_taus(target, s, pend):
    """tau of V (Dau & Chopin's phi) and, with the extended monitors, of every collective coordinate (shared
    values, grid means) and every regional summary, from the stage's M chains. A function constant over the
    population is skipped (None); a non-finite tau of a function other than V (Geyer: anticorrelated, i.e.
    mixing at least as fast as independent draws) does not limit P. Returns ``(tau_V, {name: tau})``."""
    tau_fn = tau_geyer_ims if s.variance == "geyer_ims" else tau_tukey_hanning
    tau_v = tau_fn(np.stack(pend["chain_V"], axis=1))
    detail = {}
    if s.chain_length_monitor == "V":
        return tau_v, detail
    if target.get("collective") is None:
        raise ValueError(f"chain_length_monitor={s.chain_length_monitor!r}: the target has no collective directions")
    th = np.stack(pend["chain_theta"], axis=1).astype(np.float64)                 # (M, P, d)
    funcs = {f"mean {n}": th @ c for n, c in zip(target["collective"]["names"], _collective_matrix(target).T)}
    if s.chain_length_monitor == "V+collective+regions":
        if pend.get("chain_S") is None:
            raise ValueError("chain_length_monitor='V+collective+regions': the target has no summary matrix")
        S = np.stack(pend["chain_S"], axis=1)                                     # (M, P, n_summ)
        names = target["summary_names"] or [f"s{j}" for j in range(S.shape[2])]
        funcs.update({n: S[:, :, j] for j, n in enumerate(names)})
    for name, x in funcs.items():
        detail[name] = None if not np.var(x) > 0 else float(tau_fn(x))
    return tau_v, detail


def _say(msg, verbose, bar):
    if verbose:
        bar.write(msg) if bar is not None else print(msg, flush=True)


def run_smc(target, settings=None, checkpoint_path=None, time_budget=None, verbose=1, progress=True,
            stop_after=None, probe=None):
    """Waste-free SMC with adaptive HMC from beta = 0 (exact draws of q) to ``settings.beta_end``.

    Parameters
    ----------
    target : dict
        From :func:`make_target` or :func:`scene_target`.
    settings : SMCSettings, optional
        Defaults: the published baseline (design §6).
    checkpoint_path : str, optional
        Resumed if it exists; the stored settings, algorithm version and target fingerprint must match.
    time_budget : float, optional
        Seconds for this call; the run stops between work units and resumes exactly.
    stop_after : int, optional
        Testing: stop after this many work units (initialization, a stage's selection, its calibration, one
        sweep, a commit).
    probe : callable, optional
        Evaluation only (never an input to the algorithm): called at each stage's selection as
        ``probe(beta=, beta_new=, theta=, V=, logW=, seeds=, roots=)`` with the population before resampling, its
        normalized log weights at beta_new and the selected seed indices; its return value (small, picklable) is
        stored in the stage's record under "probe". It must not consume the run's random streams.

    Returns
    -------
    dict: the state, with ``status`` ("done", "stopped", "stopped: <reason>"), ``beta``, ``theta``, ``V``,
    ``roots``, ``log_Z``, ``records`` (one per stage) and ``pending`` (a stage in progress).
    """
    s = settings or SMCSettings()
    t_call = time.time()
    deadline = None if time_budget is None else t_call + float(time_budget)
    M, dtype = int(s.n_seeds), _float_dtype()
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        st = load_checkpoint(checkpoint_path)
        if not s.matches(st["settings"]):
            raise SMCStop(f"checkpoint settings differ: stored {st['settings']}, given {s.to_dict()}")
        if st["version"] != ALGORITHM_VERSION:
            raise SMCStop(f"checkpoint written by algorithm version {st['version']}, this is {ALGORITHM_VERSION}")
        if target.get("fingerprint") is not None and st.get("fingerprint") != target["fingerprint"]:
            raise SMCStop("checkpoint target fingerprint differs from this target")
        if st["status"] == "done":
            return st
    else:
        st = None
    units = 0
    bar = None
    if progress:
        try:
            from ..utils.progress import tqdm
            bar = tqdm(initial=0 if st is None else st["stage"], unit="stage",
                       desc=f"waste-free SMC (M = {M}{', baseline' if s.is_baseline else ', EXTENSION'})")
        except ImportError:
            pass

    def stop(reason=None):
        st["status"] = "stopped" if reason is None else f"stopped: {reason}"
        st["seconds"] += time.time() - t_unit
        _save(checkpoint_path, st)

    def out_of_time():
        return ((deadline is not None and time.time() > deadline)
                or (stop_after is not None and units >= int(stop_after)))

    t_unit = time.time()
    if st is None:                                           # ---- initialization: exact draws of q
        n0 = s.n_initial
        theta = np.asarray(target["sample_reference"](_rng(s, 0, _R_INIT, 0), n0), np.float32)
        V = np.asarray(_batched(_compiled(target, "V"), [jnp.asarray(theta, dtype)], s.batch_size, n0), float)
        if not np.all(np.isfinite(V)):
            raise SMCStop(f"{int(np.sum(~np.isfinite(V)))} initial draw(s) with non-finite V")
        st = {"version": ALGORITHM_VERSION, "settings": s.to_dict(), "baseline": s.is_baseline,
              "fingerprint": target.get("fingerprint"), "reference": target.get("reference"),
              "status": "running", "stage": 0, "beta": 0.0, "theta": theta, "V": V,
              "S": _summaries(target, theta), "roots": np.arange(n0), "log_Z": 0.0, "records": [],
              "eps_max": float(s.epsilon_initial), "L_max": int(s.L_max_initial), "pending": None,
              "independence_active": s.independence != "off",
              "seconds": time.time() - t_unit}
        _save(checkpoint_path, st)
        units += 1
    st["status"] = "running"

    while True:
        t_unit = time.time()
        pend = st["pending"]
        if pend is None:
            if st["beta"] >= s.beta_end:
                st["status"] = "done"
                break
            if out_of_time():
                stop()
                break
            # ---- selection: next beta, weights, seeds
            N = len(st["V"])
            logW0 = np.full(N, -np.log(N))
            try:
                b_new, ess_frac = next_beta(logW0, st["V"], st["beta"], s.ess_target, s.beta_end)
                logW, logR = reweight(logW0, st["V"], b_new - st["beta"])
            except SMCStop as err:
                stop(str(err))
                break
            r = _rng(s, st["stage"] + 1, _R_SELECT, 0)
            seeds = (multinomial_resample(logW, M, r) if s.seed_selection == "multinomial"
                     else systematic_resample(logW, r, m=M))
            st["pending"] = pend = {"phase": "metric", "beta_new": float(b_new), "delta": float(b_new - st["beta"]),
                                    "ess_fraction": float(ess_frac), "logR": float(logR), "logW": logW,
                                    "seeds": seeds, "band": _band_index(target, b_new), "seconds": 0.0}
            if probe is not None:
                pend["probe"] = probe(beta=float(st["beta"]), beta_new=float(b_new), theta=st["theta"], V=st["V"],
                                      logW=np.asarray(logW), seeds=np.asarray(seeds), roots=st["roots"])
            pend["seconds"] += time.time() - t_unit
            _save(checkpoint_path, st)
            units += 1
            _progress(bar, st)
            continue
        if out_of_time():
            stop()
            break
        stage = st["stage"] + 1
        k = pend["band"]
        phase_before = pend["phase"]
        if pend["phase"] == "metric":                        # ---- metric of the stage
            try:
                pend["metric"], pend["metric_info"] = _stage_metric(target, s, st, pend)
            except SMCStop as err:
                stop(str(err))
                break
            if s.collective_slices:
                pend["cslice"], pend["cslice_info"] = _collective_slice_patterns(target, st, pend)
            pend["phase"] = "calibrate"
        elif pend["phase"] == "calibrate":                   # ---- Buchholz PR (discarded pilot transitions)
            th0 = st["theta"][pend["seeds"]]
            if s.pretuning == "fixed":
                pend["dist"] = {"eps": np.array([float(s.fixed_epsilon)]), "L": np.array([int(s.fixed_L)]),
                                "p": np.ones(1)}
                pend["pr_info"] = {"fixed": True}
            else:
                r = _rng(s, stage, _R_PILOT, 0)
                eps = r.uniform(0.0, st["eps_max"], M)
                L = r.integers(1, st["L_max"] + 1, M)
                kern = _kernel(target, s, k, False)
                out_p = _hmc_call(kern, _chain_keys(s, stage, _R_PILOT_KEY, 0, M), th0, eps, L,
                                  pend["beta_new"], pend["metric"], s.batch_size)
                dH, acc, j2, dv = out_p[2], out_p[3], out_p[4], out_p[6]
                try:
                    pend["dist"], info = pretune_update(eps, L, dH, acc, j2, st["L_max"], s)
                except SMCStop as err:
                    stop(str(err))
                    break
                info["pilot_divergent"] = int(np.sum(dv))
                if s.step_limit == "pilot_divergence":
                    ediv = pk.energy_divergent(out_p)                 # energy divergences only (not cap / boundary)
                    try:
                        eps_s = pilot_step_limit(eps, ediv)
                    except SMCStop as err:
                        stop(f"stage {stage}: {err}")
                        break
                    sl = {"rule": "pilot_divergence", "pilot_size": int(len(eps)),
                          "energy_divergences": int(ediv.sum()),
                          "smallest_diverging": float(eps[ediv].min()) if ediv.any() else None, "eps_s": eps_s,
                          "limited_mass": 0.0, "selected_mean_L": info["selected_mean_L"]}
                    if eps_s is not None:
                        d0 = pend["dist"]
                        sl["limited_mass"] = float(d0["p"][d0["eps"] > eps_s].sum())
                        pend["dist"] = limit_step_distribution(d0, eps_s)
                        sl["selected_mean_L"] = float(pend["dist"]["p"] @ pend["dist"]["L"])
                    info["step_limit"] = sl
                pend["pr_info"] = info
            pend.update(phase="chains", chain_theta=[th0], chain_V=[st["V"][pend["seeds"]]],
                        chain_S=None if st["S"] is None else [st["S"][pend["seeds"]]],
                        P_target=s.p0, taus=[], accepted=[], divergent=[], acc_prob=[],
                        independence=bool(st.get("independence_active", False)), ind_accepted=[],
                        slice_evals=[])
        elif pend["phase"] == "chains":                      # ---- one sweep, or a P decision
            P_now = len(pend["chain_theta"])
            if P_now < pend["P_target"]:
                j = P_now                                     # sweep index within the stage (1-based)
                r = _rng(s, stage, _R_SWEEP, j)
                d = pend["dist"]
                idx = r.choice(len(d["p"]), size=M, p=d["p"])
                kern = _kernel(target, s, k, s.slices)
                th, V = pend["chain_theta"][-1], pend["chain_V"][-1]
                # the sweep's blocks (HMC; collective slices; independence) run in a uniformly random order drawn
                # independently of the state: the sweep kernel is the average over all orders of compositions of
                # reversible kernels, which is reversible (each order's adjoint is the reversed order)
                ind = pend.get("independence", False)
                blocks = ["H"] + (["S"] if s.collective_slices else []) + (["I"] if ind else [])
                order = list(_rng(s, stage, _R_ORDER, j).permutation(blocks)) if len(blocks) > 1 else blocks
                n_ind = 0
                for blk in order:
                    if blk == "H":
                        out_h = _hmc_call(kern, _chain_keys(s, stage, _R_SWEEP_KEY, j, M),
                                          th, d["eps"][idx], d["L"][idx],
                                          pend["beta_new"], pend["metric"], s.batch_size)
                        th, V, acc, take, dv = out_h[0], out_h[1], out_h[3], out_h[5], out_h[6]
                        if len(out_h) > 7:                    # reflective affine kernel: collision counts
                            pend.setdefault("collisions", []).append(float(np.mean(out_h[7])))
                            if len(out_h) > 8:                # collisions after a zero-length step
                                pend.setdefault("zero_collisions", []).append(float(np.mean(out_h[8])))
                            if len(out_h) > 10:               # largest drift; cap rejections, per chain of the stage
                                pend["max_drift_collisions"] = max(int(pend.get("max_drift_collisions", 0)),
                                                                   int(np.max(out_h[9])))
                                # the tail of the transitions' largest per-drift collision count, in power-of-2 bins
                                # (bin 0: none, bin j >= 1: [2^(j-1), 2^j)), for choosing a cap from data
                                md = np.asarray(out_h[9], np.int64)
                                bins = np.where(md > 0, np.floor(np.log2(np.maximum(md, 1))).astype(int) + 1, 0)
                                h = np.bincount(bins)
                                hh = pend.setdefault("max_drift_hist", [])
                                hh.extend([0] * (len(h) - len(hh)))
                                for i_, v_ in enumerate(h):
                                    hh[i_] += int(v_)
                                cb = pend.setdefault("cap_by_chain", np.zeros(M, np.int64))
                                cb += np.asarray(out_h[10], bool)
                            if len(out_h) > 11:               # boundary rejections (luminosity shear), per chain
                                bb = pend.setdefault("boundary_by_chain", np.zeros(M, np.int64))
                                bb += np.asarray(out_h[11], bool)
                    elif blk == "S":
                        th, V, ne = _batched(_compiled(target, "cslice", int(s.collective_slice_max_steps)),
                                             [_chain_keys(s, stage, _R_SLICE_KEY, j, M),
                                              jnp.asarray(th, _float_dtype())], s.batch_size, M,
                                             shared=(jnp.asarray(pend["beta_new"], _float_dtype()),
                                                     jnp.asarray(pend["cslice"]), jnp.asarray(1.0, _float_dtype())))
                        pend["slice_evals"].append(float(np.mean(ne)))
                    else:
                        th, V, n_ind = _independence_step(target, s, stage, j, np.asarray(th, np.float32), V,
                                                          pend["beta_new"])
                    th, V = np.asarray(th, np.float32), np.asarray(V, float)
                if ind:
                    pend["ind_accepted"].append(int(n_ind))
                if not np.all(np.isfinite(V)):
                    stop("non-finite V after a sweep")
                    break
                pend["chain_theta"].append(np.asarray(th, np.float32))
                pend["chain_V"].append(V)
                if pend["chain_S"] is not None:
                    pend["chain_S"].append(_summaries(target, th))
                pend["accepted"].append(float(np.mean(take)))
                pend["acc_prob"].append(float(np.mean(acc)))
                pend["divergent"].append(int(np.sum(dv)))
            else:
                tau_v, detail = _monitored_taus(target, s, pend)
                tau, limit = tau_v, "V"
                for name, t in detail.items():
                    if t is not None and np.isfinite(t) and t > tau:
                        tau, limit = t, name
                pend["taus"].append((P_now, tau))
                pend.setdefault("taus_detail", []).append({"P": P_now, "limit": limit, "V": tau_v, **detail})
                if not s.fixed_P and not P_now > s.kappa * tau:
                    if not np.isfinite(tau_v):
                        stop(f"stage {stage}: tau of V undefined at P = {P_now} (incomplete stage)")
                        break
                    if s.max_chain_length is not None and 2 * P_now > int(s.max_chain_length):
                        stop(f"stage {stage}: P = {P_now} <= kappa tau = {s.kappa * tau:.3g} and doubling exceeds "
                             f"max_chain_length {s.max_chain_length} (incomplete stage)")
                        break
                    pend["P_target"] = 2 * P_now
                    _say(f"[smc] stage {stage}: beta {pend['beta_new']:.4g}, P {P_now} -> {2 * P_now} (tau "
                         f"{tau:.3g}, {limit})", verbose, bar)
                else:
                    pend["phase"] = "commit"
        elif pend["phase"] == "commit":                      # ---- the new population, exactly once
            P = len(pend["chain_theta"])
            th = np.stack(pend["chain_theta"], axis=1)                       # (M, P, d): chain-major
            seeds = pend["seeds"]
            fam = np.bincount(st["roots"][seeds])
            fam = fam[fam > 0] / M
            rec = {"stage": stage, "beta_new": pend["beta_new"], "delta": pend["delta"],
                   "ess_fraction": pend["ess_fraction"], "logR": pend["logR"],
                   "log_Z": st["log_Z"] + pend["logR"], "band": k,
                   "band_beta": None if target["band_betas"] is None else target["band_betas"][k],
                   "n_distinct_seeds": int(len(np.unique(seeds))), "n_roots": int(len(fam)),
                   "largest_family": float(fam.max()), "metric": pend["metric_info"], "pretuning": pend["pr_info"],
                   "P": P, "taus": pend["taus"], "taus_detail": pend.get("taus_detail", []),
                   "acceptance": float(np.mean(pend["accepted"])),
                   "acc_prob": float(np.mean(pend["acc_prob"])), "divergent": int(np.sum(pend["divergent"])),
                   "independence_acceptance": (float(np.sum(pend["ind_accepted"])) / (M * len(pend["ind_accepted"]))
                                               if pend.get("ind_accepted") else None),
                   "collective_slices": (dict(pend["cslice_info"], mean_evaluations=float(np.mean(pend["slice_evals"])))
                                         if pend.get("slice_evals") else None),
                   "collisions_per_transition": (float(np.mean(pend["collisions"])) if pend.get("collisions")
                                                 else None),
                   "zero_collisions_per_transition": (float(np.mean(pend["zero_collisions"]))
                                                      if pend.get("zero_collisions") else None),
                   "max_drift_collisions": pend.get("max_drift_collisions"),
                   "max_drift_hist": pend.get("max_drift_hist"),
                   # cap rejections (also counted in "divergent"): total, chains rejected in >= 2 sweeps, worst chain
                   "cap_rejections": (None if pend.get("cap_by_chain") is None else
                                      {"total": int(pend["cap_by_chain"].sum()),
                                       "chains_repeated": int(np.sum(pend["cap_by_chain"] >= 2)),
                                       "max_per_chain": int(pend["cap_by_chain"].max())}),
                   # boundary rejections (amplitude left its box under the shear; also counted in "divergent")
                   "boundary_rejections": (None if pend.get("boundary_by_chain") is None else
                                           {"total": int(pend["boundary_by_chain"].sum()),
                                            "chains_repeated": int(np.sum(pend["boundary_by_chain"] >= 2)),
                                            "max_per_chain": int(pend["boundary_by_chain"].max())}),
                   "V_quantiles": np.percentile(np.concatenate(pend["chain_V"]), [5, 50, 95]),
                   "probe": pend.get("probe"),
                   "seconds": pend["seconds"] + (time.time() - t_unit)}
            st["theta"] = th.reshape(M * P, -1)
            st["V"] = np.stack(pend["chain_V"], axis=1).reshape(M * P)
            st["S"] = (None if pend["chain_S"] is None
                       else np.stack(pend["chain_S"], axis=1).reshape(M * P, -1))
            st["roots"] = np.repeat(st["roots"][seeds], P)
            st["log_Z"] += pend["logR"]
            st["beta"] = pend["beta_new"]
            st["stage"] = stage
            if s.pretuning != "fixed":
                st["eps_max"] = pend["pr_info"]["eps_next"]
                st["L_max"] = pend["pr_info"]["L_max_next"]
            if (s.independence == "until_zero" and pend.get("independence")
                    and int(np.sum(pend.get("ind_accepted", []))) == 0):
                st["independence_active"] = False                # no proposal accepted in this stage: off
            if s.replay_dir:
                _write_replay(s, stage, pend, P)
            st["records"].append(rec)
            st["pending"] = None
            st["seconds"] += rec["seconds"]
            _save(checkpoint_path, st)
            units += 1
            pr = rec["pretuning"]
            lim = rec["taus_detail"][-1]["limit"] if rec["taus_detail"] else "V"
            _say(f"[smc] stage {stage:3d}: beta {st['beta']:.6g}, P {P} (tau {rec['taus'][-1][1]:.3g}, {lim}), "
                 f"acceptance {rec['acceptance']:.2f}"
                 + ("" if rec["independence_acceptance"] is None
                    else f", independence {rec['independence_acceptance']:.3f}")
                 + ("" if pr.get("fixed") else f", eps* {pr['eps_next']:.3g}, L_max {pr['L_max_next']}")
                 + f", seeds {rec['n_distinct_seeds']}, roots {rec['n_roots']}, log Z {st['log_Z']:.3f}, "
                   f"{rec['seconds']:.1f} s", verbose, bar)
            if bar is not None:
                bar.update(1)
                bar.set_postfix_str(f"beta {st['beta']:.4g}, P {P}")
            continue
        pend["seconds"] += time.time() - t_unit
        # checkpoint at phase changes and block ends (a stop saves the partial block; replay is deterministic)
        block_end = pend["phase"] == "chains" and len(pend["chain_theta"]) == pend["P_target"]
        if pend["phase"] != phase_before or block_end:
            _save(checkpoint_path, st)
        units += 1
        _progress(bar, st)
    if st["status"] == "done":
        _save(checkpoint_path, st)
    if bar is not None:
        bar.set_postfix_str(f"beta {st['beta']:.4g}, {st['status']}")
        bar.close()
    return st


def final_population(st):
    """The population of the last committed stage: ``theta`` ``(M P, ndim)`` chain-major (state m P + t is position
    t of chain m, t = 0 its seed), equal ``weights``, ``chain``, ``position``, ``root``, ``V``, ``S``, ``log_Z``,
    ``beta``. A correlated approximation to pi_beta, not independent draws."""
    if not st["records"]:
        raise SMCStop("no committed stage")
    P = st["records"][-1]["P"]
    n = len(st["V"])
    M = n // P
    return {"theta": st["theta"], "V": st["V"], "S": st["S"], "weights": np.full(n, 1.0 / n),
            "chain": np.repeat(np.arange(M), P), "position": np.tile(np.arange(P), M), "root": st["roots"],
            "log_Z": st["log_Z"], "beta": st["beta"], "P": P, "M": M, "complete": st["status"] == "done"}
