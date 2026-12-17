"""
production.py -- the production configuration of the scene sampler.

One explicit configuration instead of settings inherited from old
checkpoints or the generic driver's defaults: the measured baseline
(``todo/history.md``, geometry and local kernels; ``todo/cleanup_review.md``).

- Reference: exact joint prior draws (the hot end of the ladder).
- Coordinates, composed into one transform per preconditioner band
  (:func:`~spased.dev.regional.jax_pt.build_tempered_preconditioners`):
  amplitude map and bound transforms -> reference shift -> per-pixel and
  shared blocks -> coarse spatial correction -> per-temperature adapted
  metric (diagonal + low rank) -> HMC with identity mass.
- Local kernel: fixed-length HMC; trajectory lengths calibrated by NUTS
  sweeps inside warmup (x ``hmc_length_scale``), frozen for production.
- Collective spatial slice moves; independence proposals from the reference.
- Adaptive non-reversible replica exchange (ladder and replica count from the
  run's own swap statistics).

Entry points:

- :data:`PRODUCTION_SETTINGS`: the settings, passed to
  :func:`~spased.dev.regional.jax_pt.run_replica_exchange`: the ``kernel``,
  ``warmup`` and ``preconditioners`` sections of the packaged
  ``sampling.default.yaml`` (:meth:`SamplingConfig.production_settings`), the
  single source of these defaults.
- :func:`run_production_ladder`: that call with the settings applied; the
  result carries a ``manifest``. :func:`production_feasibility`: the short
  cost screen in the same configuration.
- :func:`sampler_manifest`: a compact description of any replica-exchange
  result (target, coordinate stack, warmup, frozen kernel, ladder,
  diagnostics).
"""

import numpy as np

from .jax_pt import run_replica_exchange, pt_feasibility, pt_report, DRIVER_REVISION
from ...utils.observations import image_observations

__all__ = ["PRODUCTION_SETTINGS", "run_production_ladder", "production_feasibility",
           "sampler_manifest"]


def _default_production_settings():
    from .config import SamplingConfig
    return SamplingConfig.load_default().production_settings()


PRODUCTION_SETTINGS = _default_production_settings()

# production settings that are fixed, not tunable, in this configuration
_FIXED = {"local_kernel": ("hmc",), "reference": ("auto", "prior")}


def run_production_ladder(observations, model, sps, spatial_priors=None,
                          preconditioners=None, **kwargs):
    """Replica exchange for a scene model in the production configuration.

    :func:`~spased.dev.regional.jax_pt.run_replica_exchange` with
    :data:`PRODUCTION_SETTINGS`. Keyword arguments override the settings
    (e.g. ``num_sweeps``, ``time_budget``, ``checkpoint_path``,
    ``continue_from``, ``metric="diag"``, ``batch_size``) and are recorded in
    the manifest as overrides; the hierarchical stages' options
    (``exchange=False``, ``region=``) are allowed. The local kernel stays
    fixed-length HMC with NUTS-calibrated lengths and the reference the
    exact prior.

    Set ``model.emulator`` and ``model.theta`` (the centring reference)
    first, as for ``run_replica_exchange``.

    Returns
    -------
    dict
        The ``run_replica_exchange`` result, plus ``manifest``
        (:func:`sampler_manifest`).
    """
    observations = image_observations(observations, model.pixel_grid)
    settings, overrides = _settings(kwargs, "run_production_ladder")
    result = run_replica_exchange(observations, model, sps, spatial_priors=spatial_priors,
                                  preconditioners=preconditioners, **settings)
    result["manifest"] = sampler_manifest(result, model=model, overrides=overrides)
    return result


def production_feasibility(observations, model, sps, spatial_priors=None,
                           preconditioners=None, **kwargs):
    """:func:`~spased.dev.regional.jax_pt.pt_feasibility` (short ladder rounds and
    a projected cost) in the production configuration; keyword arguments as
    for :func:`run_production_ladder` and ``pt_feasibility`` (``rounds``,
    ``max_replicas``, ``time_budget``, ``continue_from``)."""
    observations = image_observations(observations, model.pixel_grid)
    settings, _ = _settings(kwargs, "production_feasibility")
    # the feasibility rounds replace the warmup schedule; its replica cap is
    # its own unless given
    for key in ("warmup_rounds", "step_adapt_sweeps", "max_replicas"):
        if key not in kwargs:
            settings.pop(key, None)
    return pt_feasibility(observations, model, sps, spatial_priors=spatial_priors,
                          preconditioners=preconditioners, **settings)


def _settings(kwargs, who):
    """:data:`PRODUCTION_SETTINGS` updated by ``kwargs``, and the overrides."""
    for key, allowed in _FIXED.items():
        if key in kwargs and kwargs[key] not in allowed:
            raise ValueError(f"{who}: {key}={kwargs[key]!r} is not part of the production "
                             f"configuration (allowed: {allowed})")
    settings = dict(PRODUCTION_SETTINGS)
    overrides = {k: v for k, v in kwargs.items()
                 if k in settings and not _same(v, settings[k])}
    settings.update(kwargs)
    return settings, overrides


def _same(a, b):
    try:
        return bool(a == b)
    except Exception:
        return a is b


def _band_stack(pc):
    """The coordinate factors of one preconditioner band, physical side first."""
    stack = []
    am = pc.get("amplitude_map")
    if am is not None and am.get("names"):
        stack.append(f"amplitude map ({', '.join(am['names'])})")
    stack.append("bound transforms")
    stack.append("reference shift")
    if pc.get("mass_chol") is not None:
        stack.append("per-pixel blocks")
    sc = pc.get("shared_coupling")
    if sc is not None:
        K = np.asarray(sc.get("K", 0.0))
        coupled = bool(K.size and np.any(K != 0))
        stack.append("shared block" + (" with photometric coupling (K != 0)" if coupled else ""))
    cc = pc.get("coarse_correction")
    if cc is not None:
        ev = np.asarray(cc.get("eigenvalues", []), dtype=float)
        stack.append(f"coarse correction (patch {int(cc['patch'])}, {ev.size} coarse unknowns)")
    return stack


def sampler_manifest(result, model=None, overrides=None):
    """Compact description of a replica-exchange result.

    Parameters
    ----------
    result : dict
        A result or checkpoint of :func:`run_replica_exchange` (or
        :func:`run_production_ladder`).
    model : Model, optional
        Adds the grid, the free parameters and whether the photometry
        emulator was set.
    overrides : dict, optional
        Settings that differed from :data:`PRODUCTION_SETTINGS`.

    Returns
    -------
    dict with ``target``, ``coordinates`` (per band: ``beta`` and the factor
    stack; the adapted metric on top), ``warmup``, ``kernel`` (frozen
    production settings and step sizes), ``ladder``, ``diagnostics``
    (:func:`pt_report` without printing), ``partition`` and ``weights``
    (None until the hierarchical stages run), ``overrides``,
    ``driver_revision``.
    """
    s = result.get("settings", {})
    target = {"reference": result.get("reference"), "ndim": result.get("ndim"),
              "n_summaries": len(result.get("summary_names", [])),
              "region": result.get("region") is not None,
              "exchange": s.get("exchange", True)}
    if model is not None:
        lay = model.layout
        target.update({
            "grid": tuple(int(n) for n in lay.grid_shape),
            "free_spatial": [n for n in lay.spatial_names if n in model.theta_index],
            "free_shared": [n for n in lay.shared_names if n in model.theta_index],
            "emulator": getattr(model, "emulator", None) is not None})
    pcs = result.get("preconditioners") or []
    metric = s.get("metric", "fixed")
    coords = {"bands": [{"beta": float(pc["beta"]), "stack": _band_stack(pc)} for pc in pcs],
              "metric": metric if metric == "fixed"
              else f"{metric} per temperature slot (rank {s.get('metric_rank')})"
              if metric == "lowrank" else f"{metric} per temperature slot",
              "kernel_mass": "identity"}
    rounds = [r for r in result.get("rounds", []) if "attempts" in r]
    warmup = {"rounds": len(rounds),
              "replicas": [len(r["betas"]) for r in rounds],
              "Lambda": [float(r["Lambda"]) for r in rounds],
              "hmc_calibration": (f"NUTS sweeps, {s.get('hmc_calibration_fraction')} of each "
                                  f"phase (>= {s.get('hmc_calibration_min')})"
                                  if s.get("local_kernel") == "hmc" else None),
              "finished": result.get("warmup_end") is not None}
    eps = np.asarray(result.get("step_size", []), dtype=float)
    kernel = {"local_kernel": s.get("local_kernel"),
              "hmc_length_scale": s.get("hmc_length_scale"),
              "hmc_jitter": s.get("hmc_jitter"),
              "target_acceptance": s.get("target_acceptance"),
              "independence": s.get("independence"),
              "step_size_range": (float(eps.min()), float(eps.max())) if eps.size else None,
              "slices": (f"{s['slice_patterns_per_sweep']} patterns per sweep"
                         if s.get("slices") else s.get("slices"))}
    betas = np.asarray(result.get("betas", []), dtype=float)
    ladder = {"n_replicas": int(betas.size), "beta_1": float(betas[1]) if betas.size > 1 else None,
              "Lambda": result.get("Lambda"), "round_trips": result.get("round_trips"),
              "tours": result.get("tours"), "ladder_capped": result.get("ladder_capped")}
    diag = pt_report(result, verbose=False) if "betas" in result else {}
    diagnostics = {k: diag.get(k) for k in ("hours", "min_ess", "worst_summary",
                                             "tour_jump", "sweep_jump", "frozen_fraction")}
    diagnostics.update({"exploration_unresolved": result.get("exploration_unresolved"),
                        "unresolved_reasons": list(result.get("unresolved_reasons", [])),
                        "stopped_early": bool(result.get("stopped_early", False)),
                        "region_outside": result.get("region_outside"),
                        "timing": dict(result.get("timing", {}))})
    return {"target": target, "coordinates": coords, "warmup": warmup, "kernel": kernel,
            "ladder": ladder, "diagnostics": diagnostics, "partition": None, "weights": None,
            "overrides": dict(overrides or {}),
            "driver_revision": s.get("driver_revision", DRIVER_REVISION)}
