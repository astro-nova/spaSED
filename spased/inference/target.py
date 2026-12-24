"""
target.py -- the inference target: what a sampler needs to know about a posterior.

A :class:`Target` is the tempered family ``pi_beta(theta) ∝ q(theta) exp(beta V(theta))`` in physical coordinates:

- ``log_reference(theta)`` = log q, an exactly sampleable reference (the joint prior when its draws are exact; see
  :func:`scene_reference` otherwise) and ``sample_reference(rng, n)`` its independent draws;
- ``V_theta(theta)`` = ln p + ln L - ln q (the log-likelihood when q is the prior), tempered by beta;
- the prior box ``lo``, ``hi`` (the move box, a hair inside the bounds);
- ``collective``: the galaxy-wide directions (each free shared parameter and a uniform shift of each spatial
  field), ``metric_parts`` (continuity structure, weighted predictions and the scalable metric's structure), the
  regional ``summary_matrix`` for records, and optional named physical ``quantity_fn`` for records;
- ``fingerprint`` / ``fingerprint_parts``: the target's identity (a resumed sampler must have the same posterior).

It is a ``dict`` (the samplers' historical interface; the keys above are the contract) with the documented keys as
attributes. :func:`scene_target` builds it for a scene :class:`~spased.models.Model`; :func:`make_target` from
functions (toy targets, tests). Nothing here samples.

The scene construction is a copy of the development path (``spased.dev.smc_mutation.scene_target`` on an identity
preconditioner band, with ``spased.fitting.jax_pt``'s reference split), without the preconditioner bands or the
slice configuration, so a model with no spatial parameters works too. The density, the box and the fingerprint
parts are the same, so a run started with the development target resumes with this one.
"""

import numpy as np

from .errors import SamplerStop

__all__ = ["Target", "make_target", "scene_target", "scene_reference", "collective_directions",
           "collective_matrix", "summaries", "summary_names", "physical_space", "quantities", "scene_log_coordinates"]


class Target(dict):
    """The inference target (see the module docstring for the keys). A ``dict`` with attribute access to the
    documented keys; compiled kernels are cached under private keys (never pickled: a target holds JAX
    functions and is rebuilt from the model)."""

    _KEYS = ("V_theta", "log_reference", "sample_reference", "lo", "hi", "ndim", "names", "collective",
             "metric_parts", "shear", "summary_matrix", "summary_names", "quantity_fn", "quantity_names",
             "fingerprint", "fingerprint_parts", "reference", "extras", "log_coordinates")

    def __getattr__(self, name):
        if name in Target._KEYS:
            return self.get(name)
        raise AttributeError(name)

    def __getstate__(self):
        raise TypeError("a Target holds compiled functions and is not saved: rebuild it from the model "
                        "(scene_target) and the run's settings")

    def __repr__(self):
        return (f"Target(ndim {self.get('ndim')}, reference: {self.get('reference')}, collective "
                f"{len((self.get('collective') or {}).get('names', []))}, summaries "
                f"{len(self.get('summary_names') or [])}, quantities {len(self.get('quantity_names') or [])})")


def make_target(V_theta, sample_reference, ndim, *, log_reference, lo, hi, names=None, collective=None,
                metric_parts=None, shear=None, summary_matrix=None, summary_names=None, quantity_fn=None,
                quantity_names=None, fingerprint=None, fingerprint_parts=None, reference="exact draws of q",
                extras=None):
    """A :class:`Target` from functions. ``V_theta``, ``log_reference``: JAX functions of one physical state;
    ``sample_reference(rng, n)``: exact independent draws of q ``(n, ndim)``; ``lo``, ``hi``: the move box
    ``(ndim,)``. ``collective``: ``{"names", "directions" (k, ndim)}`` with non-zero row sums. ``quantity_fn``:
    a host function ``theta (n, ndim) -> (n, len(quantity_names))`` recorded per sweep (optional)."""
    d = int(ndim)
    lo, hi = np.asarray(lo, float).reshape(-1), np.asarray(hi, float).reshape(-1)
    if lo.shape != (d,) or hi.shape != (d,):
        raise ValueError("make_target: lo, hi must be (ndim,)")
    if collective is not None:
        D = np.asarray(collective["directions"], np.float64)
        if D.ndim != 2 or D.shape[1] != d or np.any(D.sum(axis=1) == 0):
            raise ValueError("collective directions: (k, ndim) rows with non-zero sums")
        collective = {"names": list(collective["names"]), "directions": D}
    if (quantity_fn is None) != (quantity_names is None):
        raise ValueError("make_target: give quantity_fn and quantity_names together")
    return Target(V_theta=V_theta, log_reference=log_reference, sample_reference=sample_reference, ndim=d,
                  lo=lo, hi=hi, names=None if names is None else list(names), collective=collective,
                  metric_parts=metric_parts, shear=shear,
                  summary_matrix=None if summary_matrix is None else np.asarray(summary_matrix, np.float64),
                  summary_names=None if summary_names is None else list(summary_names),
                  quantity_fn=quantity_fn, quantity_names=None if quantity_names is None else list(quantity_names),
                  fingerprint=fingerprint, fingerprint_parts=fingerprint_parts, reference=reference,
                  extras=dict(extras or {}), _compiled={})


# ---------------------------------------------------------------------------
# collective coordinates and summaries
# ---------------------------------------------------------------------------

def collective_directions(model):
    """The galaxy-wide directions of a scene, from the model's structure (the same rule on every image): each
    free shared parameter (per component) and a uniform shift of each free spatial parameter (per component) over
    the whole grid. Returns ``{"names", "directions"}`` with ``directions`` ``(k, ndim)``."""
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


def collective_matrix(target):
    """``(ndim, k)``: physical theta -> collective coordinates (shared values, grid means)."""
    D = np.asarray(target["collective"]["directions"], np.float64)
    return (D / D.sum(axis=1, keepdims=True)).T


def summaries(target, theta):
    """Per state: the collective coordinates (shared values, grid means), then the regional summaries
    (``summary_matrix``), float64 ``(n, n_summ)``. The records' ``S``."""
    th = np.asarray(theta, np.float64)
    C = th @ collective_matrix(target)
    A = target.get("summary_matrix")
    return C if A is None else np.concatenate([C, th @ A], axis=1)


def summary_names(target):
    return [f"mean {n}" for n in target["collective"]["names"]] + list(target.get("summary_names") or [])


def quantities(target, theta):
    """The target's named physical quantities of states ``theta`` ``(n, ndim)`` (float64), or None."""
    fn = target.get("quantity_fn")
    return None if fn is None else np.asarray(fn(np.atleast_2d(np.asarray(theta, np.float64))), np.float64)


def scene_log_coordinates(model, sps):
    """``{"names", "idx"}``: the free parameters whose component asks for log sampling (``Parameter.coordinate``) and
    their theta indices, or None. A lower prior bound at or below zero is refused by name."""
    declared = getattr(sps, "sampling_coordinates", dict)()
    names = [n for n, kind in declared.items() if kind == "log" and n in model.theta_index]
    if not names:
        return None
    lo = np.asarray(model.layout.bounds()[0], float)
    all_idx = np.arange(model.ndim)
    idx = [all_idx[model.theta_index[n]].reshape(-1) for n in names]
    for n, i in zip(names, idx):
        if not np.all(lo[i] > 0):
            raise ValueError(f"Parameter '{n}' is declared coordinate=\"log\" but its prior reaches "
                             f"{float(np.min(lo[i])):g}; give the prior a lower bound above zero, or run with "
                             "coordinates=\"physical\"")
    return {"names": names, "idx": np.concatenate(idx)}


def physical_space(target, shear=False, coordinates="physical"):
    """The target's physical space for :mod:`spased.inference.physical_kernel` (cached on the target), with or
    without the luminosity shear of its declared amplitudes. ``coordinates="declared"``: the parameters in
    ``target["log_coordinates"]`` are sampled in their logarithm (exact Jacobian; the same density)."""
    from . import physical_kernel as pk
    log = coordinates == "declared"
    if log and target.get("log_coordinates_error"):
        raise ValueError(target["log_coordinates_error"])
    if log and target.get("log_coordinates") is None:
        raise ValueError("coordinates='declared': no free parameter of this target declares a sampling coordinate "
                         "(Parameter(..., coordinate=\"log\") in its component); use coordinates='physical'")
    key = ("space", bool(shear), "log") if log else ("space", bool(shear))
    cache = target.setdefault("_compiled", {})
    if key not in cache:
        if shear and target.get("shear") is None:
            raise ValueError("shear=True: the target declares no amplitude parameters to shear")
        cache[key] = pk.make_space(target["log_reference"], target["V_theta"], target["lo"], target["hi"],
                                   target["ndim"], metric_parts=target.get("metric_parts"),
                                   collective=target.get("collective"),
                                   shear=target.get("shear") if shear else None,
                                   log_idx=target["log_coordinates"]["idx"] if log else None)
    return cache[key]


# ---------------------------------------------------------------------------
# scene targets
# ---------------------------------------------------------------------------

def _split_continuity(model, spatial_priors, names):
    """``(kept, moved)``: the spatial priors without the continuity terms of the maps ``names``, and those terms
    as their own ContinuityPriors."""
    from ..priors import SpatialPriorSet
    from ..fitting.prior_draws import _is_a
    from ..priors.continuity_prior import ContinuityPrior
    names = [str(n) for n in names]
    if not names:
        raise ValueError("tempered_continuity: name at least one map")
    lay = model.layout
    bad = [n for n in names if n not in model.theta_index or n not in lay.spatial_names]
    if bad:
        raise ValueError(f"tempered_continuity: {bad} are not free spatial parameters")
    kept, moved, found = [], [], set()
    for p in (spatial_priors.priors if spatial_priors is not None else []):
        here = [n for n in p.pixel_sigma if n in names] if _is_a(p, ContinuityPrior) else []
        if not here:
            kept.append(p)
            continue
        found.update(here)
        rest = {n: s for n, s in p.pixel_sigma.items() if n not in here}
        if rest:
            kept.append(type(p)(rest))
        moved.append(type(p)({n: p.pixel_sigma[n] for n in here}))
    missing = sorted(set(names) - found)
    if missing:
        raise ValueError(f"tempered_continuity: {missing} have no ContinuityPrior")
    return (SpatialPriorSet(kept) if kept else None), moved


def scene_reference(model, spatial_priors, tempered_continuity=()):
    """The spatial priors of the reference q, those left to the ratio V, and a description.

    q is the joint prior when its draws are exact. Otherwise q keeps the continuity priors and the radial priors on
    parameters without a continuity prior, and the other spatial priors move into V (tempered with the
    likelihood). ``tempered_continuity``: maps whose ContinuityPrior moves into V explicitly (q holds them uniform
    on their boxes), for widths not small against the box. Anything still not exactly sampleable is refused with
    the reason: the scientific prior is never changed to suit the sampler."""
    from ..priors import SpatialPriorSet
    from ..fitting.prior_draws import _exact_prior_plan, _continuity_precision, _is_a
    from ..priors.continuity_prior import ContinuityPrior
    from ..priors.radial_prior import RadialDecayPrior
    names = sorted(str(n) for n in (tempered_continuity or ()))
    if names:
        q_set, moved = _split_continuity(model, spatial_priors, names)
        plan, reason = _exact_prior_plan(model, q_set)
        if plan is None:
            raise NotImplementedError(f"exact draws of q do not apply without the continuity of {names} either "
                                      f"({reason})")
        return q_set, moved, (f"q = prior without the continuity of {names} (those maps uniform on their boxes); "
                              "their continuity terms are tempered with the likelihood")
    plan, reason = _exact_prior_plan(model, spatial_priors)
    if plan is not None:
        return spatial_priors, [], "exact joint prior draws (q = prior)"
    precision = _continuity_precision(spatial_priors, model)
    kept, omitted = [], []
    for p in (spatial_priors.priors if spatial_priors is not None else []):
        if _is_a(p, ContinuityPrior):
            kept.append(p)
        elif _is_a(p, RadialDecayPrior) and not any(
                np.any(np.asarray(precision.get(n, 0.0)) > 0) for n in p.param_names):
            kept.append(p)
        else:
            omitted.append(p)
    q_set = SpatialPriorSet(kept) if kept else None
    plan, reason_q = _exact_prior_plan(model, q_set)
    if plan is None or not omitted:
        raise NotImplementedError(
            "the sampler needs an independently sampleable reference covering the prior's support: exact joint "
            f"prior draws do not apply ({reason})"
            + (f", nor without {', '.join(type(p).__name__ for p in omitted)} ({reason_q})" if omitted else "")
            + ". A sampler for this prior structure has to be implemented; the scientific prior is not changed "
              "to suit the sampler.")
    desc = ("q = prior without " + ", ".join(type(p).__name__ for p in omitted)
            + f" (exact prior draws do not apply: {reason}); the omitted terms are tempered with the likelihood")
    return q_set, omitted, desc


def scene_metric_parts(observations, model, sps, sp, tempered_continuity=()):
    """The continuity structure, the diagonal prior curvature of radial and per-pixel priors, the weighted
    predictions as a function of physical theta, and the scalable metric's structure (a copy of
    ``spased.dev.smc_mutation._scene_metric_parts`` with ``with_structure=True``)."""
    import jax.numpy as jnp
    from ..priors.scales import prior_pixel_precision
    from .scalable_metric import scene_structure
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
    parts["structure"] = scene_structure(observations, model, sps, parts)
    return parts


def scene_target(model, observations, reference_theta, *, tempered_continuity=(), regions=None, quantities=None,
                 verbose=1):
    """The target of a scene.

    Parameters
    ----------
    model : Model
        With its spectral components (``model.components``), spatial priors and emulator.
    observations : ObservationSet (or the prepared list)
        Prepared on the model grid here.
    reference_theta : array (ndim,)
        The physical state the likelihood is centred on (float32 numerics: delta-chi2 form around it). Set as
        ``model.theta`` here and part of the target's identity; typically the initialization's best start.
    tempered_continuity : list of str
        Maps whose ContinuityPrior moves from q into V (:func:`scene_reference`).
    regions : optional
        Regions of the regional summaries (:func:`spased.fitting.diagnostics.summary_matrix`).
    quantities : list of Quantity or names, optional
        Named physical quantities recorded per sweep by the samplers
        (:func:`spased.fitting.quantities.resolve_quantities`).
    """
    import time
    from ..fitting.prior_draws import draw_exact_prior, _as_prior_set
    from ..fitting.diagnostics import summary_matrix
    from ..fitting.jax_sampling import _physical_move_box
    from ..utils.observations import image_observations
    from ..utils.fingerprint import (fingerprint, model_fingerprint, observations_fingerprint,
                                     components_fingerprint)
    t0 = time.time()
    sps = model.components
    if sps is None:
        raise ValueError("scene_target: the model has no spectral components")
    observations = image_observations(observations, model.pixel_grid)
    theta_ref = np.asarray(reference_theta, float).reshape(-1)
    if theta_ref.shape != (model.ndim,):
        raise ValueError(f"scene_target: reference_theta has {theta_ref.size} values; the model has {model.ndim}")
    model.set_parameters(theta_ref)
    sp = _as_prior_set(model.spatial_priors)
    tempered = sorted(str(n) for n in (tempered_continuity or ()))
    q_priors, omitted, ref_desc = scene_reference(model, sp, tempered)
    if verbose:
        print(f"[target] reference: {ref_desc}")
    lp, _, _ = model.build_log_posterior_fn(observations, sps, spatial_priors=sp, mass_chol=None,
                                            shared_coupling=None, coarse_correction=None, amplitude_map=None,
                                            u_ref="init")
    phys = lp.physical
    if omitted:
        lp_q, _, _ = model.build_log_posterior_fn(observations, sps, spatial_priors=q_priors, u_ref="init")
        R = (lambda th, a=lp_q.physical.log_prior, b=phys.log_prior: a(th) - b(th))
        V_theta = lambda th: phys.log_likelihood(th) - R(th)
        log_ref = lambda th: phys.log_prior(th) + R(th)
    else:
        V_theta, log_ref = phys.log_likelihood, phys.log_prior
    lo_m, hi_m = _physical_move_box(phys.bounds)
    lo_np, hi_np = np.asarray(lo_m, dtype=float), np.asarray(hi_m, dtype=float)

    def sample_reference(rng, n):
        th, _ = draw_exact_prior(model, q_priors, int(n), rng)
        return np.clip(th, lo_np, hi_np)           # endpoints have no finite sampling coordinate

    A, snames = summary_matrix(model, regions=regions)
    qfn = qnames = None
    if quantities:
        from ..fitting.quantities import resolve_quantities, evaluate_quantities
        qs = resolve_quantities(model, quantities, verbose=False)
        qnames = [q.name for q in qs]
        qfn = lambda th, qs=qs: evaluate_quantities(model, qs, th)
    # identity, per part: a resumed sampler compares the parts it uses. "slices" / "preconditioners" keep the
    # development target's part names and values (no slice moves; no preconditioner bands: NRPT ignores that part),
    # so a run started with spased.dev.smc_mutation.scene_target resumes here.
    fp_parts = {"model": model_fingerprint(model, include_state=True),
                "observations": observations_fingerprint(observations), "components": components_fingerprint(sps),
                "spatial_priors": fingerprint(sp), "preconditioners": fingerprint("identity"),
                "slices": str(False)}
    if tempered:
        fp_parts["tempered_continuity"] = ",".join(tempered)
    fp = fingerprint(*[fp_parts[k] for k in sorted(fp_parts)])
    tgt = make_target(V_theta, sample_reference, model.ndim, log_reference=log_ref, lo=lo_np, hi=hi_np,
                      names=model.theta_labels() if hasattr(model, "theta_labels") else None,
                      collective=collective_directions(model),
                      metric_parts=scene_metric_parts(observations, model, sps, sp, tempered_continuity=tempered),
                      summary_matrix=A, summary_names=snames, quantity_fn=qfn, quantity_names=qnames,
                      fingerprint=fp, fingerprint_parts=fp_parts, reference=ref_desc,
                      extras={"theta_ref": theta_ref.copy(), "tempered_continuity": tempered,
                              "seconds": time.time() - t0})
    try:
        tgt["log_coordinates"] = scene_log_coordinates(model, sps)
    except ValueError as err:                       # only a run that asks for them needs them
        tgt["log_coordinates"], tgt["log_coordinates_error"] = None, str(err)
    if verbose:
        print(f"[target] ndim {model.ndim}; galaxy-wide directions {tgt['collective']['names']}; regional summaries "
              f"{len(snames)}; quantities {qnames or 'none'}; built in {time.time() - t0:.0f} s")
    return tgt


def check_same_target(target, parts, ignore=("preconditioners",)):
    """Raise :class:`SamplerStop` when ``target``'s fingerprint parts differ from ``parts`` (a run's recorded
    parts) in anything but ``ignore``."""
    new = target.get("fingerprint_parts")
    if parts is None or new is None:
        return
    diff = sorted(k for k in set(parts) | set(new) if k not in ignore and parts.get(k) != new.get(k))
    if diff:
        raise SamplerStop(f"the target differs from the run's in {diff} (model incl. its reference state, data, "
                          "components, spatial priors): use the target the run was started with")
