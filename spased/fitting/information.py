"""Descriptive prior–posterior Kolmogorov–Smirnov distances for saved fits.

D is the largest change in probability below any threshold of a scalar.
It measures a marginal update, not a fraction of prior influence. No
independent-sample p-values are computed for MCMC draws.
"""
from dataclasses import dataclass
from math import isqrt
from operator import index

import numpy as np

__all__ = ["ks_distance", "prior_posterior_distance", "DistanceReport"]


def ks_distance(posterior, prior_draws, weights=None):
    """Two-sided empirical KS distance in [0, 1] for two nonempty 1D samples.

    Prior draws have equal mass. Optional weights give posterior mass in
    recording order. Keep repeated states, including rejections. Correlation
    affects sampling error, so small nonzero distances need care.
    """
    x, y = np.asarray(posterior, float), np.asarray(prior_draws, float)
    if x.ndim != 1 or y.ndim != 1 or not x.size or not y.size:
        raise ValueError("expected two nonempty 1D samples")
    if weights is not None:
        w = np.asarray(weights, float)
        if w.shape != x.shape or not np.isfinite(w).all() or np.any(w < 0) or not np.any(w > 0):
            raise ValueError("expected finite nonnegative posterior weights with positive total mass")
        x, w = x[w > 0], w[w > 0]
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("KS distances require finite values")

    # Evaluate both right-continuous empirical CDFs at every jump, including
    # ties. This is the two-sample statistic without the iid significance test.
    order = np.argsort(x)
    x, y = x[order], np.sort(y)
    points = np.concatenate((x, y))
    i = np.searchsorted(x, points, side="right")
    if weights is None:
        post = i / len(x)
    else:
        cumulative = np.r_[0., np.cumsum(w[order] / w.max())]
        post = cumulative[i] / cumulative[-1]
    prior = np.searchsorted(y, points, side="right") / len(y)
    return float(np.max(np.abs(post - prior)))


@dataclass
class DistanceReport:
    """Scalar rows and per-component maps. Trace flags describe sampling only."""

    rows: list
    maps: dict
    n_posterior: int
    n_prior: int
    seed: int | None

    def table(self):
        """Scalar distances and sampling flags, as a DataFrame if pandas is installed."""
        from .results import _table
        return _table(self.rows, "quantity") if self.rows else []

    def plot_maps(self):
        """Absolute and mean-subtracted distances on one scale. Grey masks unresolved traces."""
        import matplotlib.pyplot as plt
        if not self.maps:
            raise ValueError("no spatial maps in this report")
        fig, axes = plt.subplots(len(self.maps), 2, squeeze=False, layout="constrained",
                                 figsize=(7, 3 * len(self.maps)))
        cmap = plt.get_cmap("viridis").with_extremes(bad="0.65")
        for row, (name, data) in zip(axes, self.maps.items()):
            for ax, key in zip(row, ("absolute", "relative")):
                mask = data[key + "_resolved"]
                values = data[key] if mask is None else np.where(mask, data[key], np.nan)
                im = ax.imshow(values, origin="lower", interpolation="nearest", vmin=0, vmax=1, cmap=cmap)
                ax.set_title(f"{name} · {key}")
        fig.colorbar(im, ax=axes.ravel().tolist(), label="Prior–posterior KS distance")
        assessed = next(iter(self.maps.values()))["absolute_resolved"] is not None
        fig.suptitle("Grey = unresolved sampling" if assessed else "Weighted samples · sampling not assessed")
        return fig


def _prior_states(model, count, seed):
    from .prior_draws import draw_exact_prior
    # Use a separate random stream from the sampler. Bound temporary map
    # allocations while retaining whole joint draws for derived quantities.
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    theta = np.empty((count, model.ndim))
    chunk = isqrt(count)
    for start in range(0, count, chunk):
        block = theta[start:start + chunk]
        block[:] = draw_exact_prior(model, model.spatial_priors, len(block), rng)[0]
    return theta


def prior_posterior_distance(fit, *, model=None, quantities=None, maps="free",
                             prior_draws=None, n_prior=None, seed=None):
    """Compare a FitResult or a posterior SampleSet (supply model) with its joint prior.

    By default use the fit's named quantities, free shared parameters and
    free spatial fields. Pass a list of names or Quantity objects for custom
    scalars/contrasts and a list of field names for maps ([] skips either).
    Relative pixels subtract each draw's unweighted mean, per component.

    Give independent physical prior_draws in the same theta layout, or draw
    from the model's full prior. The count defaults to the number of kept
    posterior states. A FitResult supplies its seed unless overridden.
    The report keeps empirical distances even for unresolved traces. Trace
    assessment is unavailable for unequal weights.
    """
    from ..inference.autocorr import assess_trace
    from .quantities import Quantity, resolve_quantities, evaluate_quantities, default_quantities

    existing = {}
    include_shared = quantities is None
    if model is None:
        from .stages import _recorded_quantities
        if not hasattr(fit, "samples"):
            raise ValueError("supply model= when comparing a SampleSet")
        model = fit.model
        samples = fit.samples()
        existing = {r["quantity"]: r for r in fit.rows if r["quantity"] != "V"}
        if quantities is None:
            quantities = _recorded_quantities(model, list(existing) or fit.quantity_names, fit.config)
        if seed is None and prior_draws is None:
            seed = fit.config.seed
    else:
        samples = fit
    if samples is None or samples.kind != "posterior" or not len(samples):
        raise ValueError("expected kept posterior states")
    post = samples.theta
    if post.shape != (len(samples), model.ndim):
        raise ValueError("posterior layout does not match the model")
    lay = model.layout
    if quantities is None:
        # SampleSet stores output names (e.g. mw_dust2), which can differ
        # from the input names accepted by resolve_quantities (dust2).
        known = {q.name: q for q in default_quantities(model, verbose=False)}
        quantities = [known.get(name, name) for name in samples.quantity_names]
    elif isinstance(quantities, (str, Quantity)):
        quantities = [quantities]
    qs = resolve_quantities(model, quantities, verbose=False) if quantities else []
    if isinstance(maps, str):
        maps = [k for k in lay.spatial_names if k in model.theta_index] if maps == "free" else [maps]
    fields = list(maps)
    for field in fields:
        if field not in lay.spatial_names or field not in model.theta_index:
            raise ValueError(f"expected a free spatial field, got {field!r}")

    weights = samples.weight
    if weights is not None and np.all(weights == weights[0]) and 0 < weights[0] < np.inf:
        weights = None

    if prior_draws is None:
        count = len(post) if n_prior is None else index(n_prior)
        if count < 1 or seed is None:
            raise ValueError("give a positive n_prior and a seed for joint prior draws")
        prior = _prior_states(model, count, seed)
    else:
        if n_prior is not None or seed is not None:
            raise ValueError("supply prior_draws or draw settings, not both")
        prior = np.asarray(prior_draws)
        if prior.ndim != 2 or not len(prior) or prior.shape[1] != model.ndim:
            raise ValueError("expected prior draws of shape (n, model.ndim)")

    report = DistanceReport([], {}, len(post), len(prior), seed)

    def scalar(name, x, y, recorded=False):
        d = ks_distance(x, y, weights)
        if weights is not None:
            ok, reason = None, "weighted samples"
        else:
            check = assess_trace(samples.by_chain(x))
            if recorded and name in existing and not existing[name]["resolved"]:
                check = existing[name]
            ok, reason = check["resolved"], check["reason"]
        report.rows.append(dict(quantity=name, distance=d, resolved=ok, reason=reason))

    if qs:
        a = evaluate_quantities(model, qs, post)
        b = evaluate_quantities(model, qs, prior)
        for q, x, y in zip(qs, a.T, b.T):
            scalar(q.name, x, y, recorded=True)

    names = {q.name for q in qs}
    if include_shared:
        for field in lay.shared_names:
            if field not in model.theta_index:
                continue
            ix = model.theta_index[field]
            for i, (x, y) in enumerate(zip(post[:, ix].T, prior[:, ix].T)):
                label = field if lay.spec(field).n == 1 else f"{field}[{i}]"
                if label not in names:
                    scalar(label, x, y, recorded=True)

    for field in fields:
        width = lay.spec(field).n
        ix = model.theta_index[field]
        for i in range(width):
            label = field if width == 1 else f"{field}[{i}]"
            a, b = post[:, ix][:, i::width], prior[:, ix][:, i::width]
            ma, mb = a.mean(axis=1, dtype=float), b.mean(axis=1, dtype=float)
            if f"mean_{label}" not in names:
                scalar(f"mean_{label}", ma, mb, recorded=True)
            data = report.maps[label] = {}
            for key in ("absolute", "relative"):
                distances = data[key] = np.empty(lay.grid_shape)
                flags = data[key + "_resolved"] = np.empty(lay.grid_shape, bool) if weights is None else None
                for j, (x, y) in enumerate(zip(a.T, b.T)):
                    if key == "relative":
                        x, y = x - ma, y - mb
                    distances.flat[j] = ks_distance(x, y, weights)
                    if flags is not None:
                        flags.flat[j] = assess_trace(samples.by_chain(x))["resolved"]
    return report
