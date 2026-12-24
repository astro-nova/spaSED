"""
samples.py -- the sampler-independent container of a fit's posterior states (numpy only).

A :class:`SampleSet` is what every sampler backend hands to the analysis: physical states, optional weights, when
each was recorded, per-sweep traces of named quantities (unthinned, for autocorrelation times), and the provenance
(sampler, version, settings, target identity, start). Plots, tables and exports read only this.
"""

import dataclasses
import hashlib
from typing import Optional

import numpy as np

__all__ = ["SampleSet"]


@dataclasses.dataclass
class SampleSet:
    """Posterior states of one run.

    Attributes
    ----------
    theta : (n, ndim) array
        Physical states in the model's free-parameter order (kept states; possibly thinned for storage).
    weight : (n,) array or None
        Weights (None: equal).
    sweep : (n,) int array
        The production sweep each state was recorded at.
    traces : dict
        ``{name: (T,) array}`` over every production sweep of the reported chain (``trace_sweep``): ``"V"``, the
        named quantities and the summaries. Unthinned: autocorrelation times come from these.
    trace_sweep : (T,) int array
    chain, trace_chain : (n,) and (T,) int arrays or None
        The chain of each state and of each trace value, for samplers whose posterior is several chains (one after the
        other, equally long); None: one chain. :meth:`by_chain` gives values per chain.
    quantity_names, summary_names : list of str
        The trace names that are named physical quantities / regional or collective summaries.
    kind : str
        ``"posterior"`` (samples of the target at beta = 1) or ``"exploratory"``.
    label : str
    provenance : dict
        Sampler, version, settings, target identity, start, run directory.
    reversible : bool
        Whether the sampler's kernel is reversible (decides which autocorrelation estimators apply).
    """

    theta: np.ndarray
    weight: Optional[np.ndarray] = None
    sweep: Optional[np.ndarray] = None
    traces: dict = dataclasses.field(default_factory=dict)
    trace_sweep: Optional[np.ndarray] = None
    chain: Optional[np.ndarray] = None
    trace_chain: Optional[np.ndarray] = None
    quantity_names: list = dataclasses.field(default_factory=list)
    summary_names: list = dataclasses.field(default_factory=list)
    kind: str = "posterior"
    label: str = ""
    provenance: dict = dataclasses.field(default_factory=dict)
    reversible: bool = False

    def __post_init__(self):
        self.theta = np.atleast_2d(np.asarray(self.theta))
        n = len(self.theta)
        if self.weight is not None:
            self.weight = np.asarray(self.weight, float).reshape(-1)
            if len(self.weight) != n:
                raise ValueError("SampleSet: one weight per state")
        if self.sweep is not None:
            self.sweep = np.asarray(self.sweep, int).reshape(-1)
            if len(self.sweep) != n:
                raise ValueError("SampleSet: one sweep index per state")
        T = None
        for k, v in self.traces.items():
            v = np.asarray(v).reshape(-1)
            self.traces[k] = v
            if T is None:
                T = len(v)
            elif len(v) != T:
                raise ValueError(f"SampleSet: trace {k!r} has {len(v)} values, others {T}")
        if self.trace_sweep is not None:
            self.trace_sweep = np.asarray(self.trace_sweep, int).reshape(-1)
        for name, m in (("chain", n), ("trace_chain", T)):
            c = getattr(self, name)
            if c is None:
                continue
            c = np.asarray(c, int).reshape(-1)
            setattr(self, name, c)
            if len(c) != m or np.any(np.diff(c) < 0) or len(set(np.unique(c, return_counts=True)[1])) > 1:
                raise ValueError(f"SampleSet: {name} must give {m} values, chain after chain, equally many per chain")
        if self.kind not in ("posterior", "exploratory"):
            raise ValueError("SampleSet.kind: 'posterior' or 'exploratory'")

    def first(self, n_sweeps):
        """The set as it was after the first ``n_sweeps`` production sweeps (states and traces recorded before
        that sweep); itself when it holds no more."""
        if self.trace_sweep is None or self.n_sweeps <= n_sweeps:
            return self
        t, k = self.trace_sweep < n_sweeps, self.sweep < n_sweeps
        return dataclasses.replace(self, theta=self.theta[k], sweep=self.sweep[k],
                                   weight=None if self.weight is None else self.weight[k],
                                   traces={name: v[t] for name, v in self.traces.items()},
                                   trace_sweep=self.trace_sweep[t],
                                   chain=None if self.chain is None else self.chain[k],
                                   trace_chain=None if self.trace_chain is None else self.trace_chain[t])

    @property
    def n_chains(self):
        c = self.trace_chain if self.trace_chain is not None else self.chain
        return 1 if c is None or not len(c) else len(np.unique(c))

    @property
    def n_sweeps(self):
        """Production sweeps traced (of every chain)."""
        return 0 if self.trace_sweep is None else len(self.trace_sweep) // self.n_chains

    def by_chain(self, x):
        """``(n_chains, m)``: values ``x`` given per state or per trace value, one row per chain."""
        return np.asarray(x).reshape(self.n_chains, -1)

    def digest(self):
        """SHA-1 of the ``V`` trace: tells whether two sets come from the same chain."""
        return hashlib.sha1(np.ascontiguousarray(self.traces["V"], np.float64).tobytes()).hexdigest() \
            if "V" in self.traces else None

    @property
    def n(self):
        return len(self.theta)

    def __len__(self):
        return self.n

    def __repr__(self):
        return (f"SampleSet({self.n} states, {self.n_sweeps} traced sweeps"
                f"{f' of {self.n_chains} chains' if self.n_chains > 1 else ''}, quantities {self.quantity_names}, {self.kind}: {self.label})")
