"""
storage.py -- stage outputs on disk: every completed sampler sweep, unthinned.

:class:`SampleStore` appends the state after every complete sweep of a
replica-exchange run to an HDF5 file (h5py, lossless gzip, chunked,
resizable datasets): every slot's full physical parameter vector, its
``V`` (``ln p - ln q``, the tempered part: the log-likelihood when the
reference is the exact prior), summaries, replica identity, acceptance and
numerical-failure flag, with the sweep index, production index, phase,
warmup round, wall-clock time and the ladder it ran on. Rejected moves leave
repeated states; they are kept. Nothing is thinned: plotting may draw
subsets, the stored run stays complete.

Layout: ``/runs/<run>/seg_<k>`` per run and ladder segment (a warmup round
or the production phase: the number of temperatures is fixed within a
segment), each with ``theta (n, N, ndim)``, ``V (n, N)``, ``S (n, N, F)``,
``identity``, ``acceptance``, ``divergent`` ``(n, N)``, ``sweep``,
``prod_index``, ``time``, ``seconds`` ``(n,)`` and the attributes ``phase``,
``round`` and ``betas``. A run that continues in a later stage writes its
new sweeps to that stage's file; readers concatenate the segments of every
file in sweep order, so no sweep is stored twice.

Resume is duplicate-free: the driver's checkpoint records the number of
completed sweeps; at the start of a call :meth:`SampleStore.begin` removes
rows written after that checkpoint (a crash between a write and the next
checkpoint) from every file of the run. Writes are flushed with each
checkpoint. Before every sweep the store checks free disk space; below
``min_free_bytes`` the driver stops resumably (``stop_reason="disk"``) rather
than discarding, thinning or reducing precision.

Also: :func:`write_tree` / :func:`read_tree` for nested result metadata and
arrays in HDF5 groups, and :func:`estimate_bytes` for disk projections.
"""

import json
import os
import shutil
import time

import numpy as np

__all__ = ["SampleStore", "read_run", "read_refs", "read_top", "run_segments", "estimate_bytes",
           "write_tree", "read_tree"]

_FIELDS = {"theta": np.float32, "V": np.float64, "S": np.float32, "identity": np.int32,
           "acceptance": np.float32, "divergent": np.bool_}
_ROW_FIELDS = {"sweep": np.int64, "prod_index": np.int64, "time": np.float64,
               "seconds": np.float32}


def _h5py():
    try:
        import h5py
    except ImportError as err:          # pragma: no cover
        raise ImportError("stage storage needs h5py (pip install h5py)") from err
    return h5py


def estimate_bytes(n_states, ndim, n_sweeps, n_summaries=0, bytes_per_value=4):
    """Uncompressed bytes of ``n_sweeps`` sweeps of ``n_states`` simultaneous
    states with ``ndim`` parameters (plus per-state ``V``, summaries and
    flags), e.g. 80 x 16000 x 1000 x 4 bytes ~ 5.1 GB for the parameters."""
    per = n_states * (ndim * bytes_per_value + 8 + n_summaries * 4 + 4 + 4 + 1)
    return int(per * n_sweeps + 32 * n_sweeps)


class SampleStore:
    """Appendable per-sweep record of one sampler run in one stage file.

    Parameters
    ----------
    path : str
        The stage's HDF5 file (created if missing).
    run : str
        Run name (e.g. ``"explore"``, ``"discovery"``, ``"segment_3_A"``).
    previous_files : list of str
        Earlier stage files that already hold sweeps of this run (read and
        truncated on resume, never appended to).
    min_free_bytes : int
        Pause (resumably) when the disk holding ``path`` has less free space.
    flush_every : int
        Flush buffered rows to disk at least this often (sweeps); the
        driver also flushes at every checkpoint.
    """

    def __init__(self, path, run, previous_files=(), min_free_bytes=2 * 1024 ** 3,
                 flush_every=16):
        self.path = str(path)
        self.run = str(run)
        self.previous_files = [str(p) for p in previous_files if str(p) != self.path]
        self.min_free_bytes = int(min_free_bytes)
        self.flush_every = int(flush_every)
        self._buf = []
        self._seg_key = None
        self.written = 0
        self.disk_stop = False

    # ---- driver interface --------------------------------------------------
    def begin(self, n_done, ndim, summary_names=()):
        """Called once per driver call: remove rows with ``sweep >= n_done``
        (written after the checkpoint being resumed) from every file of the
        run and record the summary names."""
        self.ndim = int(ndim)
        self.summary_names = list(summary_names)
        for p in self.previous_files + [self.path]:
            if os.path.exists(p):
                _truncate(p, self.run, int(n_done))
        self._seg_key = None
        self._buf = []

    def disk_ok(self):
        """False when free space is below ``min_free_bytes`` (the driver then
        stops resumably)."""
        d = os.path.dirname(os.path.abspath(self.path)) or "."
        try:
            free = shutil.disk_usage(d).free
        except OSError:
            return True
        self.disk_stop = free < self.min_free_bytes
        return not self.disk_stop

    def append(self, phase, round_index, betas, sweep, prod_index, theta, V, S, identity,
               acceptance, divergent, seconds):
        """One completed sweep (every slot's state after the swaps)."""
        key = (str(phase), int(round_index), tuple(np.round(np.asarray(betas, float), 12)))
        if key != self._seg_key:
            self.flush()
            self._seg_key = key
            self._seg_betas = np.asarray(betas, float).copy()
        self._buf.append({"theta": np.asarray(theta, np.float32),
                          "V": np.asarray(V, np.float64),
                          "S": np.asarray(S, np.float32),
                          "identity": np.asarray(identity, np.int32),
                          "acceptance": np.asarray(acceptance, np.float32),
                          "divergent": np.asarray(divergent, bool),
                          "sweep": int(sweep), "prod_index": int(prod_index),
                          "time": time.time(), "seconds": float(seconds)})
        if len(self._buf) >= self.flush_every:
            self.flush()

    def flush(self):
        """Write buffered rows to the current segment."""
        if not self._buf:
            return
        h5py = _h5py()
        phase, rnd, _ = self._seg_key
        with h5py.File(self.path, "a") as f:
            g = f.require_group(f"runs/{self.run}")
            seg = _open_segment(g, phase, rnd, self._seg_betas, len(self._buf[0]["V"]),
                                self.ndim, self._buf[0]["S"].shape[-1], self.summary_names)
            n0 = seg["sweep"].shape[0]
            n1 = n0 + len(self._buf)
            for k in _FIELDS:
                ds = seg[k]
                ds.resize(n1, axis=0)
                ds[n0:n1] = np.stack([b[k] for b in self._buf])
            for k in _ROW_FIELDS:
                ds = seg[k]
                ds.resize(n1, axis=0)
                ds[n0:n1] = np.asarray([b[k] for b in self._buf])
        self.written += len(self._buf)
        self._buf = []

    def close(self):
        self.flush()


def _open_segment(g, phase, rnd, betas, N, ndim, F, summary_names):
    """The last segment if it has this phase, round and ladder, else a new one."""
    names = sorted((k for k in g if k.startswith("seg_")), key=lambda k: int(k[4:]))
    if names:
        last = g[names[-1]]
        if (last.attrs["phase"] == phase and int(last.attrs["round"]) == rnd
                and len(last.attrs["betas"]) == len(betas)
                and np.allclose(last.attrs["betas"], betas, rtol=0, atol=1e-12)):
            return last
    seg = g.create_group(f"seg_{int(names[-1][4:]) + 1 if names else 0}")
    seg.attrs["phase"] = phase
    seg.attrs["round"] = int(rnd)
    seg.attrs["betas"] = np.asarray(betas, float)
    seg.attrs["summary_names"] = json.dumps(list(summary_names))
    shapes = {"theta": (N, ndim), "V": (N,), "S": (N, F), "identity": (N,),
              "acceptance": (N,), "divergent": (N,)}
    for k, dt in _FIELDS.items():
        sh = shapes[k]
        seg.create_dataset(k, shape=(0,) + sh, maxshape=(None,) + sh, dtype=dt,
                           chunks=(max(1, min(16, 2 ** 22 // max(1, int(np.prod(sh)) * 4))),) + sh,
                           compression="gzip", compression_opts=4, shuffle=True)
    for k, dt in _ROW_FIELDS.items():
        seg.create_dataset(k, shape=(0,), maxshape=(None,), dtype=dt, chunks=(1024,))
    return seg


def _truncate(path, run, n_done):
    """Drop rows with ``sweep >= n_done`` of ``run`` in ``path``."""
    h5py = _h5py()
    with h5py.File(path, "a") as f:
        if f"runs/{run}" not in f:
            return
        g = f[f"runs/{run}"]
        for name in list(g):
            seg = g[name]
            sw = seg["sweep"][()]
            keep = int(np.sum(sw < n_done))
            if keep == len(sw):
                continue
            if keep == 0:
                del g[name]
                continue
            for k in list(_FIELDS) + list(_ROW_FIELDS):
                seg[k].resize(keep, axis=0)


def _read_block(ds, rows, slots=None):
    """``ds[rows][:, slots]`` reading only those rows and slots from disk
    (rows ascending; h5py takes one increasing index list per read and no
    negative indices)."""
    rows = np.asarray(rows, int)
    n_slot_axis = ds.ndim >= 2
    sl = None
    if slots is not None and n_slot_axis:
        N = ds.shape[1]
        sl = np.asarray(slots, int)
        sl = np.where(sl < 0, sl + N, sl)
    dense = rows.size and rows.size >= 0.5 * (rows.max() - rows.min() + 1)
    if sl is None or sl.ndim == 0:
        idx = () if sl is None else (int(sl),)
        if dense:
            block = ds[(slice(int(rows.min()), int(rows.max()) + 1),) + idx]
            return np.asarray(block)[rows - rows.min()]
        return np.asarray(ds[(list(rows),) + idx])
    u, inv = np.unique(sl, return_inverse=True)
    if dense:
        block = np.asarray(ds[int(rows.min()):int(rows.max()) + 1, list(u)])[rows - rows.min()]
    else:
        block = np.stack([np.asarray(ds[int(r), list(u)]) for r in rows])
    return block[:, inv]


def run_segments(files, run):
    """``[(file, segment name, attrs, n_rows, first sweep)]`` of ``run`` over
    ``files``, in sweep order."""
    h5py = _h5py()
    out = []
    for p in files:
        if not os.path.exists(p):
            continue
        with h5py.File(p, "r") as f:
            if f"runs/{run}" not in f:
                continue
            g = f[f"runs/{run}"]
            for name in g:
                seg = g[name]
                n = seg["sweep"].shape[0]
                if n == 0:
                    continue
                out.append((p, name, {"phase": str(seg.attrs["phase"]),
                                      "round": int(seg.attrs["round"]),
                                      "betas": np.asarray(seg.attrs["betas"], float)},
                            int(n), int(seg["sweep"][0])))
    out.sort(key=lambda t: t[4])
    return out


def read_run(files, run, fields=("theta",), phase=None, prod_index=None, sweeps=None,
             slots=None):
    """Read ``fields`` of ``run`` from ``files`` in sweep order.

    Parameters
    ----------
    phase : "warmup" or "production", optional
    prod_index : array of int, optional
        Production sweep indices to read (``phase="production"`` implied).
    sweeps : array of int, optional
        Global sweep indices to read.
    slots : int or array of int, optional
        Temperature slots (production segments share one ladder).

    Returns
    -------
    dict ``field -> array`` (rows in sweep order) plus ``"sweep"``,
    ``"prod_index"``, ``"betas"`` (the ladder of each row's segment) and
    ``"phase"``.
    """
    h5py = _h5py()
    if prod_index is not None:
        phase = "production"
        want = np.asarray(prod_index, int)
    else:
        want = None if sweeps is None else np.asarray(sweeps, int)
    key = "prod_index" if prod_index is not None else "sweep"
    parts = {k: [] for k in list(fields) + ["sweep", "prod_index", "betas", "phase"]}
    for p, name, attrs, n, _ in run_segments(files, run):
        if phase is not None and attrs["phase"] != phase:
            continue
        with h5py.File(p, "r") as f:
            seg = f[f"runs/{run}/{name}"]
            idx_all = seg[key][()]
            rows = (np.arange(n) if want is None
                    else np.flatnonzero(np.isin(idx_all, want)))
            if rows.size == 0:
                continue
            for k in fields:
                parts[k].append(_read_block(seg[k], rows, slots))
            parts["sweep"].append(seg["sweep"][()][rows])
            parts["prod_index"].append(seg["prod_index"][()][rows])
            parts["betas"].append(np.broadcast_to(attrs["betas"], (rows.size,
                                                                   len(attrs["betas"]))))
            parts["phase"].append(np.full(rows.size, attrs["phase"]))
    out = {}
    for k, v in parts.items():
        if not v:
            out[k] = None
            continue
        if k == "betas" and len({x.shape[1] for x in v}) > 1:
            out[k] = list(v)                         # warmup rounds of different sizes
        elif k in fields and len({x.shape[1:] for x in v}) > 1:
            out[k] = list(v)
        else:
            out[k] = np.concatenate(v)
    return out


# ---------------------------------------------------------------------------
# nested metadata and arrays in HDF5 groups
# ---------------------------------------------------------------------------

def write_tree(group, tree, compress_min=64):
    """Write a nested dict of arrays / scalars / strings / lists into an h5py
    group: arrays become datasets (gzip above ``compress_min`` elements),
    dicts subgroups, everything else JSON attributes."""
    for key, value in tree.items():
        key = str(key)
        if value is None:
            group.attrs[key] = json.dumps(None)
            continue
        if isinstance(value, dict):
            write_tree(group.require_group(key), value, compress_min)
            continue
        if isinstance(value, str):
            group.attrs[key] = json.dumps(value)
            continue
        if isinstance(value, (bool, int, float, np.integer, np.floating, np.bool_)):
            group.attrs[key] = value if not isinstance(value, np.generic) else value.item()
            continue
        try:
            arr = np.asarray(value)
        except Exception:
            arr = None
        if arr is not None and arr.dtype != object and arr.dtype.kind in "biufc":
            if key in group:
                del group[key]
            group.create_dataset(key, data=arr,
                                 compression="gzip" if arr.size >= compress_min else None)
            continue
        if arr is not None and arr.dtype.kind in "US":
            group.attrs[key] = json.dumps(arr.tolist())
            continue
        try:
            group.attrs[key] = json.dumps(value, default=_json_default)
        except TypeError:
            group.attrs[key] = json.dumps(repr(value))


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, (set, tuple)):
        return list(o)
    return repr(o)


def read_tree(group):
    """Inverse of :func:`write_tree`."""
    out = {}
    for key, value in group.attrs.items():
        if isinstance(value, str):
            try:
                out[key] = json.loads(value)
            except (ValueError, TypeError):
                out[key] = value
        elif isinstance(value, np.generic):
            out[key] = value.item()
        else:
            out[key] = value
    for key in group:
        obj = group[key]
        out[key] = read_tree(obj) if hasattr(obj, "keys") else obj[()]
    return out


def read_refs(files, refs):
    """Physical states ``(n, ndim)`` float32 of sample references
    ``{"run", "prod_index", "slot"}`` (repeats allowed, order kept)."""
    run = np.asarray(refs["run"]).astype(str)
    pi = np.asarray(refs["prod_index"], int)
    sl = np.asarray(refs["slot"], int)
    out = None
    for r in np.unique(run):
        for s in np.unique(sl[run == r]):
            m = (run == r) & (sl == s)
            rec = read_run(files, r, ("theta",), prod_index=np.unique(pi[m]), slots=int(s))
            if rec["theta"] is None:
                raise RuntimeError(f"run {r!r} slot {s}: no stored states (stage files moved?)")
            if out is None:
                out = np.empty((len(pi), rec["theta"].shape[-1]), np.float32)
            pos = {int(j): k for k, j in enumerate(rec["prod_index"])}
            try:
                out[m] = np.asarray(rec["theta"])[[pos[int(j)] for j in pi[m]]]
            except KeyError as err:
                raise RuntimeError(f"run {r!r}: production sweep {err} not stored") from None
    return np.zeros((0, 0), np.float32) if out is None else out


def read_last_segment_failures(files, run, phase):
    """Numerical failures in the last ``phase`` segment of ``run`` (e.g. the
    final warmup interval), from its sweep indices and divergence flags only:
    ``{"failures"`` (over every slot but the reference), ``"attempts"`` (rows x
    those slots), ``"sweeps"`` (first, last)``}``; None when ``run`` has no
    such segment."""
    segs = [s for s in run_segments(files, run) if s[2]["phase"] == phase]
    if not segs:
        return None
    p, name, _, n, _ = segs[-1]
    with _h5py().File(p, "r") as f:
        seg = f[f"runs/{run}/{name}"]
        sweep = seg["sweep"][()]
        dv = np.asarray(seg["divergent"][()])
    return {"failures": int(dv[:, 1:].sum()), "attempts": int(n * (dv.shape[1] - 1)),
            "sweeps": (int(sweep[0]), int(sweep[-1]))}


def read_top(files, run, phase=None, fields=("theta", "V", "divergent", "acceptance"),
             rows=None):
    """Per segment (warmup round or production), the coldest slot's records
    of ``run``: a list of dicts with ``fields``, ``sweep``, ``prod_index``,
    ``time``, ``seconds``, ``phase``, ``round``, ``betas`` and ``divergent_all``
    (numerical failures over every slot but the reference). ``rows``: a
    callable ``n -> row indices`` to read a subset of each segment."""
    h5py = _h5py()
    out = []
    for p, name, attrs, n, _ in run_segments(files, run):
        if phase is not None and attrs["phase"] != phase:
            continue
        with h5py.File(p, "r") as f:
            seg = f[f"runs/{run}/{name}"]
            idx = np.arange(n) if rows is None else np.unique(np.asarray(rows(n), int))
            rec = {"phase": attrs["phase"], "round": attrs["round"], "betas": attrs["betas"]}
            for k in fields:
                rec[k] = _read_block(seg[k], idx, len(attrs["betas"]) - 1)
            for k in ("sweep", "prod_index", "time", "seconds"):
                rec[k] = seg[k][()][idx]
            dv = seg["divergent"][()]
            rec["divergent_all"] = dv[:, 1:].sum(axis=1)[idx]
            rec["n_slots"] = dv.shape[1]
            out.append(rec)
    return out
