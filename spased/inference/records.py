"""
records.py -- append-only per-sweep records of a sampler run, separate from its restart checkpoint.

A sampler's checkpoint holds only what it needs to continue (states, ladder, metric sources, step distributions,
counters); everything it records per sweep goes here, so the checkpoint stays small however long the run and the
records can be read in parts without loading the run.

Layout (HDF5, h5py): ``/streams/<stream>/<field>`` resizable datasets with one row per record (``(n,) + shape``,
chunked, lossless gzip), and ``/streams/<stream>`` attributes (JSON) for per-stream metadata (e.g. a warmup round's
ladder). A stream's fields have fixed shapes: a quantity whose shape changes (the number of rungs between warmup
rounds) goes to a new stream. ``/blobs/<name>/<field>``: one-off arrays (snapshots of every rung).

Resume is duplicate-free: :meth:`RecordStore.counts` (rows per stream) is saved in the checkpoint after
:meth:`RecordStore.flush`; :meth:`RecordStore.truncate` drops rows written after it (a crash between a flush and
the checkpoint), and blobs not listed in it, and stops when rows it counted are missing.

:class:`MemoryRecords` has the same interface in memory (runs without a checkpoint path: tests, short calls).
"""

import json
import os

import numpy as np

from .errors import SamplerStop

__all__ = ["RecordStore", "MemoryRecords", "open_records"]


def _h5py():
    try:
        import h5py
    except ImportError as err:          # pragma: no cover
        raise ImportError("sampler records need h5py (pip install h5py)") from err
    return h5py


def _as_array(v):
    a = np.asarray(v)
    if a.dtype == object:
        raise TypeError("records hold numeric arrays only")
    return a


class _Buffered:
    """The buffer shared by both stores: rows appended per stream until :meth:`flush`; a stream's fields are fixed by
    its first row (in this session or already stored)."""

    def __init__(self):
        self._buf = {}
        self._fields = {}

    def _stored_fields(self, stream):
        return None

    def append(self, stream, row):
        """One record (``{field: array}``, the same fields and shapes on every row of a stream)."""
        known = self._fields.get(stream)
        if known is None:
            known = self._stored_fields(stream) or set(row)
            self._fields[stream] = known
        if known != set(row):
            raise ValueError(f"records: stream {stream!r} has fields {sorted(known)}, this row {sorted(row)}")
        b = self._buf.setdefault(stream, {k: [] for k in row})
        for k, v in row.items():
            b[k].append(_as_array(v))

    def _require(self, counts):
        """Refuse to continue when rows or blobs that ``counts`` (a checkpoint's) lists are missing."""
        have = self.counts()
        short = [f"{k} ({have.get(k, 0)} of {int(n)})" for k, n in sorted(counts.items()) if have.get(k, 0) < int(n)]
        if short:
            raise SamplerStop(f"records: {self.path or 'in memory'} lacks rows the checkpoint counted: {', '.join(short[:6])}"
                              f"{' ...' if len(short) > 6 else ''}. Put the run's own records file back beside the "
                              "checkpoint (both are needed), or start the run again")


class MemoryRecords(_Buffered):
    """In-memory records with the :class:`RecordStore` interface."""

    path = None

    def __init__(self):
        super().__init__()
        self._data, self._attrs, self._blobs = {}, {}, {}

    def _stored_fields(self, stream):
        d = self._data.get(stream)
        return None if d is None else set(d)

    def flush(self):
        for stream, fields in self._buf.items():
            d = self._data.setdefault(stream, {k: [] for k in fields})
            for k, rows in fields.items():
                d[k].extend(rows)
        self._buf = {}

    def counts(self):
        self.flush()
        return {s: len(next(iter(f.values()))) if f else 0 for s, f in self._data.items()} | \
            {f"blob:{k}": 1 for k in self._blobs}

    def truncate(self, counts):
        self.flush()
        self._require(counts)
        for s in list(self._data):
            n = counts.get(s, 0)
            if n == 0:
                del self._data[s]
                self._attrs.pop(s, None)
                self._fields.pop(s, None)
            else:
                self._data[s] = {k: v[:n] for k, v in self._data[s].items()}
        for k in list(self._blobs):
            if f"blob:{k}" not in counts:
                del self._blobs[k]

    def set_attrs(self, stream, **attrs):
        self._attrs.setdefault(stream, {}).update(attrs)

    def attrs(self, stream):
        return dict(self._attrs.get(stream, {}))

    def streams(self, prefix=""):
        self.flush()
        return sorted(s for s in self._data if s.startswith(prefix))

    def read(self, stream, fields=None, rows=None):
        self.flush()
        d = self._data.get(stream)
        if d is None:
            return None
        out = {}
        for k, v in d.items():
            if fields is not None and k not in fields:
                continue
            a = np.stack(v) if v else np.zeros((0,))
            out[k] = a if rows is None else a[np.asarray(rows, int)]
        return out

    def put_blob(self, name, arrays, **attrs):
        self._blobs[name] = ({k: np.array(v, copy=True) for k, v in arrays.items()}, dict(attrs))

    def blobs(self, prefix=""):
        return sorted(k for k in self._blobs if k.startswith(prefix))

    def read_blob(self, name):
        arrays, attrs = self._blobs[name]
        return {**{k: v.copy() for k, v in arrays.items()}, "attrs": dict(attrs)}


class RecordStore(_Buffered):
    """Append-only HDF5 records of one run (see the module docstring).

    Parameters
    ----------
    path : str
        The records file (created if missing).
    """

    def __init__(self, path):
        super().__init__()
        self.path = str(path)
        d = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(d, exist_ok=True)

    def _stored_fields(self, stream):
        if not os.path.exists(self.path):
            return None
        with _h5py().File(self.path, "r") as f:
            if f"streams/{stream}" not in f:
                return None
            g = f[f"streams/{stream}"]
            keys = {k for k in g if not hasattr(g[k], "keys")}
            return keys or None

    # ---- writing ---------------------------------------------------------------
    def flush(self):
        """Write the buffered rows."""
        if not self._buf:
            return
        h5py = _h5py()
        with h5py.File(self.path, "a") as f:
            for stream, fields in self._buf.items():
                g = f.require_group(f"streams/{stream}")
                n_new = len(next(iter(fields.values())))
                for k, rows in fields.items():
                    arr = np.stack(rows)
                    if k not in g:
                        sh = arr.shape[1:]
                        per = max(1, int(np.prod(sh)) * arr.dtype.itemsize)
                        g.create_dataset(k, shape=(0,) + sh, maxshape=(None,) + sh, dtype=arr.dtype,
                                         chunks=(max(1, min(256, 2 ** 22 // per)),) + sh,
                                         compression="gzip", compression_opts=4, shuffle=True)
                    ds = g[k]
                    n0 = ds.shape[0]
                    ds.resize(n0 + n_new, axis=0)
                    ds[n0:] = arr
        self._buf = {}

    def counts(self):
        """Rows per stream (after a flush) and the blobs present: what the checkpoint records."""
        self.flush()
        out = {}
        if not os.path.exists(self.path):
            return out
        with _h5py().File(self.path, "r") as f:
            for stream in _walk_streams(f):
                g = f[f"streams/{stream}"]
                out[stream] = min((g[k].shape[0] for k in g), default=0)
            if "blobs" in f:
                for name in _walk_groups(f["blobs"]):
                    out[f"blob:{name}"] = 1
        return out

    def truncate(self, counts):
        """Keep the first ``counts[stream]`` rows of every stream (streams not listed are removed) and the blobs
        listed (``"blob:<name>"``). Rows or blobs listed but missing are an error, and nothing is changed."""
        self._buf = {}
        self._fields = {}
        self._require(counts)
        if not os.path.exists(self.path):
            return
        with _h5py().File(self.path, "a") as f:
            for stream in _walk_streams(f):
                n = int(counts.get(stream, 0))
                g = f[f"streams/{stream}"]
                if n == 0:
                    del f[f"streams/{stream}"]
                    continue
                for k in g:
                    if g[k].shape[0] > n:
                        g[k].resize(n, axis=0)
            if "blobs" in f:
                for name in _walk_groups(f["blobs"]):
                    if f"blob:{name}" not in counts:
                        del f[f"blobs/{name}"]

    def set_attrs(self, stream, **attrs):
        with _h5py().File(self.path, "a") as f:
            g = f.require_group(f"streams/{stream}")
            for k, v in attrs.items():
                g.attrs[k] = json.dumps(_plain(v))

    def put_blob(self, name, arrays, **attrs):
        """One-off arrays (e.g. a snapshot of every rung), written at once."""
        with _h5py().File(self.path, "a") as f:
            if f"blobs/{name}" in f:
                del f[f"blobs/{name}"]
            g = f.require_group(f"blobs/{name}")
            for k, v in arrays.items():
                a = _as_array(v)
                g.create_dataset(k, data=a, compression="gzip" if a.size >= 64 else None)
            for k, v in attrs.items():
                g.attrs[k] = json.dumps(_plain(v))

    # ---- reading ---------------------------------------------------------------
    def attrs(self, stream):
        if not os.path.exists(self.path):
            return {}
        with _h5py().File(self.path, "r") as f:
            if f"streams/{stream}" not in f:
                return {}
            return {k: json.loads(v) for k, v in f[f"streams/{stream}"].attrs.items()}

    def streams(self, prefix=""):
        self.flush()
        if not os.path.exists(self.path):
            return []
        with _h5py().File(self.path, "r") as f:
            return sorted(s for s in _walk_streams(f) if s.startswith(prefix))

    def read(self, stream, fields=None, rows=None):
        """``{field: array}`` of a stream (all rows, or ``rows``), or None when it has none."""
        self.flush()
        if not os.path.exists(self.path):
            return None
        with _h5py().File(self.path, "r") as f:
            if f"streams/{stream}" not in f:
                return None
            g = f[f"streams/{stream}"]
            out = {}
            for k in g:
                if fields is not None and k not in fields:
                    continue
                if rows is None:
                    out[k] = g[k][()]
                else:
                    r = np.asarray(rows, int)
                    u, inv = np.unique(r, return_inverse=True)
                    out[k] = g[k][list(u)][inv] if u.size else g[k][:0]
            return out

    def blobs(self, prefix=""):
        if not os.path.exists(self.path):
            return []
        with _h5py().File(self.path, "r") as f:
            return sorted(n for n in (_walk_groups(f["blobs"]) if "blobs" in f else []) if n.startswith(prefix))

    def read_blob(self, name):
        with _h5py().File(self.path, "r") as f:
            g = f[f"blobs/{name}"]
            out = {k: g[k][()] for k in g}
            out["attrs"] = {k: json.loads(v) for k, v in g.attrs.items()}
            return out


def _walk_streams(f):
    """Stream names (paths below /streams holding datasets)."""
    if "streams" not in f:
        return []
    out = []

    def visit(name, obj):
        if hasattr(obj, "keys") and any(not hasattr(obj[k], "keys") for k in obj):
            out.append(name)
    f["streams"].visititems(visit)
    return out


def _walk_groups(g):
    """Leaf group names below ``g`` (groups holding datasets)."""
    out = []

    def visit(name, obj):
        if hasattr(obj, "keys") and any(not hasattr(obj[k], "keys") for k in obj):
            out.append(name)
    g.visititems(visit)
    return out


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def open_records(path):
    """A :class:`RecordStore` at ``path``, or :class:`MemoryRecords` when ``path`` is None."""
    return MemoryRecords() if path is None else RecordStore(path)
