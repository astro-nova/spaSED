"""Data registry for spaSED tables (SSP grids, nebular grids, dust/AGN templates, ...).

Large built tables don't live in git; they go in a data directory
(``$SPASED_DATA``, default ``~/.spased``), built offline by the FSPS/other
builders (``spectral/builders/``, wave 2) or by hand for small ones. This
module is only the storage format and validation:

* :func:`data_dir` / :func:`table_path` resolve where a table lives.
* :func:`save_table` / :func:`load_table` read and write ``.npz`` with a JSON
  ``meta`` entry (schema, source code/version, libraries, build parameters,
  a content hash) and a schema-checked ``expect=`` for consumers (e.g. a
  preset pinning the FSPS libraries/IMF a grid was built with).
* :data:`SCHEMAS` documents the concrete table layouts (required arrays,
  shapes, units) that wave-2 builders/readers code against, and
  :func:`validate` checks an ``arrays`` dict against one of them.
* Every table under the data directory has a human-readable sidecar
  ``<name>.json`` (its full ``meta``) and an entry in ``index.json`` at the
  root (kind, name, build parameters, libraries, IMF, creation time, hash).
  :func:`find_table` looks a table up by its build parameters (``meta["build"]``),
  and :func:`resolve` does that and builds the table on a miss.

Nothing here needs FSPS or JAX; tables are read back as plain numpy arrays.
"""

import os
import json
import hashlib
import warnings
from datetime import datetime, timezone

import numpy as np

__all__ = ["data_dir", "table_path", "save_table", "load_table",
           "SCHEMAS", "validate", "SchemaError", "MetaMismatchError",
           "register", "read_index", "rebuild_index", "list_tables", "find_table",
           "resolve", "canonical_build", "build_hash"]


class SchemaError(ValueError):
    """An ``arrays`` dict does not match a schema in :data:`SCHEMAS`."""


class MetaMismatchError(ValueError):
    """A table's ``meta`` does not match an ``expect=`` requirement."""


def data_dir():
    """Root data directory: ``$SPASED_DATA``, default ``~/.spased``."""
    path = os.environ.get("SPASED_DATA")
    return path if path else os.path.join(os.path.expanduser("~"), ".spased")


def table_path(kind, name):
    """Path for a table: ``<data_dir()>/<kind>/<name>.npz``.

    Parameters
    ----------
    kind : str
        Subdirectory, e.g. ``"fsps_ssp"``, ``"dust_emission"``, ``"agn"``.
    name : str
        File stem (a ``.npz`` extension is added if not already present).
    """
    if not name.endswith(".npz"):
        name = name + ".npz"
    return os.path.join(data_dir(), kind, name)


def _content_hash(arrays):
    """Deterministic sha256 over an ``arrays`` dict (name, shape, dtype, bytes)."""
    h = hashlib.sha256()
    for key in sorted(arrays):
        a = np.ascontiguousarray(arrays[key])
        h.update(key.encode())
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def save_table(path, arrays, meta):
    """Write ``arrays`` (numpy) + ``meta`` (JSON-able dict) to ``path`` (``.npz``).

    ``meta`` is the table's provenance record. By convention it carries:

    * ``schema``: ``{"name": <one of SCHEMAS>, "version": <int>}``
    * ``source``: ``{"code": "<module.function>", "version": "<str>"}``
    * ``libraries``: e.g. ``{"fsps": "3.2", "isochrones": "MIST", ...}``
    * build parameters: whatever the builder was called with (IMF, non-default
      FSPS params, grid axes, ...) -- anything a caller may later want to
      ``expect=`` in :func:`load_table`.

    A content hash over ``arrays`` (sorted keys; shape, dtype and bytes) is
    added automatically as ``meta["content_hash"]``, so a table is
    identifiable by its data even if ``meta`` is hand-edited afterwards.

    Returns
    -------
    content_hash : str
    """
    if not path.endswith(".npz"):
        path = path + ".npz"                      # what np.savez_compressed writes
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    meta = dict(meta)
    meta["content_hash"] = _content_hash(arrays)
    out = dict(arrays)
    out["meta"] = np.array(json.dumps(meta))
    # write next to the target and rename, so a file at ``path`` is always complete
    tmp = f"{path[:-4]}{_PARTIAL}{os.getpid()}.npz"
    try:
        np.savez_compressed(tmp, **out)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    register(path, meta)
    return meta["content_hash"]


def load_table(path, schema=None, expect=None):
    """Read a table written by :func:`save_table`.

    Parameters
    ----------
    path : str
    schema : str, optional
        Validate the loaded arrays against ``SCHEMAS[schema]`` with
        :func:`validate` (raises :class:`SchemaError` on mismatch).
    expect : dict, optional
        Meta fields to require, e.g. ``{"libraries": {"fsps": "3.2"}}`` or
        ``{"schema": {"name": "fsps_ssp_grid", "version": 1}}``. Checked
        key-by-key, recursing into nested dicts; fields not named in
        ``expect`` are not checked. Raises :class:`MetaMismatchError` naming
        the field, expected and found values. This is how a preset pins the
        FSPS libraries/IMF (or any other build parameter) a table must have
        been built with.

    Returns
    -------
    arrays : dict of str -> np.ndarray
        Everything in the file except ``meta``.
    meta : dict
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found; build it (see spectral/builders) or point "
            f"$SPASED_DATA at a directory that has it")
    with np.load(path, allow_pickle=False) as d:
        arrays = {k: d[k] for k in d.files if k != "meta"}
        meta = json.loads(str(d["meta"])) if "meta" in d.files else {}
    if expect is not None:
        _check_expect(meta, expect, path)
    if schema is not None:
        validate(schema, arrays)
    return arrays, meta


# ---------------------------------------------------------------------------
# human-readable index of built tables
# ---------------------------------------------------------------------------

INDEX_FILE = "index.json"
_PARTIAL = ".partial-"                           # save_table's temporary files


def _jsonable(v):
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return _jsonable(v.tolist())
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float):
        return float(f"{v:.8g}")                  # stable across float noise
    return v


def canonical_build(build):
    """Canonical JSON string of a build specification (sorted keys, rounded floats)."""
    return json.dumps(_jsonable(build), sort_keys=True)


def build_hash(build, n=8):
    """Short hash of a build specification, for automatic table names."""
    return hashlib.sha256(canonical_build(build).encode()).hexdigest()[:n]


def _kind_name(path):
    """(kind, name) of a table inside the data directory, else None."""
    root = os.path.abspath(data_dir())
    full = os.path.abspath(path)
    if not full.startswith(root + os.sep):
        return None
    rel = os.path.relpath(full, root)
    kind, fname = os.path.split(rel)
    return kind, os.path.splitext(fname)[0]


def _index_entry(kind, name, fname, meta, created):
    return {"kind": kind, "name": name, "file": fname, "created": created,
            "build": meta.get("build"), "libraries": meta.get("libraries"),
            "imf_type": meta.get("imf_type"), "schema": meta.get("schema"),
            "content_hash": meta.get("content_hash")}


def read_index():
    """The index dict ``{"version": 1, "tables": {"<kind>/<name>": entry}}``."""
    path = os.path.join(data_dir(), INDEX_FILE)
    if not os.path.exists(path):
        return rebuild_index()
    with open(path) as f:
        return json.load(f)


def _write_index(index):
    os.makedirs(data_dir(), exist_ok=True)
    path = os.path.join(data_dir(), INDEX_FILE)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(index, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


def register(path, meta):
    """Write ``<table>.json`` next to the table and add it to ``index.json``.

    Called by :func:`save_table`; call it directly for tables written by other
    means.  Tables outside the data directory get a sidecar but no index entry.
    """
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    kn = _kind_name(path)
    sidecar = os.path.splitext(path)[0] + ".json"
    record = {"file": os.path.basename(path), "created": created, "meta": _jsonable(meta)}
    if kn is not None:
        record.update(kind=kn[0], name=kn[1])
    with open(sidecar, "w") as f:
        json.dump(record, f, indent=2, sort_keys=True)
    if kn is not None:
        index = read_index()
        index["tables"][f"{kn[0]}/{kn[1]}"] = _index_entry(kn[0], kn[1], record["file"],
                                                           record["meta"], created)
        _write_index(index)


def rebuild_index():
    """Rebuild ``index.json`` from the sidecar files (drops tables that no longer exist)."""
    index = {"version": 1, "tables": {}}
    root = data_dir()
    if os.path.isdir(root):
        for kind in sorted(os.listdir(root)):
            d = os.path.join(root, kind)
            if not os.path.isdir(d):
                continue
            for fn in sorted(os.listdir(d)):
                if not fn.endswith(".json"):
                    continue
                with open(os.path.join(d, fn)) as f:
                    rec = json.load(f)
                if not os.path.exists(os.path.join(d, rec.get("file", ""))):
                    continue
                name = os.path.splitext(rec["file"])[0]
                index["tables"][f"{kind}/{name}"] = _index_entry(
                    kind, name, rec["file"], rec.get("meta", {}), rec.get("created"))
        _write_index(index)
    return index


def list_tables(kind=None):
    """Index entries (optionally of one ``kind``), sorted by key."""
    tables = read_index()["tables"]
    return [tables[k] for k in sorted(tables) if kind is None or tables[k]["kind"] == kind]


def find_table(kind, build):
    """Path of a table of ``kind`` whose ``meta["build"]`` equals ``build``, else None.

    Looks in the index first, then at tables of ``kind`` on disk that are not
    indexed (copied in by hand, or a build stopped before registering): one
    whose stored ``meta["build"]`` matches is registered and returned.
    """
    want = canonical_build(build)
    entries = list_tables(kind)
    for entry in entries:
        if entry.get("build") is not None and canonical_build(entry["build"]) == want:
            path = os.path.join(data_dir(), kind, entry["file"])
            if os.path.exists(path):
                return path
    return _adopt_unindexed(kind, want, {e["file"] for e in entries})


def _adopt_unindexed(kind, want, indexed):
    d = os.path.join(data_dir(), kind)
    if not os.path.isdir(d):
        return None
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".npz") or fn in indexed or _PARTIAL in fn:
            continue
        path = os.path.join(d, fn)
        try:
            with np.load(path, allow_pickle=False) as npz:
                meta = json.loads(str(npz["meta"])) if "meta" in npz.files else {}
        except Exception as err:                  # truncated or not a table
            warnings.warn(f"{path} is not a readable table ({err!r}); delete it, or "
                          "rebuild it with overwrite=True")
            continue
        if meta.get("build") is not None and canonical_build(meta["build"]) == want:
            register(path, meta)
            return path
    return None


def resolve(kind, build, builder, auto_build=True, hint=""):
    """Path of the table matching ``build``; build it with ``builder()`` if missing.

    ``builder`` is a zero-argument callable returning the new table's path (it
    must record ``build`` in the table's ``meta["build"]``).  With
    ``auto_build=False``, or if building fails for lack of the source library
    (``ImportError``), raise ``FileNotFoundError`` with ``hint``.
    """
    path = find_table(kind, build)
    if path is not None:
        return path
    msg = (f"no '{kind}' table in {data_dir()} matches build {canonical_build(build)}"
           + (f"; build it with: {hint}" if hint else ""))
    if not auto_build:
        raise FileNotFoundError(msg)
    try:
        return builder()
    except ImportError as err:
        raise FileNotFoundError(f"{msg} (automatic build failed: {err})") from err


def _check_expect(meta, expect, path):
    def walk(prefix, exp, got):
        for key, want in exp.items():
            if not isinstance(got, dict) or key not in got:
                raise MetaMismatchError(
                    f"{path}: expected meta field '{prefix}{key}' is missing")
            if isinstance(want, dict):
                walk(f"{prefix}{key}.", want, got[key])
            elif got[key] != want:
                raise MetaMismatchError(
                    f"{path}: meta field '{prefix}{key}' = {got[key]!r}, "
                    f"expected {want!r}")
    walk("", expect, meta)


# ----------------------------------------------------------------------------
# Schemas
# ----------------------------------------------------------------------------
# Each entry: "required" (array names that must be present), "units" (per
# array, for documentation), "doc", "meta_required" (meta keys the table
# should carry, by convention; not enforced by validate()), and either
# "shapes"/"axes" (fixed-rank arrays with named/literal axis lengths) for
# static schemas, or nothing for the two dynamic ones (nd_template,
# line_list), which validate() checks with dedicated logic.
#
# In "shapes", each array maps to a tuple of axis labels; a label that is an
# int is a literal dimension size, a label that is a str is resolved through
# "axes". In "axes", each label maps to either an array name (its length,
# axis 0) or ``(array name, axis index)`` (e.g. one dimension of a 2D array
# such as ``agebins``).

SCHEMAS = {
    "fsps_ssp_grid": {
        "doc": ("FSPS SSP grid at tage=0 (zcontinuous=0), one spectrum per "
               "(Z*, age) node. Stellar continuum only -- no nebular "
               "emission (add it separately, e.g. fsps_nebular_ssp)."),
        "required": ["wave", "logzsol", "logage", "lnu", "mass_surviving",
                    "lbol", "log_qh"],
        "units": {
            "wave": "AA, rest frame",
            "logzsol": "log10 Z*/Zsun, grid nodes",
            "logage": "log10 age/yr, grid nodes",
            "lnu": "Lsun/Hz per Msun formed, stellar only",
            "mass_surviving": "Msun surviving per Msun formed",
            "lbol": "Lsun",
            "log_qh": "log10 (ionizing photons / s), per Msun formed",
        },
        "shapes": {
            "wave": ("n_wave",),
            "logzsol": ("n_Z",),
            "logage": ("n_age",),
            "lnu": ("n_Z", "n_age", "n_wave"),
            "mass_surviving": ("n_Z", "n_age"),
            "lbol": ("n_Z", "n_age"),
            "log_qh": ("n_Z", "n_age"),
        },
        "axes": {"n_wave": "wave", "n_Z": "logzsol", "n_age": "logage"},
        "meta_required": ["fsps_version", "libraries", "imf_type"],
    },

    "fsps_bin_basis": {
        "doc": ("FSPS sfh=3 (tabular) output for unit mass formed in each of "
               "a fixed set of age bins, at fixed zred, split at t_esc into "
               "young/old -- the parity basis for Prospector's FastStepBasis."),
        "required": ["wave", "logzsol", "agebins", "zred", "t_esc_yr",
                    "lnu_young", "lnu_old", "mass_surviving", "lbol"],
        "units": {
            "wave": "AA, rest frame",
            "logzsol": "log10 Z*/Zsun, grid nodes",
            "agebins": "log10 age/yr, bin edges, shape (n_bins, 2)",
            "zred": "redshift the bins were computed at (scalar)",
            "t_esc_yr": "birth-cloud escape time, yr (scalar)",
            "lnu_young": "Lsun/Hz per Msun formed in the bin, age < t_esc",
            "lnu_old": "Lsun/Hz per Msun formed in the bin, age >= t_esc",
            "mass_surviving": "Msun surviving per Msun formed in the bin",
            "lbol": "Lsun, per Msun formed in the bin",
        },
        "shapes": {
            "wave": ("n_wave",),
            "logzsol": ("n_Z",),
            "agebins": ("n_bins", 2),
            "zred": (),
            "t_esc_yr": (),
            "lnu_young": ("n_Z", "n_bins", "n_wave"),
            "lnu_old": ("n_Z", "n_bins", "n_wave"),
            "mass_surviving": ("n_Z", "n_bins"),
            "lbol": ("n_Z", "n_bins"),
        },
        "axes": {"n_wave": "wave", "n_Z": "logzsol", "n_bins": ("agebins", 0)},
        "meta_required": ["fsps_version", "libraries", "imf_type"],
    },

    "fsps_nebular_ssp": {
        "doc": ("Nebular lines and continuum per young SSP age, tabulated "
               "over stellar and gas metallicity and ionization parameter, "
               "replacing the two-window approximation of nebular.py."),
        "required": ["logage", "logzsol", "gas_logz", "gas_logu",
                    "line_wave", "line_names", "line_lum",
                    "cont_wave", "cont_lnu"],
        "units": {
            "logage": "log10 age/yr, young SSP ages",
            "logzsol": "log10 Z*/Zsun, grid nodes",
            "gas_logz": "log10 Zgas/Zsun, grid nodes",
            "gas_logu": "log10 U, grid nodes",
            "line_wave": "AA, vacuum, rest frame",
            "line_names": "FSPS/Cloudy line names",
            "line_lum": "Lsun per Msun formed, at each SSP age",
            "cont_wave": "AA, rest frame",
            "cont_lnu": "Lsun/Hz per Msun formed, at each SSP age",
        },
        "shapes": {
            "logage": ("n_agey",),
            "logzsol": ("n_Z",),
            "gas_logz": ("n_Zg",),
            "gas_logu": ("n_U",),
            "line_wave": ("n_lines",),
            "line_names": ("n_lines",),
            "line_lum": ("n_agey", "n_Z", "n_Zg", "n_U", "n_lines"),
            "cont_wave": ("n_cont",),
            "cont_lnu": ("n_agey", "n_Z", "n_Zg", "n_U", "n_cont"),
        },
        "axes": {
            "n_agey": "logage", "n_Z": "logzsol", "n_Zg": "gas_logz",
            "n_U": "gas_logu", "n_lines": "line_wave", "n_cont": "cont_wave",
        },
        "meta_required": ["fsps_version", "libraries", "imf_type"],
    },

    "nd_template": {
        "doc": ("Generic N-D template grid (dust emission, AGN torus, ...): "
               "an ordered list of axes plus a wavelength-dependent value "
               "array. Producing modules may add free-form extra arrays."),
        "required": ["axis_names", "wave", "values"],
        "units": {
            "axis_names": "ordered list of the names of the other axis arrays",
            "wave": "AA",
            "values": "shape (*[len(a) for a in axes], n_wave); units are "
                     "model-specific, documented by the producing module",
        },
    },

    "qsogen_t21": {
        "doc": ("QSOGen (Temple, Hewett & Banerji 2021) emission-line templates, quasar "
               "extinction curve and M_i(z) table, as read from an unmodified checkout "
               "(builders.agn.build_qsogen_table); parameters and constants in meta."),
        "required": ["wave", "median", "continuum", "peaky", "windy", "narrow",
                    "ext_wave", "ext_e", "zlum", "lumval"],
        "units": {
            "wave": "AA, rest frame",
            "median": "F_lambda, median line template",
            "continuum": "F_lambda, reference continuum of the line templates",
            "peaky": "F_lambda, high-EW line template",
            "windy": "F_lambda, high-blueshift line template",
            "narrow": "F_lambda, narrow optical lines",
            "ext_wave": "AA, rest frame",
            "ext_e": "E(lambda - V) / E(B - V)",
            "zlum": "redshift",
            "lumval": "M_i (SDSS absolute i, z = 2 convention)",
        },
        "shapes": {
            "wave": ("n_t",), "median": ("n_t",), "continuum": ("n_t",),
            "peaky": ("n_t",), "windy": ("n_t",), "narrow": ("n_t",),
            "ext_wave": ("n_ext",), "ext_e": ("n_ext",),
            "zlum": ("n_z",), "lumval": ("n_z",),
        },
        "axes": {"n_t": "wave", "n_ext": "ext_wave", "n_z": "zlum"},
        "meta_required": ["params", "constants", "source", "licence"],
    },

    "line_list": {
        "doc": "A fixed set of emission lines with ratios relative to a reference line.",
        "required": ["names", "wave", "ratio"],
        "units": {
            "names": "line identifiers",
            "wave": "AA, vacuum",
            "ratio": "flux relative to the reference line (see meta['reference'])",
        },
        "meta_required": ["reference"],
    },
}


def _resolve_axis(arrays, axes, label):
    src = axes[label]
    name, idx = src if isinstance(src, tuple) else (src, 0)
    if name not in arrays:
        return None
    return int(np.asarray(arrays[name]).shape[idx])


def _validate_fixed_shapes(schema, spec, arrays):
    axes = spec.get("axes", {})
    resolved = {label: _resolve_axis(arrays, axes, label) for label in axes}
    for name, shape in spec["shapes"].items():
        if name not in arrays:
            continue
        arr = np.asarray(arrays[name])
        if arr.ndim != len(shape):
            raise SchemaError(
                f"schema '{schema}': '{name}' has {arr.ndim} dims "
                f"{arr.shape}, expected {len(shape)} dims {shape}")
        for dim, label in zip(arr.shape, shape):
            expected = label if isinstance(label, int) else resolved.get(label)
            if expected is not None and dim != expected:
                raise SchemaError(
                    f"schema '{schema}': '{name}' axis '{label}' has size "
                    f"{dim}, expected {expected}")


def _validate_nd_template(arrays):
    axis_names = [str(a) for a in np.asarray(arrays["axis_names"]).tolist()]
    missing = [a for a in axis_names if a not in arrays]
    if missing:
        raise SchemaError(f"schema 'nd_template': axis_names names {missing}, "
                          f"which are not present as arrays")
    wave = np.asarray(arrays["wave"])
    values = np.asarray(arrays["values"])
    expected = tuple(np.asarray(arrays[a]).shape[0] for a in axis_names) + (wave.shape[0],)
    if values.shape != expected:
        raise SchemaError(
            f"schema 'nd_template': 'values' has shape {values.shape}, "
            f"expected {expected} (axes {axis_names} + n_wave)")


def _validate_line_list(arrays):
    n = len(np.asarray(arrays["names"]))
    for key in ("wave", "ratio"):
        got = len(np.asarray(arrays[key]))
        if got != n:
            raise SchemaError(
                f"schema 'line_list': '{key}' has length {got}, expected "
                f"{n} (len(names))")


def validate(schema, arrays):
    """Check an ``arrays`` dict against ``SCHEMAS[schema]``.

    Raises :class:`SchemaError` naming the first mismatch found (missing
    array, wrong rank, or an axis whose length disagrees with the array that
    defines it). Returns ``True`` on success.
    """
    if schema not in SCHEMAS:
        raise SchemaError(f"Unknown schema {schema!r}; have {sorted(SCHEMAS)}")
    spec = SCHEMAS[schema]
    missing = [k for k in spec["required"] if k not in arrays]
    if missing:
        raise SchemaError(f"schema '{schema}': missing arrays {missing}")
    if schema == "nd_template":
        _validate_nd_template(arrays)
    elif schema == "line_list":
        _validate_line_list(arrays)
    else:
        _validate_fixed_shapes(schema, spec, arrays)
    return True
