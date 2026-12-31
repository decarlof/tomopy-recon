"""Full-metadata mirror for the input H5.

Walks every dataset in the input H5 file and returns {path: (value, units)},
skipping only the big raw-data groups (/exchange and /defaults). Reproduces
the behavior of the xray-imaging/meta library's Hdf5MetadataReader without
pulling in that dependency.

Credit: behavior matches https://github.com/xray-imaging/meta
(Hdf5MetadataReader in meta/read_meta.py). Reimplemented here to keep
tomopy-recon self-contained and PyPI-installable.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py

DEFAULT_EXCLUDED_ROOTS: tuple[str, ...] = ("exchange", "defaults")


def _decode(value: Any) -> Any:
    """Decode bytes → str; leave other scalars alone."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore")
    return value


def _read_dataset(ds: h5py.Dataset) -> Any:
    """Extract a scalar-ish value from a dataset, handling the common
    DataExchange-ish shapes: (1,), (), and odd cases."""
    raw = ds[()]
    # shape (1,) is the DESY/APS convention
    try:
        if raw.shape and raw.shape[0] == 1:
            value = raw[0]
            if hasattr(value, "dtype") and value.dtype.kind == "S":
                value = value.decode("utf-8", errors="ignore")
            return _decode(value)
    except AttributeError:
        # obj is a bare bytes/str (no shape attribute)
        return _decode(raw)
    except IndexError:
        # shape () — ESRF/DLS convention
        pass
    return _decode(raw)


def _read_units(ds: h5py.Dataset) -> str | None:
    units = ds.attrs.get("units")
    if units is None:
        return None
    if isinstance(units, bytes):
        return units.decode("utf-8", errors="ignore")
    return str(units)


def read_metadata(
    h5_path: str | Path,
    excluded_roots: tuple[str, ...] = DEFAULT_EXCLUDED_ROOTS,
) -> dict[str, tuple[Any, str | None]]:
    """Walk the H5 file and return {dataset-path: (value, units-or-None)}.

    Skips any dataset whose first path segment is in excluded_roots
    (default: /exchange and /defaults).
    """
    out: dict[str, tuple[Any, str | None]] = {}
    with h5py.File(h5_path, "r") as f:
        def visit(name: str, obj) -> None:
            if not isinstance(obj, h5py.Dataset):
                return
            root = name.split("/", 1)[0]
            if root in excluded_roots:
                return
            try:
                value = _read_dataset(obj)
            except Exception:
                return
            units = _read_units(obj)
            out[obj.name] = (value, units)

        f.visititems(visit)
    return out


def write_metadata(
    output_h5: h5py.File,
    metadata: dict[str, tuple[Any, str | None]],
) -> None:
    """Mirror a {path: (value, units)} dict into the already-open output H5.

    Each entry becomes a scalar dataset at its original path with a
    `units` attribute when one was present.
    """
    for path, (value, units) in metadata.items():
        try:
            ds = output_h5.create_dataset(path, data=value)
        except Exception:
            # Skip types h5py can't handle rather than failing the whole recon
            continue
        if units is not None:
            ds.attrs["units"] = units
