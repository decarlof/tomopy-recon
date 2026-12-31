"""H5 metadata extraction for DataExchange-format projection files.

For each parameter in the registry with a non-empty `h5_paths`, try each path
in order; return the first hit along with the path it came from (for the
--verbose log).

Returns {attr: (value, h5_path)} for attrs that found a value.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np

from tomopy_recon.params import PARAMS


def _read_scalar(dset: h5py.Dataset) -> Any:
    """Read an H5 dataset as a scalar, unwrapping length-1 arrays.

    DataExchange often stores ints/floats as shape=(1,) arrays.
    """
    value = dset[()]
    # unwrap length-1 numpy arrays to a scalar
    if isinstance(value, np.ndarray):
        if value.shape == ():
            value = value.item()
        elif value.shape == (1,):
            value = value[0].item() if hasattr(value[0], "item") else value[0]
    # decode bytes
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    return value


def _cast(value: Any, target_type: type | None) -> Any:
    """Cast H5-read value to the param's target type (int/float/str).

    None target_type (bool flag) is not expected here — bool flags have no
    H5 source in the registry. Fall through unchanged if unrecognized.
    """
    if target_type is None or value is None:
        return value
    try:
        if target_type is int:
            return int(value)
        if target_type is float:
            return float(value)
        if target_type is str:
            return str(value)
    except (ValueError, TypeError):
        return None  # casting failed; treat as "not available"
    return value


def extract(h5_path: str | Path) -> dict[str, tuple[Any, str]]:
    """Extract all H5-sourceable parameters from the given file.

    Returns a dict {attr: (value, source_h5_path)} covering only attrs for
    which at least one h5_paths entry resolved to a value. Attrs with no
    h5_paths entries, or where every path missed, are absent from the dict.
    """
    h5_path = Path(h5_path)
    out: dict[str, tuple[Any, str]] = {}
    with h5py.File(h5_path, "r") as f:
        for param in PARAMS:
            for p in param.h5_paths:
                if p in f:
                    try:
                        raw = _read_scalar(f[p])
                    except Exception:
                        continue
                    cast = _cast(raw, param.type)
                    if cast is not None:
                        out[param.attr] = (cast, p)
                        break  # first hit wins per param
    return out
