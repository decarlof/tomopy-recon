"""Tests for the metadata walk.

Behavior: walk every dataset in the input H5 file, skipping only
/exchange and /defaults. This matches xray-imaging/meta without the dep.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from tomopy_recon._metadata import read_metadata, write_metadata


def _make_h5(path: Path) -> None:
    with h5py.File(path, "w") as f:
        # /exchange data — should be SKIPPED
        f.create_dataset("/exchange/data", data=np.zeros((2, 2, 2), dtype=np.uint16))
        f.create_dataset("/exchange/theta", data=np.zeros(3, dtype=np.float32))
        # /defaults — should also be SKIPPED
        f.create_dataset("/defaults/junk", data=np.zeros(1, dtype=np.int32))
        # Everything else — should be MIRRORED
        f.create_dataset("/measurement/sample/name", data=np.array([b"capillary"]))
        f.create_dataset("/process/acquisition/rotation/num_angles", data=np.array([1500], dtype=np.int32))
        ds = f.create_dataset(
            "/measurement/instrument/detector/pixel_size", data=np.array([1.17], dtype=np.float32)
        )
        ds.attrs["units"] = b"microns"


def test_read_metadata_skips_exchange_and_defaults(tmp_path: Path):
    p = tmp_path / "in.h5"
    _make_h5(p)
    meta = read_metadata(p)

    # Skipped
    assert "/exchange/data" not in meta
    assert "/exchange/theta" not in meta
    assert "/defaults/junk" not in meta

    # Mirrored
    assert "/measurement/sample/name" in meta
    assert "/process/acquisition/rotation/num_angles" in meta
    assert "/measurement/instrument/detector/pixel_size" in meta


def test_units_attribute_preserved(tmp_path: Path):
    p = tmp_path / "in.h5"
    _make_h5(p)
    meta = read_metadata(p)
    _, units = meta["/measurement/instrument/detector/pixel_size"]
    assert units == "microns"


def test_bytes_decoded_to_str(tmp_path: Path):
    p = tmp_path / "in.h5"
    _make_h5(p)
    meta = read_metadata(p)
    value, _ = meta["/measurement/sample/name"]
    assert value == "capillary"


def test_write_metadata_round_trip(tmp_path: Path):
    src = tmp_path / "src.h5"
    dst = tmp_path / "dst.h5"
    _make_h5(src)
    meta = read_metadata(src)
    with h5py.File(dst, "w") as f:
        write_metadata(f, meta)
    with h5py.File(dst, "r") as f:
        assert "/measurement/sample/name" in f
        assert f["/measurement/instrument/detector/pixel_size"].attrs["units"] == "microns"
