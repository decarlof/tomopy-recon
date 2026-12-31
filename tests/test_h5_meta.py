"""H5 metadata extraction with a synthetic DataExchange-shaped file."""
from __future__ import annotations

import pytest

from tomopy_recon.h5_meta import extract


# synthetic_h5 fixture uses tomopy; skip when it's not installed.
@pytest.mark.requires_science
def test_extract_num_projections(synthetic_h5):
    meta = extract(synthetic_h5)
    assert "num_projections" in meta
    value, h5_path = meta["num_projections"]
    assert value == 32
    assert h5_path == "/process/acquisition/rotation/num_angles"


def test_extract_absent_path_returns_empty(tmp_path):
    import h5py
    import numpy as np
    p = tmp_path / "empty.h5"
    with h5py.File(p, "w") as f:
        f.create_dataset("/exchange/data", data=np.zeros((1, 1, 1), dtype=np.uint16))
    meta = extract(p)
    # No num_angles dataset → no entries
    assert "num_projections" not in meta
