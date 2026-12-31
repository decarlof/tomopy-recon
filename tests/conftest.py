"""Shared pytest fixtures."""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
import tomopy


@pytest.fixture
def synthetic_h5(tmp_path: Path) -> Path:
    """Create a tiny DataExchange-shaped H5 with Shepp-Logan projections.

    Fits the schema that dxchange.read_aps_32id expects:
      /exchange/data        (angles, rows, cols) uint16
      /exchange/data_white  (nflat,  rows, cols) uint16
      /exchange/data_dark   (ndark,  rows, cols) uint16
      /exchange/theta       (angles,) float32  -- degrees
      /process/acquisition/rotation/num_angles  (1,) int32

    The projections are a Shepp-Logan 64x64 phantom reprojected at 32
    angles so tests run fast (<1 s).
    """
    N = 64
    n_ang = 32

    phantom = tomopy.misc.phantom.shepp3d(N)[:4].astype(np.float32)  # 4 slices
    theta = tomopy.angles(n_ang).astype(np.float32)  # radians
    sino = tomopy.project(phantom, theta, pad=False, ncore=1)  # (n_ang, slices, N)

    # dxchange returns uint16; synthesize flat/dark to normalize back.
    flat_val = 60000
    dark_val = 100
    flat = np.full((20, sino.shape[1], sino.shape[2]), flat_val, dtype=np.uint16)
    dark = np.full((10, sino.shape[1], sino.shape[2]), dark_val, dtype=np.uint16)
    # Invert minus_log(normalize(...)) ≈ sino  →  proj = flat * exp(-sino) (+dark)
    span = flat_val - dark_val
    attenuation = np.exp(-sino)
    proj_u16 = (dark_val + attenuation * span).clip(0, 65535).astype(np.uint16)

    h5_path = tmp_path / "synthetic.h5"
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("/exchange/data", data=proj_u16)
        f.create_dataset("/exchange/data_white", data=flat)
        f.create_dataset("/exchange/data_dark", data=dark)
        # theta: dxchange expects degrees here (0..180)
        theta_deg = np.linspace(0.0, 180.0, n_ang, endpoint=False, dtype=np.float32)
        f.create_dataset("/exchange/theta", data=theta_deg)
        f.create_dataset("/process/acquisition/rotation/num_angles", data=np.array([n_ang], dtype=np.int32))
    return h5_path
