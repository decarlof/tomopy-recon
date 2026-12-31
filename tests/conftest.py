"""Shared pytest fixtures and marker handling.

Heavy scientific deps (tomopy, h5py, dxchange) are imported lazily inside
fixtures. Tests that need those deps use @pytest.mark.requires_science, and
are auto-skipped when any of the three is missing (fast CI job).
"""
from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path

import pytest


def _science_available() -> bool:
    return all(find_spec(mod) is not None for mod in ("tomopy", "dxchange", "h5py"))


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "requires_science: skip when tomopy/dxchange/h5py are not installed",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if _science_available():
        return
    skip = pytest.mark.skip(
        reason="scientific stack (tomopy/dxchange/h5py) not installed"
    )
    for item in items:
        if "requires_science" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def synthetic_h5(tmp_path: Path) -> Path:
    """Create a tiny DataExchange-shaped H5 with Shepp-Logan projections.

    Imports tomopy + h5py lazily so this module loads even when those
    aren't installed. Tests that use this fixture must be marked
    @pytest.mark.requires_science.
    """
    import h5py
    import numpy as np
    import tomopy

    N = 64
    n_ang = 32

    phantom = tomopy.misc.phantom.shepp3d(N)[:4].astype(np.float32)
    theta = tomopy.angles(n_ang).astype(np.float32)
    sino = tomopy.project(phantom, theta, pad=False, ncore=1)

    flat_val = 60000
    dark_val = 100
    flat = np.full((20, sino.shape[1], sino.shape[2]), flat_val, dtype=np.uint16)
    dark = np.full((10, sino.shape[1], sino.shape[2]), dark_val, dtype=np.uint16)
    span = flat_val - dark_val
    attenuation = np.exp(-sino)
    proj_u16 = (dark_val + attenuation * span).clip(0, 65535).astype(np.uint16)

    h5_path = tmp_path / "synthetic.h5"
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("/exchange/data", data=proj_u16)
        f.create_dataset("/exchange/data_white", data=flat)
        f.create_dataset("/exchange/data_dark", data=dark)
        theta_deg = np.linspace(0.0, 180.0, n_ang, endpoint=False, dtype=np.float32)
        f.create_dataset("/exchange/theta", data=theta_deg)
        f.create_dataset(
            "/process/acquisition/rotation/num_angles",
            data=np.array([n_ang], dtype=np.int32),
        )
    return h5_path
