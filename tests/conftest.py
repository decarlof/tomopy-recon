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
    """Create a tiny DataExchange-shaped H5 with a hand-made disk phantom.

    Deliberately does NOT use tomopy.misc.phantom.shepp3d — that path has
    upstream incompatibility with numpy >= 2.0 (np.lib.index_tricks
    removed). We just synthesize the sinogram of a solid disk at the image
    centre: for every angle, the integral through a disk of radius r
    centred on the rotation axis is 2·sqrt(r² - (col - center)²) where it's
    real, 0 elsewhere. That's enough to exercise the full pipeline:
    normalize + minus_log + recon + H5 output.

    Imports h5py/numpy lazily. Tests using this fixture must be marked
    @pytest.mark.requires_science.
    """
    import h5py
    import numpy as np

    N = 64
    n_ang = 32
    n_slices = 4
    center_col = N / 2.0
    radius = N / 4.0

    cols = np.arange(N, dtype=np.float32)
    # Projection of a disk of radius `radius` centred at `center_col` is
    # the same for every angle (disk is rotation-symmetric).
    chord = np.where(
        np.abs(cols - center_col) < radius,
        2.0 * np.sqrt(np.clip(radius**2 - (cols - center_col)**2, 0.0, None)),
        0.0,
    ).astype(np.float32)
    # sino shape: (n_ang, n_slices, N) of attenuation (optical depth)
    sino = np.broadcast_to(chord[None, None, :], (n_ang, n_slices, N)).copy()

    flat_val = 60000
    dark_val = 100
    flat = np.full((20, n_slices, N), flat_val, dtype=np.uint16)
    dark = np.full((10, n_slices, N), dark_val, dtype=np.uint16)
    span = flat_val - dark_val
    # minus_log(normalize(...)) is ~ sino, so proj = flat * exp(-sino) (+dark)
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
