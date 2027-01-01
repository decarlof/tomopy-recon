"""Rotation-axis finding.

Two methods are wired for v0.1:
  vo      -- Nghia Vo's auto-find (tomopy.find_center_vo) on one sinogram
  manual  -- generate a stack of candidate reconstructions at (center-range/2,
             center-range/2+step, ..., center+range/2) for visual inspection

Three methods are registered but raise NotImplementedError: ai, sift, entropy.
Those exist as placeholders so the --method choices tuple is stable; wiring
them is a day-5-or-later task.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import dxchange
import h5py
import numpy as np
import tifffile
import tomopy

log = logging.getLogger(__name__)


def _default_find_center_slice(h5: Path) -> int:
    with h5py.File(h5, "r") as f:
        n_rows = int(f["/exchange/data"].shape[1])
    return n_rows // 2


def _default_image_width(h5: Path) -> int:
    with h5py.File(h5, "r") as f:
        return int(f["/exchange/data"].shape[2])


def _read_and_preprocess_sinogram(h5: Path, row: int) -> tuple[np.ndarray, np.ndarray]:
    """Read one sinogram row, normalize + minus_log + nan cleanup.

    Returns (sino, theta). sino is shape (n_angles, n_cols), theta in radians.
    """
    proj, flat, dark, theta = dxchange.read_aps_32id(str(h5), sino=(row, row + 1))
    if theta is None:
        theta = tomopy.angles(proj.shape[0], ang1=0.0, ang2=180.0)
    proj = tomopy.normalize(proj, flat, dark)
    proj = tomopy.minus_log(proj)
    proj = np.nan_to_num(proj, nan=0.0, posinf=0.0, neginf=0.0)
    # Vo expects the (0, 180) endpoints trimmed if they collide
    if np.isclose(theta[-1] - theta[0], np.pi, 1e-4):
        proj = proj[:-1, ...]
        theta = theta[:-1]
    return proj, theta


def find_center_vo(h5: Path, slice_row: int | None = None) -> tuple[float, dict]:
    """Run Vo's auto-find on one sinogram. Returns (center, metadata)."""
    row = slice_row if slice_row is not None else _default_find_center_slice(h5)
    log.info("Running find_center_vo on slice %d of %s", row, h5.name)
    sino, _theta = _read_and_preprocess_sinogram(h5, row)
    center = float(tomopy.find_center_vo(sino))
    meta = {
        "value": center,
        "slice": row,
        "found_at": datetime.now(timezone.utc).isoformat(),
        "tomopy_version": getattr(tomopy, "__version__", "unknown"),
    }
    return center, meta


def manual_candidates(
    h5: Path,
    out_dir: Path,
    center: float | None,
    range_: float,
    step: float,
    slice_row: int | None = None,
) -> dict:
    """Reconstruct the mid-slice at a grid of candidate centers, writing one
    TIFF per candidate named cand_<center>.tiff.

    Returns a metadata dict describing the sweep (for the YAML).
    """
    row = slice_row if slice_row is not None else _default_find_center_slice(h5)
    img_width = _default_image_width(h5)
    if center is None:
        center = img_width / 2.0
        log.info("No --center provided; using image_width/2 = %.3f", center)

    lo = center - range_ / 2.0
    hi = center + range_ / 2.0
    candidates = np.arange(lo, hi + step / 2.0, step)
    log.info(
        "Manual sweep: %d candidates from %.3f to %.3f step %.3f on slice %d",
        len(candidates), candidates[0], candidates[-1], step, row,
    )

    sino, theta = _read_and_preprocess_sinogram(h5, row)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Use gridrec for speed — the human is eyeballing edges, not numerics.
    for cand in candidates:
        rec = tomopy.recon(
            sino, theta, center=float(cand),
            algorithm="gridrec", filter_name="shepp",
            sinogram_order=False, ncore=1,
        )
        fname = out_dir / f"cand_{float(cand):.3f}.tiff"
        tifffile.imwrite(fname, rec[0].astype(np.float32))

    meta: dict[str, Any] = {
        "center": float(center),
        "range": float(range_),
        "step": float(step),
        "slice": int(row),
        "n_candidates": int(len(candidates)),
        "min_center": float(candidates[0]),
        "max_center": float(candidates[-1]),
        "tiffs_in": str(out_dir),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    return meta


_UNIMPLEMENTED = {"ai", "sift", "entropy"}


def run_method(method: str, h5: Path, slice_row: int | None = None) -> tuple[float, dict]:
    """Dispatch to an auto-find method. Returns (center, metadata).

    Manual mode goes through manual_candidates() instead — it doesn't fit
    the (center, metadata) return signature.
    """
    if method == "vo":
        return find_center_vo(h5, slice_row)
    if method in _UNIMPLEMENTED:
        raise NotImplementedError(
            f"--method {method} is registered but not wired in v0.1. "
            f"Use --method vo, --method manual, or --pick VALUE."
        )
    raise ValueError(f"Unknown method: {method!r}")
