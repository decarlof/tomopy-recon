"""Reconstruction orchestrator.

Reads an H5 projection file in sinogram chunks, normalizes + minus_log + nan
cleanup, runs tomopy.recon(), streams per-slice TIFFs to disk, and writes a
sidecar config.yaml at the end.
"""
from __future__ import annotations

import logging
from pathlib import Path

import dxchange
import h5py
import numpy as np
import tomopy

from tomopy_recon import __version__
from tomopy_recon.config import ResolvedParams
from tomopy_recon.io import write_sidecar_yaml, write_slice_tiffs

log = logging.getLogger(__name__)

CHUNK_ROWS = 64  # sinogram rows per chunk. Same default as the full-volume bench.


def _resolve_output_dir(save_folder: str | None, input_file: Path) -> Path:
    if save_folder:
        return Path(save_folder)
    return input_file.parent / f"{input_file.stem}_rec"


def _resolve_num_rows(h5: Path) -> int:
    """Number of sinogram rows in the H5 file (shape[1] of /exchange/data)."""
    with h5py.File(h5, "r") as f:
        return int(f["/exchange/data"].shape[1])


def reconstruct(resolved: ResolvedParams) -> dict:
    """Run a chunked reconstruction. Returns a small summary dict.

    The caller has already resolved + logged all parameters. This function
    assumes `resolved` is ready to use directly.
    """
    input_file = Path(resolved.file_name).expanduser().resolve()
    output_dir = _resolve_output_dir(resolved.save_folder, input_file)
    log.info("Input:  %s", input_file)
    log.info("Output: %s", output_dir)

    num_rows = _resolve_num_rows(input_file)
    log.info("H5 has %d sinogram rows; chunking at %d rows per pass.", num_rows, CHUNK_ROWS)

    center = float(resolved.rotation_axis) if resolved.rotation_axis is not None else None
    if center is None:
        raise ValueError(
            "--rotation-axis not provided and no H5 default is set. "
            "Supply it on the CLI or via --config."
        )

    recon_kwargs = {
        "algorithm": resolved.algorithm,
        "sinogram_order": False,
    }
    if resolved.filter_name and resolved.filter_name != "none":
        recon_kwargs["filter_name"] = resolved.filter_name
    if resolved.ncore is not None:
        recon_kwargs["ncore"] = int(resolved.ncore)

    total_slices = 0
    for row0 in range(0, num_rows, CHUNK_ROWS):
        row1 = min(row0 + CHUNK_ROWS, num_rows)
        proj, flat, dark, theta = dxchange.read_aps_32id(str(input_file), sino=(row0, row1))
        if theta is None:
            theta = tomopy.angles(proj.shape[0], ang1=0.0, ang2=180.0)
        proj = tomopy.normalize(proj, flat, dark)
        proj = tomopy.minus_log(proj)
        proj = np.nan_to_num(proj, nan=0.0, posinf=0.0, neginf=0.0)
        rec = tomopy.recon(proj, theta, center=center, **recon_kwargs)
        n = write_slice_tiffs(output_dir, rec, row0)
        total_slices += n
        log.info("chunk %4d:%4d  wrote %d slices", row0, row1, n)

    sidecar = write_sidecar_yaml(
        output_dir=output_dir,
        resolved=resolved,
        tool_version=__version__,
        input_file=input_file,
    )
    log.info("Wrote sidecar: %s", sidecar)
    return {
        "output_dir": str(output_dir),
        "total_slices": total_slices,
        "sidecar": str(sidecar),
    }
