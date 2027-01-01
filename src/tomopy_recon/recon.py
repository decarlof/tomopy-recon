"""Reconstruction orchestrator — HDF5-only output.

Reads an H5 projection file in sinogram chunks, normalizes + minus_log + nan
cleanup, runs tomopy.recon(), streams reconstructed slices into a single
output H5 under /exchange/data, then writes provenance + metadata mirror and
a sidecar YAML.
"""
from __future__ import annotations

import logging
from pathlib import Path

import dxchange
import h5py
import numpy as np
import tomopy

from tomopy_recon import __version__
from tomopy_recon.config import ResolvedParams, shared_yaml_path
from tomopy_recon.io import H5Writer, resolve_output_path, write_shared_yaml_after_recon

log = logging.getLogger(__name__)

CHUNK_ROWS = 64  # sinogram rows per chunk. Matches the full-volume bench default.


def _read_input_shape(h5: Path) -> tuple[int, int, int]:
    """Return (n_angles, n_rows, n_cols) from the input H5."""
    with h5py.File(h5, "r") as f:
        return tuple(int(x) for x in f["/exchange/data"].shape)


def reconstruct(resolved: ResolvedParams) -> dict:
    """Run a chunked reconstruction. Returns a small summary dict."""
    input_file = Path(resolved.file_name).expanduser().resolve()
    out_path = resolve_output_path(
        save_file=resolved.save_file,
        input_file=input_file,
        nooverwrite=bool(resolved.nooverwrite),
    )
    log.info("Input:  %s", input_file)
    log.info("Output: %s", out_path)

    n_ang, n_rows, n_cols = _read_input_shape(input_file)
    log.info("H5 has %d angles x %d rows x %d cols; chunking at %d rows per pass.",
             n_ang, n_rows, n_cols, CHUNK_ROWS)

    center = float(resolved.rotation_axis) if resolved.rotation_axis is not None else None
    if center is None:
        raise ValueError(
            "--rotation-axis not provided and no default is set. "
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

    theta_full: np.ndarray | None = None
    total_slices = 0
    with H5Writer(out_path, total_slices=n_rows, nx=n_cols, ny=n_cols) as writer:
        for row0 in range(0, n_rows, CHUNK_ROWS):
            row1 = min(row0 + CHUNK_ROWS, n_rows)
            proj, flat, dark, theta = dxchange.read_aps_32id(
                str(input_file), sino=(row0, row1)
            )
            if theta is None:
                theta = tomopy.angles(proj.shape[0], ang1=0.0, ang2=180.0)
            if theta_full is None:
                theta_full = np.asarray(theta, dtype=np.float32).copy()
            proj = tomopy.normalize(proj, flat, dark)
            proj = tomopy.minus_log(proj)
            proj = np.nan_to_num(proj, nan=0.0, posinf=0.0, neginf=0.0)
            rec = tomopy.recon(proj, theta, center=center, **recon_kwargs)
            writer.write_chunk(row0, rec)
            total_slices += rec.shape[0]
            log.info("chunk %4d:%4d  wrote %d slices", row0, row1, rec.shape[0])

        writer.finalize(
            theta=theta_full if theta_full is not None else np.zeros(0, dtype=np.float32),
            resolved=resolved,
            input_file=input_file,
            tool_version=__version__,
        )

    yaml_path = shared_yaml_path(input_file)
    write_shared_yaml_after_recon(
        yaml_path=yaml_path,
        resolved=resolved,
        input_file=input_file,
        output_h5=out_path,
        tool_version=__version__,
    )
    log.info("Updated shared YAML: %s", yaml_path)

    # --save-config: copy the shared YAML to an extra location if requested.
    if resolved.save_config:
        import shutil
        extra = Path(resolved.save_config).expanduser().resolve()
        extra.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(yaml_path, extra)
        log.info("Also copied YAML to %s", extra)

    return {
        "output_file": str(out_path),
        "total_slices": total_slices,
        "yaml": str(yaml_path),
    }
