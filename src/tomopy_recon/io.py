"""Output writer: per-slice TIFFs and sidecar YAML."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile
import yaml

from tomopy_recon.config import ResolvedParams


def write_slice_tiffs(output_dir: Path, recon: np.ndarray, row_start: int) -> int:
    """Write each slice in `recon` as rec_<row:04d>.tiff in output_dir.

    Returns the number of slices written.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    recon = recon.astype(np.float32, copy=False)
    for i in range(recon.shape[0]):
        tifffile.imwrite(
            output_dir / f"rec_{row_start + i:04d}.tiff",
            recon[i],
        )
    return int(recon.shape[0])


def write_sidecar_yaml(
    output_dir: Path,
    resolved: ResolvedParams,
    tool_version: str,
    input_file: Path,
) -> Path:
    """Write <output_dir>/config.yaml with the resolved params + provenance.

    Format: a top-level 'params' mapping holding attr -> {value, source, h5_path?}
    plus a 'provenance' mapping with tool version and input path.
    Returns the written path.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    sidecar = output_dir / "config.yaml"
    doc = {
        "tomopy_recon_version": tool_version,
        "input_file": str(input_file),
        "params": resolved.to_source_dict(),
    }
    with open(sidecar, "w") as f:
        yaml.safe_dump(doc, f, sort_keys=False, default_flow_style=False)
    return sidecar
