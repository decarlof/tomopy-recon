"""Output writer: HDF5 with /exchange/data volume, chunked streaming,
plus full provenance under /process/tomopy_recon_v<version>/ and a sidecar
YAML next to the output file.

Design: open the H5 once, stream chunks into /exchange/data as reconstruction
proceeds, write provenance + metadata mirror at close.
"""
from __future__ import annotations

import logging
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import yaml

from tomopy_recon._metadata import read_metadata, write_metadata
from tomopy_recon.config import ResolvedParams
from tomopy_recon.params import PARAMS_BY_ATTR

log = logging.getLogger(__name__)


def resolve_output_path(
    save_file: str | None,
    input_file: Path,
    nooverwrite: bool,
) -> Path:
    """Decide the final output H5 path.

    If save_file is None: <input-stem>_rec.h5 next to input.
    If output exists and nooverwrite: pick <stem>_NNNN.h5 for the first N where
    that file doesn't exist. Otherwise: return the chosen path (caller
    overwrites with a warning).
    """
    if save_file:
        out = Path(save_file).expanduser().resolve()
    else:
        out = (input_file.parent / f"{input_file.stem}_rec.h5").resolve()
    # Enforce .h5 extension
    if out.suffix != ".h5":
        out = out.with_suffix(".h5")

    if out.exists() and nooverwrite:
        stem = out.stem
        parent = out.parent
        for n in range(1, 10000):
            candidate = parent / f"{stem}_{n:04d}.h5"
            if not candidate.exists():
                log.warning(
                    "Output %s exists; --nooverwrite set → writing to %s",
                    out, candidate,
                )
                return candidate
        raise RuntimeError(
            f"Could not find a free <stem>_NNNN.h5 slot after 9999 attempts "
            f"in {parent}"
        )

    if out.exists():
        log.warning("Output file exists and will be OVERWRITTEN: %s", out)
    return out


class H5Writer:
    """Open an H5 for streaming writes of reconstructed slices.

    Intended use:
        w = H5Writer(path, total_slices, nx, ny, dtype=np.float32)
        for chunk in chunks:
            rec = tomopy.recon(...)
            w.write_chunk(row0, rec)
        w.finalize(theta=..., resolved=..., input_file=..., tool_version=...)
        w.close()
    """

    def __init__(
        self,
        path: Path,
        total_slices: int,
        nx: int,
        ny: int,
        dtype: Any = np.float32,
    ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # 'w' truncates. The caller already decided this is OK (either the
        # file didn't exist, or overwrite was accepted, or a _NNNN path was
        # chosen via resolve_output_path).
        self._f = h5py.File(self.path, "w")
        self._dset = self._f.create_dataset(
            "/exchange/data",
            shape=(total_slices, nx, ny),
            dtype=dtype,
            chunks=(min(64, total_slices), nx, ny),
        )
        self._closed = False

    def write_chunk(self, row0: int, data: np.ndarray) -> None:
        n = data.shape[0]
        self._dset[row0 : row0 + n] = data.astype(self._dset.dtype, copy=False)

    def finalize(
        self,
        theta: np.ndarray,
        resolved: ResolvedParams,
        input_file: Path,
        tool_version: str,
    ) -> None:
        """Write theta, provenance group, command strings, and metadata mirror."""
        # Theta
        self._f.create_dataset("/exchange/theta", data=theta.astype(np.float32))

        # Command string — the exact invocation
        argv = list(sys.argv)
        if argv:
            argv[0] = Path(argv[0]).name  # strip binary path
        command = " ".join(argv)
        command_utf8 = command.encode("utf-8")

        # Attribute on /exchange/data (HDFView-visible, tomocupy-style)
        self._dset.attrs["command"] = np.array(
            command_utf8,
            dtype=h5py.string_dtype("utf-8", len(command_utf8)),
        )
        self._dset.attrs["axes"] = "z:y:x"
        self._dset.attrs["description"] = "ReconData"

        # Provenance group
        process_group = f"/process/tomopy_recon_v{tool_version}"
        grp = self._f.require_group(process_group)
        grp.attrs["tomopy_recon_version"] = tool_version
        grp.attrs["input_file"] = str(input_file)
        grp.attrs["start_date"] = datetime.now(timezone.utc).isoformat()

        # Full command as a dataset (browsable in HDFView as a dataset, not attr)
        self._f.create_dataset(
            f"{process_group}/command",
            data=np.array(command_utf8, dtype=h5py.string_dtype("utf-8", len(command_utf8))),
        )

        # Structured params with preserved dtype + source attribute per param
        params_grp = grp.require_group("params")
        for attr, rp in resolved.values.items():
            param = PARAMS_BY_ATTR[attr]
            name = param.cli_flag.lstrip("-")
            value = rp.value
            try:
                if value is None:
                    # Record the absence explicitly as an empty string
                    ds = params_grp.create_dataset(name, data=np.bytes_(b""))
                elif isinstance(value, bool):
                    ds = params_grp.create_dataset(name, data=np.uint8(1 if value else 0))
                    ds.attrs["python_type"] = "bool"
                elif isinstance(value, (int, np.integer)):
                    ds = params_grp.create_dataset(name, data=int(value))
                elif isinstance(value, (float, np.floating)):
                    ds = params_grp.create_dataset(name, data=float(value))
                else:
                    s = str(value).encode("utf-8")
                    ds = params_grp.create_dataset(
                        name,
                        data=np.array(s, dtype=h5py.string_dtype("utf-8", len(s) or 1)),
                    )
            except Exception as e:
                log.warning("Could not write param %s=%r to H5: %s", name, value, e)
                continue
            ds.attrs["source"] = rp.source
            if rp.h5_path is not None:
                ds.attrs["h5_path"] = rp.h5_path

        # Full metadata mirror from input H5 (non-exchange, non-defaults)
        try:
            meta = read_metadata(input_file)
            write_metadata(self._f, meta)
            log.info("Mirrored %d metadata entries from input H5.", len(meta))
        except Exception as e:
            log.warning("Metadata mirror failed: %s", e)

    def close(self) -> None:
        if not self._closed:
            self._f.close()
            self._closed = True

    def __enter__(self) -> H5Writer:
        return self

    def __exit__(self, *args) -> None:
        self.close()


def read_shared_yaml(yaml_path: Path) -> dict:
    """Read the shared tomopy.yaml or return an empty dict if it doesn't exist.

    No validation here — the caller decides what to do with the contents.
    Used by find-center (to update centers:) and recon (to preserve centers:
    when rewriting).
    """
    if not yaml_path.is_file():
        return {}
    with open(yaml_path) as f:
        return yaml.safe_load(f) or {}


def update_shared_yaml_after_find_center(
    yaml_path: Path,
    method: str,
    center_meta: dict,
    selected_value: float | None,
    input_file: Path,
    tool_version: str,
) -> None:
    """Upsert this method's entry under centers: and optionally select it.

    If selected_value is not None, top-level rotation_axis is updated to it
    and centers.<method>.selected is set to true, clearing every other
    centers.*.selected.
    """
    doc = read_shared_yaml(yaml_path)
    doc.setdefault("input_file", str(input_file))
    doc.setdefault("tomopy_recon_version", tool_version)

    centers = doc.setdefault("centers", {})
    centers[method] = dict(center_meta)

    if selected_value is not None:
        for name, entry in centers.items():
            if isinstance(entry, dict):
                entry["selected"] = (name == method)
        centers[method]["selected"] = True
        doc["rotation_axis"] = float(selected_value)
    else:
        # Method didn't produce a single value (e.g. manual). Don't flip flags.
        centers[method].setdefault("selected", False)

    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with open(yaml_path, "w") as f:
        yaml.safe_dump(doc, f, sort_keys=False, default_flow_style=False)


def update_shared_yaml_with_pick(
    yaml_path: Path,
    value: float,
    input_file: Path,
    tool_version: str,
) -> None:
    """Commit `value` as the rotation axis via the `pick` method."""
    from datetime import datetime, timezone
    meta = {
        "value": float(value),
        "picked_at": datetime.now(timezone.utc).isoformat(),
    }
    update_shared_yaml_after_find_center(
        yaml_path=yaml_path,
        method="pick",
        center_meta=meta,
        selected_value=float(value),
        input_file=input_file,
        tool_version=tool_version,
    )


def write_shared_yaml_after_recon(
    yaml_path: Path,
    resolved: ResolvedParams,
    input_file: Path,
    output_h5: Path,
    tool_version: str,
) -> None:
    """Rewrite the shared YAML with the recon's resolved params at the top.

    Preserves any existing centers: block (find-center history) exactly.
    """
    existing = read_shared_yaml(yaml_path)
    centers_block = existing.get("centers")  # may be None

    doc: dict = {
        "input_file": str(input_file),
        "tomopy_recon_version": tool_version,
        "output_file": str(output_h5),
    }
    # Flat {cli-flag-name: value} for the resolved params. This is the form
    # reload-via-config expects.
    doc.update(resolved.to_yaml_dict())
    # Also include source info under a nested 'params' block so humans can
    # see provenance in the file.
    doc["params"] = resolved.to_source_dict()
    if centers_block is not None:
        doc["centers"] = centers_block

    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with open(yaml_path, "w") as f:
        yaml.safe_dump(doc, f, sort_keys=False, default_flow_style=False)


def write_sidecar_yaml(
    output_h5: Path,
    resolved: ResolvedParams,
    tool_version: str,
    input_file: Path,
    save_config: str | None = None,
) -> Path:
    """DEPRECATED (kept temporarily for tests). Writes <output>.yaml next to
    the H5 output. Day 4 prefers write_shared_yaml_after_recon which puts the
    YAML next to the input.
    """
    sidecar = output_h5.with_suffix(".yaml")
    doc = {
        "tomopy_recon_version": tool_version,
        "input_file": str(input_file),
        "output_file": str(output_h5),
        "params": resolved.to_source_dict(),
    }
    with open(sidecar, "w") as f:
        yaml.safe_dump(doc, f, sort_keys=False, default_flow_style=False)
    if save_config:
        extra = Path(save_config).expanduser().resolve()
        extra.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(sidecar, extra)
        log.info("Also wrote config to %s", extra)
    return sidecar
