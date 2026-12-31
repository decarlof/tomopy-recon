"""End-to-end recon on a synthetic DataExchange H5.

Keep this test minimal — 64-px, 32-angle Shepp-Logan — so it finishes in
under a couple of seconds. Marked `requires_science` so the fast CI job
skips it (that job has no tomopy); the conda-based CI job (day 3) will run it.
"""
from __future__ import annotations

import subprocess
import sys

import pytest
import tifffile
import yaml


def _run_cli(*args, cwd=None):
    return subprocess.run(
        [sys.executable, "-m", "tomopy_recon.cli", *args],
        capture_output=True, text=True, cwd=cwd,
    )


@pytest.mark.requires_science
def test_recon_end_to_end_gridrec(synthetic_h5, tmp_path):
    out_dir = tmp_path / "recon_out"
    r = _run_cli(
        "recon",
        "--file-name", str(synthetic_h5),
        "--rotation-axis", "32.0",
        "--algorithm", "gridrec",
        "--save-folder", str(out_dir),
    )
    assert r.returncode == 0, f"stderr: {r.stderr}\nstdout: {r.stdout}"

    # 4 slices in the synthetic phantom → 4 TIFFs.
    tiffs = sorted(out_dir.glob("rec_*.tiff"))
    assert len(tiffs) == 4

    # Each slice should be a 2D float32 array of the right shape.
    img = tifffile.imread(tiffs[0])
    assert img.ndim == 2
    assert img.dtype.name == "float32"

    # Sidecar YAML present and lists provenance.
    sidecar = out_dir / "config.yaml"
    assert sidecar.is_file()
    doc = yaml.safe_load(sidecar.read_text())
    assert "params" in doc
    assert doc["params"]["rotation-axis"]["source"] == "cli"
    assert doc["params"]["num-projections"]["source"] == "h5"
    assert doc["params"]["algorithm"]["source"] == "cli"


@pytest.mark.requires_science
def test_recon_fails_without_rotation_axis(synthetic_h5, tmp_path):
    out_dir = tmp_path / "recon_out"
    r = _run_cli(
        "recon",
        "--file-name", str(synthetic_h5),
        "--save-folder", str(out_dir),
    )
    # Exit 4 for missing rotation-axis per cli.py's ValueError handler
    assert r.returncode == 4
    assert "rotation-axis" in r.stderr or "rotation_axis" in r.stderr


@pytest.mark.requires_science
def test_recon_typo_in_cli_errors(synthetic_h5, tmp_path):
    """The clean-break bug the whole project exists to kill."""
    out_dir = tmp_path / "recon_out"
    r = _run_cli(
        "recon",
        "--file-name", str(synthetic_h5),
        "--rotatiuon-axis", "32.0",  # typo
        "--save-folder", str(out_dir),
    )
    assert r.returncode != 0
    assert "unrecognized arguments" in r.stderr


@pytest.mark.requires_science
def test_recon_strict_yaml_unknown_key_errors(synthetic_h5, tmp_path):
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("rotation_axis: 32.0\nbogus_param: 'oops'\n")
    r = _run_cli(
        "recon",
        "--file-name", str(synthetic_h5),
        "--config", str(bad_cfg),
    )
    assert r.returncode == 3
    assert "Unknown keys" in r.stderr
