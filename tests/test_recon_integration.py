"""End-to-end recon on a synthetic DataExchange H5, HDF5 output.

Kept small (64-px, 32-angle Shepp-Logan) for CI speed.
Marked @requires_science so the pip-only CI job skips it.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import h5py
import pytest
import yaml


def _run_cli(*args, cwd=None):
    return subprocess.run(
        [sys.executable, "-m", "tomopy_recon.cli", *args],
        capture_output=True, text=True, cwd=cwd,
    )


@pytest.mark.requires_science
def test_recon_end_to_end_gridrec(synthetic_h5: Path, tmp_path: Path):
    out_h5 = tmp_path / "out.h5"
    r = _run_cli(
        "recon",
        "--file-name", str(synthetic_h5),
        "--rotation-axis", "32.0",
        "--algorithm", "gridrec",
        "--save-file", str(out_h5),
    )
    assert r.returncode == 0, f"stderr: {r.stderr}\nstdout: {r.stdout}"

    # Output H5 exists and has the right structure.
    assert out_h5.is_file()
    with h5py.File(out_h5, "r") as f:
        assert "/exchange/data" in f
        rec = f["/exchange/data"]
        assert rec.shape == (4, 64, 64)
        assert rec.dtype == "float32"
        # Command string attribute
        assert "command" in rec.attrs
        cmd = rec.attrs["command"]
        if isinstance(cmd, bytes):
            cmd = cmd.decode()
        assert "tomopy_recon.cli" in cmd or "cli.py" in cmd
        assert "--rotation-axis" in cmd
        # Axes attr
        assert rec.attrs["axes"] == "z:y:x"

        # Theta mirrored
        assert "/exchange/theta" in f
        assert f["/exchange/theta"].shape == (32,)

        # Provenance group
        proc_groups = [k for k in f["/process"] if k.startswith("tomopy_recon_v")]
        assert len(proc_groups) == 1
        proc = f[f"/process/{proc_groups[0]}"]
        assert "command" in proc  # dataset form
        assert "params" in proc

        # Per-param provenance
        assert proc["params/rotation-axis"].attrs["source"] == "cli"
        assert proc["params/num-projections"].attrs["source"] == "h5"
        assert proc["params/num-projections"].attrs["h5_path"] == (
            "/process/acquisition/rotation/num_angles"
        )
        assert proc["params/algorithm"].attrs["source"] == "cli"
        # Dtype preservation: rotation-axis is float, num-projections int
        assert float(proc["params/rotation-axis"][()]) == 32.0
        assert int(proc["params/num-projections"][()]) == 32

        # Metadata mirror (from synthetic conftest H5, only num_angles is there)
        assert "/process/acquisition/rotation/num_angles" in f

    # Day 4: shared YAML lives next to the INPUT, named <input-stem>_tomopy.yaml
    shared = synthetic_h5.parent / f"{synthetic_h5.stem}_tomopy.yaml"
    assert shared.is_file()
    doc = yaml.safe_load(shared.read_text())
    assert doc["params"]["rotation-axis"]["source"] == "cli"
    assert doc["params"]["num-projections"]["source"] == "h5"
    # Top-level flat params for easy reload via --config
    assert doc["rotation-axis"] == 32.0
    assert doc["algorithm"] == "gridrec"


@pytest.mark.requires_science
def test_recon_fails_without_rotation_axis(synthetic_h5: Path, tmp_path: Path):
    out_h5 = tmp_path / "out.h5"
    r = _run_cli(
        "recon",
        "--file-name", str(synthetic_h5),
        "--save-file", str(out_h5),
    )
    assert r.returncode == 4
    assert "rotation-axis" in r.stderr or "rotation_axis" in r.stderr


@pytest.mark.requires_science
def test_recon_typo_in_cli_errors(synthetic_h5: Path, tmp_path: Path):
    """The clean-break bug this whole project exists to kill."""
    out_h5 = tmp_path / "out.h5"
    r = _run_cli(
        "recon",
        "--file-name", str(synthetic_h5),
        "--rotatiuon-axis", "32.0",
        "--save-file", str(out_h5),
    )
    assert r.returncode != 0
    assert "unrecognized arguments" in r.stderr


@pytest.mark.requires_science
def test_recon_strict_yaml_unknown_key_errors(synthetic_h5: Path, tmp_path: Path):
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("rotation_axis: 32.0\nbogus_param: 'oops'\n")
    r = _run_cli(
        "recon",
        "--file-name", str(synthetic_h5),
        "--config", str(bad_cfg),
    )
    assert r.returncode == 3
    assert "Unknown keys" in r.stderr


@pytest.mark.requires_science
def test_recon_overwrite_default_warns_and_clobbers(synthetic_h5: Path, tmp_path: Path):
    out_h5 = tmp_path / "out.h5"
    args = [
        "recon",
        "--file-name", str(synthetic_h5),
        "--rotation-axis", "32.0",
        "--save-file", str(out_h5),
    ]
    # First run
    r1 = _run_cli(*args)
    assert r1.returncode == 0
    size1 = out_h5.stat().st_size
    # Second run — should warn and overwrite
    r2 = _run_cli(*args)
    assert r2.returncode == 0
    assert "OVERWRITTEN" in r2.stdout + r2.stderr
    # One file still; no _0001.h5
    assert not (tmp_path / "out_0001.h5").exists()
    assert out_h5.is_file()
    # Size shouldn't change much (same inputs)
    size2 = out_h5.stat().st_size
    assert abs(size1 - size2) < size1 * 0.1


@pytest.mark.requires_science
def test_recon_nooverwrite_generates_incremented_name(synthetic_h5: Path, tmp_path: Path):
    out_h5 = tmp_path / "out.h5"
    base_args = [
        "recon",
        "--file-name", str(synthetic_h5),
        "--rotation-axis", "32.0",
        "--save-file", str(out_h5),
    ]
    r1 = _run_cli(*base_args)
    assert r1.returncode == 0
    assert out_h5.is_file()
    # Second run with --nooverwrite → out_0001.h5 (only the H5 increments;
    # the shared YAML is pinned to the input stem and gets overwritten in place)
    r2 = _run_cli(*base_args, "--nooverwrite")
    assert r2.returncode == 0
    assert (tmp_path / "out_0001.h5").is_file()
    # Shared YAML next to the input, NOT next to the output
    shared = synthetic_h5.parent / f"{synthetic_h5.stem}_tomopy.yaml"
    assert shared.is_file()
    # Original H5 output untouched by the second run
    assert out_h5.is_file()


@pytest.mark.requires_science
def test_recon_save_config_copies_shared_yaml(synthetic_h5: Path, tmp_path: Path):
    out_h5 = tmp_path / "out.h5"
    extra_cfg = tmp_path / "saved" / "config.yaml"
    r = _run_cli(
        "recon",
        "--file-name", str(synthetic_h5),
        "--rotation-axis", "32.0",
        "--save-file", str(out_h5),
        "--save-config", str(extra_cfg),
    )
    assert r.returncode == 0, f"stderr: {r.stderr}"
    shared = synthetic_h5.parent / f"{synthetic_h5.stem}_tomopy.yaml"
    assert shared.is_file()        # shared YAML next to input
    assert extra_cfg.is_file()     # extra copy

    # The extra copy is identical to the shared YAML
    assert extra_cfg.read_text() == shared.read_text()
