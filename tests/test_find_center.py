"""End-to-end find-center: vo, manual, pick, round-trip to recon."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml


def _run_cli(*args, cwd=None):
    return subprocess.run(
        [sys.executable, "-m", "tomopy_recon.cli", *args],
        capture_output=True, text=True, cwd=cwd,
    )


def _shared_yaml(input_h5: Path) -> Path:
    return input_h5.parent / f"{input_h5.stem}_tomopy.yaml"


@pytest.mark.requires_science
def test_find_center_vo_writes_shared_yaml(synthetic_h5: Path):
    r = _run_cli("find-center", "--file-name", str(synthetic_h5))
    assert r.returncode == 0, f"stderr: {r.stderr}"
    assert "rotation-axis" in r.stdout
    assert "method=vo" in r.stdout

    shared = _shared_yaml(synthetic_h5)
    assert shared.is_file()
    doc = yaml.safe_load(shared.read_text())

    # We don't assert vo's value on this tiny 64x64 phantom (Vo's method
    # doesn't reliably find a good center on such a small symmetric
    # reconstruction). We just assert the wiring: vo ran, wrote its entry,
    # got selected, and the top-level rotation_axis matches.
    assert "rotation_axis" in doc
    assert isinstance(doc["rotation_axis"], (int, float))
    assert "centers" in doc
    assert "vo" in doc["centers"]
    assert doc["centers"]["vo"]["selected"] is True
    assert doc["centers"]["vo"]["value"] == doc["rotation_axis"]


@pytest.mark.requires_science
def test_pick_commits_value(synthetic_h5: Path):
    r = _run_cli("find-center", "--file-name", str(synthetic_h5), "--pick", "33.25")
    assert r.returncode == 0, f"stderr: {r.stderr}"
    assert "rotation-axis = 33.250" in r.stdout

    shared = _shared_yaml(synthetic_h5)
    assert shared.is_file()
    doc = yaml.safe_load(shared.read_text())
    assert doc["rotation_axis"] == 33.25
    assert doc["centers"]["pick"]["value"] == 33.25
    assert doc["centers"]["pick"]["selected"] is True


@pytest.mark.requires_science
def test_pick_flips_selected_flags(synthetic_h5: Path):
    # First: vo runs, vo.selected=True
    r1 = _run_cli("find-center", "--file-name", str(synthetic_h5))
    assert r1.returncode == 0
    # Then: pick overrides, pick.selected=True, vo.selected=False
    r2 = _run_cli("find-center", "--file-name", str(synthetic_h5), "--pick", "33.0")
    assert r2.returncode == 0

    shared = _shared_yaml(synthetic_h5)
    doc = yaml.safe_load(shared.read_text())
    assert doc["centers"]["vo"]["selected"] is False
    assert doc["centers"]["pick"]["selected"] is True
    assert doc["rotation_axis"] == 33.0


@pytest.mark.requires_science
def test_pick_and_method_are_mutually_exclusive(synthetic_h5: Path):
    r = _run_cli(
        "find-center", "--file-name", str(synthetic_h5),
        "--pick", "33.0", "--method", "vo",
    )
    assert r.returncode == 4
    assert "mutually exclusive" in r.stderr


@pytest.mark.requires_science
def test_ai_method_errors_not_implemented(synthetic_h5: Path):
    r = _run_cli("find-center", "--file-name", str(synthetic_h5), "--method", "ai")
    assert r.returncode == 5
    assert "not wired in v0.1" in r.stderr


@pytest.mark.requires_science
def test_manual_mode_writes_candidate_tiffs(synthetic_h5: Path):
    r = _run_cli(
        "find-center", "--file-name", str(synthetic_h5),
        "--method", "manual",
        "--center", "32.0",
        "--range", "4.0",    # 9 candidates at step 0.5
        "--step", "0.5",
    )
    assert r.returncode == 0, f"stderr: {r.stderr}"

    manual_dir = synthetic_h5.parent / f"{synthetic_h5.stem}_centers_manual"
    assert manual_dir.is_dir()
    tiffs = sorted(manual_dir.glob("cand_*.tiff"))
    # center 32.0, range 4.0 (i.e. 30.0..34.0), step 0.5 → 9 candidates
    assert len(tiffs) == 9
    # Filenames encode the center value to 3 decimal places
    assert tiffs[0].name == "cand_30.000.tiff"
    assert tiffs[-1].name == "cand_34.000.tiff"

    shared = _shared_yaml(synthetic_h5)
    doc = yaml.safe_load(shared.read_text())
    assert "manual" in doc["centers"]
    assert doc["centers"]["manual"]["n_candidates"] == 9
    # Manual does NOT set selected → no rotation_axis should be set yet
    # (unless a prior method set one)
    assert doc["centers"]["manual"].get("selected") is False


@pytest.mark.requires_science
def test_full_workflow_find_center_then_recon(synthetic_h5: Path, tmp_path: Path):
    """find-center writes YAML; subsequent recon auto-loads it."""
    # Step 1: find the center (vo)
    r1 = _run_cli("find-center", "--file-name", str(synthetic_h5))
    assert r1.returncode == 0

    # Step 2: recon with NO --config, NO --rotation-axis — should pick up
    # the center from the shared YAML auto-loaded by cli._resolve_and_log
    out_h5 = tmp_path / "out.h5"
    r2 = _run_cli(
        "recon", "--file-name", str(synthetic_h5),
        "--save-file", str(out_h5),
    )
    assert r2.returncode == 0, f"stderr: {r2.stderr}\nstdout: {r2.stdout}"
    # The log goes to stderr (logging.basicConfig default); messages show up
    # in either stream depending on the handler, so check both.
    combined = r2.stdout + r2.stderr
    assert "Auto-loading shared config" in combined
    assert "(config)" in combined

    assert out_h5.is_file()


@pytest.mark.requires_science
def test_centers_block_does_not_trip_strict_yaml_validation(synthetic_h5: Path, tmp_path: Path):
    """The 'centers:' reserved key in a YAML must not cause --config to error."""
    custom = tmp_path / "custom.yaml"
    custom.write_text(
        "rotation_axis: 32.0\n"
        "algorithm: gridrec\n"
        "centers:\n"
        "  vo:\n"
        "    value: 32.0\n"
        "    selected: true\n"
    )
    out_h5 = tmp_path / "out.h5"
    r = _run_cli(
        "recon", "--file-name", str(synthetic_h5),
        "--config", str(custom),
        "--save-file", str(out_h5),
    )
    assert r.returncode == 0, f"stderr: {r.stderr}"
