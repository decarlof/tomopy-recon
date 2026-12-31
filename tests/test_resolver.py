"""Resolver precedence + source tracking + YAML strictness."""
from __future__ import annotations

import argparse

import pytest

from tomopy_recon.config import (
    UnknownYamlKeyError,
    format_resolved_log,
    load_yaml,
    resolve,
)


def _ns(**kwargs) -> argparse.Namespace:
    """Build a Namespace with SUPPRESS semantics — only the kwargs you pass
    are 'present on the CLI'. This matches how cli.py constructs its parser."""
    return argparse.Namespace(**kwargs)


def test_cli_beats_config_beats_h5_beats_default():
    args = _ns(file_name="x.h5", rotation_axis=1500.0)
    yaml_cfg = {"rotation_axis": 1400.0, "algorithm": "fbp"}
    h5_meta = {"num_projections": (1500, "/process/.../num_angles")}

    r = resolve("recon", args, yaml_cfg=yaml_cfg, h5_meta=h5_meta)

    assert r.values["file_name"].source == "cli"
    assert r.values["file_name"].value == "x.h5"

    assert r.values["rotation_axis"].source == "cli"
    assert r.values["rotation_axis"].value == 1500.0

    assert r.values["algorithm"].source == "config"
    assert r.values["algorithm"].value == "fbp"

    assert r.values["num_projections"].source == "h5"
    assert r.values["num_projections"].value == 1500
    assert r.values["num_projections"].h5_path == "/process/.../num_angles"

    # filter_name wasn't set anywhere → default
    assert r.values["filter_name"].source == "default"
    assert r.values["filter_name"].value == "shepp"


def test_required_without_any_source_raises():
    args = _ns()
    with pytest.raises(ValueError, match="Required parameter --file-name"):
        resolve("recon", args)


def test_load_yaml_strict_unknown_key_raises(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("rotation_axis: 1486.75\nunknown_param: 42\n")
    with pytest.raises(UnknownYamlKeyError):
        load_yaml(p)


def test_load_yaml_allow_unknown_keys(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("rotation_axis: 1486.75\nunknown_param: 42\n")
    cfg = load_yaml(p, allow_unknown_keys=True)
    assert cfg == {"rotation_axis": 1486.75}  # unknown_param silently dropped


def test_load_yaml_hyphen_and_underscore_both_ok(tmp_path):
    p = tmp_path / "ok.yaml"
    p.write_text("rotation-axis: 1486.75\nalgorithm: fbp\n")
    cfg = load_yaml(p)
    assert cfg == {"rotation_axis": 1486.75, "algorithm": "fbp"}


def test_format_resolved_log_includes_source():
    args = _ns(file_name="x.h5", rotation_axis=1500.0)
    r = resolve("recon", args)
    text = format_resolved_log(r)
    assert "file-name" in text
    assert "(cli)" in text
    assert "(default)" in text


def test_format_resolved_log_verbose_shows_h5_path():
    args = _ns(file_name="x.h5", rotation_axis=1500.0)
    r = resolve("recon", args, h5_meta={"num_projections": (1500, "/foo/bar")})
    text = format_resolved_log(r, verbose=True)
    assert "/foo/bar" in text
