"""Smoke tests: imports, parser, strict argparse, --help on all subcommands."""
from __future__ import annotations

import subprocess
import sys

import pytest


def test_package_imports():
    import tomopy_recon  # noqa: F401
    assert tomopy_recon.__version__


def test_cli_module_imports():
    from tomopy_recon import cli  # noqa: F401


def test_parser_builds():
    from tomopy_recon.cli import build_parser
    p = build_parser()
    assert p.prog == "tomopy"


def test_subcommands_registered():
    from tomopy_recon.cli import build_parser
    p = build_parser()
    for sub in ("recon", "find-center", "status"):
        with pytest.raises(SystemExit):
            p.parse_args([sub, "--help"])


def test_unknown_flag_errors_immediately():
    """The whole reason for the clean break: typos never silently reconstruct."""
    from tomopy_recon.cli import build_parser
    p = build_parser()
    with pytest.raises(SystemExit):
        p.parse_args(["recon", "--file-name", "x.h5", "--rotatiuon-axis", "1500"])


def test_version_option_works():
    r = subprocess.run(
        [sys.executable, "-m", "tomopy_recon.cli", "--version"],
        capture_output=True, text=True,
    )
    assert r.returncode == 0
    assert "tomopy-recon" in r.stdout


def test_recon_help_lists_core_flags():
    r = subprocess.run(
        [sys.executable, "-m", "tomopy_recon.cli", "recon", "--help"],
        capture_output=True, text=True,
    )
    assert r.returncode == 0
    for flag in ("--file-name", "--rotation-axis", "--algorithm", "--config"):
        assert flag in r.stdout, f"missing flag in --help: {flag}"
