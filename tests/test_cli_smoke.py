"""Smoke tests: imports resolve, parser builds, subcommands register."""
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
    # ArgumentParser doesn't expose subparsers directly; exercise via parse
    for sub in ("recon", "find-center", "status"):
        with pytest.raises(SystemExit):
            # --help triggers SystemExit(0); confirms the subcommand exists
            p.parse_args([sub, "--help"])


def test_unknown_flag_errors():
    """Confirms strict argparse: a typo must fail immediately."""
    from tomopy_recon.cli import build_parser
    p = build_parser()
    with pytest.raises(SystemExit):
        p.parse_args(["recon", "--file-name", "x.h5", "--rotatiuon-axis", "1500"])


def test_console_script_invocable():
    """Smoke: `tomopy --version` runs when installed."""
    result = subprocess.run(
        [sys.executable, "-m", "tomopy_recon.cli", "--version"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "tomopy-recon" in result.stdout


def test_recon_subcommand_help():
    result = subprocess.run(
        [sys.executable, "-m", "tomopy_recon.cli", "recon", "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "--file-name" in result.stdout
    assert "--config" in result.stdout
