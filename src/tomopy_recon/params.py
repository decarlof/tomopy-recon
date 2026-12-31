"""Declarative parameter registry for tomopy-recon.

Single source of truth. Adding a new parameter = one entry here. The CLI
parser, the YAML validator, the resolved-param logger, and the H5-metadata
extractor all read from this registry.

Each parameter has:
  cli_flag        CLI form, e.g. "--rotation-axis"
  attr            Python attribute name, e.g. "rotation_axis"
  type            Python type for argparse / YAML casting
  default         Fallback value if nothing else sets it
  choices         Optional list of allowed values
  help            Help text
  commands        Subcommands this param belongs to (set of strings)
  h5_paths        Ordered list of H5 paths to try for auto-sourcing; first hit wins

  required        True if --required (no default resolution)
  nargs           Optional argparse nargs ("+" for list, etc.)
  action          Optional argparse action ("store_true" for bool flags)

A missing H5 source is represented as an empty list, not None.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Param:
    attr: str
    cli_flag: str
    type: type | None  # None for action=store_true
    default: Any
    help: str
    commands: frozenset[str]
    choices: tuple | None = None
    required: bool = False
    nargs: str | None = None
    action: str | None = None
    h5_paths: tuple[str, ...] = ()


# Subcommand shorthands
# status is a dry-run for recon, so it accepts every recon param (same
# resolver runs, then exit without touching disk). find-center is its own
# command but shares most inputs with recon.
_RECON = frozenset(["recon", "status"])
_RECON_FC = frozenset(["recon", "status", "find-center"])
_ALL = frozenset(["recon", "status", "find-center"])


PARAMS: tuple[Param, ...] = (
    # ---- general (apply to multiple subcommands) ----
    Param(
        attr="file_name",
        cli_flag="--file-name",
        type=str,
        default=None,
        help="Path to input HDF5 projection file.",
        commands=_ALL,
        required=True,
    ),
    Param(
        attr="file_format",
        cli_flag="--file-format",
        type=str,
        default="dx",
        choices=("dx",),
        help="Input file format. Only DataExchange ('dx') is supported in v0.1.",
        commands=_ALL,
    ),
    Param(
        attr="config",
        cli_flag="--config",
        type=str,
        default=None,
        help="Load parameters from YAML config file. CLI flags override config values.",
        commands=_ALL,
    ),
    Param(
        attr="save_config",
        cli_flag="--save-config",
        type=str,
        default=None,
        help="In addition to the sidecar, write resolved YAML to this path.",
        commands=_RECON_FC,
    ),
    Param(
        attr="allow_unknown_keys",
        cli_flag="--allow-unknown-keys",
        type=None,
        default=False,
        help="Accept unknown keys in config files (default: strict).",
        commands=_ALL,
        action="store_true",
    ),
    Param(
        attr="verbose",
        cli_flag="--verbose",
        type=None,
        default=False,
        help="Increase log verbosity (includes H5 paths for auto-sourced parameters).",
        commands=_ALL,
        action="store_true",
    ),
    # ---- geometry ----
    Param(
        attr="rotation_axis",
        cli_flag="--rotation-axis",
        type=float,
        default=None,
        help="Rotation axis position (pixel column, floating-point).",
        commands=_RECON_FC,
    ),
    Param(
        attr="num_projections",
        cli_flag="--num-projections",
        type=int,
        default=None,
        help="Number of angular projections. Usually auto-sourced from the H5 file.",
        commands=_RECON,
        h5_paths=(
            "/process/acquisition/rotation/num_angles",
        ),
    ),
    # ---- reconstruction ----
    Param(
        attr="algorithm",
        cli_flag="--algorithm",
        type=str,
        default="gridrec",
        choices=("fbp", "gridrec"),
        help="Reconstruction algorithm (v0.1 supports fbp and gridrec).",
        commands=_RECON,
    ),
    Param(
        attr="filter_name",
        cli_flag="--filter-name",
        type=str,
        default="shepp",
        choices=("none", "ramlak", "shepp", "cosine", "hann", "hamming", "parzen"),
        help="Filter for fbp/gridrec reconstruction.",
        commands=_RECON,
    ),
    Param(
        attr="ncore",
        cli_flag="--ncore",
        type=int,
        default=None,
        help="Number of OpenMP threads. Default: let tomopy auto-detect.",
        commands=_RECON,
    ),
    # ---- output ----
    Param(
        attr="save_file",
        cli_flag="--save-file",
        type=str,
        default=None,
        help="Output HDF5 path. Default: <input-stem>_rec.h5 next to input file.",
        commands=_RECON,
    ),
    Param(
        attr="nooverwrite",
        cli_flag="--nooverwrite",
        type=None,
        default=False,
        action="store_true",
        help=(
            "If output file exists, pick the next free <stem>_0001.h5, "
            "<stem>_0002.h5, ... instead of overwriting. Default: overwrite "
            "(with a warning)."
        ),
        commands=_RECON,
    ),
)


# Fast lookup helpers
PARAMS_BY_ATTR: dict[str, Param] = {p.attr: p for p in PARAMS}
PARAMS_BY_CLI: dict[str, Param] = {p.cli_flag: p for p in PARAMS}


def params_for(command: str) -> tuple[Param, ...]:
    """All parameters that apply to the given subcommand."""
    return tuple(p for p in PARAMS if command in p.commands)


def validate_registry() -> None:
    """Sanity-check the registry at import time. Raises on misconfiguration."""
    seen_attrs: set[str] = set()
    seen_cli: set[str] = set()
    for p in PARAMS:
        if p.attr in seen_attrs:
            raise ValueError(f"Duplicate attr in registry: {p.attr}")
        if p.cli_flag in seen_cli:
            raise ValueError(f"Duplicate CLI flag in registry: {p.cli_flag}")
        seen_attrs.add(p.attr)
        seen_cli.add(p.cli_flag)
        # attr should be snake_case equivalent of CLI flag
        expected = p.cli_flag.lstrip("-").replace("-", "_")
        if p.attr != expected:
            raise ValueError(
                f"Param {p.attr!r}: attr does not match CLI flag {p.cli_flag!r} "
                f"(expected attr={expected!r})"
            )
        # action=store_true implies type=None, default=False
        if p.action == "store_true":
            if p.type is not None:
                raise ValueError(f"Param {p.attr!r}: store_true action requires type=None")
            if p.default is not False:
                raise ValueError(f"Param {p.attr!r}: store_true action requires default=False")


validate_registry()
