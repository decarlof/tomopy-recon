"""Top-level CLI entry point for tomopy-recon.

Day 1 scaffold: subcommands are registered and respond to --help, but have
no scientific functionality yet. Day 2–3 will implement `recon` end-to-end.
"""
from __future__ import annotations

import argparse
import sys

from tomopy_recon import __version__


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Increase log verbosity (includes H5 paths for auto-sourced parameters).",
    )
    parser.add_argument(
        "--config",
        metavar="FILE",
        help="Load parameters from YAML config file. CLI flags override config values.",
    )
    parser.add_argument(
        "--allow-unknown-keys",
        action="store_true",
        help="Accept unknown keys in config files (default: strict, errors on unknown keys).",
    )


def _not_implemented(name: str) -> None:
    print(
        f"tomopy {name}: not implemented yet (day-1 scaffold).\n"
        f"Day 2–3 will add end-to-end reconstruction.",
        file=sys.stderr,
    )
    sys.exit(2)


def cmd_recon(args: argparse.Namespace) -> None:
    _not_implemented("recon")


def cmd_find_center(args: argparse.Namespace) -> None:
    _not_implemented("find-center")


def cmd_status(args: argparse.Namespace) -> None:
    _not_implemented("status")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tomopy",
        description=(
            "tomopy-recon — reconstruct synchrotron tomography data.\n"
            "Clean-break successor to tomopy-cli. Alpha; interfaces may change."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"tomopy-recon {__version__}",
    )
    sub = parser.add_subparsers(
        title="Commands",
        dest="command",
        metavar="",
        required=True,
    )

    # recon
    p_recon = sub.add_parser(
        "recon",
        help="Reconstruct one or more sinograms from an HDF5 projection file.",
        description="Reconstruct one or more sinograms from an HDF5 projection file.",
    )
    p_recon.add_argument("--file-name", required=True, help="Path to input HDF5 file.")
    _add_common_args(p_recon)
    p_recon.set_defaults(func=cmd_recon)

    # find-center
    p_fc = sub.add_parser(
        "find-center",
        help="Locate rotation axis for an HDF5 projection file.",
        description="Locate rotation axis for an HDF5 projection file.",
    )
    p_fc.add_argument("--file-name", required=True, help="Path to input HDF5 file.")
    _add_common_args(p_fc)
    p_fc.set_defaults(func=cmd_find_center)

    # status
    p_st = sub.add_parser(
        "status",
        help="Show resolved parameters for a given config/file combination without running.",
        description="Show resolved parameters for a given config/file combination without running.",
    )
    p_st.add_argument("--file-name", help="Path to input HDF5 file (optional).")
    _add_common_args(p_st)
    p_st.set_defaults(func=cmd_status)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)  # strict: unknown flag -> error
    args.func(args)


if __name__ == "__main__":
    main()
