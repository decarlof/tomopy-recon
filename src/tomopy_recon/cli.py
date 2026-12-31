"""Top-level CLI entry point for tomopy-recon.

Day 2: `recon` subcommand works end-to-end for DataExchange H5 files with
fbp/gridrec algorithms. `find-center` and `status` still scaffold-only.
"""
from __future__ import annotations

import argparse
import logging
import sys

from tomopy_recon import __version__
from tomopy_recon.config import (
    UnknownYamlKeyError,
    format_resolved_log,
    load_yaml,
    resolve,
)
from tomopy_recon.h5_meta import extract as extract_h5_meta
from tomopy_recon.params import Param, params_for

log = logging.getLogger("tomopy_recon")


def _add_param_to_parser(parser: argparse.ArgumentParser, param: Param) -> None:
    """Add a Param from the registry to an argparse parser.

    Crucially, every arg gets default=argparse.SUPPRESS so that unset flags
    are absent from the resulting Namespace. The resolver uses this to tell
    'user actually passed this flag' apart from 'user left it at the default'.
    """
    kwargs: dict = {
        "help": param.help,
        "default": argparse.SUPPRESS,
    }
    if param.action:
        kwargs["action"] = param.action
    else:
        kwargs["type"] = param.type
    if param.choices is not None:
        kwargs["choices"] = list(param.choices)
    if param.nargs is not None:
        kwargs["nargs"] = param.nargs
    if param.required:
        kwargs["required"] = True
    parser.add_argument(param.cli_flag, **kwargs)


def _build_subparser(sub, name: str, help_text: str, description: str = None) -> argparse.ArgumentParser:
    """Create a subparser pre-populated with that subcommand's registry params."""
    p = sub.add_parser(name, help=help_text, description=description or help_text)
    for param in params_for(name):
        _add_param_to_parser(p, param)
    return p


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tomopy",
        description=(
            "tomopy-recon — reconstruct synchrotron tomography data.\n"
            "Clean-break successor to tomopy-cli. Alpha; interfaces may change."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"tomopy-recon {__version__}")
    sub = parser.add_subparsers(title="Commands", dest="command", metavar="", required=True)

    p_recon = _build_subparser(
        sub,
        "recon",
        "Reconstruct one or more sinograms from an HDF5 projection file.",
    )
    p_recon.set_defaults(func=cmd_recon)

    p_fc = _build_subparser(
        sub,
        "find-center",
        "Locate rotation axis for an HDF5 projection file.",
    )
    p_fc.set_defaults(func=cmd_find_center)

    p_st = _build_subparser(
        sub,
        "status",
        "Show resolved parameters for a given config/file combination without running.",
    )
    p_st.set_defaults(func=cmd_status)

    return parser


def _resolve_and_log(args: argparse.Namespace):
    """Shared: load YAML (if any), load H5 meta, run the resolver, log."""
    # Note: argparse added with default=SUPPRESS means only flags the user
    # actually passed are present on `args`. getattr(args, X, DEFAULT) for
    # anything we want to read without triggering AttributeError.
    allow_unknown = getattr(args, "allow_unknown_keys", False)
    verbose = getattr(args, "verbose", False)

    yaml_cfg = {}
    config_path = getattr(args, "config", None)
    if config_path:
        yaml_cfg = load_yaml(config_path, allow_unknown_keys=allow_unknown)

    # H5 metadata only extracted if we have a file to look into
    h5_meta = {}
    file_name = getattr(args, "file_name", None) or yaml_cfg.get("file_name")
    if file_name:
        try:
            h5_meta = extract_h5_meta(file_name)
        except (OSError, KeyError) as e:
            log.warning("Could not extract H5 metadata from %s: %s", file_name, e)

    resolved = resolve(args.command, args, yaml_cfg=yaml_cfg, h5_meta=h5_meta)

    log.info("%s", format_resolved_log(resolved, verbose=verbose))
    return resolved


def cmd_recon(args: argparse.Namespace) -> None:
    from tomopy_recon.recon import reconstruct  # lazy import for faster --help
    resolved = _resolve_and_log(args)
    summary = reconstruct(resolved)
    log.info("Done. Wrote %d slices to %s", summary["total_slices"], summary["output_file"])


def cmd_find_center(args: argparse.Namespace) -> None:
    print("tomopy find-center: not implemented yet (day 4).", file=sys.stderr)
    sys.exit(2)


def cmd_status(args: argparse.Namespace) -> None:
    # status is read-only: resolve + log, then exit without running anything.
    _resolve_and_log(args)


def main(argv: list[str] | None = None) -> None:
    # Basic logging setup. Day 3 will add file logging + per-run log dir.
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
    )
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        args.func(args)
    except UnknownYamlKeyError as e:
        log.error("Config error: %s", e)
        sys.exit(3)
    except ValueError as e:
        log.error("Error: %s", e)
        sys.exit(4)


if __name__ == "__main__":
    main()
