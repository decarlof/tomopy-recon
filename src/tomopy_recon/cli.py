"""Top-level CLI entry point for tomopy-recon.

Day 2: `recon` subcommand works end-to-end for DataExchange H5 files with
fbp/gridrec algorithms. `find-center` and `status` still scaffold-only.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from tomopy_recon import __version__
from tomopy_recon.config import (
    UnknownYamlKeyError,
    format_resolved_log,
    load_yaml,
    resolve,
    shared_yaml_path,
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

    file_name = getattr(args, "file_name", None)

    # If --config is given, use it explicitly. Otherwise, look for the shared
    # <input-stem>_tomopy.yaml next to the input H5 and auto-load it if present.
    # This is the "first caller creates, subsequent runs update in place" rule.
    yaml_cfg = {}
    config_path = getattr(args, "config", None)
    if config_path:
        yaml_cfg = load_yaml(config_path, allow_unknown_keys=allow_unknown)
    elif file_name:
        auto_path = shared_yaml_path(Path(file_name))
        if auto_path.is_file():
            log.info("Auto-loading shared config: %s", auto_path)
            yaml_cfg = load_yaml(auto_path, allow_unknown_keys=allow_unknown)

    # H5 metadata only extracted if we have a file to look into
    h5_meta = {}
    if not file_name:
        file_name = yaml_cfg.get("file_name")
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
    from tomopy_recon import center as center_mod  # lazy (imports tomopy)
    from tomopy_recon.io import (
        update_shared_yaml_after_find_center,
        update_shared_yaml_with_pick,
    )

    # Validate mutual exclusion of --pick and --method up front. Both get
    # argparse defaults via SUPPRESS so check presence on the Namespace.
    has_pick = hasattr(args, "pick") and args.pick is not None
    has_method_explicit = "method" in args and isinstance(args.method, str)
    if has_pick and has_method_explicit:
        log.error("--pick and --method are mutually exclusive; pick one.")
        sys.exit(4)

    resolved = _resolve_and_log(args)
    input_file = Path(resolved.file_name).expanduser().resolve()
    yaml_path = shared_yaml_path(input_file)

    # --pick path: no search, just commit the value.
    if has_pick:
        value = float(args.pick)
        update_shared_yaml_with_pick(
            yaml_path=yaml_path,
            value=value,
            input_file=input_file,
            tool_version=__version__,
        )
        log.info("Committed rotation_axis = %.3f to %s", value, yaml_path)
        print(f"rotation-axis = {value:.3f}")
        return

    method = resolved.method
    slice_row = getattr(resolved, "find_center_slice", None)

    # Manual mode: generate TIFFs, update YAML with the sweep metadata.
    if method == "manual":
        current_axis = getattr(resolved, "rotation_axis", None)
        center_arg = getattr(resolved, "center", None)
        if center_arg is None:
            center_arg = current_axis  # fall back to selected rotation_axis
        range_ = float(resolved.range)
        step = float(resolved.step)
        out_dir = input_file.parent / f"{input_file.stem}_centers_manual"

        meta = center_mod.manual_candidates(
            h5=input_file,
            out_dir=out_dir,
            center=center_arg,
            range_=range_,
            step=step,
            slice_row=slice_row,
        )
        update_shared_yaml_after_find_center(
            yaml_path=yaml_path,
            method="manual",
            center_meta=meta,
            selected_value=None,  # manual doesn't pick; user inspects + --pick
            input_file=input_file,
            tool_version=__version__,
        )
        log.info("Wrote %d candidates to %s", meta["n_candidates"], out_dir)
        log.info("Updated shared YAML: %s", yaml_path)
        print(f"Open {out_dir} in Fiji, scrub through cand_*.tiff, then:")
        print(f"    tomopy find-center --file-name {input_file} --pick <CENTER>")
        return

    # Auto-find methods.
    try:
        center, meta = center_mod.run_method(method, input_file, slice_row)
    except NotImplementedError as e:
        log.error("%s", e)
        sys.exit(5)
    update_shared_yaml_after_find_center(
        yaml_path=yaml_path,
        method=method,
        center_meta=meta,
        selected_value=center,
        input_file=input_file,
        tool_version=__version__,
    )
    log.info("Updated shared YAML: %s", yaml_path)
    print(f"rotation-axis = {center:.3f}  (method={method})")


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
