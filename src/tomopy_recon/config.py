"""Four-source parameter resolver: CLI > YAML config > H5 metadata > default.

The resolver takes:
  - argparse Namespace (which flags did the user actually pass vs. which
    are sitting at their argparse-defaults?)
  - optional YAML config dict (from --config FILE)
  - optional H5 metadata dict from h5_meta.extract()

And returns a ResolvedParams object that holds both the value and the source
for each param — needed for the resolved-param log and the sidecar YAML.

"Which flags did the user actually pass?" trick: build the argparse parser
with SUPPRESS as the default, so unset flags land as absent from the
Namespace instead of as None. This is how we distinguish "user passed
--rotation-axis None" (never happens in practice) from "user didn't pass it".
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from tomopy_recon.params import PARAMS_BY_ATTR, params_for


@dataclass(frozen=True)
class ResolvedParam:
    value: Any
    source: str  # "cli" | "config" | "h5" | "default"
    h5_path: str | None = None  # populated when source == "h5"


@dataclass(frozen=True)
class ResolvedParams:
    values: dict[str, ResolvedParam]

    def __getattr__(self, name: str) -> Any:
        try:
            return self.values[name].value
        except KeyError as e:
            raise AttributeError(name) from e

    def to_yaml_dict(self) -> dict[str, Any]:
        """Flat {param: value} dict for sidecar YAML."""
        return {p.cli_flag.lstrip("-"): rp.value for p, rp in self._iter()}

    def to_source_dict(self) -> dict[str, dict[str, Any]]:
        """Nested dict with source info for the resolved-param log."""
        out: dict[str, dict[str, Any]] = {}
        for p, rp in self._iter():
            entry: dict[str, Any] = {"value": rp.value, "source": rp.source}
            if rp.h5_path is not None:
                entry["h5_path"] = rp.h5_path
            out[p.cli_flag.lstrip("-")] = entry
        return out

    def _iter(self):
        for attr, rp in self.values.items():
            yield PARAMS_BY_ATTR[attr], rp


class UnknownYamlKeyError(ValueError):
    pass


# Reserved YAML top-level keys that are always tolerated even under strict
# validation. These are tool-maintained metadata blocks that subcommands may
# read or write, but they are not parameters in the registry. Day 4 adds
# 'centers' (find-center method history). Future additions: 'input_file',
# 'tomopy_recon_version' (provenance breadcrumbs).
RESERVED_YAML_KEYS: frozenset[str] = frozenset(
    ["centers", "input_file", "output_file", "params", "tomopy_recon_version"]
)


def load_yaml(path: str | Path, allow_unknown_keys: bool = False) -> dict[str, Any]:
    """Load a YAML config file and validate its keys against the registry.

    Keys in the YAML may use either CLI-flag form ('rotation-axis') or
    Python-attr form ('rotation_axis'). Both are accepted and normalized to
    the attr form on return.

    Reserved keys (centers, input_file, tomopy_recon_version) are ignored
    silently — they carry provenance/history, not configuration.
    """
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config file must contain a YAML mapping, got {type(raw).__name__}")
    normalized: dict[str, Any] = {}
    unknown: list[str] = []
    for k, v in raw.items():
        if k in RESERVED_YAML_KEYS:
            continue
        attr = k.replace("-", "_")
        if attr in PARAMS_BY_ATTR:
            normalized[attr] = v
        else:
            unknown.append(k)
    if unknown and not allow_unknown_keys:
        raise UnknownYamlKeyError(
            f"Unknown keys in {path}: {', '.join(sorted(unknown))}. "
            f"Pass --allow-unknown-keys to tolerate (not recommended)."
        )
    return normalized


def shared_yaml_path(input_h5: Path) -> Path:
    """Convention: one YAML per scan, next to the input H5, named by input stem."""
    return input_h5.parent / f"{input_h5.stem}_tomopy.yaml"


def resolve(
    command: str,
    cli_ns: argparse.Namespace,
    yaml_cfg: dict[str, Any] | None = None,
    h5_meta: dict[str, tuple[Any, str]] | None = None,
) -> ResolvedParams:
    """Merge the four sources with precedence CLI > YAML > H5 > default.

    `cli_ns` is the Namespace from an argparse parser built with SUPPRESS as
    the per-arg default, so attributes present on the Namespace were actually
    passed on the command line (not inferred from a default).
    """
    yaml_cfg = yaml_cfg or {}
    h5_meta = h5_meta or {}
    resolved: dict[str, ResolvedParam] = {}

    for param in params_for(command):
        attr = param.attr
        # 1. CLI
        if hasattr(cli_ns, attr):
            resolved[attr] = ResolvedParam(value=getattr(cli_ns, attr), source="cli")
            continue
        # 2. YAML
        if attr in yaml_cfg:
            resolved[attr] = ResolvedParam(value=yaml_cfg[attr], source="config")
            continue
        # 3. H5
        if attr in h5_meta:
            val, h5_path = h5_meta[attr]
            resolved[attr] = ResolvedParam(value=val, source="h5", h5_path=h5_path)
            continue
        # 4. default
        if param.required:
            raise ValueError(
                f"Required parameter {param.cli_flag} has no value "
                f"(not on CLI, not in config, not in H5, no default)."
            )
        resolved[attr] = ResolvedParam(value=param.default, source="default")

    return ResolvedParams(values=resolved)


def format_resolved_log(resolved: ResolvedParams, verbose: bool = False) -> str:
    """Compact table of resolved params and sources, suitable for logging."""
    rows = []
    for attr, rp in resolved.values.items():
        param = PARAMS_BY_ATTR[attr]
        src = rp.source
        if verbose and rp.h5_path is not None:
            src = f"h5 ({rp.h5_path})"
        rows.append((param.cli_flag.lstrip("-"), rp.value, src))
    if not rows:
        return "(no parameters)"
    name_w = max(len(name) for name, _, _ in rows)
    val_w = max(len(str(v)) for _, v, _ in rows)
    lines = ["Resolved parameters:"]
    for name, val, src in rows:
        lines.append(f"  {name:<{name_w}}  {str(val):<{val_w}}  ({src})")
    return "\n".join(lines)
