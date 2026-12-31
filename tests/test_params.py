"""Registry integrity and basic consistency checks."""
from __future__ import annotations

from tomopy_recon.params import PARAMS, PARAMS_BY_ATTR, PARAMS_BY_CLI, params_for, validate_registry


def test_registry_validates_at_import():
    # validate_registry runs at import; calling again should also be a no-op.
    validate_registry()


def test_no_duplicate_attrs_or_flags():
    assert len(PARAMS_BY_ATTR) == len(PARAMS)
    assert len(PARAMS_BY_CLI) == len(PARAMS)


def test_every_param_has_required_fields():
    for p in PARAMS:
        assert p.attr, "attr must be non-empty"
        assert p.cli_flag.startswith("--"), p.cli_flag
        assert p.help, f"param {p.attr} needs a help string"
        assert p.commands, f"param {p.attr} must belong to at least one subcommand"


def test_subcommand_filtering_works():
    recon_attrs = {p.attr for p in params_for("recon")}
    assert "file_name" in recon_attrs
    assert "rotation_axis" in recon_attrs
    assert "algorithm" in recon_attrs


def test_file_name_is_required():
    assert PARAMS_BY_ATTR["file_name"].required
