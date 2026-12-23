"""Critical-path pins for live options: merge precedence and its refusals."""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.config import LiveConfig, read_live_config
from src.live.options import (
    LiveOptionOverrides,
    LiveOptions,
    adapter_names,
    merge_live_options,
)
from src.live.tests.env import LivePaths

_DEFAULT = LiveOptions()
_CFG = LiveConfig(adapter="sim", allow_oth=True, max_age=9, dry_run=True, format="json")
_RESOLVED = LiveOptions(
    adapter="sim", allow_oth=True, max_age=9, dry_run=True, format="json"
)


@pytest.mark.parametrize(
    ("overrides", "cfg", "match"),
    [
        (LiveOptionOverrides(adapter="ibkrr"), LiveConfig(), "adapter must be one of"),
        (LiveOptionOverrides(), LiveConfig(adapter="smi"), "adapter must be one of"),
        (LiveOptionOverrides(fmt="xml"), LiveConfig(), "format must be one of"),
        (LiveOptionOverrides(), LiveConfig(format="xml"), "format must be one of"),
    ],
    ids=["flag-adapter", "file-adapter", "flag-format", "file-format"],
)
def test_unknown_names_raise(
    overrides: LiveOptionOverrides, cfg: LiveConfig, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        merge_live_options(overrides, cfg, _DEFAULT)


def test_vocabulary_and_config_reach_every_field() -> None:
    assert set(adapter_names()) == {"ibkr", "etoro", "sim"}
    assert merge_live_options(LiveOptionOverrides(), LiveConfig(), _DEFAULT) == _DEFAULT
    assert merge_live_options(LiveOptionOverrides(), _CFG, _DEFAULT) == _RESOLVED


def test_each_flag_overrides_its_own_key_only() -> None:
    flags = LiveOptionOverrides(
        adapter="ibkr", allow_oth=False, max_age=1, dry_run=False, fmt="text"
    )
    assert merge_live_options(flags, _CFG, _DEFAULT) == LiveOptions(
        adapter="ibkr", allow_oth=False, max_age=1, dry_run=False, format="text"
    )
    only_adapter = LiveOptionOverrides(adapter="ibkr")
    assert merge_live_options(only_adapter, _CFG, _DEFAULT) == replace(
        _RESOLVED, adapter="ibkr"
    )


@pytest.mark.parametrize(
    ("toml", "match"),
    [
        ("[live]\nmax_age = 0\n", "live.max_age must be a positive"),
        ('[live]\ndry_run = "yes"\n', "live.dry_run must be true/false"),
        ("[live]\nformat = 1\n", "live.format must be a string"),
    ],
    ids=["max-age-zero", "dry-run-str", "format-int"],
)
def test_reader_rejects_bad_types_and_values(
    live_env: LivePaths, toml: str, match: str
) -> None:
    live_env.write_config_toml(toml)
    with pytest.raises(ValueError, match=match):
        read_live_config()
