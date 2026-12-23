from __future__ import annotations

import importlib
import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import pytest

import src.config
from src.bt.engine.backtest import Backtest
from src.bt.options import BtOptionOverrides, BtOptions, merge_bt_options
from src.bt.types import StrategyConfig

_DEFAULT = BtOptions()


def _cfg(fill_next_bar: bool | None = None) -> StrategyConfig:
    return StrategyConfig(
        name="test",
        strategy_type="momentum_compression_breakout_dsl",
        symbols=["AAPL"],
        initial_capital=10000.0,
        commission=0.5,
        warmup="0d",
        trading_start="2025-01-01",
        trading_end="2025-12-31",
        bars=["1d"],
        strategy_params={},
        fill_next_bar=fill_next_bar,
    )


@contextmanager
def _config_toml(tmp_path: Path, text: str | None) -> Generator[None]:
    path = tmp_path / "config.toml"
    if text is None:
        path.unlink(missing_ok=True)
    else:
        path.write_text(text)
    saved = os.environ.get("IBKR_CONFIG_PATH")
    os.environ["IBKR_CONFIG_PATH"] = str(path)
    importlib.reload(src.config)
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop("IBKR_CONFIG_PATH", None)
        else:
            os.environ["IBKR_CONFIG_PATH"] = saved
        importlib.reload(src.config)


# --- the leaf reader ---------------------------------------------------------


def test_reader_treats_a_missing_file_and_table_as_unset(tmp_path: Path) -> None:
    with _config_toml(tmp_path, None):
        assert src.config.read_bt_config() == src.config.BtConfig()
    with _config_toml(tmp_path, '[live]\nadapter = "sim"\n'):
        assert src.config.read_bt_config() == src.config.BtConfig()


def test_reader_parses_the_flag(tmp_path: Path) -> None:
    with _config_toml(tmp_path, "[bt]\nfill_next_bar = false\n"):
        assert src.config.read_bt_config().fill_next_bar is False


@pytest.mark.parametrize("value", ['"yes"', "1"])
def test_reader_rejects_a_non_bool(tmp_path: Path, value: str) -> None:
    with (
        _config_toml(tmp_path, f"[bt]\nfill_next_bar = {value}\n"),
        pytest.raises(ValueError, match="bt.fill_next_bar must be true/false"),
    ):
        src.config.read_bt_config()


# --- the merge ---------------------------------------------------------------


def test_default_wins_when_every_layer_is_unset() -> None:
    merged = merge_bt_options(BtOptionOverrides(), src.config.BtConfig(), _DEFAULT)
    assert merged == BtOptions(fill_next_bar=True)


def test_config_toml_beats_the_code_default() -> None:
    merged = merge_bt_options(
        BtOptionOverrides(), src.config.BtConfig(fill_next_bar=False), _DEFAULT
    )
    assert merged.fill_next_bar is False


@pytest.mark.parametrize("strategy_field", [True, False])
def test_strategy_field_beats_config_toml(strategy_field: bool) -> None:
    merged = merge_bt_options(
        BtOptionOverrides(strategy_field=strategy_field),
        src.config.BtConfig(fill_next_bar=not strategy_field),
        _DEFAULT,
    )
    assert merged.fill_next_bar is strategy_field


@pytest.mark.parametrize("flag", [True, False])
def test_flag_beats_every_layer(flag: bool) -> None:
    merged = merge_bt_options(
        BtOptionOverrides(fill_next_bar=flag, strategy_field=not flag),
        src.config.BtConfig(fill_next_bar=not flag),
        _DEFAULT,
    )
    assert merged.fill_next_bar is flag


# --- Backtest resolution (direct callers, no CLI flag) -----------------------


def test_backtest_resolves_from_config_toml_or_falls_back(tmp_path: Path) -> None:
    with _config_toml(tmp_path, "[bt]\nfill_next_bar = false\n"):
        assert Backtest(_cfg()).fill_next_bar is False
        assert Backtest(_cfg(fill_next_bar=True)).fill_next_bar is True
    with _config_toml(tmp_path, None):
        assert Backtest(_cfg()).fill_next_bar is True
