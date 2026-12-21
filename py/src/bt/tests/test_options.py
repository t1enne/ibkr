"""Tests for the ``[bt]`` config leaf, its merge, and Backtest resolution.

Goal: pin the fill-timing precedence chain at every layer
(CLI flag > strategy JSON field > ``config.toml [bt]`` > code default). An
ignored layer silently rewrites every fill price in a run, which no metric
would flag — so each layer is proven to win over the one below it.
Methodology: hand-built configs for the merge, a temp ``config.toml`` (patched
``src.config.CONFIG_PATH``) for the reader and the Backtest resolution.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.bt.engine.backtest import Backtest
from src.bt.options import BtOptionOverrides, BtOptions, merge_bt_options
from src.bt.types import StrategyConfig
from src.config import BtConfig, read_bt_config

_DEFAULT = BtOptions()


def _cfg(fill_next_bar: bool | None = None) -> StrategyConfig:
    """A minimal valid config over the 1d window the engine needs."""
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


def _settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str | None
) -> None:
    """Point ``src.config.CONFIG_PATH`` at a temp file holding ``text``."""
    path = tmp_path / "config.toml"
    if text is not None:
        path.write_text(text)
    monkeypatch.setattr("src.config.CONFIG_PATH", path)


# --- the leaf reader ---------------------------------------------------------


def test_reader_treats_a_missing_file_and_table_as_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No file, and a file without ``[bt]``, both mean "override nothing"."""
    _settings(tmp_path, monkeypatch, None)
    assert read_bt_config() == BtConfig()
    _settings(tmp_path, monkeypatch, '[live]\nadapter = "sim"\n')
    assert read_bt_config() == BtConfig()


def test_reader_parses_the_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _settings(tmp_path, monkeypatch, "[bt]\nfill_next_bar = false\n")
    assert read_bt_config().fill_next_bar is False


def test_reader_rejects_a_non_bool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``"yes"``/``1`` is a typo, not a fill-timing choice — refuse it eagerly."""
    _settings(tmp_path, monkeypatch, '[bt]\nfill_next_bar = "yes"\n')
    with pytest.raises(ValueError, match="bt.fill_next_bar must be true/false"):
        read_bt_config()
    _settings(tmp_path, monkeypatch, "[bt]\nfill_next_bar = 1\n")
    with pytest.raises(ValueError, match="bt.fill_next_bar must be true/false"):
        read_bt_config()


# --- the merge ---------------------------------------------------------------


def test_default_wins_when_every_layer_is_unset() -> None:
    merged = merge_bt_options(BtOptionOverrides(), BtConfig(), _DEFAULT)
    assert merged == BtOptions(fill_next_bar=True)


def test_config_toml_beats_the_code_default() -> None:
    merged = merge_bt_options(
        BtOptionOverrides(), BtConfig(fill_next_bar=False), _DEFAULT
    )
    assert merged.fill_next_bar is False


@pytest.mark.parametrize("strategy_field", [True, False])
def test_strategy_field_beats_config_toml(strategy_field: bool) -> None:
    merged = merge_bt_options(
        BtOptionOverrides(strategy_field=strategy_field),
        BtConfig(fill_next_bar=not strategy_field),
        _DEFAULT,
    )
    assert merged.fill_next_bar is strategy_field


@pytest.mark.parametrize("flag", [True, False])
def test_flag_beats_every_layer(flag: bool) -> None:
    merged = merge_bt_options(
        BtOptionOverrides(fill_next_bar=flag, strategy_field=not flag),
        BtConfig(fill_next_bar=not flag),
        _DEFAULT,
    )
    assert merged.fill_next_bar is flag


# --- Backtest resolution (direct callers, no CLI flag) -----------------------


def test_backtest_resolves_from_config_toml_when_the_config_field_is_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _settings(tmp_path, monkeypatch, "[bt]\nfill_next_bar = false\n")
    assert Backtest(_cfg()).fill_next_bar is False
    assert Backtest(_cfg(fill_next_bar=True)).fill_next_bar is True


def test_backtest_falls_back_to_the_code_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _settings(tmp_path, monkeypatch, None)
    assert Backtest(_cfg()).fill_next_bar is True
