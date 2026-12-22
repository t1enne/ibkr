"""Research path ignores ``exec_bars``.

Goal: prove ``run_backtest_results`` (the ``bt run``/research engine entry)
keeps loading its feed from ``bars`` even when the config declares an
``exec_bars`` feed for the screen/live path.
"""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

import src.bt as bt_mod
from src.bt import data_feed
from src.bt.types import StrategyConfig
from src.data.types import CandleWindow


def _cfg() -> StrategyConfig:
    return StrategyConfig(
        name="t",
        strategy_type="trend",
        symbols=["AAPL"],
        initial_capital=100_000.0,
        warmup="10d",
        trading_start="2025-01-01",
        trading_end="2025-06-10",
        bars=["1d"],
        exec_bars=["30m", "1d"],
        strategy_params={},
    )


def test_research_run_loads_bars_not_exec_bars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []

    def _fake_load_candles(
        symbols: list[str], window: CandleWindow, *_args: object
    ) -> pd.DataFrame:
        seen.append(window.bar)
        return pd.DataFrame()

    monkeypatch.setattr(data_feed, "load_candles", _fake_load_candles)
    monkeypatch.setattr(bt_mod, "init_strat", lambda _t: object())
    monkeypatch.setattr(bt_mod, "run", lambda *_a: SimpleNamespace())

    bt_mod.run_backtest_results(_cfg())

    assert seen == ["1d"]
