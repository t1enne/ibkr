from dataclasses import dataclass

import pandas as pd
import pytest

from src.bt.engine.backtest import (
    Backtest,
    BacktestInputs,
    _assert_evaluation_clock_covers_window,
    run,
)
from src.bt.strategies.dsl import StrategyContext, strategy
from src.bt.types import StrategyConfig


@dataclass
class _FixtureMod:
    on_candle: object


@strategy()
def _noop_on_candle(ctx: StrategyContext):
    return


def _cfg(symbols: list[str], trading_start: str = "2025-01-03") -> StrategyConfig:
    return StrategyConfig(
        name="clock",
        strategy_type="momentum_compression_breakout_dsl",  # registered
        symbols=symbols,
        initial_capital=10000.0,
        commission=0.5,
        warmup="0d",
        trading_start=trading_start,
        trading_end="2025-12-31",
        bars=["1d"],
        strategy_params={},
    )


def _frame(symbol_starts: dict[str, str], n: int = 8) -> pd.DataFrame:
    idx = pd.date_range("2025-01-01", periods=n, freq="D")
    data: dict = {}
    for sym, start in symbol_starts.items():
        live = idx >= pd.Timestamp(start)
        for field, value in (
            ("open", 100.0),
            ("high", 105.0),
            ("low", 95.0),
            ("close", 102.0),
            ("volume", 1000.0),
        ):
            col = [value if live[i] else float("nan") for i in range(n)]
            data[(sym, field)] = col
    df = pd.DataFrame(data, index=idx)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


def test_full_parity_tail_passes():
    frame = _frame({"AAPL": "2025-01-01", "MSFT": "2025-01-01", "PATH": "2025-01-01"})
    _assert_evaluation_clock_covers_window(frame, _cfg(["AAPL", "MSFT", "PATH"]))


def test_multiday_stagger_does_not_trip():
    frame = _frame({"AAPL": "2025-01-01", "MSFT": "2025-01-02", "PATH": "2025-01-03"})
    _assert_evaluation_clock_covers_window(frame, _cfg(["AAPL", "MSFT", "PATH"]))


def test_late_tail_raises():
    frame = _frame({"AAPL": "2025-01-01", "MSFT": "2025-01-01", "PATH": "2025-01-05"})
    cfg = _cfg(["AAPL", "MSFT", "PATH"], trading_start="2025-01-03")
    with pytest.raises(AssertionError) as exc:
        _assert_evaluation_clock_covers_window(frame, cfg)
    msg = str(exc.value)
    assert "PATH" in msg  # names the offending tail symbol
    assert "2025-01-05" in msg  # its first-bar date
    assert "trading_start" in msg
    assert "reorder config.symbols" in msg  # the remedy
    assert "AAPL" in msg  # comparable symbols


def test_tail_all_nan_column_raises():
    frame = _frame({"AAPL": "2025-01-01", "MSFT": "2025-01-01"})
    # Add a PATH column that exists but has no bars (all-NaN), like load_candles
    # would emit for a symbol with no rows in range.
    for field in ("open", "high", "low", "close", "volume"):
        frame[("PATH", field)] = float("nan")
    frame.columns = pd.MultiIndex.from_tuples(frame.columns)
    with pytest.raises(AssertionError, match="no candles in the loaded feed"):
        _assert_evaluation_clock_covers_window(frame, _cfg(["AAPL", "MSFT", "PATH"]))


def test_tail_column_absent_is_out_of_scope():
    frame = _frame({"AAPL": "2025-01-01", "MSFT": "2025-01-01"})
    _assert_evaluation_clock_covers_window(frame, _cfg(["AAPL", "MSFT", "PATH"]))


def test_single_symbol_config_passes():
    frame = _frame({"PATH": "2025-01-05"})
    _assert_evaluation_clock_covers_window(frame, _cfg(["PATH"]))


def test_empty_symbols_passes():
    _assert_evaluation_clock_covers_window(pd.DataFrame(), _cfg([]))


def test_run_end_to_end_raises_on_late_tail():
    frame = _frame({"AAPL": "2025-01-01", "MSFT": "2025-01-01", "PATH": "2025-01-05"})
    bt = Backtest(_cfg(["AAPL", "MSFT", "PATH"], trading_start="2025-01-03"))
    with pytest.raises(AssertionError, match="evaluation clock"):
        run(bt, frame, BacktestInputs(strategy_mod=_FixtureMod(_noop_on_candle)))


def test_run_end_to_end_full_history_tail_runs():
    frame = _frame({"AAPL": "2025-01-01", "MSFT": "2025-01-01", "PATH": "2025-01-01"})
    bt = Backtest(_cfg(["AAPL", "MSFT", "PATH"], trading_start="2025-01-03"))
    results = run(bt, frame, BacktestInputs(strategy_mod=_FixtureMod(_noop_on_candle)))
    assert results is not None
