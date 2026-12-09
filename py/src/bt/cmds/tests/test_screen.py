"""Text-rendering tests for ``bt screen``'s held-lot branch.

The held table lived inline in ``screen()`` behind ``click.echo``, so only a
live run exercised it. ``_render_text`` now returns the lines purely, letting a
fabricated ``ScreenRun`` prove the branch without a DB or engine.

These tests exercise ``_render_text`` (the extracted helper): before the change
there was no such helper and the held branch was unreachable from a unit test,
so each would fail at import/attribute lookup.
"""

from __future__ import annotations

from typing import cast

import pandas as pd

from src.bt.cmds.screen import TRADE_COLS, _render_text
from src.bt.screen.run_strategy import ScreenRow, ScreenRun
from src.bt.state import ActionType, BacktestState, Trade, TradeExitReason
from src.bt.types import StrategyConfig

TS: pd.Timestamp = cast(pd.Timestamp, pd.Timestamp("2025-01-02"))


def _row() -> ScreenRow:
    return ScreenRow(
        symbol="AAPL",
        action="long",
        score=1.0,
        signals=("mfi cross",),
        ts=TS,
        sig_ts=TS,
        price=100.0,
        qty=10.0,
    )


def _config() -> StrategyConfig:
    return StrategyConfig(
        name="t",
        strategy_type="trend",
        symbols=["AAPL"],
        initial_capital=100_000.0,
        commission=0.0,
        warmup="0d",
        trading_start="2025-01-01",
        trading_end="2025-06-10",
        bars=["1d"],
        strategy_params={},
    )


def _run(
    *,
    rows: tuple[ScreenRow, ...] = (),
    held: tuple[Trade, ...] = (),
) -> ScreenRun:
    return ScreenRun(
        rows=rows, state=cast(BacktestState, None), config=_config(), held=held
    )


def _held_lot(sym: str = "AAPL") -> Trade:
    return Trade(
        entry_time=TS,
        entry_price=100.0,
        exit_time=TS,
        exit_price=101.0,
        last_price=101.0,
        symbol=sym,
        position=ActionType.long,
        qty=1.0,
        stop_loss=0.0,
        take_profit=0.0,
        close_reason=TradeExitReason.end,
    )


def test_text_unchanged_when_no_lot_held():
    # `held` empty -> exactly today's intent table, no held header prepended.
    run = _run(rows=(_row(),))
    lines = _render_text(run, trades=False)
    assert "Held at end of window (engine flattened):" not in lines
    # Header + separator + one row, identical to the intent table formatter.
    assert len(lines) == 3
    assert lines[0].split()[:3] == ["symbol", "action", "score"]


def test_text_empty_rows_says_no_recent_signals():
    # Empty universe -> the bare notice, nothing else.
    assert _render_text(_run(), trades=False) == ["No recent signals."]


def test_text_renders_held_table_before_intent():
    # One held lot -> header, TRADE_COLS table, blank line, intent table.
    run = _run(rows=(_row(),), held=(_held_lot(),))
    lines = _render_text(run, trades=False)
    assert lines[0] == "Held at end of window (engine flattened):"
    assert lines[1].split() == TRADE_COLS  # the trade-column header
    assert lines[3].split()[0] == "AAPL"  # the held lot row (after header+rule)
    assert lines[4] == ""  # blank separator
    assert lines[5].split()[:3] == ["symbol", "action", "score"]  # intent header


def test_text_renders_held_table_when_trades_off():
    # `held` shows even when `--trades` is off: the flag is independent.
    run = _run(rows=(_row(),), held=(_held_lot(),))
    lines = _render_text(run, trades=False)
    assert "Held at end of window (engine flattened):" in lines
