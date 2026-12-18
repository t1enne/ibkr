"""`bt screen` renders signals and held lots newest-entry-first, not by score.

Goal: prove the text tables preserve the driver's ordering contract — signals by
signal bar timestamp descending, held lots by ``entry_time`` descending, and the
``--trades`` block in engine fill order — while the JSON payload keeps ``held``
before ``signals``.
Methodology: pure render calls over hand-built collector/trade fixtures, no DB
or live engine run.
"""

from __future__ import annotations

from typing import cast

import pandas as pd

from src.bt.cmds.screen import _render_text, _render_text_many
from src.bt.screen.run_strategy import (
    Posture,
    ScreenRow,
    ScreenRun,
    SignalCollector,
    _held_trades,
    _project,
    render_screen_json,
)
from src.bt.state import (
    ActionType,
    BacktestState,
    Trade,
    TradeExitReason,
    TradeSignal,
)
from src.bt.types import StrategyConfig

TS_OLD: pd.Timestamp = cast(pd.Timestamp, pd.Timestamp("2025-06-05"))
TS_MID: pd.Timestamp = cast(pd.Timestamp, pd.Timestamp("2025-06-09"))
TS_NEW: pd.Timestamp = cast(pd.Timestamp, pd.Timestamp("2025-06-12"))


def _sig(sym: str, ts: pd.Timestamp) -> TradeSignal:
    return TradeSignal(
        action=ActionType.long,
        symbol=sym,
        timestamp=ts,
        price=100.0,
        qty=0.0,
        reason=f"long {sym}",
    )


def _trade(sym: str, entry_time: pd.Timestamp) -> Trade:
    return Trade(
        entry_time=entry_time,
        entry_price=100.0,
        exit_time=entry_time,
        exit_price=101.0,
        last_price=101.0,
        symbol=sym,
        position=ActionType.long,
        qty=1.0,
        stop_loss=0.0,
        take_profit=0.0,
        close_reason=TradeExitReason.end,
    )


def _config() -> StrategyConfig:
    return StrategyConfig(
        name="t",
        strategy_type="trend",
        symbols=["SIG_OLD", "SIG_NEW"],
        initial_capital=100_000.0,
        commission=0.0,
        warmup="0d",
        trading_start="2025-01-01",
        trading_end="2025-06-12",
        bars=["1d"],
        strategy_params={},
    )


def _run() -> ScreenRun:
    # SIG_OLD is fresh on its own older bar (score 1.0); SIG_NEW is a retained
    # setup on a newer bar (score 0.8). Recency must still put SIG_NEW first.
    collector = SignalCollector(("SIG_OLD", "SIG_NEW"))
    collector.on_signal(_sig("SIG_OLD", TS_OLD))
    collector.on_signal(_sig("SIG_NEW", TS_MID))
    rows: tuple[ScreenRow, ...] = _project(
        collector,
        ("SIG_OLD", "SIG_NEW"),
        Posture(),
        {"SIG_OLD": TS_OLD, "SIG_NEW": TS_NEW},
    )
    trades = (
        _trade("TRD_OLD", TS_OLD),
        _trade("TRD_NEW", TS_NEW),
    )
    return ScreenRun(
        rows=rows,
        state=cast(BacktestState, None),
        config=_config(),
        trades=trades,
        held=_held_trades((_trade("HOLD_OLD", TS_OLD), _trade("HOLD_NEW", TS_NEW))),
    )


def _line_index(lines: list[str], prefix: str) -> int:
    matches = [i for i, line in enumerate(lines) if line.startswith(prefix)]
    assert len(matches) == 1, f"expected one {prefix!r} row, got {matches}"
    return matches[0]


def test_text_tables_order_by_entry_recency_not_score() -> None:
    lines = _render_text(_run(), trades=True)
    # Signals: SIG_NEW (newer signal bar) before SIG_OLD (higher score).
    assert _line_index(lines, "SIG_NEW") < _line_index(lines, "SIG_OLD")
    # Held lots: newest entry_time first.
    assert _line_index(lines, "HOLD_NEW") < _line_index(lines, "HOLD_OLD")
    # Trades are NOT reordered: engine fill order is preserved.
    assert _line_index(lines, "TRD_OLD") < _line_index(lines, "TRD_NEW")


def test_json_keeps_held_before_signals_and_recency_order() -> None:
    payload = render_screen_json(_run(), strategy="t.json")
    keys = list(payload.keys())
    assert keys.index("held") < keys.index("signals")
    assert [t["symbol"] for t in payload["held"]] == ["HOLD_NEW", "HOLD_OLD"]
    assert [s["symbol"] for s in payload["signals"]] == ["SIG_NEW", "SIG_OLD"]


def test_multi_file_text_names_each_strategy_and_separates_blocks() -> None:
    runs = [("a.json", _run()), ("b.json", _run())]
    lines = _render_text_many(runs, trades=False)
    # Each file gets its own header naming the path, in argument order.
    headers = [i for i, line in enumerate(lines) if line.startswith("strategy: ")]
    assert [lines[i] for i in headers] == ["strategy: a.json", "strategy: b.json"]
    # First header opens the output; exactly one blank line separates the blocks.
    assert headers[0] == 0
    assert lines[headers[1] - 1] == ""
    assert lines[headers[1] - 2] != ""
    # Second block's rows follow its header.
    assert _line_index(lines[headers[1] :], "SIG_NEW") > 0
