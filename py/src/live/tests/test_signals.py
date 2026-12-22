"""Tests for the live signals bridge's book seed (the screen's initial state).

The screen runs a SHORT trailing window, so a strategy starts flat inside it and
a lot entered earlier is invisible — an exit conditioned on holding that lot
would never fire. ``book=`` seeds the run with the live book's lots so the
strategy's own exit rule sees them. This file pins that seed; the engine's
side of it (a seeded book lets a held lot exit, a flat one does not) is pinned
in ``src/bt/engine/tests/test_bt_engine.py``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import cast

import numpy as np
import pandas as pd
import pytest

from src.bt.engine.candle_store import CandleRows, CandleStore
from src.bt.screen import Action, ScreenRow, ScreenRun
from src.bt.state import (
    ActionType,
    BacktestState,
    PortfolioState,
    Position,
    create_initial_backtest_state,
)
from src.bt.types import StrategyConfig
from src.live import signals as signals_mod
from src.live.signals import _seed_state, live_signals
from src.utils import parse_timestamp

TS = cast(pd.Timestamp, pd.Timestamp("2025-06-10"))
OLD = cast(pd.Timestamp, pd.Timestamp("2025-04-01"))


def _cfg() -> StrategyConfig:
    return StrategyConfig(
        name="test",
        strategy_type="momentum_compression_breakout_dsl",
        symbols=["AAPL", "MSFT"],
        initial_capital=10000.0,
        commission=0.5,
        warmup="250d",
        trading_start="2019-12-31",
        trading_end="2026-08-08",
        bars=["1d"],
        strategy_params={},
    )


def _book() -> PortfolioState:
    """A live book holding one old AAPL lot with its own cash, as read live."""
    lot = Position(
        symbol="AAPL",
        qty=10.0,
        entry_price=100.0,
        entry_time=TS,
        stop_loss=None,
        take_profit=None,
        last_price=102.0,
        type=ActionType.long,
        position_id="265598",
    )
    return PortfolioState(
        cash=1234.0,
        positions={"AAPL": (lot,)},
        trades=(),
        equity_curve=(),
        initial_capital=5000.0,
    )


def test_seed_state_carries_the_books_lots_and_cash():
    # The strategy must read the BOOK's lots and the BOOK's cash — an engine
    # default here would re-size or re-open against a number nobody holds.
    book = _book()
    state = _seed_state(book, _cfg())

    assert state.portfolio is book  # never re-derived / re-seeded from scratch
    assert state.portfolio.cash == 1234.0
    assert [p.position_id for p in state.portfolio.positions["AAPL"]] == ["265598"]


# --- repair rows: fresh from the live book, sized off the held sibling ------


def _pair_cfg() -> StrategyConfig:
    return StrategyConfig(
        name="half-open",
        strategy_type="momo_breadth_div",
        symbols=["UUP", "DBA"],
        initial_capital=10000.0,
        commission=0.5,
        warmup="250d",
        trading_start="2019-12-31",
        trading_end="2026-08-08",
        bars=["1d"],
        strategy_params={},
    )


def _state(closes: dict[str, float]) -> BacktestState:
    """A backtest state carrying one 1d close per symbol (the ref-price source)."""
    rows: CandleRows = {}
    for sym, close in closes.items():
        rows[(sym, "1d")] = {
            "timestamp": np.array(
                [np.datetime64("2025-06-10 15:00")], dtype="datetime64[ms]"
            ),
            "open": np.array([close], dtype=np.float64),
            "high": np.array([close], dtype=np.float64),
            "low": np.array([close], dtype=np.float64),
            "close": np.array([close], dtype=np.float64),
            "volume": np.array([1000.0], dtype=np.float64),
            "_len": np.array([1], dtype=np.int64),
        }
    state = create_initial_backtest_state(
        symbols=["UUP", "DBA"],
        initial_capital=10000.0,
        start_timestamp=parse_timestamp("2019-12-31"),
    )
    return replace(state, candles=CandleStore(rows))


def _row(
    symbol: str,
    action: Action,
    tag: str,
    *,
    ts: pd.Timestamp = TS,
    sig_ts: pd.Timestamp | None = OLD,
    qty: float = 731.0,
) -> ScreenRow:
    return ScreenRow(
        symbol=symbol,
        action=action,
        score=0.8,
        signals=("strategy reason",),
        ts=ts,
        sig_ts=sig_ts,
        price=26.0,
        qty=qty,
        tag=tag,
    )


def _pair_lot(symbol: str, qty: float, entry: float, side: ActionType) -> Position:
    return Position(
        symbol=symbol,
        qty=qty,
        entry_price=entry,
        entry_time=OLD,
        stop_loss=None,
        take_profit=None,
        last_price=entry,
        type=side,
        position_id=f"{symbol}-1",
    )


def _pair_book(*positions: Position) -> PortfolioState:
    grouped: dict[str, tuple[Position, ...]] = {}
    for pos in positions:
        grouped[pos.symbol] = grouped.get(pos.symbol, ()) + (pos,)
    return PortfolioState(
        cash=78038.9,
        positions=grouped,
        trades=(),
        equity_curve=(),
        initial_capital=78038.9,
    )


def _patch(
    monkeypatch: pytest.MonkeyPatch,
    cfg: StrategyConfig,
    state: BacktestState,
    rows: tuple[ScreenRow, ...],
) -> None:
    """Drive ``live_signals`` from a scripted screen run (no strategy replay)."""
    monkeypatch.setattr(signals_mod, "load_strategy", lambda _path: cfg)
    monkeypatch.setattr(
        signals_mod,
        "run_screen_from_strategy",
        lambda _request: ScreenRun(rows=rows, state=state, config=cfg),
    )


def test_repair_row_with_held_long_sibling_sizes_off_the_live_book(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The repair row's sig_ts is stale by months; it must still pass (decided
    # from the CURRENT book) and be sized off the held UUP notional at the live
    # DBA price, NOT the stale setup-bar qty.
    cfg = _pair_cfg()
    book = _pair_book(_pair_lot("UUP", 738.6847, 29.73, ActionType.long))
    state = _state({"UUP": 29.73, "DBA": 26.50})
    _patch(monkeypatch, cfg, state, (_row("DBA", "short", "repair:UUP"),))

    out = live_signals("x.json", 5, book=book)

    assert len(out) == 1
    sig = out[0]
    assert sig.symbol == "DBA"
    assert sig.action == "short"
    assert sig.signal_ts == TS
    assert sig.bar_ts == TS
    assert sig.price == 26.50
    assert sig.qty == round(738.6847 * 29.73 / 26.50, 4)
    assert sig.tag == "repair:UUP"


def test_repair_row_with_held_short_sibling_sizes_off_the_live_book(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _pair_cfg()
    book = _pair_book(_pair_lot("DBA", 838.5411, 25.74, ActionType.short))
    state = _state({"UUP": 29.73, "DBA": 26.50})
    _patch(monkeypatch, cfg, state, (_row("UUP", "long", "repair:DBA"),))

    out = live_signals("x.json", 5, book=book)

    assert len(out) == 1
    sig = out[0]
    assert sig.symbol == "UUP"
    assert sig.action == "long"
    assert sig.signal_ts == TS
    assert sig.qty == round(838.5411 * 26.50 / 29.73, 4)
    assert sig.tag == "repair:DBA"


def test_repair_row_drops_when_the_book_or_a_price_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Fail closed: no book, no held sibling in the book, or no price frame on
    # either leg -> no signal, never a blind repair order.
    cfg = _pair_cfg()
    state = _state({"UUP": 29.73, "DBA": 26.50})
    row = _row("DBA", "short", "repair:UUP")
    _patch(monkeypatch, cfg, state, (row,))
    assert live_signals("x.json", 5, book=None) == ()

    other_book = _pair_book(_pair_lot("SPY", 10.0, 500.0, ActionType.long))
    assert live_signals("x.json", 5, book=other_book) == ()

    no_dba_state = _state({"UUP": 29.73})
    held_book = _pair_book(_pair_lot("UUP", 738.6847, 29.73, ActionType.long))
    _patch(monkeypatch, cfg, no_dba_state, (row,))
    assert live_signals("x.json", 5, book=held_book) == ()


def test_stale_non_repair_open_row_is_still_dropped_by_the_age_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _pair_cfg()
    state = _state({"UUP": 29.73, "DBA": 26.50})
    row = _row("DBA", "short", "surface:UUP/DBA")
    _patch(monkeypatch, cfg, state, (row,))

    assert live_signals("x.json", 5, book=None) == ()
