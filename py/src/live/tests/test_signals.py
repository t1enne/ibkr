"""Tests for the live signals bridge: the book seed and the screen-row projection."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, replace
from typing import cast

import numpy as np
import pandas as pd
import pytest

from src.bt.engine.candle_store import CandleRows, CandleStore
from src.bt.screen import Action, ScreenRow
from src.bt.state import (
    ActionType,
    BacktestState,
    PortfolioState,
    Position,
    create_initial_backtest_state,
)
from src.live.signals import ScreenProjection, live_signals, project_signals
from src.live.tests.env import LivePaths, write_strategy_config
from src.live.types import LiveSignal
from src.utils import parse_timestamp

TS = cast(pd.Timestamp, pd.Timestamp("2025-06-10"))
OLD = cast(pd.Timestamp, pd.Timestamp("2025-04-01"))

BASE_IV = "1d"


def _state(closes: dict[str, float]) -> BacktestState:
    """A backtest state carrying one 1d close per symbol (the ref-price source)."""
    rows: CandleRows = {}
    for sym, close in closes.items():
        rows[(sym, BASE_IV)] = {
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


@dataclass(frozen=True)
class _RowSpec:
    """One scripted screen row: symbol, action, tag and its timestamps/size."""

    symbol: str
    action: Action
    tag: str
    ts: pd.Timestamp = TS
    sig_ts: pd.Timestamp | None = OLD
    qty: float = 731.0

    def row(self) -> ScreenRow:
        return ScreenRow(
            symbol=self.symbol,
            action=self.action,
            score=0.8,
            signals=("strategy reason",),
            ts=self.ts,
            sig_ts=self.sig_ts,
            price=26.0,
            qty=self.qty,
            tag=self.tag,
        )


def _pair_lot(spec: tuple[str, float, float, ActionType]) -> Position:
    """One held lot of the repair's sibling: ``(symbol, qty, entry, side)``."""
    symbol, qty, entry, side = spec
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


def _project(
    row: _RowSpec,
    book: PortfolioState | None,
    state: BacktestState | None = None,
) -> tuple[LiveSignal, ...]:
    """The projection of ONE scripted row, on a 5-day gate, at a fixed feed."""
    return project_signals(
        ScreenProjection(
            rows=(row.row(),),
            state=state or _state({"UUP": 29.73, "DBA": 26.50}),
            base_iv=BASE_IV,
            book=book,
            max_age_days=5,
        )
    )


@dataclass(frozen=True)
class _RepairCase:
    """One half-open repair: the held sibling, the row, and the sized signal."""

    held: tuple[str, float, float, ActionType]
    row: _RowSpec
    symbol: str
    action: Action
    price: float
    qty: float


@pytest.mark.parametrize(
    "case",
    [
        _RepairCase(
            held=("UUP", 738.6847, 29.73, ActionType.long),
            row=_RowSpec("DBA", "short", "repair:UUP"),
            symbol="DBA",
            action="short",
            price=26.50,
            qty=round(738.6847 * 29.73 / 26.50, 4),
        ),
        _RepairCase(
            held=("DBA", 838.5411, 25.74, ActionType.short),
            row=_RowSpec("UUP", "long", "repair:DBA"),
            symbol="UUP",
            action="long",
            price=29.73,
            qty=round(838.5411 * 26.50 / 29.73, 4),
        ),
    ],
    ids=["held-long-sibling", "held-short-sibling"],
)
def test_repair_row_sizes_off_the_live_book_not_the_setup_bar(
    case: _RepairCase,
) -> None:
    # The repair row's sig_ts is stale by months; it must still pass (decided
    # from the CURRENT book) and be sized off the held sibling's notional at the
    # live missing-leg price, NOT the stale setup-bar qty.
    book = _pair_book(_pair_lot(case.held))

    out = _project(case.row, book)

    assert len(out) == 1
    sig = out[0]
    assert sig.symbol == case.symbol
    assert sig.action == case.action
    assert sig.signal_ts == TS
    assert sig.bar_ts == TS
    assert sig.price == case.price
    assert sig.qty == case.qty
    assert sig.tag == case.row.tag


def test_repair_row_drops_when_the_book_or_a_price_is_missing() -> None:
    # Fail closed: no book, no held sibling in the book, or no price frame on
    # either leg -> no signal, never a blind repair order.
    row = _RowSpec("DBA", "short", "repair:UUP")
    assert _project(row, None) == ()

    other_book = _pair_book(_pair_lot(("SPY", 10.0, 500.0, ActionType.long)))
    assert _project(row, other_book) == ()

    held_book = _pair_book(_pair_lot(("UUP", 738.6847, 29.73, ActionType.long)))
    assert _project(row, held_book, _state({"UUP": 29.73})) == ()


def test_stale_non_repair_open_row_is_still_dropped_by_the_age_filter() -> None:
    row = _RowSpec("DBA", "short", "surface:UUP/DBA")
    assert _project(row, None) == ()


def test_live_signals_seeds_the_screen_from_the_book(live_env: LivePaths) -> None:
    base = int(pd.Timestamp("2025-06-10").value // 1_000_000)
    con = sqlite3.connect(live_env.data_db)
    rows = [
        ("AAPL", base - d * 86_400_000, 120 + d, 120 + d, 120 + d, 120 + d, 1.0)
        for d in range(40)
    ]
    con.executemany(
        "INSERT INTO candle (ticker, timestamp, open, high, low, close, volume)"
        " VALUES (?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    con.commit()
    con.close()
    path = write_strategy_config(
        live_env.root,
        strategy_type="hmm_regime_filter",
        benchmark_symbols=[],
        strategy_params={"size": 0.99, "use_regime": False},
    )
    book = _pair_book(_pair_lot(("AAPL", 10.0, 150.0, ActionType.long)))

    seeded = live_signals(path, book=book)
    assert [(s.symbol, s.action) for s in seeded] == [("AAPL", "close")]
    assert live_signals(path) == ()
