"""Behaviour tests for the pure divergence oracle (no I/O, no mocks, no DB).

Each test drives a REAL book pair through ``guard_divergence``/``book_from_executions``
and asserts what the operator would see: a clean cycle, or the lot that disagrees.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import cast

import pandas as pd
import pytest

from src.bt.state import ActionType, PortfolioState, Position
from src.live.divergence import (
    Divergence,
    book_from_executions,
    book_rows_from_executions,
    guard_divergence,
)
from src.live.ledger_base import LedgerReadError
from src.live.types import ExecutionRecord

TS = cast(pd.Timestamp, pd.Timestamp("2025-01-02T15:00:00Z"))

#: One canonical lot: long 10 AAPL @100, lot id 265598 (an IBKR conid).
_LOT = Position(
    symbol="AAPL",
    qty=10.0,
    entry_price=100.0,
    entry_time=TS,
    stop_loss=None,
    take_profit=None,
    last_price=100.0,
    type=ActionType.long,
    position_id="265598",
)


@dataclass(frozen=True)
class _FillSpec:
    """One fill the IBKR execution fold is driven with: side, size, price, id.

    ``conid`` and ``cash_delta`` are DERIVED from these fields by :func:`_fill`,
    so a case cannot state a fill whose signed cash contradicts its own leg.
    """

    side: str
    qty: float
    price: float
    execution_id: str
    ts: pd.Timestamp | None = TS
    position_id: str = "265598"


def _book(*lots: Position) -> PortfolioState:
    grouped: dict[str, list[Position]] = {}
    for lot in lots:
        grouped.setdefault(lot.symbol, []).append(lot)
    return PortfolioState(
        cash=0.0,
        positions={sym: tuple(items) for sym, items in grouped.items()},
        trades=(),
        equity_curve=(),
        initial_capital=0.0,
    )


def _fill(spec: _FillSpec) -> ExecutionRecord:
    return ExecutionRecord(
        scope="ibkr_momentum_1a2b3c4d",
        execution_id=spec.execution_id,
        conid=int(spec.position_id) if spec.position_id.isdigit() else None,
        position_id=spec.position_id,
        symbol="AAPL",
        side=spec.side,
        qty=spec.qty,
        price=spec.price,
        commission=0.0,
        cash_delta=-(spec.qty * spec.price)
        if spec.side == "BUY"
        else spec.qty * spec.price,
        ts=spec.ts,
    )


def test_identical_books_have_no_divergence() -> None:
    ours = _book(
        _LOT, replace(_LOT, symbol="MSFT", position_id="7", type=ActionType.short)
    )
    account = _book(
        _LOT, replace(_LOT, symbol="MSFT", position_id="7", type=ActionType.short)
    )
    assert guard_divergence(ours, account) == ()


def test_empty_books_have_no_divergence() -> None:
    assert guard_divergence(_book(), _book()) == ()


def test_account_qty_edit_is_one_divergence() -> None:
    ours = _book(_LOT)
    account = _book(replace(_LOT, qty=7.0))
    assert guard_divergence(ours, account) == (
        Divergence(
            symbol="AAPL",
            position_id="265598",
            ours_qty=10.0,
            account_qty=7.0,
            kind="qty_mismatch",
        ),
    )


def test_lot_only_the_account_holds_diverges() -> None:
    ours = _book()
    account = _book(replace(_LOT, position_id="999", qty=5.0))
    (divergence,) = guard_divergence(ours, account)
    assert divergence.kind == "missing_ours"
    assert divergence.position_id == "999"
    assert (divergence.ours_qty, divergence.account_qty) == (0.0, 5.0)


def test_lot_only_we_hold_diverges() -> None:
    ours = _book(replace(_LOT, qty=4.0))
    account = _book()
    (divergence,) = guard_divergence(ours, account)
    assert divergence.kind == "missing_account"
    assert divergence.position_id == "265598"
    assert (divergence.ours_qty, divergence.account_qty) == (4.0, 0.0)


def test_book_from_executions_folds_open_and_close_to_nothing() -> None:
    book = book_from_executions(
        (
            _fill(_FillSpec(side="BUY", qty=10.0, price=100.0, execution_id="e1")),
            _fill(
                _FillSpec(
                    side="SELL",
                    qty=10.0,
                    price=105.0,
                    execution_id="e2",
                    ts=cast("pd.Timestamp", TS + pd.Timedelta(hours=1)),
                )
            ),
        )
    )
    assert book.positions == {}


def test_book_from_executions_of_nothing_is_empty() -> None:
    assert book_from_executions(()) == _book()


# --- book_rows_from_executions: the IBKR executions fold --------------------


def test_book_rows_folds_a_round_trip_to_one_closed_row() -> None:
    """A lot's open+close leaves ONE row: qty 0, closed at the closing fill."""
    rows = book_rows_from_executions(
        (
            _fill(_FillSpec(side="BUY", qty=10.0, price=100.0, execution_id="e1")),
            _fill(
                _FillSpec(
                    side="SELL",
                    qty=10.0,
                    price=105.0,
                    execution_id="e2",
                    ts=cast("pd.Timestamp", TS + pd.Timedelta(hours=1)),
                )
            ),
        )
    )
    (row,) = rows
    assert row.conid == 265598
    assert row.qty == 0.0
    assert row.closed_at == cast("pd.Timestamp", TS + pd.Timedelta(hours=1))


def test_book_rows_vwaps_the_opening_interval() -> None:
    """Two extending BUYs blend the entry price; the reduce leaves it alone."""
    rows = book_rows_from_executions(
        (
            _fill(_FillSpec(side="BUY", qty=10.0, price=100.0, execution_id="e1")),
            _fill(_FillSpec(side="BUY", qty=10.0, price=110.0, execution_id="e2")),
            _fill(_FillSpec(side="SELL", qty=5.0, price=120.0, execution_id="e3")),
        )
    )
    (row,) = rows
    assert row.qty == 15.0
    assert row.entry_price == 105.0  # (10*100 + 10*110) / 20
    assert row.closed_at is None


def test_book_rows_refuses_a_non_conid_lot_id() -> None:
    """A sim lot id cannot be read as an IBKR conid: loud, never silently dropped."""
    with pytest.raises(LedgerReadError):
        book_rows_from_executions(
            (_fill(_FillSpec("BUY", 10.0, 100.0, "e1", position_id="AAPL_1")),)
        )


def test_book_from_executions_entry_time_is_naive_utc() -> None:
    """The fill fold feeds the engine's naive-UTC clock, so entry_time must be
    naive UTC: an offset instant converts, and a timeless fill lands naive epoch
    (not aware epoch, which would raise on ``ctx.timestamp < entry_time``)."""
    offset = cast("pd.Timestamp", pd.Timestamp("2025-01-02T17:00:00+02:00"))
    stamped = book_from_executions(
        (_fill(_FillSpec("BUY", 10.0, 100.0, "e1", ts=offset)),)
    )
    (lot,) = stamped.positions["AAPL"]
    assert lot.entry_time == cast("pd.Timestamp", pd.Timestamp("2025-01-02 15:00:00"))
    assert lot.entry_time.tz is None

    untimed = book_from_executions(
        (_fill(_FillSpec("BUY", 10.0, 100.0, "e2", ts=None)),)
    )
    (epoch_lot,) = untimed.positions["AAPL"]
    assert epoch_lot.entry_time == cast("pd.Timestamp", pd.Timestamp(0))
    assert epoch_lot.entry_time.tz is None
