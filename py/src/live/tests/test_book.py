"""Regression pins for the pure scope-book ownership model (no I/O, no DB)."""

from __future__ import annotations

from dataclasses import replace
from typing import cast

import pandas as pd

from src.live.book import (
    AccountBook,
    AccountLot,
    BookSeed,
    LotResidual,
    ScopeOwnership,
    book_to_state,
    open_lots,
    ownership_of,
    residuals,
    scope_lots,
    unexplained,
)
from src.live.scope import AdapterName
from src.live.types import ExecutionRecord

TS = cast("pd.Timestamp", pd.Timestamp("2025-01-02T15:00:00Z"))

#: One canonical fill: sim scope, AAPL, 10 @ 100 BUY (cash_delta = -1000).
#: Tests derive variants with ``replace``; a leg that changes qty/side restates
#: its own ``cash_delta`` so the signed-cash invariant stays true.
_FILL = ExecutionRecord(
    scope="sim_x",
    execution_id="",
    conid=None,
    position_id="L1",
    symbol="AAPL",
    side="BUY",
    qty=10.0,
    price=100.0,
    commission=0.0,
    cash_delta=-1000.0,
    ts=TS,
)

#: One canonical account lot: long 10 AAPL at 100, marked at 101.
_LOT = AccountLot(
    key="L1",
    symbol="AAPL",
    side="long",
    qty=10.0,
    avg_cost=100.0,
    last_price=101.0,
    market_value=1010.0,
)


def test_ownership_of_spells_out_open_lot_ids_not_closed_round_trips() -> None:
    """The scope owns its fold's OPEN lots, with the id set spelled out literally."""
    executions = (
        replace(_FILL, execution_id="e1"),
        replace(_FILL, execution_id="e2", position_id="L2", qty=5.0, cash_delta=-500.0),
        replace(
            _FILL,
            execution_id="e3",
            position_id="L2",
            side="SELL",
            qty=5.0,
            cash_delta=500.0,
        ),
        replace(_FILL, execution_id="e4", position_id="L3", qty=2.0, cash_delta=-200.0),
    )
    owned = ownership_of("sim_x", executions)

    assert owned == ScopeOwnership(scope="sim_x", lot_ids=frozenset({"L1", "L3"}))


def test_ownership_of_is_empty_after_a_round_trip() -> None:
    """An opened-and-closed scope owns nothing, so no close can target it."""
    executions = (
        replace(_FILL, execution_id="e1"),
        replace(_FILL, execution_id="e2", side="SELL", cash_delta=1000.0),
    )

    assert ownership_of("sim_x", executions).lot_ids == frozenset()
    assert open_lots(executions) == ()


def _book(*lots: AccountLot, adapter: AdapterName = "etoro") -> AccountBook:
    """One account read holding *lots* (summary fields are irrelevant here)."""
    return AccountBook(
        adapter=adapter,
        account="A1",
        source="test",
        as_of=TS,
        lots=lots,
        cash=0.0,
        net_liquidation=None,
    )


def test_scope_lots_filters_the_shared_account_to_owned_keys() -> None:
    """The eToro scope book keeps only the owned pid, even on a shared symbol."""
    mine = replace(_LOT, key="P1")
    sibling = replace(_LOT, key="P2", qty=4.0)
    account = _book(mine, sibling)
    owned = ScopeOwnership(scope="etoro_a", lot_ids=frozenset({"P1"}))

    assert scope_lots(account, owned) == (mine,)


def test_residuals_names_each_account_vs_booked_disagreement() -> None:
    """Residuals: account-only is unbooked, fold-only missing, size mismatch."""
    account = _book(
        replace(_LOT, key="A"),
        replace(_LOT, key="B", symbol="MSFT", qty=5.0),
        replace(_LOT, key="C", symbol="TSLA", qty=4.0),
        replace(_LOT, key="E", symbol="NVDA", side="short", qty=5.0),
    )
    booked = {"A": 10.0, "B": 3.0, "D": -2.0, "E": -3.0}

    assert residuals(account, booked) == (
        LotResidual("qty_mismatch", "B", "MSFT", 5.0, 3.0),
        LotResidual("unbooked", "C", "TSLA", 4.0, 0.0),
        LotResidual("missing_account", "D", "", 0.0, -2.0),
        LotResidual("qty_mismatch", "E", "NVDA", -5.0, -3.0),
    )


def test_unexplained_subtracts_booked_and_in_cycle_delta() -> None:
    """The open-guard oracle reports account net minus booked minus this cycle."""
    account = _book(
        replace(_LOT, key="1"),
        replace(_LOT, key="2", symbol="MSFT", side="short", qty=4.0),
        replace(_LOT, key="3", symbol="TSLA", qty=2.0),
    )
    booked = {"AAPL": 8.0, "MSFT": -4.0}

    assert unexplained(account, booked) == {"AAPL": 2.0, "TSLA": 2.0}
    assert unexplained(account, booked, in_cycle_delta={"AAPL": 2.0}) == {"TSLA": 2.0}


def test_book_to_state_projects_entry_time_as_naive_utc() -> None:
    """A seeded lot's entry_time must match the replay clock's naive-UTC domain.

    The account read stamps ``as_of`` in aware UTC; stripping the tz without
    converting would keep the offset's wall time, so an offset seed pins both.
    """
    seed = BookSeed(
        cash=1000.0,
        initial_capital=10000.0,
        as_of=cast("pd.Timestamp", pd.Timestamp("2025-01-02T17:00:00+02:00")),
    )
    state = book_to_state((_LOT,), seed)
    (lot,) = state.positions["AAPL"]
    assert lot.entry_time == cast("pd.Timestamp", pd.Timestamp("2025-01-02 15:00:00"))
    assert lot.entry_time.tz is None
