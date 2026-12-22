"""IBKR portfolio source: per-scope book -> PortfolioState (account is display-only)."""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import cast

import httpx
import pandas as pd
import pytest
import respx

from src.data.ibkr.client import IbkrClient, IbkrClientConfig
from src.exec.refs import scope_tag
from src.exec.types import OrderSide
from src.live.adapters.ibkr.mapping import series_symbols
from src.live.adapters.ibkr.portfolio_source import (
    IbkrPortfolioSource,
    SnapshotInputs,
    build_snapshot,
)
from src.live.adapters.ibkr.trades import BookRow, Execution, StrategyBook, reconcile
from src.live.book import AccountBook, AccountLot
from src.live.divergence import book_from_executions, guard_divergence
from src.live.ledger import SqliteLedger
from src.live.result import Ok
from src.live.tests.ledgers import live_ledger
from src.live.types import PortfolioSnapshot

BASE = "https://localhost:5000/v1/api/"
SCOPE = "momentum"
AS_OF = cast("pd.Timestamp", pd.Timestamp("2024-01-03T00:00:00Z"))


def _row() -> BookRow:
    ex = Execution(
        execution_id="e1",
        order_id="o1",
        order_ref=f"{scope_tag(SCOPE)}-1a2b3c4d",  # 2-part live ref
        conid=1,
        symbol="AAPL",
        side=OrderSide.BUY,
        qty=10,
        price=100.0,
        commission=1.0,
        ts=cast("pd.Timestamp", pd.Timestamp("2024-01-02T09:30:00Z")),
    )
    book, _ = reconcile(SCOPE, (ex,), StrategyBook())
    (row,) = book.rows
    return row


def _account(*lots: AccountLot) -> AccountBook:
    """The account read the snapshot builder consumes (display-only summary fields)."""
    return AccountBook(
        adapter="ibkr",
        account="DU1",
        source=BASE,
        as_of=AS_OF,
        lots=lots,
        cash=0.0,
        net_liquidation=0.0,
    )


def _lot(conid: int, symbol: str, qty: float) -> AccountLot:
    """One account lot at *qty* (signed) with a mark, as the read returns it."""
    return AccountLot(
        key=str(conid),
        symbol=symbol,
        side="long" if qty > 0 else "short",
        qty=abs(qty),
        avg_cost=100.0,
        last_price=100.0,
        market_value=qty * 100.0,
    )


def test_build_snapshot_warns_only_for_our_own_conid_net_mismatch() -> None:
    """The account's net is the read-only truth for a conid WE hold.

    A disagreement is a WARNING (not a divergence, so it never fails a cycle); an
    agreeing net — or a foreign conid another scope/a human holds — stays silent.
    (Item 8: the fold-vs-own-rows oracle cannot see this, only /positions can.)
    """
    row = _row()  # AAPL conid 1, long 10 -> ours +10
    foreign = _lot(99, "GOOG", 20.0)

    mismatch = build_snapshot(
        SnapshotInputs(
            rows=(row,),
            cash=10000.0,
            initial_capital=50000.0,
            account=_account(_lot(1, "AAPL", 4.0), foreign),
            warnings=(),
            as_of=AS_OF,
        )
    )
    assert len(mismatch.warnings) == 1  # our conid 1 disagrees (ours +10, acct +4)

    agree = build_snapshot(
        SnapshotInputs(
            rows=(row,),
            cash=10000.0,
            initial_capital=50000.0,
            account=_account(_lot(1, "AAPL", 10.0), foreign),
            warnings=(),
            as_of=AS_OF,
        )
    )
    assert agree.warnings == ()  # our net agrees; GOOG is not ours to alarm on


def test_build_snapshot_projects_entry_time_as_naive_utc() -> None:
    """The engine compares entry_time to its naive-UTC clock, so the projected
    lot must be naive UTC: the row's opened_at converted, the as_of fallback too.
    """
    opened = build_snapshot(
        SnapshotInputs(
            rows=(_row(),),
            cash=10000.0,
            initial_capital=50000.0,
            account=_account(),
            warnings=(),
            as_of=AS_OF,
        )
    )
    (lot,) = opened.snapshot.portfolio.positions["AAPL"]
    assert lot.entry_time == cast("pd.Timestamp", pd.Timestamp("2024-01-02 09:30:00"))
    assert lot.entry_time.tz is None

    fallback = build_snapshot(
        SnapshotInputs(
            rows=(replace(_row(), opened_at=None),),
            cash=10000.0,
            initial_capital=50000.0,
            account=_account(),
            warnings=(),
            as_of=AS_OF,
        )
    )
    (seed_lot,) = fallback.snapshot.portfolio.positions["AAPL"]
    assert seed_lot.entry_time == cast(
        "pd.Timestamp", pd.Timestamp("2024-01-03 00:00:00")
    )
    assert seed_lot.entry_time.tz is None


@respx.mock
@pytest.mark.asyncio
async def test_fetch_dry_run_writes_nothing(tmp_path: Path) -> None:
    _mock_reads(
        positions=[],
        trades=[
            {
                "execution_id": "e1",
                "order_id": "o1",
                "order_ref": f"{scope_tag(SCOPE)}-1a2b3c4d",  # 2-part live ref
                "conid": 1,
                "symbol": "AAPL",
                "side": "B",
                "size": 10,
                "price": 100.0,
                "commission": 1.0,
                "trade_time_r": 1704191400000,
            }
        ],
        summary={"netliquidation": {"amount": 0.0}, "totalcashvalue": {"amount": 0.0}},
    )
    ledger = SqliteLedger(tmp_path / "l.sqlite")
    source = IbkrPortfolioSource(
        IbkrClient(IbkrClientConfig(base_url=BASE, account="DU1")),
        scope=SCOPE,
        ledger=ledger,
        initial_capital=51000.0,
        dry_run=True,
        now=AS_OF,
    )
    await source.fetch()
    assert ledger.load_book(SCOPE).rows == ()
    with sqlite3.connect(tmp_path / "l.sqlite") as con:
        names = {
            r[0]
            for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    assert names == set()  # no DDL written on a dry run


def _mock_reads(
    *, positions: list[object], trades: list[object], summary: dict[str, object]
) -> None:
    respx.get(f"{BASE}portfolio/DU1/summary").mock(
        return_value=httpx.Response(200, json=summary)
    )
    respx.post(f"{BASE}portfolio/DU1/positions/invalidate").mock(
        return_value=httpx.Response(200, json={})
    )
    respx.get(f"{BASE}portfolio/DU1/positions/0").mock(
        return_value=httpx.Response(200, json=positions)
    )
    respx.get(f"{BASE}iserver/account/trades").mock(
        return_value=httpx.Response(200, json=trades)
    )


pytestmark = pytest.mark.db


@respx.mock
@pytest.mark.asyncio
async def test_a_foreign_book_is_keyed_by_series_key_and_never_diverges(
    tmp_path: Path,
) -> None:
    """The gateway names the lot ``ENI``; the scope must book it as ``ENI.MI``.

    Without the translation the strategy (whose symbols are series keys) would
    never see its own lot, and the divergence oracle — which compares the stored
    fills against this same book — would report BOTH sides missing. One read must
    therefore translate once, before the fold and before the persist, so the
    lot is one key everywhere.
    """
    _mock_reads(
        positions=[
            {
                "acctId": "DU1",
                "conid": 200,
                "contractDesc": "ENI",
                "position": 10,
                "avgCost": 15.0,
                "mktPrice": 15.5,
                "currency": "EUR",
            }
        ],
        trades=[
            {
                "execution_id": "e1",
                "order_id": "o1",
                "order_ref": f"{scope_tag(SCOPE)}-1a2b3c4d",
                "conid": 200,
                "symbol": "ENI",
                "side": "B",
                "size": 10,
                "price": 15.0,
                "commission": 1.0,
                "trade_time_r": 1704191400000,
            }
        ],
        summary={"netliquidation": {"amount": 0.0}, "totalcashvalue": {"amount": 0.0}},
    )
    ledger = live_ledger(tmp_path / "l.sqlite")
    source = IbkrPortfolioSource(
        IbkrClient(IbkrClientConfig(base_url=BASE, account="DU1")),
        scope=SCOPE,
        ledger=ledger,
        initial_capital=51000.0,
        now=AS_OF,
        symbols=series_symbols(["ENI.MI"]),
    )

    fetched = await source.fetch()

    assert isinstance(fetched, Ok)
    snapshot = cast("PortfolioSnapshot", fetched.value)
    assert list(snapshot.portfolio.positions) == ["ENI.MI"]
    assert snapshot.portfolio.positions["ENI.MI"][0].last_price == 15.5
    # The persisted fills carry the KEY too, so the oracle sees one lot, not two.
    ours = book_from_executions(ledger.executions_of(SCOPE))
    assert guard_divergence(ours, snapshot.portfolio) == ()
