# IBKR portfolio source: per-scope book -> PortfolioState (account is display-only).

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import cast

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
from src.live.adapters.ibkr.tests.conftest import (
    BASE,
    SCOPE,
    mock_portfolio_reads,
    response,
)
from src.live.adapters.ibkr.trades import BookRow, Execution, StrategyBook, reconcile
from src.live.book import AccountBook, AccountLot
from src.live.divergence import book_from_executions, guard_divergence
from src.live.ledger import SqliteLedger
from src.live.result import Ok
from src.live.tests.env import tables_of
from src.live.tests.ledgers import live_ledger
from src.live.types import PortfolioSnapshot

AS_OF = cast("pd.Timestamp", pd.Timestamp("2024-01-03T00:00:00Z"))
pytestmark = pytest.mark.db


def _row() -> BookRow:
    ex = Execution(
        execution_id="e1",
        order_id="o1",
        order_ref=f"{scope_tag(SCOPE)}-1a2b3c4d",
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
    """The account net is read-only truth for conids WE hold; disagreement is a
    WARNING, while foreign conids and agreeing nets stay silent."""
    row = _row()
    foreign = _lot(99, "GOOG", 20.0)
    inputs = lambda lots: SnapshotInputs(
        rows=(row,),
        cash=10000.0,
        initial_capital=50000.0,
        account=_account(*lots),
        warnings=(),
        as_of=AS_OF,
    )
    mismatch = build_snapshot(inputs((_lot(1, "AAPL", 4.0), foreign)))
    assert len(mismatch.warnings) == 1
    agree = build_snapshot(inputs((_lot(1, "AAPL", 10.0), foreign)))
    assert agree.warnings == ()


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
    mock_portfolio_reads()
    respx.get(f"{BASE}iserver/account/trades").mock(
        return_value=response("account.json", "trades_aapl")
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
    assert tables_of(tmp_path / "l.sqlite") == set()


@respx.mock
@pytest.mark.asyncio
async def test_a_foreign_book_is_keyed_by_series_key_and_never_diverges(
    tmp_path: Path,
) -> None:
    """The gateway names ENI; read translates once to ENI.MI before fold/persist."""
    mock_portfolio_reads(positions=("account.json", "positions_eni"))
    respx.get(f"{BASE}iserver/account/trades").mock(
        return_value=response("account.json", "trades_eni")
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
    ours = book_from_executions(ledger.executions_of(SCOPE))
    assert guard_divergence(ours, snapshot.portfolio) == ()
