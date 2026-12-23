# P2 IBKR account read: one reader, one symbol translation, one lot set.
# The fold book and the account read + owned filter must agree on the lot set
# after the ``SeriesSymbols`` translation; dropping that translation leaves the
# account lot spelled ``ENI`` while the book spells ``ENI.MI`` and fails.

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import cast

import pandas as pd
import pytest
import respx

from src.data.ibkr.client import IbkrClient, IbkrClientConfig
from src.live.adapters.ibkr.account import AccountQuery, lot_levels, read_ibkr_account
from src.live.adapters.ibkr.mapping import SeriesSymbols, series_symbols
from src.live.adapters.ibkr.portfolio_source import IbkrPortfolioSource
from src.live.adapters.ibkr.tests.conftest import (
    BASE,
    SCOPE,
    mock_portfolio_reads,
    response,
)
from src.live.book import scope_lots
from src.live.identity import WorkingOrder
from src.live.result import Ok
from src.live.tests.ledgers import live_ledger
from src.live.types import PortfolioSnapshot

AS_OF = cast("pd.Timestamp", pd.Timestamp("2024-01-03T00:00:00Z"))


@respx.mock
@pytest.mark.asyncio
async def test_read_book_and_read_account_scope_lots_agree(tmp_path: Path) -> None:
    """Fold book and ``read_ibkr_account`` + ``scope_lots`` name the same lot."""
    mock_portfolio_reads("summary_50k", ("account.json", "positions_eni_goog"))
    respx.get(f"{BASE}iserver/account/orders").mock(
        return_value=response("responses.json", "empty_orders")
    )
    respx.get(f"{BASE}iserver/account/trades").mock(
        return_value=response("account.json", "trades_eni")
    )
    ledger = live_ledger(tmp_path / "l.sqlite")
    symbols = series_symbols(["ENI.MI"])
    client = IbkrClient(IbkrClientConfig(base_url=BASE, account="DU1"))
    try:
        source = IbkrPortfolioSource(
            client,
            scope=SCOPE,
            ledger=ledger,
            initial_capital=51000.0,
            now=AS_OF,
            symbols=symbols,
        )
        book = await source.fetch()
        account = await read_ibkr_account(
            client, AccountQuery(account="DU1", symbols=symbols)
        )
    finally:
        await client.aclose()

    assert isinstance(book, Ok) and isinstance(account, Ok)
    owned = ledger.ownership_of(SCOPE)
    from_reader = {(lot.key, lot.symbol) for lot in scope_lots(account.value, owned)}
    snapshot = cast("PortfolioSnapshot", book.value)
    from_book = {
        (position.position_id, symbol)
        for symbol, positions in snapshot.portfolio.positions.items()
        for position in positions
    }
    assert from_reader == from_book == {("200", "ENI.MI")}


@respx.mock
@pytest.mark.asyncio
async def test_cycle_fetch_never_reads_the_working_orders_endpoint(
    tmp_path: Path,
) -> None:
    """P6 wire regression: the cycle's account read skips the orders GET.

    Unmocked, so restoring the read fails the test rather than hiding in a
    call-count assertion.
    """
    mock_portfolio_reads()
    respx.get(f"{BASE}iserver/account/trades").mock(
        return_value=response("responses.json", "empty_list")
    )
    source = IbkrPortfolioSource(
        IbkrClient(IbkrClientConfig(base_url=BASE, account="DU1")),
        scope=SCOPE,
        ledger=live_ledger(tmp_path / "l.sqlite"),
        initial_capital=51000.0,
        now=AS_OF,
    )
    assert isinstance(await source.fetch(), Ok)


def _working(conid: int, order_type: str, level: float) -> WorkingOrder:
    return WorkingOrder(
        order_ref=f"tag-{conid}-{order_type}-{level}",
        order_id="1",
        conid=conid,
        symbol="AME",
        side="SELL",
        status="Submitted",
        filled_qty=0.0,
        order_type=order_type,
        level=level,
    )


def test_lot_levels_reads_a_single_stop_and_target_and_refuses_duplicates() -> None:
    """Resting STP/LMT pair -> (stop, target); dead legs, other conids and a
    duplicate stop are never guessed at."""
    stop = replace(_working(4392, "Stop", 224.87), status="PreSubmitted")
    take = _working(4392, "Limit", 261.48)
    dead = replace(_working(4392, "Stop", 1.0), status="Inactive")
    other = _working(999, "Stop", 12.0)
    assert lot_levels(4392, (stop, take, dead, other)) == (224.87, 261.48)

    dup = (_working(4392, "Stop", 224.87), replace(stop, level=210.0), take)
    assert lot_levels(4392, dup) == (None, 261.48)


@respx.mock
@pytest.mark.asyncio
async def test_account_read_fills_lot_levels_from_the_resting_bracket() -> None:
    """The positions endpoint carries no SL/TP; resting legs supply them."""
    mock_portfolio_reads("summary_50k", ("account.json", "positions_ame"))
    respx.get(f"{BASE}iserver/account/orders").mock(
        return_value=response("account.json", "working_ame")
    )
    client = IbkrClient(IbkrClientConfig(base_url=BASE, account="DU1"))
    try:
        result = await read_ibkr_account(
            client, AccountQuery(account="DU1", symbols=SeriesSymbols())
        )
    finally:
        await client.aclose()
    assert isinstance(result, Ok)
    (lot,) = result.value.lots
    assert (lot.key, lot.stop_loss, lot.take_profit) == ("4392", 224.87, 261.48)
