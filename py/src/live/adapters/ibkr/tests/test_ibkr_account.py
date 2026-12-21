"""P2 IBKR account read: one reader, one symbol translation, one lot set.

The cycle's fold book and the account read + owned filter must agree on the lot
set after the ``SeriesSymbols`` translation; dropping that translation leaves
the account lot spelled ``ENI`` while the book spells ``ENI.MI`` and fails.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import httpx
import pandas as pd
import pytest
import respx

from src.data.ibkr.client import IbkrClient, IbkrClientConfig
from src.exec.refs import scope_tag
from src.live.adapters.ibkr.account import AccountQuery, read_ibkr_account
from src.live.adapters.ibkr.mapping import series_symbols
from src.live.adapters.ibkr.portfolio_source import IbkrPortfolioSource
from src.live.book import scope_lots
from src.live.result import Ok
from src.live.tests.ledgers import live_ledger
from src.live.types import PortfolioSnapshot

BASE = "https://localhost:5000/v1/api/"
SCOPE = "momentum"
AS_OF = cast("pd.Timestamp", pd.Timestamp("2024-01-03T00:00:00Z"))


@respx.mock
@pytest.mark.asyncio
async def test_read_book_and_read_account_scope_lots_agree(tmp_path: Path) -> None:
    """The fold book and ``read_ibkr_account`` + ``scope_lots`` name the same lot.

    The gateway reports ``ENI`` for conid 200 and a foreign ``GOOG``; the scope's
    fill fold owns conid 200 and the universe key is ``ENI.MI``. Both paths must
    produce exactly ``("200", "ENI.MI")``: a missing translation gives ``ENI``.
    """
    respx.get(f"{BASE}portfolio/DU1/summary").mock(
        return_value=httpx.Response(
            200,
            json={
                "netliquidation": {"amount": 50000.0},
                "totalcashvalue": {"amount": 40000.0},
            },
        )
    )
    respx.post(f"{BASE}portfolio/DU1/positions/invalidate").mock(
        return_value=httpx.Response(200, json={})
    )
    respx.get(f"{BASE}portfolio/DU1/positions/0").mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "acctId": "DU1",
                    "conid": 200,
                    "contractDesc": "ENI",
                    "position": 10,
                    "avgCost": 15.0,
                    "mktPrice": 15.5,
                    "currency": "EUR",
                },
                {
                    "acctId": "DU1",
                    "conid": 999,
                    "contractDesc": "GOOG",
                    "position": 20,
                    "avgCost": 50.0,
                    "mktPrice": 51.0,
                    "currency": "USD",
                },
            ],
        )
    )
    respx.get(f"{BASE}iserver/account/orders").mock(
        return_value=httpx.Response(200, json={"orders": []})
    )
    respx.get(f"{BASE}iserver/account/trades").mock(
        return_value=httpx.Response(
            200,
            json=[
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
        )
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
    from_book = {
        (position.position_id, symbol)
        for symbol, positions in cast(
            "PortfolioSnapshot", book.value
        ).portfolio.positions.items()
        for position in positions
    }
    assert from_reader == from_book == {("200", "ENI.MI")}


@pytest.mark.asyncio
async def test_cycle_fetch_never_reads_the_working_orders_endpoint(
    tmp_path: Path,
) -> None:
    """P6 wire regression: the cycle's account read skips the orders GET.

    Working orders are report-only (``pf``), so ``IbkrPortfolioSource.fetch``
    must pay no ``/iserver/account/orders`` GET. Mutation: restore the read in
    ``read_ibkr_account``/``_fetch_parts`` and the call count becomes 1.
    """
    with respx.mock(assert_all_called=False) as router:
        router.get(f"{BASE}portfolio/DU1/summary").mock(
            return_value=httpx.Response(
                200,
                json={
                    "netliquidation": {"amount": 0.0},
                    "totalcashvalue": {"amount": 0.0},
                },
            )
        )
        router.post(f"{BASE}portfolio/DU1/positions/invalidate").mock(
            return_value=httpx.Response(200, json={})
        )
        router.get(f"{BASE}portfolio/DU1/positions/0").mock(
            return_value=httpx.Response(200, json=[])
        )
        router.get(f"{BASE}iserver/account/trades").mock(
            return_value=httpx.Response(200, json=[])
        )
        orders = router.get(f"{BASE}iserver/account/orders").mock(
            return_value=httpx.Response(200, json={"orders": []})
        )
        source = IbkrPortfolioSource(
            IbkrClient(IbkrClientConfig(base_url=BASE, account="DU1")),
            scope=SCOPE,
            ledger=live_ledger(tmp_path / "l.sqlite"),
            initial_capital=51000.0,
            now=AS_OF,
        )
        fetched = await source.fetch()
    assert isinstance(fetched, Ok)
    assert orders.call_count == 0
