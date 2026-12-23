"""The series-key write guards: one key, one contract."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import peewee
import pytest
import respx
from httpx import Request, Response

from src.data.ibkr import shared
from src.data.ibkr.candles import _chunked_insert
from src.data.types import CandleDict, CandleSchema, SymbolSchema
from src.data.venue import UnmappedVenueError
from src.db.models.broker_symbol import BrokerSymbolSchema

pytestmark = pytest.mark.db

_FIXTURES = Path(__file__).parent / "fixtures"


def _contract(request: Request) -> Response:
    conid = request.url.path.rstrip("/").split("/")[-2]
    body = cast(
        "dict[str, Any]", json.loads((_FIXTURES / "contracts.json").read_text())
    )[conid]
    return Response(200, json=body)


@pytest.fixture()
def temp_db(tmp_path: Path) -> Iterator[peewee.SqliteDatabase]:
    """A temp sqlite file with symbol/candle/broker_symbol bound to their models."""
    database = peewee.SqliteDatabase(str(tmp_path / "guard.sqlite"))
    models = (SymbolSchema, CandleSchema, BrokerSymbolSchema)
    with database.bind_ctx(models):
        database.create_tables(models)
        database.execute_sql(
            "CREATE UNIQUE INDEX IF NOT EXISTS candle_ticker_timestamp_idx "
            "ON candle (ticker, timestamp)"
        )
        yield database


def _mapped(ticker: str, broker_id: str, market: str = "MEXI") -> None:
    SymbolSchema.create(ticker=ticker, market=market, currency="MXN")
    BrokerSymbolSchema.create(
        broker="ibkr",
        ticker=ticker,
        broker_id=broker_id,
        updated_at="t",
        source="seed",
    )


@respx.mock
def test_a_key_owned_by_another_conid_is_refused(temp_db) -> None:
    del temp_db
    _mapped("EA.MX", "295338948")
    respx.get(url__regex=r".*/iserver/contract/\d+/info").mock(side_effect=_contract)

    with pytest.raises(ValueError, match="EA.MX already belongs to conid 295338948"):
        asyncio.run(
            shared.get_contract_info(conid=268995, market="MEXI", ticker="EA.MX")
        )

    assert SymbolSchema.select().count() == 1, "the refused row must not be written"


@respx.mock
def test_a_venue_with_no_key_rule_is_refused_before_the_fetch(temp_db) -> None:
    del temp_db
    respx.get(url__regex=r".*/iserver/.*").mock(
        side_effect=AssertionError("an unmapped venue must be refused before I/O")
    )

    with pytest.raises(UnmappedVenueError, match="TSX"):
        asyncio.run(shared.get_contract_info(conid=1, market="TSX", ticker="SHOP"))

    assert SymbolSchema.select().count() == 0


@respx.mock
def test_a_stored_conid_is_returned_without_a_fetch(temp_db) -> None:
    del temp_db
    _mapped("AAPL", "1", "SMART")
    respx.get(url__regex=r".*/iserver/.*").mock(
        side_effect=AssertionError("a stored conid needs no contract lookup")
    )

    resolved = asyncio.run(shared.get_contract_info(conid=1))

    assert (resolved.ticker, resolved.market) == ("AAPL", "SMART")


@respx.mock
def test_the_inserted_key_is_the_venues_key_not_the_contracts_exchange(
    temp_db,
) -> None:
    del temp_db
    respx.get(url__regex=r".*/iserver/contract/\d+/info").mock(side_effect=_contract)

    stored = asyncio.run(shared.get_contract_info(conid=7, market="BVME", ticker="ENI"))

    assert (stored.ticker, stored.market) == ("ENI.MI", "BVME")


def _candle(timestamp: int) -> CandleDict:
    return {
        "ticker": "EA.MX",
        "timestamp": timestamp,
        "open": 1.0,
        "high": 2.0,
        "low": 0.5,
        "close": 1.5,
        "volume": 100.0,
    }


def test_a_candle_write_refuses_another_conids_series(temp_db) -> None:
    del temp_db
    _mapped("EA.MX", "295338948")
    _chunked_insert(295338948, [_candle(1_700_000_000_000)])
    with pytest.raises(ValueError, match="EA.MX already belongs to conid 295338948"):
        _chunked_insert(268995, [_candle(1_700_003_600_000)])
    assert CandleSchema.select().count() == 1


def test_a_candle_write_for_an_unmapped_series_is_refused(temp_db) -> None:
    del temp_db
    with pytest.raises(ValueError, match="no ibkr broker id for EA.MX"):
        _chunked_insert(295338948, [_candle(1_700_000_000_000)])
    assert CandleSchema.select().count() == 0


def test_a_candle_write_for_the_same_conid_stays_silent(temp_db) -> None:
    del temp_db
    _mapped("EA.MX", "295338948")
    _chunked_insert(295338948, [_candle(1_700_000_000_000)])
    _chunked_insert(295338948, [_candle(1_700_000_000_000)])

    assert CandleSchema.select().where(CandleSchema.ticker == "EA.MX").count() == 1
