"""Venue-scoped ticker resolution: series key first, then the filtered API."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import peewee
import pytest
import respx
from httpx import Request, Response

from src.data import symbols as symbols_mod
from src.data.types import SymbolSchema
from src.data.venue import UnmappedVenueError
from src.db.models.broker_symbol import BrokerSymbolSchema

_FIXTURES = Path(__file__).parent / "fixtures"


def _body(name: str) -> dict[str, Any]:
    return cast("dict[str, Any]", json.loads((_FIXTURES / name).read_text()))


def _search(request: Request) -> Response:
    symbol = request.url.params.get("symbol", "")
    return Response(200, json=_body("secdef.json").get(symbol, []))


def _contract(request: Request) -> Response:
    conid = request.url.path.rstrip("/").split("/")[-2]
    return Response(200, json=_body("contracts.json")[conid])


def _wire_gateway() -> None:
    respx.get(url__regex=r".*/iserver/secdef/search.*").mock(side_effect=_search)
    respx.get(url__regex=r".*/iserver/contract/\d+/info").mock(side_effect=_contract)


@pytest.fixture()
def symbol_db(tmp_path: Path) -> Iterator[peewee.SqliteDatabase]:
    """A temp sqlite file with the ``symbol``/``broker_symbol`` models bound."""
    database = peewee.SqliteDatabase(str(tmp_path / "symbols.sqlite"))
    models = (SymbolSchema, BrokerSymbolSchema)
    with database.bind_ctx(models):
        database.create_tables(models)
        yield database


def _mapped(ticker: str, broker_id: str, market: str = "BVME") -> None:
    SymbolSchema.create(ticker=ticker, market=market, currency="EUR")
    BrokerSymbolSchema.create(
        broker="ibkr",
        ticker=ticker,
        broker_id=broker_id,
        updated_at="t",
        source="seed",
    )


@pytest.mark.asyncio
async def test_known_ticker_comes_from_the_db_without_a_gateway_call(
    symbol_db,
) -> None:
    del symbol_db
    _mapped("ENI.MI", "1")
    with respx.mock(assert_all_called=False) as mock:
        mock.get(url__regex=r".*/iserver/.*").mock(
            side_effect=AssertionError("the API must not be consulted")
        )
        resolved = await symbols_mod.resolve_symbols(["ENI.MI"], "BVME")

    assert [(s.ticker, s.conid, s.market) for s in resolved] == [("ENI.MI", 1, "BVME")]


@respx.mock
@pytest.mark.asyncio
async def test_unknown_ticker_is_resolved_on_the_requested_venue(
    symbol_db,
) -> None:
    del symbol_db
    _wire_gateway()

    resolved = await symbols_mod.resolve_symbols(["AMP2.MI"], "BVME")

    assert [(s.ticker, s.conid, s.market) for s in resolved] == [
        ("AMP2.MI", 55764652, "BVME")
    ]
    stored = SymbolSchema.get_or_none(SymbolSchema.ticker == "AMP2.MI")
    assert stored is not None and stored.market == "BVME"


def test_search_string_drops_suffix_and_keeps_us_dots() -> None:
    assert symbols_mod._api_lookup_ticker("BRK.B", None) == "BRK.B"
    assert symbols_mod._api_lookup_ticker("BRK.B", "SMART") == "BRK.B"
    assert symbols_mod._api_lookup_ticker("ENI.MI", "BVME") == "ENI"


@respx.mock
@pytest.mark.asyncio
async def test_a_pan_european_universe_resolves_two_listings(
    symbol_db,
) -> None:
    del symbol_db
    _wire_gateway()

    resolved = await symbols_mod.resolve_symbols(["ENI.MI", "ENI.PA"], "BVME")

    assert [(s.ticker, s.conid, s.market) for s in resolved] == [
        ("ENI.MI", 200, "BVME"),
        ("ENI.PA", 300, "SBF"),
    ]


@respx.mock
@pytest.mark.asyncio
async def test_a_gateway_failure_loses_only_that_symbol(symbol_db) -> None:
    del symbol_db
    respx.get(url__regex=r".*/iserver/secdef/search.*").mock(return_value=Response(500))

    assert await symbols_mod.resolve_symbols(["ZZZZ"]) == []


@pytest.mark.asyncio
async def test_an_unmapped_venue_raises_instead_of_resolving_bare() -> None:
    with pytest.raises(UnmappedVenueError, match="TSX"):
        await symbols_mod.resolve_symbols(["SHOP"], "TSX")


@pytest.mark.db
@pytest.mark.asyncio
async def test_two_venues_of_one_ticker_resolve_to_two_listings(symbol_db) -> None:
    del symbol_db
    _mapped("ENI.MI", "1", "BVME")
    _mapped("ENI.PA", "2", "SBF")

    resolved = await symbols_mod.resolve_symbols(["ENI.MI", "ENI.PA"], "BVME")

    assert [(s.ticker, s.conid, s.market) for s in resolved] == [
        ("ENI.MI", 1, "BVME"),
        ("ENI.PA", 2, "SBF"),
    ]


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_bare_ticker_resolves_through_its_venue_key(symbol_db) -> None:
    del symbol_db
    _mapped("ENI.MI", "1", "BVME")
    _mapped("ENI", "3", "SMART")

    resolved = await symbols_mod.resolve_symbols(["ENI"], "BVME")

    assert [(s.ticker, s.conid) for s in resolved] == [("ENI.MI", 1)]
