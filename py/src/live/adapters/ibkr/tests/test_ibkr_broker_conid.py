# ``_default_conid_lookup`` verification: never order on an unverified contract.
# The secdef search routinely returns multiple listings of one ticker; the
# lookup must refuse ambiguity, a mismatched symbol and a restricted contract.
# It is VENUE-scoped: one ticker can list on several exchanges (ENI on Milan and
# Paris), and the candle DB's series-key row (ENI.MI) breaks same-venue ties.

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import peewee
import pytest
import respx

from src.db.models.broker_symbol import BrokerSymbolSchema
from src.live.adapters.ibkr import broker as broker_mod
from src.live.adapters.ibkr.tests.conftest import response

_SEARCH = r".*/iserver/secdef/search.*"


def _search(key: str) -> None:
    respx.get(url__regex=_SEARCH).mock(return_value=response("conid.json", key))


def _map(ticker: str, broker_id: str) -> None:
    BrokerSymbolSchema.create(
        broker="ibkr",
        ticker=ticker,
        broker_id=broker_id,
        updated_at="t",
        source="seed",
    )


@pytest.fixture()
def symbol_db(tmp_path: Path) -> Iterator[peewee.SqliteDatabase]:
    """A temp sqlite file with only ``broker_symbol`` bound to the model."""
    database = peewee.SqliteDatabase(str(tmp_path / "symbols.sqlite"))
    with database.bind_ctx((BrokerSymbolSchema,)):
        database.create_tables((BrokerSymbolSchema,))
        yield database


@respx.mock
@pytest.mark.asyncio
async def test_default_conid_lookup_refuses_ambiguous_mismatched_and_restricted(
    symbol_db: peewee.SqliteDatabase,
) -> None:
    respx.get(url__regex=_SEARCH).mock(
        side_effect=[
            response("conid.json", "aapl_ambiguous"),
            response("conid.json", "msft_only"),
            response("conid.json", "aapl_restricted"),
        ]
    )
    with pytest.raises(ValueError, match="ambiguous"):
        await broker_mod._default_conid_lookup("AAPL")
    with pytest.raises(ValueError, match="naming AAPL"):
        await broker_mod._default_conid_lookup("AAPL")
    with pytest.raises(ValueError, match="restricted"):
        await broker_mod._default_conid_lookup("AAPL")


@respx.mock
@pytest.mark.asyncio
async def test_a_cross_listed_ticker_resolves_the_requested_venue() -> None:
    """ENI lists in Milan, Paris and NYSE: the venue decides which conid is meant."""
    _search("eni_listings")

    assert await broker_mod._default_conid_lookup("ENI", "BVME") == 200
    assert await broker_mod._default_conid_lookup("ENI", "SBF") == 300
    assert await broker_mod._default_conid_lookup("ENI", "NYSE") == 100


@respx.mock
@pytest.mark.asyncio
async def test_a_venue_with_no_listing_is_refused() -> None:
    """No listing on the asked venue is a refusal, never another venue's conid."""
    _search("eni_listings")

    with pytest.raises(ValueError, match="No LSE listing"):
        await broker_mod._default_conid_lookup("ENI", "LSE")


@respx.mock
@pytest.mark.db
@pytest.mark.asyncio
async def test_a_same_venue_duplicate_resolves_via_the_db_tie_break(
    symbol_db: peewee.SqliteDatabase,
) -> None:
    """Two US rows for SHOP: the DB's broker id picks the contract."""
    _map("SHOP", "2")
    _search("shop_dupes")

    assert await broker_mod._default_conid_lookup("SHOP") == 2


@respx.mock
@pytest.mark.db
@pytest.mark.asyncio
async def test_the_db_tie_break_reads_the_venue_series_key(
    symbol_db: peewee.SqliteDatabase,
) -> None:
    """ENI on BVME is matched as ENI.MI, never as the bare ticker."""
    _map("ENI.MI", "200")
    _map("ENI", "100")
    _search("eni_bvme_dupes")

    assert await broker_mod._default_conid_lookup("ENI", "BVME") == 200
