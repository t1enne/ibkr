"""SEC EDGAR scope: a fundamentals run submits US listings only."""

from __future__ import annotations

import json
from pathlib import Path

import peewee
import pytest

from src.data.fundamentals import dl as dl_mod
from src.data.fundamentals.dl import is_sec_listed
from src.data.fundamentals.types import (
    FundamentalsDownloadRequest,
    SecFetchConfig,
)
from src.data.types import SymbolSchema


def test_venue_rule_for_sec_listing_scope() -> None:
    assert is_sec_listed("AAPL")
    assert is_sec_listed("BRK.B")
    assert not is_sec_listed("ENI.MI")
    assert not is_sec_listed("AI.PA")
    assert is_sec_listed("ENI.MI", "SMART")
    assert is_sec_listed("AAPL", "NASDAQ")
    assert not is_sec_listed("ENI", "BVME")
    assert not is_sec_listed("ENI.MI", "BVME")
    assert not is_sec_listed("BTC@etoro")


def test_partition_uses_stored_venue_and_keeps_order(fund_db) -> None:
    del fund_db
    SymbolSchema.create(ticker="ENI", market="BVME", currency="EUR")

    asked, skipped, qualified = dl_mod._sec_listed_symbols(
        ["AAPL", "eni.mi", "ENI", "MSFT", "BTC@ibkr"]
    )

    assert asked == ["AAPL", "MSFT"]
    assert skipped == ["ENI.MI", "ENI"]
    assert qualified == ["BTC@ibkr"]


def test_an_unreadable_symbol_table_is_no_venue(tmp_path: Path) -> None:
    database = peewee.SqliteDatabase(str(tmp_path / "missing.sqlite"))
    with database.bind_ctx((SymbolSchema,)):
        assert dl_mod._stored_market("ENI.MI") is None
        assert not is_sec_listed("ENI.MI", dl_mod._stored_market("ENI.MI"))


def _payload() -> dict[str, object]:
    fact = {"end": "2024-03-31", "val": 5.0, "form": "10-Q", "filed": "2024-05-01"}
    assets = {"units": {"USD": [fact]}}
    return {"facts": {"us-gaap": {"Assets": assets}}}


@pytest.mark.asyncio
async def test_download_submits_only_the_us_listings(
    tmp_path: Path, fund_db, capsys
) -> None:
    """A foreign series never reaches SEC, and the summary says so once."""
    del fund_db
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "AAPL.json").write_text(json.dumps(_payload()))

    recaps = await dl_mod.download(
        FundamentalsDownloadRequest(
            ("AAPL", "ENI.MI"),
            fetch=SecFetchConfig(cache=cache, batch_delay_s=0.0),
        )
    )

    assert [r.symbol for r in recaps] == ["AAPL"]
    captured = capsys.readouterr().err
    assert "Skipped (not US-listed): 1" in captured
    assert "Updated: 1" in captured
