"""Read side honours the ticker grammar: qualified tickers never fold to base.

A strategy reading ``BTC@etoro`` must never receive the fundamentals stored for
a bare ``BTC`` issuer. The read path resolves only the exact canonical key, so a
qualified tape with no stored rows reads as empty ("no fundamentals").
"""

from __future__ import annotations

from pathlib import Path

import pytest
from peewee import SqliteDatabase

from src.bt.strategies.fundamentals_context import Fundamentals
from src.data.fundamentals.query import load_stated
from src.data.fundamentals.schema import (
    FundamentalRow,
    Income,
    bootstrap,
    insert_fundamentals,
)
from src.utils import parse_timestamp

pytestmark = pytest.mark.db


def _row(ticker: str, value: float) -> FundamentalRow:
    return FundamentalRow(
        ticker=ticker,
        statement="income",
        field="net_income",
        value=value,
        period_start=parse_timestamp("2023-01-01"),
        period_end=parse_timestamp("2023-03-31"),
        filed=parse_timestamp("2023-05-01"),
        form="10-Q",
    )


def test_load_stated_matches_a_qualified_key_exactly_and_never_folds(
    tmp_path: Path,
) -> None:
    database = SqliteDatabase(str(tmp_path / "read.db"))
    bootstrap(database)
    insert_fundamentals([_row("btc", 10.0)], db_conn=database)

    assert [r.value for r in load_stated("BTC", database)] == [10.0]
    assert [r.value for r in load_stated("btc", database)] == [10.0]
    assert load_stated("BTC@etoro", database) == ()

    insert_fundamentals([_row("BTC@etoro", 99.0)], db_conn=database)
    assert [r.value for r in load_stated("BTC@etoro", database)] == [99.0]
    assert [r.value for r in load_stated("btc@etoro", database)] == [99.0]
    assert [r.value for r in load_stated("BTC", database)] == [10.0]


def test_context_resolves_qualified_key_exactly_without_folding() -> None:
    stored = {
        "btc": [_row("btc", 10.0)],
        "BTC@etoro": [_row("BTC@etoro", 99.0)],
    }
    fund = Fundamentals.build(stored, cursor=lambda: parse_timestamp("2024-06-01"))

    assert fund.income("BTC@etoro").net_income[:] == [99.0]
    latest = fund.latest("BTC@etoro", "income")
    assert isinstance(latest, Income) and latest.net_income == 99.0
    assert fund.income("btc").net_income[:] == [10.0]


def test_context_qualified_ticker_without_rows_reads_as_empty() -> None:
    fund = Fundamentals.build(
        {"BTC": [_row("BTC", 10.0)]},
        cursor=lambda: parse_timestamp("2024-06-01"),
    )

    assert len(fund.income("BTC@etoro").net_income) == 0
    assert fund.latest("BTC@etoro", "income") is None
    # The bare key still resolves as before (lowercase folds to its base).
    assert fund.income("btc").net_income[:] == [10.0]
