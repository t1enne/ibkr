"""Delisting-aware fetch planning: a dead tape owes no requests and reads delisted.

Every assertion sits below the HTTP edge on a temp sqlite file (no monkeypatch,
no gateway): the operator writer, the gap planner and the recap are exercised
for real. A delisted tape's forward gap ends at the day-end stamp, never at now.
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import pandas as pd
import peewee
import pytest

from src.data._shared import recap
from src.data.dl import _report
from src.data.ibkr.candles import planned_gaps, remaining_gaps
from src.data.symbols import set_delisted_at
from src.data.types import (
    CandleSchema,
    CandleWindow,
    SymbolFacts,
    SymbolOutcome,
    SymbolSchema,
    SyncResult,
)
from src.db.models.broker_symbol import BrokerSymbolSchema

#: End of the UTC delisting day 2025-03-04, in ms epoch.
_STAMP = int(
    datetime.combine(date(2025, 3, 4), time.max, tzinfo=UTC).timestamp() * 1000
)
_DAY_END = datetime(2025, 3, 4, 23, 59, 59, 999000)


@pytest.fixture()
def tape_db(tmp_path: Path) -> Iterator[peewee.SqliteDatabase]:
    """A temp sqlite file with the symbol/candle/broker models bound."""
    database = peewee.SqliteDatabase(str(tmp_path / "tape.sqlite"))
    models = (SymbolSchema, CandleSchema, BrokerSymbolSchema)
    with database.bind_ctx(models):
        database.create_tables(models)
        yield database


def _listed(ticker: str = "IRDM") -> None:
    """A stored listing resolved without a gateway call."""
    SymbolSchema.create(ticker=ticker, market="SMART", currency="USD")
    BrokerSymbolSchema.create(
        broker="ibkr",
        ticker=ticker,
        broker_id="69195736",
        updated_at="t",
        source="seed",
    )


def _store_two_sessions() -> None:
    """Two stored 2024 sessions of IRDM — a tail the delisting must clamp."""
    stamps = (
        datetime(2024, 1, 2, 15, tzinfo=UTC),
        datetime(2024, 1, 3, 15, tzinfo=UTC),
    )
    CandleSchema.insert_many(
        [
            {
                "ticker": "IRDM",
                "timestamp": int(stamp.timestamp() * 1000),
                "open": 1.0,
                "high": 1.0,
                "low": 1.0,
                "close": 1.0,
                "volume": 1.0,
            }
            for stamp in stamps
        ]
    ).execute()


@pytest.mark.db
@pytest.mark.asyncio
async def test_delisting_a_symbol_stops_it_being_planned(tape_db):
    _listed()
    set_delisted_at("IRDM", _STAMP)
    window = CandleWindow(datetime(2025, 1, 1), datetime(2025, 6, 1))

    assert await planned_gaps("IRDM", window) == []
    assert await remaining_gaps("IRDM", window) == []
    with pytest.raises(ValueError, match="TYPO"):
        set_delisted_at("TYPO", _STAMP)


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_delisted_series_forward_gap_ends_at_the_delisting(tape_db):
    _listed()
    _store_two_sessions()
    set_delisted_at("IRDM", _STAMP)
    window = CandleWindow(datetime(2024, 1, 2, 15), datetime.now())

    gaps = await planned_gaps("IRDM", window)

    assert len(gaps) == 1
    assert gaps[0][1] == _DAY_END


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_bot_warmup_window_after_the_delisting_owes_nothing(tape_db):
    _listed()
    _store_two_sessions()
    set_delisted_at("IRDM", _STAMP)
    now = datetime.now()
    window = CandleWindow(now - timedelta(days=300), now)

    assert await planned_gaps("IRDM", window) == []
    assert await planned_gaps("IRDM", window, force_fetch=True) == []


def test_recap_names_a_delisted_series_instead_of_no_data():
    text = recap(pd.DataFrame(), SymbolFacts("IRDM", "SMART", _STAMP))

    assert "delisted 2025-03-04" in text
    assert "IRDM: no data" not in text


def test_report_names_delisted_and_failed_states():
    out = io.StringIO()
    result = SyncResult(
        resolved=2,
        fetched=[2],
        gaps_found=0,
        symbols=(
            SymbolOutcome("IRDM", 1, delisted_at=_STAMP),
            SymbolOutcome("AAPL", 2, error="fetch failed"),
        ),
    )

    _report(result, file=out)

    lines = out.getvalue().splitlines()
    assert "delisted 1" in lines[0]
    assert "failed 1" in lines[0]
    assert any("IRDM" in line and "delisted" in line for line in lines)
    assert any("AAPL" in line and "failed" in line for line in lines)
