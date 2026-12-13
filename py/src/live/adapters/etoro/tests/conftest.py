"""Shared etoro test wiring: respx over P0 fixtures + a temp data DB.

The respx router serves the captured demo bodies; POST/DELETE routes are
recorded (never served success-by-default) so "zero POSTs" is an assertion,
not an eyeball. The moving-state requirement is P2's fake; P1's fake only
reads. The ledger is a temp sqlite; the data DB is a temp file with the
real ``broker_symbol`` DDL from ``data_0004``'s helpers.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import peewee
import pytest
import respx
from httpx import Response

from src.db.models.broker_symbol import (
    create_broker_symbol_table,
    ensure_broker_symbol_indexes,
)
from src.live.types import LiveConfig

FIXTURES = Path(__file__).parent / "fixtures"
BASE = "https://public-api.etoro.com/api/v1"

CFG = LiveConfig(
    strategy_type="momo_breadth_div",
    symbols=("SPY",),
    initial_capital=100_000.0,
    strategy_params={},
    bars=("1h", "1d"),
    warmup="120d",
)


def fixture_body(name: str) -> tuple[int, object]:
    """A captured fixture's ``(status, body)`` pair."""
    doc = json.loads((FIXTURES / name).read_text())
    return int(doc["status"]), doc["body"]


class RecordingRouter(respx.MockRouter):
    """A MockRouter recording every POST/DELETE request into ``posts``."""

    def __init__(
        self,
        *,
        assert_all_called: bool = True,
        assert_all_mocked: bool = True,
        base_url: str | None = None,
    ) -> None:
        super().__init__(
            assert_all_called=assert_all_called,
            assert_all_mocked=assert_all_mocked,
            base_url=base_url,
        )
        self.posts: list[object] = []


@pytest.fixture()
def router() -> Iterator[RecordingRouter]:
    """respx router with every POST/DELETE recorded into ``router.posts``."""
    posts: list[object] = []

    def _handler(request: object) -> Response:
        posts.append(request)
        return Response(599)  # never a fill: a POST here is a test failure

    with RecordingRouter(assert_all_called=False) as entered:
        mock = cast("RecordingRouter", entered)
        mock.posts = posts
        mock.post(url__regex=".*").mock(side_effect=_handler)
        mock.delete(url__regex=".*").mock(side_effect=_handler)
        yield mock


def serve_portfolio(router: RecordingRouter, name: str = "portfolio_demo.json") -> None:
    """Serve one captured portfolio body at the demo endpoint."""
    status, body = fixture_body(name)
    router.get(f"{BASE}/trading/info/demo/portfolio").mock(
        return_value=Response(status, json=body)
    )


def serve_search_and_instruments(router: RecordingRouter) -> None:
    """Serve the captured per-ticker search + instruments-metadata bodies."""
    search = json.loads((FIXTURES / "search.json").read_text())
    assert isinstance(search, dict)
    for ticker, doc in search.items():
        router.get(
            f"{BASE}/market-data/search", params={"internalSymbolFull": ticker}
        ).mock(return_value=Response(int(doc["status"]), json=doc["body"]))
    status, body = fixture_body("instruments.json")
    router.get(f"{BASE}/market-data/instruments").mock(
        return_value=Response(status, json=body)
    )


@pytest.fixture()
def data_db(tmp_path: Path) -> Path:
    """A temp data DB: symbol/candle stubs + real broker_symbol DDL/indexes."""
    path = tmp_path / "data.sqlite"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE symbol (conid INTEGER PRIMARY KEY, ticker TEXT NOT NULL,"
        " name TEXT, market TEXT NOT NULL, currency TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE candle (conid INTEGER NOT NULL, ticker TEXT NOT NULL,"
        " timestamp INTEGER NOT NULL, open REAL, high REAL, low REAL,"
        " close REAL, volume REAL)"
    )
    database = peewee.SqliteDatabase(str(path))
    create_broker_symbol_table(database)
    ensure_broker_symbol_indexes(database)
    conn.close()
    return path


def seed_symbol_row(data_db: Path, ticker: str, conid: int = 1) -> None:
    """Insert one symbol row (the seed tool's orphan-check input)."""
    conn = sqlite3.connect(data_db)
    conn.execute(
        "INSERT INTO symbol VALUES (?, ?, NULL, 'SMART', 'USD')", (conid, ticker)
    )
    conn.commit()
    conn.close()


def seed_broker_row(
    data_db: Path, broker: str, ticker: str, broker_id: str, source: str = "seed"
) -> None:
    """Insert one broker_symbol row directly (test setup, not the seed tool)."""
    conn = sqlite3.connect(data_db)
    conn.execute(
        "INSERT INTO broker_symbol VALUES (?, ?, ?, 't', ?)",
        (broker, ticker, broker_id, source),
    )
    conn.commit()
    conn.close()


def broker_rows(data_db: Path) -> list[tuple[object, ...]]:
    """Every broker_symbol row, for zero-write assertions on DB contents."""
    conn = sqlite3.connect(data_db)
    try:
        return conn.execute(
            "SELECT broker, ticker, broker_id, updated_at, source "
            "FROM broker_symbol ORDER BY broker, ticker"
        ).fetchall()
    finally:
        conn.close()
