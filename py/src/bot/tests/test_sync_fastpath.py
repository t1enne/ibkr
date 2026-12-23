"""Fast-path tests for bot candle sync: pure due decisions over a venue calendar.

The pure layer (:func:`src.bot.sync.bar_due` / ``symbols_due``) takes an explicit
``last_dl_candle`` mapping and an injected ``datetime``: no DB, clock, network or
mocks. The thin wrapper is exercised against a real temp sqlite candle store via
``env_vars`` — skip without lock/fetch, repair when behind, and download when the
store is empty or its table is missing.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Mapping
from datetime import UTC, date, datetime
from pathlib import Path
from typing import cast

import pandas as pd
import pytest

from src.bot.logschema import Level
from src.bot.sync import (
    SyncSettings,
    bar_due,
    expected_bar_start_ms,
    symbols_due,
    sync_cfg,
    sync_lock_path,
)
from src.bot.tests.support import env_vars
from src.data.dl import DownloadRequest
from src.live.types import LiveConfig


def _ts(text: str) -> pd.Timestamp:
    return cast("pd.Timestamp", pd.Timestamp(text, tz="UTC"))


def _at(text: str) -> datetime:
    """Stdlib UTC datetime from a ``YYYY-MM-DD HH:MM`` string."""
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


def _ms(text: str) -> int:
    return int(_ts(text).timestamp() * 1000)


def _cfg(
    *, symbols: tuple[str, ...] = ("AAPL",), exchange: str | None = None
) -> LiveConfig:
    return LiveConfig(
        strategy_type="vwatr_div_dsl",
        symbols=symbols,
        initial_capital=50_000.0,
        strategy_params={},
        bars=("30m",),
        warmup="300d",
        exchange=exchange,
    )


def _seed(db: Path, rows: tuple[tuple[str, str], ...]) -> None:
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE candle (ticker TEXT, timestamp INTEGER)")
    con.executemany(
        "INSERT INTO candle (ticker, timestamp) VALUES (?, ?)",
        [(ticker, _ms(when)) for ticker, when in rows],
    )
    con.commit()
    con.close()


class CaptureJournal:
    """Journal seam fake: records the structured lines it is asked to emit."""

    def __init__(self, fail: bool = False) -> None:
        self.lines: list[tuple[str, str, dict[str, str]]] = []
        self.fail = fail

    def emit(
        self,
        level: Level,
        event: str,
        fields: Mapping[str, str],
    ) -> None:
        if self.fail:
            raise OSError("disk full")
        self.lines.append((level, event, dict(fields)))


@pytest.mark.parametrize(
    ("now", "market", "expected"),
    [
        ("2026-11-25 15:00", None, "2026-11-25 14:30"),  # bar closed at 15:00
        ("2026-11-25 15:30", None, "2026-11-25 15:00"),
        ("2026-11-25 14:29", None, "2026-11-24 20:30"),  # pre-open: prior tail
        ("2026-11-25 14:30", None, "2026-11-24 20:30"),  # bar not closed yet
        ("2026-11-29 12:00", None, "2026-11-27 17:30"),  # weekend -> Fri close
        ("2026-11-26 16:00", None, "2026-11-25 20:30"),  # Thanksgiving holiday
        ("2026-11-27 18:30", None, "2026-11-27 17:30"),  # after early close
        ("2026-07-15 15:30", "BVME", "2026-07-15 15:00"),  # Milan summer DST
        ("2035-06-04 15:07", None, "2035-06-04 14:30"),  # out of range
        ("2035-06-02 15:07", None, "2035-06-01 23:30"),  # out of range, no close
    ],
)
def test_bar_due_uses_venue_calendar(
    now: str, market: str | None, expected: str
) -> None:
    moment = _at(now)
    expected_ms = _ms(expected)
    assert expected_bar_start_ms(_ts(now), market) == expected_ms
    assert bar_due(expected_ms - 1, now=moment, market=market) is True
    assert bar_due(expected_ms, now=moment, market=market) is False


def test_bar_due_none_and_symbols_due_none() -> None:
    moment = _at("2026-11-25 15:10")
    assert bar_due(None, now=moment, market="SMART") is True
    assert symbols_due({"X": None}, now=moment, market="SMART") == {"X": True}


def test_symbols_due_abnb_examples() -> None:
    last = {"ABNB": _ms("2026-12-22 20:30")}
    assert symbols_due(last, now=_at("2026-12-23 09:00"), market="SMART") == {
        "ABNB": False
    }
    assert symbols_due(last, now=_at("2026-12-23 15:05"), market="SMART") == {
        "ABNB": True
    }


def test_bar_due_mid_session_fresh_and_one_bar_behind() -> None:
    last = _ms("2026-11-25 14:30")
    assert bar_due(last, now=_at("2026-11-25 15:10")) is False
    assert bar_due(last, now=_at("2026-11-25 15:31")) is True


def test_symbols_due_mixed_mapping_preserves_order_and_any_stale() -> None:
    moment = _at("2026-11-25 15:10")
    fresh = _ms("2026-11-25 14:30")
    stale = _ms("2026-11-25 13:30")
    got = symbols_due({"AAPL": fresh, "msft": stale, "EMPTY": None}, now=moment)
    assert got == {"AAPL": False, "msft": True, "EMPTY": True}
    assert list(got) == ["AAPL", "msft", "EMPTY"]
    assert any(got.values())
    assert any(symbols_due({"AAPL": fresh, "msft": stale}, now=moment).values())
    assert not any(symbols_due({"AAPL": fresh}, now=moment).values())


def test_symbols_due_empty_is_no_download_and_accepts_pandas_now() -> None:
    assert symbols_due({}, now=_at("2026-11-25 15:10")) == {}
    last = _ms("2026-11-25 14:30")
    assert bar_due(last, now=_ts("2026-11-25 15:10")) is False


def test_sync_cfg_skips_without_lock_or_fetch(tmp_path: Path) -> None:
    db = tmp_path / "candles.db"
    _seed(db, (("AAPL", "2026-11-24 20:30"),))
    calls = 0

    async def fetch(request: DownloadRequest) -> None:
        nonlocal calls
        del request
        calls += 1
        raise AssertionError("fetch must not run when the tail is current")

    journal = CaptureJournal()
    settings = SyncSettings(
        fetch=fetch, now=lambda: _ts("2026-11-25 14:29"), journal=journal
    )
    with env_vars(IBKR_DB_PATH=str(db)):
        started = time.monotonic()
        sync_cfg(_cfg(), today=date(2026, 11, 25), settings=settings)
        elapsed = time.monotonic() - started
        assert not Path(sync_lock_path()).exists()
    assert calls == 0
    assert elapsed < 5.0
    assert journal.lines == [
        (
            "INFO",
            "sync.skip",
            {
                "newest": _ts("2026-11-24 20:30").isoformat(),
                "expected": _ts("2026-11-24 20:30").isoformat(),
                "market": "default",
            },
        )
    ]


def test_sync_cfg_lowercase_symbol_wrapper_skips(tmp_path: Path) -> None:
    db = tmp_path / "candles.db"
    _seed(db, (("AAPL", "2026-11-25 14:30"),))
    calls = 0

    async def fetch(request: DownloadRequest) -> None:
        nonlocal calls
        del request
        calls += 1
        raise AssertionError("fetch must not run for a current lowercase symbol")

    settings = SyncSettings(fetch=fetch, now=lambda: _ts("2026-11-25 15:10"))
    with env_vars(IBKR_DB_PATH=str(db)):
        sync_cfg(
            _cfg(symbols=("aapl",)),
            today=date(2026, 11, 25),
            settings=settings,
        )
    assert calls == 0


def test_sync_cfg_empty_symbols_skips(tmp_path: Path) -> None:
    db = tmp_path / "candles.db"
    _seed(db, ())
    journal = CaptureJournal()

    async def fetch(request: DownloadRequest) -> None:
        del request
        raise AssertionError("fetch must not run for an empty symbol universe")

    settings = SyncSettings(
        fetch=fetch, now=lambda: _ts("2026-11-25 15:10"), journal=journal
    )
    with env_vars(IBKR_DB_PATH=str(db)):
        sync_cfg(_cfg(symbols=()), today=date(2026, 11, 25), settings=settings)
        assert not Path(sync_lock_path()).exists()
    assert journal.lines == [
        (
            "INFO",
            "sync.skip",
            {
                "newest": "none",
                "expected": _ts("2026-11-25 14:30").isoformat(),
                "market": "default",
            },
        )
    ]


def test_sync_cfg_journal_failure_is_non_fatal(tmp_path: Path) -> None:
    db = tmp_path / "candles.db"
    _seed(db, (("AAPL", "2026-11-25 14:30"),))

    async def fetch(request: DownloadRequest) -> None:
        del request
        raise AssertionError("fetch must not run when the tail is current")

    settings = SyncSettings(
        fetch=fetch,
        now=lambda: _ts("2026-11-25 15:10"),
        journal=CaptureJournal(fail=True),
    )
    with env_vars(IBKR_DB_PATH=str(db)):
        sync_cfg(_cfg(), today=date(2026, 11, 25), settings=settings)


def test_sync_cfg_downloads_when_behind_by_more_than_one_bar(tmp_path: Path) -> None:
    db = tmp_path / "candles.db"
    _seed(db, (("AAPL", "2026-11-25 13:30"),))
    seen: list[DownloadRequest] = []

    async def fetch(request: DownloadRequest) -> None:
        seen.append(request)

    settings = SyncSettings(fetch=fetch, now=lambda: _ts("2026-11-25 16:10"))
    with env_vars(IBKR_DB_PATH=str(db)):
        sync_cfg(_cfg(), today=date(2026, 11, 25), settings=settings)
    assert len(seen) == 1
    assert seen[0].bar == "30m"


def _downloads(db: Path, *, seed_table: bool) -> list[DownloadRequest]:
    if seed_table:
        _seed(db, ())
    seen: list[DownloadRequest] = []

    async def fetch(request: DownloadRequest) -> None:
        seen.append(request)

    settings = SyncSettings(fetch=fetch, now=lambda: _ts("2026-11-25 15:10"))
    with env_vars(IBKR_DB_PATH=str(db)):
        sync_cfg(_cfg(), today=date(2026, 11, 25), settings=settings)
    return seen


def test_sync_cfg_downloads_on_empty_or_missing_table(tmp_path: Path) -> None:
    assert len(_downloads(tmp_path / "empty.db", seed_table=True)) == 1
    assert len(_downloads(tmp_path / "absent.db", seed_table=False)) == 1
