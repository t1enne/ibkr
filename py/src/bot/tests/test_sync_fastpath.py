"""Fast-path tests for bot candle sync: skip when the tail is already current.

Pure clock-injected predicate over a real temp sqlite candle store (no mocks,
no network, no sleep): the expected newest closed ``NATIVE_BAR`` bar comes from
the venue calendar, so weekends, holidays, early closes and non-US venues all
resolve without wall-clock arithmetic.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import cast

import pandas as pd
import pytest

from src.bot.logschema import Level
from src.bot.sync import (
    SyncSettings,
    expected_bar_start_ms,
    sync_cfg,
    sync_is_current,
    sync_lock_path,
)
from src.bot.tests.support import env_vars
from src.data.dl import DownloadRequest
from src.live.types import LiveConfig


def _ts(text: str) -> pd.Timestamp:
    return cast("pd.Timestamp", pd.Timestamp(text, tz="UTC"))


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
        (
            "2026-11-25 15:00",
            None,
            "2026-11-25 14:30",
        ),  # mid-session bar closed at 15:00
        ("2026-11-25 15:30", None, "2026-11-25 15:00"),
        ("2026-11-25 14:29", None, "2026-11-24 20:30"),  # pre-open: prior session tail
        ("2026-11-25 14:30", None, "2026-11-24 20:30"),  # 14:30 bar not closed yet
        ("2026-11-29 12:00", None, "2026-11-27 17:30"),  # weekend -> Fri early close
        ("2026-11-26 16:00", None, "2026-11-25 20:30"),  # Thanksgiving holiday
        ("2026-11-27 18:30", None, "2026-11-27 17:30"),  # after early close
        ("2026-07-15 15:30", "BVME", "2026-07-15 15:00"),  # Milan summer DST close
        ("2035-06-04 15:07", None, "2035-06-04 14:30"),  # out of calendar range
        ("2035-06-02 15:07", None, "2035-06-01 23:30"),  # out of range, no close bound
    ],
)
def test_expected_bar_uses_venue_calendar(
    now: str, market: str | None, expected: str
) -> None:
    assert expected_bar_start_ms(_ts(now), market) == _ms(expected)


def test_is_current_mid_session_and_one_bar_behind(tmp_path: Path) -> None:
    db = tmp_path / "candles.db"
    _seed(db, (("AAPL", "2026-11-25 14:30"),))
    with env_vars(IBKR_DB_PATH=str(db)):
        assert sync_is_current(_cfg(), now=_ts("2026-11-25 15:10"))
        assert sync_is_current(_cfg(symbols=("aapl",)), now=_ts("2026-11-25 15:10"))
        assert not sync_is_current(_cfg(), now=_ts("2026-11-25 15:31"))


def test_is_current_false_for_empty_or_missing_store(tmp_path: Path) -> None:
    db = tmp_path / "empty.db"
    _seed(db, ())
    with env_vars(IBKR_DB_PATH=str(db)):
        assert not sync_is_current(_cfg(), now=_ts("2026-11-25 15:10"))
    with env_vars(IBKR_DB_PATH=str(tmp_path / "absent.db")):
        assert not sync_is_current(_cfg(), now=_ts("2026-11-25 15:10"))
        assert not sync_is_current(_cfg(symbols=()), now=_ts("2026-11-25 15:10"))


def test_is_current_bvme_dst_venue(tmp_path: Path) -> None:
    db = tmp_path / "candles.db"
    _seed(db, (("ENI", "2026-07-15 15:00"),))
    with env_vars(IBKR_DB_PATH=str(db)):
        cfg = _cfg(symbols=("ENI",), exchange="BVME")
        assert sync_is_current(cfg, now=_ts("2026-07-15 15:40"))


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


def test_sync_cfg_journal_failure_is_non_fatal(tmp_path: Path) -> None:
    db = tmp_path / "candles.db"
    _seed(db, (("AAPL", "2026-11-25 14:30"),))
    settings = SyncSettings(
        now=lambda: _ts("2026-11-25 15:10"), journal=CaptureJournal(fail=True)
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
