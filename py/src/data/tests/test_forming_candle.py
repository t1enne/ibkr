"""TDD: candle loaders must not hand back a forming bucket as a closed bar.

``resample_ohlcv(..., completed_only=True)`` only drops the forming bucket
when it is told what "now" is (``current_ts``). The loaders passed
``completed_only=True`` without a clock, so a mid-session load returned the
in-progress day/bucket as if it were a settled bar.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from src.data.db import query_candles
from src.data.types import CandleWindow
from src.timestamps import parse_timestamp
from src.utils import LocalCandleRequest, get_local_candles

_COLS = ("ticker", "timestamp", "open", "high", "low", "close", "volume")


def _seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db = tmp_path / "candles.db"
    monkeypatch.setenv("IBKR_DB_PATH", str(db))
    monkeypatch.setattr("src.db.path.DEFAULT_DB_PATH", db)
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE candle ("
        "ticker TEXT, timestamp INTEGER, open REAL, high REAL, "
        "low REAL, close REAL, volume REAL)"
    )
    rows: list[tuple[str, int, float, float, float, float, float]] = []
    for day, hours in (
        ("2024-01-02", ("14:30", "15:00", "16:00", "17:00", "18:00", "19:00", "20:00")),
        ("2024-01-03", ("14:30",)),
    ):
        for i, hhmm in enumerate(hours):
            ts = parse_timestamp(f"{day} {hhmm}")
            rows.append(
                (
                    "SPY",
                    int(ts.value // 1_000_000),
                    10.0 + i,
                    11.0,
                    9.0,
                    10.5 + i,
                    100.0,
                )
            )
    con.executemany(
        f"INSERT INTO candle ({', '.join(_COLS)}) VALUES ({', '.join('?' * len(_COLS))})",
        rows,
    )
    con.commit()
    con.close()
    return db


def test_daily_query_candles_drops_the_forming_day(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ending mid-session must not report that session as a completed daily bar."""
    _seed(tmp_path, monkeypatch)
    out = query_candles(
        "SPY",
        CandleWindow(
            parse_timestamp("2024-01-02"),
            parse_timestamp("2024-01-03 14:30"),
            "1d",
        ),
        db_path=str(tmp_path / "candles.db"),
    )
    assert list(out.index) == [parse_timestamp("2024-01-02")]


def test_daily_get_local_candles_drops_the_forming_day(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The backtest/screen loader shares the same forming-bucket contract."""
    _seed(tmp_path, monkeypatch)
    out = get_local_candles(
        LocalCandleRequest(
            "SPY",
            parse_timestamp("2024-01-02"),
            parse_timestamp("2024-01-03 14:30"),
            "1d",
        )
    )
    assert list(out.index) == [parse_timestamp("2024-01-02")]


def test_intraday_loader_drops_the_forming_bucket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The session-anchored intraday path must honour the same clock."""
    _seed(tmp_path, monkeypatch)
    out = get_local_candles(
        LocalCandleRequest(
            "SPY",
            parse_timestamp("2024-01-02"),
            parse_timestamp("2024-01-03 15:00"),
            "4h",
        )
    )
    assert list(out.index) == [
        parse_timestamp("2024-01-02 14:30"),
        parse_timestamp("2024-01-02 18:30"),
    ]


def test_end_at_next_day_start_keeps_prior_completed_day(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A boundary end must drop the bucket it falls in, not the one before it."""
    _seed(tmp_path, monkeypatch)
    out = query_candles(
        "SPY",
        CandleWindow(
            parse_timestamp("2024-01-02"),
            parse_timestamp("2024-01-03 00:00"),
            "1d",
        ),
        db_path=str(tmp_path / "candles.db"),
    )
    assert list(out.index) == [parse_timestamp("2024-01-02")]


def test_local_candles_without_end_keeps_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No explicit end uses the 2099 sentinel clock: history is not dropped."""
    _seed(tmp_path, monkeypatch)
    out = get_local_candles(
        LocalCandleRequest("SPY", parse_timestamp("2024-01-02"), None, "1d")
    )
    assert list(out.index) == [
        parse_timestamp("2024-01-02"),
        parse_timestamp("2024-01-03"),
    ]
