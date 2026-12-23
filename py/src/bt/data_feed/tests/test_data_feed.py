from __future__ import annotations

import os
import sqlite3
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import cast

import pandas as pd
import pytest

from src.bt.data_feed import (
    DataIntegrityError,
    GapBreak,
    GapPolicy,
    detect_gaps,
    load_candles,
)
from src.data.types import CandleWindow
from src.db import connection


def _ts(v: str) -> pd.Timestamp:
    ts = pd.Timestamp(v)
    assert isinstance(ts, pd.Timestamp)
    return ts


def _window(start: str, end: str, bar: str = "1h") -> CandleWindow:
    return CandleWindow(from_datetime=_ts(start), to_datetime=_ts(end), bar=bar)


def _frame(symbols: list[str], template) -> pd.DataFrame:
    dfs = {}
    for s in symbols:
        rows = template(s)
        dfs[s] = pd.DataFrame(
            {
                field: [1.0] * len(rows)
                for field in ("open", "high", "low", "close", "volume")
            },
            index=pd.DatetimeIndex(rows),
        )
    return pd.concat(list(dfs.values()), axis=1, keys=dfs.keys(), sort=False)


def _hourly(*stamps: str) -> list[str]:
    return list(pd.Series(stamps).astype("datetime64[ns]"))


# ── detect_gaps ────────────────────────────────────────────────────────
def test_detect_gaps_clean_series() -> None:
    def template(_s: str) -> list[str]:
        return _hourly("2024-01-01 00:00", "2024-01-01 23:00", "2024-01-02 12:00")

    assert detect_gaps(_frame(["A"], template), ["A"]) == {}


@pytest.mark.slow
def test_detect_gaps_reports_gap_over_threshold() -> None:
    def template(_s: str) -> list[str]:
        return _hourly("2024-01-01 00:00", "2024-01-02 00:00", "2024-01-07 00:00")

    report = detect_gaps(_frame(["A"], template), ["A"])
    assert len(report["A"]) == 1
    b = report["A"][0]
    assert isinstance(b, GapBreak)
    assert b.prev_ts == pd.Timestamp("2024-01-02 00:00")
    assert b.next_ts == pd.Timestamp("2024-01-07 00:00")
    assert b.duration == pd.Timedelta(hours=120)


def test_detect_gaps_ignores_market_closures() -> None:
    def template(_s: str) -> list[str]:
        return _hourly("2024-12-24 14:30", "2024-12-24 18:00", "2024-12-28 15:00")

    assert detect_gaps(_frame(["A"], template), ["A"]) == {}


def test_a_us_listing_reports_a_hole_an_italian_listing_does_not() -> None:
    def template(_s: str) -> list[str]:
        return _hourly("2026-04-02 15:00", "2026-04-07 07:00")

    df = _frame(["US", "IT"], template)
    report = detect_gaps(
        df, ["US", "IT"], GapPolicy(markets={"US": "SMART", "IT": "BVME"})
    )
    assert "US" in report
    assert "IT" not in report


# ── load_candles guard ─────────────────────────────────────────────────
@contextmanager
def _candle_db(
    path: Path,
    bars: Mapping[str, list[tuple[str, float]]],
    symbols: Mapping[str, str] | None = None,
) -> Generator[None]:
    con = sqlite3.connect(path)
    try:
        con.execute(
            "CREATE TABLE candle (ticker TEXT NOT NULL, timestamp INTEGER NOT NULL,"
            " open REAL, high REAL, low REAL, close REAL, volume REAL)"
        )
        for ticker, rows in bars.items():
            for stamp, price in rows:
                ts = cast("pd.Timestamp", pd.Timestamp(stamp, tz="UTC"))
                ms = int(ts.timestamp() * 1000)
                con.execute(
                    "INSERT INTO candle VALUES (?, ?, ?, ?, ?, ?, 1.0)",
                    (ticker, ms, price, price, price, price),
                )
        con.execute(
            "CREATE TABLE symbol (ticker TEXT PRIMARY KEY, name TEXT,"
            " market TEXT, currency TEXT, delisted_at INTEGER)"
        )
        for ticker, venue in (symbols or {}).items():
            con.execute(
                "INSERT INTO symbol VALUES (?, NULL, ?, 'USD', NULL)",
                (ticker, venue),
            )
        con.commit()
    finally:
        con.close()
    saved_env = os.environ.get("IBKR_DB_PATH")
    os.environ["IBKR_DB_PATH"] = str(path)
    saved_db = connection.db.database
    connection.db.init(str(path))
    try:
        yield
    finally:
        connection.db.init(saved_db)
        if saved_env is None:
            os.environ.pop("IBKR_DB_PATH", None)
        else:
            os.environ["IBKR_DB_PATH"] = saved_env


def test_load_candles_gap_clean_and_disabled(tmp_path: Path) -> None:
    gap_bars = {
        "A": [("2024-01-01 00:00", 1.0), ("2024-01-02 00:00", 1.0)],
        "B": [("2024-01-01 00:00", 1.0), ("2024-01-06 00:00", 1.0)],
    }
    with _candle_db(tmp_path / "gap.sqlite", gap_bars):
        with pytest.raises(DataIntegrityError) as exc:
            load_candles(["A", "B"], _window("2024-01-01", "2024-01-08"))
        assert "B" in str(exc.value)
        assert "gap" in str(exc.value)

    clean = {
        "A": [("2024-01-01 00:00", 1.0), ("2024-01-02 00:00", 1.0)],
        "B": [("2024-01-01 00:00", 1.0), ("2024-01-01 23:00", 1.0)],
    }
    with _candle_db(tmp_path / "clean.sqlite", clean):
        df = load_candles(["A", "B"], _window("2024-01-01", "2024-01-08"))
    assert set(df.columns.get_level_values(0)) == {"A", "B"}

    with _candle_db(
        tmp_path / "disable.sqlite", {"A": gap_bars["A"][:1] + gap_bars["B"][1:]}
    ):
        df = load_candles(
            ["A"],
            _window("2024-01-01", "2024-01-08"),
            GapPolicy(max_gap=pd.Timedelta.max),
        )
    assert len(df["A"].index) == 2


def test_load_candles_uses_the_stored_venue_of_each_symbol(tmp_path: Path) -> None:
    bars = {"IT": [("2026-04-02 15:00", 1.0), ("2026-04-07 07:00", 1.0)]}
    with _candle_db(tmp_path / "venue.sqlite", bars, symbols={"IT": "BVME"}):
        df = load_candles(["IT"], _window("2026-04-02", "2026-04-08"))
    assert len(df["IT"].index) == 2


def test_a_qualified_ticker_loads_its_bars_through_the_feed(tmp_path: Path) -> None:
    bars = {
        "BTC@ibkr": [
            ("2024-01-02 00:00", 1.5),
            ("2024-01-02 01:00", 1.5),
        ]
    }
    with _candle_db(tmp_path / "btc.sqlite", bars):
        for asked in ("BTC@ibkr", "btc@ibkr"):
            df = load_candles(
                [asked],
                _window("2024-01-01", "2024-01-10"),
                GapPolicy(max_gap=pd.Timedelta.max),
            )
            assert len(df) == 2, f"{asked} matched no candle row"
            assert set(df.columns.get_level_values(0)) == {asked}
