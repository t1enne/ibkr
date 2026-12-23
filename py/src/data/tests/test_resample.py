"""Tests for src.data.resample — session-anchored intraday resampling."""

from __future__ import annotations

import pandas as pd

from src.data.resample import (
    ResampleOptions,
    _intraday_hours,
    resample_multiindex,
    resample_ohlcv,
)
from src.data.tests.support import ohlcv_frame

_KEEP_FORMING = ResampleOptions(completed_only=False)


def _hourly(day: str, hours: list[str]) -> pd.DataFrame:
    return ohlcv_frame(pd.to_datetime([f"{day} {h}" for h in hours]))


def _half_hourly(day: str) -> pd.DataFrame:
    start = pd.Timestamp(f"{day} 14:30")
    idx = pd.DatetimeIndex([start + pd.Timedelta(minutes=30 * i) for i in range(13)])
    return ohlcv_frame(idx)


def test_intraday_hours_helper() -> None:
    assert _intraday_hours("4h") == 4 and _intraday_hours("2h") == 2
    assert _intraday_hours("1h") == 1
    for bar in ("1D", "30min", "30m", "1d"):
        assert _intraday_hours(bar) is None


def test_30m_to_1h_and_4h_buckets() -> None:
    df = _half_hourly("2024-01-02")
    hourly = resample_ohlcv(df, "1h", _KEEP_FORMING)
    assert list(hourly.index) == [
        pd.Timestamp(f"2024-01-02 {h}:30") for h in range(14, 21)
    ]
    assert hourly["open"].iloc[0] == 10.0 and hourly["close"].iloc[0] == 11.5
    assert hourly["high"].iloc[0] == 12.0 and hourly["low"].iloc[0] == 9.0
    assert hourly["volume"].iloc[0] == 300.0
    assert hourly["volume"].sum() == sum(100.0 * (i + 1) for i in range(13))
    flipped = df.assign(low=df["low"].to_numpy()[::-1])
    assert resample_ohlcv(flipped, "1h", _KEEP_FORMING)["low"].iloc[0] == 20.0
    four = resample_ohlcv(df, "4h", _KEEP_FORMING)
    assert list(four.index) == [
        pd.Timestamp("2024-01-02 14:30"),
        pd.Timestamp("2024-01-02 18:30"),
    ]
    assert four["close"].iloc[0] == 17.5
    assert four["high"].iloc[0] == 18.0 and four["low"].iloc[0] == 9.0
    assert four["high"].iloc[1] == 23.0 and four["low"].iloc[1] == 17.0
    assert four["volume"].iloc[1] == sum(100.0 * (i + 1) for i in range(8, 13))


def test_daily_resample_stays_calendar_aligned() -> None:
    df = pd.concat(
        [
            _hourly("2024-01-02", ["14:30", "16:00", "20:00"]),
            _hourly("2024-01-03", ["14:30", "16:00", "20:00"]),
        ]
    )
    out = resample_ohlcv(df, "1d", _KEEP_FORMING)
    assert list(out.index) == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]


def test_4h_two_bars_per_day_across_days_and_dst_shift() -> None:
    summer = _hourly(
        "2024-07-01", ["13:30", "14:30", "15:30", "16:30", "17:30", "18:30", "19:30"]
    )
    winter = _hourly(
        "2024-01-02", ["14:30", "15:30", "16:30", "17:30", "18:30", "19:30", "20:30"]
    )
    out = resample_ohlcv(pd.concat([summer, winter]), "4h", _KEEP_FORMING)
    assert len(out) == 4
    per_day = out.groupby([t.date() for t in out.index]).size().to_dict()
    assert all(v == 2 for v in per_day.values())
    half_day = _hourly("2024-11-29", ["14:30", "15:30", "16:30"])
    assert len(resample_ohlcv(half_day, "4h", _KEEP_FORMING)) == 1


def test_empty_and_multiindex_session_anchoring() -> None:
    empty = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    assert resample_ohlcv(empty, "4h", _KEEP_FORMING).empty
    a = _hourly("2024-01-02", ["14:30", "16:00", "18:00", "20:00"])
    b = a.copy()
    a["symbol"] = "AAA"
    b["symbol"] = "BBB"
    df = pd.concat([a, b])
    df.index.name = "timestamp"
    df = df.set_index("symbol", append=True).reorder_levels(["symbol", "timestamp"])
    out = resample_multiindex(df, "4h", _KEEP_FORMING)
    assert out.groupby(level="symbol").size().to_dict() == {"AAA": 2, "BBB": 2}
