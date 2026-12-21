"""The read rule a 30m-native store demands: `present_bar` and its two callers.

Goal: a bar the store cannot serve is loud, never a silent mislabel.

Methodology: drive the rule directly over synthetic 30m rows, then through both
loaders (`query_candles`, `get_local_candles`) on a temp sqlite db and through
the download guard (`dl._window`). Warnings are asserted on stderr, the refusal
on the exception type.
"""

from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from src.data.db import query_candles
from src.data.dl import _window
from src.data.resample import present_bar
from src.data.types import CandleWindow
from src.intervals import NATIVE_BAR, CandleBarError
from src.timestamps import parse_timestamp
from src.utils import LocalCandleRequest, get_local_candles

_COLS = ("ticker", "timestamp", "open", "high", "low", "close", "volume")

#: One US session of 30m bars: 13 bars from 14:30, the last closing at 21:00.
_DAY = "2024-01-02"


def _stamps(step: int) -> pd.DatetimeIndex:
    """Every *step*-th 30m bar of the session — 1 is the stored cadence."""
    start = parse_timestamp(f"{_DAY} 14:30")
    return pd.DatetimeIndex(
        [start + pd.Timedelta(minutes=30 * i * step) for i in range(13 // step)]
    )


def _frame(index: pd.DatetimeIndex) -> pd.DataFrame:
    """30m-shaped bars: ``close`` and ``volume`` grow by row, so bucket sums show."""
    n = len(index)
    return pd.DataFrame(
        {
            "open": [10.0 + i for i in range(n)],
            "high": [11.0 + i for i in range(n)],
            "low": [9.0 + i for i in range(n)],
            "close": [10.5 + i for i in range(n)],
            "volume": [100.0 * (i + 1) for i in range(n)],
        },
        index=index,
    )


def _seed_30m(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spacing: int) -> Path:
    db = tmp_path / "candles.db"
    monkeypatch.setenv("IBKR_DB_PATH", str(db))
    monkeypatch.setattr("src.db.path.DEFAULT_DB_PATH", db)
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE candle ("
        "ticker TEXT, timestamp INTEGER, open REAL, high REAL, "
        "low REAL, close REAL, volume REAL)"
    )
    stamps = _stamps(spacing)
    rows = [
        ("SPY", int(ts.value // 1_000_000), 10.0 + i, 11.0, 9.0, 10.5 + i, 100.0)
        for i, ts in enumerate(stamps)
    ]
    con.executemany(
        f"INSERT INTO candle ({', '.join(_COLS)}) VALUES ({', '.join('?' * len(_COLS))})",
        rows,
    )
    con.commit()
    con.close()
    return db


# ── the rule itself ─────────────────────────────────────────────────────


def test_native_request_passes_through_unchanged(
    capsys: pytest.CaptureFixture[str],
) -> None:
    df = _frame(_stamps(1))
    out = present_bar(df, NATIVE_BAR)
    assert out is df  # no copy, no resample, no reindex
    assert capsys.readouterr().err == ""  # 13 bars at 30m: cadence is right


def test_coarser_request_is_resampled_session_anchored() -> None:
    df = _frame(_stamps(1))
    out = present_bar(df, "1h")
    # Anchored at 14:30, so buckets are 14:30, 15:30, ... — never a midnight stub.
    assert list(out.index) == [
        parse_timestamp(f"2024-01-02 {h}:30") for h in range(14, 21)
    ]
    assert out["open"].iloc[0] == 10.0
    assert out["close"].iloc[0] == 11.5  # rows 0-1
    assert out["volume"].iloc[0] == 300.0  # 100 + 200
    assert out["volume"].iloc[-1] == 1300.0  # lone final 30m bar


def test_finer_request_warns_then_raises(capsys: pytest.CaptureFixture[str]) -> None:
    df = _frame(_stamps(1))
    with pytest.raises(CandleBarError, match="finer"):
        present_bar(df, "5m")
    assert "finer" in capsys.readouterr().err


def test_unparseable_bar_warns_then_raises(capsys: pytest.CaptureFixture[str]) -> None:
    df = _frame(_stamps(1))
    with pytest.raises(CandleBarError):
        present_bar(df, "hourly")
    assert "unparseable" in capsys.readouterr().err


def test_off_cadence_passthrough_warns_but_returns_rows(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A mis-swapped db (1h rows labelled native) is flagged, not swallowed."""
    df = _frame(_stamps(2))  # 1h-spaced rows in a 30m-native store
    out = present_bar(df, NATIVE_BAR)
    assert len(out) == len(df)
    assert "cadence" in capsys.readouterr().err


def test_cadence_check_skips_too_few_rows(capsys: pytest.CaptureFixture[str]) -> None:
    """Two bars cannot tell a cadence from one interval — no false alarm."""
    df = _frame(_stamps(2)[:2])
    present_bar(df, NATIVE_BAR)
    assert capsys.readouterr().err == ""


# ── both loaders share the rule ─────────────────────────────────────────


@pytest.mark.parametrize("bar", ["5m", "1m"])
def test_query_candles_refuses_a_finer_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bar: str
) -> None:
    db = _seed_30m(tmp_path, monkeypatch, spacing=1)
    with pytest.raises(CandleBarError):
        query_candles("SPY", CandleWindow(bar=bar), db_path=str(db))


def test_get_local_candles_refuses_a_finer_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_30m(tmp_path, monkeypatch, spacing=1)
    with pytest.raises(CandleBarError):
        get_local_candles(LocalCandleRequest("SPY", bar="5m"))


def test_both_loaders_return_the_same_1h_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The duplicated read branch is gone: one rule, identical output."""
    db = _seed_30m(tmp_path, monkeypatch, spacing=1)
    via_query = query_candles("SPY", CandleWindow(bar="1h"), db_path=str(db))
    via_utils = get_local_candles(LocalCandleRequest("SPY", bar="1h"))
    pd.testing.assert_frame_equal(via_query, via_utils)
    assert len(via_query) == 7


# ── the write side refuses a foreign cadence ─────────────────────────────


def test_download_refuses_a_non_native_bar(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(CandleBarError, match="stored"):
        _window(date(2024, 1, 1), date(2024, 1, 2), "1d")
    assert "refusing to download" in capsys.readouterr().err


def test_download_accepts_native_and_its_ibkr_alias() -> None:
    for bar in (NATIVE_BAR, "30min"):
        window = _window(date(2024, 1, 1), date(2024, 1, 2), bar)
        assert window.bar == bar
