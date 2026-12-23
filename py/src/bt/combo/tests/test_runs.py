from __future__ import annotations

import os
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

import pandas as pd
import pytest

from src.bt.combo.runs import load_benchmark

_FRAME_DATES = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])


@contextmanager
def _candle_db(path: Path, closes: dict[str, float]) -> Generator[None]:
    con = sqlite3.connect(path)
    try:
        con.execute(
            "CREATE TABLE candle (ticker TEXT NOT NULL, timestamp INTEGER NOT NULL,"
            " open REAL, high REAL, low REAL, close REAL, volume REAL)"
        )
        for day, close in closes.items():
            ts = cast("pd.Timestamp", pd.Timestamp(day, tz="UTC"))
            stamp = int(ts.timestamp() * 1000)
            con.execute(
                "INSERT INTO candle VALUES ('SPY', ?, ?, ?, ?, ?, 1.0)",
                (stamp, close, close, close, close),
            )
        con.commit()
    finally:
        con.close()
    saved = os.environ.get("IBKR_DB_PATH")
    os.environ["IBKR_DB_PATH"] = str(path)
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop("IBKR_DB_PATH", None)
        else:
            os.environ["IBKR_DB_PATH"] = saved


def _frame(index: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame({"leg": range(len(index))}, index=index)


def test_edge_frame_dates_survive_and_untraded_dates_drop(tmp_path: Path) -> None:
    closes = {
        "2024-01-01": 100.0,
        "2024-01-02": 110.0,
        "2024-01-03": 115.5,
        "2024-01-04": 117.81,
    }
    with _candle_db(tmp_path / "candles.sqlite", closes):
        bench = load_benchmark("SPY", _frame(_FRAME_DATES))
    assert bench.returns.index[0] == _FRAME_DATES[0]
    assert bench.returns.index[-1] == _FRAME_DATES[-1]
    assert bench.returns.loc[_FRAME_DATES[0]] == pytest.approx(0.10)
    assert bench.returns.loc[_FRAME_DATES[-1]] == pytest.approx(0.02)
    assert len(bench.returns) == len(_FRAME_DATES)

    dates = pd.to_datetime(
        ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]
    )
    closes = {
        "2024-01-01": 100.0,
        "2024-01-02": 110.0,
        # 2024-01-03 absent: the benchmark did not trade that day.
        "2024-01-04": 132.0,
        "2024-01-05": 145.2,
        "2024-01-08": 174.24,
    }
    with _candle_db(tmp_path / "candles2.sqlite", closes):
        bench = load_benchmark("SPY", _frame(dates))
    assert dates[1] not in bench.returns.index
    assert pd.isna(bench.closes.loc[dates[1]])
    assert bench.returns.loc[dates[3]] == pytest.approx(145.2 / 132.0 - 1.0)
    assert bench.returns.loc[dates[4]] == pytest.approx(174.24 / 145.2 - 1.0)


def test_aborts_when_the_aligned_sample_is_too_short(tmp_path: Path) -> None:
    with _candle_db(tmp_path / "short.sqlite", {"2024-01-04": 100.0}):
        try:
            load_benchmark("SPY", _frame(_FRAME_DATES))
        except SystemExit as exc:
            assert "need at least two" in str(exc)
        else:
            raise AssertionError("a one-bar benchmark must abort")
