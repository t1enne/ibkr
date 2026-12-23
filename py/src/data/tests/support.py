"""Env-var isolation helper for the data tests (real env, no mock fixtures)."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd


@contextmanager
def env_vars(**values: str) -> Generator[None]:
    """Set environment variables for the block and restore them afterwards."""
    previous = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


COLS = ("ticker", "timestamp", "open", "high", "low", "close", "volume")


def write_candle_db(path: Path, rows: list[tuple[object, ...]]) -> None:
    """Create the frozen ``candle`` table at *path* and insert *rows* into it."""
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE candle ("
        "ticker TEXT, timestamp INTEGER, open REAL, high REAL, "
        "low REAL, close REAL, volume REAL)"
    )
    con.executemany(
        f"INSERT INTO candle ({', '.join(COLS)}) VALUES ({', '.join('?' * len(COLS))})",
        rows,
    )
    con.commit()
    con.close()


def ohlcv_frame(index: pd.DatetimeIndex) -> pd.DataFrame:
    """A synthetic OHLCV frame on *index*: open=10+i, close=10.5+i, volume=100*(i+1)."""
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
