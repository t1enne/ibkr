"""Shared fixtures for the ``bt combo`` tests: the canonical synthetic inputs.

Goal: one source for the daily grid, the window and the synthetic curves the
build and payload tests both feed into the pure builders, so a change to the
sample cannot drift between them.
Methodology: fixed series only — no I/O, no DB, no subprocess. The benchmark
carries one non-trading date, like the real DB path.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date

import pandas as pd
import pytest

from src.bt.combo.pure import to_daily
from src.bt.combo.types import Benchmark, Clamp, Leg

#: The synthetic daily grid every fixture curve is indexed on.
_DATES = pd.to_datetime(
    ["2023-12-28", "2023-12-29", "2024-01-02", "2024-01-03", "2024-01-04"]
)
#: The window that grid spans.
_CLAMP = Clamp(start=date(2023, 12, 28), end=date(2024, 1, 4), moved=False)


def _leg(label: str, values: list[float]) -> Leg:
    """A leg curve on the fixed daily grid, asked for the fixture's own window."""
    curve = pd.Series(values, index=_DATES, dtype=float)
    return Leg(label, curve, "as-reported", (_CLAMP.start, _CLAMP.end))


def _bench(symbol: str, frame: pd.DataFrame) -> Benchmark:
    """A benchmark with one non-trading date, mirroring ``load_benchmark``."""
    raw = to_daily(
        pd.Series(
            [100.0, 110.0, 121.0, 133.1],
            index=pd.to_datetime(
                ["2023-12-27", "2023-12-28", "2023-12-29", "2024-01-04"]
            ),
            dtype=float,
        )
    )
    closes = raw.reindex(frame.index)
    returns = raw.pct_change().reindex(frame.index).dropna()
    return Benchmark(symbol, closes, returns)


@pytest.fixture
def clamp() -> Clamp:
    """The window the fixture grid spans."""
    return _CLAMP


@pytest.fixture
def legs_dates() -> pd.DatetimeIndex:
    """The fixture's daily grid, so tests can name its days by position."""
    return _DATES


@pytest.fixture
def make_leg() -> Callable[[str, list[float]], Leg]:
    """Leg builder: ``(label, values)`` over the fixture grid."""
    return _leg


@pytest.fixture
def make_bench() -> Callable[[str, pd.DataFrame], Benchmark]:
    """Benchmark builder: ``(symbol, frame)`` with one non-trading date.

    Closes are reindexed onto the legs' frame (NaN on the day it did not trade)
    and returns are taken on the benchmark's OWN grid, then intersected.
    """
    return _bench
