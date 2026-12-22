"""Tests for the 30min hole detector's pure rule (scripts/patch_candle_holes.py).

The detector is exercised on synthetic (ticker, day, bars) counts: a globally
shared one-bar-short day is flagged, while isolated short days, early closes,
larger deficits, non-US session lengths, the latest day and tickers with no
rows on the date are not.
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import date
from pathlib import Path
from types import ModuleType

SCRIPT = Path(__file__).resolve().parents[1] / "patch_candle_holes.py"


def _load() -> ModuleType:
    """Load the script by path without running its CLI."""
    name = "_patch_holes"
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    assert spec is not None, SCRIPT
    assert spec.loader is not None, SCRIPT
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _weekdays() -> list[date]:
    """The synthetic calendar: enough weekdays to set stable weekday modes."""
    return [
        date(2020, 1, 2),  # Thu
        date(2020, 1, 3),  # Fri
        date(2020, 1, 6),  # Mon
        date(2020, 1, 7),  # Tue
        date(2020, 1, 8),  # Wed
        date(2020, 1, 9),  # Thu
        date(2020, 1, 10),  # Fri
        date(2020, 1, 13),  # Mon
        date(2020, 1, 14),  # Tue
        date(2020, 1, 15),  # Wed — the shared hole day
        date(2020, 1, 16),  # Thu — one isolated short ticker
        date(2020, 1, 17),  # Fri
        date(2020, 1, 20),  # Mon — early close
        date(2020, 1, 21),  # Tue
        date(2020, 1, 22),  # Wed
        date(2020, 1, 23),  # Thu — each ticker's latest day
    ]


def _counts() -> list[tuple[str, date, int]]:
    """Build the synthetic counts described by the module docstring."""
    hole = date(2020, 1, 15)
    isolated = date(2020, 1, 16)
    early = date(2020, 1, 20)
    latest = date(2020, 1, 23)
    us = [f"T{i:02d}" for i in range(25)]
    rows: list[tuple[str, date, int]] = []
    for ticker in us:
        for day in _weekdays():
            bars = 13
            if day == hole:
                bars = 11 if ticker == "T24" else 12
            elif day == early:
                bars = 7
            elif (day == isolated and ticker == "T00") or day == latest:
                bars = 12
            rows.append((ticker, day, bars))
    # Non-US series: 17-bar session, short by one on the US hole day.
    for day in _weekdays():
        rows.append(("Z17", day, 16 if day == hole else 17))
    # Listed after the hole date: no rows before 2020-01-16.
    for day in _weekdays():
        if day >= isolated:
            rows.append(("NEW", day, 13))
    return rows


def test_detects_only_shared_us_one_bar_holes() -> None:
    mod = _load()
    holes = mod._detect_holes(_counts(), frozenset({date(2020, 1, 20)}))
    ticks = [hole.ticker for hole in holes]
    assert ticks == [f"T{i:02d}" for i in range(24)]
    assert {hole.day for hole in holes} == {date(2020, 1, 15)}
    assert all(hole.bars == 12 and hole.expected == 13 for hole in holes)


def test_live_data_db_needs_explicit_opt_in(tmp_path: Path) -> None:
    """The guard must refuse the live data db unless --allow-live was passed.

    The live book is refused either way: it holds book state, not candles.
    """
    mod = _load()
    data = tmp_path / "ibkr.db"
    book = tmp_path / "live.db"
    data.write_bytes(b"")
    book.write_bytes(b"")
    live = mod._LivePaths(data=data, book=book)

    for target, allow_live, refused in (
        (data, False, True),
        (data, True, False),
        (book, False, True),
        (book, True, True),
    ):
        if refused:
            try:
                mod._guard_target(target, live, allow_live)
            except mod.GuardError:
                continue
            raise AssertionError(f"guard allowed {target.name} allow_live={allow_live}")
        mod._guard_target(target, live, allow_live)
