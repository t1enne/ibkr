"""Tests for the 30min hole detector's pure rule (scripts/patch_candle_holes.py)."""

from __future__ import annotations

import importlib.util
import sys
from datetime import date
from pathlib import Path
from types import ModuleType

SCRIPT = Path(__file__).resolve().parents[1] / "patch_candle_holes.py"

#: Weekdays to set stable weekday modes; 01-15 is the shared hole, 01-16 an
#: isolated short ticker, 01-20 an early close, 01-23 each latest day.
_WEEKDAYS = [date(2020, 1, d) for d in range(2, 24) if date(2020, 1, d).weekday() < 5]


def _load() -> ModuleType:
    """Load the script by path without running its CLI."""
    spec = importlib.util.spec_from_file_location("_patch_holes", SCRIPT)
    assert spec is not None, SCRIPT
    assert spec.loader is not None, SCRIPT
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name or "_patch_holes"] = module
    spec.loader.exec_module(module)
    return module


mod = _load()


def _counts() -> list[tuple[str, date, int]]:
    """Build the synthetic counts described by the module docstring."""
    hole, isolated = date(2020, 1, 15), date(2020, 1, 16)
    early, latest = date(2020, 1, 20), date(2020, 1, 23)
    rows: list[tuple[str, date, int]] = []
    for ticker in [f"T{i:02d}" for i in range(25)]:
        for day in _WEEKDAYS:
            bars = 13
            if day == hole:
                bars = 11 if ticker == "T24" else 12
            elif day == early:
                bars = 7
            elif (day == isolated and ticker == "T00") or day == latest:
                bars = 12
            rows.append((ticker, day, bars))
    # Non-US series: 17-bar session, short by one on the US hole day.
    for day in _WEEKDAYS:
        rows.append(("Z17", day, 16 if day == hole else 17))
    # Listed after the hole date: no rows before 2020-01-16.
    rows.extend(("NEW", day, 13) for day in _WEEKDAYS if day >= isolated)
    return rows


def test_detects_only_shared_us_one_bar_holes() -> None:
    holes = mod._detect_holes(_counts(), frozenset({date(2020, 1, 20)}))
    ticks = [hole.ticker for hole in holes]
    assert ticks == [f"T{i:02d}" for i in range(24)]
    assert {hole.day for hole in holes} == {date(2020, 1, 15)}
    assert all(hole.bars == 12 and hole.expected == 13 for hole in holes)


def test_live_data_db_needs_explicit_opt_in(tmp_path: Path) -> None:
    """The guard refuses the live data db unless --allow-live; the live book
    (book state, not candles) is refused either way."""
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
