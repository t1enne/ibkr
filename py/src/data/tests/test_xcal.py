"""Calendar selection per market."""

from __future__ import annotations

from datetime import UTC, datetime

from src.data.xcal import (
    calendar_code,
    is_non_trading_day,
    next_session_open,
    venue_open_on,
)


def test_calendar_selection_and_fallback() -> None:
    assert calendar_code("BVME") == "XMIL"
    assert calendar_code("bvme") == "XMIL"
    assert calendar_code("IBIS") == "XETR"
    assert calendar_code(None) == "XNYS"
    assert calendar_code("SMART") == "XNYS"
    assert calendar_code("SOMEWHERE-ELSE") == "XNYS"


def test_holidays_differ_by_market() -> None:
    saturday = datetime(2026, 8, 15)
    assert is_non_trading_day(saturday, "BVME") and is_non_trading_day(saturday)
    easter_monday = datetime(2026, 4, 6)
    assert is_non_trading_day(easter_monday, "BVME")
    assert not is_non_trading_day(easter_monday)
    labour_day = datetime(2026, 5, 1)
    assert is_non_trading_day(labour_day, "BVME")
    assert not is_non_trading_day(labour_day)


def _utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


def test_venue_open_and_next_session_open() -> None:
    assert venue_open_on(_utc(2026, 12, 21, 15, 0), "SMART")
    assert not venue_open_on(_utc(2026, 12, 19, 0, 3), "SMART")
    assert not venue_open_on(_utc(2026, 12, 25, 15, 0))
    assert venue_open_on(_utc(2026, 11, 27, 17, 59), "SMART")
    assert not venue_open_on(_utc(2026, 11, 27, 18, 0), "SMART")
    assert not venue_open_on(_utc(2026, 4, 6, 15, 0), "BVME")
    assert next_session_open(_utc(2026, 12, 19, 0, 3), "SMART") == _utc(
        2026, 12, 21, 14, 30
    )
    assert next_session_open(_utc(2026, 11, 27, 18, 30), "SMART") == _utc(
        2026, 11, 30, 14, 30
    )
    assert venue_open_on(_utc(2099, 1, 5, 15, 0))
    assert not venue_open_on(_utc(2099, 1, 4, 15, 0))
    assert next_session_open(_utc(2099, 1, 4, 15, 0)) == _utc(2099, 1, 5, 14, 30)
