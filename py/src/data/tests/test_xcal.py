"""Calendar selection per market.

The regression these pin: an Italian listing measured against the New York
calendar reports every Italian holiday as a data gap.
"""

from __future__ import annotations

from datetime import UTC, datetime

from src.data.xcal import (
    calendar_code,
    is_non_trading_day,
    next_session_open,
    venue_open_on,
)


def test_known_market_maps_to_its_calendar():
    assert calendar_code("BVME") == "XMIL"
    assert calendar_code("bvme") == "XMIL"
    assert calendar_code("IBIS") == "XETR"


def test_us_and_unknown_markets_fall_back_to_new_york():
    assert calendar_code(None) == "XNYS"
    assert calendar_code("SMART") == "XNYS"
    assert calendar_code("SOMEWHERE-ELSE") == "XNYS"


def test_weekend_is_non_trading_on_every_market():
    saturday = datetime(2026, 8, 15)
    assert is_non_trading_day(saturday, "BVME")
    assert is_non_trading_day(saturday)


def test_italian_holiday_is_a_trading_day_in_new_york():
    # Easter Monday 2026: Borsa Italiana closed, NYSE open.
    easter_monday = datetime(2026, 4, 6)
    assert is_non_trading_day(easter_monday, "BVME")
    assert not is_non_trading_day(easter_monday)


def test_labour_day_is_a_borsa_italiana_holiday():
    labour_day = datetime(2026, 5, 1)
    assert is_non_trading_day(labour_day, "BVME")
    assert not is_non_trading_day(labour_day)


def _utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


def test_venue_open_on_open_and_closed():
    assert venue_open_on(_utc(2026, 12, 21, 15, 0), "SMART")
    assert not venue_open_on(_utc(2026, 12, 19, 0, 3), "SMART")
    assert not venue_open_on(_utc(2026, 12, 19, 0, 3))


def test_venue_open_on_weekend_and_holiday():
    assert not venue_open_on(_utc(2026, 12, 19, 15, 0))  # Saturday
    assert not venue_open_on(_utc(2026, 12, 25, 15, 0))  # Christmas Friday


def test_venue_open_on_early_close():
    assert venue_open_on(_utc(2026, 11, 27, 17, 59), "SMART")
    assert not venue_open_on(_utc(2026, 11, 27, 18, 0), "SMART")


def test_venue_open_on_uses_each_markets_own_calendar():
    ts = _utc(2026, 4, 6, 15, 0)  # Easter Monday: NYSE open, Borsa Italiana closed
    assert venue_open_on(ts, "SMART")
    assert not venue_open_on(ts, "BVME")


def test_next_session_open_from_weekend_and_early_close():
    assert next_session_open(_utc(2026, 12, 19, 0, 3), "SMART") == _utc(
        2026, 12, 21, 14, 30
    )
    assert next_session_open(_utc(2026, 11, 27, 18, 30), "SMART") == _utc(
        2026, 11, 30, 14, 30
    )


def test_calendar_out_of_range_falls_back_to_weekdays():
    assert venue_open_on(_utc(2099, 1, 5, 15, 0))  # Monday
    assert not venue_open_on(_utc(2099, 1, 4, 15, 0))  # Sunday
    assert next_session_open(_utc(2099, 1, 4, 15, 0)) == _utc(2099, 1, 5, 14, 30)
