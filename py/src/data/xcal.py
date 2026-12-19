"""Trading calendars per market, via ``exchange_calendars``.

Lazy-loaded — costs nothing if unused. The calendar answers one question in this
repo: does this date owe bars? A holiday must not be reported as a data gap, and
a universe that spans venues needs each venue's own holiday set rather than the
New York one.

A market is named by IBKR's exchange code (the ``symbol.market`` column, or a
universe's ``exchange``). The mapping to ``exchange_calendars`` codes lives with
the rest of the venue vocabulary in :mod:`src.data.venue`, which this module
re-exports so existing imports keep working. An unmapped market falls back to
:data:`DEFAULT_CALENDAR` — the historical US behaviour, never a guess.
"""

from __future__ import annotations

from datetime import datetime
from functools import cache
from typing import TYPE_CHECKING, cast

import pandas as pd

from src.data.venue import DEFAULT_CALENDAR, MARKET_CALENDARS, calendar_code

if TYPE_CHECKING:
    from exchange_calendars import ExchangeCalendar

__all__ = [
    "DEFAULT_CALENDAR",
    "MARKET_CALENDARS",
    "calendar_code",
    "get_xcal",
    "is_non_trading_day",
    "next_session_open",
    "venue_open_on",
]


@cache
def get_xcal(market: str | None = None) -> ExchangeCalendar:
    """Return the cached calendar for *market*, loading it on first call.

    One calendar per market, so a mixed universe never pays a second load for a
    market it has already seen.
    """
    import exchange_calendars as xcals

    return xcals.get_calendar(calendar_code(market))


def _utc(ts: datetime) -> pd.Timestamp:
    """*ts* as an aware UTC timestamp (a naive value is taken as UTC)."""
    moment = pd.Timestamp(ts)
    if moment.tzinfo is None:
        return cast("pd.Timestamp", moment.tz_localize("UTC"))
    return moment.tz_convert("UTC")


def is_non_trading_day(d: datetime, market: str | None = None) -> bool:
    """True when *d* is a weekend or a holiday on *market*'s calendar.

    Falls back to a weekday-only check for dates outside a calendar's range
    (``exchange_calendars`` typically covers a few years forward).
    """
    if d.weekday() >= 5:
        return True
    try:
        return not get_xcal(market).is_session(d.strftime("%Y-%m-%d"))
    except Exception:  # noqa: BLE001  # no calendar for the venue -> not a session day
        return False


def venue_open_on(ts: datetime, market: str | None = None) -> bool:
    """Whether *market* is in session at *ts* (early closes included).

    Falls back to the weekday rule for dates outside the calendar's range.
    """
    moment = _utc(ts)
    try:
        return bool(get_xcal(market).is_open_on_minute(moment))
    except Exception:  # noqa: BLE001  # out-of-range date -> weekday fallback
        return moment.weekday() < 5


def next_session_open(ts: datetime, market: str | None = None) -> datetime:
    """The next session open strictly after *ts*, aware UTC.

    Falls back to the next weekday's default open (14:30 UTC) for dates outside
    the calendar's range; a caller always re-checks ``venue_open_on`` at wake.
    """
    moment = _utc(ts)
    try:
        return get_xcal(market).next_open(moment).tz_convert("UTC").to_pydatetime()
    except Exception:  # noqa: BLE001  # out-of-range date -> weekday fallback
        return _fallback_next_open(moment).to_pydatetime()


def _fallback_next_open(moment: pd.Timestamp) -> pd.Timestamp:
    """Next weekday at 14:30 UTC after *moment* (weekday-only fallback)."""
    day = moment.tz_localize(None).normalize()
    for _ in range(8):
        candidate = day.tz_localize("UTC") + pd.Timedelta(hours=14, minutes=30)
        if day.weekday() < 5 and candidate > moment:
            return cast("pd.Timestamp", candidate)
        day += pd.Timedelta(days=1)
    return cast("pd.Timestamp", moment + pd.Timedelta(days=1))
