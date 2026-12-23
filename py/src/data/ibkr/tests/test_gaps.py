"""Gap calculation logic — pure functions in candles.py."""

from __future__ import annotations

from datetime import UTC, date, datetime

from src.data.ibkr.candles import _merge_and_sort_gaps, calculate_gaps
from src.data.types import CandleWindow


def _win(start: datetime, end: datetime) -> CandleWindow:
    return CandleWindow(start, end)


def _gaps(
    window: CandleWindow,
    existing: tuple[int | None, int | None],
    today: date = date(2026, 6, 30),
) -> list[tuple[datetime, datetime]]:
    return calculate_gaps(window, existing, today)


_JAN1 = 1767225600000
_JUN1 = 1780272000000


def test_no_existing_full_coverage_and_backward():
    assert _gaps(_win(datetime(2026, 1, 1), datetime(2026, 6, 1)), (None, None)) == [
        (datetime(2026, 1, 1), datetime(2026, 6, 1))
    ]
    assert _gaps(_win(datetime(2026, 1, 1), datetime(2026, 6, 1)), (_JAN1, _JUN1)) == []
    backward = _gaps(_win(datetime(2025, 12, 1), datetime(2026, 6, 1)), (_JAN1, _JUN1))
    assert len(backward) == 1 and backward[0][0] == datetime(2025, 12, 1)


def test_forward_gap_covers_today_but_not_future_days():
    """Yesterday's close, run today: today's bar window IS owed; tomorrow is not."""
    newest = datetime(2026, 6, 8, 19, 0)
    ts = int(newest.replace(tzinfo=UTC).timestamp() * 1000)
    assert _gaps(
        _win(datetime(2026, 1, 1), datetime(2026, 6, 9, 12, 0)),
        (_JAN1, ts),
        date(2026, 6, 9),
    ) == [(newest, datetime(2026, 6, 9, 12, 0))]
    today_ts = int(datetime(2026, 6, 9, 15, 0, tzinfo=UTC).timestamp() * 1000)
    assert (
        _gaps(
            _win(datetime(2026, 1, 1), datetime(2026, 6, 10, 12, 0)),
            (_JAN1, today_ts),
            date(2026, 6, 9),
        )
        == []
    )


def test_forward_gap_weekend_filtered():
    jun5_fri_19 = datetime(2026, 6, 5, 19, 0)
    jun7_sun_10 = datetime(2026, 6, 7, 10, 0)
    newest_ts = int(jun5_fri_19.replace(tzinfo=UTC).timestamp() * 1000)
    assert (
        _gaps(
            _win(datetime(2026, 1, 1), jun7_sun_10),
            (_JAN1, newest_ts),
            date(2026, 6, 7),
        )
        == []
    )


def test_merge_overlapping_and_keep_disjoint():
    gaps = [
        (datetime(2026, 1, 1), datetime(2026, 1, 10)),
        (datetime(2026, 1, 5), datetime(2026, 1, 15)),
    ]
    assert _merge_and_sort_gaps(gaps) == [(datetime(2026, 1, 1), datetime(2026, 1, 15))]
    g1 = (datetime(2026, 1, 1), datetime(2026, 1, 5))
    g2 = (datetime(2026, 1, 10), datetime(2026, 1, 15))
    assert _merge_and_sort_gaps([g2, g1]) == [g1, g2]
