"""Tests for the bar-size vocabulary leaf (``src.intervals``)."""

from __future__ import annotations

import pytest

from src.intervals import (
    NATIVE_BAR,
    CandleBarError,
    bar_minutes,
    canonical_bar,
    is_finer_than_native,
    is_native,
    needs_resample,
    to_ibkr_bar,
)


def test_native_token_is_half_an_hour() -> None:
    assert NATIVE_BAR == "30m" and bar_minutes(NATIVE_BAR) == 30


@pytest.mark.parametrize(
    ("bar", "minutes"),
    [
        ("30m", 30),
        ("30min", 30),
        (" 30m ", 30),
        ("1h", 60),
        ("4h", 240),
        ("1d", 1440),
        ("1D", 1440),
        ("1w", 10080),
    ],
)
def test_bar_minutes_parses_every_spelling(bar: str, minutes: int) -> None:
    assert bar_minutes(bar) == minutes


@pytest.mark.parametrize("bar", ["", "h", "1", "1M", "1x", "0h", "-30m", "abc"])
def test_bar_minutes_rejects_non_bars(bar: str) -> None:
    assert bar_minutes(bar) is None


def test_classification_and_ibkr_translation() -> None:
    assert canonical_bar("30min") == "30m" and canonical_bar("60m") == "1h"
    assert canonical_bar("1D") == "1d" and canonical_bar("garbage") is None
    assert is_native("30m") and is_native("30min") and not is_native("1h")
    assert needs_resample("1h") and needs_resample("1d")
    assert not needs_resample(NATIVE_BAR) and not needs_resample("garbage")
    assert is_finer_than_native("5m") and is_finer_than_native("1m")
    assert not is_finer_than_native("30m") and not is_finer_than_native("garbage")
    assert to_ibkr_bar("30m") == "30min" and to_ibkr_bar("30min") == "30min"
    for bar in ("1h", "4h", "1d", "1w"):
        assert to_ibkr_bar(bar) == bar
    with pytest.raises(CandleBarError):
        to_ibkr_bar("garbage")
