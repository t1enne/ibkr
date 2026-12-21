"""Tests for the bar-size vocabulary leaf (``src.intervals``).

Goal: one canonical token for the stored granularity, one parser for every bar
spelling in the repo, and a mandatory IBKR translation at the fetch boundary.

Methodology: table-driven over the tokens production can emit or be handed
(``"30m"``/``"30min"``/``"1h"``/``"4h"``/``"1d"``/``"1w"``), plus the negative
space a parser must reject (``"1M"`` is month-end to pandas, not minutes).
"""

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
    assert NATIVE_BAR == "30m"
    assert bar_minutes(NATIVE_BAR) == 30


@pytest.mark.parametrize(
    ("bar", "minutes"),
    [
        ("30m", 30),
        ("30min", 30),  # IBKR's spelling, accepted on input
        (" 30m ", 30),  # surrounding whitespace tolerated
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
    # "1M" is month-end in pandas: reading it as minutes would mis-size a read.
    assert bar_minutes(bar) is None


def test_canonical_bar_folds_the_ibkr_alias() -> None:
    assert canonical_bar("30min") == "30m"
    assert canonical_bar("30m") == "30m"
    assert canonical_bar("60m") == "1h"
    assert canonical_bar("1D") == "1d"
    assert canonical_bar("garbage") is None


def test_native_and_coarser_classification() -> None:
    assert is_native("30m")
    assert is_native("30min")
    assert not is_native("1h")
    assert needs_resample("1h")
    assert needs_resample("1d")
    assert not needs_resample(NATIVE_BAR)
    assert not needs_resample("garbage")


def test_finer_than_native_is_flagged_for_both_units() -> None:
    assert is_finer_than_native("5m")
    assert is_finer_than_native("1m")
    assert not is_finer_than_native("30m")
    assert not is_finer_than_native("1h")
    assert not is_finer_than_native("garbage")  # unparseable is not "finer"


def test_to_ibkr_bar_translates_only_the_minute_unit() -> None:
    # IBKR's ``m`` means month, so half an hour must be sent as "30min".
    assert to_ibkr_bar("30m") == "30min"
    assert to_ibkr_bar("30min") == "30min"
    assert to_ibkr_bar("1h") == "1h"
    assert to_ibkr_bar("4h") == "4h"
    assert to_ibkr_bar("1d") == "1d"
    assert to_ibkr_bar("1w") == "1w"


def test_to_ibkr_bar_raises_on_an_unparseable_bar() -> None:
    with pytest.raises(CandleBarError):
        to_ibkr_bar("garbage")
