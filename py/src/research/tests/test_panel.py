"""Unit tests for pure panel window selection (no DB needed)."""

from __future__ import annotations

from datetime import timedelta

import pandas as pd

from src.research.panel import MemberSpan, select_full_history


def _span(ticker: str, days_after_epoch: int, n_rows: int) -> MemberSpan:
    start = pd.Timestamp("2019-11-01") + timedelta(days=days_after_epoch)
    assert isinstance(start, pd.Timestamp)
    return MemberSpan(ticker, start, start + timedelta(days=2500), n_rows)


def test_founding_cohort_kept_late_start_dropped() -> None:
    """Members starting near the founding date are kept; a very late IPO is not."""
    offsets = {"ALNY": 0, "AMGN": 8, "BIIB": 0, "VRTX": 20, "LLY": 0, "REGN": 20}
    spans = {t: _span(t, d, 900) for t, d in offsets.items()}
    # A member whose history begins ~7 years late (recent IPO / partial sync).
    spans["AZN"] = _span("AZN", days_after_epoch=2400, n_rows=700)
    kept, dropped = select_full_history(spans)
    assert "AZN" in dropped
    assert "ALNY" in kept and "VRTX" in kept
    assert len(kept) == len(offsets)


def test_below_min_rows_is_dropped() -> None:
    """A founding-date member with too few rows is treated as unusable."""
    spans = {t: _span(t, d, 900) for t, d in {"A": 0, "B": 1, "C": 2}.items()}
    spans["TINY"] = _span("TINY", 0, 40)
    kept, dropped = select_full_history(spans, min_rows=50)
    assert set(kept) == {"A", "B", "C"}
    assert "TINY" in dropped


def test_single_member_and_uniform_late_pair_are_kept() -> None:
    kept, dropped = select_full_history({"SOLO": _span("SOLO", 0, 900)})
    assert kept == ("SOLO",)
    assert dropped == ()
    uniform = {"U": _span("U", 2000, 450), "V": _span("V", 2000, 450)}
    assert select_full_history(uniform) == (("U", "V"), ())
