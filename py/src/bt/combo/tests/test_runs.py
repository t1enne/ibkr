"""Benchmark alignment tests for ``src.bt.combo.runs.load_benchmark``.

Goal: prove the benchmark's daily returns are computed on the benchmark's own
daily grid before intersecting the legs' frame — so the first and last frame
dates keep their returns — while a date the benchmark did not trade is still
excluded (no forward-fill) and a too-short aligned sample still aborts.
Methodology: synthetic SPY daily closes served by a fake ``load_candles`` that
honours the requested ``[start, end]`` bounds (so the call's warm-up/tail pad is
what makes the prior-day and last-day candles visible); no DB or fixture file.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd
import pytest

from src.bt.combo import runs
from src.bt.combo.runs import load_benchmark

_FRAME_DATES = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])


def _loader(closes: dict[str, float]) -> Callable[..., pd.DataFrame]:
    """Fake ``load_candles`` over a fixed close series, clipped to [start, end]."""
    index = pd.DatetimeIndex([pd.Timestamp(day) for day in closes])
    fields = pd.DataFrame(
        {
            field: list(closes.values())
            for field in ("open", "high", "low", "close", "volume")
        },
        index=index,
    )
    # MultiIndex columns (symbol, field), like the real loader.
    full = pd.concat({"SPY": fields}, axis=1)

    def fake(
        symbols: list[str],
        start: pd.Timestamp,
        end: pd.Timestamp,
        bar: str,
        max_gap: pd.Timedelta | None = None,
    ) -> pd.DataFrame:
        assert symbols == ["SPY"]
        assert bar == "1d"
        return full.loc[(full.index >= start) & (full.index <= end)]

    return fake


def _frame(index: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame({"leg": range(len(index))}, index=index)


def test_first_and_last_frame_date_returns_survive_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: before the fix, the prior-day close was never loaded, so the
    first frame-date return was lost and the last frame date had no own close."""
    # 2024-01-01 is the warm-up day BEFORE the frame; 2024-01-04 is the last one.
    closes = {
        "2024-01-01": 100.0,
        "2024-01-02": 110.0,  # +10% from the warm-up close
        "2024-01-03": 115.5,  # +5%
        "2024-01-04": 117.81,  # +2%
    }
    monkeypatch.setattr(runs, "load_candles", _loader(closes))

    bench = load_benchmark("SPY", _frame(_FRAME_DATES))

    assert bench.returns.index[0] == _FRAME_DATES[0]
    assert bench.returns.index[-1] == _FRAME_DATES[-1]
    assert bench.returns.loc[_FRAME_DATES[0]] == pytest.approx(0.10)
    assert bench.returns.loc[_FRAME_DATES[-1]] == pytest.approx(0.02)
    assert len(bench.returns) == len(_FRAME_DATES)


def test_a_date_the_benchmark_did_not_trade_stays_excluded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Characterisation: no forward-fill; the missing session's return drops out."""
    dates = pd.to_datetime(
        ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]
    )
    closes = {
        "2024-01-01": 100.0,
        "2024-01-02": 110.0,
        # 2024-01-03 absent: the benchmark did not trade that day.
        "2024-01-04": 132.0,
        "2024-01-05": 145.2,
        "2024-01-08": 174.24,
    }
    monkeypatch.setattr(runs, "load_candles", _loader(closes))

    bench = load_benchmark("SPY", _frame(dates))

    assert dates[1] not in bench.returns.index
    assert pd.isna(bench.closes.loc[dates[1]])
    # The next traded day's return spans the missed session (no fill in between).
    assert bench.returns.loc[dates[3]] == pytest.approx(145.2 / 132.0 - 1.0)
    assert bench.returns.loc[dates[4]] == pytest.approx(174.24 / 145.2 - 1.0)


def test_aborts_when_the_aligned_sample_is_too_short(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Characterisation: fewer than two aligned returns still fail loud."""
    # Only the last frame date has a candle, so there is no return at all.
    closes = {"2024-01-04": 100.0}
    monkeypatch.setattr(runs, "load_candles", _loader(closes))

    with pytest.raises(SystemExit, match="need at least two"):
        load_benchmark("SPY", _frame(_FRAME_DATES))
