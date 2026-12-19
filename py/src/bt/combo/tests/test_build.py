"""Data-build tests for ``src.bt.combo.build``.

Goal: guard the normalised returns frame and the tables built from it — the ONE
label resolution (a leg called SPY must push the benchmark to SPY_2, not collide),
the canonical leg -> blend -> benchmark column order, the benchmark's non-trading
dates staying NaN without dropping the legs' rows, and the membership of the
per-year/monthly/corr tables (first blend only, no blends in corr). Numbers are
checked against the same ``stats``/sum arithmetic computed independently here.
Methodology: fixed synthetic legs and a synthetic benchmark served straight into
the pure builders; no I/O, no DB, no rendering.
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from src.bt.combo.build import (
    build_combo,
    leg_frame,
    performance_table,
    period_members,
    resolve_labels,
    returns_frame,
)
from src.bt.combo.pure import blend_returns, stats, to_daily
from src.bt.combo.types import Benchmark, Clamp, Leg

_DATES = pd.to_datetime(
    ["2023-12-28", "2023-12-29", "2024-01-02", "2024-01-03", "2024-01-04"]
)
_CLAMP = Clamp(start=date(2023, 12, 28), end=date(2024, 1, 4), moved=False)


def _leg(label: str, values: list[float]) -> Leg:
    curve = pd.Series(values, index=_DATES, dtype=float)
    return Leg(label, curve, "as-reported", (_CLAMP.start, _CLAMP.end))


def _legs() -> list[Leg]:
    """Two legs: A compounds +10% then stalls, B is flat then +10% twice."""
    return [
        _leg("A", [100.0, 110.0, 121.0, 121.0, 133.1]),
        _leg("B", [100.0, 100.0, 100.0, 110.0, 110.0]),
    ]


def _bench(symbol: str, frame: pd.DataFrame) -> Benchmark:
    """Benchmark with one non-trading date (2024-01-02 missing), like the DB path.

    Mirrors ``load_benchmark``: closes reindexed onto the frame (NaN on the day
    it did not trade) and returns taken on its OWN grid, then intersected.
    """
    raw = to_daily(
        pd.Series(
            [100.0, 110.0, 121.0, 133.1],
            index=pd.to_datetime(
                ["2023-12-27", "2023-12-28", "2023-12-29", "2024-01-04"]
            ),
            dtype=float,
        )
    )
    closes = raw.reindex(frame.index)
    returns = raw.pct_change().reindex(frame.index).dropna()
    return Benchmark(symbol, closes, returns)


def _frame() -> pd.DataFrame:
    legs = _legs()
    labels = resolve_labels(legs, [(0.5, 0.5)], "SPY")
    return leg_frame(legs, labels.legs, _CLAMP)


def _legs_spy() -> list[Leg]:
    return [_leg("SPY", [1.0, 1.1, 1.2, 1.3, 1.4]), _leg("SPY", [1.0] * 5)]


def test_resolve_labels_dedupes_legs_blends_and_benchmark_in_one_pass() -> None:
    """A leg already called SPY takes the bare name; the benchmark is pushed last."""
    labels = resolve_labels(_legs_spy(), [(0.5, 0.5)], "SPY")
    assert labels.legs == ("SPY", "SPY_2")
    assert labels.blends == ("blend 50%/50%",)
    assert labels.bench == "SPY_3"


def test_returns_frame_is_legs_then_blends_then_benchmark() -> None:
    frame = _frame()
    labels = resolve_labels(_legs(), [(0.5, 0.5), (1.0, 0.0)], "SPY")
    bench = _bench("SPY", frame)
    returns = returns_frame(frame, labels, [(0.5, 0.5), (1.0, 0.0)], bench)
    assert tuple(returns.columns) == (
        "A",
        "B",
        "blend 50%/50%",
        "blend 100%/0%",
        "SPY",
    )
    blend = blend_returns(frame.pct_change().dropna(), (0.5, 0.5))
    assert returns["blend 50%/50%"].dropna().tolist() == pytest.approx(blend.tolist())


def test_benchmark_keeps_its_first_date_return_while_the_legs_stay_nan() -> None:
    """2023-12-28 has a benchmark return but no leg return: no cross-column dropna."""
    frame = _frame()
    labels = resolve_labels(_legs(), [(0.5, 0.5)], "SPY")
    bench = _bench("SPY", frame)
    returns = returns_frame(frame, labels, [(0.5, 0.5)], bench)
    assert returns.index[0] == _DATES[0]
    assert returns.loc[_DATES[0], "SPY"] == pytest.approx(0.10)
    assert pd.isna(returns.loc[_DATES[0], "A"])
    # The benchmark's non-trading date stays NaN instead of dropping the row.
    assert pd.isna(returns.loc[_DATES[2], "SPY"])
    assert returns.loc[_DATES[2], "A"] == pytest.approx(0.10)


def test_performance_numeric_columns_ignore_the_benchmark_nan_dates() -> None:
    """A leg's row is its own ``stats`` — a benchmark holiday cannot move it."""
    frame = _frame()
    labels = resolve_labels(_legs(), [(0.5, 0.5)], "SPY")
    bench = _bench("SPY", frame)
    returns = returns_frame(frame, labels, [(0.5, 0.5)], bench)
    perf = performance_table(returns, labels, bench)
    own = frame.pct_change().dropna()["A"]
    expected = stats(own)
    assert perf.loc["A 100%", "SR"] == pytest.approx(expected["SR"])
    assert perf.loc["A 100%", "Tot"] == pytest.approx(expected["Tot"])
    assert perf.loc["A 100%", "Vol"] == pytest.approx(expected["Vol"])
    assert perf.index[-1] == "SPY 100%"
    assert perf.loc["SPY 100%", "Beta"] == 1.0
    assert perf.loc["SPY 100%", "Corr"] == 1.0
    blend = blend_returns(frame.pct_change().dropna(), (0.5, 0.5))
    assert perf.loc["blend 50%/50%", "Tot"] == pytest.approx(stats(blend)["Tot"])


def test_period_tables_show_only_the_first_blend_and_the_benchmark() -> None:
    weights = [(0.5, 0.5), (1.0, 0.0)]
    legs = _legs()
    labels = resolve_labels(legs, weights, "SPY")
    frame = leg_frame(legs, labels.legs, _CLAMP)
    bench = _bench("SPY", frame)
    data = build_combo(frame, _CLAMP, weights, bench, labels, clipped=False)
    members = period_members(labels)
    assert [display for _, display in members] == ["A", "B", "blend", "SPY"]
    assert members[2][0] == labels.blends[0]
    assert data.monthly.columns.tolist() == ["A", "B", "blend", "SPY"]
    assert list(data.per_year.columns.get_level_values(0).unique()) == [
        "A",
        "B",
        "blend",
        "SPY",
    ]
    # Corr covers the legs and the benchmark, never a blend.
    assert list(data.corr.columns) == ["A", "B", "SPY"]
    assert list(data.corr.index) == ["A", "B", "SPY"]


def test_per_year_row_holds_each_members_sr_and_plain_return_per_year() -> None:
    legs = _legs()
    labels = resolve_labels(legs, [(0.5, 0.5)], "SPY")
    frame = leg_frame(legs, labels.legs, _CLAMP)
    bench = _bench("SPY", frame)
    data = build_combo(frame, _CLAMP, [(0.5, 0.5)], bench, labels, clipped=False)
    years = list(data.per_year.index)
    assert years == [2023, 2024]
    own = frame.pct_change().dropna()["A"]
    in_2024 = own[own.index.year == 2024]
    assert data.per_year.loc[2024, ("A", "SR")] == pytest.approx(stats(in_2024)["SR"])
    assert data.per_year.loc[2024, ("A", "Ret")] == pytest.approx(float(in_2024.sum()))
    assert data.per_year.loc[2024, ("A", "Ret")] == pytest.approx(
        float((1.10 * 1.0 - 1.0) + (133.1 / 121.0 - 1.0))
    )


def test_monthly_sums_each_columns_own_days_plainly() -> None:
    legs = _legs()
    labels = resolve_labels(legs, [(0.5, 0.5)], "SPY")
    frame = leg_frame(legs, labels.legs, _CLAMP)
    bench = _bench("SPY", frame)
    data = build_combo(frame, _CLAMP, [(0.5, 0.5)], bench, labels, clipped=False)
    assert [str(period) for period in data.monthly.index] == ["2023-12", "2024-01"]
    own = frame.pct_change().dropna()["A"]
    dec = own[own.index.month == 12]
    assert data.monthly["A"].iloc[0] == pytest.approx(float(dec.sum()))
