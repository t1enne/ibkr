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

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import pandas as pd
import pytest

from src.bt.combo.build import (
    BuildInputs,
    ComboData,
    Labels,
    build_combo,
    leg_frame,
    performance_table,
    period_members,
    resolve_labels,
    returns_frame,
)
from src.bt.combo.pure import blend_returns, stats
from src.bt.combo.types import MONTH_SPECS, Benchmark, Clamp, Leg

type LegFn = Callable[[str, list[float]], Leg]
type BenchFn = Callable[[str, pd.DataFrame], Benchmark]


def _legs(make_leg: LegFn) -> list[Leg]:
    """Two legs: A compounds +10% then stalls, B is flat then +10% twice."""
    return [
        make_leg("A", [100.0, 110.0, 121.0, 121.0, 133.1]),
        make_leg("B", [100.0, 100.0, 100.0, 110.0, 110.0]),
    ]


def _label_set(make_leg: LegFn, weights: Sequence[tuple[float, ...]]) -> Labels:
    """Resolved labels for the fixture legs, with the benchmark symbol."""
    return resolve_labels(_legs(make_leg), weights, "SPY")


def _frame(make_leg: LegFn, clamp: Clamp) -> pd.DataFrame:
    legs = _legs(make_leg)
    labels = resolve_labels(legs, [(0.5, 0.5)], "SPY")
    return leg_frame(legs, labels.legs, clamp)


@dataclass(frozen=True)
class _Kit:
    """The three shared fixtures bundled so tests take one parameter."""

    make_leg: LegFn
    make_bench: BenchFn
    clamp: Clamp


@pytest.fixture
def kit(make_leg: LegFn, make_bench: BenchFn, clamp: Clamp) -> _Kit:
    return _Kit(make_leg=make_leg, make_bench=make_bench, clamp=clamp)


def _inputs(
    kit: _Kit,
    weights: Sequence[tuple[float, ...]],
) -> tuple[pd.DataFrame, BuildInputs]:
    """The aligned leg frame plus the payload every builder consumes."""
    legs = _legs(kit.make_leg)
    labels = resolve_labels(legs, weights, "SPY")
    frame = leg_frame(legs, labels.legs, kit.clamp)
    return frame, BuildInputs(
        frame=frame,
        clamp=kit.clamp,
        labels=labels,
        weights=tuple(weights),
        bench=kit.make_bench("SPY", frame),
    )


def _built(
    kit: _Kit,
    weights: Sequence[tuple[float, ...]],
) -> tuple[pd.DataFrame, ComboData]:
    """The common frame and every built table over the fixture legs."""
    frame, inputs = _inputs(kit, weights)
    return frame, build_combo(inputs)


def test_resolve_labels_dedupes_legs_blends_and_benchmark_in_one_pass(
    make_leg: LegFn,
) -> None:
    """A leg already called SPY takes the bare name; the benchmark is pushed last."""
    legs = [
        make_leg("SPY", [1.0, 1.1, 1.2, 1.3, 1.4]),
        make_leg("SPY", [1.0] * 5),
    ]
    labels = resolve_labels(legs, [(0.5, 0.5)], "SPY")
    assert labels.legs == ("SPY", "SPY_2")
    assert labels.blends == ("blend 50%/50%",)
    assert labels.bench == "SPY_3"


def test_returns_frame_is_legs_then_blends_then_benchmark(kit: _Kit) -> None:
    frame = _frame(kit.make_leg, kit.clamp)
    weights = [(0.5, 0.5), (1.0, 0.0)]
    labels = _label_set(kit.make_leg, weights)
    returns = returns_frame(
        BuildInputs(
            frame=frame,
            clamp=kit.clamp,
            labels=labels,
            weights=tuple(weights),
            bench=kit.make_bench("SPY", frame),
        )
    )
    assert tuple(returns.columns) == (
        "A",
        "B",
        "blend 50%/50%",
        "blend 100%/0%",
        "SPY",
    )
    blend = blend_returns(frame.pct_change().dropna(), (0.5, 0.5))
    assert returns["blend 50%/50%"].dropna().tolist() == pytest.approx(blend.tolist())


def test_benchmark_keeps_its_first_date_return_while_the_legs_stay_nan(
    kit: _Kit, legs_dates: pd.DatetimeIndex
) -> None:
    """The first date has a benchmark return but no leg return: no cross-column dropna."""
    frame = _frame(kit.make_leg, kit.clamp)
    labels = _label_set(kit.make_leg, [(0.5, 0.5)])
    returns = returns_frame(
        BuildInputs(
            frame=frame,
            clamp=kit.clamp,
            labels=labels,
            weights=((0.5, 0.5),),
            bench=kit.make_bench("SPY", frame),
        )
    )
    assert returns.index[0] == legs_dates[0]
    assert returns.loc[legs_dates[0], "SPY"] == pytest.approx(0.10)
    assert pd.isna(returns.loc[legs_dates[0], "A"])
    # The benchmark's non-trading date stays NaN instead of dropping the row.
    assert pd.isna(returns.loc[legs_dates[2], "SPY"])
    assert returns.loc[legs_dates[2], "A"] == pytest.approx(0.10)


def test_performance_numeric_columns_ignore_the_benchmark_nan_dates(
    kit: _Kit,
) -> None:
    """A leg's row is its own ``stats`` — a benchmark holiday cannot move it."""
    frame = _frame(kit.make_leg, kit.clamp)
    labels = _label_set(kit.make_leg, [(0.5, 0.5)])
    bench = kit.make_bench("SPY", frame)
    returns = returns_frame(
        BuildInputs(
            frame=frame,
            clamp=kit.clamp,
            labels=labels,
            weights=((0.5, 0.5),),
            bench=bench,
        )
    )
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


def test_period_tables_show_only_the_first_blend_and_the_benchmark(
    kit: _Kit,
) -> None:
    weights = [(0.5, 0.5), (1.0, 0.0)]
    _, data = _built(kit, weights)
    labels = _label_set(kit.make_leg, weights)
    members = period_members(labels)
    assert [display for _, display in members] == ["A", "B", "blend", "SPY"]
    assert members[2][0] == labels.blends[0]
    assert data.monthly.columns.tolist() == [
        (display, spec.label)
        for display in ["A", "B", "blend", "SPY"]
        for spec in MONTH_SPECS
    ]
    assert list(data.per_year.columns.get_level_values(0).unique()) == [
        "A",
        "B",
        "blend",
        "SPY",
    ]
    # Corr covers the legs and the benchmark, never a blend.
    assert list(data.corr.columns) == ["A", "B", "SPY"]
    assert list(data.corr.index) == ["A", "B", "SPY"]


def test_single_leg_build_has_no_blend_members(kit: _Kit) -> None:
    """One leg: no weights -> no blend row, column, member or corr entry."""
    legs = [kit.make_leg("A", [100.0, 110.0, 121.0, 121.0, 133.1])]
    weights: list[tuple[float, ...]] = []
    labels = resolve_labels(legs, weights, "SPY")
    assert labels == Labels(legs=("A",), blends=(), bench="SPY")
    frame = leg_frame(legs, labels.legs, kit.clamp)
    data = build_combo(
        BuildInputs(
            frame=frame,
            clamp=kit.clamp,
            labels=labels,
            weights=(),
            bench=kit.make_bench("SPY", frame),
        )
    )
    assert data.row_kinds == ("leg", "benchmark")
    assert list(data.performance.index) == ["A 100%", "SPY 100%"]
    assert [name for name, _ in period_members(labels)] == ["A", "SPY"]
    assert data.monthly.columns.tolist() == [
        (display, spec.label) for display in ["A", "SPY"] for spec in MONTH_SPECS
    ]
    assert list(data.per_year.columns.get_level_values(0).unique()) == ["A", "SPY"]
    assert list(data.corr.columns) == ["A", "SPY"]


def test_per_year_row_holds_each_members_sr_and_plain_return_per_year(
    kit: _Kit,
) -> None:
    frame, data = _built(kit, [(0.5, 0.5)])
    assert list(data.per_year.index) == [2023, 2024]
    own = frame.pct_change().dropna()["A"]
    in_2024 = own[own.index.year == 2024]
    assert data.per_year.loc[2024, ("A", "SR")] == pytest.approx(stats(in_2024)["SR"])
    assert data.per_year.loc[2024, ("A", "Ret")] == pytest.approx(float(in_2024.sum()))
    assert data.per_year.loc[2024, ("A", "Ret")] == pytest.approx(
        float((1.10 * 1.0 - 1.0) + (133.1 / 121.0 - 1.0))
    )


def test_monthly_sums_each_columns_own_days_plainly(kit: _Kit) -> None:
    frame, data = _built(kit, [(0.5, 0.5)])
    assert [str(period) for period in data.monthly.index] == ["2023-12", "2024-01"]
    own = frame.pct_change().dropna()["A"]
    dec = own[own.index.month == 12]
    assert data.monthly.loc["2023-12", ("A", "Ret")] == pytest.approx(float(dec.sum()))


def test_monthly_table_pairs_return_and_drawdown_per_member(kit: _Kit) -> None:
    _, data = _built(kit, [(0.5, 0.5)])
    members = period_members(data.labels)
    assert data.monthly.shape == (
        len(data.monthly.index),
        len(members) * len(MONTH_SPECS),
    )
    periods = data.monthly.index
    for name, display in members:
        series = data.returns[name]
        for month in periods:
            in_month = series[series.index.to_period("M") == month]
            clean = in_month.dropna()
            equity = (1.0 + clean).cumprod()
            peak = equity.cummax().clip(lower=1.0)
            expected_dd = float((equity / peak - 1.0).min())
            assert data.monthly.loc[month, (display, "Ret")] == pytest.approx(
                float(in_month.sum())
            )
            assert data.monthly.loc[month, (display, "DD")] == pytest.approx(
                expected_dd
            )
    drawdowns = data.monthly.loc[:, (slice(None), "DD")].to_numpy(dtype=float)
    assert (drawdowns <= 0.0).all()
