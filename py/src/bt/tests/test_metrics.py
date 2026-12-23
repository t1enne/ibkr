"""Tests for capital utilization helper in metrics."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.bt.metrics import (
    build_period_attribution,
    capital_utilization,
    drawdown_periods,
    kurtosis,
    period_drawdowns,
    skewness,
    trade_count,
    win_rate,
)
from src.bt.state import PortfolioResult, Trade, TradeStatus
from src.bt.types import ActionType
from src.utils import parse_timestamp


def _pt(equity: float, positions_value: float) -> SimpleNamespace:
    return SimpleNamespace(equity=equity, positions_value=positions_value)


def test_capital_utilization_cases() -> None:
    assert capital_utilization(None) == 0.0
    assert capital_utilization(()) == 0.0
    pts = (
        _pt(100_000, 50_000),
        _pt(110_000, 110_000),
        _pt(90_000, 0),
    )
    assert capital_utilization(pts) == pytest.approx(0.5)
    skipped = (_pt(100_000, 25_000), _pt(0, 0), _pt(-5, 1))
    assert capital_utilization(skipped) == pytest.approx(0.25)
    assert capital_utilization((_pt(0, 0), _pt(-1, 0))) == 0.0
    full = tuple(_pt(50_000, 50_000) for _ in range(10))
    assert capital_utilization(full) == pytest.approx(1.0)


def _trade(pnl: float, status: TradeStatus) -> Trade:
    ts = parse_timestamp("2020-01-02")
    return Trade(
        entry_time=ts,
        entry_price=100.0,
        exit_time=ts,
        exit_price=100.0,
        last_price=100.0,
        symbol="A",
        position=ActionType.long,
        qty=1.0,
        stop_loss=0.0,
        take_profit=0.0,
        pnl=pnl,
        status=status,
    )


def _pf(trades: tuple[Trade, ...]) -> PortfolioResult:
    return PortfolioResult(
        total_return=0.0,
        sharpe_ratio=0.0,
        trades=trades,
        equity_curve=pd.Series([100_000.0, 100_000.0]),
    )


def test_win_rate_and_trade_count_ignore_open_trades() -> None:
    pf = _pf(
        (
            _trade(10.0, TradeStatus.closed),
            _trade(-5.0, TradeStatus.closed),
            _trade(99.0, TradeStatus.open),
        )
    )
    assert trade_count(pf) == 2
    assert win_rate(pf) == pytest.approx(0.5)
    open_only = _pf((_trade(1.0, TradeStatus.open),))
    assert trade_count(open_only) == 0
    assert win_rate(open_only) == 0.0


def _curve(values: list[float]) -> pd.Series:
    idx = pd.date_range("2020-01-01", periods=len(values), freq="D")
    return pd.Series(values, index=idx, dtype=float)


def test_drawdown_periods_shapes_and_ordering() -> None:
    assert drawdown_periods(pd.Series([], dtype=float)) == []
    periods = drawdown_periods(_curve([100.0, 100.0, 50.0, 60.0, 100.0]))
    assert len(periods) == 1
    p = periods[0]
    assert p.net_drawdown_pct == pytest.approx(50.0)
    assert p.peak_date == pd.Timestamp("2020-01-02")
    assert p.valley_date == pd.Timestamp("2020-01-03")
    assert p.recovery_date == pd.Timestamp("2020-01-05")
    assert p.duration == 3

    two = drawdown_periods(_curve([100.0, 40.0, 100.0, 100.0, 70.0, 60.0]))
    assert [x.net_drawdown_pct for x in two] == pytest.approx([60.0, 40.0])
    assert two[0].recovery_date is not None
    assert two[1].recovery_date is None
    assert two[1].peak_date == pd.Timestamp("2020-01-04")
    assert two[1].valley_date == pd.Timestamp("2020-01-06")

    curve = _curve([100.0, 90.0, 85.0, 100.0, 120.0, 60.0, 70.0, 119.0, 100.0, 80.0])
    periods = drawdown_periods(curve, min_drawdown=0.05)
    assert periods
    for ep in periods:
        assert ep.peak_date is not None and ep.valley_date is not None
        assert ep.peak_date <= ep.valley_date
        if ep.recovery_date is not None:
            assert ep.valley_date <= ep.recovery_date
    dd_pcts = [ep.net_drawdown_pct for ep in drawdown_periods(curve)]
    assert dd_pcts == sorted(dd_pcts, reverse=True)
    assert drawdown_periods(_curve([100.0, 97.0, 100.0])) == []
    shallow = drawdown_periods(_curve([100.0, 97.0, 100.0]), min_drawdown=0.01)
    assert len(shallow) == 1
    assert shallow[0].net_drawdown_pct == pytest.approx(3.0)


def _daily_equity_path(n_days: int = 150) -> pd.Series:
    rng = np.random.default_rng(1234)
    rets = rng.normal(0.0004, 0.02, n_days)
    equity = 100_000.0 * np.cumprod(1.0 + rets)
    idx = pd.date_range("2023-01-02", periods=n_days, freq="B")
    return pd.Series(equity, index=idx, dtype=float)


def _intraday_sample(daily: pd.Series, bars_per_day: int = 7) -> pd.Series:
    dates = pd.DatetimeIndex(daily.index)
    stamps = pd.DatetimeIndex(
        [
            date + pd.Timedelta(hours=13 + k)
            for date in dates
            for k in range(bars_per_day)
        ]
    )
    values: list[float] = []
    prev = float(daily.iloc[0])
    for close in daily.values:
        walk = np.linspace(prev, float(close), bars_per_day)
        values.extend(float(v) for v in walk)
        prev = float(close)
    return pd.Series(values, index=stamps, dtype=float)


def test_moments_cadence_and_base_numbers() -> None:
    daily = _daily_equity_path()
    intraday = _intraday_sample(daily)
    assert len(intraday) == len(daily) * 7
    assert kurtosis(intraday) == pytest.approx(kurtosis(daily), rel=1e-9)
    assert skewness(intraday) == pytest.approx(skewness(daily), rel=1e-9)
    per_step = daily.pct_change().dropna()
    assert len(per_step) == len(daily) - 1
    assert kurtosis(daily) == pytest.approx(float(per_step.kurt()))
    assert skewness(daily) == pytest.approx(float(per_step.skew()))
    assert kurtosis(intraday) == kurtosis(intraday)
    assert skewness(intraday) == skewness(intraday)


def test_moments_edge_cases() -> None:
    empty = pd.Series([], dtype=float)
    assert kurtosis(empty) == 0.0
    assert skewness(empty) == 0.0
    single = pd.Series([100.0], index=pd.date_range("2024-01-01", periods=1))
    assert kurtosis(single) == 0.0
    assert skewness(single) == 0.0
    flat = pd.Series(
        [100.0] * 10, index=pd.date_range("2024-01-01", periods=10, freq="B")
    )
    assert kurtosis(flat) == pytest.approx(0.0) or np.isnan(kurtosis(flat))
    assert np.isfinite(skewness(flat))
    three = pd.Series(
        [100.0, 101.0, 102.0], index=pd.date_range("2024-01-01", periods=3, freq="B")
    )
    assert kurtosis(three) == 0.0
    assert skewness(three) == 0.0
    nan_curve = pd.Series(
        [100.0, np.nan, 102.0, 101.0, 103.0, 105.0, 104.0],
        index=pd.date_range("2024-01-01", periods=7, freq="B"),
    )
    assert np.isfinite(kurtosis(nan_curve))
    assert np.isfinite(skewness(nan_curve))
    curve = pd.Series([100.0, 101.0, 99.0, 102.0, 103.0, 98.0])
    per_step = curve.pct_change().dropna()
    assert kurtosis(curve) == pytest.approx(float(per_step.kurt()))
    assert skewness(curve) == pytest.approx(float(per_step.skew()))


def _hourly(values: list[float], start: str = "2024-03-11 09:00") -> pd.Series:
    idx = pd.date_range(start, periods=len(values), freq="h")
    return pd.Series(values, index=idx, dtype=float)


def test_period_attribution_uses_equity_not_realized_pnl() -> None:
    # Two-year curve: +10 in 2020, +90 in 2021; the only trade is forced
    # closed in the final year with a tiny realized pnl.
    curve = pd.Series(
        [100.0, 110.0, 120.0, 200.0],
        index=pd.to_datetime(["2020-01-02", "2020-12-31", "2021-06-01", "2021-12-31"]),
    )
    ts = parse_timestamp("2021-12-31")
    forced = Trade(
        entry_time=ts,
        entry_price=100.0,
        exit_time=ts,
        exit_price=101.0,
        last_price=101.0,
        symbol="A",
        position=ActionType.long,
        qty=1.0,
        stop_loss=0.0,
        take_profit=0.0,
        pnl=1.0,
        status=TradeStatus.closed,
    )
    by_year = {a.period: a for a in build_period_attribution((forced,), curve)}
    assert by_year["2020"].total_pnl == pytest.approx(10.0)
    assert by_year["2021"].total_pnl == pytest.approx(90.0)
    assert by_year["2021"].trade_count == 1
    assert by_year["2021"].win_rate == pytest.approx(1.0)
    # Degenerate inputs: empty curve yields nothing; a non-datetime index has
    # no year buckets from equity, so realized pnl by exit year is used.
    assert build_period_attribution((forced,), pd.Series([], dtype=float)) == ()
    positional = pd.Series([100.0, 101.0])
    (fallback,) = build_period_attribution((forced,), positional)
    assert fallback.total_pnl == pytest.approx(1.0)


def test_period_drawdowns_cases() -> None:
    assert period_drawdowns(pd.Series([], dtype=float), "day") == []
    assert period_drawdowns(pd.Series([100.0, 90.0]), "day") == []
    curve = _hourly([100.0, 104.0, 96.0, 100.0])
    (worst,) = period_drawdowns(curve, "day")
    assert worst.net_drawdown_pct == pytest.approx((1.0 - 96.0 / 104.0) * 100.0)
    assert worst.peak_date == curve.index[1]
    assert worst.valley_date == curve.index[2]

    day1 = _hourly([100.0, 80.0], start="2024-03-11 20:00")
    day2 = _hourly([80.0, 79.0], start="2024-03-12 09:00")
    days = period_drawdowns(pd.concat([day1, day2]), "day")
    assert [d.period for d in days] == ["2024-03-11", "2024-03-12"]
    assert days[0].net_drawdown_pct == pytest.approx(20.0)
    assert days[1].net_drawdown_pct == pytest.approx((1.0 - 79.0 / 80.0) * 100.0)

    mar = _hourly([100.0, 90.0, 100.0], start="2024-03-30 22:00")
    apr = _hourly([100.0, 60.0, 100.0], start="2024-04-01 22:00")
    may = _hourly([100.0, 70.0, 100.0], start="2024-05-01 22:00")
    months = period_drawdowns(pd.concat([mar, apr, may]), "month")
    assert [m.period for m in months] == ["2024-04", "2024-05", "2024-03"]
    assert months[0].net_drawdown_pct == pytest.approx(40.0)
    assert len(period_drawdowns(pd.concat([mar, apr, may]), "month", top=2)) == 2
    assert period_drawdowns(_hourly([100.0, 101.0, 102.0, 103.0]), "day") == []
