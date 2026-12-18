"""Pure arithmetic, formatting and parsing tests for ``src.bt.combo.pure``.

Goal: guard blend_returns, stats, monthly plain-sum semantics, correlation,
equity/beta, formatting helpers and weight parsing at their boundaries.
Methodology: fixed synthetic series/frames, no I/O or subprocess; exact values
or ``pytest.approx`` where floating arithmetic is involved.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src.bt.combo.pure import (
    YEAR_SEP,
    beta,
    blend_returns,
    clip,
    corr,
    dedupe,
    equity,
    monthly,
    pct_rows,
    perf_row,
    period_rows,
    stats,
    to_daily,
    weight_groups,
    year_row,
)

_DATES = pd.to_datetime(["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02"])


def _returns() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "alpha": [0.10, -0.05, 0.06, -0.02],
            "beta": [-0.04, -0.03, -0.01, 0.02],
        },
        index=_DATES,
    )


def test_blend_returns_is_the_weighted_daily_sum() -> None:
    returns = pd.DataFrame(
        {"a": [0.10, -0.05], "b": [-0.04, 0.02]},
        index=pd.to_datetime(["2024-01-30", "2024-01-31"]),
    )
    out = blend_returns(returns, (0.5, 0.5))
    assert out.tolist() == pytest.approx([0.03, -0.015])


def test_stats_constant_series_has_zero_sharpe_vol_and_drawdown() -> None:
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    s = stats(pd.Series([0.001] * 4, index=dates))
    final = 1.001**4
    assert s["SR"] == 0.0
    assert s["Vol"] == pytest.approx(0.0)
    assert s["MaxDD"] == pytest.approx(0.0)
    assert s["Tot"] == pytest.approx(final - 1.0)
    assert s["Ann"] == pytest.approx(final ** (252.0 / 4) - 1.0)


def test_stats_maxdd_is_the_deepest_peak_to_trough_drop() -> None:
    dates = pd.to_datetime(["2024-01-02", "2024-01-03"])
    s = stats(pd.Series([0.10, -0.05], index=dates))
    assert s["MaxDD"] == pytest.approx(1.045 / 1.10 - 1.0)
    assert s["Tot"] == pytest.approx(0.045)


def test_monthly_sums_daily_returns_plainly_not_compounded() -> None:
    frame = pd.DataFrame({"a": [0.10, -0.05]}, index=_DATES[:2])
    out = monthly(frame)
    assert list(map(str, out.index)) == ["2024-01"]
    assert float(out.iloc[0, 0]) == pytest.approx(0.05)  # not 1.10 * 0.95 - 1
    assert float(out.iloc[0, 0]) != pytest.approx(1.10 * 0.95 - 1.0)


def test_period_rows_and_pct_rows_format_signed_two_dp_percent() -> None:
    frame = pd.DataFrame(
        {"alpha": [0.05, -0.01], "beta": [-0.07, 0.025]},
        index=pd.PeriodIndex(["2024-01", "2024-02"], freq="M"),
    )
    rows = pct_rows(period_rows(frame))
    assert rows == [
        ("2024-01", "+5.00%", "-7.00%"),
        ("2024-02", "-1.00%", "+2.50%"),
    ]


def test_perf_row_formats_each_metric_with_its_own_spec() -> None:
    row = perf_row(
        "leg 100%",
        {
            "SR": 1.234,
            "Ann": 0.1234,
            "Vol": 0.2,
            "MaxDD": -0.05,
            "Tot": 0.2,
            "Kurt": 2.34,
            "Skew": -0.5,
        },
        beta_value=1.0,
        corr_value=-1.0,
    )
    assert row == (
        "leg 100%",
        "1.23",
        "12.34%",
        "20.00%",
        "-5.00%",
        "20.0%",
        "2.3",
        "-0.50",
        "1.00",
        "-1.00",
    )


def test_corr_is_one_anti_one_and_nan_for_a_flat_series() -> None:
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    up = pd.Series([0.01, 0.02, 0.03], index=dates)
    down = pd.Series([-0.01, -0.02, -0.03], index=dates)
    flat = pd.Series([0.0, 0.0, 0.0], index=dates)
    assert corr(up, up) == pytest.approx(1.0)
    assert corr(up, down) == pytest.approx(-1.0)
    assert math.isnan(corr(up, flat))


def test_corr_aligns_on_shared_dates_only() -> None:
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    up = pd.Series([0.01, 0.02, 0.03], index=dates)
    market = pd.Series([-0.02, -0.03], index=dates[1:])
    # Only two shared rows remain, still anti-correlated.
    assert corr(up, market) == pytest.approx(-1.0)


def test_equity_seeds_one_the_bar_before_the_first_return() -> None:
    dates = _DATES[:3]
    returns = pd.Series([0.10, -0.05, 0.06], index=dates)
    base = dates[0] - pd.Timedelta(days=1)
    curve = equity(returns, base)
    assert curve.index[0] == base
    assert float(curve.iloc[0]) == 1.0
    assert len(curve) == len(returns) + 1
    replay = curve.pct_change().dropna()
    assert replay.tolist() == pytest.approx(returns.tolist())


def test_beta_delegates_to_alpha_beta_cov_var_convention() -> None:
    dates = _DATES[:3]
    base = dates[0] - pd.Timedelta(days=1)
    market = pd.Series([0.01, 0.02, -0.03], index=dates)
    leg = 2.0 * market
    # alpha_beta divides np.cov (ddof=1) by np.var (ddof=0), so the ratio carries
    # an n/(n-1) factor on top of the true 2x sensitivity.
    expected = 2.0 * len(dates) / (len(dates) - 1)
    assert beta(equity(leg, base), equity(market, base)) == pytest.approx(expected)


def test_dedupe_suffixes_duplicate_labels_deterministically() -> None:
    assert dedupe(["a", "b", "a", "a"]) == ["a", "b", "a_2", "a_3"]


def test_weight_groups_default_equal_groups_and_renormalisation() -> None:
    assert weight_groups(None, 3) == [(1.0 / 3.0,) * 3]
    assert weight_groups("0.5,0.5; 1,0", 2) == [(0.5, 0.5), (1.0, 0.0)]
    near = weight_groups("0.5000005,0.5", 2)[0]
    assert near == pytest.approx((0.5, 0.5))


def test_weight_groups_rejects_wrong_count_non_numeric_and_bad_sum() -> None:
    with pytest.raises(SystemExit, match="has 2 values; need 3"):
        weight_groups("0.5,0.5", 3)
    with pytest.raises(SystemExit, match="is not numeric"):
        weight_groups("0.5,x", 2)
    with pytest.raises(SystemExit, match="sums to .* not 1"):
        weight_groups("0.5,0.7", 2)


def test_to_daily_keeps_the_last_value_per_calendar_day() -> None:
    index = pd.to_datetime(
        [
            "2024-01-02 10:00",
            "2024-01-02 16:00",
            "2024-01-04 16:00",
        ]
    )
    out = to_daily(pd.Series([1.0, 2.0, 3.0], index=index))
    assert len(out) == 2
    assert str(out.index[0].date()) == "2024-01-02"
    assert float(out.iloc[0]) == 2.0
    assert str(out.index[1].date()) == "2024-01-04"


def test_clip_is_inclusive_on_both_bounds() -> None:
    frame = pd.DataFrame({"a": range(4)}, index=_DATES)
    out = clip(frame, "2024-01-31", "2024-02-01")
    assert list(out.index) == list(_DATES[1:3])


def test_year_row_formats_sr_then_plain_sum_return() -> None:
    returns = _returns()
    labels = ("alpha", "beta")
    first_blend = blend_returns(returns, (0.5, 0.5))
    assert year_row(2024, returns, labels, first_blend) == (
        "2024",
        f"5.14{YEAR_SEP}+9.00%",
        f"-9.00{YEAR_SEP}-6.00%",
        f"1.86{YEAR_SEP}+1.50%",
    )
