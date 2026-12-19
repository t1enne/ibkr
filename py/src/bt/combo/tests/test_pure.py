"""Arithmetic and parsing tests for ``src.bt.combo.pure``.

Goal: guard blend_returns, stats, monthly plain-sum semantics, correlation,
equity/beta and weight parsing at their boundaries. Rendering is not covered —
string shape is a formatting choice, not behaviour.
Methodology: fixed synthetic series/frames, no I/O or subprocess; exact values
or ``pytest.approx`` where floating arithmetic is involved.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src.bt.combo.pure import (
    beta,
    blend_returns,
    clip,
    corr,
    dedupe,
    equity,
    monthly,
    monthly_drawdowns,
    short_label,
    stats,
    to_daily,
    weight_groups,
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


def test_monthly_drawdowns_flat_and_all_down_months() -> None:
    frame = pd.DataFrame(
        {
            "flat": [0.0, 0.0, 0.0, 0.10, -0.05],
            "down": [-0.10, -0.10, -0.10, -0.20, 0.00],
        },
        index=pd.to_datetime(
            ["2024-01-02", "2024-01-03", "2024-01-04", "2024-02-01", "2024-02-02"]
        ),
    )
    out = monthly_drawdowns(frame)
    assert [str(p) for p in out.index] == ["2024-01", "2024-02"]
    assert out.loc["2024-01", "flat"] == pytest.approx(0.0)
    # All-down: the month opens at the 1.0 baseline, so the trough is down from it.
    assert out.loc["2024-01", "down"] == pytest.approx(0.9**3 - 1.0)
    assert out.loc["2024-02", "flat"] == pytest.approx(1.045 / 1.10 - 1.0)
    assert (out.to_numpy() <= 0.0).all()


def test_monthly_drawdowns_day_one_loss_counts_against_the_month_open() -> None:
    frame = pd.DataFrame(
        {
            "dip_then_recover": [-0.10, 0.20],
            "only_up": [0.05, 0.05],
            "day_one_down": [-0.10, -0.10],
        },
        index=pd.to_datetime(["2024-01-02", "2024-01-03"]),
    )
    out = monthly_drawdowns(frame)
    # Day-1 drop is measured from the 1.0 baseline, even if the month recovers.
    assert out.loc["2024-01", "dip_then_recover"] == pytest.approx(-0.10)
    assert out.loc["2024-01", "only_up"] == pytest.approx(0.0)
    assert out.loc["2024-01", "day_one_down"] == pytest.approx(0.81 - 1.0)


def test_monthly_drawdowns_single_day_and_recovery_within_month() -> None:
    index = pd.to_datetime(["2024-01-02", "2024-02-01", "2024-02-02", "2024-02-03"])
    frame = pd.DataFrame(
        {
            "one_day": [0.05, 0.10, float("nan"), float("nan")],
            "recover": [0.10, 0.10, -0.20, 0.15],
        },
        index=index,
    )
    out = monthly_drawdowns(frame)
    assert out.loc["2024-01", "one_day"] == pytest.approx(0.0)
    assert out.loc["2024-01", "recover"] == pytest.approx(0.0)
    # Peak at day 1 (equity 1.10), trough at day 2 (0.88): -20% from the peak.
    assert out.loc["2024-02", "recover"] == pytest.approx(0.88 / 1.10 - 1.0)
    assert out.loc["2024-02", "one_day"] == pytest.approx(0.0)


def test_monthly_drawdowns_skip_nan_days_and_nan_an_unobserved_month() -> None:
    index = pd.to_datetime(
        ["2024-01-02", "2024-01-03", "2024-01-04", "2024-02-01", "2024-02-02"]
    )
    with_nan = pd.DataFrame(
        {"a": [0.10, float("nan"), -0.20, float("nan"), float("nan")]},
        index=index,
    )
    dropped = pd.DataFrame(
        {"a": [0.10, -0.20]}, index=pd.to_datetime(["2024-01-02", "2024-01-04"])
    )
    out = monthly_drawdowns(with_nan)
    skipped = monthly_drawdowns(dropped)
    assert out.loc["2024-01", "a"] == pytest.approx(skipped.loc["2024-01", "a"])
    assert out.loc["2024-01", "a"] == pytest.approx(0.88 / 1.10 - 1.0)
    assert math.isnan(out.loc["2024-02", "a"])


def test_monthly_drawdowns_equals_the_min_of_each_months_dd_series() -> None:
    frame = pd.DataFrame(
        {
            "a": [0.10, -0.05, 0.02, 0.07, -0.03, -0.04, -0.02, 0.05],
            "b": [-0.02, 0.03, -0.01, -0.05, 0.04, 0.01, -0.06, 0.02],
        },
        index=pd.to_datetime(
            [
                "2024-01-02",
                "2024-01-03",
                "2024-01-04",
                "2024-01-05",
                "2024-01-08",
                "2024-02-01",
                "2024-02-02",
                "2024-02-05",
            ]
        ),
    )
    out = monthly_drawdowns(frame)
    assert (out.to_numpy() <= 0.0).all()
    assert isinstance(frame.index, pd.DatetimeIndex)
    for month in pd.PeriodIndex(out.index):
        month_frame = frame.loc[frame.index.to_period("M") == month]
        for column in frame.columns:
            equity = (1.0 + month_frame[column]).cumprod()
            peak = equity.cummax().clip(lower=1.0)
            expected = float((equity / peak - 1.0).min())
            assert out.loc[month, column] == pytest.approx(expected)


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


def test_short_label_keeps_head_and_tail_around_the_separator() -> None:
    assert (
        short_label("momentum_compression_breakout_ae_gate_SPY") == "momentum..gate_SPY"
    )
    # 19 chars: the middle is dropped, head 8 + ".." + tail 8 survive.
    assert short_label("abcdefghXYZ12345678") == "abcdefgh..12345678"


def test_short_label_leaves_labels_that_already_fit_unchanged() -> None:
    assert short_label("SPY") == "SPY"
    assert short_label("blend 50%/50%") == "blend 50%/50%"
    # 18 chars is exactly head + separator + tail, so it prints in full.
    fits = "abcdefghijklmnopqr"
    assert len(fits) == 18
    assert short_label(fits) == fits


def test_weight_groups_default_equal_groups_and_renormalisation() -> None:
    assert weight_groups(None, 3) == [(1.0 / 3.0,) * 3]
    assert weight_groups("0.5,0.5; 1,0", 2) == [(0.5, 0.5), (1.0, 0.0)]
    near = weight_groups("0.5000005,0.5", 2)[0]
    assert near == pytest.approx((0.5, 0.5))


def test_weight_groups_yields_no_blend_for_a_single_leg() -> None:
    """A lone leg is no blend: default or explicit vector, no group survives."""
    assert weight_groups(None, 1) == []
    assert weight_groups("1.0", 1) == []
    with pytest.raises(SystemExit, match="sums to .* not 1"):
        weight_groups("0.5", 1)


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
