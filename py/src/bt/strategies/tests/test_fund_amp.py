"""Fundamentals amplifier invariants that would silently corrupt a sized run.

Methodology: literal offline fixtures only -- a synthetic cross-section for
conservation, hand-built annual ``SeriesPIT`` rows for period alignment, and a
real ``StrategyContext`` over an empty fundamentals store for the missing-read
case. No DB, no network, no engine.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import cast

import numpy as np
import pandas as pd
import pytest

from src.bt.state import BacktestState, Candle, create_initial_portfolio
from src.bt.strategies._fund_amp import (
    _TURNOVER_WIN,
    _ends_a_lag_before,
    _same_period,
    _ttm_ratio,
    _turnover,
    _Window,
    fund_mult,
    fund_score,
    fund_spec,
    pct_rank,
)
from src.bt.strategies.dsl import StrategyContext
from src.bt.strategies.fundamentals_context import Fundamentals, SeriesPIT
from src.bt.strategies.ta_context import TaContext
from src.data.fundamentals.schema import FundamentalRow, Statement
from src.utils import parse_timestamp


def _ts(value: str) -> pd.Timestamp:
    return parse_timestamp(value)


def _annual_series(field: str, value: float, end: str) -> SeriesPIT:
    """One cursor-free annual span ending ``end`` (364 days, so annual)."""
    start = str((pd.Timestamp(end) - pd.Timedelta(days=364)).date())
    row = FundamentalRow(
        ticker="DEMO",
        statement="income",
        field=field,
        value=value,
        period_start=parse_timestamp(start),
        period_end=parse_timestamp(end),
        filed=parse_timestamp(end),
        form="10-K",
    )
    return SeriesPIT(period=(row.period_end,), window=(row,))


def _empty_ctx() -> StrategyContext:
    """Real context over an empty fundamentals store: every read is missing."""
    price = 100.0
    data = pd.DataFrame(
        {
            "open": [price],
            "high": [price],
            "low": [price],
            "close": [price],
            "volume": [1_000.0],
        },
        index=pd.DatetimeIndex([_ts("2024-01-02")]),
    )
    data.columns = pd.MultiIndex.from_product([["AAA"], data.columns])
    ta = TaContext.from_data(data, ("AAA",), "1d")
    portfolio = create_initial_portfolio(
        initial_capital=10_000.0, start_timestamp=_ts("2024-01-01")
    )
    state = cast(BacktestState, type("S", (), {"portfolio": portfolio})())
    candle = Candle(
        timestamp=_ts("2024-01-02"),
        symbol="AAA",
        open=price,
        high=price,
        low=price,
        close=price,
        volume=1_000.0,
        interval="1d",
    )
    ctx = StrategyContext(
        state=state,
        candle=candle,
        params=None,
        ta=ta,
        symbols=("AAA", "BBB"),
        interval="1d",
        fundamentals=Fundamentals.build({}),
    )
    ctx.shared = {}
    return ctx


def _candle_ctx(
    candles: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    revenue: Mapping[str, tuple[float, str]] | None = None,
    extra_rows: Mapping[str, Sequence[FundamentalRow]] | None = None,
) -> StrategyContext:
    """Real context over ``candles`` (close, volume per symbol) and one annual
    revenue row per symbol, cursor-free so every bar and filing is visible."""
    frames: dict[str, pd.DataFrame] = {}
    n = max(len(v[0]) for v in candles.values())
    index = pd.date_range("2024-01-02", periods=n, freq="D")
    for sym, (close, volume) in candles.items():
        px = np.asarray(close, dtype=float)
        frames[sym] = pd.DataFrame(
            {
                "open": px,
                "high": px,
                "low": px,
                "close": px,
                "volume": np.asarray(volume, dtype=float),
            },
            index=index[: px.size],
        )
    data = pd.concat(frames, axis=1)
    syms = tuple(candles)
    rows = {
        sym: [
            FundamentalRow(
                ticker=sym,
                statement="income",
                field="revenue",
                value=value,
                period_start=parse_timestamp(
                    str((pd.Timestamp(end) - pd.Timedelta(days=364)).date())
                ),
                period_end=parse_timestamp(end),
                filed=parse_timestamp(end),
                form="10-K",
            )
        ]
        for sym, (value, end) in (revenue or {}).items()
    }
    for sym, extra in (extra_rows or {}).items():
        rows.setdefault(sym, []).extend(extra)
    last = candles[syms[0]][0][-1]
    portfolio = create_initial_portfolio(
        initial_capital=10_000.0, start_timestamp=_ts("2024-01-01")
    )
    state = cast(BacktestState, type("S", (), {"portfolio": portfolio})())
    ctx = StrategyContext(
        state=state,
        candle=Candle(
            timestamp=index[n - 1],
            symbol=syms[0],
            open=last,
            high=last,
            low=last,
            close=last,
            volume=1_000.0,
            interval="1d",
        ),
        params=None,
        ta=TaContext.from_data(data, syms, "1d"),
        symbols=syms,
        interval="1d",
        fundamentals=Fundamentals.build(rows),
    )
    ctx.shared = {}
    return ctx


def test_turnover_is_20d_dollar_volume_over_ttm_revenue() -> None:
    """The proxy is mean(close*volume over 20 daily bars) / TTM revenue."""
    close = [10.0 + i for i in range(30)]
    volume = [100.0 * (i + 1) for i in range(30)]
    ctx = _candle_ctx({"AAA": (close, volume)}, {"AAA": (500.0, "2024-01-31")})
    adv = float(
        np.mean(
            np.asarray(close[-_TURNOVER_WIN:]) * np.asarray(volume[-_TURNOVER_WIN:])
        )
    )
    assert _turnover(ctx, "AAA") == pytest.approx(adv / 500.0)


def test_turnover_is_split_invariant() -> None:
    """A 10:1 split (price/10, volume*10) leaves the proxy unchanged."""
    close = [20.0 + i for i in range(25)]
    volume = [1_000.0 + 10.0 * i for i in range(25)]
    split = _candle_ctx(
        {"AAA": ([c / 10.0 for c in close], [v * 10.0 for v in volume])},
        {"AAA": (100.0, "2024-01-31")},
    )
    pre = _candle_ctx({"AAA": (close, volume)}, {"AAA": (100.0, "2024-01-31")})
    assert _turnover(split, "AAA") == pytest.approx(_turnover(pre, "AAA") or 0.0)


def test_turnover_needs_a_full_window_and_positive_revenue() -> None:
    """A short candle feed or a non-positive revenue base is ``None``."""
    short = _candle_ctx(
        {"AAA": ([10.0] * (_TURNOVER_WIN - 1), [1_000.0] * (_TURNOVER_WIN - 1))},
        {"AAA": (100.0, "2024-01-31")},
    )
    zero_rev = _candle_ctx(
        {"AAA": ([10.0] * _TURNOVER_WIN, [1_000.0] * _TURNOVER_WIN)},
        {"AAA": (0.0, "2024-01-31")},
    )
    assert _turnover(short, "AAA") is None
    assert _turnover(zero_rev, "AAA") is None


def test_turnover_ranks_the_cross_section() -> None:
    """Turnover sizes by percentile: heavy flow/revenue names get size > 1."""
    ctx = _candle_ctx(
        {
            "AAA": ([10.0] * _TURNOVER_WIN, [1_000.0] * _TURNOVER_WIN),
            "BBB": ([10.0] * _TURNOVER_WIN, [100.0] * _TURNOVER_WIN),
        },
        {
            "AAA": (100.0, "2024-01-31"),
            "BBB": (100.0, "2024-01-31"),
        },
    )
    high = fund_score(ctx, "turnover", 1.0, "AAA")
    low = fund_score(ctx, "turnover", 1.0, "BBB")
    assert high > 1.0 > low


def test_fund_mult_is_conserved_over_cross_section() -> None:
    """Sum of ``fund_mult / mean_mult`` over the cohort equals n."""
    vals = {"AAA": 0.01, "BBB": 0.02, "CCC": 0.03, "DDD": 0.04, "EEE": 0.05}
    mults = [fund_mult(1.0, pct_rank(vals, sym)) for sym in vals]
    mean_mult = sum(mults) / len(mults)
    assert sum(m / mean_mult for m in mults) == pytest.approx(len(vals))


def test_missing_fundamental_read_is_neutral_one() -> None:
    """No filing on file -> multiplier exactly 1.0, never 0."""
    assert fund_score(_empty_ctx(), "fcfmarg_roc", 1.0, "AAA") == 1.0


def _turnover_cohort_ctx() -> StrategyContext:
    """Four names, strictly ordered turnover: AAA < BBB < CCC < DDD."""
    candles = {
        sym: ([10.0] * _TURNOVER_WIN, [100.0 * (i + 1)] * _TURNOVER_WIN)
        for i, sym in enumerate(("AAA", "BBB", "CCC", "DDD"))
    }
    revenue = {sym: (100.0, "2024-01-31") for sym in candles}
    return _candle_ctx(candles, revenue)


def test_cohort_divisor_renormalises_over_the_given_cohort() -> None:
    """Passing the cohort makes the score mean 1.0 over that cohort."""
    ctx = _turnover_cohort_ctx()
    cohort = frozenset({"CCC", "DDD"})
    hi = fund_score(ctx, "turnover", 1.0, "DDD", cohort)
    mid = fund_score(ctx, "turnover", 1.0, "CCC", cohort)
    assert (hi + mid) / 2.0 == pytest.approx(1.0)
    assert hi > mid
    # Universe divisor differs: its mean includes the two low ranks.
    assert fund_score(ctx, "turnover", 1.0, "DDD") > hi


def test_cohort_none_matches_the_old_universe_contract() -> None:
    """``cohort=None`` is the historical universe divisor, unchanged."""
    ctx = _turnover_cohort_ctx()
    for sym in ("AAA", "BBB", "CCC", "DDD"):
        assert fund_score(ctx, "turnover", 1.0, sym, None) == pytest.approx(
            fund_score(ctx, "turnover", 1.0, sym)
        )


def _annual_row(
    sym: str, statement: Statement, field: str, value: float, end: str
) -> FundamentalRow:
    """One cursor-free annual row ending ``end`` (364 days, so annual)."""
    return FundamentalRow(
        ticker=sym,
        statement=statement,
        field=field,
        value=value,
        period_start=parse_timestamp(
            str((pd.Timestamp(end) - pd.Timedelta(days=364)).date())
        ),
        period_end=parse_timestamp(end),
        filed=parse_timestamp(end),
        form="10-K",
    )


def _split_ctx() -> StrategyContext:
    """AAA: heavy turnover, weak fcfmarg_roc; BBB: the exact reverse.

    The two factors disagree on every name, so a blend is distinguishable from
    either leg and a per-factor sign flip is observable.
    """
    candles = {
        "AAA": ([10.0] * _TURNOVER_WIN, [2_000.0] * _TURNOVER_WIN),
        "BBB": ([10.0] * _TURNOVER_WIN, [100.0] * _TURNOVER_WIN),
    }
    extra: dict[str, list[FundamentalRow]] = {}
    for sym, (old_fcf, new_fcf) in {
        "AAA": (20.0, 10.0),
        "BBB": (10.0, 30.0),
    }.items():
        extra[sym] = [
            _annual_row(sym, "income", "revenue", 100.0, "2023-12-31"),
            _annual_row(sym, "income", "revenue", 100.0, "2024-12-31"),
            _annual_row(sym, "cashflow", "free_cash_flow", old_fcf, "2023-12-31"),
            _annual_row(sym, "cashflow", "free_cash_flow", new_fcf, "2024-12-31"),
        ]
    return _candle_ctx(candles, extra_rows=extra)


def test_fund_spec_parses_single_list_and_sign() -> None:
    """A bare string is one term; a list keeps order; a leading ``-`` flips it."""
    assert fund_spec("off") == ()
    assert fund_spec([]) == ()
    assert fund_spec("turnover") == (("turnover", 1.0),)
    assert fund_spec(["fcfmarg_roc", "turnover"]) == (
        ("fcfmarg_roc", 1.0),
        ("turnover", 1.0),
    )
    assert fund_spec(["fcfmarg_roc", "-turnover"]) == (
        ("fcfmarg_roc", 1.0),
        ("turnover", -1.0),
    )
    with pytest.raises(AssertionError):
        fund_spec("nosuchmetric")


def test_single_name_list_matches_bare_string() -> None:
    """A one-name list is identical to the old single-mode score."""
    ctx = _split_ctx()
    for sym in ("AAA", "BBB"):
        assert fund_score(ctx, ["turnover"], 1.0, sym) == pytest.approx(
            fund_score(ctx, "turnover", 1.0, sym)
        )
        assert fund_score(ctx, ("fcfmarg_roc",), -1.0, sym) == pytest.approx(
            fund_score(ctx, "fcfmarg_roc", -1.0, sym)
        )


def test_split_score_is_the_equal_weight_mean_of_its_legs() -> None:
    """A list splits the budget: the mean of the legs, not either leg alone."""
    ctx = _split_ctx()
    for sym in ("AAA", "BBB"):
        fcf = fund_score(ctx, "fcfmarg_roc", 1.0, sym)
        turnover = fund_score(ctx, "turnover", 1.0, sym)
        split = fund_score(ctx, ["fcfmarg_roc", "turnover"], 1.0, sym)
        assert split == pytest.approx((fcf + turnover) / 2.0)
    aaa_split = fund_score(ctx, ["fcfmarg_roc", "turnover"], 1.0, "AAA")
    assert (
        fund_score(ctx, "fcfmarg_roc", 1.0, "AAA")
        < aaa_split
        < fund_score(ctx, "turnover", 1.0, "AAA")
    )


def test_leading_minus_inverts_one_leg_only() -> None:
    """``-turnover`` flips that factor and multiplies the global sign."""
    ctx = _split_ctx()
    for sym in ("AAA", "BBB"):
        mixed = fund_score(ctx, ["fcfmarg_roc", "-turnover"], 1.0, sym)
        expected = (
            fund_score(ctx, "fcfmarg_roc", 1.0, sym)
            + fund_score(ctx, "turnover", -1.0, sym)
        ) / 2.0
        assert mixed == pytest.approx(expected)
        assert fund_score(ctx, ["-turnover"], 1.0, sym) == pytest.approx(
            fund_score(ctx, "turnover", -1.0, sym)
        )


def test_ttm_ratio_rejects_mismatched_period_ends() -> None:
    """A ratio over windows ending years apart is None, not a plausible number."""
    numerator = _annual_series("net_income", 10.0, "2023-12-31")
    aligned = _annual_series("revenue", 100.0, "2023-12-31")
    shifted = _annual_series("revenue", 100.0, "2025-12-31")
    assert _same_period(_ts("2023-12-31"), _ts("2024-01-05"))
    assert not _same_period(_ts("2023-12-31"), _ts("2025-12-31"))
    assert _ttm_ratio(numerator, aligned) == pytest.approx(0.1)
    assert _ttm_ratio(numerator, shifted) is None


def test_ends_a_lag_before_rejects_prior_leg_not_one_year_back() -> None:
    """A prior window three years back is not the year-ago comparable."""
    later = _Window(value=1.0, end=_ts("2025-12-31"))
    one_year_back = _Window(value=1.0, end=_ts("2024-12-31"))
    three_years_back = _Window(value=1.0, end=_ts("2022-12-31"))
    assert _ends_a_lag_before(later, one_year_back, 1)
    assert not _ends_a_lag_before(later, three_years_back, 1)
