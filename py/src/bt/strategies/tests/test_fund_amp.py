"""Fundamentals amplifier invariants that would silently corrupt a sized run.

Methodology: literal offline fixtures only -- a synthetic cross-section for
conservation, hand-built annual ``SeriesPIT`` rows for period alignment, and a
real ``StrategyContext`` over an empty fundamentals store for the missing-read
case. No DB, no network, no engine.
"""

from __future__ import annotations

from typing import cast

import pandas as pd
import pytest

from src.bt.state import BacktestState, Candle, create_initial_portfolio
from src.bt.strategies._fund_amp import (
    FundTilt,
    _ends_a_lag_before,
    _same_period,
    _ttm_ratio,
    _Window,
    fund_mult,
    fund_score,
    pct_rank,
)
from src.bt.strategies.dsl import StrategyContext
from src.bt.strategies.fundamentals_context import Fundamentals, SeriesPIT
from src.bt.strategies.ta_context import TaContext
from src.bt.strategies.types import DslEnv, TaInit
from src.data.fundamentals.schema import FundamentalRow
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
    ta = TaContext.from_data(data, TaInit(symbols=("AAA",), base_interval="1d"))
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
        state,
        candle,
        DslEnv(
            params=None,
            ta=ta,
            symbols=("AAA", "BBB"),
            interval="1d",
            fundamentals=Fundamentals.build({}),
        ),
    )
    ctx.shared = {}
    return ctx


def test_fund_mult_is_conserved_over_cross_section() -> None:
    """Sum of ``fund_mult / mean_mult`` over the cohort equals n."""
    vals = {"AAA": 0.01, "BBB": 0.02, "CCC": 0.03, "DDD": 0.04, "EEE": 0.05}
    mults = [fund_mult(1.0, pct_rank(vals, sym)) for sym in vals]
    mean_mult = sum(mults) / len(mults)
    assert sum(m / mean_mult for m in mults) == pytest.approx(len(vals))


def test_missing_fundamental_read_is_neutral_one() -> None:
    """No filing on file -> multiplier exactly 1.0, never 0."""
    assert fund_score(_empty_ctx(), "AAA", FundTilt("fcfmarg_roc", 1.0)) == 1.0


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
