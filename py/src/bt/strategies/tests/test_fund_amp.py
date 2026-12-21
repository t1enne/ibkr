"""Fundamentals amplifier invariants that would silently corrupt a sized run.

Methodology: literal offline fixtures only -- hand-built ``FundamentalRow`` rows
over a real ``Fundamentals`` store, read through ``fund_series_at`` (the
filing-step path, one bar per metric) and through ``fund_score`` over a one-bar
``StrategyContext`` for the cross-section rules. The price-cache test uses a
two-bar ``CandleStore`` whose cursor is advanced by hand. No DB, no network.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import numpy as np
import pandas as pd
import pytest

from src.bt.engine.candle_store import CandleStore
from src.bt.state import BacktestState, Candle, create_initial_portfolio
from src.bt.strategies._fund_amp import (
    FundMetric,
    FundTilt,
    _metric_value,
    fund_cross_section,
    fund_score,
    fund_series_at,
    fund_ttm,
)
from src.bt.strategies.dsl import StrategyContext
from src.bt.strategies.fundamentals_context import Fundamentals
from src.bt.strategies.ta_context import TaContext
from src.bt.strategies.types import DslEnv, TaInit
from src.data.fundamentals.schema import Form, FundamentalRow, Statement
from src.utils import parse_timestamp


def _row(
    statement: Statement,
    field: str,
    value: float,
    end: str,
    *,
    filed: str | None = None,
    span_days: int = 364,
    form: Form = "10-K",
    ticker: str = "AAA",
) -> FundamentalRow:
    """One filed fact, filed at its period end by default."""
    end_ts = parse_timestamp(end)
    start = (end_ts - pd.Timedelta(days=span_days)).date()
    return FundamentalRow(
        ticker=ticker,
        statement=statement,
        field=field,
        value=value,
        period_start=parse_timestamp(str(start)),
        period_end=end_ts,
        filed=parse_timestamp(filed if filed is not None else end),
        form=form,
    )


def _flows(
    fy: float, q1_now: float | None, q1_prior: float | None, field: str
) -> list[FundamentalRow]:
    """FY2023 plus optional Q1-2024 / Q1-2023 rows for one income field."""
    quarters = [("2024-03-31", q1_now), ("2023-03-31", q1_prior)]
    return [_row("income", field, fy, "2023-12-31")] + [
        _row("income", field, v, end, span_days=90, form="10-Q")
        for end, v in quarters
        if v is not None
    ]


def _at(rows: list[FundamentalRow], kind: FundMetric) -> float:
    """``kind``'s value for AAA on the filing-step path, at one late bar."""
    store = Fundamentals.build({"AAA": rows})
    return float(fund_series_at(store, "AAA", kind, [parse_timestamp("2025-01-02")])[0])


def _ta_frame(closes: dict[str, list[float]], stamps: list[str]) -> pd.DataFrame:
    """MultiIndex-column OHLCV frame with ``closes`` per symbol over ``stamps``."""
    data = pd.DataFrame(
        {
            (sym, field): values
            for sym, values in closes.items()
            for field, values in (
                ("open", values),
                ("high", values),
                ("low", values),
                ("close", values),
                ("volume", [1_000.0] * len(values)),
            )
        },
        index=pd.DatetimeIndex([parse_timestamp(s) for s in stamps]),
    )
    data.columns = pd.MultiIndex.from_tuples(data.columns)
    return data


def _ctx(
    rows: dict[str, list[FundamentalRow]],
    closes: dict[str, float],
    cursor: Callable[[], pd.Timestamp | None] | None = None,
    ta: TaContext | None = None,
) -> StrategyContext:
    """Context over ``ta`` (built one-bar from ``closes``) and a store from ``rows``."""
    syms = tuple(closes)
    if ta is None:
        frame = _ta_frame({s: [p] for s, p in closes.items()}, ["2024-12-31"])
        ta = TaContext.from_data(frame, TaInit(symbols=syms, base_interval="1d"))
    stamp = parse_timestamp("2024-12-31")
    portfolio = create_initial_portfolio(
        initial_capital=10_000.0, start_timestamp=stamp
    )
    state = cast(BacktestState, type("S", (), {"portfolio": portfolio})())
    candle = Candle(
        timestamp=stamp,
        symbol=syms[0],
        open=100.0,
        high=100.0,
        low=100.0,
        close=100.0,
        volume=1_000.0,
        interval="1d",
    )
    env = DslEnv(
        params=None,
        ta=ta,
        symbols=syms,
        interval="1d",
        fundamentals=Fundamentals.build(rows, cursor=cursor),
    )
    ctx = StrategyContext(state, candle, env)
    ctx.shared = {}
    return ctx


def _two_bar_ctx(
    rows: dict[str, list[FundamentalRow]],
) -> tuple[StrategyContext, CandleStore]:
    """Two-bar AAA context over a cursor-advanceable ``CandleStore``."""
    stamps = ["2024-12-31", "2025-01-02"]
    closes = [10.0, 20.0]
    ta = TaContext.from_data(
        _ta_frame({"AAA": closes}, stamps),
        TaInit(symbols=("AAA",), base_interval="1d"),
    )
    cols: dict[str, np.ndarray] = {
        "timestamp": np.array(
            [parse_timestamp(s).to_datetime64() for s in stamps],
            dtype="datetime64[ms]",
        ),
        **{
            f: np.array(closes, dtype=np.float64)
            for f in ("open", "high", "low", "close")
        },
        "volume": np.array([1_000.0, 1_000.0], dtype=np.float64),
        "_len": np.array([len(stamps)], dtype=np.int64),
    }
    store = CandleStore({("AAA", "1d"): cols})
    ta.bind(store)
    return _ctx(rows, {"AAA": closes[0]}, ta=ta), store


def test_ttm_rolls_interim_and_rejects_unalignable() -> None:
    """FY + Q1 - Q1_prior rolls; an unclosable or unaligned window is NaN."""
    rolled = _flows(100.0, 30.0, 25.0, "revenue") + _flows(
        10.0, 3.0, 2.0, "operating_income"
    )
    assert _at(rolled, "opmarg") == pytest.approx(11.0 / 105.0)
    annual = _flows(100.0, None, None, "revenue") + _flows(
        10.0, None, None, "operating_income"
    )
    assert _at(annual, "opmarg") == pytest.approx(0.10)
    no_prior = _flows(100.0, 30.0, None, "revenue") + _flows(
        10.0, 3.0, None, "operating_income"
    )
    assert np.isnan(_at(no_prior, "opmarg"))
    mismatched = [
        _row("income", "net_income", 5.0, "2024-12-31"),
        _row("income", "revenue", 100.0, "2024-06-30"),
    ]
    assert np.isnan(_at(mismatched, "netmargin"))
    stale = [
        _row("income", "revenue", 90.0, "2021-12-31"),
        _row("income", "revenue", 100.0, "2024-12-31"),
    ]
    assert np.isnan(_at(stale, "revyoy"))


def test_non_positive_base_is_none_and_neutral() -> None:
    """A non-positive base reads NaN on the series and scores exactly 1.0."""
    cases: list[tuple[list[FundamentalRow], FundMetric]] = [
        (
            [
                _row("income", "revenue", -10.0, "2023-12-31"),
                _row("income", "revenue", 50.0, "2024-12-31"),
            ],
            "revyoy",
        ),
        (
            [
                _row("income", "net_income", 5.0, "2024-12-31"),
                _row("income", "revenue", 0.0, "2024-12-31"),
            ],
            "netmargin",
        ),
        (
            [
                _row("balance", "shares_outstanding", 100.0, "2023-12-31"),
                _row("balance", "shares_outstanding", 0.0, "2024-12-31"),
            ],
            "sharesgrowth",
        ),
        (
            [
                _row("cashflow", "operating_cash_flow", 10.0, "2024-12-31"),
                _row("income", "net_income", 5.0, "2024-12-31"),
                _row("balance", "assets", 0.0, "2024-12-31"),
            ],
            "accruals",
        ),
    ]
    for rows, kind in cases:
        assert np.isnan(_at(rows, kind)), kind
    # Two READABLE names beside the zero-asset one, so the neutral 1.0 is not a
    # tautology of a one-name cross-section: AAA must be absent and the other two
    # must move off 1.0.
    store_rows = {
        "AAA": cases[-1][0],
        **{
            sym: [
                _row("cashflow", "operating_cash_flow", ocf, "2024-12-31", ticker=sym),
                _row("income", "net_income", 10.0, "2024-12-31", ticker=sym),
                _row("balance", "assets", 100.0, "2024-12-31", ticker=sym),
            ]
            for sym, ocf in (("BBB", 20.0), ("CCC", 10.0))
        },
    }
    ctx = _ctx(store_rows, {"AAA": 10.0, "BBB": 10.0, "CCC": 10.0})
    tilt = FundTilt("accruals", 1.0)
    assert set(fund_cross_section(ctx, tilt).pct) == {"BBB", "CCC"}
    assert fund_score(ctx, "AAA", tilt) == 1.0
    assert fund_score(ctx, "BBB", tilt) != pytest.approx(1.0)


def test_conservation_and_missing_absent() -> None:
    """Readable names average 1.0; a name with no filing is absent and neutral."""
    rows = {
        sym: [
            _row("income", "net_income", ni, "2024-12-31", ticker=sym),
            _row("income", "revenue", 100.0, "2024-12-31", ticker=sym),
        ]
        for sym, ni in (("AAA", 10.0), ("BBB", 30.0))
    }
    ctx = _ctx(rows, {"AAA": 10.0, "BBB": 10.0, "CCC": 10.0})
    tilt = FundTilt("netmargin", 1.0)
    assert set(fund_cross_section(ctx, tilt).pct) == {"AAA", "BBB"}
    scores = [fund_score(ctx, sym, tilt) for sym in ("AAA", "BBB")]
    assert sum(scores) / len(scores) == pytest.approx(1.0)
    assert fund_score(ctx, "CCC", tilt) == 1.0


def test_inverted_metrics_rank_lower_better() -> None:
    """AAA is the worst name in every fixture and must rank last.

    ``accruals`` and ``sharesgrowth`` invert (higher is worse) while ``fcfyield``
    does not: a lost inversion would flip AAA to the top of the first two.
    """
    closes = {"AAA": 10.0, "BBB": 10.0, "CCC": 10.0}
    accrual = _ctx(
        {
            sym: [
                _row("cashflow", "operating_cash_flow", v, "2024-12-31", ticker=sym),
                _row("income", "net_income", 10.0, "2024-12-31", ticker=sym),
                _row("balance", "assets", 100.0, "2024-12-31", ticker=sym),
            ]
            for sym, v in (("AAA", 30.0), ("BBB", 20.0), ("CCC", 10.0))
        },
        closes,
    )
    shares = _ctx(
        {
            sym: [
                _row("balance", "shares_outstanding", 100.0, "2023-12-31", ticker=sym),
                _row("balance", "shares_outstanding", now, "2024-12-31", ticker=sym),
            ]
            for sym, now in (("AAA", 110.0), ("BBB", 100.0), ("CCC", 95.0))
        },
        closes,
    )
    fcf = _ctx(
        {
            sym: [
                _row("cashflow", "free_cash_flow", v, "2024-12-31", ticker=sym),
                _row("balance", "shares_outstanding", 100.0, "2024-12-31", ticker=sym),
            ]
            for sym, v in (("AAA", 20.0), ("BBB", 50.0), ("CCC", 80.0))
        },
        closes,
    )
    for ctx, kind in (
        (accrual, "accruals"),
        (shares, "sharesgrowth"),
        (fcf, "fcfyield"),
    ):
        tilt = FundTilt(kind, 1.0)
        a, b, c = (fund_score(ctx, s, tilt) for s in ("AAA", "BBB", "CCC"))
        assert a < b < c, kind


def test_roc_is_a_percentage_point_difference() -> None:
    """Margins 0.02 -> 0.03 is +0.01 (pp as a fraction), never +0.5 (relative)."""
    margin = [
        _row("income", "revenue", 100.0, "2023-12-31"),
        _row("income", "net_income", 2.0, "2023-12-31"),
        _row("income", "revenue", 100.0, "2024-12-31"),
        _row("income", "net_income", 3.0, "2024-12-31"),
    ]
    assert _at(margin, "netmarg_roc") == pytest.approx(0.01)
    assets = [
        _row("balance", "assets", 100.0, "2023-12-31"),
        _row("balance", "assets", 100.0, "2024-12-31"),
    ]
    assert _at(margin + assets, "roa_roc") == pytest.approx(0.01)


def test_weekly_filer_drift_is_still_aligned() -> None:
    """52/53-week drift is tolerated by both period gates."""
    # A five-day period-end drift (2023-12-31 vs 2024-01-05) still aligns.
    drift = [
        _row("income", "net_income", 5.0, "2024-01-05"),
        _row("income", "revenue", 100.0, "2023-12-31"),
    ]
    assert _at(drift, "netmargin") == pytest.approx(0.05)
    # The prior leg is pinned 350 days back (not 365), so a fiscal year ending
    # 2023-01-06 is picked as the year-ago comparable of one ending 2024-01-05.
    weekly = [
        _row("income", "revenue", 90.0, "2023-01-06"),
        _row("income", "revenue", 100.0, "2024-01-05"),
    ]
    assert _at(weekly, "revyoy") == pytest.approx(10.0 / 90.0)


def test_visibility_follows_store_cursor() -> None:
    """A filing after the cursor is invisible: neutral before, ranked after."""
    rows = {
        sym: [
            _row(
                "balance",
                "shares_outstanding",
                100.0,
                "2023-12-31",
                filed="2024-02-15",
                ticker=sym,
            ),
            _row(
                "balance",
                "shares_outstanding",
                now,
                "2024-12-31",
                filed="2025-02-15",
                ticker=sym,
            ),
        ]
        for sym, now in (("AAA", 95.0), ("BBB", 105.0))
    }
    closes = {"AAA": 10.0, "BBB": 10.0}
    tilt = FundTilt("sharesgrowth", 1.0)
    before = _ctx(rows, closes, cursor=lambda: parse_timestamp("2024-12-15"))
    assert fund_score(before, "AAA", tilt) == 1.0
    assert fund_score(before, "BBB", tilt) == 1.0
    after = _ctx(rows, closes, cursor=lambda: parse_timestamp("2025-02-20"))
    assert fund_score(after, "AAA", tilt) > fund_score(after, "BBB", tilt)
    assert fund_score(after, "AAA", tilt) != pytest.approx(1.0)


def test_curve_cache_follows_the_cursor() -> None:
    """A cached curve must not outlive a cursor move that reveals a filing."""
    probe: list[pd.Timestamp | None] = [parse_timestamp("2024-06-01")]
    rows = {
        "AAA": [
            _row("income", "revenue", 100.0, "2023-12-31", filed="2024-02-15"),
            _row("income", "revenue", 130.0, "2024-12-31", filed="2025-02-15"),
        ]
    }
    ctx = _ctx(rows, {"AAA": 10.0}, cursor=lambda: probe[0])
    assert fund_ttm(ctx, "AAA", "revenue") == pytest.approx(100.0)
    # Repeat read at the same cursor is the cached curve, not a reparse.
    assert fund_ttm(ctx, "AAA", "revenue") == pytest.approx(100.0)
    probe[0] = parse_timestamp("2025-06-01")
    assert fund_ttm(ctx, "AAA", "revenue") == pytest.approx(130.0)


def test_price_metric_is_rejected_on_the_series_path() -> None:
    """``fcfyield`` needs a cursor close, so both series gates refuse it."""
    rows = {
        "AAA": [
            _row("cashflow", "free_cash_flow", 50.0, "2024-12-31"),
            _row("balance", "shares_outstanding", 100.0, "2024-12-31"),
        ]
    }
    store = Fundamentals.build(rows)
    with pytest.raises(ValueError, match="price-dependent"):
        fund_series_at(store, "AAA", "fcfyield", [parse_timestamp("2025-01-02")])
    ctx = _ctx(rows, {"AAA": 10.0})
    # The name gate refuses it up front, before any filing is even placed.
    with pytest.raises(ValueError, match="unknown or price-dependent"):
        ctx.ta._fundamental_series("fcfyield", "AAA", "1d")
    # The per-bar path still serves it: that is where a close is bound.
    assert _metric_value(ctx, "AAA", "fcfyield") == pytest.approx(0.05)


def test_price_metric_recomputes_on_close_move() -> None:
    """A doubled close halves the yield; unaligned shares stays neutral."""
    rows = {
        "AAA": [
            _row("cashflow", "free_cash_flow", 50.0, "2024-12-31"),
            _row("balance", "shares_outstanding", 100.0, "2024-12-31"),
        ]
    }
    ctx, store = _two_bar_ctx(rows)
    store.advance(parse_timestamp("2024-12-31"))
    assert _metric_value(ctx, "AAA", "fcfyield") == pytest.approx(0.05)
    store.advance(parse_timestamp("2025-01-02"))
    assert _metric_value(ctx, "AAA", "fcfyield") == pytest.approx(0.025)

    # Two READABLE names beside the unaligned one, so AAA's absence and the
    # ranked outcome are both observable: were the shares wrongly matched to the
    # nearest period, AAA would enter pct and move BBB/CCC's percentiles.
    unaligned = {
        "AAA": [
            _row("cashflow", "free_cash_flow", 50.0, "2024-12-31"),
            _row(
                "balance",
                "shares_outstanding",
                100.0,
                "2024-09-30",
                span_days=90,
                form="10-Q",
            ),
        ],
        **{
            sym: [
                _row("cashflow", "free_cash_flow", fcf, "2024-12-31", ticker=sym),
                _row("balance", "shares_outstanding", 100.0, "2024-12-31", ticker=sym),
            ]
            for sym, fcf in (("BBB", 20.0), ("CCC", 80.0))
        },
    }
    closes = {"AAA": 10.0, "BBB": 10.0, "CCC": 10.0}
    ctx = _ctx(unaligned, closes)
    tilt = FundTilt("fcfyield", 1.0)
    assert set(fund_cross_section(ctx, tilt).pct) == {"BBB", "CCC"}
    assert fund_score(ctx, "AAA", tilt) == pytest.approx(1.0)
    assert fund_score(ctx, "BBB", tilt) < 1.0 < fund_score(ctx, "CCC", tilt)
