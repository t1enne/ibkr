"""Table tests for the pure candle matcher."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import pytest

from src.exec.matching import match_bar, match_price
from src.exec.types import (
    BarPrices,
    OrderRequest,
    OrderSide,
    OrderType,
    TimeInForce,
)

TS = pd.Timestamp("2025-01-02 15:00")


def _order(side: OrderSide, order_type: OrderType, limit: float | None = None):
    return OrderRequest(
        symbol="AAPL",
        side=side,
        qty=10.0,
        order_type=order_type,
        order_ref="strat-20250102T1500-000",
        limit_price=limit,
        tif=TimeInForce.DAY,
    )


def _bars(open_: float, high: float, low: float) -> pd.DataFrame:
    return pd.DataFrame(
        {"open": [open_], "high": [high], "low": [low], "close": [open_]},
        index=pd.DatetimeIndex([TS]),
    )


def test_mkt_fills_at_open() -> None:
    fill = match_bar(_order(OrderSide.BUY, OrderType.MKT), _bars(100.0, 105.0, 95.0))
    assert fill is not None
    assert fill.price == 100.0
    assert fill.qty == 10.0
    assert fill.symbol == "AAPL"
    assert fill.timestamp == TS


def test_lmt_buy_touched_fills_at_limit() -> None:
    order = _order(OrderSide.BUY, OrderType.LMT, limit=97.0)
    fill = match_bar(order, _bars(100.0, 105.0, 95.0))
    assert fill is not None
    assert fill.price == 97.0  # min(limit, open)


def test_lmt_buy_gap_through_fills_better_at_open() -> None:
    # Bar gapped through the limit in our favour: fill at the open (better).
    order = _order(OrderSide.BUY, OrderType.LMT, limit=90.0)
    fill = match_bar(order, _bars(80.0, 82.0, 75.0))
    assert fill is not None
    assert fill.price == 80.0  # min(90, 80): better than the limit


def test_lmt_buy_missed_is_none() -> None:
    order = _order(OrderSide.BUY, OrderType.LMT, limit=90.0)
    assert match_bar(order, _bars(100.0, 105.0, 95.0)) is None


def test_lmt_sell_touched_fills_at_limit() -> None:
    order = _order(OrderSide.SELL, OrderType.LMT, limit=103.0)
    fill = match_bar(order, _bars(100.0, 105.0, 95.0))
    assert fill is not None
    assert fill.price == 103.0  # max(limit, open)


def test_lmt_sell_gap_through_fills_better_at_open() -> None:
    order = _order(OrderSide.SELL, OrderType.LMT, limit=110.0)
    fill = match_bar(order, _bars(120.0, 125.0, 118.0))
    assert fill is not None
    assert fill.price == 120.0  # max(110, 120): better than the limit


def test_lmt_sell_missed_is_none() -> None:
    order = _order(OrderSide.SELL, OrderType.LMT, limit=110.0)
    assert match_bar(order, _bars(100.0, 105.0, 95.0)) is None


def test_lmt_without_limit_never_fills() -> None:
    order = _order(OrderSide.BUY, OrderType.LMT, limit=None)
    assert match_bar(order, _bars(100.0, 105.0, 95.0)) is None


def test_empty_bars_is_none() -> None:
    order = _order(OrderSide.BUY, OrderType.MKT)
    assert match_bar(order, pd.DataFrame()) is None


@dataclass(frozen=True)
class MatchCase:
    """One ``match_price`` table row: the order, the bar, and the price it fills at."""

    order_type: OrderType
    side: OrderSide
    limit: float | None
    bar: BarPrices
    expected: float | None


#: Bars are (open, high, low); the table reuses these two shapes.
_INSIDE_BAR = BarPrices(open_=100.0, high=105.0, low=95.0)
_SHALLOW_BAR = BarPrices(open_=100.0, high=105.0, low=99.0)


@pytest.mark.parametrize(
    "case",
    [
        MatchCase(OrderType.MKT, OrderSide.BUY, None, _INSIDE_BAR, 100.0),
        MatchCase(OrderType.LMT, OrderSide.BUY, 97.0, _INSIDE_BAR, 97.0),
        MatchCase(OrderType.LMT, OrderSide.BUY, 98.0, _SHALLOW_BAR, None),
        # Exact touch (low == limit) is a fill: the matcher is non-strict.
        MatchCase(OrderType.LMT, OrderSide.BUY, 95.0, _INSIDE_BAR, 95.0),
        # An LMT with no limit price never fills.
        MatchCase(OrderType.LMT, OrderSide.BUY, None, _INSIDE_BAR, None),
        MatchCase(OrderType.LMT, OrderSide.SELL, 103.0, _INSIDE_BAR, 103.0),
        # Exact touch (high == limit) is a fill: the matcher is non-strict.
        MatchCase(OrderType.LMT, OrderSide.SELL, 105.0, _INSIDE_BAR, 105.0),
        MatchCase(OrderType.LMT, OrderSide.SELL, 106.0, _INSIDE_BAR, None),
    ],
)
def test_match_price_table(case: MatchCase) -> None:
    order = _order(case.side, case.order_type, case.limit)
    assert match_price(order, case.bar) == case.expected
