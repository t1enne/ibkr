"""Table tests for the pure candle matcher."""

from __future__ import annotations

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


_INSIDE = BarPrices(open_=100.0, high=105.0, low=95.0)
_SHALLOW = BarPrices(open_=100.0, high=105.0, low=99.0)
_GAPPED_UP = BarPrices(open_=80.0, high=82.0, low=75.0)
_GAPPED_DOWN = BarPrices(open_=120.0, high=125.0, low=118.0)
_Case = tuple[OrderSide, OrderType, float | None, BarPrices]


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ((OrderSide.BUY, OrderType.MKT, None, _INSIDE), 100.0),
        ((OrderSide.BUY, OrderType.LMT, 97.0, _INSIDE), 97.0),
        # Exact touch (low == limit) is a fill: the matcher is non-strict.
        ((OrderSide.BUY, OrderType.LMT, 95.0, _INSIDE), 95.0),
        ((OrderSide.BUY, OrderType.LMT, 98.0, _SHALLOW), None),
        # Gapped through the limit in our favour: fills at the better open.
        ((OrderSide.BUY, OrderType.LMT, 90.0, _GAPPED_UP), 80.0),
        ((OrderSide.BUY, OrderType.LMT, None, _INSIDE), None),
        ((OrderSide.SELL, OrderType.LMT, 103.0, _INSIDE), 103.0),
        ((OrderSide.SELL, OrderType.LMT, 105.0, _INSIDE), 105.0),
        ((OrderSide.SELL, OrderType.LMT, 106.0, _INSIDE), None),
        ((OrderSide.SELL, OrderType.LMT, 110.0, _GAPPED_DOWN), 120.0),
    ],
)
def test_match_price_table(case: _Case, expected: float | None) -> None:
    side, order_type, limit, bar = case
    assert match_price(_order(side, order_type, limit), bar) == expected


def test_match_bar_wraps_the_price_in_a_fill_or_none() -> None:
    fill = match_bar(_order(OrderSide.BUY, OrderType.MKT), _bars(100.0, 105.0, 95.0))
    assert fill is not None
    assert (fill.price, fill.qty, fill.symbol, fill.timestamp) == (
        100.0,
        10.0,
        "AAPL",
        TS,
    )
    missed = _order(OrderSide.SELL, OrderType.LMT, 110.0)
    assert match_bar(missed, _bars(100.0, 105.0, 95.0)) is None
    assert match_bar(_order(OrderSide.BUY, OrderType.MKT), pd.DataFrame()) is None
