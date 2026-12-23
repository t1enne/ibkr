from __future__ import annotations

from dataclasses import replace
from typing import cast

import pandas as pd
import pytest

from src.bt.exchange import default_exchange
from src.bt.state import (
    ActionType,
    BacktestState,
    Candle,
    ExecutionParams,
    PortfolioState,
    Position,
    create_initial_portfolio,
)
from src.bt.strategies.dsl import StrategyContext
from src.bt.strategies.ta_context import TaContext
from src.bt.strategies.types import CloseSpec, DslEnv, TaInit
from src.bt.strategies.utils import close as legacy_close

TS = cast(pd.Timestamp, pd.Timestamp("2024-01-02"))
PRICE = 100.0
#: Default friction: 5 bps spread + 2 bps slippage, non-adverse (a close is
#: never "adverse" under ``_adverse_move``), so one side costs 4.5 bps.
ONE_SIDE = (5.0 / 2.0 + 2.0) / 10_000.0


def _ta(price: float) -> TaContext:
    data = pd.DataFrame(
        {
            "open": [price],
            "high": [price],
            "low": [price],
            "close": [price],
            "volume": [1_000.0],
        },
        index=pd.DatetimeIndex([TS]),
    )
    data.columns = pd.MultiIndex.from_product([["AAA"], data.columns])
    return TaContext.from_data(data, TaInit(symbols=("AAA",), base_interval="1d"))


def _ctx(side: ActionType, price: float) -> StrategyContext:
    seed = create_initial_portfolio(
        initial_capital=10_000.0,
        start_timestamp=cast(pd.Timestamp, pd.Timestamp("2024-01-01")),
    )
    position = Position(
        symbol="AAA",
        qty=10.0,
        entry_price=price,
        entry_time=cast(pd.Timestamp, pd.Timestamp("2024-01-01")),
        stop_loss=None,
        take_profit=None,
        last_price=price,
        type=side,
        position_id="AAA_lot_0",
    )
    portfolio = PortfolioState(
        cash=seed.cash,
        positions={"AAA": (position,)},
        trades=seed.trades,
        equity_curve=seed.equity_curve,
        initial_capital=seed.initial_capital,
    )
    state = cast(BacktestState, type("S", (), {"portfolio": portfolio})())
    return StrategyContext(
        state,
        Candle(
            timestamp=TS,
            symbol="AAA",
            open=price,
            high=price,
            low=price,
            close=price,
            volume=1_000.0,
            interval="1d",
        ),
        DslEnv(
            params=None,
            ta=_ta(price),
            symbols=("AAA",),
            interval="1d",
        ),
    )


def _executed(signal, price: float) -> float:
    fill = default_exchange().execute_signal(
        signal,
        Candle(
            timestamp=TS,
            symbol=signal.symbol,
            open=price,
            high=price,
            low=price,
            close=price,
            volume=1_000.0,
            interval="1d",
        ),
        ExecutionParams(),
    )
    return fill.executed_price


def test_short_cover_pays_buy_side_friction() -> None:
    ctx = _ctx(ActionType.short, PRICE)
    ctx.close("AAA", CloseSpec(reason="rule"))
    signal = ctx._signals[0]
    assert signal.position_side is ActionType.short

    assert _executed(signal, PRICE) == pytest.approx(PRICE * (1.0 + ONE_SIDE))

    # The pre-fix shape: no side at all, so the fill leaned SELL on a cover.
    stale = replace(signal, position_side=None)
    assert _executed(stale, PRICE) == pytest.approx(PRICE * (1.0 - ONE_SIDE))


def test_long_close_pays_sell_side_friction() -> None:
    ctx = _ctx(ActionType.long, PRICE)
    ctx.close("AAA", CloseSpec(reason="rule"))
    signal = ctx._signals[0]
    assert signal.position_side is ActionType.long

    assert _executed(signal, PRICE) == pytest.approx(PRICE * (1.0 - ONE_SIDE))


def _position(side: ActionType) -> Position:
    return Position(
        symbol="AAA",
        qty=10.0,
        entry_price=PRICE,
        entry_time=cast(pd.Timestamp, pd.Timestamp("2024-01-01")),
        stop_loss=None,
        take_profit=None,
        last_price=PRICE,
        type=side,
        position_id="AAA_lot_0",
    )


def _candle() -> Candle:
    return Candle(
        timestamp=TS,
        symbol="AAA",
        open=PRICE,
        high=PRICE,
        low=PRICE,
        close=PRICE,
        volume=1_000.0,
        interval="1d",
    )


def test_legacy_close_helper_stamps_lot_side() -> None:
    cover = legacy_close(_candle(), _position(ActionType.short), reason="rule")[0]
    assert cover.position_side is ActionType.short
    assert _executed(cover, PRICE) == pytest.approx(PRICE * (1.0 + ONE_SIDE))

    exit_long = legacy_close(_candle(), _position(ActionType.long), reason="rule")[0]
    assert exit_long.position_side is ActionType.long
    assert _executed(exit_long, PRICE) == pytest.approx(PRICE * (1.0 - ONE_SIDE))
