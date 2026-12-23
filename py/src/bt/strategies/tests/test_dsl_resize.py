from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import pandas as pd
import pytest

from src.bt.state import (
    ActionType,
    BacktestState,
    Candle,
    PortfolioState,
    Position,
    create_initial_portfolio,
)
from src.bt.strategies.dsl import StrategyContext
from src.bt.strategies.ta_context import TaContext
from src.bt.strategies.types import DslEnv, OrderSpec, ResizeSpec, TaInit


def _ts(value: str) -> pd.Timestamp:
    return cast(pd.Timestamp, pd.Timestamp(value))


def _ta(price: float) -> TaContext:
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
    return TaContext.from_data(data, TaInit(symbols=("AAA",), base_interval="1d"))


def _ctx(
    portfolio: PortfolioState, price: float, cash: float | None = None
) -> StrategyContext:
    if cash is not None:
        portfolio = PortfolioState(
            cash=cash,
            positions=portfolio.positions,
            trades=portfolio.trades,
            equity_curve=portfolio.equity_curve,
            initial_capital=portfolio.initial_capital,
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
    return StrategyContext(
        state,
        candle,
        DslEnv(
            params=None,
            ta=_ta(price),
            symbols=("AAA",),
            interval="1d",
        ),
    )


@dataclass(frozen=True)
class _Lot:
    side: ActionType
    qty: float
    entry: float = 100.0
    last: float = 100.0


def _lot(spec: _Lot) -> PortfolioState:
    portfolio = create_initial_portfolio(
        initial_capital=10_000.0, start_timestamp=_ts("2024-01-01")
    )
    position = Position(
        symbol="AAA",
        qty=spec.qty,
        entry_price=spec.entry,
        entry_time=_ts("2024-01-01"),
        stop_loss=None,
        take_profit=None,
        last_price=spec.last,
        type=spec.side,
        position_id="AAA_lot_0",
    )
    return PortfolioState(
        cash=portfolio.cash,
        positions={"AAA": (position,)},
        trades=portfolio.trades,
        equity_curve=portfolio.equity_curve,
        initial_capital=portfolio.initial_capital,
    )


def test_resize_refuses_a_short_book():
    ctx = _ctx(_lot(_Lot(ActionType.short, 100.0)), price=100.0)
    with pytest.raises(ValueError, match="long-only"):
        ctx.resize("AAA", ResizeSpec(0.5))


def test_resize_values_a_short_at_the_engine_value():
    # 100 shares short at 100, now 120: unrealized -2,000 on a 10,000 book.
    portfolio = _lot(_Lot(ActionType.short, 100.0, last=120.0))
    ctx = _ctx(portfolio, price=120.0)
    position_value = ctx.current_equity() - portfolio.cash
    assert position_value == pytest.approx(100.0 * (2 * 100.0 - 120.0))  # +8,000
    # The pre-fix formula (qty * last) said +12,000 -- a losing short marked UP.
    assert position_value != pytest.approx(100.0 * 120.0)


def test_resize_flat_book_emits_one_long_of_the_target_weight():
    ctx = _ctx(
        create_initial_portfolio(
            initial_capital=10_000.0, start_timestamp=_ts("2024-01-01")
        ),
        price=100.0,
    )
    ctx.resize("AAA", ResizeSpec(0.5))
    signals = ctx._signals
    assert len(signals) == 1
    assert signals[0].action == ActionType.long
    assert signals[0].qty == pytest.approx(50.0)  # 50% of 10,000 at 100


def test_resize_held_book_emits_a_signed_delta():
    ctx = _ctx(_lot(_Lot(ActionType.long, 10.0)), price=100.0, cash=5_000.0)
    # equity = 5,000 cash + 1,000 position = 6,000; 50% = 30 shares.
    ctx.resize("AAA", ResizeSpec(0.5))
    signals = ctx._signals
    assert len(signals) == 1
    assert signals[0].action == ActionType.rebalance
    assert signals[0].qty == pytest.approx(20.0)
    assert signals[0].position_id == "AAA_lot_0"


def test_resize_buy_is_capped_by_cash():
    ctx = _ctx(_lot(_Lot(ActionType.long, 10.0)), price=100.0, cash=500.0)
    # equity = 500 + 1,000 = 1,500; a 99% target wants 14.85 shares (+4.85),
    # which costs 485 <= 500 * (1 - 0.01) = 495, so the cap does not bind here.
    ctx.resize("AAA", ResizeSpec(0.99))
    assert ctx._signals[0].qty == pytest.approx(4.85)
    # A 100%-of-equity target on a 50 book: the requested 0.5 shares is trimmed
    # to what the cash reserve allows, and the emitted buy never exceeds it.
    ctx = _ctx(
        create_initial_portfolio(
            initial_capital=50.0, start_timestamp=_ts("2024-01-01")
        ),
        price=100.0,
    )
    ctx.resize("AAA", ResizeSpec(1.0))
    assert len(ctx._signals) == 1
    assert ctx._signals[0].qty < 0.5, "the request was trimmed by the cash cap"
    assert ctx._signals[0].qty * 100.0 <= 50.0 * 0.99 + 1e-9


def test_resize_does_not_re_emit_a_dust_add_every_bar():
    # Book: 1,000.0 cash -- wait, the stub case is the point, so: a lot worth
    # 826.9787 * 120.25 and 0.0314 of cash (the measured RBAA bar).
    ctx = _ctx(
        _lot(_Lot(ActionType.long, 826.9787, last=120.25)), price=120.25, cash=0.0314
    )
    ctx.resize("AAA", ResizeSpec(1.0))
    assert ctx._signals == [], "a sub-dollar surplus buys no shares: emit nothing"


def test_resize_add_never_exceeds_the_cash_budget():
    ctx = _ctx(_lot(_Lot(ActionType.long, 10.0)), price=100.0, cash=1_000.0)
    ctx.resize("AAA", ResizeSpec(1.0))
    qty = ctx._signals[0].qty
    assert qty == pytest.approx(round(qty, 4), abs=0.0)
    assert qty * 100.0 <= 1_000.0 - max(0.02 * 1_000.0, 1.0) + 1e-6


def test_size_mode_defaults_to_equity_and_keeps_capital_opt_in():
    portfolio = _lot(_Lot(ActionType.long, 100.0, last=120.0))
    for emit in ("long", "short"):
        ctx = _ctx(portfolio, price=120.0)
        getattr(ctx, emit)("AAA", OrderSpec(size=0.5))
        assert ctx._signals[0].qty == pytest.approx(0.5 * 22_000.0 / 120.0)
    for emit in ("long", "short"):
        ctx = _ctx(portfolio, price=120.0)
        getattr(ctx, emit)("AAA", OrderSpec(size=0.5, size_mode="capital"))
        assert ctx._signals[0].qty == pytest.approx(0.5 * 10_000.0 / 120.0)
