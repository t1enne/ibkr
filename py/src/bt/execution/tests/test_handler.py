"""Tests for execution handler — critical path: long entry pays spread."""

from src.bt.execution import create_execution_params, execute_signal
from src.bt.state import ActionType, Candle, ExecutionParamsConfig, TradeSignal
from src.utils import get_ts


def _params(spread: float = 0.0, slippage: float = 0.0, commission: float = 0.0):
    return create_execution_params(
        ExecutionParamsConfig(
            spread_bps=spread, slippage_bps=slippage, fixed_commission=commission
        )
    )


def _candle(open_: float, symbol: str = "GLD") -> Candle:
    return Candle(
        timestamp=get_ts("2025-01-02"),
        symbol=symbol,
        open=open_,
        high=open_ + 2.0,
        low=open_ - 2.0,
        close=open_ + 1.0,
        volume=1000,
    )


def _close_signal(guard: float | None = None, side: ActionType | None = None):
    return TradeSignal(
        action=ActionType.close,
        symbol="GLD",
        timestamp=get_ts("2025-01-01"),
        price=180.0,
        fill_at_next_open=True,
        fill_guard_price=guard,
        position_side=side,
    )


def test_long_entry_pays_spread():
    params = _params(spread=10.0, slippage=2.0, commission=0.5)
    signal = TradeSignal(
        action=ActionType.long,
        symbol="AAPL",
        z_score=2.0,
        timestamp=get_ts("2025-01-01"),
        price=100.0,
    )
    candle = Candle(
        timestamp=get_ts("2025-01-01"),
        symbol="AAPL",
        open=99.0,
        high=101.0,
        low=98.0,
        close=100.5,
        volume=1000,
    )
    fill = execute_signal(signal, candle, params)
    assert fill.executed_price > candle.open
    assert fill.commission == 0.5


def test_guarded_stop_close_fills_worse_of_stop_and_open():
    params = _params()
    for side, guard, open_, expected in (
        (ActionType.long, 185.0, 186.0, 185.0),
        (ActionType.long, 185.0, 181.0, 181.0),
        (ActionType.short, 120.0, 119.0, 120.0),
        (ActionType.short, 120.0, 123.0, 123.0),
    ):
        fill = execute_signal(
            _close_signal(guard=guard, side=side), _candle(open_), params
        )
        assert fill.executed_price == expected


def test_un_guarded_and_same_bar_close():
    params = _params()
    fill = execute_signal(_close_signal(guard=None), _candle(188.0), params)
    assert fill.executed_price == 188.0
    sig = TradeSignal(
        action=ActionType.close,
        symbol="GLD",
        timestamp=get_ts("2025-01-01"),
        price=187.0,
        fill_at_next_open=False,
        fill_guard_price=189.0,
        position_side=ActionType.long,
    )
    assert execute_signal(sig, _candle(999.0), params).executed_price == 187.0


def test_commission_models_re_exported_from_state_are_the_shared_ones():
    from src.bt.state.types import FixedCommission, PerShareCommission
    from src.exec import types as exec_types

    assert FixedCommission is exec_types.FixedCommission
    assert PerShareCommission is exec_types.PerShareCommission
