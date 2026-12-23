"""Critical execution issues: both legs execute, sizing, SL/TP from config."""

from dataclasses import dataclass

from src.bt.execution.pure import execute_signal
from src.bt.portfolio.pure import apply_fill
from src.bt.state import (
    ActionType,
    Candle,
    ExecutionParamsConfig,
    TradeSignal,
    create_execution_params,
    create_initial_portfolio,
)
from src.utils import get_ts


def _tick(sym: str, price: float) -> Candle:
    return Candle(
        timestamp=get_ts("2025-01-01"),
        symbol=sym,
        open=price,
        high=price + 1.0,
        low=price - 1.0,
        close=price,
        volume=1_000_000,
    )


def _params(slippage: float = 2.0):
    return create_execution_params(
        ExecutionParamsConfig(
            spread_bps=0.0, slippage_bps=slippage, fixed_commission=0.0
        )
    )


@dataclass(frozen=True)
class _Sig:
    """Overrides for one test signal; defaults match the base long SPY entry."""

    action: ActionType = ActionType.long
    symbol: str = "SPY"
    price: float = 500.0
    qty: float = 10.0
    stop_loss: float | None = None
    take_profit: float | None = None


def _signal(sig: _Sig = _Sig()) -> TradeSignal:
    return TradeSignal(
        action=sig.action,
        symbol=sig.symbol,
        timestamp=get_ts("2025-01-01"),
        price=sig.price,
        z_score=3.0,
        qty=sig.qty,
        stop_loss=sig.stop_loss,
        take_profit=sig.take_profit,
    )


def _portfolio(capital: float = 100000):
    return create_initial_portfolio(
        initial_capital=capital, start_timestamp=get_ts("2025-01-01")
    )


def test_both_legs_execute():
    portfolio = _portfolio()
    params = _params(0.0)
    spy = execute_signal(
        _signal(_Sig(qty=100.0, stop_loss=475.0, take_profit=550.0)),
        _tick("SPY", 500.0),
        params,
    )
    qqq = execute_signal(
        _signal(
            _Sig(
                action=ActionType.short,
                symbol="QQQ",
                price=400.0,
                qty=120.0,
                stop_loss=420.0,
                take_profit=360.0,
            )
        ),
        _tick("QQQ", 400.0),
        params,
    )
    portfolio = apply_fill(apply_fill(portfolio, spy), qqq)
    assert "SPY" in portfolio.positions
    assert "QQQ" in portfolio.positions
    assert len(portfolio.trades) == 2


def test_explicit_qty_sizing_and_sl_tp_from_signal():
    fill = execute_signal(
        _signal(_Sig(stop_loss=480.0, take_profit=530.0)),
        _tick("SPY", 500.0),
        _params(),
    )
    portfolio = apply_fill(_portfolio(10000), fill)
    spy = portfolio.positions["SPY"]
    assert len(spy) == 1
    assert abs(spy[0].qty - 10.0) < 0.01
    assert spy[0].stop_loss == 480.0
    assert spy[0].take_profit == 530.0


def test_open_without_qty_is_noop():
    fill = execute_signal(_signal(_Sig(qty=0.0)), _tick("SPY", 500.0), _params())
    portfolio = apply_fill(_portfolio(10000), fill)
    assert "SPY" not in portfolio.positions
    assert len(portfolio.trades) == 0
