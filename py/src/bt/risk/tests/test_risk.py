"""Tests for risk checks — stop loss, take profit, trailing stop."""

import pytest

from src.bt.risk import (
    check_position_risk,
    check_risk,
    create_risk_config,
    update_trailing_stop,
)
from src.bt.state import (
    ActionType,
    Candle,
    EquityPoint,
    PortfolioState,
    Position,
    RiskConfig,
    StopLossEvent,
    TakeProfitEvent,
)
from src.utils import get_ts


@pytest.fixture
def risk_config():
    return create_risk_config(stop_loss_pct=0.1, take_profit_pct=0.2)


def _pos(
    qty: float = 10.0, sl: float | None = 90.0, tp: float | None = 120.0
) -> Position:
    return Position(
        symbol="AAPL",
        qty=qty,
        entry_price=100.0,
        entry_time=get_ts("2025-01-01"),
        stop_loss=sl,
        take_profit=tp,
        last_price=100.0,
        type=ActionType.long if qty > 0 else ActionType.short,
    )


def _tick(
    ohlc: tuple[float, float, float, float], *, day: int = 2, sym: str = "AAPL"
) -> Candle:
    return Candle(
        timestamp=get_ts(f"2025-01-0{day}"),
        symbol=sym,
        open=ohlc[0],
        high=ohlc[1],
        low=ohlc[2],
        close=ohlc[3],
        volume=1000,
    )


def _pf(qty: float = 10.0, sl: float | None = 90.0, tp: float | None = 120.0):
    p = _pos(qty, sl, tp)
    return PortfolioState(
        cash=10000,
        positions={p.symbol: (p,)},
        trades=(),
        equity_curve=(
            EquityPoint(
                timestamp=get_ts("2025-01-01"),
                equity=10000,
                cash=10000,
                positions_value=0.0,
            ),
        ),
        initial_capital=10000,
    )


def test_stop_loss_long(risk_config):
    new_pos, event = check_position_risk(
        _pos(), _tick((95.0, 98.0, 85.0, 88.0)), risk_config
    )
    assert isinstance(event, StopLossEvent)
    assert event.symbol == "AAPL"
    assert event.trigger_price == 90.0
    assert new_pos.stop_loss == 90.0


def test_take_profit_short(risk_config):
    pos = _pos(qty=-10.0, sl=110.0, tp=80.0)
    _new_pos, event = check_position_risk(
        pos, _tick((85.0, 90.0, 75.0, 78.0)), risk_config
    )
    assert isinstance(event, TakeProfitEvent)
    assert event.trigger_price == 80.0


def test_no_trigger_when_inside_range(risk_config):
    _new_pos, event = check_position_risk(
        _pos(), _tick((100.0, 105.0, 95.0, 102.0)), risk_config
    )
    assert event is None


def test_strategy_sl_not_trailed_when_trailing_disabled():
    config = RiskConfig(stop_loss_pct=0.1, take_profit_pct=0.2, trailing_stop=False)
    new_pos, event = check_position_risk(
        _pos(), _tick((105.0, 115.0, 104.0, 110.0)), config
    )
    assert new_pos.stop_loss == 90.0
    assert event is None


@pytest.mark.parametrize("qty", [10.0, -10.0])
def test_no_sl_tp_without_explicit_levels(qty: float):
    config = RiskConfig(stop_loss_pct=0.05, take_profit_pct=0.15, trailing_stop=False)
    new_pos, event = check_position_risk(
        _pos(qty=qty, sl=None, tp=None), _tick((100.0, 102.0, 99.0, 101.0)), config
    )
    assert event is None
    assert new_pos.stop_loss is None
    assert new_pos.take_profit is None


def test_zero_pct_and_trailing_cannot_derive_levels():
    config = RiskConfig(stop_loss_pct=0.0, take_profit_pct=0.0, trailing_stop=False)
    new_pos, event = check_position_risk(
        _pos(sl=None, tp=None), _tick((92.0, 93.0, 85.0, 86.0)), config
    )
    assert event is None
    assert new_pos.stop_loss is None
    assert new_pos.take_profit is None
    trail = RiskConfig(stop_loss_pct=0.0, take_profit_pct=0.1, trailing_stop=True)
    new_pos, _ = check_position_risk(
        _pos(sl=None, tp=None), _tick((110.0, 115.0, 109.0, 114.0)), trail
    )
    assert new_pos.stop_loss is None
    assert new_pos.take_profit is None


def test_auto_sl_trailed():
    config = RiskConfig(stop_loss_pct=0.1, take_profit_pct=0.2, trailing_stop=True)
    new_pos, event = check_position_risk(
        _pos(), _tick((105.0, 115.0, 104.0, 110.0)), config
    )
    assert new_pos.stop_loss == 103.5
    assert event is None


def test_trailing_sl_moves_up_and_disabled_noop():
    cfg = RiskConfig(stop_loss_pct=0.1, take_profit_pct=0.2, trailing_stop=True)
    pos = _pos()
    new_pos = update_trailing_stop(pos, _tick((105.0, 115.0, 104.0, 110.0)), cfg)
    assert pos.stop_loss is not None
    assert new_pos.stop_loss is not None
    assert new_pos.stop_loss > pos.stop_loss
    off = RiskConfig(stop_loss_pct=0.1, take_profit_pct=0.2, trailing_stop=False)
    assert update_trailing_stop(pos, _tick((105.0, 115.0, 104.0, 110.0)), off) is pos


def test_no_risk_on_different_symbol(risk_config):
    portfolio = _pf()
    events, updated_pf = check_risk(
        portfolio, _tick((80.0, 85.0, 75.0, 78.0), sym="MSFT"), risk_config
    )
    assert events == ()
    assert updated_pf is portfolio


def test_check_risk_persists_strategy_sl_tp_levels():
    config = RiskConfig(stop_loss_pct=0.0, take_profit_pct=0.0, trailing_stop=False)
    events, new_pf = check_risk(
        _pf(sl=95.0, tp=115.0), _tick((100.0, 102.0, 99.0, 101.0)), config
    )
    assert events == ()
    updated_pos = new_pf.positions["AAPL"][0]
    assert updated_pos.stop_loss == pytest.approx(95.0)
    assert updated_pos.take_profit == pytest.approx(115.0)


def test_check_risk_trails_auto_sl():
    config = RiskConfig(stop_loss_pct=0.1, take_profit_pct=0.5, trailing_stop=True)
    events, pf = check_risk(
        _pf(sl=None, tp=None), _tick((105.0, 115.0, 104.0, 110.0)), config
    )
    assert events == ()
    assert pf.positions["AAPL"][0].stop_loss == pytest.approx(103.5)
    events, pf2 = check_risk(pf, _tick((110.0, 120.0, 109.0, 118.0), day=3), config)
    assert events == ()
    assert pf2.positions["AAPL"][0].stop_loss == pytest.approx(108.0)
