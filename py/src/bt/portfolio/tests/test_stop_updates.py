"""Tests for stop_update settlement: ratchet-only level updates."""

from __future__ import annotations

from dataclasses import dataclass

from src.bt.portfolio.pure import apply_stop_updates
from src.bt.portfolio.tests.support import (
    LotSpec,
    TradeSpec,
    trade,
)
from src.bt.portfolio.tests.support import position as make_position
from src.bt.portfolio.tests.support import ts as _ts
from src.bt.state import (
    ActionType,
    EquityPoint,
    PortfolioState,
    Position,
    TradeSignal,
)


@dataclass(frozen=True)
class _LotSpec:
    pid: str
    symbol: str = "AAPL"
    side: ActionType = ActionType.long
    sl: float | None = 90.0
    tp: float | None = 110.0


@dataclass(frozen=True)
class _SignalSpec:
    pid: str
    symbol: str = "AAPL"
    sl: float | None = None
    tp: float | None = None
    action: ActionType = ActionType.stop_update


def _lot(spec: _LotSpec) -> Position:
    return make_position(
        LotSpec(
            spec.pid,
            symbol=spec.symbol,
            side=spec.side,
            sl=spec.sl,
            tp=spec.tp,
        )
    )


def _signal(spec: _SignalSpec) -> TradeSignal:
    return TradeSignal(
        action=spec.action,
        symbol=spec.symbol,
        timestamp=_ts("2024-01-02"),
        price=100.0,
        qty=0.0,
        stop_loss=spec.sl,
        take_profit=spec.tp,
        reason="arm",
        fill_at_next_open=False,
        position_side=ActionType.long,
        position_id=spec.pid,
    )


def _pf(*positions: Position, trades=(), equity_curve=()) -> PortfolioState:
    grouped: dict[str, tuple[Position, ...]] = {}
    for position in positions:
        grouped[position.symbol] = grouped.get(position.symbol, ()) + (position,)
    return PortfolioState(
        cash=5000.0,
        positions=grouped,
        trades=trades,
        equity_curve=equity_curve,
        initial_capital=10000.0,
    )


def test_long_ratchet_tightens_refuses_widens_keeps_none() -> None:
    portfolio = _pf(_lot(_LotSpec("L1")))
    tight = apply_stop_updates(
        portfolio, (_signal(_SignalSpec("L1", sl=92.0, tp=108.0)),)
    )
    lot = tight.positions["AAPL"][0]
    assert (lot.stop_loss, lot.take_profit) == (92.0, 108.0)
    wide = apply_stop_updates(tight, (_signal(_SignalSpec("L1", sl=88.0, tp=112.0)),))
    lot = wide.positions["AAPL"][0]
    assert (lot.stop_loss, lot.take_profit) == (92.0, 108.0)
    unchanged = apply_stop_updates(
        wide, (_signal(_SignalSpec("L1", sl=None, tp=None)),)
    )
    lot = unchanged.positions["AAPL"][0]
    assert (lot.stop_loss, lot.take_profit) == (92.0, 108.0)
    from_none = apply_stop_updates(
        _pf(_lot(_LotSpec("L2", sl=None, tp=None))),
        (_signal(_SignalSpec("L2", sl=85.0, tp=115.0)),),
    )
    lot = from_none.positions["AAPL"][0]
    assert (lot.stop_loss, lot.take_profit) == (85.0, 115.0)


def test_short_ratchet_mirrors_long() -> None:
    portfolio = _pf(_lot(_LotSpec("S1", side=ActionType.short, sl=110.0, tp=90.0)))
    tight = apply_stop_updates(
        portfolio, (_signal(_SignalSpec("S1", sl=108.0, tp=92.0)),)
    )
    lot = tight.positions["AAPL"][0]
    assert (lot.stop_loss, lot.take_profit) == (108.0, 92.0)
    wide = apply_stop_updates(tight, (_signal(_SignalSpec("S1", sl=112.0, tp=88.0)),))
    lot = wide.positions["AAPL"][0]
    assert (lot.stop_loss, lot.take_profit) == (108.0, 92.0)


def test_multi_lot_same_symbol_updates_only_the_named_lot() -> None:
    portfolio = _pf(_lot(_LotSpec("A1")), _lot(_LotSpec("A2", sl=85.0, tp=120.0)))
    updated = apply_stop_updates(
        portfolio, (_signal(_SignalSpec("A1", sl=93.0, tp=109.0)),)
    )
    a1, a2 = updated.positions["AAPL"]
    assert (a1.stop_loss, a1.take_profit) == (93.0, 109.0)
    assert (a2.stop_loss, a2.take_profit) == (85.0, 120.0)


def test_unknown_position_id_and_flat_symbol_skip_silently() -> None:
    portfolio = _pf(_lot(_LotSpec("L1")))
    ghost = apply_stop_updates(portfolio, (_signal(_SignalSpec("GONE", sl=50.0)),))
    assert ghost.positions is portfolio.positions
    assert ghost.positions["AAPL"][0].stop_loss == 90.0
    flat = apply_stop_updates(
        portfolio, (_signal(_SignalSpec("L1", symbol="MSFT", sl=50.0)),)
    )
    assert flat.positions is portfolio.positions
    mixed = apply_stop_updates(
        portfolio,
        (
            _signal(_SignalSpec("L1", sl=92.0)),
            _signal(_SignalSpec("L1", sl=91.0, action=ActionType.close)),
        ),
    )
    assert mixed.positions["AAPL"][0].stop_loss == 92.0


def test_stop_update_never_touches_cash_trades_or_equity() -> None:
    record = trade(TradeSpec(LotSpec("L1", sl=90.0, tp=110.0)))
    point = EquityPoint(
        timestamp=_ts("2024-01-01"),
        equity=5000.0,
        cash=5000.0,
        positions_value=0.0,
    )
    portfolio = _pf(
        _lot(_LotSpec("L1")),
        _lot(_LotSpec("M1", symbol="MSFT")),
        trades=(record,),
        equity_curve=(point,),
    )
    updated = apply_stop_updates(
        portfolio,
        (
            _signal(_SignalSpec("L1", sl=93.0, tp=109.0)),
            _signal(_SignalSpec("M1", symbol="MSFT", sl=120.0, tp=180.0)),
        ),
    )
    assert updated.cash == portfolio.cash
    assert updated.trades is portfolio.trades
    assert updated.equity_curve is portfolio.equity_curve
    assert updated.initial_capital == portfolio.initial_capital
