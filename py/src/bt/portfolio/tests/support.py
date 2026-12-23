"""Shared builders for portfolio-fill tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import pandas as pd

from src.bt.state import (
    ActionType,
    FillEvent,
    Position,
    Trade,
    TradeSignal,
    TradeStatus,
)


def ts(val: str) -> pd.Timestamp:
    result = cast(pd.Timestamp, pd.Timestamp(val))
    assert not pd.isna(result)
    return result


@dataclass(frozen=True)
class LotSpec:
    pid: str
    symbol: str = "AAPL"
    qty: float = 10.0
    price: float = 100.0
    when: str = "2024-01-01"
    side: ActionType = ActionType.long
    sl: float | None = None
    tp: float | None = None
    tag: str = ""


@dataclass(frozen=True)
class TradeSpec:
    lot: LotSpec
    pnl: float = 0.0
    status: TradeStatus = TradeStatus.open


@dataclass(frozen=True)
class FillSpec:
    action: ActionType = ActionType.long
    symbol: str = "AAPL"
    qty: float = 10.0
    price: float = 100.0
    when: str = "2024-01-02"
    pid: str | None = None
    filled: float | None = None
    signal_qty: float | None = None
    commission: float = 0.0
    reason: str | None = None
    sl: float | None = None
    tp: float | None = None
    tag: str = ""


def position(spec: LotSpec) -> Position:
    return Position(
        symbol=spec.symbol,
        qty=spec.qty,
        entry_price=spec.price,
        entry_time=ts(spec.when),
        stop_loss=spec.sl,
        take_profit=spec.tp,
        last_price=spec.price,
        type=spec.side,
        position_id=spec.pid,
        tag=spec.tag,
    )


def trade(spec: TradeSpec) -> Trade:
    lot = spec.lot
    return Trade(
        entry_time=ts(lot.when),
        entry_price=lot.price,
        exit_time=None,
        exit_price=None,
        last_price=lot.price,
        symbol=lot.symbol,
        position=lot.side,
        qty=lot.qty,
        stop_loss=float(lot.sl or 0.0),
        take_profit=float(lot.tp or 0.0),
        pnl=spec.pnl,
        status=spec.status,
        position_id=lot.pid,
    )


def fill(spec: FillSpec = FillSpec()) -> FillEvent:
    signalled = spec.qty if spec.signal_qty is None else spec.signal_qty
    filled = spec.qty if spec.filled is None else spec.filled
    return FillEvent(
        signal=TradeSignal(
            action=spec.action,
            symbol=spec.symbol,
            timestamp=ts(spec.when),
            price=spec.price,
            qty=signalled,
            reason=spec.reason,
            position_id=spec.pid,
            stop_loss=spec.sl,
            take_profit=spec.tp,
            tag=spec.tag,
        ),
        filled_qty=filled,
        executed_price=spec.price,
        commission=spec.commission,
        slippage=0.0,
        timestamp=ts(spec.when),
    )
