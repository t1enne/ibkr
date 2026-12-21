from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from src.bt.size.pure import SizingInputs, SizingParams, compute_qty
from src.bt.state import (
    ActionType,
    Candle,
    Position,
    TradeSignal,
)


def close(
    tick: Candle,
    position: Position,
    reason: Any,
) -> list[TradeSignal]:
    """Close signal for one lot, carrying the LOT side.

    ``position_side`` is what resolves friction direction for a close (a long
    closes by selling, a short by buying to cover); without it ``is_buy_fill``
    defaults to "sell" and a short cover pays favorable, wrong-way friction.
    """
    return [
        TradeSignal(
            action=ActionType.close,
            symbol=tick.symbol,
            timestamp=tick.timestamp,
            price=tick.close,
            qty=abs(position.qty),
            position_id=position.position_id,
            position_side=position.type,
            reason=reason,
        )
    ]


# ---------------------------------------------------------------------------
# shared sizing + SL/TP helpers — per-trade sizing is strategy-owned and
# driven by ``strategy_params`` (position_size / stop_loss / take_profit).
# ---------------------------------------------------------------------------


def sized_qty(cash: float, position_size: float, price: float) -> float:
    """Share quantity for ``position_size`` fraction of ``cash`` at ``price``.

    ``position_size`` is a 0-1 fraction of cash deployed per position/trade.
    Delegates to the shared sizing layer (cash-based). Risk-targeted sizing
    (``risk_pct`` + stop/ATR) is strategy-owned via :func:`size.risk_sized_qty`.
    """
    return compute_qty(
        SizingInputs(equity=cash, cash=cash, price=price),
        SizingParams(sizing_mode="cash", size=position_size),
    )


@dataclass(frozen=True)
class PctStops:
    """Fractional stop/target distances (e.g. ``0.05`` = 5%) and the trade side.

    A pct <= 0 disables that leg, so the position is left unarmed on that side.
    """

    stop_loss: float = 0.0
    take_profit: float = 0.0
    is_long: bool = True


def sl_tp_from_pct(
    entry_price: float,
    stops: PctStops = PctStops(),
) -> tuple[float | None, float | None]:
    """Compute absolute per-trade SL/TP prices from percentage params.

    Returns ``(stop_loss_price, take_profit_price)``; a leg whose pct is <= 0
    yields ``None`` so the position has no SL/TP there.
    """
    if stops.is_long:
        sl = entry_price * (1 - stops.stop_loss) if stops.stop_loss > 0 else None
        tp = entry_price * (1 + stops.take_profit) if stops.take_profit > 0 else None
    else:
        sl = entry_price * (1 + stops.stop_loss) if stops.stop_loss > 0 else None
        tp = entry_price * (1 - stops.take_profit) if stops.take_profit > 0 else None
    return sl, tp


# ---------------------------------------------------------------------------
# portfolio-level gross-exposure cap
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExposureBase:
    """The equity base and the open lots a gross-exposure fraction is read off.

    Pass **live MTM equity** as ``equity`` so the fraction is directly
    comparable to an equity-scaled lot fraction (``size * current_equity /
    price``). Dividing by *initial* capital instead makes a fixed cap lock the
    book out progressively as equity grows — the bug :func:`gross_gate` exists
    to avoid.
    """

    equity: float
    positions: Mapping[str, tuple[Position, ...]]


def gross_exposure(base: ExposureBase) -> float:
    """Aggregate |gross notional| across all open lots / ``base.equity``.

    Sums ``abs(qty) * last_price`` for every open lot (longs and shorts both
    count positively — gross exposure is capital at work, not net). Pure.
    """
    if base.equity <= 0:
        return 0.0
    total = 0.0
    for lots in base.positions.values():
        for pos in lots:
            total += abs(float(pos.qty)) * float(pos.last_price)
    return total / base.equity


def gross_gate(
    base: ExposureBase,
    cap: float,
    candidate_fraction: float,
) -> bool:
    """True when an entry should be **skipped** by the gross-exposure cap.

    ``cap`` is the aggregate |notional| ceiling as a fraction of live equity;
    ``cap >= 1.0`` (or ``<= 0``) disables the gate. ``candidate_fraction`` is
    the prospective lot's notional as a fraction of the **same** ``base.equity``
    base. Blocks the entry when the current gross plus the candidate would
    reach or exceed ``cap``.
    """
    if not 0.0 < cap < 1.0:
        return False
    return gross_exposure(base) + candidate_fraction >= cap
