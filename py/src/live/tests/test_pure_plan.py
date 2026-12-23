"""Pure tests for the write planner: the VALUES a cycle's results imply."""

from __future__ import annotations

from dataclasses import replace
from typing import cast

import pandas as pd
import pytest

from src.bt.state import ActionType, FillEvent
from src.exec.types import OrderSide
from src.live.pure import OrderResult, intent_to_signal
from src.live.pure_plan import FillWrite, _cash_delta, commission_of, plan_result_writes
from src.live.types import OrderIntent

TS = cast("pd.Timestamp", pd.Timestamp("2024-06-03T15:00:00Z"))


def _intent(
    action: ActionType = ActionType.long,
    *,
    symbol: str = "AAPL",
    pid: str | None = None,
) -> OrderIntent:
    return OrderIntent(
        symbol=symbol,
        action=action,
        qty=10.0,
        ref_price=100.0,
        reason="test",
        position_id=pid,
    )


def _fill(
    price: float = 100.0,
    position_side: ActionType | None = None,
) -> FillEvent:
    """One 10-share fill at *price*, 1.0 commission, the default signal's lot."""
    signal = intent_to_signal(_intent(), TS)
    if position_side is not None:
        signal = replace(signal, position_side=position_side)
    return FillEvent(
        signal=signal,
        filled_qty=10.0,
        executed_price=price,
        commission=1.0,
        slippage=0.0,
        timestamp=TS,
    )


def _open(
    pid: str | None = "L1",
    *,
    ok: bool = True,
    intent: OrderIntent | None = None,
) -> OrderResult:
    return OrderResult(
        intent=intent if intent is not None else _intent(),
        fill=_fill(),
        ok=ok,
        position_id=pid,
    )


def _close(
    pid: str | None = "L1",
    *,
    ok: bool = True,
    fill: FillEvent | None = None,
) -> OrderResult:
    return OrderResult(
        intent=_intent(ActionType.close, pid=pid),
        fill=fill,
        ok=ok,
        position_id=None,
    )


# --- nothing-to-write paths -------------------------------------------------


@pytest.mark.parametrize(
    "result",
    [
        _open(ok=False),
        _close(ok=False),
        OrderResult(intent=_intent(), fill=None, ok=True, position_id="L1"),
        _open(None),
        _close(None),
    ],
    ids=["failed-open", "failed-close", "fillless", "unnamed-open", "unnamed-close"],
)
def test_a_result_that_cannot_be_booked_writes_nothing(result: OrderResult) -> None:
    """A failed, fill-less or unnamed result books no row at all."""
    assert plan_result_writes("S1", (result,), TS) == ()


# --- opens ------------------------------------------------------------------


def test_an_open_emits_its_entry_fill() -> None:
    (write,) = plan_result_writes("S1", (_open("L1"),), TS)
    assert isinstance(write, FillWrite)
    record = write.record
    assert (record.execution_id, record.side, record.position_id, record.symbol) == (
        "L1:open",
        "BUY",
        "L1",
        "AAPL",
    )
    assert record.qty == 10.0 and record.price == 100.0
    assert record.cash_delta == -(10.0 * 100.0 + 1.0)  # a long entry DEBITS
    assert record.conid is None


def test_a_short_open_credits_cash() -> None:
    short = _intent(ActionType.short)
    (write,) = plan_result_writes("S1", (_open("L1", intent=short),), TS)
    assert write.record.side == "SELL"
    assert write.record.cash_delta == 10.0 * 100.0 - 1.0  # a short entry CREDITS


# --- closes -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("side", "price", "expected"),
    [
        (ActionType.long, 110.0, ("SELL", 10.0 * 110.0 - 1.0)),
        (ActionType.short, 90.0, ("BUY", -(10.0 * 90.0 + 1.0))),
    ],
    ids=["long-exit-credits", "short-cover-debits"],
)
def test_a_close_emits_the_mirror_exit_fill(
    side: ActionType, price: float, expected: tuple[str, float]
) -> None:
    """The close's leg is the lot's MIRROR: long exits sell, short covers buy."""
    (write,) = plan_result_writes(
        "S1",
        (_close("L1", fill=_fill(price=price, position_side=side)),),
        TS,
    )
    assert write.record.execution_id == "L1:close"
    assert (write.record.side, write.record.cash_delta) == expected


def test_all_writes_carry_the_scope() -> None:
    writes = plan_result_writes("S1", (_open("L1"), _close("L1")), TS)
    assert writes and {w.record.scope for w in writes} == {"S1"}


# --- commission_of: the inverse of the signed-cash rule ---------------------


def test_commission_of_inverts_the_cash_rule_for_both_sides() -> None:
    """The fee recovered from a stored ``cash_delta`` matches the one it encodes."""
    for side in ("BUY", "SELL"):
        for fee in (0.0, 1.25):
            delta = _cash_delta(
                OrderSide.BUY if side == "BUY" else OrderSide.SELL,
                10.0 * 100.0,
                fee,
            )
            assert commission_of(side, 10.0 * 100.0, delta) == fee
