# ``IbkrBroker`` pre-submit guards: fail-closed reads and deadly bounds.
# Every guard fails CLOSED: a read we cannot trust sends nothing, and a bound
# the account cannot absorb refuses rather than flips a position.

from __future__ import annotations

import json
from dataclasses import replace

import pytest
import respx

from src.bt.state import ActionType
from src.exec.types import OrderType
from src.live.adapters.ibkr.tests.conftest import (
    DEFAULT_BROKER,
    OPEN_ORDERS,
    POSITIONS,
    SCOPE,
    STATUS,
    TRADES,
    FakeExposure,
    broker,
    captured_trade,
    close_intent,
    cohort_ok,
    failure,
    long_lot,
    mock_no_working_orders,
    ok_result,
    open_intent,
    response,
    status_filled,
    submit_ok,
    trades_response,
)
from src.live.identity import OrderOutcome, intent_key, order_ref
from src.live.report import _UNSAFE_OUTCOMES
from src.live.types import OrderIntent


@respx.mock
@pytest.mark.asyncio
async def test_failed_working_orders_read_sends_nothing() -> None:
    """INV-1: a failed open-orders read is an ``Err`` and NO POST follows."""
    submit = submit_ok()
    respx.get(OPEN_ORDERS).mock(
        return_value=response("responses.json", "empty", status=500)
    )

    error = failure(await broker().place(open_intent()))

    assert error.kind in {"transport", "auth", "rate_limit"}
    assert submit.call_count == 0


@respx.mock
@pytest.mark.asyncio
async def test_executions_sweep_refuses_to_remint_a_filled_predecessor() -> None:
    """A fill for our key in the executions window blocks a duplicate."""
    intent = open_intent()
    key = intent_key(SCOPE, intent)
    submit = submit_ok()
    respx.get(OPEN_ORDERS).mock(return_value=response("responses.json", "empty_orders"))
    respx.get(TRADES).mock(return_value=trades_response(captured_trade(order_ref(key))))

    error = failure(await broker().place(intent))

    assert error.kind == "unresolved"
    assert submit.call_count == 0


@respx.mock
@pytest.mark.asyncio
async def test_executions_sweep_fails_closed_when_the_read_fails() -> None:
    """A failed executions read blocks the mint (INV-1, fail closed)."""
    submit = submit_ok()
    respx.get(OPEN_ORDERS).mock(return_value=response("responses.json", "empty_orders"))
    respx.get(TRADES).mock(return_value=response("responses.json", "empty", status=500))

    error = failure(await broker().place(open_intent()))

    assert error.kind in {"transport", "auth", "rate_limit"}
    assert submit.call_count == 0


@respx.mock
@pytest.mark.asyncio
async def test_lmt_intent_is_refused_without_submitting() -> None:
    intent = OrderIntent(
        symbol="AAPL",
        action=ActionType.long,
        qty=1.0,
        ref_price=100.0,
        reason="LMT probe",
        order_type=OrderType.LMT,
    )

    error = failure(await broker().place(intent))

    assert error.kind == "rejected"
    assert "LMT carry-over lands in phase 4" in error.message
    assert len(respx.calls) == 0


@respx.mock
@pytest.mark.asyncio
async def test_protective_child_without_a_proven_lot_side_is_refused() -> None:
    """A PROTECTIVE child with no lot side must never be sent with a guessed side."""
    intent = OrderIntent(
        symbol="AAPL",
        action=ActionType.close,
        qty=1.0,
        ref_price=95.0,
        reason="protect AAPL stop",
        stop_loss=95.0,
        order_type=OrderType.STP,
        protective=True,
        position_side=None,
    )

    error = failure(await broker().place(intent))

    assert error.kind == "rejected"
    assert "lot side" in error.message
    assert len(respx.calls) == 0


@respx.mock
@pytest.mark.asyncio
async def test_open_cash_guard_refuses_unbounded_and_over_bound() -> None:
    """An open cannot state or exceed its funded cash bound."""
    submit = submit_ok()
    over = OrderIntent(
        symbol="AAPL",
        action=ActionType.long,
        qty=100.0,
        ref_price=100.0,
        reason="open long (flat->long)",
        cash_bound=1000.0,
    )
    error = failure(await broker().place(over))
    assert error.kind == "rejected"
    assert "exceeds funded cash" in error.message
    unbounded = OrderIntent(
        symbol="AAPL",
        action=ActionType.long,
        qty=1.0,
        ref_price=100.0,
        reason="open long (flat->long)",
    )
    unbounded_error = failure(await broker().place(unbounded))
    assert unbounded_error.kind == "rejected"
    assert "no decision-time cash bound" in unbounded_error.message
    assert submit.call_count == 0


@respx.mock
@pytest.mark.asyncio
async def test_open_deploying_the_full_cash_bound_is_allowed() -> None:
    """A full deployment (notional == bound) is within the guard."""
    submit_ok()
    status_filled()
    mock_no_working_orders()
    intent = OrderIntent(
        symbol="AAPL",
        action=ActionType.long,
        qty=10.0,
        ref_price=100.0,
        reason="open long (flat->long)",
        cash_bound=1000.0,
    )

    placed = ok_result(await broker().place(intent))

    assert placed.ok


@respx.mock
@pytest.mark.asyncio
async def test_open_diverging_from_account_net_is_refused_in_both_directions() -> None:
    """Book behind OR ahead of the account net is a divergence, never a trade."""
    submit = submit_ok()
    respx.get(POSITIONS).mock(return_value=response("positions.json", "long_aapl"))
    behind = failure(await broker().place(open_intent()))
    assert behind.kind == "divergence"
    ahead = broker(replace(DEFAULT_BROKER, exposure=FakeExposure(5.0)))
    respx.get(POSITIONS).mock(return_value=response("responses.json", "empty_list"))
    ahead_error = failure(await ahead.place(open_intent()))
    assert ahead_error.kind == "divergence"
    assert submit.call_count == 0


@respx.mock
@pytest.mark.asyncio
async def test_close_refuses_flat_account_and_opposite_side() -> None:
    submit = submit_ok()
    mock_no_working_orders()
    seeded = long_lot("555000111")
    respx.get(POSITIONS).mock(return_value=response("responses.json", "empty_list"))
    flat = failure(await broker().place(close_intent(), seeded))
    assert flat.kind == "divergence"
    assert "flat" in flat.message
    respx.get(POSITIONS).mock(return_value=response("positions.json", "short_aapl_5"))
    opposite = failure(await broker().place(close_intent(), seeded))
    assert opposite.kind == "divergence"
    assert "opposite side" in opposite.message
    assert submit.call_count == 0


@respx.mock
@pytest.mark.asyncio
async def test_a_refused_close_reports_the_unsafe_divergence_outcome() -> None:
    """A close the account net cannot absorb maps to unsafe DIVERGENCE."""
    submit = submit_ok()
    respx.get(POSITIONS).mock(
        return_value=response("positions.json", "aapl_60_short_40")
    )
    mock_no_working_orders()
    seeded = long_lot("555000111", qty=60.0)

    result = await broker().place_cohort((close_intent(qty=60.0),), seeded)

    (close_result,) = cohort_ok(result)
    assert close_result.ok is False
    assert close_result.error_kind == "divergence"
    assert "exceeds the account net" in close_result.message
    assert close_result.outcome is OrderOutcome.DIVERGENCE
    assert OrderOutcome.DIVERGENCE in _UNSAFE_OUTCOMES
    assert submit.call_count == 0


@respx.mock
@pytest.mark.asyncio
async def test_close_with_no_book_lot_and_no_own_fill_side_is_refused() -> None:
    """Neither the seeded book nor the intent proves the side -> fail closed."""
    submit = submit_ok()

    error = failure(await broker().place(close_intent()))

    assert error.kind == "rejected"
    assert "lot not found" in error.message
    assert submit.call_count == 0


@respx.mock
@pytest.mark.asyncio
async def test_fractional_open_sends_the_fractional_quantity() -> None:
    """A fractional OPEN is sent as-is: no local whole-share rounding."""
    submit = submit_ok()
    respx.get(STATUS).mock(return_value=response("responses.json", "filled_float"))
    mock_no_working_orders()
    intent = OrderIntent(
        symbol="AAPL",
        action=ActionType.long,
        qty=1.2345,
        ref_price=100.0,
        reason="open long (flat->long)",
        cash_bound=1000.0,
    )

    placed = ok_result(await broker().place(intent))

    assert placed.ok
    posted = json.loads(submit.calls[0].request.content.decode())["orders"][0]
    assert posted["quantity"] == 1.2345


@respx.mock
@pytest.mark.asyncio
async def test_fractional_close_exceeding_a_fractional_net_is_refused() -> None:
    """A fractional close must not overshoot a smaller fractional account net."""
    submit = submit_ok()
    respx.get(POSITIONS).mock(return_value=response("positions.json", "long_aapl_half"))
    mock_no_working_orders()
    seeded = long_lot("555000111", qty=1.6)

    error = failure(await broker().place(close_intent(qty=1.6), seeded))

    assert "exceeds the account net" in error.message
    assert error.kind == "divergence"
    assert submit.call_count == 0
