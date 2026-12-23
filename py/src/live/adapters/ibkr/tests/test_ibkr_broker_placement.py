# ``IbkrBroker`` clean placements: submit -> reply -> confirm, then fill wait.
# Every terminal wait branch reports its honest outcome — never a silent success.

from __future__ import annotations

import json
from dataclasses import replace

import httpx
import pytest
import respx

from src.live.adapters.ibkr.tests.conftest import (
    BASE,
    CONID,
    DEFAULT_BROKER,
    SCOPE,
    STATUS,
    SUBMIT,
    broker,
    cohort_ok,
    failure,
    mock_no_working_orders,
    ok_result,
    open_intent,
    response,
    sized_open,
    status_filled,
    submit_ok,
)
from src.live.identity import OrderOutcome, intent_key, order_ref


@respx.mock
@pytest.mark.asyncio
async def test_place_submits_then_waits_for_the_fill() -> None:
    submit = submit_ok()
    status_filled()
    mock_no_working_orders()
    intent = open_intent()

    placed = ok_result(await broker().place(intent))

    assert placed.ok and placed.position_id == str(CONID)
    assert placed.fill is not None
    assert (placed.fill.filled_qty, placed.fill.executed_price) == (1.0, 100.5)
    posted = json.loads(submit.calls[0].request.content.decode())
    assert isinstance(posted.get("orders"), list) and len(posted["orders"]) == 1
    ticket = posted["orders"][0]
    assert (ticket["orderType"], ticket["tif"]) == ("MKT", "DAY")
    assert ticket["cOID"] == order_ref(intent_key(SCOPE, intent))


@respx.mock
@pytest.mark.asyncio
async def test_complete_fill_ahead_of_the_status_flip_is_a_fill() -> None:
    """cum_fill == total_size while still Submitted is final — no timeout wait."""
    submit_ok()
    respx.get(STATUS).mock(return_value=response("responses.json", "submitted_full"))
    mock_no_working_orders()

    placed = ok_result(await broker().place(open_intent()))

    assert placed.ok and placed.fill is not None
    assert (placed.fill.filled_qty, placed.fill.executed_price) == (1.0, 100.5)


@respx.mock
@pytest.mark.asyncio
async def test_wait_filled_cancelled_is_rejected() -> None:
    submit_ok()
    respx.get(STATUS).mock(return_value=response("responses.json", "cancelled_zero"))
    mock_no_working_orders()

    error = failure(await broker().place(open_intent()))

    assert error.kind == "rejected"


@respx.mock
@pytest.mark.asyncio
async def test_wait_filled_partial_reports_the_filled_qty() -> None:
    submit_ok()
    respx.get(STATUS).mock(return_value=response("responses.json", "cancelled_half"))
    mock_no_working_orders()

    error = failure(await broker().place(open_intent()))

    assert error.kind == "unfilled"
    assert error.filled_qty == 0.5


@respx.mock
@pytest.mark.asyncio
async def test_wait_filled_timeout_is_typed_and_reports_the_partial() -> None:
    submit_ok()
    respx.get(STATUS).mock(return_value=response("responses.json", "submitted_zero"))
    mock_no_working_orders()

    error = failure(await broker().place(open_intent()))

    assert error.kind == "timeout" and error.filled_qty == 0.0
    respx.get(STATUS).mock(return_value=response("responses.json", "submitted_quarter"))
    partial = failure(await broker().place(open_intent()))
    assert partial.kind == "timeout" and partial.filled_qty == 0.25


@respx.mock
@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["Submitted", "PreSubmitted"])
async def test_allow_oth_resting_timeout_is_pending_not_unsafe(status: str) -> None:
    """With --allow-oth a zero-fill resting order at the deadline is PENDING."""
    submit_ok()
    respx.get(STATUS).mock(
        return_value=response("responses.json", f"{status.lower()}_zero")
    )
    mock_no_working_orders()

    placed = ok_result(
        await broker(replace(DEFAULT_BROKER, allow_oth=True)).place(open_intent())
    )

    assert placed.ok is True and placed.outcome is OrderOutcome.PENDING
    assert placed.fill is None and placed.position_id is None
    assert placed.filled_qty == 0.0 and placed.error_kind is None
    partial_response = response("responses.json", f"{status.lower()}_quarter")
    respx.get(STATUS).mock(return_value=partial_response)
    partial = failure(
        await broker(replace(DEFAULT_BROKER, allow_oth=True)).place(open_intent())
    )
    assert partial.kind == "timeout" and partial.filled_qty == 0.25


@respx.mock
@pytest.mark.asyncio
async def test_terminal_filled_without_a_readable_cum_fill_is_unresolved() -> None:
    """A terminal Filled with garbled ``cum_fill`` is UNKNOWN, never rejected."""
    submit_ok()
    respx.get(STATUS).mock(return_value=response("responses.json", "filled_no_cum"))
    mock_no_working_orders()

    error = failure(await broker().place(open_intent()))

    assert error.kind == "unresolved"


@respx.mock
@pytest.mark.asyncio
async def test_status_transport_failure_reports_unresolved_not_rejected() -> None:
    """A transport failure while polling a LIVE order maps to unknown/unresolved."""
    submit_ok()
    respx.get(STATUS).mock(side_effect=httpx.ConnectError("down"))
    mock_no_working_orders()

    result = await broker().place_cohort((open_intent(),))

    (failed,) = cohort_ok(result)
    assert failed.ok is False and failed.outcome.value == "unresolved"
    assert failed.error_kind in {"transport", "auth", "rate_limit"}


@respx.mock
@pytest.mark.asyncio
async def test_reject_prompt_aborts_without_confirming() -> None:
    """A refusal BEFORE any confirmation cannot have been submitted -> rejected."""
    respx.post(SUBMIT).mock(return_value=response("responses.json", "prompt_reject"))
    confirm = respx.post(url__regex=rf"{BASE}iserver/reply/.*").mock(
        return_value=response("responses.json", "error_must_not_call", status=500)
    )
    status = respx.get(STATUS).mock(return_value=response("responses.json", "empty"))
    mock_no_working_orders()

    error = failure(await broker().place(open_intent()))

    assert error.kind == "rejected"
    assert not confirm.called and not status.called


@respx.mock
@pytest.mark.asyncio
async def test_dry_run_broker_never_posts() -> None:
    error = failure(
        await broker(replace(DEFAULT_BROKER, dry_run=True)).place(open_intent())
    )

    assert error.kind == "auth"
    assert len(respx.calls) == 0


@respx.mock
@pytest.mark.asyncio
async def test_a_foreign_order_carries_its_venue() -> None:
    """A BVME listing must never go out as a naked SMART order."""
    asked: list[tuple[str, str | None]] = []

    async def _lookup(ticker: str, venue: str | None) -> int:
        asked.append((ticker, venue))
        return CONID

    submit = submit_ok()
    status_filled()
    mock_no_working_orders()

    placed = ok_result(
        await broker(
            replace(DEFAULT_BROKER, exchange="BVME", conid_lookup=_lookup)
        ).place(sized_open("ENI.MI", 1.0, 1000.0))
    )

    assert placed.ok and asked == [("ENI.MI", "BVME")]
    ticket = json.loads(submit.calls[0].request.content.decode())["orders"][0]
    assert ticket["exchange"] == "BVME"


@respx.mock
@pytest.mark.asyncio
async def test_a_us_order_carries_no_venue() -> None:
    """The US path is unchanged: no ``exchange`` field, so SMART routing stands."""
    submit = submit_ok()
    status_filled()
    mock_no_working_orders()

    await broker().place(open_intent())

    ticket = json.loads(submit.calls[0].request.content.decode())["orders"][0]
    assert "exchange" not in ticket
