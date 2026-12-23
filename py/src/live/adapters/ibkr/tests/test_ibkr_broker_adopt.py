# ``IbkrBroker`` adoption: a working order for our key is USED, never re-sent.
# Broker-truth dedupe: the working-orders read is the authority. A row carrying
# our KEY-level ``ref_prefix(key)`` (any bar, or a legacy one-token ref) means
# the order already exists — wait on it (ADOPTED), no POST.

from __future__ import annotations

import json
from dataclasses import replace
from typing import cast

import httpx
import pandas as pd
import pytest
import respx

from src.exec.refs import scope_tag
from src.live.adapters.ibkr.tests.conftest import (
    BASE,
    CONID,
    DEFAULT_BROKER,
    OPEN_ORDERS,
    SCOPE,
    STATUS,
    SUBMIT,
    broker,
    captured_working_order,
    cohort_ok,
    filled_status,
    json_response,
    ok_result,
    open_intent,
    orders_response,
    response,
    working_order_appears,
)
from src.live.identity import OrderOutcome, intent_key, order_ref


@respx.mock
@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["bar", "legacy", "earlier"])
async def test_working_orders_matching_our_key_prefix_are_adopted(shape: str) -> None:
    """Same bar, legacy one-token ref, and a previous decision bar are all adopted."""
    early = cast("pd.Timestamp", pd.Timestamp("2024-06-03T20:00:00Z"))
    late = cast("pd.Timestamp", pd.Timestamp("2024-06-04T20:00:00Z"))
    intent = open_intent(decision_ts=late if shape == "earlier" else None)
    key = intent_key(
        SCOPE, open_intent(decision_ts=early) if shape == "earlier" else intent
    )
    ref = f"{scope_tag(SCOPE)}-{key.token()}" if shape == "legacy" else order_ref(key)
    submit = respx.post(SUBMIT).mock(
        return_value=response("responses.json", "empty", status=500)
    )
    respx.get(OPEN_ORDERS).mock(
        return_value=orders_response(captured_working_order(ref))
    )
    respx.get(STATUS).mock(return_value=json_response(filled_status()))
    wired = (
        broker(replace(DEFAULT_BROKER, now=lambda: late + pd.Timedelta(days=1)))
        if shape == "earlier"
        else broker()
    )

    placed = ok_result(await wired.place(intent))

    assert placed.ok and placed.position_id == str(CONID)
    assert placed.outcome is OrderOutcome.ADOPTED
    assert not submit.called


@respx.mock
@pytest.mark.asyncio
async def test_adopted_resting_order_stays_pending_with_allow_oth() -> None:
    """An adopted order still resting at the deadline stays PENDING, not ADOPTED."""
    intent = open_intent()
    ref = order_ref(intent_key(SCOPE, intent))
    submit = respx.post(SUBMIT).mock(
        return_value=response("responses.json", "empty", status=500)
    )
    respx.get(OPEN_ORDERS).mock(
        return_value=orders_response(captured_working_order(ref))
    )
    respx.get(STATUS).mock(return_value=response("responses.json", "submitted_zero"))

    placed = ok_result(
        await broker(replace(DEFAULT_BROKER, allow_oth=True)).place(intent)
    )

    assert placed.outcome is OrderOutcome.PENDING
    assert placed.fill is None and placed.position_id is None
    assert not submit.called


@respx.mock
@pytest.mark.asyncio
async def test_ambiguous_submit_adopts_a_working_order() -> None:
    """A POST that errored but landed: the working order is SEEN, not re-sent."""
    intent = open_intent()
    ref = order_ref(intent_key(SCOPE, intent))
    respx.post(SUBMIT).mock(side_effect=httpx.ConnectTimeout("down"))
    working_order_appears(ref)

    placed = ok_result(
        await broker(replace(DEFAULT_BROKER, allow_oth=True)).place(intent)
    )

    assert placed.ok and placed.position_id == str(CONID)


@respx.mock
@pytest.mark.asyncio
async def test_confirm_post_adopts_when_a_working_order_appears() -> None:
    """INV-1: before the confirm POST a working order for our key is ADOPTED."""
    intent = open_intent()
    ref = order_ref(intent_key(SCOPE, intent))
    respx.post(SUBMIT).mock(return_value=response("responses.json", "reply_confirm"))
    confirm = respx.post(f"{BASE}iserver/reply/r0").mock(
        return_value=response("responses.json", "error_must_not_call", status=500)
    )
    working_order_appears(ref)

    placed = ok_result(
        await broker(replace(DEFAULT_BROKER, allow_oth=True)).place(intent)
    )

    assert placed.ok and not confirm.called


@respx.mock
@pytest.mark.asyncio
async def test_reply_loop_overflow_adopts_a_live_order() -> None:
    """The last confirm may have submitted the order: a working one is ADOPTED."""
    intent = open_intent()
    ref = order_ref(intent_key(SCOPE, intent))
    respx.post(SUBMIT).mock(return_value=response("responses.json", "reply_again"))
    respx.post(url__regex=rf"{BASE}iserver/reply/.*").mock(
        return_value=response("responses.json", "reply_next")
    )
    working_order_appears(ref)

    placed = ok_result(
        await broker(replace(DEFAULT_BROKER, allow_oth=True)).place(intent)
    )

    assert placed.ok and placed.position_id == str(CONID)


def _dead_row(ref: str) -> dict[str, object]:
    dead = captured_working_order(ref)
    dead["status"] = "Inactive"
    dead["order_ccp_status"] = "Inactive"
    dead["filledQuantity"] = 0.0
    dead["order_status_description"] = "Order Not Submitted"
    return dead


@respx.mock
@pytest.mark.asyncio
async def test_a_terminal_unfilled_row_for_our_ref_is_never_reposted() -> None:
    """The F1 guard: a dead row for this bar's exact ref blocks the re-POST."""
    intent = open_intent()
    ref = order_ref(intent_key(SCOPE, intent))
    respx.get(OPEN_ORDERS).mock(return_value=orders_response(_dead_row(ref)))

    (result,) = cohort_ok(await broker().place_cohort((intent,)))

    assert result.ok is False and result.outcome is OrderOutcome.REJECTED
    assert "Order Not Submitted" in result.message
    assert "not placed" not in result.message


@respx.mock
@pytest.mark.asyncio
async def test_a_different_decision_bar_mints_a_new_ref_and_does_post() -> None:
    """A prior bar's dead row must NOT block the next bar: new bar = new cOID."""
    early = cast("pd.Timestamp", pd.Timestamp("2024-06-03T14:30:00Z"))
    late = cast("pd.Timestamp", pd.Timestamp("2024-06-03T14:35:00Z"))
    early_ref = order_ref(intent_key(SCOPE, open_intent(decision_ts=early)))
    late_ref = order_ref(intent_key(SCOPE, open_intent(decision_ts=late)))
    submit = respx.post(SUBMIT).mock(
        return_value=response("responses.json", "submit_accepted")
    )
    respx.get(OPEN_ORDERS).mock(return_value=orders_response(_dead_row(early_ref)))
    respx.get(STATUS).mock(return_value=json_response(filled_status()))

    placed = ok_result(await broker().place(open_intent(decision_ts=late)))

    assert placed.outcome is OrderOutcome.PLACED and submit.called
    posted = json.loads(submit.calls[0].request.content.decode())
    assert posted["orders"][0]["cOID"] == late_ref


@respx.mock
@pytest.mark.asyncio
async def test_a_filled_row_for_the_ref_stays_on_the_fill_path() -> None:
    """A FILLED terminal row belongs to the fill fold, never to the dead-row guard."""
    intent = open_intent()
    ref = order_ref(intent_key(SCOPE, intent))
    filled = captured_working_order(ref)
    filled["status"] = "Filled"
    filled["order_ccp_status"] = "Filled"
    filled["filledQuantity"] = 1.0
    submit = respx.post(SUBMIT).mock(
        return_value=response("responses.json", "submit_accepted")
    )
    respx.get(OPEN_ORDERS).mock(return_value=orders_response(filled))
    respx.get(STATUS).mock(return_value=json_response(filled_status()))

    placed = ok_result(await broker().place(intent))

    assert placed.ok and submit.called


@respx.mock
@pytest.mark.asyncio
async def test_a_working_row_with_no_readable_order_id_is_not_adopted() -> None:
    """A working row we cannot join (no id) is skipped, never adopted."""
    intent = open_intent()
    row = captured_working_order(order_ref(intent_key(SCOPE, intent)))
    del row["orderId"]
    submit = respx.post(SUBMIT).mock(
        return_value=response("responses.json", "submit_accepted")
    )
    respx.get(OPEN_ORDERS).mock(return_value=orders_response(row))
    respx.get(STATUS).mock(return_value=json_response(filled_status()))

    placed = ok_result(await broker().place(intent))

    assert placed.ok and submit.called
