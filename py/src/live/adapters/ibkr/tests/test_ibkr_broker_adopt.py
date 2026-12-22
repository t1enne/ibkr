"""``IbkrBroker`` adoption: a working order for our key is USED, never re-sent.

Broker-truth dedupe: the working-orders read is the authority. A row carrying
our KEY-level ``ref_prefix(key)`` (any bar, or a legacy one-token ref) means the
order already exists — wait on it (``ADOPTED``), no POST. The same holds for a
POST that errored but landed, a confirm that would duplicate a live order, and a
reply-loop overflow.
"""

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
    CYCLE_TS,
    DEFAULT_BROKER,
    ORDER_ID,
    SCOPE,
    STATUS,
    SUBMIT,
    broker,
    captured_working_order,
    cohort_ok,
    filled_status,
    ok_result,
    open_intent,
)
from src.live.identity import OrderOutcome, intent_key, order_ref


@respx.mock
@pytest.mark.asyncio
async def test_working_order_for_our_key_is_adopted_not_resubmitted() -> None:
    """A working order carrying our key prefix means the order EXISTS — adopt it."""
    intent = open_intent()
    ref = order_ref(intent_key(SCOPE, intent))
    submit = respx.post(SUBMIT).mock(return_value=httpx.Response(500, json={}))
    respx.get(f"{BASE}iserver/account/orders").mock(
        return_value=httpx.Response(200, json={"orders": [captured_working_order(ref)]})
    )
    respx.get(STATUS).mock(return_value=httpx.Response(200, json=filled_status()))

    placed = ok_result(await broker().place(intent))

    assert placed.ok and placed.position_id == str(CONID)
    assert placed.outcome is OrderOutcome.ADOPTED
    assert not submit.called  # adopted, never re-sent


@respx.mock
@pytest.mark.asyncio
async def test_later_bar_adopts_an_order_minted_on_an_earlier_bar() -> None:
    """The CORE identity fix: adoption survives a bar change.

    Cycle 1's open timed out while live. Cycle 2 re-runs on a LATER decision bar
    with a DIFFERENT wall clock. The key-level prefix carries no bar, so the
    pre-flight finds cycle 1's working order and ADOPTS it — no second submit.
    A new bar mints a new cOID for a NEW attempt, never a duplicate of a live one.
    """
    early_bar = cast("pd.Timestamp", pd.Timestamp("2024-06-03T20:00:00Z"))
    late_bar = cast("pd.Timestamp", pd.Timestamp("2024-06-04T20:00:00Z"))
    prior_ref = order_ref(intent_key(SCOPE, open_intent(decision_ts=early_bar)))
    assert prior_ref != order_ref(intent_key(SCOPE, open_intent(decision_ts=late_bar)))
    submit = respx.post(SUBMIT).mock(return_value=httpx.Response(500, json={}))
    respx.get(f"{BASE}iserver/account/orders").mock(
        return_value=httpx.Response(
            200, json={"orders": [captured_working_order(prior_ref)]}
        )
    )
    respx.get(STATUS).mock(return_value=httpx.Response(200, json=filled_status()))
    wired = broker(
        replace(
            DEFAULT_BROKER,
            now=lambda: cast("pd.Timestamp", pd.Timestamp("2024-06-05T09:00:00Z")),
        )
    )

    placed = ok_result(await wired.place(open_intent(decision_ts=late_bar)))

    assert placed.ok and placed.position_id == str(CONID)
    assert placed.outcome is OrderOutcome.ADOPTED
    assert not submit.called  # the earlier-bar order was adopted, not re-sent
    assert early_bar < late_bar  # the bars genuinely differ


@respx.mock
@pytest.mark.asyncio
async def test_adopted_resting_order_stays_pending_with_allow_oth() -> None:
    """An adopted order still resting at the deadline stays PENDING, not ADOPTED.

    ADOPTED means an order was seen and not re-sent; with --allow-oth a resting
    zero-fill wait is a safe PENDING (no fill claimed), so the next cycle keeps
    re-reading it instead of implying progress.
    """
    intent = open_intent()
    ref = order_ref(intent_key(SCOPE, intent))
    submit = respx.post(SUBMIT).mock(return_value=httpx.Response(500, json={}))
    respx.get(f"{BASE}iserver/account/orders").mock(
        return_value=httpx.Response(200, json={"orders": [captured_working_order(ref)]})
    )
    respx.get(STATUS).mock(
        return_value=httpx.Response(
            200,
            json={"order_status": "Submitted", "cum_fill": "0", "total_size": "1"},
        )
    )

    placed = ok_result(
        await broker(replace(DEFAULT_BROKER, allow_oth=True)).place(intent)
    )

    assert placed.ok is True and placed.outcome is OrderOutcome.PENDING
    assert placed.fill is None and placed.position_id is None
    assert not submit.called


@respx.mock
@pytest.mark.asyncio
async def test_ambiguous_submit_adopts_a_working_order() -> None:
    """A POST that errored but landed: the working order is SEEN, not re-sent."""
    intent = open_intent()
    ref = order_ref(intent_key(SCOPE, intent))
    respx.post(SUBMIT).mock(side_effect=httpx.ConnectTimeout("down"))
    # The pre-flight sees nothing (the POST has not landed yet); the post-error
    # re-check finds the order the failed POST actually placed.
    respx.get(f"{BASE}iserver/account/orders").mock(
        side_effect=[
            httpx.Response(200, json={"orders": []}),
            httpx.Response(200, json={"orders": [captured_working_order(ref)]}),
        ]
    )
    respx.get(STATUS).mock(return_value=httpx.Response(200, json=filled_status()))

    placed = ok_result(
        await broker(replace(DEFAULT_BROKER, allow_oth=True)).place(intent)
    )

    assert placed.ok and placed.position_id == str(CONID)


@respx.mock
@pytest.mark.asyncio
async def test_confirm_post_adopts_when_a_working_order_appears() -> None:
    """INV-1: before the confirm POST a working order for our key is ADOPTED, not confirmed."""
    intent = open_intent()
    ref = order_ref(intent_key(SCOPE, intent))
    respx.post(SUBMIT).mock(
        return_value=httpx.Response(
            200, json=[{"id": "r0", "message": ["confirm?"], "messageIds": ["o1"]}]
        )
    )
    confirm = respx.post(f"{BASE}iserver/reply/r0").mock(
        return_value=httpx.Response(500, json={"error": "must not be called"})
    )
    respx.get(f"{BASE}iserver/account/orders").mock(
        side_effect=[
            httpx.Response(200, json={"orders": []}),  # pre-flight
            httpx.Response(200, json={"orders": [captured_working_order(ref)]}),
        ]
    )
    respx.get(STATUS).mock(return_value=httpx.Response(200, json=filled_status()))

    placed = ok_result(
        await broker(replace(DEFAULT_BROKER, allow_oth=True)).place(intent)
    )

    assert placed.ok
    assert not confirm.called  # the working order was adopted, not re-confirmed


@respx.mock
@pytest.mark.asyncio
async def test_reply_loop_overflow_adopts_a_live_order() -> None:
    """The last confirm may have submitted the order: a working one is ADOPTED."""
    intent = open_intent()
    ref = order_ref(intent_key(SCOPE, intent))
    respx.post(SUBMIT).mock(
        return_value=httpx.Response(
            200, json=[{"id": "r0", "message": ["again?"], "messageIds": ["o1"]}]
        )
    )
    respx.post(url__regex=rf"{BASE}iserver/reply/.*").mock(
        return_value=httpx.Response(
            200, json=[{"id": "r-next", "message": ["again?"], "messageIds": ["o1"]}]
        )
    )
    respx.get(f"{BASE}iserver/account/orders").mock(
        side_effect=[
            httpx.Response(200, json={"orders": []}),  # pre-flight: nothing yet
            httpx.Response(200, json={"orders": [captured_working_order(ref)]}),
        ]
    )
    respx.get(STATUS).mock(return_value=httpx.Response(200, json=filled_status()))

    placed = ok_result(
        await broker(replace(DEFAULT_BROKER, allow_oth=True)).place(intent)
    )

    assert placed.ok and placed.position_id == str(CONID)


@respx.mock
@pytest.mark.asyncio
async def test_a_legacy_one_token_working_order_is_still_adopted() -> None:
    """A working order placed before the bar scope (one-token ref) is ours.

    The KEY-level prefix matches the legacy ``scope_tag-key_token`` shape too, so
    a live order minted before this change never becomes invisible to the guard
    (which would double-enter).
    """
    intent = open_intent(decision_ts=CYCLE_TS)
    key = intent_key(SCOPE, intent)
    legacy_ref = f"{scope_tag(SCOPE)}-{key.token()}"
    submit = respx.post(SUBMIT).mock(return_value=httpx.Response(500))
    session = {"orders": [captured_working_order(legacy_ref)]}
    respx.get(f"{BASE}iserver/account/orders").mock(
        return_value=httpx.Response(200, json=session)
    )
    respx.get(STATUS).mock(return_value=httpx.Response(200, json=filled_status()))

    placed = ok_result(await broker().place(intent))

    assert placed.ok and placed.position_id == str(CONID)
    assert placed.outcome is OrderOutcome.ADOPTED
    assert not submit.called  # legacy working order adopted, never re-sent


@respx.mock
@pytest.mark.asyncio
async def test_a_terminal_unfilled_row_for_our_ref_is_never_reposted() -> None:
    """The F1 guard: the same decision bar already holds a dead row for our ref -> no POST.

    ``/iserver/account/orders`` lists the session's terminal rows (a refused
    market-data confirm leaves the order ``Inactive`` / "Order Not Submitted")
    and the gateway REFUSES the duplicate cOID while minting a NEW dead row for
    it either way — so the guard reports that row's own description and posts
    nothing. Same bar ⇒ same cOID ⇒ still one attempt that bar.
    """
    intent = open_intent(decision_ts=CYCLE_TS)
    ref = order_ref(intent_key(SCOPE, intent))
    dead = captured_working_order(ref)
    dead["status"] = "Inactive"
    dead["order_ccp_status"] = "Inactive"
    dead["filledQuantity"] = 0.0
    dead["order_status_description"] = "Order Not Submitted"
    session = {"orders": [dead]}
    # No SUBMIT route is mocked: respx raises on any request it cannot answer,
    # so a POST would fail this test loudly as well as tripping the assert below.
    respx.get(f"{BASE}iserver/account/orders").mock(
        return_value=httpx.Response(200, json=session)
    )

    (result,) = cohort_ok(await broker().place_cohort((intent,)))

    assert result.ok is False
    assert result.outcome is OrderOutcome.REJECTED
    assert "Order Not Submitted" in result.message
    assert "not placed" not in result.message


@respx.mock
@pytest.mark.asyncio
async def test_a_different_decision_bar_mints_a_new_ref_and_does_post() -> None:
    """A prior bar's terminal row must NOT block the next bar: new bar = new cOID.

    The terminal-unfilled guard compares the EXACT current-bar ref. Cycle 1 on
    bar A died unfilled; cycle 2 on bar B mints a different cOID and POSTs it —
    the retry is OUR bar rule, not the gateway's session cOID registry.
    """
    early_bar = cast("pd.Timestamp", pd.Timestamp("2024-06-03T14:30:00Z"))
    late_bar = cast("pd.Timestamp", pd.Timestamp("2024-06-03T14:35:00Z"))
    early_ref = order_ref(intent_key(SCOPE, open_intent(decision_ts=early_bar)))
    late_ref = order_ref(intent_key(SCOPE, open_intent(decision_ts=late_bar)))
    assert early_ref != late_ref
    dead = captured_working_order(early_ref)
    dead["status"] = "Inactive"
    dead["order_ccp_status"] = "Inactive"
    dead["filledQuantity"] = 0.0
    dead["order_status_description"] = "Order Not Submitted"
    accepted = [{"order_id": ORDER_ID}]
    submit = respx.post(SUBMIT).mock(
        return_value=httpx.Response(200, json=accepted)
    )
    session = {"orders": [dead]}
    respx.get(f"{BASE}iserver/account/orders").mock(
        return_value=httpx.Response(200, json=session)
    )
    respx.get(STATUS).mock(return_value=httpx.Response(200, json=filled_status()))

    placed = ok_result(await broker().place(open_intent(decision_ts=late_bar)))

    assert placed.ok and placed.outcome is OrderOutcome.PLACED
    assert submit.called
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
    session = {"orders": [filled]}
    accepted = [{"order_id": ORDER_ID}]
    submit = respx.post(SUBMIT).mock(return_value=httpx.Response(200, json=accepted))
    respx.get(f"{BASE}iserver/account/orders").mock(
        return_value=httpx.Response(200, json=session)
    )
    respx.get(STATUS).mock(return_value=httpx.Response(200, json=filled_status()))

    placed = ok_result(await broker().place(intent))

    assert placed.ok  # the dead-row guard did NOT turn a fill into a rejection
    assert submit.called


@respx.mock
@pytest.mark.asyncio
async def test_a_working_row_with_no_readable_order_id_is_not_adopted() -> None:
    """A working row we cannot join (no id) is skipped, never adopted."""
    intent = open_intent()
    row = captured_working_order(order_ref(intent_key(SCOPE, intent)))
    del row["orderId"]
    submit = respx.post(SUBMIT).mock(
        return_value=httpx.Response(200, json=[{"order_id": ORDER_ID}])
    )
    respx.get(f"{BASE}iserver/account/orders").mock(
        return_value=httpx.Response(200, json={"orders": [row]})
    )
    respx.get(STATUS).mock(return_value=httpx.Response(200, json=filled_status()))

    placed = ok_result(await broker().place(intent))

    assert placed.ok and submit.called


@respx.mock
@pytest.mark.asyncio
async def test_resync_is_a_noop() -> None:
    """The broker is the source of truth: a cycle-start resync reconciles nothing."""
    result = await broker().resync()

    assert cohort_ok(result) == ()
    assert len(respx.calls) == 0  # nothing read, nothing written
