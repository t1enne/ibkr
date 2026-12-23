"""Wire fixtures parse as the contract model; client confirm/cancel hit the edge.

REGRESSION: each fixture pins wire names the placement/parser path depends on
(a rename in a capture is a broken parser, not a cosmetic change).
"""

from __future__ import annotations

import json
from typing import cast

import pytest
import respx

from src.data.ibkr.client import IbkrClient, IbkrClientConfig
from src.live.adapters.ibkr.orders import classify_reply, parse_working_order
from src.live.adapters.ibkr.tests.conftest import ACCOUNT, BASE, fixture, response


def test_stop_submit_challenge_fixture_classifies_as_confirm() -> None:
    orders = fixture("gateway_stop_submit_challenge.json", "orders")
    outcome = classify_reply(cast("list[object]", orders))
    assert outcome.kind == "confirm" and outcome.reply_id
    assert "o10331" in outcome.message


def test_stop_submit_confirmed_fixture_classifies_as_success() -> None:
    reply = fixture("gateway_stop_submit_confirmed.json", "reply")
    outcome = classify_reply(cast("dict[str, object]", reply))
    assert (outcome.kind, outcome.order_id) == ("success", "463681097")


def test_bracket_working_fixture_parses_both_legs_with_wire_names() -> None:
    rows = cast(
        "list[dict[str, object]]", fixture("gateway_bracket_working.json", "orders")
    )
    stop = parse_working_order(rows[0])
    take = parse_working_order(rows[1])
    foreign = parse_working_order(rows[2])
    assert stop is not None and take is not None and foreign is None
    assert (stop.order_type, stop.level, stop.status, stop.conid) == (
        "Stop",
        92.10,
        "Submitted",
        265598,
    )
    assert (take.order_type, take.level) == ("Limit", 108.0)
    assert stop.side == take.side == "SELL"
    assert (stop.order_id, take.order_id) == ("463681097", "463681098")


@respx.mock
@pytest.mark.asyncio
async def test_client_confirm_posts_the_reply_confirmation() -> None:
    endpoint = respx.post(f"{BASE}iserver/reply/dlm_abc").mock(
        return_value=response("responses.json", "confirm_ok")
    )
    client = IbkrClient(IbkrClientConfig(base_url=BASE, account=ACCOUNT))
    body = await client.confirm("dlm_abc")
    sent = json.loads(endpoint.calls[0].request.content.decode())
    assert sent == {"confirmed": True}
    assert body["order_id"] == "463681097"
    await client.aclose()


@respx.mock
@pytest.mark.asyncio
async def test_client_cancel_order_deletes_the_order_endpoint() -> None:
    endpoint = respx.delete(f"{BASE}iserver/account/{ACCOUNT}/order/463681097").mock(
        return_value=response("responses.json", "cancel_ok")
    )
    client = IbkrClient(IbkrClientConfig(base_url=BASE, account=ACCOUNT))
    body = await client.cancel_order(ACCOUNT, "463681097")
    assert body["orderCancelSuccess"] is True
    assert endpoint.calls.call_count == 1
    await client.aclose()
