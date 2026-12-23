# Step 5 critical paths: entry fill -> placed OCA bracket; UNPROTECTED fail-closed.
# Every request runs through the REAL ``IbkrClient`` against respx over the
# captured gateway fixtures: a confirmed entry fill places + CONFIRMS the OCA
# pair in the SAME cycle and only reports it after a working-orders re-read
# shows every leg Submitted; a lone-sl bracket is verified without indexing a
# pair; an unproven pair reports UNPROTECTED and rolls back with the entry's side.

from __future__ import annotations

import json
from dataclasses import replace
from typing import cast

import httpx
import pytest
import respx

from src.bt.state import ActionType, PortfolioState
from src.exec.refs import scope_tag
from src.exec.types import OrderType
from src.live.adapters.ibkr.broker import IbkrBroker
from src.live.adapters.ibkr.tests.conftest import (
    ACCOUNT,
    BASE,
    CONID,
    CYCLE_TS,
    OPEN_ORDERS,
    REPLY,
    STATUS,
    SUBMIT,
    broker,
    close_intent,
    cohort_ok,
    fixture,
    json_response,
    long_lot,
    mock_no_working_orders,
    orders_response,
    response,
)
from src.live.identity import OrderOutcome
from src.live.pure import OrderResult
from src.live.result import Ok
from src.live.types import OrderIntent

_CANCEL = f"{BASE}iserver/account/{ACCOUNT}/order/"


def _tightened_stop() -> tuple[OrderIntent, ...]:
    """The single new stop leg a tighten of a stop-only lot would mint."""
    return (
        OrderIntent(
            symbol="AAPL",
            action=ActionType.close,
            qty=1.0,
            ref_price=94.0,
            reason="protect AAPL stop",
            position_id=str(CONID),
            stop_loss=94.0,
            decision_ts=CYCLE_TS,
            order_type=OrderType.STP,
            protective=True,
            position_side=ActionType.long,
        ),
    )


def _entry_intent(sl: float | None, tp: float | None = None) -> OrderIntent:
    """A levelled long entry the broker will fill, then protect."""
    return OrderIntent(
        symbol="AAPL",
        action=ActionType.long,
        qty=1.0,
        ref_price=100.0,
        reason="open long (flat->long)",
        stop_loss=sl,
        take_profit=tp,
        decision_ts=CYCLE_TS,
        cash_bound=1000.0,
    )


def _challenge() -> list[object]:
    return cast("list[object]", fixture("gateway_stop_submit_challenge.json", "orders"))


def _confirmed_reply() -> dict[str, object]:
    reply = cast(
        "dict[str, object]", fixture("gateway_stop_submit_confirmed.json", "reply")
    )
    return {"reply": reply}


def _leg_rows(refs: tuple[str, ...]) -> list[dict[str, object]]:
    """Captured bracket rows re-stamped with *refs* (Stop first, Limit second)."""
    rows = cast(
        "list[dict[str, object]]",
        fixture("gateway_bracket_working.json", "orders"),
    )
    out: list[dict[str, object]] = []
    for i, ref in enumerate(refs):
        mine = dict(rows[i])
        mine["order_ref"] = ref
        mine["orderId"] = 463681097 + i
        out.append(mine)
    return out


class _BracketMocks:
    """Respx routes whose working-orders read MOVES as our bracket lands."""

    def __init__(self) -> None:
        self.submit_calls: list[dict[str, object]] = []

    def submit(self, request: httpx.Request) -> httpx.Response:
        body = cast("dict[str, object]", json.loads(request.content.decode()))
        self.submit_calls.append(body)
        if "isSingleGroup" in json.dumps(body.get("orders", [])):
            return json_response(_challenge())
        return response("responses.json", "submit_accepted")

    def working(self, _request: httpx.Request) -> httpx.Response:
        for call in self.submit_calls:
            orders = cast("list[object]", call.get("orders", []))
            if any("isSingleGroup" in json.dumps(o) for o in orders):
                refs = tuple(str(cast("dict[str, object]", o)["cOID"]) for o in orders)
                return orders_response(*_leg_rows(refs))
        return response("responses.json", "empty_orders")

    @classmethod
    def wire(cls) -> _BracketMocks:
        mocks = cls()
        respx.post(SUBMIT).mock(side_effect=mocks.submit)
        respx.get(STATUS).mock(return_value=response("responses.json", "filled"))
        respx.post(url__regex=rf"{REPLY}.*").mock(
            return_value=json_response(_confirmed_reply())
        )
        respx.get(OPEN_ORDERS).mock(side_effect=mocks.working)
        return mocks


@respx.mock
@pytest.mark.asyncio
async def test_entry_fill_places_confirms_and_proves_the_oca_pair_resting() -> None:
    _BracketMocks.wire()

    results = cohort_ok(
        await broker().place_cohort((_entry_intent(sl=95.0, tp=110.0),))
    )

    stop = [r for r in results if r.message.startswith("protect AAPL stop")]
    take = [r for r in results if r.message.startswith("protect AAPL take_profit")]
    assert len(stop) == 1 and stop[0].ok is True
    assert len(take) == 1 and take[0].ok is True


@respx.mock
@pytest.mark.asyncio
async def test_lone_sl_bracket_is_verified_without_a_pair_index() -> None:
    _BracketMocks.wire()

    results = cohort_ok(await broker().place_cohort((_entry_intent(sl=95.0),)))

    stop = [r for r in results if r.message.startswith("protect AAPL stop")]
    assert len(stop) == 1 and stop[0].ok is True


@respx.mock
@pytest.mark.asyncio
async def test_pair_never_re_read_as_submitted_reports_unprotected() -> None:
    respx.post(SUBMIT).mock(
        side_effect=[
            response("responses.json", "submit_accepted"),
            json_response(_challenge()),
        ]
    )
    respx.get(STATUS).mock(return_value=response("responses.json", "filled"))
    respx.post(url__regex=rf"{REPLY}.*").mock(
        return_value=json_response(_confirmed_reply())
    )
    mock_no_working_orders()

    results = cohort_ok(await broker().place_cohort((_entry_intent(sl=95.0),)))

    unprotected = [r for r in results if r.outcome.value == "unprotected"]
    assert len(unprotected) == 1
    assert unprotected[0].ok is False and unprotected[0].error_kind == "unprotected"


@respx.mock
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entry_action", "account_position", "expected_close_side"),
    [(ActionType.long, 1, "SELL"), (ActionType.short, -1, "BUY")],
)
async def test_unproven_protection_rolls_back_with_the_side_its_entry_proved(
    entry_action: ActionType, account_position: int, expected_close_side: str
) -> None:
    """A bracket never proven resting closes the fill at market on the entry side."""
    submit_calls: list[list[dict[str, object]]] = []

    def submit(request: httpx.Request) -> httpx.Response:
        body = cast("dict[str, object]", json.loads(request.content.decode()))
        orders = cast("list[dict[str, object]]", body.get("orders", []))
        submit_calls.append(orders)
        if any("isSingleGroup" in json.dumps(o) for o in orders):
            return json_response(_challenge())
        return response("responses.json", "submit_accepted")

    respx.post(SUBMIT).mock(side_effect=submit)
    respx.post(url__regex=rf"{REPLY}.*").mock(
        return_value=json_response(_confirmed_reply())
    )
    respx.get(STATUS).mock(return_value=response("responses.json", "filled"))
    mock_no_working_orders()
    held = "long_aapl" if account_position > 0 else "short_aapl_1"
    respx.get(f"{BASE}portfolio/{ACCOUNT}/positions/0").mock(
        side_effect=[
            response("responses.json", "empty_list"),
            response("positions.json", held),
        ]
    )
    entry = OrderIntent(
        symbol="AAPL",
        action=entry_action,
        qty=1.0,
        ref_price=100.0,
        reason="open",
        stop_loss=146.91058482,
        decision_ts=CYCLE_TS,
        cash_bound=1000.0,
    )

    results = cohort_ok(await broker().place_cohort((entry,)))

    pair_orders = [
        o for o in submit_calls if any("isSingleGroup" in json.dumps(x) for x in o)
    ]
    assert len(pair_orders) == 1 and pair_orders[0][0]["price"] == 146.91
    close_ticket = submit_calls[-1][0]
    assert close_ticket["side"] == expected_close_side
    assert close_ticket["orderType"] == "MKT"
    assert any(r.outcome is OrderOutcome.UNPROTECTED for r in results)
    closed = [r for r in results if r.intent.reason.startswith("synthetic close")]
    assert len(closed) == 1 and closed[0].ok is True


# --- the per-cycle naked-lot backstop ---------------------------------------


def _lot_book(symbol: str = "AAPL") -> PortfolioState:
    """A scope book holding ONE open, ARMED lot (position_id IS the conid)."""
    state = long_lot(position_id=str(CONID))
    (position,) = state.positions["AAPL"]
    return replace(state, positions={symbol: (replace(position, stop_loss=95.0),)})


def _lone_leg(
    *, ref: str | None = None, status: str = "Submitted"
) -> dict[str, object]:
    """Row 0 of the captured bracket read: OUR lone STP leg re-stamped for us."""
    row = dict(
        cast(
            "list[dict[str, object]]",
            fixture("gateway_bracket_working.json", "orders"),
        )[0]
    )
    row["status"] = status
    row["order_ccp_status"] = status
    row["order_ref"] = ref if ref is not None else f"{scope_tag('momentum')}-11111111"
    return row


def _new_leg(ref: str) -> dict[str, object]:
    row = _lone_leg(ref=ref)
    row["orderId"] = 463681199
    return row


async def _attest(b: IbkrBroker) -> tuple[OrderResult, ...]:
    attested = await b.attest_protection(_lot_book())
    assert isinstance(attested, Ok)
    return cast("tuple[OrderResult, ...]", attested.value)


@respx.mock
@pytest.mark.asyncio
async def test_backstop_reports_a_lot_resting_no_leg_as_unprotected() -> None:
    mock_no_working_orders()

    results = await _attest(broker())

    assert len(results) == 1 and results[0].outcome is OrderOutcome.UNPROTECTED
    assert results[0].error_kind == "unprotected"
    assert results[0].position_id == str(CONID)


@respx.mock
@pytest.mark.asyncio
async def test_backstop_silent_for_a_lot_resting_a_lone_sl() -> None:
    respx.get(OPEN_ORDERS).mock(return_value=orders_response(_lone_leg()))

    assert await _attest(broker()) == ()


@respx.mock
@pytest.mark.asyncio
async def test_backstop_reports_unprotected_on_a_failed_working_read() -> None:
    respx.get(OPEN_ORDERS).mock(
        return_value=response("responses.json", "unauth_error", status=503)
    )

    results = await _attest(broker())

    assert [r.outcome for r in results] == [OrderOutcome.UNPROTECTED]


@respx.mock
@pytest.mark.asyncio
async def test_backstop_places_nothing_and_attests_only() -> None:
    mocks = _BracketMocks.wire()

    await _attest(broker())

    assert mocks.submit_calls == []


# --- a lone leg is acted on by replace and cancel ---------------------------


@respx.mock
@pytest.mark.asyncio
async def test_replace_on_a_lone_sl_cancels_the_existing_leg_never_duplicates() -> None:
    """A lone leg is cancelled before the tighten, never duplicated on top."""
    tag = scope_tag("momentum")
    cancel_calls: list[str] = []
    posts: list[list[dict[str, object]]] = []

    def working(_request: httpx.Request) -> httpx.Response:
        if posts:
            return orders_response(_new_leg(str(posts[0][0]["cOID"])))
        if cancel_calls:
            return response("responses.json", "empty_orders")
        return orders_response(_lone_leg(ref=f"{tag}-11111111"))

    def cancel(request: httpx.Request) -> httpx.Response:
        cancel_calls.append(str(request.url))
        return response("responses.json", "cancel_nested_ok")

    def submit(request: httpx.Request) -> httpx.Response:
        orders = cast("list[dict[str, object]]", json.loads(request.content)["orders"])
        posts.append(orders)
        return response("responses.json", "submit_accepted")

    respx.get(OPEN_ORDERS).mock(side_effect=working)
    respx.delete(url__regex=rf"{_CANCEL}.*").mock(side_effect=cancel)
    respx.post(SUBMIT).mock(side_effect=submit)

    results = cohort_ok(await broker().place_cohort(_tightened_stop()))

    assert len(cancel_calls) == 1
    assert len(posts) == 1 and str(posts[0][0]["orderType"]) == "STP"
    assert str(posts[0][0]["cOID"]).startswith(f"{tag}-")
    assert len(results) == 1 and results[0].ok is True


@respx.mock
@pytest.mark.asyncio
async def test_close_of_a_lot_holding_a_lone_sl_cancels_it_first() -> None:
    """Invariant 6: the lone leg is cancelled-and-confirmed BEFORE the close."""
    tag = scope_tag("momentum")
    cancel_calls: list[str] = []
    cancelled_before_submit: list[bool] = []

    def working(_request: httpx.Request) -> httpx.Response:
        if cancel_calls:
            return response("responses.json", "empty_orders")
        return orders_response(_lone_leg(ref=f"{tag}-11111111"))

    def cancel(request: httpx.Request) -> httpx.Response:
        cancel_calls.append(str(request.url))
        return response("responses.json", "cancel_nested_ok")

    def submit(_request: httpx.Request) -> httpx.Response:
        cancelled_before_submit.append(bool(cancel_calls))
        return response("responses.json", "submit_accepted")

    respx.get(OPEN_ORDERS).mock(side_effect=working)
    respx.delete(url__regex=rf"{_CANCEL}.*").mock(side_effect=cancel)
    respx.post(SUBMIT).mock(side_effect=submit)
    respx.get(STATUS).mock(return_value=response("responses.json", "filled"))
    respx.get(f"{BASE}portfolio/{ACCOUNT}/positions/0").mock(
        return_value=response("positions.json", "long_aapl")
    )

    results = cohort_ok(
        await broker().place_cohort((close_intent(),), long_lot("555000111"))
    )

    assert len(cancel_calls) == 1
    assert cancelled_before_submit == [True]
    assert len(results) == 1 and results[0].ok is True


@respx.mock
@pytest.mark.asyncio
async def test_close_refused_when_the_lone_leg_cannot_be_proven_gone() -> None:
    """An unconfirmable cancel REFUSES the close (never over-reduce)."""
    tag = scope_tag("momentum")
    respx.get(OPEN_ORDERS).mock(
        return_value=orders_response(_lone_leg(ref=f"{tag}-11111111"))
    )
    respx.delete(url__regex=rf"{_CANCEL}.*").mock(
        return_value=response("responses.json", "cancel_nested_ok")
    )

    results = cohort_ok(
        await broker().place_cohort((close_intent(),), long_lot("555000111"))
    )

    assert results and results[0].outcome is OrderOutcome.UNPROTECTED
    assert not any(call.request.method == "POST" for call in respx.calls)
