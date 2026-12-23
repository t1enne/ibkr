# ``IbkrBroker.place_cohort``: deterministic sequencing, scaling, unsafe drops.
# The cohort loop is broker-truth too: one bad symbol never abandons the rest,
# an open cohort is scaled by ONE shared cash factor, and a STRUCTURAL drop
# reports ``UNFUNDED`` (unsafe at exit) unlike a genuine ``REJECTED`` refusal.

from __future__ import annotations

import json
from dataclasses import replace

import pytest
import respx

from src.bt.state import ActionType
from src.live.adapters.ibkr.tests.conftest import (
    DEFAULT_BROKER,
    POSITIONS,
    STATUS,
    SUBMIT,
    FakeExposure,
    broker,
    close_intent,
    cohort_ok,
    filled_status,
    json_response,
    long_lot,
    mock_flip_positions,
    mock_no_working_orders,
    open_intent,
    response,
    sized_open,
)
from src.live.identity import OrderOutcome
from src.live.report import _UNSAFE_OUTCOMES


@respx.mock
@pytest.mark.asyncio
async def test_place_cohort_is_deterministic_and_survives_one_failure() -> None:
    respx.post(SUBMIT).mock(
        side_effect=[
            response("responses.json", "submit_rejected"),
            response("responses.json", "submit_accepted"),
        ]
    )
    respx.get(STATUS).mock(return_value=json_response(filled_status()))
    mock_no_working_orders()

    result = await broker().place_cohort(
        (
            sized_open("AAPL", 10.0, 100_000.0),
            sized_open("MSFT", 10.0, 100_000.0),
        )
    )

    first, second = cohort_ok(result)
    assert (first.intent.symbol, first.ok) == ("AAPL", False)
    assert "rejected" in first.message
    assert (second.intent.symbol, second.ok) == ("MSFT", True)


@respx.mock
@pytest.mark.asyncio
async def test_over_cash_open_cohort_is_scaled_by_one_shared_factor() -> None:
    """Two opens at 100% of shared cash each are scaled by the same 0.75 factor."""
    submit = respx.post(SUBMIT).mock(
        return_value=response("responses.json", "submit_accepted")
    )
    respx.get(STATUS).mock(return_value=json_response(filled_status()))
    mock_no_working_orders()
    messages: list[str] = []
    wired = broker(replace(DEFAULT_BROKER, log=messages.append))

    result = await wired.place_cohort(
        (
            sized_open("AAPL", qty=100.0, bound=15000.0),
            sized_open("MSFT", qty=100.0, bound=15000.0),
        )
    )

    assert all(r.ok for r in cohort_ok(result))
    posted = sorted(
        json.loads(call.request.content.decode())["orders"][0]["quantity"]
        for call in submit.calls
    )
    assert posted == [75.0, 75.0]
    notice = [m for m in messages if m.startswith("cohort scaled")]
    assert len(notice) == 1 and "AAPL" in notice[0] and "MSFT" in notice[0]


@respx.mock
@pytest.mark.asyncio
async def test_scaled_open_floors_to_4dp_and_drops_only_zero() -> None:
    """A scaled open sends its 4-dp fractional qty; one below the epsilon drops."""
    submit = respx.post(SUBMIT).mock(
        return_value=response("responses.json", "submit_accepted")
    )
    respx.get(STATUS).mock(return_value=json_response(filled_status()))
    mock_no_working_orders()

    result = await broker().place_cohort(
        (
            sized_open("AAPL", qty=100.0, bound=5000.0),
            sized_open("MSFT", qty=0.0001, bound=5000.0),
        )
    )

    by_symbol = {r.intent.symbol: r for r in cohort_ok(result)}
    assert by_symbol["AAPL"].ok and by_symbol["AAPL"].intent.qty == 49.9999
    assert by_symbol["MSFT"].ok is False
    assert "floors to 0 shares" in by_symbol["MSFT"].message
    posted = [
        json.loads(call.request.content.decode())["orders"][0]["quantity"]
        for call in submit.calls
    ]
    assert posted == [49.9999]


@respx.mock
@pytest.mark.asyncio
async def test_an_all_opens_dropped_cohort_reports_the_unsafe_unfunded_outcome() -> (
    None
):
    """A STRUCTURAL drop carries ``UNFUNDED``, never a safe ``REJECTED``."""
    submit = respx.post(SUBMIT).mock(
        return_value=response("responses.json", "submit_accepted")
    )
    mock_no_working_orders()

    result = await broker().place_cohort(
        (
            sized_open("AAPL", qty=10.0, bound=15000.0),
            sized_open("MSFT", qty=10.0, bound=9000.0),
        )
    )

    results = cohort_ok(result)
    assert len(results) == 2 and all(r.ok is False for r in results)
    assert {r.outcome for r in results} == {OrderOutcome.UNFUNDED}
    assert {r.error_kind for r in results} == {"unfunded"}
    assert OrderOutcome.UNFUNDED in _UNSAFE_OUTCOMES
    assert OrderOutcome.UNFUNDED is not OrderOutcome.REJECTED
    assert submit.call_count == 0


@respx.mock
@pytest.mark.asyncio
async def test_lone_over_bound_open_is_rejected_not_scaled() -> None:
    """A lone open is refused on genuine cash exhaustion — never shaved, and safe."""
    submit = respx.post(SUBMIT).mock(
        return_value=response("responses.json", "submit_accepted")
    )
    mock_no_working_orders()
    messages: list[str] = []
    wired = broker(replace(DEFAULT_BROKER, log=messages.append))

    result = await wired.place_cohort((sized_open("AAPL", qty=100.0, bound=5000.0),))

    (open_result,) = cohort_ok(result)
    assert open_result.ok is False and open_result.error_kind == "rejected"
    assert open_result.outcome is OrderOutcome.REJECTED
    assert OrderOutcome.REJECTED not in _UNSAFE_OUTCOMES
    assert submit.call_count == 0
    assert not any(m.startswith("cohort scaled") for m in messages)


@respx.mock
@pytest.mark.asyncio
async def test_close_is_sequenced_before_open_in_the_cohort() -> None:
    """A close frees lot/cash, so its SELL ticket goes out before the open's BUY."""
    respx.post(SUBMIT).mock(return_value=response("responses.json", "submit_accepted"))
    respx.get(STATUS).mock(return_value=json_response(filled_status()))
    mock_flip_positions()
    mock_no_working_orders()
    wired = broker(replace(DEFAULT_BROKER, exposure=FakeExposure(1.0)))

    await wired.place_cohort((open_intent(), close_intent()), long_lot("555000111"))

    bodies = [
        call.request.content.decode()
        for call in respx.calls
        if call.request.method == "POST"
    ]
    assert bodies[0] != bodies[1]
    sides = [json.loads(body)["orders"][0]["side"] for body in bodies]
    assert sides == ["SELL", "BUY"]
    assert "20240603T143000" not in bodies[0]


@respx.mock
@pytest.mark.asyncio
async def test_flip_close_then_open_is_allowed_once_the_close_fills() -> None:
    """A same-cycle close->open flip credits our own confirmed close (in-cycle delta)."""
    submit = respx.post(SUBMIT).mock(
        return_value=response("responses.json", "submit_accepted")
    )
    respx.get(STATUS).mock(return_value=json_response(filled_status()))
    mock_flip_positions()
    mock_no_working_orders()
    wired = broker(replace(DEFAULT_BROKER, exposure=FakeExposure(1.0)))

    result = await wired.place_cohort(
        (open_intent(), close_intent()), long_lot("555000111")
    )

    placed = cohort_ok(result)
    opens = [r for r in placed if r.intent.action is ActionType.long]
    assert opens and opens[0].ok and opens[0].outcome is OrderOutcome.PLACED
    assert submit.call_count == 2


@respx.mock
@pytest.mark.asyncio
async def test_flip_open_is_refused_when_the_account_holds_more_than_our_close() -> (
    None
):
    """D1 control: the delta excuses ONLY our own close, never a foreign net."""
    submit = respx.post(SUBMIT).mock(
        return_value=response("responses.json", "submit_accepted")
    )
    respx.get(STATUS).mock(return_value=json_response(filled_status()))
    respx.get(POSITIONS).mock(
        side_effect=[
            response("positions.json", "long_aapl_6"),
            response("positions.json", "long_aapl_5"),
        ]
    )
    mock_no_working_orders()
    wired = broker(replace(DEFAULT_BROKER, exposure=FakeExposure(1.0)))

    result = await wired.place_cohort(
        (open_intent(), close_intent()), long_lot("555000111")
    )

    placed = cohort_ok(result)
    opens = [r for r in placed if r.intent.action is ActionType.long]
    assert opens and not opens[0].ok
    assert opens[0].error_kind == "divergence"
    assert submit.call_count == 1
