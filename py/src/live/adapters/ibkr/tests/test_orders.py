"""Table tests for the pure IBKR order mappings (plan phase 3)."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import cast

import pandas as pd
import pytest

from src.bt.exchange import execute_signal
from src.bt.portfolio.pure import _scale_opens
from src.bt.state import ActionType, ExecutionParams, PortfolioState
from src.exec.refs import scope_tag
from src.exec.types import (
    FixedCommission,
    OrderSide,
    OrderState,
    OrderType,
)
from src.live.adapters.ibkr.orders import (
    FillOrigin,
    OrderMappingError,
    TicketSpec,
    UnknownCloseLot,
    UnsupportedOrderType,
    build_ticket,
    classify_reply,
    is_fully_filled,
    match_working,
    order_side,
    order_state,
    parse_working_order,
    placement_order,
    scale_open_cohort,
    status_to_fill,
    validate_order,
)
from src.live.identity import (
    WorkingOrder,
    intent_key,
    order_ref,
    ref_is_ours,
    ref_is_tag,
    ref_key_token,
    ref_prefix,
)
from src.live.pure import intent_to_signal, ref_candle
from src.live.types import OrderIntent

CYCLE_TS = cast("pd.Timestamp", pd.Timestamp("2024-06-03T14:30:00Z"))
SCOPE = "momentum"
_FIXTURES = Path(__file__).parent / "fixtures"


def _captured_working_orders() -> list[dict[str, object]]:
    """The orders captured from a real Paper gateway (build 10.50.1a).

    Row 0 is OURS (carries ``order_ref``); rows 1+ are foreign (NO ``order_ref``).
    The field set is the gateway's, so a test can no longer invent a field — the
    hand-built ``cOID`` mocks hid the parser reading the wrong key.
    """
    raw = json.loads((_FIXTURES / "gateway_working_orders.json").read_text())
    return cast("list[dict[str, object]]", raw["orders"])


def replace_intent(intent: OrderIntent, **changes: object) -> OrderIntent:
    """A frozen-intent copy with *changes* applied (test convenience)."""
    return replace(intent, **changes)


#: Zero-friction, zero-commission params: the simple scale cases (requested at
#: the reference price, no reserve) reduce to the pre-fix arithmetic.
_FLAT_PARAMS = ExecutionParams(
    spread_bps=0.0, slippage_bps=0.0, commission_model=FixedCommission(0.0)
)


def _intent(
    symbol: str = "AAPL",
    action: ActionType = ActionType.long,
    position_id: str | None = None,
) -> OrderIntent:
    return OrderIntent(
        symbol=symbol,
        action=action,
        qty=10.0,
        ref_price=100.0,
        reason="test",
        position_id=position_id,
    )


# --- side resolution --------------------------------------------------------


def test_close_without_a_lot_side_is_an_error() -> None:
    with pytest.raises(UnknownCloseLot, match="lot not found"):
        order_side(_intent(action=ActionType.close, position_id="99"), None)


# --- ticket body ------------------------------------------------------------


def test_ref_is_keyed_on_the_intent_and_the_decision_bar() -> None:
    # INV-2: cOID = scope_tag-key_token-bar_token. Same key on the SAME decision
    # bar mints the SAME ref (one attempt per bar); a later bar mints a NEW ref
    # (a plain retry, no gateway-registry wait).
    early = replace_intent(_intent(), decision_ts=CYCLE_TS)
    same_bar = replace_intent(
        _intent(), decision_ts=cast("pd.Timestamp", CYCLE_TS + pd.Timedelta(seconds=45))
    )
    later_bar = replace_intent(
        _intent(), decision_ts=cast("pd.Timestamp", CYCLE_TS + pd.Timedelta(minutes=5))
    )
    assert intent_key(SCOPE, early) == intent_key(SCOPE, same_bar)
    assert order_ref(intent_key(SCOPE, early)) == order_ref(intent_key(SCOPE, same_bar))
    assert order_ref(intent_key(SCOPE, later_bar)) != order_ref(
        intent_key(SCOPE, early)
    )
    # A different intent (different symbol) mints a different ref.
    assert order_ref(intent_key(SCOPE, _intent("MSFT"))) != order_ref(
        intent_key(SCOPE, early)
    )
    # The key-level prefix carries no bar and matches BOTH bars of the key.
    key = intent_key(SCOPE, early)
    prefix = ref_prefix(key)
    assert prefix == f"{scope_tag(SCOPE)}-{key.token()}"
    assert order_ref(key) == f"{prefix}-{key.bar_token()}"
    assert order_ref(intent_key(SCOPE, later_bar)).startswith(prefix)


def test_build_ticket_open_sends_a_fractional_quantity() -> None:
    # Fractional sizing is sent as-is: no local whole-share rounding step.
    ticket = build_ticket(
        replace_intent(_intent(), qty=1.2345),
        TicketSpec(
            conid=1,
            side=OrderSide.BUY,
            order_ref=order_ref(intent_key(SCOPE, _intent())),
        ),
    )
    assert ticket.body["quantity"] == 1.2345


def test_build_ticket_close_sends_the_exact_fractional_quantity() -> None:
    # A reducing order carries the exact fractional lot qty (the close guard,
    # not a whole-share floor, keeps it from overshooting the account net).
    intent = replace_intent(_intent(action=ActionType.close, position_id="55"), qty=1.6)
    ref = order_ref(intent_key(SCOPE, intent))
    ticket = build_ticket(
        intent,
        TicketSpec(conid=1, side=order_side(intent, ActionType.long), order_ref=ref),
    )
    assert ticket.body["quantity"] == 1.6


def test_build_ticket_non_positive_quantity_is_refused() -> None:
    # Never send a zero/negative size: refuse it at the mapping boundary.
    intent = replace_intent(_intent(action=ActionType.close, position_id="55"), qty=0.0)
    with pytest.raises(OrderMappingError, match="non-positive"):
        build_ticket(
            intent,
            TicketSpec(
                conid=1,
                side=order_side(intent, ActionType.long),
                order_ref=order_ref(intent_key(SCOPE, intent)),
            ),
        )


def test_build_ticket_rejects_lmt() -> None:
    with pytest.raises(UnsupportedOrderType, match="phase 4"):
        build_ticket(
            replace_intent(_intent(), order_type=OrderType.LMT),
            TicketSpec(
                conid=1,
                side=OrderSide.BUY,
                order_ref=order_ref(intent_key(SCOPE, _intent())),
            ),
        )


@pytest.mark.parametrize(
    ("stop_loss", "take_profit"),
    [(95.0, None), (None, 110.0), (95.0, 110.0)],
)
def test_entry_ticket_carrying_a_level_is_admitted_but_never_carries_it(
    stop_loss: float | None, take_profit: float | None
) -> None:
    # Step 3 (spec): an entry carrying a level is ALLOWED — the levels rest as
    # protective CHILDREN after the entry is confirmed filled, never on the
    # entry ticket. The ticket stays MKT/DAY and body carries no ``price``.
    ticket = build_ticket(
        replace_intent(_intent(), stop_loss=stop_loss, take_profit=take_profit),
        TicketSpec(
            conid=1,
            side=OrderSide.BUY,
            order_ref=order_ref(intent_key(SCOPE, _intent())),
        ),
    )
    assert ticket.body["orderType"] == "MKT"
    assert ticket.body["tif"] == "DAY"
    assert "price" not in ticket.body


def test_protective_stp_ticket_is_gtc_and_carries_the_trigger_on_price() -> None:
    # The wire contract (spec §0): an STP trigger is ``price`` (never ``auxPrice``)
    # and the protective child rests GTC.
    child = replace_intent(
        _intent(action=ActionType.close, position_id="1"),
        order_type=OrderType.STP,
        stop_loss=92.0,
    )
    child = replace_intent(child, protective=True, position_side=ActionType.long)
    ticket = build_ticket(
        child,
        TicketSpec(
            conid=1,
            side=OrderSide.SELL,
            order_ref=order_ref(intent_key(SCOPE, child)),
        ),
    )
    assert ticket.body["orderType"] == "STP"
    assert ticket.body["tif"] == "GTC"
    assert ticket.body["price"] == 92.0


def test_protective_lmt_ticket_is_gtc_and_carries_the_limit_on_price() -> None:
    child = replace_intent(
        _intent(action=ActionType.close, position_id="1"),
        order_type=OrderType.LMT,
        take_profit=108.0,
    )
    child = replace_intent(child, protective=True, position_side=ActionType.long)
    ticket = build_ticket(
        child,
        TicketSpec(
            conid=1,
            side=OrderSide.SELL,
            order_ref=order_ref(intent_key(SCOPE, child)),
        ),
    )
    assert ticket.body["orderType"] == "LMT"
    assert ticket.body["tif"] == "GTC"
    assert ticket.body["price"] == 108.0


def test_protective_stp_price_is_quantized_to_the_tick() -> None:
    # ATR arithmetic yields sub-tick prices; the wire price must be a multiple
    # of the 0.01 minimum price variation or IBKR rejects the child UNPROTECTED.
    child = replace_intent(
        _intent(action=ActionType.close, position_id="1"),
        order_type=OrderType.STP,
        stop_loss=146.91058482,
    )
    child = replace_intent(child, protective=True, position_side=ActionType.long)
    ticket = build_ticket(
        child,
        TicketSpec(
            conid=1,
            side=OrderSide.SELL,
            order_ref=order_ref(intent_key(SCOPE, child)),
        ),
    )

    assert ticket.body["price"] == 146.91


def test_protective_level_rounding_to_non_positive_is_refused() -> None:
    child = replace_intent(
        _intent(action=ActionType.close, position_id="1"),
        order_type=OrderType.STP,
        stop_loss=0.004,
    )
    child = replace_intent(child, protective=True, position_side=ActionType.long)
    with pytest.raises(OrderMappingError, match="non-positive"):
        build_ticket(
            child,
            TicketSpec(
                conid=1,
                side=OrderSide.SELL,
                order_ref=order_ref(intent_key(SCOPE, child)),
            ),
        )


def test_protective_stp_requires_a_finite_positive_stop_level() -> None:
    child = replace_intent(
        _intent(action=ActionType.close, position_id="1"), order_type=OrderType.STP
    )
    child = replace_intent(child, protective=True, position_side=ActionType.long)
    with pytest.raises(OrderMappingError, match="stop_loss"):
        validate_order(child)


def test_protective_order_requires_a_proven_lot_side() -> None:
    child = replace_intent(
        _intent(action=ActionType.close, position_id="1"),
        order_type=OrderType.STP,
        stop_loss=92.0,
    )
    child = replace_intent(child, protective=True)
    with pytest.raises(OrderMappingError, match="lot side"):
        validate_order(child)


# --- placement order + working-order matching -------------------------------


def test_placement_order_puts_closes_first_deterministically() -> None:
    opens = (_intent("AAPL"), _intent("MSFT"))
    closes = (
        _intent("MSFT", ActionType.close, position_id="2"),
        _intent("AAPL", ActionType.close, position_id="1"),
    )
    assert [i.symbol for i in placement_order(closes + opens)] == [
        "MSFT",
        "AAPL",
        "AAPL",
        "MSFT",
    ]
    assert placement_order(closes + opens) == placement_order(closes + opens)


def test_parse_working_order_reads_the_captured_order_ref_and_order_id() -> None:
    # Measured live: the gateway echoes the client order id in ``order_ref`` (NOT
    # ``cOID``). Driven by the captured row so a mock cannot invent the field.
    parsed = parse_working_order(_captured_working_orders()[0])
    assert parsed is not None
    assert parsed.order_ref == "probe-9b9e2e"
    assert parsed.order_id == "453346548"  # canonicalised str(int(...))
    assert parsed.symbol == "AAPL"
    assert parsed.conid == 265598
    assert parsed.status == "PreSubmitted"


def test_captured_ours_row_is_matched_and_foreign_rows_are_never_adopted() -> None:
    key = intent_key(SCOPE, _intent("AAPL"))
    prefix = ref_prefix(key)
    rows = _captured_working_orders()
    ours = dict(rows[0])
    ours["order_ref"] = order_ref(key)
    parsed: list[WorkingOrder] = []
    for row in (ours, *rows[1:]):
        row_parsed = parse_working_order(row)
        if row_parsed is not None:
            parsed.append(row_parsed)
    assert [p.order_ref for p in parsed] == [order_ref(key)]  # foreign rows dropped
    match = match_working(parsed, prefix)
    assert match is not None and match.order_ref == order_ref(key)


# --- reply classification ---------------------------------------------------


def test_classify_reply_advanced_reject_aborts_with_its_text() -> None:
    outcome = classify_reply(
        {
            "orderId": 123456789,
            "text": "price band exceeded",
            "options": ["Use on this order", "Do not use"],
            "prompt": True,
            "type": "M",
        }
    )
    assert outcome.kind == "abort"
    assert outcome.message == "price band exceeded"


# --- status -> fill / terminal ---------------------------------------------


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("Inactive", OrderState.REJECTED),
    ],
)
def test_order_state_table(status: str, expected: OrderState) -> None:
    assert order_state({"order_status": status}) is expected


def test_status_to_fill_reads_cum_fill_and_average_price() -> None:
    fill = status_to_fill(
        {"order_status": "Filled", "cum_fill": "3", "average_price": "99.5"},
        FillOrigin(order_ref="ref-1", symbol="AAPL", side=OrderSide.BUY),
    )
    assert fill is not None
    assert (fill.qty, fill.price, fill.order_ref, fill.symbol) == (
        3.0,
        99.5,
        "ref-1",
        "AAPL",
    )


def test_status_to_fill_none_when_nothing_filled() -> None:
    assert (
        status_to_fill(
            {"order_status": "Submitted", "cum_fill": "0"},
            FillOrigin(order_ref="ref-1", symbol="AAPL", side=OrderSide.BUY),
        )
        is None
    )


def test_is_fully_filled_requires_a_full_terminal_fill() -> None:
    full = {"order_status": "Filled", "cum_fill": "10", "total_size": "10"}
    assert is_fully_filled(full, 10.0)
    # Terminal but short of the requested size is NOT a success.
    assert not is_fully_filled(
        {"order_status": "Filled", "cum_fill": "4", "total_size": "10"}, 4.0
    )
    assert not is_fully_filled({"order_status": "Cancelled"}, 0.0)
    # A body with no total_size cannot contradict a terminal Filled.
    assert is_fully_filled({"order_status": "Filled", "cum_fill": "10"}, 10.0)


def test_is_fully_filled_when_filled_reaches_total_before_the_status_flips() -> None:
    # cum_fill == total_size while the order still reads Submitted: a fill cannot
    # exceed the size, so it is a complete fill regardless of the status string
    # (finding M7b).
    assert is_fully_filled(
        {"order_status": "Submitted", "cum_fill": "10", "total_size": "10"}, 10.0
    )
    # A non-terminal body short of total_size is NOT yet a full fill.
    assert not is_fully_filled(
        {"order_status": "Submitted", "cum_fill": "4", "total_size": "10"}, 4.0
    )


def test_is_fully_filled_false_when_a_terminal_filled_has_no_readable_fill() -> None:
    # A terminal Filled with no readable cum_fill cannot be proven complete; the
    # caller reports it UNKNOWN rather than as a full fill (finding M7a).
    assert not is_fully_filled({"order_status": "Filled", "total_size": "10"}, 0.0)


# --- cohort cash scaling (backtest parity) ----------------------------------


def _open(symbol: str, qty: float, bound: float) -> OrderIntent:
    return OrderIntent(
        symbol=symbol,
        action=ActionType.long,
        qty=qty,
        ref_price=100.0,
        reason="open",
        cash_bound=bound,
    )


def test_lone_open_is_never_scaled() -> None:
    plan = scale_open_cohort((_open("AAPL", 100.0, 5000.0),), _FLAT_PARAMS)
    assert plan.scale is None and not plan.dropped
    assert plan.intents[0].qty == 100.0


def test_multi_open_cohort_scales_to_the_shared_bound() -> None:
    plan = scale_open_cohort(
        (_open("AAPL", 100.0, 15000.0), _open("MSFT", 100.0, 15000.0)),
        _FLAT_PARAMS,
    )
    assert plan.scale is not None
    assert plan.scale.scale == pytest.approx(0.75)
    assert sorted(i.qty for i in plan.intents) == [75.0, 75.0]
    assert plan.scale.members == ("AAPL", "MSFT")


def test_cohort_that_already_fits_is_not_scaled() -> None:
    plan = scale_open_cohort(
        (_open("AAPL", 10.0, 15000.0), _open("MSFT", 10.0, 15000.0)),
        _FLAT_PARAMS,
    )
    assert plan.scale is None and not plan.dropped


def test_scaled_open_that_floors_to_zero_is_dropped() -> None:
    plan = scale_open_cohort(
        (_open("AAPL", 100.0, 5000.0), _open("MSFT", 0.0001, 5000.0)),
        _FLAT_PARAMS,
    )
    assert plan.scale is not None
    assert [d.intent.symbol for d in plan.dropped] == ["MSFT"]
    (aapl,) = [i for i in plan.intents if i.symbol == "AAPL"]
    expected = math.floor(100.0 * plan.scale.scale * 1e4) / 1e4
    assert aapl.qty == expected
    assert aapl.qty != 49.0  # 4-dp floor, not whole shares


def _probe_fills(symbols: tuple[str, ...], cash: float, params: ExecutionParams):
    """The backtest's fills, priced exactly as the live probe derives them."""
    return tuple(
        execute_signal(
            intent_to_signal(_open(sym, 100.0, cash), CYCLE_TS, None),
            ref_candle(100.0, sym, CYCLE_TS),
            params,
        )
        for sym in symbols
    )


def _bound_portfolio(cash: float) -> PortfolioState:
    """A flat book holding exactly the cohort's shared cash bound."""
    return PortfolioState(
        cash=cash,
        positions={},
        trades=(),
        equity_curve=(),
        initial_capital=cash,
    )


def test_live_scale_matches_the_backtest_rule() -> None:
    """Parity: the live edge and ``_scale_opens`` take ONE scale decision.

    Same cohort, same cash bound, same priced fills — the live factor, the
    requested notional and the budget must equal the backtest's, so a live
    over-cash cohort can never be scaled more (or less) than the same cohort in
    a backtest.
    """
    symbols = ("AAPL", "MSFT")
    bound = 15000.0
    fills = _probe_fills(symbols, bound, _FLAT_PARAMS)
    _, record = _scale_opens(
        _bound_portfolio(bound), fills, _FLAT_PARAMS.commission_model
    )
    plan = scale_open_cohort(
        tuple(_open(s, 100.0, bound) for s in symbols), _FLAT_PARAMS
    )
    assert record is not None and plan.scale is not None
    assert plan.scale.scale == pytest.approx(record.scale)
    assert plan.scale.requested == pytest.approx(record.requested)
    assert plan.scale.budget == pytest.approx(record.budget)


def test_under_funded_cohort_is_unscaled_on_both_paths() -> None:
    """A budget at/below the commission reserve scales NOTHING on either side.

    The backtest leaves the cohort at plan size (each open then refuses on
    genuine cash exhaustion); the live edge must match, not rescale every qty
    to zero and drop the cohort as ``unfunded`` — an unsafe classification for
    what is really a re-mintable rejection.
    """
    params = ExecutionParams(
        spread_bps=0.0, slippage_bps=0.0, commission_model=FixedCommission(1.0)
    )
    intents = (_open("AAPL", 100.0, 1.0), _open("MSFT", 100.0, 1.0))
    fills = _probe_fills(("AAPL", "MSFT"), 1.0, params)
    scaled, record = _scale_opens(_bound_portfolio(1.0), fills, params.commission_model)
    plan = scale_open_cohort(intents, params)
    assert record is None and scaled == fills
    assert plan.scale is None and plan.dropped == ()
    assert plan.intents == intents


def _working(order_ref: str, order_id: str, filled_qty: float = 0.0) -> WorkingOrder:
    return WorkingOrder(
        order_ref=order_ref,
        order_id=order_id,
        conid=265598,
        symbol="AAPL",
        side="BUY",
        status="Submitted",
        filled_qty=filled_qty,
    )


def test_match_working_prefers_the_exact_ref_else_the_first_match() -> None:
    """``prefer`` (the exact current-bar ref) wins over another bar sharing the prefix.

    The key-level prefix matches a legacy one-token ref AND a bar-scoped ref from
    any decision bar, so ``prefer`` is what lets the caller pick the exact
    current-bar ref; without it the first match is returned deterministically.
    """
    key = intent_key(SCOPE, replace_intent(_intent(), decision_ts=CYCLE_TS))
    prefix = ref_prefix(key)
    legacy = _working(prefix, order_id="0")  # a legacy one-token ref
    exact = _working(order_ref(key), order_id="1")
    by_prefer = match_working((legacy, exact), prefix, prefer=order_ref(key))
    assert by_prefer is not None and by_prefer.order_id == "1"
    plain = match_working((legacy, exact), prefix)
    assert plain is not None and plain.order_id == "0"  # first entry wins


def test_ref_is_tag_accepts_one_or_two_tail_tokens_only() -> None:
    """R: the ONE ``ours`` predicate accepts the legacy one-token and the new
    bar-scoped two-token ref, never a foreign tag and never a 3+ token tail.

    Mutation: a ``startswith(f"{tag}-")`` prefix test claims ``tag-abc-def-ghi``
    (a 3+ token tail); a ``rpartition`` test rejects the two-token bar-scoped
    shape, hiding a legacy order from the guard.
    """
    assert ref_is_tag("tag-abc", "tag") is True  # legacy one-token
    assert ref_is_tag("tag-abc-def", "tag") is True  # bar-scoped two-token
    assert ref_is_tag("tag-abc-def-ghi", "tag") is False  # 3+ token tail
    assert ref_is_tag("tag", "tag") is False
    assert ref_is_tag("tag-abc", "tag-x") is False
    assert ref_is_tag("tag-abc-", "tag") is False


def test_ref_is_ours_attributes_both_live_shapes_and_no_foreign_tag() -> None:
    """Ownership: legacy one-token AND bar-scoped refs of this scope, never another."""
    key = intent_key(SCOPE, replace_intent(_intent("AAPL"), decision_ts=CYCLE_TS))
    ref = order_ref(key)
    assert ref_is_ours(SCOPE, ref)
    # A legacy one-token ref (pre-bar-scope) is still ours — never invisible.
    legacy = f"{scope_tag(SCOPE)}-{key.token()}"
    assert ref_is_ours(SCOPE, legacy)
    assert ref_key_token(legacy, scope_tag(SCOPE)) == key.token()
    assert ref_key_token(ref, scope_tag(SCOPE)) == key.token()
    # A different key (same scope) has a different key token.
    other = intent_key(SCOPE, replace_intent(_intent("MSFT"), decision_ts=CYCLE_TS))
    assert ref_key_token(ref, scope_tag(SCOPE)) != ref_key_token(
        order_ref(other), scope_tag(SCOPE)
    )
    # A foreign scope's ref is not ours even with the same token shape.
    foreign = order_ref(
        intent_key("other_scope", replace_intent(_intent("AAPL"), decision_ts=CYCLE_TS))
    )
    assert not ref_is_ours(SCOPE, foreign)
    assert ref_key_token(foreign, scope_tag(SCOPE)) is None
