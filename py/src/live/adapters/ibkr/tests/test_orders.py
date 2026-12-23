# Table tests for the pure IBKR order mappings (plan phase 3).

from __future__ import annotations

from dataclasses import replace
from typing import cast

import pandas as pd
import pytest

from src.bt.exchange import execute_signal
from src.bt.portfolio.pure import _scale_opens
from src.bt.state import ActionType, ExecutionParams, PortfolioState
from src.exec.refs import scope_tag
from src.exec.types import FixedCommission, OrderSide, OrderType
from src.live.adapters.ibkr.orders import (
    FillOrigin,
    OrderMappingError,
    Ticket,
    TicketSpec,
    UnknownCloseLot,
    UnsupportedOrderType,
    build_ticket,
    classify_reply,
    is_fully_filled,
    match_working,
    order_side,
    parse_working_order,
    placement_order,
    scale_open_cohort,
    status_to_fill,
    validate_order,
)
from src.live.adapters.ibkr.tests.conftest import CYCLE_TS, SCOPE, fixture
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


def _ticket(intent: OrderIntent, side: OrderSide = OrderSide.BUY) -> Ticket:
    spec = TicketSpec(
        conid=1, side=side, order_ref=order_ref(intent_key(SCOPE, intent))
    )
    return build_ticket(intent, spec)


def _child(**changes: object) -> OrderIntent:
    base = replace(
        _intent(action=ActionType.close, position_id="1"),
        protective=True,
        position_side=ActionType.long,
    )
    return replace(base, **changes)


def _protective_ticket(order_type: OrderType, level: float) -> dict[str, object]:
    field = "stop_loss" if order_type is OrderType.STP else "take_profit"
    return _ticket(_child(order_type=order_type, **{field: level}), OrderSide.SELL).body


def _captured_working_orders() -> list[dict[str, object]]:
    return cast(
        "list[dict[str, object]]",
        fixture("gateway_working_orders.json", "orders"),
    )


# --- side resolution --------------------------------------------------------


def test_close_without_a_lot_side_is_an_error() -> None:
    with pytest.raises(UnknownCloseLot, match="lot not found"):
        order_side(_intent(action=ActionType.close, position_id="99"), None)


# --- ticket body ------------------------------------------------------------


def test_ref_is_keyed_on_the_intent_and_the_decision_bar() -> None:
    early = replace(_intent(), decision_ts=CYCLE_TS)
    same_bar = replace(_intent(), decision_ts=CYCLE_TS + pd.Timedelta(seconds=45))
    later = replace(_intent(), decision_ts=CYCLE_TS + pd.Timedelta(minutes=5))
    assert intent_key(SCOPE, early) == intent_key(SCOPE, same_bar)
    assert order_ref(intent_key(SCOPE, early)) == order_ref(intent_key(SCOPE, same_bar))
    assert order_ref(intent_key(SCOPE, later)) != order_ref(intent_key(SCOPE, early))
    assert order_ref(intent_key(SCOPE, _intent("MSFT"))) != order_ref(
        intent_key(SCOPE, early)
    )
    key = intent_key(SCOPE, early)
    prefix = ref_prefix(key)
    assert prefix == f"{scope_tag(SCOPE)}-{key.token()}"
    assert order_ref(key) == f"{prefix}-{key.bar_token()}"
    assert order_ref(intent_key(SCOPE, later)).startswith(prefix)


def test_build_ticket_sends_fractional_quantity_for_open_and_close() -> None:
    opened = _ticket(replace(_intent(), qty=1.2345))
    assert opened.body["quantity"] == 1.2345
    closed = _ticket(
        replace(_intent(action=ActionType.close, position_id="55"), qty=1.6),
        OrderSide.SELL,
    )
    assert closed.body["quantity"] == 1.6


def test_build_ticket_non_positive_quantity_is_refused() -> None:
    closed = replace(_intent(action=ActionType.close, position_id="55"), qty=0.0)
    with pytest.raises(OrderMappingError, match="non-positive"):
        _ticket(closed, OrderSide.SELL)


def test_build_ticket_rejects_lmt() -> None:
    with pytest.raises(UnsupportedOrderType, match="phase 4"):
        _ticket(replace(_intent(), order_type=OrderType.LMT))


def test_entry_ticket_carrying_a_level_is_admitted_but_never_carries_it() -> None:
    for sl, tp in ((95.0, None), (None, 110.0), (95.0, 110.0)):
        ticket = _ticket(replace(_intent(), stop_loss=sl, take_profit=tp))
        assert (ticket.body["orderType"], ticket.body["tif"]) == ("MKT", "DAY")
        assert "price" not in ticket.body


def test_protective_tickets_are_gtc_and_quantize_the_level_to_the_tick() -> None:
    stp = _protective_ticket(OrderType.STP, 92.0)
    assert (stp["orderType"], stp["tif"], stp["price"]) == ("STP", "GTC", 92.0)
    lmt = _protective_ticket(OrderType.LMT, 108.0)
    assert (lmt["orderType"], lmt["tif"], lmt["price"]) == ("LMT", "GTC", 108.0)
    quantized = _protective_ticket(OrderType.STP, 146.91058482)
    assert quantized["price"] == 146.91


def test_protective_ticket_validation_and_rounding() -> None:
    with pytest.raises(OrderMappingError, match="non-positive"):
        _ticket(_child(order_type=OrderType.STP, stop_loss=0.004), OrderSide.SELL)
    with pytest.raises(OrderMappingError, match="stop_loss"):
        validate_order(_child(order_type=OrderType.STP))
    unproven = replace(
        _child(order_type=OrderType.STP, stop_loss=92.0), position_side=None
    )
    with pytest.raises(OrderMappingError, match="lot side"):
        validate_order(unproven)


# --- placement order + working-order matching -------------------------------


def test_placement_order_puts_closes_first_deterministically() -> None:
    opens = (_intent("AAPL"), _intent("MSFT"))
    closes = (
        _intent("MSFT", ActionType.close, "2"),
        _intent("AAPL", ActionType.close, "1"),
    )
    ordered = placement_order(closes + opens)
    assert [i.symbol for i in ordered] == ["MSFT", "AAPL", "AAPL", "MSFT"]
    assert ordered == placement_order(closes + opens)


def test_parse_working_order_reads_the_captured_order_ref_and_order_id() -> None:
    parsed = parse_working_order(_captured_working_orders()[0])
    assert parsed is not None
    assert parsed.order_ref == "probe-9b9e2e"
    assert parsed.order_id == "453346548"
    assert (parsed.symbol, parsed.conid, parsed.status) == (
        "AAPL",
        265598,
        "PreSubmitted",
    )


def test_captured_ours_row_is_matched_and_foreign_rows_are_never_adopted() -> None:
    key = intent_key(SCOPE, _intent("AAPL"))
    rows = _captured_working_orders()
    ours = dict(rows[0])
    ours["order_ref"] = order_ref(key)
    parsed = [
        p for row in (ours, *rows[1:]) if (p := parse_working_order(row)) is not None
    ]
    assert [p.order_ref for p in parsed] == [order_ref(key)]
    match = match_working(parsed, ref_prefix(key))
    assert match is not None and match.order_ref == order_ref(key)


# --- reply classification ----------------------------------------------------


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
    assert (outcome.kind, outcome.message) == ("abort", "price band exceeded")


# --- status -> fill / terminal ---------------------------------------------


def test_status_to_fill_reads_cum_fill_and_none_when_nothing_filled() -> None:
    origin = FillOrigin(order_ref="ref-1", symbol="AAPL", side=OrderSide.BUY)
    fill = status_to_fill(
        {"order_status": "Filled", "cum_fill": "3", "average_price": "99.5"},
        origin,
    )
    assert fill is not None
    assert (fill.qty, fill.price, fill.order_ref, fill.symbol) == (
        3.0,
        99.5,
        "ref-1",
        "AAPL",
    )
    nothing = status_to_fill({"order_status": "Submitted", "cum_fill": "0"}, origin)
    assert nothing is None


def test_is_fully_filled_contracts() -> None:
    assert is_fully_filled(
        {"order_status": "Filled", "cum_fill": "10", "total_size": "10"}, 10.0
    )
    assert not is_fully_filled(
        {"order_status": "Filled", "cum_fill": "4", "total_size": "10"}, 4.0
    )
    assert not is_fully_filled({"order_status": "Cancelled"}, 0.0)
    assert is_fully_filled({"order_status": "Filled", "cum_fill": "10"}, 10.0)
    assert is_fully_filled(
        {"order_status": "Submitted", "cum_fill": "10", "total_size": "10"}, 10.0
    )
    assert not is_fully_filled(
        {"order_status": "Submitted", "cum_fill": "4", "total_size": "10"}, 4.0
    )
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
    return PortfolioState(
        cash=cash,
        positions={},
        trades=(),
        equity_curve=(),
        initial_capital=cash,
    )


def test_live_scale_matches_the_backtest_rule() -> None:
    """The live edge and ``_scale_opens`` take ONE scale decision."""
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
    """A budget at/below the commission reserve scales NOTHING on either side."""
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


def _working(order_ref: str, order_id: str) -> WorkingOrder:
    return WorkingOrder(
        order_ref=order_ref,
        order_id=order_id,
        conid=265598,
        symbol="AAPL",
        side="BUY",
        status="Submitted",
        filled_qty=0.0,
    )


def test_match_working_prefers_the_exact_ref_else_the_first_match() -> None:
    key = intent_key(SCOPE, replace(_intent(), decision_ts=CYCLE_TS))
    prefix = ref_prefix(key)
    legacy = _working(prefix, "0")
    exact = _working(order_ref(key), "1")
    by_prefer = match_working((legacy, exact), prefix, prefer=order_ref(key))
    assert by_prefer is not None and by_prefer.order_id == "1"
    plain = match_working((legacy, exact), prefix)
    assert plain is not None and plain.order_id == "0"


def test_ref_is_tag_accepts_one_or_two_tail_tokens_only() -> None:
    assert ref_is_tag("tag-abc", "tag")
    assert ref_is_tag("tag-abc-def", "tag")
    assert not ref_is_tag("tag-abc-def-ghi", "tag")
    assert not ref_is_tag("tag", "tag")
    assert not ref_is_tag("tag-abc", "tag-x")
    assert not ref_is_tag("tag-abc-", "tag")


def test_ref_is_ours_attributes_both_live_shapes_and_no_foreign_tag() -> None:
    key = intent_key(SCOPE, replace(_intent("AAPL"), decision_ts=CYCLE_TS))
    ref = order_ref(key)
    legacy = f"{scope_tag(SCOPE)}-{key.token()}"
    assert ref_is_ours(SCOPE, ref) and ref_is_ours(SCOPE, legacy)
    assert ref_key_token(legacy, scope_tag(SCOPE)) == key.token()
    assert ref_key_token(ref, scope_tag(SCOPE)) == key.token()
    other = order_ref(intent_key(SCOPE, replace(_intent("MSFT"), decision_ts=CYCLE_TS)))
    assert ref_key_token(ref, scope_tag(SCOPE)) != ref_key_token(
        other, scope_tag(SCOPE)
    )
    foreign = order_ref(
        intent_key("other_scope", replace(_intent("AAPL"), decision_ts=CYCLE_TS))
    )
    assert not ref_is_ours(SCOPE, foreign)
    assert ref_key_token(foreign, scope_tag(SCOPE)) is None
