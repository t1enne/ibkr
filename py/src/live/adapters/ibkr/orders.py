"""Pure ``OrderIntent`` ⇄ IBKR tickets (plan phase 3, MKT first).

Three pure mappings live here, all table-tested and free of I/O:

- ``build_ticket`` — an ``OrderIntent`` plus the conid we resolved for it becomes
  the ``singleOrderSubmissionRequest`` body IBKR wants (``conid``, ``side``,
  ``quantity``, ``orderType``, ``tif``, ``cOID``). The ``cOID`` is now supplied
  by the CALLER (``src.live.identity.order_ref``) — the intent's bar-free token
  plus an attempt counter — so this function mints no identity of its own and
  the same key always maps to the same prefix regardless of the decision bar.
- ``placement_order`` — the deterministic placement order (closes first, then
  opens in the order reconcile emitted). It no longer affects any ref: identity
  is keyed on the intent, never the batch position.
- ``scale_open_cohort`` — the backtest's ONE shared cash scale applied to a live
  over-cash OPEN cohort (whole-share floor). It reserves the cohort's estimated
  commission and requests at the friction-adjusted (executed) price, and takes
  its scale decision from the SAME ``src.bt.portfolio.pure.cohort_cash_scale``
  the backtest's ``_scale_opens`` calls, so the live scale can never exceed the
  backtest's nor classify an over-cash cohort differently.
- ``classify_reply`` — the reply-confirmation vocabulary: an order ticket's
  response is either a success carrying an ``order_id``, a reply message that must
  be *confirmed* through ``POST /iserver/reply/{replyId}``, or a refusal to abort
  on. Only an ordinary confirm-this-order reply is auto-confirmable; everything
  else (a reject prompt, a price-band prompt, an ``error``, an unknown shape)
  aborts with the broker's verbatim text.
- ``status_to_fill`` / ``order_state`` / ``is_terminal`` — ``orderStatus`` →
  the shared ``Fill`` and the terminal classifier.

**Kind-driven tickets (spec §Step 3).** An entry is ``MKT``/``DAY`` and never
carries a level — the levels rest as protective children after the entry is
confirmed filled, so an entry carrying SL/TP is ADMITTED (its level is grown
into children by ``src.live.protect``, never placed on the entry ticket). An
``LMT`` ENTRY is still refused (carry-over unbuilt); a protective ``STP``/
``LMT`` child is admitted with its level on ``price`` and ``tif`` ``GTC``.
A refused/unprotected level is reported ``UNPROTECTED`` (unsafe), never a
silent naked entry.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import ROUND_HALF_UP, Decimal
from typing import Literal, cast

import pandas as pd

from src.bt.exchange import execute_signal
from src.bt.portfolio.pure import (
    ScaleRecord,
    cohort_cash_scale,
    estimate_open_commission,
)
from src.bt.state import ActionType, ExecutionParams, FillEvent
from src.exec.types import Fill, OrderSide, OrderState, OrderType
from src.live.adapters.ibkr.mapping import canonical_order_id, num, opt_str
from src.live.identity import WorkingOrder
from src.live.pure import intent_to_signal, ref_candle
from src.live.types import OrderIntent

#: Deterministic timestamp for the synthetic cohort-sizing probes. Only the
#: friction/commission figures depend on it (price, not time), so a constant
#: keeps ``scale_open_cohort`` pure and its scale reproducible.
_PROBE_TS = cast("pd.Timestamp", pd.Timestamp(0))

#: Minimum price variation floor for protective levels. US equities quote in
#: 0.01 increments; no instrument-specific tick lookup exists in the adapter, so
#: every protective STP/LMT price is quantized to this floor before submit.
_TICK_SIZE = Decimal("0.01")

#: IBKR's ``orderStatus.order_status`` values. ``Filled``/``Cancelled``/
#: ``Inactive`` end an order's life; everything else (including an unknown string
#: the spec does not list, and ``WarnState``) keeps the poll alive so a status we
#: do not recognise can never be mistaken for a fill.
_FILLED = "Filled"
_TERMINAL_STATUSES = frozenset({_FILLED, "Cancelled", "Inactive"})

#: ``order_status`` -> the shared ``OrderState``. Absent keys are ``PENDING``.
_STATUS_TO_STATE: Mapping[str, OrderState] = {
    _FILLED: OrderState.FILLED,
    "Cancelled": OrderState.CANCELLED,
    "Inactive": OrderState.REJECTED,
}


class OrderMappingError(ValueError):
    """An intent cannot be turned into a submittable ticket (or a reply is unusable)."""


class UnsupportedOrderType(OrderMappingError):
    """An entry order of a non-MKT type reached the live adapter.

    The spec's table (SPEC_LIVE_STOPS §Step 3) refuses an LMT ENTRY (carry-over
    unbuilt) while ADMITTING a protective ``LMT`` child — the branch is
    ``protective`` first, so this class is only raised for entries.
    """


class UnknownCloseLot(OrderMappingError):
    """A close whose lot is not in the seeded book — a side we cannot prove."""


@dataclass(frozen=True)
class Ticket:
    """A submission-ready order: the ``cOID`` it carries, its side, and its body."""

    order_ref: str
    side: OrderSide
    #: The resolved conid the order targets — the book's lot handle, carried so a
    #: filled ``OrderResult`` can report the lot the fill will land on.
    conid: int
    body: dict[str, object]
    #: True when the intent's fractional quantity was rounded to whole shares.
    rounded: bool = False


@dataclass(frozen=True)
class TicketSpec:
    """Everything a ticket needs beyond the intent: the resolved target and cOID.

    ``conid`` is the resolved contract, ``side`` the intent's resolved wire side
    (a close's lot side comes from the replayed book), ``order_ref`` the cOID the
    caller minted, and ``exchange`` the venue the conid was resolved on (``None``
    = the US path, where the field is omitted).
    """

    conid: int
    side: OrderSide
    order_ref: str
    exchange: str | None = None


@dataclass(frozen=True)
class FillOrigin:
    """What an ``orderStatus`` body does not echo: the cOID, symbol and side."""

    order_ref: str
    symbol: str
    side: OrderSide


@dataclass(frozen=True)
class ReplyOutcome:
    """What a submission/reply response asks of us next."""

    kind: Literal["success", "confirm", "abort"]
    order_id: str = ""
    reply_id: str = ""
    message: str = ""


def order_side(
    intent: OrderIntent, position_side: ActionType | None = None
) -> OrderSide:
    """``BUY``/``SELL`` for *intent*; a close needs the targeted lot's side.

    An open's side is the intent's own action (``long`` buys, ``short`` sells). A
    close is the opposite trade of the lot it targets, and an ``OrderIntent``
    carries only the lot id — so the caller resolves the lot's side from the
    (replayed) book and passes it in. A close whose side cannot be proved raises
    ``UnknownCloseLot``: never guess a direction for a real order.
    """
    if intent.action is ActionType.long:
        return OrderSide.BUY
    if intent.action is ActionType.short:
        return OrderSide.SELL
    if position_side is ActionType.long:
        return OrderSide.SELL
    if position_side is ActionType.short:
        return OrderSide.BUY
    raise UnknownCloseLot(
        f"close {intent.symbol} lot {intent.position_id!r}: lot not found in the "
        f"seeded book, so its side (and thus the order's BUY/SELL) is unknown"
    )


def round_to_tick(price: float, tick: Decimal = _TICK_SIZE) -> float:
    """Quantize *price* to the instrument tick floor (US equities: 0.01).

    Pure. Rounds half-up to the nearest tick so the wire price is an exact
    multiple of the minimum price variation (IBKR rejects any other price).
    Refuses a non-finite price and a rounded level that is not strictly > 0.
    """
    if not math.isfinite(price):
        raise OrderMappingError(f"price {price!r} must be finite to round to a tick")
    quantized = (Decimal(str(price)) / tick).to_integral_value(
        rounding=ROUND_HALF_UP
    ) * tick
    if quantized <= 0:
        raise OrderMappingError(
            f"price {price!r} rounds to {quantized} on a {tick} tick; refusing a "
            f"non-positive order price"
        )
    return float(quantized)


def whole_quantity(intent: OrderIntent) -> int:
    """The whole-share quantity the ticket will actually carry.

    A REDUCING order (``close``) FLOORS so it can never overshoot the position
    it reduces; an opening order rounds to nearest. The ONE definition of the
    rounding rule: ``build_ticket`` and the edge's cash guard both call it, so
    the guard bounds the quantity that is really sent (never the pre-round one).
    """
    whole = (
        math.floor(intent.qty)
        if intent.action is ActionType.close
        else round(intent.qty)
    )
    if whole <= 0:
        raise OrderMappingError(
            f"{intent.symbol}: quantity {intent.qty!r} rounds to {whole} shares; "
            f"refusing to place a non-positive whole-share order"
        )
    return whole


def validate_order(intent: OrderIntent) -> None:
    """Raise when *intent* cannot become a ticket (kind-driven, spec §Step 3).

    Split from ``build_ticket`` so a caller can refuse an unsupported intent
    BEFORE any network round trip (the pre-flight working-orders read), and so
    the edge's cash guard bounds a quantity that has already been proven
    positive-whole. Raising ``OrderMappingError`` keeps the refusal a value at
    the edge.

    The kind table (plan D4, spec §Step 3):

    - entry, ``MKT``: allowed (unchanged);
    - entry, ``LMT``: refused ``UnsupportedOrderType`` (carry-over unbuilt);
    - entry carrying a level: allowed — the entry ticket NEVER carries a level;
      the levels rest as protective children after the entry is confirmed filled;
    - protective, ``STP``: requires ``stop_loss`` finite > 0 and a proven lot
      side (the side of the lot being protected);
    - protective, ``LMT``: requires ``take_profit`` finite > 0 and a proven lot
      side.

    ``tif`` is a builder property (a protective body is always ``GTC``, an entry
    always ``DAY``), not an intent field: the intent cannot carry a wrong tif
    into the ticket.
    """
    if intent.protective:
        _validate_protective(intent)
    elif intent.order_type is not OrderType.MKT:
        raise UnsupportedOrderType(
            f"{intent.order_type.value} entry for {intent.symbol} is not supported "
            f"live yet: LMT carry-over lands in phase 4 (MKT only in phase 3)"
        )
    whole_quantity(intent)


def _validate_protective(intent: OrderIntent) -> None:
    """The protective-leg rules: a reduce child needs its level and its LOT side.

    The child is minted only after its entry is confirmed filled, so the
    direction must be PROVEN (``position_side`` set by the child builder, and
    meaning the LOT's side — the one meaning the field carries anywhere). A
    protective body with no proven lot side is refused — never guessed.
    """
    if intent.action is not ActionType.close:
        raise OrderMappingError(
            f"{intent.symbol}: protective order must be a reduce (close) child, "
            f"got action {intent.action.value!r}"
        )
    if intent.position_side is None:
        raise OrderMappingError(
            f"{intent.symbol}: protective order carries no proven lot side "
            f"(position_side unset)"
        )
    if intent.order_type is OrderType.STP:
        if (
            intent.stop_loss is None
            or not math.isfinite(intent.stop_loss)
            or intent.stop_loss <= 0
        ):
            raise OrderMappingError(
                f"{intent.symbol}: protective STP requires stop_loss finite and > 0, "
                f"got {intent.stop_loss!r}"
            )
    elif intent.order_type is OrderType.LMT:
        if (
            intent.take_profit is None
            or not math.isfinite(intent.take_profit)
            or intent.take_profit <= 0
        ):
            raise OrderMappingError(
                f"{intent.symbol}: protective LMT requires take_profit finite and > 0, "
                f"got {intent.take_profit!r}"
            )
    else:
        raise UnsupportedOrderType(
            f"{intent.order_type.value} protective order for {intent.symbol} is not "
            f"supported live yet"
        )


def build_ticket(intent: OrderIntent, spec: TicketSpec) -> Ticket:
    """Pure: intent + resolved target spec -> the IBKR ticket body.

    ``spec.order_ref`` is the ``cOID`` the CALLER minted (``identity.order_ref``
    or ``protect.protective_ref``). ``spec.exchange`` is the venue the conid was
    resolved ON; the body carries it so a non-US order names its listing instead
    of defaulting to SMART routing (``None`` = the US path, where the field is
    omitted and today's body is unchanged). ``tif`` is kind-driven (the spec's
    ticket table, Step 3): an entry is ``DAY``, a protective child is ``GTC`` (it
    must outlive the session; there is no rollover rule because nothing local
    remembers it). A protective body carries the level on ``price`` — the STP
    trigger field is ``price`` (spec §0), never ``auxPrice``. Quantities are
    whole shares: a fractional ``qty`` is rounded and flagged, never sent as-is
    (``whole_quantity``). The side comes from ``order_side`` (the caller
    resolves a close's lot side from the replayed book before it gets here), so
    this function never guesses a direction.
    """
    validate_order(intent)
    whole = whole_quantity(intent)
    body: dict[str, object] = {
        "conid": spec.conid,
        "side": spec.side.value,
        "quantity": float(whole),
        "orderType": intent.order_type.value,
        "tif": "GTC" if intent.protective else "DAY",
        "cOID": spec.order_ref,
    }
    if intent.protective:
        level = (
            intent.stop_loss
            if intent.order_type is OrderType.STP
            else intent.take_profit
        )
        assert level is not None
        body["price"] = round_to_tick(level)
    if spec.exchange:
        # A BVME/IBIS listing must never be routed as a naked SMART order: the
        # venue is part of the instruction, not a default the broker guesses.
        body["exchange"] = spec.exchange
    return Ticket(
        order_ref=spec.order_ref,
        side=spec.side,
        conid=spec.conid,
        rounded=abs(intent.qty - whole) > 1e-9,
        body=body,
    )


def placement_order(intents: Sequence[OrderIntent]) -> tuple[OrderIntent, ...]:
    """Deterministic placement order: closes first, then opens in input order.

    A close frees the lot/cash an open needs, so it is placed first. The order
    no longer affects any ref (identity is keyed on the intent), only the wire
    sequence.
    """
    ranked = sorted(
        enumerate(intents),
        key=lambda pair: (0 if pair[1].action is ActionType.close else 1, pair[0]),
    )
    return tuple(intent for _, intent in ranked)


def parse_working_order(entry: object) -> WorkingOrder | None:
    """Parse one open-orders entry into a ``WorkingOrder`` (``None`` if not ours).

    The gateway echoes our client order id in ``order_ref`` (measured live; a
    foreign order placed through another client or the UI carries NO ``order_ref``
    key at all). So a row without an ``order_ref`` can never be ours and is
    dropped explicitly — a scope prefix can never match a row we did not place by
    construction. Every other field is best-effort: only the ref and the order id
    drive adoption, the rest is diagnostic.

    ``order_type``/``level`` are read for the PROTECTIVE path (spec §0): the
    wire's ``orderType`` is the SL-vs-TP discriminator and the resting
    trigger/limit is ``stop_price`` (an STP) or ``price`` (an LMT) — the broker
    is the single source of truth for levels. Both fields are carried, never
    guessed; an unreadable level reads ``None``. ``order_status_description``
    (when the row carries it, e.g. ``Order Not Submitted`` for an ``Inactive``
    order) rides along as ``description`` so a dead row reports its real reason.
    """
    if not isinstance(entry, Mapping):
        return None
    body = cast("Mapping[str, object]", entry)
    order_ref = opt_str(body.get("order_ref")).strip()
    if not order_ref:
        return None
    order_type = opt_str(body.get("orderType") or body.get("origOrderType"))
    level = num(body.get("stop_price")) or num(body.get("price"))
    return WorkingOrder(
        order_ref=order_ref,
        order_id=canonical_order_id(body.get("orderId")),
        conid=int(num(body.get("conid"))),
        symbol=opt_str(body.get("ticker") or body.get("symbol")),
        side=opt_str(body.get("side")),
        status=opt_str(body.get("order_status") or body.get("status")),
        filled_qty=num(
            body.get("filledQuantity")
            or body.get("filled_quantity")
            or body.get("cum_fill")
        ),
        order_type=order_type,
        level=level if level > 0 else None,
        description=opt_str(body.get("order_status_description")),
    )


def match_working(
    orders: Sequence[WorkingOrder], prefix: str, *, prefer: str | None = None
) -> WorkingOrder | None:
    """The one working order whose ref starts with *prefix*, chosen deterministically.

    *prefix* is ``scope_tag-token-``: an exact scope+key prefix, never a
    symbol/side match, so a shared account's foreign orders are never adopted.
    With the ref now pure (no attempt tail), a key names at most one working
    order, so the prefix match is unique in a steady state. ``prefer`` (the ref
    the caller is about to send or already holds) still wins when it is working,
    so a re-send adopts the exact order it minted rather than an arbitrary match;
    otherwise the first match is deterministic.
    """
    matches = [o for o in orders if o.order_ref.startswith(prefix)]
    if not matches:
        return None
    if prefer is not None:
        for order in matches:
            if order.order_ref == prefer:
                return order
    return matches[0]


def match_terminal_unfilled(
    orders: Sequence[WorkingOrder], prefix: str, *, prefer: str | None = None
) -> WorkingOrder | None:
    """The session's TERMINAL, UNFILLED row for *prefix*, or ``None``.

    ``/iserver/account/orders`` lists the session's dead orders too (Inactive,
    Cancelled), and the gateway REFUSES a duplicate cOID while still minting a
    NEW dead row for it (measured) — so a re-POST of a ref this read already
    holds as terminal-unfilled only grows that pile. The caller consults this
    when no WORKING row matched and uses it to NOT POST.

    A FILLED (or partially filled) terminal row is NOT this guard's business:
    its fill belongs to the fold, so ANY filled row of the prefix returns
    ``None`` and leaves the caller on the fill path — a fill is never reported
    as a rejection.
    """
    terminals = [
        o
        for o in orders
        if o.order_ref.startswith(prefix) and is_terminal_status(o.status)
    ]
    if any(o.status == _FILLED or o.filled_qty > 0 for o in terminals):
        return None
    if not terminals:
        return None
    if prefer is not None:
        for order in terminals:
            if order.order_ref == prefer:
                return order
    return terminals[0]


# -- cohort cash scaling (backtest parity) -----------------------------------

#: The 4 dp floor ``src.bt.portfolio.pure._scale_opens`` applies to a scaled qty.
#: Matched here so live and backtest agree BEFORE the live-only whole-share step.
_QTY_DP = 1e4


@dataclass(frozen=True)
class OpenDrop:
    """A scaled OPEN the edge drops instead of sending a 0-share order."""

    intent: OrderIntent
    reason: str


@dataclass(frozen=True)
class CohortPlan:
    """The edge's cohort decision: the (possibly rescaled) intents, the scale
    report for the log, and the opens a scale-to-zero dropped."""

    intents: tuple[OrderIntent, ...]
    scale: ScaleRecord | None
    dropped: tuple[OpenDrop, ...]


def scale_open_cohort(
    intents: tuple[OrderIntent, ...], params: ExecutionParams
) -> CohortPlan:
    """Mimic the backtest's ONE shared cash scale on a live OPEN cohort.

    A lone open is full-size-or-reject and is NEVER scaled (the edge's per-intent
    ``_open_cash_guard`` refuses it) — the legacy path, bit-identical to before.
    Two or more opens were all sized against the ONE ``view.cash`` reconcile
    carried to the edge as their shared ``cash_bound``; if their combined
    cost exceeds that budget they compete for it and every qty is scaled by
    ``min(1, budget / requested)``, mirroring ``src.bt.portfolio.pure._scale_opens``
    exactly: ``requested`` is the friction-adjusted (executed-price) notional and
    ``budget`` is the shared cash MINUS the cohort's estimated commission under
    the config's model. Subtracting the reserve is what keeps the live scale from
    exceeding the backtest's and stops the cohort deploying cash the commission
    still needs. A budget at or below the reserve returns NO scale (the shared
    ``cohort_cash_scale`` decision), so the opens stay at plan size and the
    per-intent cash guard refuses them individually as ``rejected`` — a
    re-mintable outcome, never a silently scale-to-zero drop. Two live-only
    consequences of orders being whole shares: a scaled qty is FLOORED to whole
    shares (round-to-nearest could resize it back UP past the budget), and one
    that floors to 0 shares is DROPPED rather than sent as a 0-share order. An
    unprovable budget (opens disagreeing on their bound) fails closed — every
    open is dropped, none sent.
    """
    opens = tuple(i for i in intents if i.action in (ActionType.long, ActionType.short))
    if len(opens) <= 1:
        return CohortPlan(intents=intents, scale=None, dropped=())
    cash = _shared_cash_bound(opens)
    if cash is None:
        return _refuse_opens(
            intents,
            opens,
            "cohort opens disagree on their cash bound; cannot prove a shared budget",
        )
    commission, requested = _cohort_cost(opens, params)
    budget = cash - commission
    # The SHARED decision (backtest parity, never re-derived here): an
    # under-funded budget yields no scale, so the opens stay at plan size for
    # the per-intent cash guard to refuse individually.
    scale = cohort_cash_scale(requested, budget)
    if scale is None:
        return CohortPlan(intents=intents, scale=None, dropped=())
    scaled, dropped, members = _apply_scale(opens, scale)
    if not members:
        return CohortPlan(intents=intents, scale=None, dropped=())
    dropped_ids = {id(d.intent) for d in dropped}
    new_intents = tuple(scaled.get(i, i) for i in intents if id(i) not in dropped_ids)
    return CohortPlan(
        intents=new_intents,
        scale=ScaleRecord(
            scale=scale, requested=requested, budget=budget, members=members
        ),
        dropped=tuple(dropped),
    )


def _cohort_cost(
    opens: tuple[OrderIntent, ...], params: ExecutionParams
) -> tuple[float, float]:
    """The cohort's estimated commission and its friction-adjusted requested notional.

    Priced through the SAME ``execute_signal`` the broker fills with, so the
    figures match ``_scale_opens``' (executed price, model commission) exactly
    rather than approximating them from the reference price.
    """
    fills: tuple[FillEvent, ...] = tuple(
        execute_signal(
            intent_to_signal(intent, _PROBE_TS, None),
            ref_candle(intent.ref_price, intent.symbol, _PROBE_TS),
            params,
        )
        for intent in opens
    )
    commission = estimate_open_commission(fills, params.commission_model)
    requested = sum(max(f.signal.qty, 0.0) * f.executed_price for f in fills)
    return commission, requested


def _shared_cash_bound(opens: tuple[OrderIntent, ...]) -> float | None:
    """The one post-close cash the opens compete for, or ``None`` if unprovable."""
    bounds = {i.cash_bound for i in opens}
    if len(bounds) != 1:
        return None
    (bound,) = bounds
    if bound is None or not math.isfinite(bound):
        return None
    return bound


def _refuse_opens(
    intents: tuple[OrderIntent, ...], opens: tuple[OrderIntent, ...], reason: str
) -> CohortPlan:
    """Fail closed: drop every open (keep non-opens) when the budget is unprovable."""
    dropped_ids = {id(i) for i in opens}
    kept = tuple(i for i in intents if id(i) not in dropped_ids)
    return CohortPlan(
        intents=kept,
        scale=None,
        dropped=tuple(OpenDrop(i, f"refused open {i.symbol}: {reason}") for i in opens),
    )


def _apply_scale(
    opens: tuple[OrderIntent, ...], scale: float
) -> tuple[dict[OrderIntent, OrderIntent], list[OpenDrop], tuple[str, ...]]:
    """Scaled opens (whole shares), the drops, and the affected symbols."""
    scaled: dict[OrderIntent, OrderIntent] = {}
    dropped: list[OpenDrop] = []
    members: list[str] = []
    for intent in opens:
        reduced = math.floor(intent.qty * scale * _QTY_DP) / _QTY_DP
        whole = math.floor(reduced)
        if whole <= 0:
            dropped.append(
                OpenDrop(
                    intent,
                    f"dropped open {intent.symbol}: scaled qty {reduced:g} floors "
                    f"to 0 shares",
                )
            )
            members.append(intent.symbol)
        elif float(whole) != intent.qty:
            scaled[intent] = replace(intent, qty=float(whole))
            members.append(intent.symbol)
    return scaled, dropped, tuple(members)


# -- reply-confirmation vocabulary -------------------------------------------


def _first(payload: object) -> Mapping[str, object] | None:
    """The response object: IBKR wraps tickets in an array; a bare object is fine."""
    entry = payload[0] if isinstance(payload, list) and payload else payload
    return cast("Mapping[str, object]", entry) if isinstance(entry, Mapping) else None


def _strings(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,) if value else ()
    if isinstance(value, list):
        return tuple(str(v) for v in value if isinstance(v, (str, int, float)))
    return ()


def classify_reply(payload: object) -> ReplyOutcome:
    """Classify a submit/reply response into success / confirm / abort (pure).

    The refusal checks come FIRST because the array element shapes overlap:
    ``advancedOrderReject`` carries ``text``/``options``/``orderId`` and an
    ``error`` body carries ``error``. Only a plain order reply — an ``id``
    (the replyId) plus its ``message``/``messageIds`` — is auto-confirmable.
    """
    body = _first(payload)
    if body is None:
        return ReplyOutcome(kind="abort", message="empty order submission response")
    # The captured confirm reply (spec §0/§6 gateway_stop_submit_confirmed.json)
    # wraps the payload under ``"reply"``; unwrap it once so a wrapped reply
    # reaches ``success`` instead of aborting as unknown (reviewer C1).
    if body.get("order_id") is None and body.get("id") is None:
        nested = body.get("reply")
        if isinstance(nested, Mapping):
            body = cast("Mapping[str, object]", nested)
    error = body.get("error")
    if error is not None:
        return ReplyOutcome(kind="abort", message=opt_str(error))
    text = body.get("text")
    if isinstance(text, str) and text:
        return ReplyOutcome(kind="abort", message=text)
    if body.get("prompt") is True or body.get("orderId") is not None:
        return ReplyOutcome(kind="abort", message=_verbatim(body))
    order_id = body.get("order_id")
    if order_id is not None:
        return ReplyOutcome(kind="success", order_id=canonical_order_id(order_id))
    reply_id = body.get("id")
    if isinstance(reply_id, str) and reply_id:
        messages = _strings(body.get("message")) + _strings(body.get("messageIds"))
        if messages:
            return ReplyOutcome(
                kind="confirm", reply_id=reply_id, message=" | ".join(messages)
            )
        return ReplyOutcome(
            kind="abort",
            message=f"reply {reply_id} carries no message text: {_verbatim(body)}",
        )
    return ReplyOutcome(kind="abort", message=_verbatim(body))


def _verbatim(body: Mapping[str, object]) -> str:
    """The broker's own message, unedited — what a human has to read to debug it."""
    return json.dumps(cast("object", body), default=str, sort_keys=True)


# -- status -> fill / terminal classification --------------------------------


def order_status_of(status: Mapping[str, object]) -> str:
    """The raw ``order_status`` string of an ``orderStatus`` body."""
    return opt_str(status.get("order_status")).strip()


def order_status_description(status: Mapping[str, object]) -> str:
    """The gateway's own text for why a status is what it is (``""`` if absent).

    Measured on ``order/status/{id}`` for a dead order: ``order_status`` reads
    ``Inactive`` while ``order_status_description`` reads ``Order Not Submitted``
    — the reason an operator (and the report) needs instead of a bare status.
    """
    return opt_str(status.get("order_status_description")).strip()


def is_terminal_status(status: str) -> bool:
    """True when a raw status string is one an order never leaves."""
    return status in _TERMINAL_STATUSES


def is_terminal(status: Mapping[str, object]) -> bool:
    """True when the order's status will not change again."""
    return is_terminal_status(order_status_of(status))


def order_state(status: Mapping[str, object]) -> OrderState:
    """The shared ``OrderState`` for an ``orderStatus`` body (unknown -> PENDING)."""
    return _STATUS_TO_STATE.get(order_status_of(status), OrderState.PENDING)


def status_to_fill(status: Mapping[str, object], origin: FillOrigin) -> Fill | None:
    """``orderStatus`` -> the shared ``Fill`` (``cum_fill`` @ ``average_price``).

    ``orderStatus`` does not echo the ``cOID`` or the symbol, so the caller (who
    submitted the order) supplies them in *origin*. ``None`` when nothing has
    filled yet — a zero-quantity ``Fill`` would read as a real trade.
    """
    qty = num(status.get("cum_fill"))
    if qty <= 0:
        return None
    return Fill(
        order_ref=origin.order_ref,
        symbol=origin.symbol,
        side=origin.side,
        qty=qty,
        price=num(status.get("average_price")),
    )


def is_fully_filled(status: Mapping[str, object], filled: float) -> bool:
    """True when the order filled its whole requested size.

    A readable ``total_size`` is authoritative: ``filled >= total`` is a complete
    fill REGARDLESS of the status string, because a status can lag a fill
    (``cum_fill == total_size`` while the order still reads ``Submitted``) and a
    fill can never exceed the requested size. Only when ``total_size`` is absent
    (or zeroed) do we fall back to a terminal ``Filled`` status; a body that
    omits it cannot contradict a terminal ``Filled``.
    """
    total = num(status.get("total_size"))
    if total > 0:
        return filled >= total
    return order_state(status) is OrderState.FILLED


__all__ = [
    "FillOrigin",
    "OrderMappingError",
    "ReplyOutcome",
    "Ticket",
    "TicketSpec",
    "UnknownCloseLot",
    "UnsupportedOrderType",
    "build_ticket",
    "classify_reply",
    "is_fully_filled",
    "is_terminal",
    "is_terminal_status",
    "match_terminal_unfilled",
    "match_working",
    "order_side",
    "order_state",
    "order_status_description",
    "order_status_of",
    "parse_working_order",
    "placement_order",
    "round_to_tick",
    "scale_open_cohort",
    "status_to_fill",
    "validate_order",
    "whole_quantity",
]
