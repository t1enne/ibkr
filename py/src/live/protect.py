"""Pure bracket layer — protective SL/TP children, refs, attribution, level diff.

No I/O: every function here is a pure mapping, table-tested against the spec's
wire contract (SPEC_LIVE_STOPS §3). The resting order is the BROKER's; nothing
here persists a level, stamps a column or keeps an intent row.

- :func:`bracket_children` — the OCA pair for an entry (empty without a level;
  the child carries the LOT side as ``position_side``, exactly like every other
  intent, and the edge derives the wire reduce side from it; qty is the confirmed
  fill). The entry ticket never carries a level (spec §Step 3).
- :func:`protective_ref` — distinct per ``(lot, level)``, stable for a re-send
  of the same pair, anchored on the lot's OWN open/fill time and bar-scoped by
  its minute (never the wall clock).
- :func:`resting_legs` — OUR resting protective legs on a conid, ANY count
  (0..n), ours-by-tag (:func:`src.live.identity.ref_is_tag`) + conid + a
  resting status (:func:`is_resting_status`)
  + known kind, all agreeing on the wire side. A lone ``sl`` is protection, so a
  strategy arming only a stop is never read as naked (item 4).
- :func:`resting_bracket` — the PAIR view of the same rule; ``None`` when either
  leg is missing or foreign. Only for flows that genuinely need a full pair.
- :func:`unprotected_targets` — the pure per-cycle backstop (spec §4.2): every
  open lot with NO resting leg of ours is reported, so a bracket rejected or
  cancelled after the entry cycle is never silently naked (item 2).
- :func:`level_bracket_intents` — arm / tighten->REPLACE / ratchet-never-widen /
  flat-drops-silently against the book's advisory levels. The WIRE comparison
  (resting level vs the new one) belongs to the edge (Step 5): this layer
  refuses only a level that would WIDEN the book's advisory one.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, cast

import pandas as pd

from src.bt.state import ActionType, PortfolioView, Position, TradeSignal
from src.exec.types import OrderType
from src.live.identity import OrderOutcome, WorkingOrder, bar_token, ref_is_tag
from src.live.pure import OrderResult
from src.live.types import FLAT_QTY_EPS, OrderIntent, synthetic_conid

#: Absolute ``stop_loss``/``take_profit`` must be strictly above zero.
_MIN_LEVEL = 0.0

#: Kind names (the wire's SL-vs-TP discriminator is ``orderType``; the kinds here
#: name the leg). ONE vocabulary shared by the ref rule, the child builder and
#: the wire reader.
StopKind = "stop"
TakeKind = "take_profit"
LevelKind = Literal["stop", "take_profit"]
_LEVEL_KINDS: frozenset[str] = frozenset({StopKind, TakeKind})

#: The wire statuses that count as a level RESTING (spec §0).
#:
#: ``Submitted`` is the qualified state. ``PreSubmitted`` is the state IBKR parks
#: an order in while the market is closed or the order awaits exchange
#: qualification — a real, live, working GTC bracket placed out of hours reads
#: this way, so treating it as non-resting reported a protected lot as NAKED and
#: made the cycle market-close the lot it had just bracketed. Genuinely broken
#: states (``Inactive``, ``Cancelled``, ``Rejected``, ``PendingSubmit``) stay
#: non-resting, so fail-closed is preserved.
_RESTING: frozenset[str] = frozenset({"SUBMITTED", "PRESUBMITTED"})


def is_resting_status(status: str) -> bool:
    """Whether a wire order status proves the level is resting.

    The ONE resting rule, shared by the pure backstop (:func:`resting_legs`) and
    the IBKR edge's post-submit re-read, so the two readers cannot disagree
    about what "resting" means. Case/whitespace tolerant because the wire is.
    """
    return status.strip().upper() in _RESTING


#: The wire statuses that end an order's life. Everything else (``Submitted``,
#: ``PreSubmitted``, ``PendingSubmit``, and an unknown status) is still live at
#: the broker, so a status we do not recognise can never be mistaken for dead.
_TERMINAL: frozenset[str] = frozenset({"FILLED", "CANCELLED", "INACTIVE"})


def is_terminal_status(status: str) -> bool:
    """Whether a wire order status is one an order never leaves.

    The ONE terminal rule, shared by the IBKR poll/terminal classifier and the
    ``pf`` working-orders filter, so the edge and the display cannot disagree
    about what "terminal" means. Case/whitespace tolerant because the wire is;
    an unknown status is NOT terminal (fail-live).
    """
    return status.strip().upper() in _TERMINAL


def _finite_positive(level: float | None) -> bool:
    """Whether a level is a usable absolute price (finite, strictly > 0)."""
    return level is not None and math.isfinite(level) and level > _MIN_LEVEL


def bracket_children(
    entry: OrderIntent,
    *,
    conid: int,
    filled_qty: float,
) -> tuple[OrderIntent, ...]:
    """The OCA pair protecting *entry*; empty when the entry carries no level.

    One ``STP`` child for ``stop_loss`` and one ``LMT`` for ``take_profit``,
    both in the reduce direction of the lot (the entry action's opposite), both
    sized to the CONFIRMED fill (never the planned qty, never topped up), each
    carrying its own ref minted from the lot's own time. ``position_side`` is
    the entry's side — the LOT's side, the ONE meaning the field has anywhere
    (``order_side``, ``position_side_of``, ``is_buy_fill`` all read it that
    way); the wire's reduce BUY/SELL is derived from it at the edge, never
    carried as a second, inverted meaning. An entry with neither level yields
    ``()`` — nothing to protect.
    """
    stop, take = entry.stop_loss, entry.take_profit
    if stop is None and take is None:
        return ()
    assert stop is None or _finite_positive(stop), (
        f"{entry.symbol}: stop_loss {stop!r} must be finite and > 0 to rest a stop"
    )
    assert take is None or _finite_positive(take), (
        f"{entry.symbol}: take_profit {take!r} must be finite and > 0 to rest a limit"
    )
    assert entry.action in (ActionType.long, ActionType.short), (
        f"{entry.symbol}: a protective child requires an entry action, got "
        f"{entry.action.value!r}"
    )
    assert filled_qty > FLAT_QTY_EPS, (
        f"{entry.symbol}: a protective child needs a confirmed positive fill, got "
        f"{filled_qty!r}"
    )
    anchored = _lot_time(entry)
    children: list[OrderIntent] = []
    if stop is not None:
        children.append(
            _child(
                entry,
                _ChildSpec(
                    kind=StopKind,
                    order_type=OrderType.STP,
                    price=stop,
                    conid=conid,
                    filled_qty=filled_qty,
                    anchor=anchored,
                ),
            )
        )
    if take is not None:
        children.append(
            _child(
                entry,
                _ChildSpec(
                    kind=TakeKind,
                    order_type=OrderType.LMT,
                    price=take,
                    conid=conid,
                    filled_qty=filled_qty,
                    anchor=anchored,
                ),
            )
        )
    return tuple(children)


@dataclass(frozen=True)
class _ChildSpec:
    """One protective child's kind, wire price and lot anchor."""

    kind: LevelKind
    order_type: OrderType
    price: float
    conid: int
    filled_qty: float
    anchor: pd.Timestamp


def _child(entry: OrderIntent, spec: _ChildSpec) -> OrderIntent:
    """ONE protective child: LOT side, confirmed qty, kind-shaped ref."""
    pid = entry.position_id if entry.position_id is not None else str(spec.conid)
    return OrderIntent(
        symbol=entry.symbol,
        action=ActionType.close,
        qty=spec.filled_qty,
        ref_price=spec.price,
        reason=f"protect {entry.symbol} {spec.kind}",
        position_id=pid,
        stop_loss=spec.price if spec.kind == StopKind else None,
        take_profit=spec.price if spec.kind == TakeKind else None,
        tag=entry.tag,
        decision_ts=spec.anchor,
        order_type=spec.order_type,
        protective=True,
        position_side=entry.action,
    )


def _lot_time(entry: OrderIntent) -> pd.Timestamp:
    """The lot-anchored time of *entry*: its own decision/fill time, or epoch.

    The ref rule needs the lot's OWN open/fill time — never the decision bar of
    a sibling and never the wall clock — so a re-send reuses the ref. An entry
    with no timestamp anchors at the epoch, which is stable and deterministic;
    the child copies this anchor as its ``decision_ts``, so a protective leg's
    bar token is always the entry's bar (never missing, never the clock).
    """
    ts = entry.decision_ts
    if ts is None:
        return cast("pd.Timestamp", pd.Timestamp(0))
    return ts


@dataclass(frozen=True)
class ProtectiveRefSpec:
    """The lot+level identity one protective ref is minted from."""

    symbol: str
    conid: int
    anchor: pd.Timestamp
    kind: LevelKind
    level: float


@dataclass(frozen=True)
class RefAnchor:
    """The lot identity (conid + own open/fill time) a child ref anchors on."""

    conid: int
    anchor: pd.Timestamp


def protective_ref(scope_tag: str, spec: ProtectiveRefSpec) -> str:
    """The cOID of one protective leg: distinct per ``(lot, level)``, stable per re-send.

    The key token is the full 32-bit crc32 of the lot+level identity rendered as
    eight hex digits — a pure function of ``(symbol, conid, lot-anchored time,
    kind, level)``, so a re-send of the SAME level mints the SAME ref (IBKR's
    ``cOID`` dedupe absorbs it) while a tightened level mints a NEW ref (a
    REPLACE is never swallowed as a duplicate). The bar token is the base36
    minute of the lot's own anchor (its open/fill time), so a protective ref is
    bar-scoped like an entry's; the anchor is never the wall clock.
    """
    assert spec.kind in _LEVEL_KINDS, f"unknown protective kind {spec.kind!r}"
    assert _finite_positive(spec.level), f"level {spec.level!r} must be finite and > 0"
    identity = (
        f"{spec.symbol}|{spec.conid}|{spec.anchor.value}|{spec.kind}|{spec.level}"
    )
    token = f"{zlib.crc32(identity.encode('utf-8')):08x}"
    return f"{scope_tag}-{token}-{bar_token(spec.anchor)}"


def child_ref(scope_tag: str, child: OrderIntent, target: RefAnchor) -> str:
    """The ref of ONE protective *child* (the shared minting for both edges).

    The child's kind and level decide the token; the ``anchor`` is the lot's OWN
    open/fill time — for a just-opened lot the ENTRY FILL's timestamp, for a
    re-arm the lot's ``entry_time`` read from the live book (both are stable per
    lot, never the wall clock). The ref's bar token is that anchor's minute.
    """
    if child.order_type is OrderType.STP:
        kind: LevelKind = StopKind
        level = child.stop_loss
    else:
        kind = TakeKind
        level = child.take_profit
    assert level is not None
    return protective_ref(
        scope_tag,
        ProtectiveRefSpec(
            symbol=child.symbol,
            conid=target.conid,
            anchor=target.anchor,
            kind=kind,
            level=level,
        ),
    )


@dataclass(frozen=True)
class ProtectionTarget:
    """One OPEN lot a cycle must find a resting protective leg for (item 2).

    ``conid`` is the wire handle the working read keys on when the lot id is
    numeric (an eToro ``etoro:<pid>`` lot projects its pid); ``None`` when the
    id carries no numeric tail — never a fake ``0``. ``symbol``/``position_id``/
    ``qty`` shape the report row a naked lot emits.
    """

    conid: int | None
    symbol: str
    position_id: str
    qty: float


def resting_legs(
    working: Sequence[WorkingOrder],
    *,
    scope_tag: str,
    conid: int,
) -> tuple[WorkingOrder, ...]:
    """OUR resting protective legs on *conid* — any count, side-consistent.

    Ours means the ref carries our ``scope_tag`` prefix and the row is on
    ``conid``. RESTING means the wire status is in :data:`_RESTING` — an
    ``Inactive``/``Pending Submit`` leg from a failed confirm is NOT protection,
    and a row whose kind is unreadable off ``orderType`` is not a leg at all.

    Returns 0..n legs: a strategy that arms ONLY a stop rests a lone ``sl``, and
    that IS protection (never a permanent NAKED report). Every returned leg
    agrees on the wire ``side`` — two legs reducing opposite directions are two
    strangers sharing a prefix, so NOTHING is claimed resting for that conid.
    """
    ours = [
        o
        for o in working
        if ref_is_tag(o.order_ref, scope_tag)
        and o.conid == conid
        and is_resting_status(o.status)
        and kind_of(o) in _LEVEL_KINDS
    ]
    if not ours:
        return ()
    if len({o.side for o in ours}) > 1:
        return ()
    return tuple(ours)


def resting_bracket(
    working: Sequence[WorkingOrder],
    *,
    scope_tag: str,
    conid: int,
) -> tuple[WorkingOrder, WorkingOrder] | None:
    """Our resting OCA PAIR on *conid*: ``(stop, take_profit)`` or ``None``.

    The pair-specific view of :func:`resting_legs` — one rule, two readers. Kind
    is read off the wire's ``orderType``, never assumed from our book, and both
    legs must agree on the reduce side. ``None`` when either leg is missing or
    foreign: a flow that genuinely needs a FULL pair treats an incomplete
    bracket as no bracket. A lone leg is still protection — use
    :func:`resting_legs` wherever one leg suffices.
    """
    legs = resting_legs(working, scope_tag=scope_tag, conid=conid)
    stops = [o for o in legs if kind_of(o) == StopKind]
    takes = [o for o in legs if kind_of(o) == TakeKind]
    if not stops or not takes:
        return None
    return (stops[0], takes[0])


def unprotected_targets(
    working: Sequence[WorkingOrder],
    *,
    scope_tag: str,
    targets: Sequence[ProtectionTarget],
) -> tuple[ProtectionTarget, ...]:
    """The targets with NO Submitted protective leg of ours on the wire.

    The pure core of the per-cycle backstop (spec §4.2 "missing ⇒ naked,
    loudly"): a target ABSENT from the returned tuple is proven protected by
    :func:`resting_legs`; anything else is a naked lot the caller reports
    ``UNPROTECTED`` (exit 3). One read, any leg count — a lone ``sl`` counts.
    """
    return tuple(
        target
        for target in targets
        if target.conid is None
        or not resting_legs(working, scope_tag=scope_tag, conid=target.conid)
    )


def unprotected_results(
    targets: Sequence[ProtectionTarget], *, reason: str
) -> tuple[OrderResult, ...]:
    """The ``UNPROTECTED`` report rows for naked *targets* (both edges, parity).

    The outcome is ``UNPROTECTED`` — in the unsafe set, so the cycle exits 3 —
    and never a ``rejected`` (a refusal an operator answers by re-placing). The
    synthetic intent exists only to shape the report row; nothing is placed.
    """
    return tuple(
        OrderResult(
            intent=OrderIntent(
                symbol=target.symbol,
                action=ActionType.close,
                qty=target.qty,
                ref_price=0.0,
                reason=f"re-arm: {reason}",
                position_id=target.position_id,
                protective=True,
            ),
            fill=None,
            ok=False,
            message=f"{target.symbol} ({_lot_label(target)}): {reason}",
            position_id=target.position_id,
            outcome=OrderOutcome.UNPROTECTED,
            error_kind="unprotected",
            filled_qty=0.0,
        )
        for target in targets
    )


def _lot_label(target: ProtectionTarget) -> str:
    """The lot handle an UNPROTECTED row names: its conid, else its position id."""
    if target.conid is not None:
        return f"conid {target.conid}"
    return f"lot {target.position_id}"


def kind_of(order: WorkingOrder) -> str:
    """The leg kind from the wire's ``orderType`` (``Stop``/``STOP`` vs ``Limit``).

    ``resting_bracket`` relies on this being set by the parse layer; an unset
    string is a foreign/unparseable row and is never a kind.
    """
    upper = order.order_type.strip().upper()
    if upper in ("STOP", "STP"):
        return StopKind
    if upper in ("LIMIT", "LMT"):
        return TakeKind
    return ""


# -- level diff (arm / tighten / ratchet / flat-drop) ------------------------


def level_bracket_intents(
    config_path: str,
    book: PortfolioView,
    levels: Sequence[TradeSignal],
) -> tuple[OrderIntent, ...]:
    """The bracket-level step: arm / tighten->REPLACE / ratchet / flat-drop. Pure.

    ``book`` is the LIVE book (the strategy's own advisory levels never come from
    the live entry price); ``levels`` is the strategy's newest ``stop_update``
    signal per symbol. For each symbol with both a level update and a live lot:

    - unlevelled lot + armed level -> the pair's children (place);
    - new level strictly tighter than the book's advisory one -> the pair's
      children for the NEW level (a level-tighten REPLACE — the edge cancels
      both legs and resubmits);
    - new level equal or wider -> nothing (silent; the ratchet never widens);
    - a level on a flat symbol -> nothing (dropped silently).

    The WIRE comparison (resting level vs the new one) happens at the edge
    (Step 5) under invariant 1; this layer refuses only a WIDENING against the
    book's advisory level, so the pure diff never re-arms a wider level.
    """
    if not levels:
        return ()
    out: list[OrderIntent] = []
    for signal in levels:
        if signal.action is not ActionType.stop_update:
            continue
        lot = _live_lot(book, signal.symbol)
        if lot is None:
            continue  # flat symbol: the level is dropped silently
        if not _any_armed(signal):
            continue
        if not _tightens_or_arms(signal, lot):
            continue  # equal/wider: ratchet, silent
        entry = _level_entry(signal, lot)
        conid = _lot_conid(signal.symbol, lot)
        out.extend(bracket_children(entry, conid=conid, filled_qty=lot.qty))
    return tuple(out)


def _live_lot(book: PortfolioView, symbol: str) -> Position | None:
    """The symbol's first OPEN lot (``None`` when flat)."""
    lots = [p for p in book.positions.get(symbol, ()) if p.qty > FLAT_QTY_EPS]
    return lots[0] if lots else None


def _any_armed(signal: TradeSignal) -> bool:
    return _finite_positive(signal.stop_loss) or _finite_positive(signal.take_profit)


def _tightens_or_arms(signal: TradeSignal, lot: Position) -> bool:
    """Whether the update tightens (or arms) either leg vs the lot's advisory level.

    The ratchet: a long's stop only moves UP and its target only DOWN; a short
    mirrors. ``old=None`` (unlevelled) takes the new level outright; ``new=None``
    keeps the old. Equal levels stay (no emission). A level that would WIDEN a
    rested/advisory level is refused here.
    """
    is_long = lot.type is ActionType.long
    if _changes_leg(lot.stop_loss, signal.stop_loss, tighter=max if is_long else min):
        return True
    return bool(
        _changes_leg(
            lot.take_profit, signal.take_profit, tighter=min if is_long else max
        )
    )


def _changes_leg(
    old: float | None, new: float | None, tighter: Callable[[float, float], float]
) -> bool:
    """Whether ``new`` actually moves the leg (arm or tighten), never a widen.

    The ratchet result must equal the NEW level for a change to count: if the
    tighter of the two is the OLD one, the update is a widening and is refused.
    """
    if new is None:
        return False
    if old is None:
        return _finite_positive(new)
    ratcheted = tighter(old, new)
    return _finite_positive(new) and ratcheted == new and ratcheted != old


def _level_entry(signal: TradeSignal, lot: Position) -> OrderIntent:
    """The synthetic entry carrying the new levels (refs anchor on the lot's time)."""
    return OrderIntent(
        symbol=signal.symbol,
        action=lot.type,
        qty=lot.qty,
        ref_price=(
            signal.price
            if math.isfinite(signal.price) and signal.price > 0
            else lot.last_price
            if math.isfinite(lot.last_price) and lot.last_price > 0
            else 0.0
        ),
        reason="level update",
        position_id=lot.position_id,
        stop_loss=signal.stop_loss,
        take_profit=signal.take_profit,
        tag=signal.tag,
        decision_ts=_lot_time_of(lot),
    )


def _lot_time_of(lot: Position) -> pd.Timestamp:
    """The lot's own open time (never the clock) for its refs."""
    return (
        lot.entry_time
        if lot.entry_time is not None
        else cast("pd.Timestamp", pd.Timestamp(0))
    )


def _lot_conid(symbol: str, lot: Position) -> int:
    """The conid handle for the lot's ref token: int-able id, else the synthetic one.

    A sim lot's ``position_id`` is not a conid, so its refs key on the stable
    ``synthetic_conid(symbol)`` — the SAME conid the sim book itself uses, so
    attribution through the sim broker's working read agrees.
    """
    try:
        return int(str(lot.position_id))
    except TypeError, ValueError:
        return synthetic_conid(symbol)


__all__ = [
    "ProtectionTarget",
    "ProtectiveRefSpec",
    "RefAnchor",
    "bracket_children",
    "child_ref",
    "is_resting_status",
    "kind_of",
    "level_bracket_intents",
    "protective_ref",
    "resting_bracket",
    "resting_legs",
    "unprotected_results",
    "unprotected_targets",
]
