"""Table tests for the pure bracket layer (spec SPEC_LIVE_STOPS §0) — no I/O."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import cast

import pandas as pd
import pytest

from src.bt.state import ActionType, PortfolioState, Position, TradeSignal
from src.exec.refs import scope_tag
from src.exec.types import OrderType
from src.live.identity import OrderOutcome, WorkingOrder, ref_is_tag
from src.live.protect import (
    LevelKind,
    ProtectionTarget,
    ProtectiveRefSpec,
    bracket_children,
    kind_of,
    level_bracket_intents,
    protective_ref,
    resting_bracket,
    resting_legs,
    unprotected_results,
    unprotected_targets,
)
from src.live.tests.fakes import lot
from src.live.types import OrderIntent

TS = cast("pd.Timestamp", pd.Timestamp("2024-06-03T14:30:00Z"))
SCOPE = "sim_x_momentum"
TAG = scope_tag(SCOPE)
CONID = 265598


def _entry(
    *,
    sl: float | None = 92.0,
    tp: float | None = 108.0,
    action: ActionType = ActionType.long,
) -> OrderIntent:
    return OrderIntent(
        symbol="AAPL",
        action=action,
        qty=10.0,
        ref_price=100.0,
        reason="open long (flat->long)",
        stop_loss=sl,
        take_profit=tp,
        decision_ts=TS,
    )


# --- bracket_children -------------------------------------------------------


def test_bracket_children_carry_the_lot_side_and_the_confirmed_qty() -> None:
    children = bracket_children(_entry(), conid=CONID, filled_qty=8.0)
    assert len(children) == 2
    stop, take = children
    assert stop.order_type is OrderType.STP and take.order_type is OrderType.LMT
    assert stop.protective and take.protective
    # The child carries the LOT side (the ONE meaning of position_side, the same
    # one order_side gives it) — never an inverted reduce side; both legs agree.
    assert stop.position_side is ActionType.long
    assert take.position_side is ActionType.long
    # Qty is the CONFIRMED fill (entry planned 10, filled 8) — never the ask.
    assert stop.qty == 8.0 and take.qty == 8.0
    # The child carries its own level, so the resting trigger is on the ticket.
    assert stop.stop_loss == 92.0 and take.take_profit == 108.0


def test_bracket_children_empty_without_a_level() -> None:
    assert bracket_children(_entry(sl=None, tp=None), conid=CONID, filled_qty=8.0) == ()


def test_bracket_children_sl_only_mints_one_stop_leg() -> None:
    children = bracket_children(_entry(tp=None), conid=CONID, filled_qty=8.0)
    assert len(children) == 1
    assert children[0].order_type is OrderType.STP


def test_bracket_children_short_entry_carries_the_short_lot_side() -> None:
    stop, take = bracket_children(
        _entry(action=ActionType.short), conid=CONID, filled_qty=8.0
    )
    assert stop.position_side is ActionType.short
    assert take.position_side is ActionType.short


# --- protective_ref ---------------------------------------------------------


def _spec(
    level: float, kind: LevelKind = "stop", anchor: pd.Timestamp = TS
) -> ProtectiveRefSpec:
    return ProtectiveRefSpec(
        symbol="AAPL", conid=CONID, anchor=anchor, kind=kind, level=level
    )


def test_protective_ref_distinct_per_level_stable_per_resend() -> None:
    # Same (lot, level) mints the same ref; a tightened level mints a NEW ref so
    # a REPLACE is never swallowed by the broker's cOID dedupe (F11).
    a = protective_ref(TAG, _spec(92.0))
    a2 = protective_ref(TAG, _spec(92.0))
    b = protective_ref(TAG, _spec(90.0))
    tp = protective_ref(TAG, _spec(108.0, "take_profit"))
    assert a == a2  # re-send of the same level: stable
    assert a != b  # tightened stop: distinct
    assert a != tp  # distinct per kind
    assert a.startswith(f"{TAG}-")
    assert ref_is_tag(a, TAG)  # bar-scoped: two dashless tail tokens
    assert len(a[len(TAG) + 1 :].split("-")) == 2


def test_protective_ref_is_lot_anchored_not_clock() -> None:
    # A different lot (its own fill time) must mint a different ref; the wall
    # clock must NEVER enter the identity (the bar token is the anchor's minute).
    other_lot = cast("pd.Timestamp", TS + pd.Timedelta(minutes=5))
    a = protective_ref(TAG, _spec(92.0))
    b = protective_ref(TAG, _spec(92.0, anchor=other_lot))
    assert a != b
    # Same lot, re-sent an hour later (a re-send after a crash): still the same ref.
    resend = protective_ref(TAG, _spec(92.0))
    assert a == resend


# --- resting_bracket --------------------------------------------------------


@dataclass(frozen=True)
class _Leg:
    """One working-order row in the gateway's shape: a bracket leg's ref, type, level."""

    ref: str
    order_type: str
    level: float
    order_id: str = "1"
    status: str = "Submitted"
    side: str = "SELL"

    def order(self) -> WorkingOrder:
        return WorkingOrder(
            order_ref=self.ref,
            order_id=self.order_id,
            conid=CONID,
            symbol="AAPL",
            side=self.side,
            status=self.status,
            filled_qty=0.0,
            order_type=self.order_type,
            level=self.level,
        )


_SL = _Leg(f"{TAG}-11111111", "Stop", 92.10, order_id="463681097").order()
_TP = _Leg(f"{TAG}-22222222", "Limit", 108.0, order_id="463681098").order()


def _real_bracket() -> tuple[WorkingOrder, WorkingOrder]:
    """The two legs of the captured ``gateway_bracket_working.json``."""
    return _SL, _TP


def test_resting_bracket_reads_our_pair_off_the_wire() -> None:
    pair = resting_bracket(_real_bracket(), scope_tag=TAG, conid=CONID)
    assert pair is not None
    stop, take = pair
    assert kind_of(stop) == "stop" and kind_of(take) == "take_profit"
    # The broker is the single source of truth for the resting LEVELS.
    assert stop.level == 92.10 and take.level == 108.0


@pytest.mark.parametrize(
    ("legs", "tag"),
    [
        ((_SL,), TAG),
        ((_SL, _TP), scope_tag("other_scope")),
        ((_SL, replace(_TP, side="BUY")), TAG),
        ((_SL, replace(_TP, status="Inactive")), TAG),
    ],
    ids=["one-leg-missing", "foreign-scope", "sides-disagree", "inactive-leg"],
)
def test_resting_bracket_is_none_unless_our_resting_pair_matches(
    legs: tuple[WorkingOrder, ...], tag: str
) -> None:
    """Only two legs that rest, agree on the side and carry our tag are a bracket.

    Side agreement is part of the reconstructed identity (invariant 5), and a
    failed-confirm ``Inactive`` row is not resting, so it is not protection.
    """
    assert resting_bracket(legs, scope_tag=tag, conid=CONID) is None


# --- resting_legs (item 4: a lone leg IS protection) ------------------------


def test_resting_legs_lone_sl_is_protection() -> None:
    # REGRESSION: a stop-only strategy (vwatr_div_dsl) rests ONE leg. The pair
    # reader refuses it, but the leg-count-agnostic reader must NOT — otherwise
    # the lot reports NAKED forever and a replace re-places a duplicate. A lone
    # take or a full pair take the same count-agnostic branch.
    sl, _ = _real_bracket()
    assert [
        kind_of(leg) for leg in resting_legs((sl,), scope_tag=TAG, conid=CONID)
    ] == ["stop"]


def test_resting_legs_empty_for_a_foreign_scope_or_conid() -> None:
    # Ownership is by exact prefix + conid: another scope's leg (or a leg on
    # another conid) is NEVER our protection.
    legs = _real_bracket()
    assert resting_legs(legs, scope_tag=scope_tag("other_scope"), conid=CONID) == ()
    assert resting_legs(legs, scope_tag=TAG, conid=CONID + 1) == ()


def test_resting_legs_empty_when_sides_disagree() -> None:
    # Two legs reducing opposite directions are two strangers sharing a prefix,
    # so NOTHING is claimed resting for the conid (fail closed, invariant 5).
    sl, tp = _real_bracket()
    assert resting_legs((sl, replace(tp, side="BUY")), scope_tag=TAG, conid=CONID) == ()


def test_resting_legs_ignores_a_row_with_no_readable_kind() -> None:
    # A row whose ``orderType`` names neither a stop nor a limit is not a
    # protective leg — it must not be counted as cover.
    sl, _ = _real_bracket()
    unknown = replace(sl, order_type="TRAIL")
    assert resting_legs((unknown,), scope_tag=TAG, conid=CONID) == ()


# --- unprotected_targets / unprotected_results (item 2 backstop) ------------


def test_backstop_reports_only_the_lots_resting_no_leg() -> None:
    # REGRESSION: this is the missing caller. A lot resting our leg is proven
    # covered and is NOT reported; a lot resting nothing is naked.
    sl, _ = _real_bracket()
    covered = ProtectionTarget(
        conid=CONID, symbol="AAPL", position_id="265598", qty=8.0
    )
    naked = ProtectionTarget(conid=CONID + 1, symbol="MSFT", position_id="999", qty=3.0)
    missing = unprotected_targets((sl,), scope_tag=TAG, targets=(covered, naked))
    assert missing == (naked,)


def test_backstop_does_not_flag_a_lot_resting_a_lone_sl() -> None:
    # The strategy-agnostic requirement: the pass must be a no-op for the
    # current strategies, whose entries carry a stop and rest a lone ``sl``.
    sl, _ = _real_bracket()
    target = ProtectionTarget(conid=CONID, symbol="AAPL", position_id="265598", qty=8.0)
    assert unprotected_targets((sl,), scope_tag=TAG, targets=(target,)) == ()


def test_a_target_without_a_numeric_conid_is_never_covered() -> None:
    """An eToro lot whose pid has no numeric tail cannot match a working row."""
    target = ProtectionTarget(
        conid=None, symbol="AAPL", position_id="etoro:abc", qty=8.0
    )
    assert unprotected_targets((), scope_tag=TAG, targets=(target,)) == (target,)


def test_unprotected_results_are_unsafe_and_never_claimed_placed() -> None:
    target = ProtectionTarget(conid=CONID, symbol="AAPL", position_id="265598", qty=8.0)
    (row,) = unprotected_results((target,), reason="no leg rests")
    assert row.outcome is OrderOutcome.UNPROTECTED
    assert row.error_kind == "unprotected"
    assert row.intent.position_id == "265598"


# --- level_bracket_intents --------------------------------------------------


def _update(sl: float | None, tp: float | None) -> TradeSignal:
    return TradeSignal(
        action=ActionType.stop_update,
        symbol="AAPL",
        timestamp=TS,
        price=100.0,
        qty=0.0,
        stop_loss=sl,
        take_profit=tp,
        position_id="265598",
    )


def _view(*lots: Position) -> PortfolioState:
    return PortfolioState(
        cash=100_000.0,
        positions={"AAPL": lots},
        trades=(),
        equity_curve=(),
        initial_capital=100_000.0,
    )


def test_level_intents_arm_a_newly_levelled_lot() -> None:
    intents = level_bracket_intents(
        "cfg.json", _view(lot("265598")), (_update(92.0, 108.0),)
    )
    assert len(intents) == 2
    assert all(i.protective for i in intents)
    assert {i.order_type for i in intents} == {OrderType.STP, OrderType.LMT}


def test_level_intents_empty_for_a_flat_symbol() -> None:
    assert level_bracket_intents("cfg.json", _view(), (_update(92.0, 108.0),)) == ()


@pytest.mark.parametrize(
    ("new_sl", "arms"),
    [(90.0, False), (95.0, True)],
    ids=["widen-refused", "tighten-armed"],
)
def test_level_intents_ratchet_a_stop_one_way_only(new_sl: float, arms: bool) -> None:
    """A LONG's stop may only move UP: a widening update emits nothing."""
    armed = replace(lot("265598"), stop_loss=92.0, take_profit=108.0)
    intents = level_bracket_intents("cfg.json", _view(armed), (_update(new_sl, 108.0),))
    assert bool(intents) is arms
    assert all(i.stop_loss == new_sl or i.take_profit == 108.0 for i in intents)
